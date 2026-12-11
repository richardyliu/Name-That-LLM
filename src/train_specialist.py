"""Hard-Group Matched-Prompt Specialist LoRA Trainer (Weapon 2 for Top 10 / Gold!).

Directly attacks the two largest remaining error clusters (44.4% of ALL v3 errors!):
- `--group glm_fable`:    3-class specialist on `{glm-5.3, glm-5.3-flash, claude-fable-5}` (30.3% of all errors)
- `--group gemini_flash`: 3-class specialist on `{gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash}` (14.1% of all errors)

Key design:
1. Stage 1: Trains on ~22k-23k strictly clean matched-prompt external pairs/triplets (`ext_spec_*.parquet`)
   with prompt-grouped batching + In-Batch LOO Centering (`alpha=0.85`), forcing 100% of LoRA capacity onto
   micro-stylistic nuances between those exact 3 sibling models! (~40-50 mins on Colab A100).
2. Stage 2: Calibrates all 5 frozen folds on official `train.csv` (~360 train / ~90 val rows per fold —
   ONLY ~6 minutes total for all 5 folds on A100!).
3. Outputs BOTH 3-class subset BAcc AND full 2,699-row leak-free OOF logits `(2699, 3)` (predicting on every
   row of each validation fold) so `optimize_ensemble.py` can validate exact conditional probability re-scoring
   `P(m) = P_main(group) * P_spec(m | group)` strictly inside 5-fold CV & 20 Unbalanced Scenarios!
"""

from __future__ import annotations

import argparse
import gc
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from rich.console import Console
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.clustering import compute_lexical_similarity, size_constrained_agglomerative
from src.config import N_FOLDS, OUTPUTS_DIR, SEED, find_data_file
from src.train_llm_lora import (
    CKPT_DIR,
    OOF_DIR,
    LLMTextDataset,
    MultiLayerLoRAClassifier,
    PromptGroupBatchSampler,
    compute_loo_group_mean,
    make_collate_fn,
    same_prompt_contrastive_loss,
    seed_everything,
)
from src.validation import FOLDS_PATH, LABEL_MAP_PATH

console = Console()

GROUPS: dict[str, list[str]] = {
    "glm_fable": ["glm-5.3", "glm-5.3-flash", "claude-fable-5"],
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
}


def detect_lora_targets(base: nn.Module) -> list[str]:
    linear_names = {n.split(".")[-1] for n, m in base.named_modules() if isinstance(m, nn.Linear)}
    candidates = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj"]
    targets = [t for t in candidates if t in linear_names]
    assert targets, f"Could not detect LoRA target modules from {sorted(linear_names)[:20]}"
    return targets


def eval_specialist_loader(
    model: MultiLayerLoRAClassifier,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    prompt_int_ids: np.ndarray | None = None,
    use_center: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (raw_logits, centered_logits, emb) for a loader."""
    model.eval()
    raw_list, emb_list = [], []
    with torch.inference_mode():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            msk = batch["attention_mask"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=dtype):
                cls_out, _, emb, _, _, _ = model(ids, msk)
            raw_list.append(cls_out.float().cpu().numpy())
            emb_list.append(emb.float().cpu().numpy())
    raw_lg = np.vstack(raw_list)
    emb_np = np.vstack(emb_list)
    if use_center and prompt_int_ids is not None:
        with torch.inference_mode():
            et = torch.from_numpy(emb_np).to(device)
            ct = torch.from_numpy(prompt_int_ids.astype(np.int64)).to(device)
            lm, gs = compute_loo_group_mean(et, ct)
            _, _, cen_out, _, _ = model.classify_from_emb(et, loo_group_mean=lm, group_sizes=gs)
            cen_lg = cen_out.float().cpu().numpy()
    else:
        cen_lg = raw_lg
    return raw_lg, cen_lg, emb_np


def train_specialist(args: argparse.Namespace) -> None:
    seed_everything(SEED)
    target_models = GROUPS[args.group]
    n_sub = len(target_models)
    sub_to_idx = {m: i for i, m in enumerate(target_models)}

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cpu":
        dtype = torch.float32

    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    texts_all = train_df["text"].astype(str).tolist()
    models_all = folds_df["model"].astype(str).to_numpy()
    folds_all = folds_df["fold"].to_numpy()
    prompts_all = folds_df["prompt_id"].astype(str).to_numpy()
    _, prompt_int_all = np.unique(prompts_all, return_inverse=True)

    is_sub_all = np.isin(models_all, target_models)
    sub_y_all = np.array([sub_to_idx.get(m, -1) for m in models_all], dtype=np.int64)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    run_ckpt_dir = CKPT_DIR / args.run_name
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # =================== STAGE 1: Shared Matched-Prompt External Pre-Finetuning ===================
    if args.stage1_external:
        ext_df = pd.read_parquet(args.stage1_external)
        ext_df = ext_df[ext_df["model"].isin(target_models)].reset_index(drop=True)
        if args.max_ext_panels > 0:
            p_keep = ext_df["prompt_id"].unique()[: args.max_ext_panels]
            ext_df = ext_df[ext_df["prompt_id"].isin(p_keep)].reset_index(drop=True)

        console.rule(
            f"[bold magenta]Specialist Stage-1 ({args.group}): {args.run_name} | "
            f"{len(ext_df):,} rows across {ext_df['prompt_id'].nunique():,} matched prompts"
        )
        ext_texts = ext_df["text"].astype(str).tolist()
        ext_y = np.array([sub_to_idx[m] for m in ext_df["model"]], dtype=np.int64)
        ext_prompts = ext_df["prompt_id"].astype(str).to_numpy()
        _, ext_pints = np.unique(ext_prompts, return_inverse=True)

        tr_ds = LLMTextDataset(ext_texts, ext_y, ext_y, ext_pints, tokenizer, args.max_len)
        tr_sampler = PromptGroupBatchSampler(ext_prompts, prompts_per_batch=args.prompts_per_batch, partial_subsample=False, seed=SEED)
        tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=make_collate_fn(tokenizer.pad_token_id))

        # Eval strictly on Official Fold 0 subset of the 3 target classes
        va0_idx = np.where((folds_all == 0) & is_sub_all)[0]
        va0_ds = LLMTextDataset(
            [texts_all[i] for i in va0_idx], sub_y_all[va0_idx], sub_y_all[va0_idx], prompt_int_all[va0_idx], tokenizer, args.max_len
        )
        va0_loader = DataLoader(va0_ds, batch_size=args.micro_bs * 2, shuffle=False, collate_fn=make_collate_fn(tokenizer.pad_token_id))

        base = AutoModel.from_pretrained(args.model, dtype=dtype)
        if args.grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.config.use_cache = False
        targets = detect_lora_targets(base)
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias="none", target_modules=targets)
        peft_base = get_peft_model(base, lcfg)
        model = MultiLayerLoRAClassifier(
            peft_base, base.config.hidden_size, base.config.num_hidden_layers,
            n_classes=n_sub, n_labs=n_sub, use_centered_head=args.in_batch_center, center_alpha=args.center_alpha,
        ).to(device)

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." in n]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." not in n]
        optimizer = torch.optim.AdamW(
            [{"params": lora_params, "lr": args.lr}, {"params": head_params, "lr": args.lr * 4.0}],
            weight_decay=args.weight_decay,
        )
        total_steps = len(tr_loader) * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.08), total_steps)

        best_bacc = -1.0
        eval_every = max(1, len(tr_loader) // 2)
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            running_loss = 0.0
            for step, batch in enumerate(tr_loader, 1):
                ids = batch["input_ids"].to(device)
                msk = batch["attention_mask"].to(device)
                lbl = batch["labels"].to(device)
                pints = batch["prompt_ints"].to(device)
                B = ids.size(0)
                optimizer.zero_grad()

                loo_means_all, gsz_all = None, None
                if args.in_batch_center:
                    model.eval()
                    embs_ng = []
                    with torch.inference_mode():
                        for s in range(0, B, args.micro_bs):
                            e = min(B, s + args.micro_bs)
                            with torch.amp.autocast(device_type=device.type, dtype=dtype):
                                _, _, emb_c, _, _, _ = model(ids[s:e], msk[s:e])
                            embs_ng.append(emb_c.float())
                    full_emb = torch.cat(embs_ng, dim=0)
                    loo_means_all, gsz_all = compute_loo_group_mean(full_emb, pints)
                    model.train()

                n_chunks = math.ceil(B / args.micro_bs)
                step_loss = 0.0
                for s in range(0, B, args.micro_bs):
                    e = min(B, s + args.micro_bs)
                    lm_c = loo_means_all[s:e] if loo_means_all is not None else None
                    gs_c = gsz_all[s:e] if gsz_all is not None else None
                    with torch.amp.autocast(device_type=device.type, dtype=dtype):
                        cls_out, _, _, proj, cen_out, _ = model(ids[s:e], msk[s:e], loo_group_mean=lm_c, group_sizes=gs_c)
                        loss_raw = F.cross_entropy(cls_out, lbl[s:e], label_smoothing=args.label_smoothing)
                        loss_con = same_prompt_contrastive_loss(proj, lbl[s:e], pints[s:e])
                        if args.in_batch_center and cen_out is not None:
                            loss_cen = F.cross_entropy(cen_out, lbl[s:e], label_smoothing=args.label_smoothing)
                            loss = (0.75 * loss_cen + 0.25 * loss_raw + args.contrastive_w * loss_con) / n_chunks
                        else:
                            loss = (loss_raw + args.contrastive_w * loss_con) / n_chunks
                    loss.backward()
                    step_loss += loss.item()
                running_loss += step_loss
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                if step % eval_every == 0 or step == len(tr_loader):
                    raw_lg, cen_lg, _ = eval_specialist_loader(model, va0_loader, device, dtype, prompt_int_all[va0_idx], args.in_batch_center)
                    b_raw = float(balanced_accuracy_score(sub_y_all[va0_idx], raw_lg.argmax(1)))
                    b_cen = float(balanced_accuracy_score(sub_y_all[va0_idx], cen_lg.argmax(1)))
                    score = b_cen if args.in_batch_center else b_raw
                    console.print(
                        f"  Stage1 Ep {epoch}/{args.epochs} step {step}/{len(tr_loader)} | loss={running_loss/step:.4f} | "
                        f"Official Fold0 ({args.group}) Raw={b_raw:.5f} | [bold green]Cen={b_cen:.5f}[/bold green] ({time.time()-t0:.0f}s)"
                    )
                    if score > best_bacc:
                        best_bacc = score
                        sdir = run_ckpt_dir / "stage1_best"
                        sdir.mkdir(parents=True, exist_ok=True)
                        model.backbone.save_pretrained(sdir / "lora")
                        torch.save({k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}, sdir / "head.pt")
                        console.print(f"    Saved new Stage-1 best ({best_bacc:.5f}) -> {sdir}")
                    model.train()
        console.rule(f"[bold green]Specialist Stage-1 Complete! Best Fold0 {args.group} BAcc = {best_bacc:.5f}")
        return

    # =================== STAGE 2: 5-Fold Official Calibration + Full 2,699 OOF ===================
    oof_full_raw = np.zeros((len(texts_all), n_sub), dtype=np.float32)
    oof_full_cen = np.zeros((len(texts_all), n_sub), dtype=np.float32)

    target_folds = [int(x) for x in args.folds.split(",") if x.strip()] if args.folds else list(range(N_FOLDS))
    for fold in target_folds:
        console.rule(f"[bold cyan]Specialist Stage-2 ({args.group}) Fold {fold}/{N_FOLDS - 1}: {args.run_name}")
        tr_idx = np.where((folds_all != fold) & is_sub_all)[0]
        va_sub_idx = np.where((folds_all == fold) & is_sub_all)[0]
        va_all_idx = np.where(folds_all == fold)[0]

        tr_ds = LLMTextDataset([texts_all[i] for i in tr_idx], sub_y_all[tr_idx], sub_y_all[tr_idx], prompt_int_all[tr_idx], tokenizer, args.max_len)
        va_sub_ds = LLMTextDataset([texts_all[i] for i in va_sub_idx], sub_y_all[va_sub_idx], sub_y_all[va_sub_idx], prompt_int_all[va_sub_idx], tokenizer, args.max_len)
        va_all_ds = LLMTextDataset([texts_all[i] for i in va_all_idx], np.zeros(len(va_all_idx), dtype=np.int64), np.zeros(len(va_all_idx), dtype=np.int64), prompt_int_all[va_all_idx], tokenizer, args.max_len)

        tr_sampler = PromptGroupBatchSampler(prompts_all[tr_idx], prompts_per_batch=args.prompts_per_batch, partial_subsample=False, seed=SEED + fold)
        tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler, collate_fn=make_collate_fn(tokenizer.pad_token_id))
        va_sub_loader = DataLoader(va_sub_ds, batch_size=args.micro_bs * 2, shuffle=False, collate_fn=make_collate_fn(tokenizer.pad_token_id))
        va_all_loader = DataLoader(va_all_ds, batch_size=args.micro_bs * 2, shuffle=False, collate_fn=make_collate_fn(tokenizer.pad_token_id))
        va_all_lex_sim = compute_lexical_similarity([texts_all[i] for i in va_all_idx])

        base = AutoModel.from_pretrained(args.model, dtype=dtype)
        if args.grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.config.use_cache = False
        if args.init_from_ckpt:
            init_dir = Path(args.init_from_ckpt)
            peft_base = PeftModel.from_pretrained(base, str(init_dir / "lora"), is_trainable=True)
        else:
            targets = detect_lora_targets(base)
            lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias="none", target_modules=targets)
            peft_base = get_peft_model(base, lcfg)

        model = MultiLayerLoRAClassifier(
            peft_base, base.config.hidden_size, base.config.num_hidden_layers,
            n_classes=n_sub, n_labs=n_sub, use_centered_head=args.in_batch_center, center_alpha=args.center_alpha,
        ).to(device)
        if args.init_from_ckpt:
            head_state = torch.load(Path(args.init_from_ckpt) / "head.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(head_state, strict=False)

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." in n]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." not in n]
        optimizer = torch.optim.AdamW(
            [{"params": lora_params, "lr": args.lr}, {"params": head_params, "lr": args.lr * 3.0}],
            weight_decay=args.weight_decay,
        )
        total_steps = len(tr_loader) * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.10), total_steps)

        best_bacc = -1.0
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            tr_loss = 0.0
            for batch in tr_loader:
                ids = batch["input_ids"].to(device)
                msk = batch["attention_mask"].to(device)
                lbl = batch["labels"].to(device)
                pints = batch["prompt_ints"].to(device)
                B = ids.size(0)
                optimizer.zero_grad()

                loo_means_all, gsz_all = None, None
                if args.in_batch_center:
                    model.eval()
                    embs_ng = []
                    with torch.inference_mode():
                        for s in range(0, B, args.micro_bs):
                            e = min(B, s + args.micro_bs)
                            with torch.amp.autocast(device_type=device.type, dtype=dtype):
                                _, _, emb_c, _, _, _ = model(ids[s:e], msk[s:e])
                            embs_ng.append(emb_c.float())
                    loo_means_all, gsz_all = compute_loo_group_mean(torch.cat(embs_ng, dim=0), pints)
                    model.train()

                n_chunks = math.ceil(B / args.micro_bs)
                step_loss = 0.0
                for s in range(0, B, args.micro_bs):
                    e = min(B, s + args.micro_bs)
                    lm_c = loo_means_all[s:e] if loo_means_all is not None else None
                    gs_c = gsz_all[s:e] if gsz_all is not None else None
                    with torch.amp.autocast(device_type=device.type, dtype=dtype):
                        cls_out, _, _, proj, cen_out, _ = model(ids[s:e], msk[s:e], loo_group_mean=lm_c, group_sizes=gs_c)
                        loss_raw = F.cross_entropy(cls_out, lbl[s:e], label_smoothing=args.label_smoothing)
                        loss_con = same_prompt_contrastive_loss(proj, lbl[s:e], pints[s:e])
                        if args.in_batch_center and cen_out is not None:
                            loss_cen = F.cross_entropy(cen_out, lbl[s:e], label_smoothing=args.label_smoothing)
                            loss = (0.75 * loss_cen + 0.25 * loss_raw + args.contrastive_w * loss_con) / n_chunks
                        else:
                            loss = (loss_raw + args.contrastive_w * loss_con) / n_chunks
                    loss.backward()
                    step_loss += loss.item()
                tr_loss += step_loss
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            raw_s, cen_s, _ = eval_specialist_loader(model, va_sub_loader, device, dtype, prompt_int_all[va_sub_idx], args.in_batch_center)
            b_raw = float(balanced_accuracy_score(sub_y_all[va_sub_idx], raw_s.argmax(1)))
            b_cen = float(balanced_accuracy_score(sub_y_all[va_sub_idx], cen_s.argmax(1)))
            score = b_cen if args.in_batch_center else b_raw
            console.print(
                f"  Fold {fold} | Ep {epoch:02d}/{args.epochs} | loss={tr_loss/len(tr_loader):.4f} | "
                f"val Raw={b_raw:.5f} | [bold green]val Cen={b_cen:.5f}[/bold green] ({time.time()-t0:.1f}s)"
            )
            if score > best_bacc:
                best_bacc = score
                fdir = run_ckpt_dir / f"fold{fold}"
                fdir.mkdir(parents=True, exist_ok=True)
                model.backbone.save_pretrained(fdir / "lora")
                torch.save({k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}, fdir / "head.pt")
                # Also record full validation-fold predictions using STRICTLY UNSUPERVISED clustering (zero prompt_id peeking!)
                raw_a, _, emb_a = eval_specialist_loader(model, va_all_loader, device, dtype, None, use_center=False)
                if args.in_batch_center:
                    en = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
                    sim_a = 0.65 * (en @ en.T).astype(np.float32) + 0.35 * va_all_lex_sim
                    np.fill_diagonal(sim_a, 1.0)
                    va_cids_a, _ = size_constrained_agglomerative(sim_a, sim_threshold=0.45, max_cluster_size=18)
                    with torch.inference_mode():
                        et = torch.from_numpy(emb_a).to(device)
                        ct = torch.from_numpy(va_cids_a.astype(np.int64)).to(device)
                        lm_a, gs_a = compute_loo_group_mean(et, ct)
                        _, _, cen_out_a, _, _ = model.classify_from_emb(et, loo_group_mean=lm_a, group_sizes=gs_a)
                        cen_a = cen_out_a.float().cpu().numpy()
                else:
                    cen_a = raw_a
                oof_full_raw[va_all_idx] = raw_a
                oof_full_cen[va_all_idx] = cen_a

        console.print(f"[bold cyan]Fold {fold} Best {args.group} BAcc: {best_bacc:.5f}[/bold cyan]")
        del model, peft_base, base, optimizer, scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(target_folds) == N_FOLDS:
        sub_mask = is_sub_all
        b_raw_all = balanced_accuracy_score(sub_y_all[sub_mask], oof_full_raw[sub_mask].argmax(1))
        b_cen_all = balanced_accuracy_score(sub_y_all[sub_mask], oof_full_cen[sub_mask].argmax(1))
        console.rule(
            f"[bold green]{args.run_name} Full 5-Fold {args.group} OOF: Raw={b_raw_all:.5f} | Cen={b_cen_all:.5f}"
        )
    np.save(OOF_DIR / f"{args.run_name}_full_raw_logits.npy", oof_full_raw)
    np.save(OOF_DIR / f"{args.run_name}_full_cen_logits.npy", oof_full_cen)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", type=str, required=True, choices=list(GROUPS.keys()))
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--stage1-external", type=str, default="")
    p.add_argument("--max-ext-panels", type=int, default=0)
    p.add_argument("--init-from-ckpt", type=str, default="")
    p.add_argument("--max-len", type=int, default=448)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--prompts-per-batch", type=int, default=8)
    p.add_argument("--micro-bs", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--label-smoothing", type=float, default=0.04)
    p.add_argument("--contrastive-w", type=float, default=0.15)
    p.add_argument("--in-batch-center", action="store_true", default=False)
    p.add_argument("--center-alpha", type=float, default=0.85)
    p.add_argument("--grad-ckpt", action="store_true", default=True)
    p.add_argument("--folds", type=str, default="")
    args = p.parse_args()
    train_specialist(args)


if __name__ == "__main__":
    main()
