"""v4 Grandmaster Pure Single-Passage Multi-Depth-Concat LoRA Trainer (Zero Test Clustering!).

Built directly from LB 0.482 forensic findings + Kaggle 0.68-0.73+ single-model architecture benchmarks:
1. 100% Pure Single-Passage Training (ZERO `--in-batch-center`, ZERO prompt-group cheating!).
   - Every gradient step optimizes standalone single-passage Balanced Accuracy.
   - Validation & checkpoint selection use STRICT single-passage OOF Balanced Accuracy on frozen
     prompt-grouped folds (tracks real Public LB within ~0.015-0.025!).
2. 8-Depth Concatenated LayerNorm Head (`(B, H * 8) -> Multi-Sample Dropout -> Linear(H*8, 18)`):
   - Instead of collapsing shallow (L3/L6 punctuation/style) and deep (L24/L36 semantics) layers via
     a weighted sum, concatenates per-depth LayerNorm representations so the classifier assigns
     independent weights to every neuron at every depth!
3. Supports TWO proven pooling modes (`--pool-mode`):
   - `mean_no_bos`: Masks token 0 (causal LLM attention sink!) and mean-pools tokens 1..L-1 across all
     8 depths (optimal for base causal LMs: Qwen3-14B-Base, Gemma-2-9B, GLM-4-9B, Llama-3.1-8B).
   - `last_token`: Prepends `--instruct-prefix`, appends EOS token, and pools the last non-pad token
     at all 8 depths with L2-norm on final depth (matches the 0.679 Qwen3-Embedding-8B recipe!).
4. Optional `--keep-layers K` truncation (e.g. `keep=28` on 40-layer Qwen3-14B-Base -> 30% faster
   Colab training AND 30% faster / 7.5 GiB lighter Kaggle 2xT4 inference!).
5. Sample-weighted (`match_weight`) + inverse-class-frequency balanced loss for Stage-1 pre-finetuning
   on 163k clean Open Pool v20 passages (`ext_single_v4.parquet`), followed by 5-fold Stage-2
   calibration on official `train.csv`.
6. Saves `meta.json` alongside `lora/` + `head.pt` so Kaggle inference loads the exact architecture
   (tap_layers, keep_layers, pool_mode, instruct_prefix, max_len) with zero risk of mismatch!
"""

from __future__ import annotations

import argparse
import gc
import json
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.config import N_FOLDS, OUTPUTS_DIR, SEED, find_data_file
from src.validation import FOLDS_PATH, LABEL_MAP_PATH

console = Console()
OOF_DIR = OUTPUTS_DIR / "oof"
CKPT_DIR = OUTPUTS_DIR / "checkpoints"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_lora_targets(base: nn.Module) -> list[str]:
    linear_names = {n.split(".")[-1] for n, m in base.named_modules() if isinstance(m, nn.Linear)}
    candidates = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj"]
    targets = [t for t in candidates if t in linear_names]
    assert targets, f"Could not detect LoRA target modules from {sorted(linear_names)[:20]}"
    return targets


def truncate_backbone_layers(base: nn.Module, keep_layers: int) -> int:
    """Optionally truncate top transformer blocks for faster training & lighter Kaggle inference."""
    total = int(base.config.num_hidden_layers)
    if keep_layers <= 0 or keep_layers >= total:
        return total
    base.layers = nn.ModuleList(list(base.layers)[:keep_layers])
    base.config.num_hidden_layers = keep_layers
    return keep_layers


def compute_tap_layers(num_layers: int, n_taps: int = 8) -> list[int]:
    """8 strategic depths spanning early style layers (8%) through top kept layer (100%)."""
    fracs = [0.08, 0.17, 0.25, 0.35, 0.50, 0.67, 0.83, 1.00][:n_taps]
    taps = sorted({max(1, min(num_layers, int(round(f * num_layers)))) for f in fracs})
    return taps


class SinglePassageDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray,
        lab_labels: np.ndarray,
        weights: np.ndarray,
        tokenizer,
        max_len: int,
        instruct_prefix: str = "",
        append_eos: bool = False,
    ):
        if instruct_prefix:
            proc_texts = [instruct_prefix + t for t in texts]
        else:
            proc_texts = texts
        eff_max = max_len - 1 if append_eos else max_len
        enc = tokenizer(proc_texts, truncation=True, max_length=eff_max, padding=False)
        eos_id = tokenizer.eos_token_id
        self.input_ids = []
        for ids in enc["input_ids"]:
            if append_eos and eos_id is not None and (len(ids) == 0 or ids[-1] != eos_id):
                ids = ids + [eos_id]
            self.input_ids.append(ids)
        self.labels = labels.astype(np.int64)
        self.lab_labels = lab_labels.astype(np.int64)
        self.weights = weights.astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "label": int(self.labels[idx]),
            "lab_label": int(self.lab_labels[idx]),
            "weight": float(self.weights[idx]),
        }


def make_single_collate(pad_token_id: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        max_len = ((max_len + 7) // 8) * 8
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[i, :L] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": torch.tensor([x["label"] for x in batch], dtype=torch.long),
            "lab_labels": torch.tensor([x["lab_label"] for x in batch], dtype=torch.long),
            "weights": torch.tensor([x["weight"] for x in batch], dtype=torch.float32),
        }

    return collate


class MultiDepthConcatLoRAClassifier(nn.Module):
    """8-Depth Concatenated LayerNorm Classifier (`(B, H * K) -> Multi-Sample Dropout -> Linear`)."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        num_layers: int,
        n_classes: int,
        n_labs: int,
        pool_mode: str = "mean_no_bos",
        tap_layers: list[int] | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pool_mode = pool_mode
        self.tap_layers = tap_layers if tap_layers is not None else compute_tap_layers(num_layers)
        self.k_taps = len(self.tap_layers)
        self.concat_dim = hidden_size * self.k_taps

        self.depth_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in self.tap_layers])
        self.dropouts = nn.ModuleList([nn.Dropout(0.10 + 0.05 * i) for i in range(5)])
        self.cls_head = nn.Linear(self.concat_dim, n_classes)
        self.lab_head = nn.Linear(self.concat_dim, n_labs)

    def pool_hidden(self, h: torch.Tensor, attention_mask: torch.Tensor, is_last_depth: bool = False) -> torch.Tensor:
        """Pool a single layer tensor `h` (B, T, H) -> (B, H) in fp32."""
        hf = h.float()
        if self.pool_mode == "last_token":
            pos = (attention_mask.sum(dim=1) - 1).clamp(min=0)
            b_idx = torch.arange(hf.size(0), device=hf.device)
            p = hf[b_idx, pos]
            if is_last_depth:
                p = F.normalize(p, p=2, dim=-1)
            return p
        # Default: mean_no_bos (mask token 0 attention sink if length > 1)
        m = attention_mask.clone().float()
        if m.size(1) > 1:
            has_gt1 = m.sum(dim=1) > 1.5
            m[has_gt1, 0] = 0.0
        m = m.unsqueeze(-1)
        return (hf * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    def forward_from_tapped(self, tapped_dict: dict[int, torch.Tensor], attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Classify directly from hooked tapped layers dict `{L: (B, T, H)}` (zero hidden-state VRAM!)."""
        parts = []
        for idx, (ln, L) in enumerate(zip(self.depth_norms, self.tap_layers)):
            p = self.pool_hidden(tapped_dict[L], attention_mask, is_last_depth=(idx == self.k_taps - 1))
            parts.append(ln(p))
        feat = torch.cat(parts, dim=-1)
        cls_logits = sum(self.cls_head(d(feat)) for d in self.dropouts) / len(self.dropouts)
        lab_logits = sum(self.lab_head(d(feat)) for d in self.dropouts) / len(self.dropouts)
        return cls_logits, lab_logits

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        tapped = {L: out.hidden_states[L] for L in self.tap_layers}
        return self.forward_from_tapped(tapped, attention_mask)


def eval_single_loader(
    model: MultiDepthConcatLoRAClassifier,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
) -> np.ndarray:
    model.eval()
    preds = []
    with torch.inference_mode():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            msk = batch["attention_mask"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=dtype):
                cls_out, _ = model(ids, msk)
            preds.append(cls_out.float().cpu().numpy())
    return np.vstack(preds)


def save_ckpt(model: MultiDepthConcatLoRAClassifier, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(out_dir / "lora")
    head_state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
    torch.save(head_state, out_dir / "head.pt")
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def train_single_v4(args: argparse.Namespace) -> None:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    has_native_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if has_native_bf16 else (torch.float16 if device.type in ("cuda", "mps") else torch.float32)

    # Fix bash literal "\\n" -> real newline "\n" for Qwen3-Embedding instruction prompts!
    args.instruct_prefix = args.instruct_prefix.replace("\\n", "\n")
    use_grad_ckpt = bool(args.grad_ckpt and not args.no_grad_ckpt)
    dl_kw = {"num_workers": 2, "pin_memory": True} if device.type == "cuda" else {}
    load_kw = {"dtype": dtype}
    if args.attn_impl:
        load_kw["attn_implementation"] = args.attn_impl

    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    model_to_idx = dict(zip(label_map["model"], label_map["label_idx"]))
    model_to_lab = dict(zip(label_map["model"], pd.factorize(label_map["lab"])[0]))
    n_classes = len(label_map)
    n_labs = label_map["lab"].nunique()

    texts_all = train_df["text"].astype(str).tolist()
    y_all = folds_df["label_idx"].to_numpy(dtype=np.int64)
    lab_all = np.array([model_to_lab[m] for m in folds_df["model"]], dtype=np.int64)
    folds_all = folds_df["fold"].to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    collate_fn = make_single_collate(tokenizer.pad_token_id)

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    run_ckpt_dir = CKPT_DIR / args.run_name
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # =================== STAGE 1: Shared Single-Passage External Pre-Finetuning ===================
    if args.stage1_external:
        ext_df = pd.read_parquet(args.stage1_external)
        ext_df = ext_df[ext_df["model"].isin(model_to_idx)].reset_index(drop=True)
        if args.max_ext_rows > 0 and len(ext_df) > args.max_ext_rows:
            ext_df = ext_df.sample(n=args.max_ext_rows, random_state=SEED).reset_index(drop=True)

        ext_y = np.array([model_to_idx[m] for m in ext_df["model"]], dtype=np.int64)
        ext_lab = np.array([model_to_lab[m] for m in ext_df["model"]], dtype=np.int64)
        # Inverse class-frequency * match_weight so rare classes (qwen3.8-max, gemini-3.7-flash) get equal BA gradient!
        cls_cnts = np.bincount(ext_y, minlength=n_classes).astype(np.float32)
        cls_inv = (cls_cnts.mean() / np.clip(cls_cnts, 1.0, None)).clip(0.5, 2.5)
        mw = ext_df["match_weight"].to_numpy(dtype=np.float32) if "match_weight" in ext_df.columns else np.ones(len(ext_df), dtype=np.float32)
        ext_w = (mw * cls_inv[ext_y]).astype(np.float32)
        ext_w /= ext_w.mean()

        console.rule(
            f"[bold magenta]v4 Single-Passage Stage-1: {args.run_name} | {len(ext_df):,} rows | "
            f"pool={args.pool_mode} | keep_layers={args.keep_layers or 'ALL'}"
        )
        tr_ds = SinglePassageDataset(
            ext_df["text"].astype(str).tolist(), ext_y, ext_lab, ext_w, tokenizer,
            args.max_len, instruct_prefix=args.instruct_prefix, append_eos=args.append_eos
        )
        tr_loader = DataLoader(tr_ds, batch_size=args.micro_bs, shuffle=True, drop_last=True, collate_fn=collate_fn, **dl_kw)

        va0_idx = np.where(folds_all == 0)[0]
        va0_ds = SinglePassageDataset(
            [texts_all[i] for i in va0_idx], y_all[va0_idx], lab_all[va0_idx], np.ones(len(va0_idx), dtype=np.float32),
            tokenizer, args.max_len, instruct_prefix=args.instruct_prefix, append_eos=args.append_eos
        )
        va0_loader = DataLoader(va0_ds, batch_size=args.micro_bs * 2, shuffle=False, collate_fn=collate_fn, **dl_kw)

        base = AutoModel.from_pretrained(args.model, **load_kw)
        eff_layers = truncate_backbone_layers(base, args.keep_layers)
        if use_grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.config.use_cache = False
        targets = detect_lora_targets(base)
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias="none", target_modules=targets)
        peft_base = get_peft_model(base, lcfg)
        tap_layers = compute_tap_layers(eff_layers)
        model = MultiDepthConcatLoRAClassifier(
            peft_base, base.config.hidden_size, eff_layers, n_classes, n_labs,
            pool_mode=args.pool_mode, tap_layers=tap_layers
        ).to(device)
        meta = {
            "model": args.model,
            "keep_layers": eff_layers,
            "tap_layers": tap_layers,
            "pool_mode": args.pool_mode,
            "instruct_prefix": args.instruct_prefix,
            "append_eos": bool(args.append_eos),
            "max_len": int(args.max_len),
        }
        console.print(f"  Backbone kept {eff_layers} layers | tap_layers={tap_layers} | concat_dim={model.concat_dim}")

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." in n]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." not in n]
        optimizer = torch.optim.AdamW(
            [{"params": lora_params, "lr": args.lr}, {"params": head_params, "lr": args.lr * 3.0}],
            weight_decay=args.weight_decay,
        )
        opt_steps_per_ep = math.ceil(len(tr_loader) / args.grad_accum)
        total_opt_steps = opt_steps_per_ep * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_opt_steps * 0.06), total_opt_steps)

        best_bacc = -1.0
        eval_every = max(1, opt_steps_per_ep // 3)
        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            t0 = time.time()
            opt_step = 0
            loss_acc = 0.0
            for step, batch in enumerate(tr_loader, 1):
                ids = batch["input_ids"].to(device)
                msk = batch["attention_mask"].to(device)
                lbl = batch["labels"].to(device)
                llbl = batch["lab_labels"].to(device)
                w = batch["weights"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=dtype):
                    cls_out, lab_out = model(ids, msk)
                    loss_ce = (F.cross_entropy(cls_out, lbl, reduction="none", label_smoothing=args.label_smoothing) * w).mean()
                    loss_lab = (F.cross_entropy(lab_out, llbl, reduction="none", label_smoothing=0.02) * w).mean()
                    loss = (loss_ce + 0.10 * loss_lab) / args.grad_accum
                loss.backward()
                loss_acc += loss.item()

                if step % args.grad_accum == 0 or step == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    opt_step += 1

                    if opt_step % 250 == 0 and opt_step % eval_every != 0 and step != len(tr_loader):
                        sps = (opt_step * args.micro_bs * args.grad_accum) / max(time.time() - t0, 1e-3)
                        console.print(
                            f"    [dim]Ep {epoch}/{args.epochs} step {opt_step}/{opt_steps_per_ep} | "
                            f"loss={loss_acc/opt_step:.4f} | {sps:.1f} rows/s ({time.time()-t0:.0f}s)[/dim]"
                        )

                    if opt_step % eval_every == 0 or step == len(tr_loader):
                        va_lg = eval_single_loader(model, va0_loader, device, dtype)
                        bacc = float(balanced_accuracy_score(y_all[va0_idx], va_lg.argmax(1)))
                        console.print(
                            f"  Stage1 Ep {epoch}/{args.epochs} step {opt_step}/{opt_steps_per_ep} | "
                            f"loss={loss_acc/opt_step:.4f} | [bold green]Official Fold0 Single-Passage BAcc={bacc:.5f}[/bold green] ({time.time()-t0:.0f}s)"
                        )
                        if bacc > best_bacc:
                            best_bacc = bacc
                            save_ckpt(model, run_ckpt_dir / "stage1_best", meta)
                            console.print(f"    Saved new Stage-1 best ({best_bacc:.5f}) -> {run_ckpt_dir / 'stage1_best'}")
                        model.train()

        console.rule(f"[bold green]v4 Single-Passage Stage-1 Complete! Best Official Fold0 BAcc = {best_bacc:.5f}")
        return

    # =================== STAGE 2: 5-Fold Official Calibration (Zero Clustering!) ===================
    init_meta = {}
    if args.init_from_ckpt and (Path(args.init_from_ckpt) / "meta.json").exists():
        init_meta = json.load(open(Path(args.init_from_ckpt) / "meta.json"))
    keep_layers = int(init_meta.get("keep_layers", args.keep_layers))
    pool_mode = str(init_meta.get("pool_mode", args.pool_mode))
    instruct_prefix = str(init_meta.get("instruct_prefix", args.instruct_prefix))
    append_eos = bool(init_meta.get("append_eos", args.append_eos))
    max_len = int(init_meta.get("max_len", args.max_len))

    oof_logits = np.zeros((len(y_all), n_classes), dtype=np.float32)
    target_folds = [int(x) for x in args.folds.split(",") if x.strip()] if args.folds else list(range(N_FOLDS))

    for fold in target_folds:
        console.rule(f"[bold cyan]v4 Single-Passage Stage-2 Fold {fold}/{N_FOLDS - 1}: {args.run_name}")
        tr_idx = np.where(folds_all != fold)[0]
        va_idx = np.where(folds_all == fold)[0]

        tr_ds = SinglePassageDataset(
            [texts_all[i] for i in tr_idx], y_all[tr_idx], lab_all[tr_idx], np.ones(len(tr_idx), dtype=np.float32),
            tokenizer, max_len, instruct_prefix=instruct_prefix, append_eos=append_eos
        )
        va_ds = SinglePassageDataset(
            [texts_all[i] for i in va_idx], y_all[va_idx], lab_all[va_idx], np.ones(len(va_idx), dtype=np.float32),
            tokenizer, max_len, instruct_prefix=instruct_prefix, append_eos=append_eos
        )
        tr_loader = DataLoader(tr_ds, batch_size=args.micro_bs, shuffle=True, drop_last=False, collate_fn=collate_fn, **dl_kw)
        va_loader = DataLoader(va_ds, batch_size=args.micro_bs * 2, shuffle=False, collate_fn=collate_fn, **dl_kw)

        base = AutoModel.from_pretrained(args.model, **load_kw)
        eff_layers = truncate_backbone_layers(base, keep_layers)
        if use_grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.config.use_cache = False

        if args.init_from_ckpt:
            peft_base = PeftModel.from_pretrained(base, str(Path(args.init_from_ckpt) / "lora"), is_trainable=True)
        else:
            targets = detect_lora_targets(base)
            lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias="none", target_modules=targets)
            peft_base = get_peft_model(base, lcfg)

        tap_layers = init_meta.get("tap_layers", compute_tap_layers(eff_layers))
        model = MultiDepthConcatLoRAClassifier(
            peft_base, base.config.hidden_size, eff_layers, n_classes, n_labs,
            pool_mode=pool_mode, tap_layers=tap_layers
        ).to(device)
        if args.init_from_ckpt:
            head_state = torch.load(Path(args.init_from_ckpt) / "head.pt", map_location="cpu", weights_only=True)
            missing, unexpected = model.load_state_dict(head_state, strict=False)
            assert not unexpected, f"Unexpected keys in head.pt: {unexpected}"

        meta = {
            "model": args.model,
            "keep_layers": eff_layers,
            "tap_layers": tap_layers,
            "pool_mode": pool_mode,
            "instruct_prefix": instruct_prefix,
            "append_eos": append_eos,
            "max_len": max_len,
        }

        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." in n]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone." not in n]
        optimizer = torch.optim.AdamW(
            [{"params": lora_params, "lr": args.lr}, {"params": head_params, "lr": args.lr * 3.0}],
            weight_decay=args.weight_decay,
        )
        opt_steps_per_ep = math.ceil(len(tr_loader) / args.grad_accum)
        total_opt_steps = opt_steps_per_ep * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_opt_steps * 0.10), total_opt_steps)

        best_bacc = -1.0
        best_va_lg = None
        # Evaluate zero-shot Stage-1 before Stage-2 epoch 1 as sanity baseline
        if args.init_from_ckpt:
            va0 = eval_single_loader(model, va_loader, device, dtype)
            b0 = float(balanced_accuracy_score(y_all[va_idx], va0.argmax(1)))
            console.print(f"  Fold {fold} | Ep 00 (Stage-1 init) | val Single-Passage BAcc={b0:.5f}")
            best_bacc = b0
            best_va_lg = va0
            save_ckpt(model, run_ckpt_dir / f"fold{fold}", meta)

        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()
            t0 = time.time()
            loss_sum = 0.0
            opt_steps = 0
            for step, batch in enumerate(tr_loader, 1):
                ids = batch["input_ids"].to(device)
                msk = batch["attention_mask"].to(device)
                lbl = batch["labels"].to(device)
                llbl = batch["lab_labels"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=dtype):
                    cls_out, lab_out = model(ids, msk)
                    loss = (
                        F.cross_entropy(cls_out, lbl, label_smoothing=args.label_smoothing)
                        + 0.10 * F.cross_entropy(lab_out, llbl, label_smoothing=0.02)
                    ) / args.grad_accum
                loss.backward()
                loss_sum += loss.item()
                if step % args.grad_accum == 0 or step == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    opt_steps += 1

            va_lg = eval_single_loader(model, va_loader, device, dtype)
            bacc = float(balanced_accuracy_score(y_all[va_idx], va_lg.argmax(1)))
            console.print(
                f"  Fold {fold} | Ep {epoch:02d}/{args.epochs} | loss={loss_sum/max(opt_steps,1):.4f} | "
                f"[bold green]val Single-Passage BAcc={bacc:.5f}[/bold green] ({time.time()-t0:.1f}s)"
            )
            if args.save_last_epoch:
                if epoch == args.epochs:
                    best_bacc = bacc
                    best_va_lg = va_lg
                    save_ckpt(model, run_ckpt_dir / f"fold{fold}", meta)
            elif bacc > best_bacc:
                best_bacc = bacc
                best_va_lg = va_lg
                save_ckpt(model, run_ckpt_dir / f"fold{fold}", meta)

        oof_logits[va_idx] = best_va_lg
        console.print(f"[bold cyan]Fold {fold} Best Single-Passage BAcc: {best_bacc:.5f}[/bold cyan]")
        del model, peft_base, base, optimizer, scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(target_folds) == N_FOLDS:
        full_bacc = balanced_accuracy_score(y_all, oof_logits.argmax(1))
        console.rule(f"[bold green]{args.run_name} Full 5-Fold Single-Passage OOF BAcc = {full_bacc:.5f}")
    np.save(OOF_DIR / f"{args.run_name}_logits.npy", oof_logits)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--stage1-external", type=str, default="")
    p.add_argument("--max-ext-rows", type=int, default=0)
    p.add_argument("--init-from-ckpt", type=str, default="")
    p.add_argument("--keep-layers", type=int, default=0, help="Truncate top layers (0=keep all; e.g. 28 on 40L 14B)")
    p.add_argument("--pool-mode", type=str, default="mean_no_bos", choices=["mean_no_bos", "last_token"])
    p.add_argument("--instruct-prefix", type=str, default="")
    p.add_argument("--append-eos", action="store_true", default=False)
    p.add_argument("--max-len", type=int, default=448)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--micro-bs", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--grad-ckpt", action="store_true", default=True)
    p.add_argument("--no-grad-ckpt", action="store_true", default=False, help="Disable grad ckpt on 80GB H100 for ~1.5x speedup")
    p.add_argument("--attn-impl", type=str, default="", help="Optional attention impl (e.g. flash_attention_2 or sdpa)")
    p.add_argument("--save-last-epoch", action="store_true", default=False, help="Save fixed final Stage-2 epoch (zero val-selection bias)")
    p.add_argument("--folds", type=str, default="")
    args = p.parse_args()
    train_single_v4(args)


if __name__ == "__main__":
    main()
