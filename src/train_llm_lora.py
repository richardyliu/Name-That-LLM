"""Step 3B-2: Grandmaster Causal LLM LoRA Fine-Tuning Pipeline (for Colab A100/H100).

Supports any frontier open-weight backbone (all un-gated):
- Qwen/Qwen3-8B-Base / Qwen/Qwen3-14B-Base
- unsloth/gemma-2-9b (Google 256k vocab family — super strong on Gemini siblings!)
- zai-org/GLM-4-9B-0414 (ZAI GLM family — snipes GLM-5.3 vs Claude-Fable triangle!)
- unsloth/Meta-Llama-3.1-8B / unsloth/Mistral-Nemo-Base-2407

Key innovations for Top-10 / Gold performance on 2,699 rows:
1. Per-Layer LayerNorm + 8-Layer Strategic Attention/Mean Pooling (explicitly taps L3/L6
   empirical style peak + upper-mid L25 peak + deep layers without deep-layer norm drowning).
2. Optional `--in-batch-center` (END-TO-END TOPIC-CANCELED LORA — Breakthrough v2!):
   - Computes leave-one-out same-prompt group mean `h_loo_mean` inside each training batch
     (with random partial-cluster subsampling k in [6..18] so it matches partial test clusters!).
   - Feeds `h_tilde = LayerNorm(h_i - alpha * stopgrad(h_loo_mean))` directly into `centered_head`,
     so 100% of LoRA gradients focus purely on model style & sibling nuances instead of topic!
   - Uses two-pass micro-batching so peak VRAM stays tiny even on 14B models!
   - Validation NEVER peeks at ground-truth `prompt_id`: clusters validation passages strictly
     unsupervised (TF-IDF + embedding cosine, max size <= 18) before scoring `centered_head`!
3. Prompt-Grouped Batching + Same-Prompt Hard-Negative Contrastive Loss + Auxiliary 6-Lab Head
   + Multi-Sample Dropout (5x) + Label Smoothing.
4. Saves compact LoRA adapters + head weights + OOF logits (`_logits.npy`, `_raw_logits.npy`)
   + penultimate embeddings (`_emb.npy`) aligned 1:1 with frozen `folds.parquet`.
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
from rich.console import Console
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.clustering import compute_lexical_similarity, size_constrained_agglomerative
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


class PromptGroupBatchSampler(Sampler[list[int]]):
    """Yields batches composed of `prompts_per_batch` prompt groups.
    When `partial_subsample=True`, randomly drops a fraction of passages per prompt (keeping
    k in [6..18]) so the in-batch centered head generalizes seamlessly to partial test clusters.
    """

    def __init__(
        self,
        prompt_ids: np.ndarray,
        prompts_per_batch: int = 1,
        partial_subsample: bool = False,
        seed: int = SEED,
    ):
        self.prompt_to_indices: dict[str, list[int]] = {}
        for idx, pid in enumerate(prompt_ids):
            self.prompt_to_indices.setdefault(str(pid), []).append(idx)
        self.prompts = list(self.prompt_to_indices.keys())
        self.prompts_per_batch = prompts_per_batch
        self.partial_subsample = partial_subsample
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        order = self.prompts.copy()
        rng.shuffle(order)
        for i in range(0, len(order), self.prompts_per_batch):
            chunk = order[i : i + self.prompts_per_batch]
            batch = []
            for pid in chunk:
                idxs = self.prompt_to_indices[pid].copy()
                rng.shuffle(idxs)
                if self.partial_subsample and len(idxs) >= 8 and rng.random() < 0.55:
                    k = rng.randint(6, len(idxs))
                    idxs = idxs[:k]
                batch.extend(idxs)
            yield batch

    def __len__(self) -> int:
        return math.ceil(len(self.prompts) / self.prompts_per_batch)


class LLMTextDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray, lab_labels: np.ndarray, prompt_int_ids: np.ndarray, tokenizer, max_len: int):
        self.encodings = tokenizer(texts, truncation=True, max_length=max_len, padding=False)
        self.labels = labels
        self.lab_labels = lab_labels
        self.prompt_int_ids = prompt_int_ids

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "label": int(self.labels[idx]),
            "lab_label": int(self.lab_labels[idx]),
            "prompt_int": int(self.prompt_int_ids[idx]),
        }


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        max_len = ((max_len + 7) // 8) * 8
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": torch.tensor([x["label"] for x in batch], dtype=torch.long),
            "lab_labels": torch.tensor([x["lab_label"] for x in batch], dtype=torch.long),
            "prompt_ints": torch.tensor([x["prompt_int"] for x in batch], dtype=torch.long),
        }

    return collate


def compute_loo_group_mean(emb: torch.Tensor, group_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute leave-one-out group mean for every sample in `emb` (B, D).
    Returns (loo_mean, group_sizes) where singletons have loo_mean = 0.
    Leave-one-out centering is scale-invariant across partial cluster sizes k in [2..18]!
    """
    B, D = emb.shape
    loo_mean = torch.zeros_like(emb)
    sizes = torch.ones(B, device=emb.device, dtype=emb.dtype)
    for gid in torch.unique(group_ids):
        mask = group_ids == gid
        cnt = int(mask.sum().item())
        sizes[mask] = float(cnt)
        if cnt > 1:
            g_sum = emb[mask].sum(dim=0, keepdim=True)
            loo_mean[mask] = (g_sum - emb[mask]) / float(cnt - 1)
    return loo_mean, sizes


class MultiLayerLoRAClassifier(nn.Module):
    """Causal LLM + LoRA + Per-Layer Normalized 8-Layer Attention/Mean Pooling + Optional Centered Head."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        num_layers: int,
        n_classes: int,
        n_labs: int,
        use_centered_head: bool = False,
        center_alpha: float = 0.85,
    ):
        super().__init__()
        self.backbone = backbone
        self.use_centered_head = use_centered_head
        self.center_alpha = center_alpha

        # Tap 8 layers spanning shallow L3/L6 (empirical style peak!) to upper-mid L25 & deep
        fracs = [0.08, 0.17, 0.28, 0.42, 0.56, 0.70, 0.84, 1.00]
        self.tap_layers = sorted({max(1, min(num_layers, int(round(f * num_layers)))) for f in fracs})
        self.layer_weights = nn.Parameter(torch.zeros(len(self.tap_layers)))
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in self.tap_layers])

        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.Tanh(),
            nn.Linear(hidden_size // 4, 1),
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(0.1 + 0.05 * i) for i in range(5)])
        self.cls_head = nn.Linear(hidden_size * 2, n_classes)
        self.lab_head = nn.Linear(hidden_size * 2, n_labs)
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_size * 2, 512),
            nn.GELU(),
            nn.Linear(512, 256),
        )

        if use_centered_head:
            self.center_norm = nn.LayerNorm(hidden_size * 2)
            self.centered_cls_head = nn.Linear(hidden_size * 2, n_classes)
            self.centered_lab_head = nn.Linear(hidden_size * 2, n_labs)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # Normalize each tapped layer independently so large deep-layer norms don't drown out L3/L6!
        tapped = torch.stack(
            [ln(out.hidden_states[L].float()) for ln, L in zip(self.layer_norms, self.tap_layers)],
            dim=0,
        )  # (K, B, T, H) in fp32
        w = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        seq = (tapped * w).sum(dim=0)

        mask_f = attention_mask.unsqueeze(-1).float()
        mean_p = (seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        attn_scores = self.attn_pool(seq).squeeze(-1)
        attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e4)
        attn_w = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        attn_p = (seq * attn_w).sum(dim=1)

        return self.norm(torch.cat([mean_p, attn_p], dim=-1))

    def classify_from_emb(
        self,
        emb: torch.Tensor,
        loo_group_mean: torch.Tensor | None = None,
        group_sizes: torch.Tensor | None = None,
    ):
        cls_logits = sum(self.cls_head(d(emb)) for d in self.dropouts) / len(self.dropouts)
        lab_logits = sum(self.lab_head(d(emb)) for d in self.dropouts) / len(self.dropouts)

        centered_logits = None
        centered_lab_logits = None
        proj_src = emb
        if self.use_centered_head and loo_group_mean is not None:
            if group_sizes is not None:
                # Smoothly ramp centering strength for small clusters; 0 for singletons
                eff_alpha = self.center_alpha * torch.clamp((group_sizes - 1.0) / 5.0, 0.0, 1.0).unsqueeze(-1)
            else:
                eff_alpha = self.center_alpha
            h_tilde = self.center_norm(emb - eff_alpha * loo_group_mean)
            centered_logits = sum(self.centered_cls_head(d(h_tilde)) for d in self.dropouts) / len(self.dropouts)
            centered_lab_logits = sum(self.centered_lab_head(d(h_tilde)) for d in self.dropouts) / len(self.dropouts)
            proj_src = h_tilde

        proj = F.normalize(self.proj_head(proj_src), dim=-1)
        return cls_logits, lab_logits, centered_logits, centered_lab_logits, proj

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loo_group_mean: torch.Tensor | None = None,
        group_sizes: torch.Tensor | None = None,
    ):
        emb = self.encode(input_ids, attention_mask)
        cls_logits, lab_logits, centered_logits, centered_lab_logits, proj = self.classify_from_emb(
            emb, loo_group_mean=loo_group_mean, group_sizes=group_sizes
        )
        return cls_logits, lab_logits, emb, proj, centered_logits, centered_lab_logits


def same_prompt_contrastive_loss(
    proj: torch.Tensor,
    labels: torch.Tensor,
    prompt_ints: torch.Tensor,
    temperature: float = 0.15,
) -> torch.Tensor:
    sim = (proj @ proj.T) / temperature
    B = proj.size(0)
    eye_mask = torch.eye(B, device=proj.device, dtype=torch.bool)
    sim = sim.masked_fill(eye_mask, -1e4)

    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye_mask)
    if not pos_mask.any():
        return proj.new_tensor(0.0)

    same_prompt_neg = (prompt_ints.unsqueeze(0) == prompt_ints.unsqueeze(1)) & (~pos_mask) & (~eye_mask)
    sim = sim + 0.5 * same_prompt_neg.float()

    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos_mask.sum(dim=1).clamp(min=1)
    has_pos = pos_mask.any(dim=1)
    loss_per_row = -(log_prob * pos_mask.float()).sum(dim=1) / pos_cnt
    return loss_per_row[has_pos].mean()


def load_init_checkpoint(model: MultiLayerLoRAClassifier, ckpt_dir: Path) -> None:
    """Load Stage-1 LoRA adapter weights and classification/pooling head into a fresh model."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    lora_dir = ckpt_dir / "lora"
    sf_path = lora_dir / "adapter_model.safetensors"
    bin_path = lora_dir / "adapter_model.bin"
    if sf_path.exists():
        adapter_state = load_file(str(sf_path), device="cpu")
    elif bin_path.exists():
        adapter_state = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter weights found in {lora_dir}")
    set_peft_model_state_dict(model.backbone, adapter_state)

    head_path = ckpt_dir / "head.pt"
    if head_path.exists():
        head_state = torch.load(head_path, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(head_state, strict=False)
        console.print(f"[green]Initialized from Stage-1 ckpt:[/green] {ckpt_dir} (head keys loaded, unexpected={len(unexpected)})")


def run_stage1_external(args) -> None:
    """Stage 1: Shared External Pre-Finetuning on curated route-verified external panels.
    Trained ONCE (zero official train.csv rows!) and evaluated every half-epoch strictly on
    official Fold 0 to select the strongest domain-ready LoRA checkpoint for Stage-2 5-fold calibration.
    """
    from peft import LoraConfig, get_peft_model

    seed_everything(SEED)
    run_ckpt_dir = CKPT_DIR / args.run_name / "stage1_best"
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) or device.type == "mps" else torch.float16
    console.rule(f"[bold magenta]STAGE-1 EXTERNAL PRE-FINETUNING: {args.model} ({args.run_name}) on {device}")

    ext_df = pd.read_parquet(args.stage1_external)
    if args.max_ext_panels > 0:
        keep_p = ext_df["prompt_id"].unique()[: args.max_ext_panels]
        ext_df = ext_df[ext_df["prompt_id"].isin(keep_p)].reset_index(drop=True)

    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    n_classes = len(label_map)
    model_to_idx = dict(zip(label_map["model"], label_map["label_idx"]))
    model_to_lab = dict(zip(label_map["model"], label_map["lab"]))
    labs = sorted(label_map["lab"].unique().tolist())
    lab_to_idx = {l: i for i, l in enumerate(labs)}

    # External training arrays
    ext_texts = ext_df["text"].astype(str).tolist()
    ext_y = ext_df["model"].map(model_to_idx).to_numpy(dtype=np.int64)
    ext_lab = ext_df["model"].map(lambda m: lab_to_idx[model_to_lab[m]]).to_numpy(dtype=np.int64)
    ext_pids = ext_df["prompt_id"].astype(str).to_numpy()
    ext_uniq_p = sorted(ext_df["prompt_id"].astype(str).unique().tolist())
    ext_p2i = {p: i for i, p in enumerate(ext_uniq_p)}
    ext_pints = np.array([ext_p2i[p] for p in ext_pids], dtype=np.int64)

    # Official Fold 0 as strictly untouched validation monitor!
    va_idx = np.where(folds_df["fold"].to_numpy() == 0)[0]
    va_texts = [train_df["text"].iloc[i] for i in va_idx]
    va_y = folds_df["label_idx"].to_numpy()[va_idx]
    va_lab = folds_df["lab"].map(lab_to_idx).to_numpy()[va_idx]
    va_pints = np.zeros(len(va_idx), dtype=np.int64)
    va_lex_sim = compute_lexical_similarity(va_texts)

    console.print(f"External train: {len(ext_df):,} rows ({len(ext_uniq_p):,} panels) | Official Val Fold 0: {len(va_idx)} rows")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    collate_fn = make_collate_fn(tokenizer.pad_token_id)

    tr_ds = LLMTextDataset(ext_texts, ext_y, ext_lab, ext_pints, tokenizer, args.max_len)
    va_ds = LLMTextDataset(va_texts, va_y, va_lab, va_pints, tokenizer, args.max_len)

    batch_sampler = PromptGroupBatchSampler(
        ext_pids, prompts_per_batch=args.prompts_per_batch, partial_subsample=args.in_batch_center, seed=SEED
    )
    tr_loader = DataLoader(tr_ds, batch_sampler=batch_sampler, collate_fn=collate_fn, num_workers=2, pin_memory=(device.type == "cuda"))
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=(device.type == "cuda"))

    base = AutoModel.from_pretrained(args.model, dtype=dtype, low_cpu_mem_usage=True)
    if args.grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    cand_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj"}
    present_targets = sorted({n.split(".")[-1] for n, _ in base.named_modules() if n.split(".")[-1] in cand_targets})
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias="none", target_modules=present_targets)
    peft_base = get_peft_model(base, lora_cfg)
    model = MultiLayerLoRAClassifier(
        peft_base,
        hidden_size=base.config.hidden_size,
        num_layers=base.config.num_hidden_layers,
        n_classes=n_classes,
        n_labs=len(labs),
        use_centered_head=args.in_batch_center,
        center_alpha=args.center_alpha,
    ).to(device)

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.lr * 3.0, "weight_decay": args.weight_decay},
        ]
    )
    total_steps = len(tr_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.08), total_steps)
    eval_every = max(1, len(tr_loader) // 2)  # Evaluate every 0.5 epoch!

    best_bacc = -1.0

    def eval_official_fold0(tag_str: str) -> float:
        nonlocal best_bacc
        model.eval()
        va_raw_list, va_emb_list = [], []
        with torch.inference_mode():
            for vb in va_loader:
                ids = vb["input_ids"].to(device)
                msk = vb["attention_mask"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=dtype):
                    cls_out, _, emb, _, _, _ = model(ids, msk)
                va_raw_list.append(cls_out.float().cpu().numpy())
                va_emb_list.append(emb.float().cpu().numpy())
        va_raw_logits = np.vstack(va_raw_list)
        va_emb = np.vstack(va_emb_list)
        bacc_raw = float(balanced_accuracy_score(va_y, va_raw_logits.argmax(1)))

        if args.in_batch_center:
            emb_norm = va_emb / (np.linalg.norm(va_emb, axis=1, keepdims=True) + 1e-8)
            sim_va = 0.65 * (emb_norm @ emb_norm.T).astype(np.float32) + 0.35 * va_lex_sim
            np.fill_diagonal(sim_va, 1.0)
            va_cids, _ = size_constrained_agglomerative(sim_va, sim_threshold=0.45, max_cluster_size=18)
            with torch.inference_mode():
                emb_t = torch.from_numpy(va_emb).to(device)
                cids_t = torch.from_numpy(va_cids).to(device)
                loo_m, gsz = compute_loo_group_mean(emb_t, cids_t)
                _, _, cen_out, _, _ = model.classify_from_emb(emb_t, loo_group_mean=loo_m, group_sizes=gsz)
                va_logits = cen_out.float().cpu().numpy()
            bacc = float(balanced_accuracy_score(va_y, va_logits.argmax(1)))
            console.print(f"[bold magenta]Stage1 {tag_str}[/bold magenta] | Official Fold0 Raw={bacc_raw:.5f} | [bold green]Centered={bacc:.5f}[/bold green]")
        else:
            bacc = bacc_raw
            console.print(f"[bold magenta]Stage1 {tag_str}[/bold magenta] | Official Fold0 BAcc=[bold green]{bacc:.5f}[/bold green]")

        if bacc > best_bacc:
            best_bacc = bacc
            model.backbone.save_pretrained(run_ckpt_dir / "lora")
            head_state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
            torch.save(head_state, run_ckpt_dir / "head.pt")
            console.print(f"  [green]Saved new Stage-1 best ({best_bacc:.5f}) -> {run_ckpt_dir}[/green]")
        model.train()
        return bacc

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(tr_loader, 1):
            optimizer.zero_grad()
            ids = batch["input_ids"].to(device)
            msk = batch["attention_mask"].to(device)
            lbl = batch["labels"].to(device)
            llbl = batch["lab_labels"].to(device)
            pints = batch["prompt_ints"].to(device)
            B = ids.size(0)

            loo_mean_all, gsizes_all = None, None
            if args.in_batch_center:
                emb_chunks = []
                with torch.no_grad():
                    for s in range(0, B, args.micro_bs):
                        e = min(B, s + args.micro_bs)
                        with torch.amp.autocast(device_type=device.type, dtype=dtype):
                            emb_chunks.append(model.encode(ids[s:e], msk[s:e]))
                loo_mean_all, gsizes_all = compute_loo_group_mean(torch.cat(emb_chunks, dim=0), pints)

            n_chunks = math.ceil(B / args.micro_bs)
            step_loss = 0.0
            for s in range(0, B, args.micro_bs):
                e = min(B, s + args.micro_bs)
                lm_c = loo_mean_all[s:e] if loo_mean_all is not None else None
                gs_c = gsizes_all[s:e] if gsizes_all is not None else None
                with torch.amp.autocast(device_type=device.type, dtype=dtype):
                    cls_out, lab_out, _, proj, cen_out, cen_lab_out = model(
                        ids[s:e], msk[s:e], loo_group_mean=lm_c, group_sizes=gs_c
                    )
                    loss_raw = F.cross_entropy(cls_out, lbl[s:e], label_smoothing=args.label_smoothing)
                    loss_lab = F.cross_entropy(lab_out, llbl[s:e], label_smoothing=0.02)
                    loss_con = same_prompt_contrastive_loss(proj, lbl[s:e], pints[s:e])
                    if args.in_batch_center and cen_out is not None:
                        loss_cen = F.cross_entropy(cen_out, lbl[s:e], label_smoothing=args.label_smoothing)
                        loss_cen_lab = F.cross_entropy(cen_lab_out, llbl[s:e], label_smoothing=0.02)
                        loss = (0.75 * loss_cen + 0.25 * loss_raw + 0.12 * loss_cen_lab + 0.05 * loss_lab + args.contrastive_w * loss_con) / n_chunks
                    else:
                        loss = (loss_raw + 0.15 * loss_lab + args.contrastive_w * loss_con) / n_chunks
                loss.backward()
                step_loss += loss.item()

            running_loss += step_loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if step % eval_every == 0 or step == len(tr_loader):
                console.print(f"  Ep {epoch}/{args.epochs} step {step}/{len(tr_loader)} | avg_loss={running_loss/step:.4f} ({time.time()-t0:.0f}s)")
                eval_official_fold0(f"Ep {epoch} step {step}/{len(tr_loader)}")

    console.rule(f"[bold green]Stage-1 Complete! Best Official Fold0 BAcc = {best_bacc:.5f} | Saved -> {run_ckpt_dir}")


def train_llm_lora(args) -> None:
    if args.stage1_external:
        run_stage1_external(args)
        return
    from peft import LoraConfig, get_peft_model

    seed_everything(SEED)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    run_ckpt_dir = CKPT_DIR / args.run_name
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) or device.type == "mps" else torch.float16
    mode_tag = "IN-BATCH LOO-CENTERED (v2)" if args.in_batch_center else "STANDARD"
    console.rule(f"[bold cyan]Training LLM LoRA [{mode_tag}]: {args.model} ({args.run_name}) on {device} ({dtype})")

    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    n_classes = len(label_map)
    labs = sorted(label_map["lab"].unique().tolist())
    lab_to_idx = {l: i for i, l in enumerate(labs)}

    y = folds_df["label_idx"].to_numpy()
    y_lab = folds_df["lab"].map(lab_to_idx).to_numpy()
    folds = folds_df["fold"].to_numpy()
    prompt_ids = folds_df["prompt_id"].to_numpy()
    unique_pids = sorted(folds_df["prompt_id"].unique().tolist())
    pid_to_int = {p: i for i, p in enumerate(unique_pids)}
    prompt_ints = np.array([pid_to_int[p] for p in prompt_ids], dtype=np.int64)
    texts = train_df["text"].tolist()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    collate_fn = make_collate_fn(tokenizer.pad_token_id)

    oof_logits = np.zeros((len(y), n_classes), dtype=np.float32)
    oof_raw_logits = np.zeros((len(y), n_classes), dtype=np.float32)
    oof_emb = None
    target_folds = [int(f) for f in args.folds.split(",")] if args.folds else list(range(N_FOLDS))

    for fold in target_folds:
        seed_everything(SEED + fold)
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_texts = [texts[i] for i in tr_idx]
        va_texts = [texts[i] for i in va_idx]
        tr_ds = LLMTextDataset(tr_texts, y[tr_idx], y_lab[tr_idx], prompt_ints[tr_idx], tokenizer, args.max_len)
        va_ds = LLMTextDataset(va_texts, y[va_idx], y_lab[va_idx], prompt_ints[va_idx], tokenizer, args.max_len)

        # Precompute strictly UNSUPERVISED lexical similarity on val texts (for leak-free val clustering!)
        va_lex_sim = compute_lexical_similarity(va_texts)

        batch_sampler = PromptGroupBatchSampler(
            prompt_ids[tr_idx],
            prompts_per_batch=args.prompts_per_batch,
            partial_subsample=args.in_batch_center,
            seed=SEED + fold,
        )
        tr_loader = DataLoader(tr_ds, batch_sampler=batch_sampler, collate_fn=collate_fn, num_workers=2, pin_memory=(device.type == "cuda"))
        va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=(device.type == "cuda"))

        base = AutoModel.from_pretrained(args.model, dtype=dtype, low_cpu_mem_usage=True)
        if args.grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # Auto-detect linear projection names (handles both separate gate/up_proj and fused gate_up_proj like GLM-4)
        cand_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj"}
        present_targets = sorted({n.split(".")[-1] for n, _ in base.named_modules() if n.split(".")[-1] in cand_targets})
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            target_modules=present_targets,
        )
        peft_base = get_peft_model(base, lora_cfg)
        model = MultiLayerLoRAClassifier(
            peft_base,
            hidden_size=base.config.hidden_size,
            num_layers=base.config.num_hidden_layers,
            n_classes=n_classes,
            n_labs=len(labs),
            use_centered_head=args.in_batch_center,
            center_alpha=args.center_alpha,
        ).to(device)
        if args.init_from_ckpt:
            load_init_checkpoint(model, Path(args.init_from_ckpt))

        head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
        optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": head_params, "lr": args.lr * 3.0, "weight_decay": args.weight_decay},
            ]
        )

        total_steps = len(tr_loader) * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

        best_bacc = -1.0
        best_logits = None
        best_raw_logits = None
        best_emb = None

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            tr_loss = 0.0

            for batch in tr_loader:
                optimizer.zero_grad()
                ids = batch["input_ids"].to(device)
                msk = batch["attention_mask"].to(device)
                lbl = batch["labels"].to(device)
                llbl = batch["lab_labels"].to(device)
                pints = batch["prompt_ints"].to(device)
                B = ids.size(0)

                # Pass 1 (no grad): compute exact detached Leave-One-Out group mean across full prompt group
                loo_mean_all = None
                gsizes_all = None
                if args.in_batch_center:
                    emb_chunks = []
                    with torch.no_grad():
                        for s in range(0, B, args.micro_bs):
                            e = min(B, s + args.micro_bs)
                            with torch.amp.autocast(device_type=device.type, dtype=dtype):
                                emb_chunks.append(model.encode(ids[s:e], msk[s:e]))
                    emb_detached = torch.cat(emb_chunks, dim=0)
                    loo_mean_all, gsizes_all = compute_loo_group_mean(emb_detached, pints)

                # Pass 2 (with grad): micro-batched backprop through centered + raw heads with ZERO extra VRAM!
                n_chunks = math.ceil(B / args.micro_bs)
                step_loss = 0.0
                for s in range(0, B, args.micro_bs):
                    e = min(B, s + args.micro_bs)
                    lm_chunk = loo_mean_all[s:e] if loo_mean_all is not None else None
                    gs_chunk = gsizes_all[s:e] if gsizes_all is not None else None

                    with torch.amp.autocast(device_type=device.type, dtype=dtype):
                        cls_out, lab_out, _, proj, cen_out, cen_lab_out = model(
                            ids[s:e], msk[s:e], loo_group_mean=lm_chunk, group_sizes=gs_chunk
                        )
                        loss_raw = F.cross_entropy(cls_out, lbl[s:e], label_smoothing=args.label_smoothing)
                        loss_lab = F.cross_entropy(lab_out, llbl[s:e], label_smoothing=0.02)
                        loss_con = same_prompt_contrastive_loss(proj, lbl[s:e], pints[s:e])

                        if args.in_batch_center and cen_out is not None:
                            loss_cen = F.cross_entropy(cen_out, lbl[s:e], label_smoothing=args.label_smoothing)
                            loss_cen_lab = F.cross_entropy(cen_lab_out, llbl[s:e], label_smoothing=0.02)
                            loss = (
                                0.75 * loss_cen
                                + 0.25 * loss_raw
                                + 0.12 * loss_cen_lab
                                + 0.05 * loss_lab
                                + args.contrastive_w * loss_con
                            ) / n_chunks
                        else:
                            loss = (loss_raw + 0.15 * loss_lab + args.contrastive_w * loss_con) / n_chunks

                    loss.backward()
                    step_loss += loss.item()

                tr_loss += step_loss
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            # Evaluation (100% leak-free: val clustering is strictly unsupervised!)
            model.eval()
            va_raw_list, va_emb_list = [], []
            with torch.inference_mode():
                for batch in va_loader:
                    ids = batch["input_ids"].to(device)
                    msk = batch["attention_mask"].to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=dtype):
                        cls_out, _, emb, _, _, _ = model(ids, msk)
                    va_raw_list.append(cls_out.float().cpu().numpy())
                    va_emb_list.append(emb.float().cpu().numpy())

            va_raw_logits = np.vstack(va_raw_list)
            va_emb = np.vstack(va_emb_list)
            bacc_raw = float(balanced_accuracy_score(y[va_idx], va_raw_logits.argmax(1)))

            if args.in_batch_center:
                # Strictly unsupervised clustering of val passages using model's own embeddings + lexical TF-IDF
                emb_norm = va_emb / (np.linalg.norm(va_emb, axis=1, keepdims=True) + 1e-8)
                sim_va = 0.65 * (emb_norm @ emb_norm.T).astype(np.float32) + 0.35 * va_lex_sim
                np.fill_diagonal(sim_va, 1.0)
                va_cids, _ = size_constrained_agglomerative(sim_va, sim_threshold=0.45, max_cluster_size=18)

                with torch.inference_mode():
                    emb_t = torch.from_numpy(va_emb).to(device)
                    cids_t = torch.from_numpy(va_cids).to(device)
                    loo_m, gsz = compute_loo_group_mean(emb_t, cids_t)
                    _, _, cen_out, _, _ = model.classify_from_emb(emb_t, loo_group_mean=loo_m, group_sizes=gsz)
                    va_logits = cen_out.float().cpu().numpy()
                bacc = float(balanced_accuracy_score(y[va_idx], va_logits.argmax(1)))
                console.print(
                    f"Fold {fold} | Ep {epoch:02d}/{args.epochs} | loss={tr_loss/len(tr_loader):.4f} | "
                    f"val Raw={bacc_raw:.5f} | [bold green]val Centered={bacc:.5f}[/bold green] ({time.time()-t0:.1f}s)"
                )
            else:
                va_logits = va_raw_logits
                bacc = bacc_raw
                console.print(
                    f"Fold {fold} | Ep {epoch:02d}/{args.epochs} | loss={tr_loss/len(tr_loader):.4f} | "
                    f"val BAcc=[bold green]{bacc:.5f}[/bold green] ({time.time()-t0:.1f}s)"
                )

            if bacc > best_bacc:
                best_bacc = bacc
                best_logits = va_logits
                best_raw_logits = va_raw_logits
                best_emb = va_emb
                if args.save_ckpt:
                    fdir = run_ckpt_dir / f"fold{fold}"
                    fdir.mkdir(parents=True, exist_ok=True)
                    model.backbone.save_pretrained(fdir / "lora")
                    head_state = {
                        k: v.cpu()
                        for k, v in model.state_dict().items()
                        if not k.startswith("backbone.")
                    }
                    torch.save(head_state, fdir / "head.pt")

        oof_logits[va_idx] = best_logits
        oof_raw_logits[va_idx] = best_raw_logits
        if oof_emb is None:
            oof_emb = np.zeros((len(y), best_emb.shape[1]), dtype=np.float16)
        oof_emb[va_idx] = best_emb.astype(np.float16)
        console.print(f"[bold cyan]Fold {fold} Best BAcc: {best_bacc:.5f}[/bold cyan]")

        del model, peft_base, base, optimizer, scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(target_folds) == N_FOLDS:
        full_bacc = balanced_accuracy_score(y, oof_logits.argmax(1))
        console.rule(f"[bold green]{args.run_name} Full 5-Fold OOF BAcc = {full_bacc:.5f}")
    np.save(OOF_DIR / f"{args.run_name}_logits.npy", oof_logits)
    if args.in_batch_center:
        np.save(OOF_DIR / f"{args.run_name}_raw_logits.npy", oof_raw_logits)
    if oof_emb is not None:
        np.save(OOF_DIR / f"{args.run_name}_emb.npy", oof_emb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--run-name", type=str, default="qwen3_8b_base_lora")
    parser.add_argument("--max-len", type=int, default=448)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--prompts-per-batch", type=int, default=2)
    parser.add_argument("--micro-bs", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--contrastive-w", type=float, default=0.15)
    parser.add_argument("--in-batch-center", action="store_true", default=False)
    parser.add_argument("--center-alpha", type=float, default=0.85)
    parser.add_argument("--stage1-external", type=str, default="", help="Path to curated external parquet for Stage-1 shared pre-finetuning")
    parser.add_argument("--max-ext-panels", type=int, default=0, help="Optional cap on number of external panels for faster Stage-1")
    parser.add_argument("--init-from-ckpt", type=str, default="", help="Stage-1 checkpoint dir (lora/ + head.pt) to initialize Stage-2 5-fold calibration")
    parser.add_argument("--grad-ckpt", action="store_true", default=True)
    parser.add_argument("--save-ckpt", action="store_true", default=True)
    parser.add_argument("--folds", type=str, default="")
    args = parser.parse_args()
    train_llm_lora(args)


if __name__ == "__main__":
    main()
