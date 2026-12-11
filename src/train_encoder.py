"""Step 3B-1: Grandmaster Encoder Fine-Tuning Pipeline (DeBERTa-v3-large / ModernBERT-large).

Key competition-specific engineering:
1. Lossless Typography Preservation:
   DeBERTa-v3's SentencePiece tokenizer silently NFKC-normalizes curly quotes (`’`->`'`, `“`->`"`)
   and can drop/merge spaced em-dashes (` — `). We optionally map exact micro-typography tokens
   to dedicated special tokens added to the tokenizer so the encoder sees 100% of surface fingerprints!
2. Multi-Layer Weighted Attention Pooling across ALL encoder hidden layers (captures shallow
   syntactic/rhythmic layers + deep semantic layers).
3. Layer-wise Learning Rate Decay (LLRD=0.90) + Multi-Sample Dropout (5x) + Auxiliary 6-Lab Head
   + Label Smoothing (0.05) + Cosine Schedule — tailored for 2,699-row anti-overfitting.
4. Saves OOF logits, penultimate embeddings (for Level-2 Set Transformer), and fold checkpoints.

Runs on Colab A100/H100 (all 5 folds in ~8 mins) or local MPS.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.config import N_FOLDS, OUTPUTS_DIR, SEED, find_data_file
from src.validation import FOLDS_PATH, LABEL_MAP_PATH

console = Console()
OOF_DIR = OUTPUTS_DIR / "oof"
CKPT_DIR = OUTPUTS_DIR / "checkpoints"

TYPO_SPECIAL_TOKENS = [
    "[SPACED_EM]",
    "[UNSPACED_EM]",
    "[EN_DASH]",
    "[CURLY_OPEN_DQ]",
    "[CURLY_CLOSE_DQ]",
    "[CURLY_OPEN_SQ]",
    "[CURLY_CLOSE_SQ]",
]


def encode_lossless_typography(text: str) -> str:
    """Replace NFKC-vulnerable typography with explicit special tokens before DeBERTa tokenization."""
    s = str(text)
    s = s.replace(" \u2014 ", " [SPACED_EM] ")
    s = s.replace("\u2014", " [UNSPACED_EM] ")
    s = s.replace("\u2013", " [EN_DASH] ")
    s = s.replace("\u201c", " [CURLY_OPEN_DQ] ")
    s = s.replace("\u201d", " [CURLY_CLOSE_DQ] ")
    s = s.replace("\u2018", " [CURLY_OPEN_SQ] ")
    s = s.replace("\u2019", "[CURLY_CLOSE_SQ]")
    return s


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray, lab_labels: np.ndarray, tokenizer, max_len: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding=False,
        )
        self.labels = labels
        self.lab_labels = lab_labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "label": int(self.labels[idx]),
            "lab_label": int(self.lab_labels[idx]),
        }


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_len = ((max_len + 7) // 8) * 8
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        lab_labels = torch.tensor([x["lab_label"] for x in batch], dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attn_mask[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": labels,
            "lab_labels": lab_labels,
        }

    return collate


class MultiLayerAttentionEncoder(nn.Module):
    """Encoder with learnable weighted sum over all hidden layers + attention pooling + MSD."""

    def __init__(self, model_name: str, vocab_size: int, n_classes: int, n_labs: int):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.config.output_hidden_states = True
        self.config.hidden_dropout_prob = 0.1
        self.config.attention_probs_dropout_prob = 0.1
        self.backbone = AutoModel.from_pretrained(model_name, config=self.config)
        self.backbone.resize_token_embeddings(vocab_size)

        h = self.config.hidden_size
        n_layers = self.config.num_hidden_layers + 1
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))

        self.attn_pool = nn.Sequential(
            nn.Linear(h, h // 2),
            nn.Tanh(),
            nn.Linear(h // 2, 1),
        )
        self.norm = nn.LayerNorm(h * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(0.1 + 0.05 * i) for i in range(5)])
        self.cls_head = nn.Linear(h * 2, n_classes)
        self.lab_head = nn.Linear(h * 2, n_labs)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        # Per-layer normalization before weighted sum so shallow stylistic layers aren't drowned out
        all_h = torch.stack(
            [F.layer_norm(h.float(), (h.size(-1),)) for h in out.hidden_states],
            dim=0,
        )  # (L, B, T, H)
        w = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        seq = (all_h * w).sum(dim=0)  # (B, T, H)

        mask_f = attention_mask.unsqueeze(-1).to(seq.dtype)
        # Mean pooling
        mean_p = (seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        # Attention pooling
        attn_scores = self.attn_pool(seq).squeeze(-1)  # (B, T)
        attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e4)
        attn_w = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        attn_p = (seq * attn_w).sum(dim=1)

        emb = self.norm(torch.cat([mean_p, attn_p], dim=-1))  # (B, 2H)

        cls_logits = sum(self.cls_head(d(emb)) for d in self.dropouts) / len(self.dropouts)
        lab_logits = sum(self.lab_head(d(emb)) for d in self.dropouts) / len(self.dropouts)
        return cls_logits, lab_logits, emb


def get_llrd_param_groups(model: MultiLayerAttentionEncoder, lr: float, head_lr: float, weight_decay: float, llrd: float = 0.90):
    no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight", "norm.weight", "norm.bias")
    groups = []

    # Head & pooling parameters
    head_params_d, head_params_nd = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not n.startswith("backbone."):
            if any(nd in n for nd in no_decay):
                head_params_nd.append(p)
            else:
                head_params_d.append(p)
    groups.append({"params": head_params_d, "lr": head_lr, "weight_decay": weight_decay})
    groups.append({"params": head_params_nd, "lr": head_lr, "weight_decay": 0.0})

    # Backbone layers with LLRD
    n_layers = model.config.num_hidden_layers
    layer_buckets: dict[int, tuple[list, list]] = {i: ([], []) for i in range(n_layers + 1)}
    for n, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        lid = 0
        if "embeddings" in n:
            lid = 0
        else:
            for k in range(n_layers):
                if f".layer.{k}." in n or f".layers.{k}." in n:
                    lid = k + 1
                    break
            else:
                lid = n_layers
        bucket = layer_buckets[lid]
        if any(nd in n for nd in no_decay):
            bucket[1].append(p)
        else:
            bucket[0].append(p)

    for lid, (pd_list, pnd_list) in layer_buckets.items():
        layer_lr = lr * (llrd ** (n_layers - lid))
        if pd_list:
            groups.append({"params": pd_list, "lr": layer_lr, "weight_decay": weight_decay})
        if pnd_list:
            groups.append({"params": pnd_list, "lr": layer_lr, "weight_decay": 0.0})

    return groups


def train_encoder(args) -> None:
    seed_everything(SEED)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    run_ckpt_dir = CKPT_DIR / args.run_name
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    console.rule(f"[bold cyan]Training Encoder: {args.model} ({args.run_name}) on {device}")

    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    n_classes = len(label_map)
    labs = sorted(label_map["lab"].unique().tolist())
    lab_to_idx = {l: i for i, l in enumerate(labs)}

    y = folds_df["label_idx"].to_numpy()
    y_lab = folds_df["lab"].map(lab_to_idx).to_numpy()
    folds = folds_df["fold"].to_numpy()

    raw_texts = train_df["text"].tolist()
    texts = [encode_lossless_typography(t) for t in raw_texts] if args.typo_tokens else raw_texts

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.typo_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": TYPO_SPECIAL_TOKENS})
    collate_fn = make_collate_fn(tokenizer.pad_token_id)

    oof_logits = np.zeros((len(y), n_classes), dtype=np.float32)
    oof_emb = None
    target_folds = [int(f) for f in args.folds.split(",")] if args.folds else list(range(N_FOLDS))

    for fold in target_folds:
        seed_everything(SEED + fold)
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_ds = TextDataset([texts[i] for i in tr_idx], y[tr_idx], y_lab[tr_idx], tokenizer, args.max_len)
        va_ds = TextDataset([texts[i] for i in va_idx], y[va_idx], y_lab[va_idx], tokenizer, args.max_len)

        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=(device.type == "cuda"))
        va_loader = DataLoader(va_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=(device.type == "cuda"))

        model = MultiLayerAttentionEncoder(args.model, len(tokenizer), n_classes, len(labs)).to(device)
        param_groups = get_llrd_param_groups(model, lr=args.lr, head_lr=args.lr * 5.0, weight_decay=args.weight_decay, llrd=args.llrd)
        optimizer = torch.optim.AdamW(param_groups)

        total_steps = math.ceil(len(tr_loader) / args.grad_accum) * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

        best_bacc = -1.0
        best_logits = None
        best_emb = None

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            optimizer.zero_grad()
            tr_loss = 0.0

            for step, batch in enumerate(tr_loader, 1):
                ids = batch["input_ids"].to(device)
                msk = batch["attention_mask"].to(device)
                lbl = batch["labels"].to(device)
                llbl = batch["lab_labels"].to(device)

                amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_bf16 or use_fp16)):
                    cls_out, lab_out, _ = model(ids, msk)
                    loss_cls = F.cross_entropy(cls_out, lbl, label_smoothing=args.label_smoothing)
                    loss_lab = F.cross_entropy(lab_out, llbl, label_smoothing=0.02)
                    loss = (loss_cls + 0.15 * loss_lab) / args.grad_accum

                if use_fp16:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                tr_loss += loss.item() * args.grad_accum

                if step % args.grad_accum == 0 or step == len(tr_loader):
                    if use_fp16:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            # Evaluate
            model.eval()
            va_logits_list, va_emb_list = [], []
            with torch.inference_mode():
                for batch in va_loader:
                    ids = batch["input_ids"].to(device)
                    msk = batch["attention_mask"].to(device)
                    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_bf16 or use_fp16)):
                        cls_out, _, emb = model(ids, msk)
                    va_logits_list.append(cls_out.float().cpu().numpy())
                    va_emb_list.append(emb.float().cpu().numpy())

            va_logits = np.vstack(va_logits_list)
            va_emb = np.vstack(va_emb_list)
            bacc = float(balanced_accuracy_score(y[va_idx], va_logits.argmax(1)))
            console.print(
                f"Fold {fold} | Ep {epoch:02d}/{args.epochs} | loss={tr_loss/len(tr_loader):.4f} | "
                f"val BAcc=[bold green]{bacc:.5f}[/bold green] ({time.time()-t0:.1f}s)"
            )

            if bacc > best_bacc:
                best_bacc = bacc
                best_logits = va_logits
                best_emb = va_emb
                if args.save_ckpt:
                    torch.save(model.state_dict(), run_ckpt_dir / f"fold{fold}.pt")

        oof_logits[va_idx] = best_logits
        if oof_emb is None:
            oof_emb = np.zeros((len(y), best_emb.shape[1]), dtype=np.float16)
        oof_emb[va_idx] = best_emb.astype(np.float16)
        console.print(f"[bold cyan]Fold {fold} Best BAcc: {best_bacc:.5f}[/bold cyan]")

        del model, optimizer, scheduler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

    if len(target_folds) == N_FOLDS:
        full_bacc = balanced_accuracy_score(y, oof_logits.argmax(1))
        console.rule(f"[bold green]{args.run_name} Full 5-Fold OOF BAcc = {full_bacc:.5f}")
    np.save(OOF_DIR / f"{args.run_name}_logits.npy", oof_logits)
    if oof_emb is not None:
        np.save(OOF_DIR / f"{args.run_name}_emb.npy", oof_emb)
    tokenizer.save_pretrained(run_ckpt_dir / "tokenizer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="microsoft/deberta-v3-large")
    parser.add_argument("--run-name", type=str, default="deberta_v3_large_typo")
    parser.add_argument("--max-len", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--llrd", type=float, default=0.90)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--typo-tokens", action="store_true", default=False)
    parser.add_argument("--save-ckpt", action="store_true", default=True)
    parser.add_argument("--folds", type=str, default="")
    args = parser.parse_args()
    train_encoder(args)


if __name__ == "__main__":
    main()
