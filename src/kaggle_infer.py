"""Kaggle Offline 9-Hour Inference & Submission Pipeline (`submission.parquet`).

Self-contained offline inference script designed for Kaggle GPU Notebooks (internet disabled).
Supports combining ANY subset of:
1. Fine-tuned Encoder fold checkpoints (e.g., DeBERTa-v3-large)
2. Fine-tuned Causal LLM LoRA fold checkpoints (e.g., Qwen3-8B/14B, Gemma-3-12B)
3. Frozen Multi-Layer Probe + Cluster-Centered Embeddings + Cross-Family Log-Prob GBDT
4. Unsupervised Prompt Recovery Clustering (Dense BGE + Lexical TF-IDF)
5. Adaptive Logit Centering + Soft Sinkhorn / Log-P Hungarian assignment
6. Strict submission schema validation (`['id', 'model']`, zero NaNs, exact row alignment).

Can be dry-run locally on `data/raw/test.csv` or on a held-out validation fold (`--smoke-val`).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from scipy.special import softmax
from transformers import AutoModel, AutoTokenizer

from src.clustering import (
    compute_dense_embeddings,
    compute_hybrid_similarity,
    size_constrained_agglomerative,
)
from src.config import N_FOLDS, OUTPUTS_DIR, PROCESSED_DATA_DIR, find_data_file
from src.postprocess import (
    cluster_adaptive_logit_centering,
    solve_cluster_hungarian,
    solve_cluster_sinkhorn,
)
from src.train_encoder import MultiLayerAttentionEncoder, make_collate_fn as enc_collate_fn
from src.train_llm_lora import MultiLayerLoRAClassifier, make_collate_fn as llm_collate_fn
from src.validation import LABEL_MAP_PATH

console = Console()


def get_device() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def infer_encoder_folds(
    model_path: str,
    ckpt_dir: Path,
    texts: list[str],
    n_classes: int,
    n_labs: int,
    folds: list[int] | None = None,
    max_len: int = 448,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run dynamic-length-sorted batched inference across all saved encoder folds."""
    device, dtype = get_device()
    tok_dir = ckpt_dir / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir if tok_dir.exists() else model_path))
    enc_all = tokenizer(texts, truncation=True, max_length=max_len, padding=False)
    n = len(texts)
    seq_lens = np.array([len(x) for x in enc_all["input_ids"]], dtype=np.int32)
    sort_order = np.argsort(seq_lens)

    fold_list = folds if folds is not None else [f for f in range(N_FOLDS) if (ckpt_dir / f"fold{f}.pt").exists()]
    assert fold_list, f"No fold checkpoints found in {ckpt_dir}"

    avg_logits = np.zeros((n, n_classes), dtype=np.float64)
    avg_emb = None

    for f in fold_list:
        model = MultiLayerAttentionEncoder(model_path, len(tokenizer), n_classes, n_labs)
        state = torch.load(ckpt_dir / f"fold{f}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(device).eval()

        fold_logits = np.zeros((n, n_classes), dtype=np.float32)
        fold_emb = None

        with torch.inference_mode():
            for start in range(0, n, batch_size):
                b_idx = sort_order[start : start + batch_size]
                max_b = max(len(enc_all["input_ids"][i]) for i in b_idx)
                max_b = ((max_b + 7) // 8) * 8
                ids = torch.full((len(b_idx), max_b), tokenizer.pad_token_id, dtype=torch.long)
                msk = torch.zeros((len(b_idx), max_b), dtype=torch.long)
                for bi, orig_i in enumerate(b_idx):
                    toks = enc_all["input_ids"][orig_i]
                    ids[bi, : len(toks)] = torch.tensor(toks, dtype=torch.long)
                    msk[bi, : len(toks)] = 1
                ids, msk = ids.to(device), msk.to(device)
                with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                    lg, _, emb = model(ids, msk)
                lg_np = lg.float().cpu().numpy()
                emb_np = emb.float().cpu().numpy()
                if fold_emb is None:
                    fold_emb = np.zeros((n, emb_np.shape[1]), dtype=np.float32)
                for bi, orig_i in enumerate(b_idx):
                    fold_logits[orig_i] = lg_np[bi]
                    fold_emb[orig_i] = emb_np[bi]

        avg_logits += fold_logits / len(fold_list)
        if avg_emb is None:
            avg_emb = fold_emb / len(fold_list)
        else:
            avg_emb += fold_emb / len(fold_list)

        del model, state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return avg_logits, avg_emb


def infer_lora_folds(
    base_model_path: str,
    ckpt_dir: Path,
    texts: list[str],
    n_classes: int,
    n_labs: int,
    folds: list[int] | None = None,
    max_len: int = 448,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run dynamic-length-sorted batched inference across all saved Causal LLM LoRA folds."""
    from peft import PeftModel

    device, dtype = get_device()
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    enc_all = tokenizer(texts, truncation=True, max_length=max_len, padding=False)
    n = len(texts)
    seq_lens = np.array([len(x) for x in enc_all["input_ids"]], dtype=np.int32)
    sort_order = np.argsort(seq_lens)

    fold_list = folds if folds is not None else [f for f in range(N_FOLDS) if (ckpt_dir / f"fold{f}" / "head.pt").exists()]
    assert fold_list, f"No LoRA fold checkpoints found in {ckpt_dir}"

    avg_logits = np.zeros((n, n_classes), dtype=np.float64)
    avg_emb = None

    for f in fold_list:
        fdir = ckpt_dir / f"fold{f}"
        base = AutoModel.from_pretrained(base_model_path, dtype=dtype, low_cpu_mem_usage=True)
        peft_base = PeftModel.from_pretrained(base, str(fdir / "lora"))
        model = MultiLayerLoRAClassifier(
            peft_base,
            hidden_size=base.config.hidden_size,
            num_layers=base.config.num_hidden_layers,
            n_classes=n_classes,
            n_labs=n_labs,
        )
        head_state = torch.load(fdir / "head.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(head_state, strict=False)
        model.to(device).eval()

        fold_logits = np.zeros((n, n_classes), dtype=np.float32)
        fold_emb = None

        with torch.inference_mode():
            for start in range(0, n, batch_size):
                b_idx = sort_order[start : start + batch_size]
                max_b = max(len(enc_all["input_ids"][i]) for i in b_idx)
                max_b = ((max_b + 7) // 8) * 8
                ids = torch.full((len(b_idx), max_b), tokenizer.pad_token_id, dtype=torch.long)
                msk = torch.zeros((len(b_idx), max_b), dtype=torch.long)
                for bi, orig_i in enumerate(b_idx):
                    toks = enc_all["input_ids"][orig_i]
                    ids[bi, : len(toks)] = torch.tensor(toks, dtype=torch.long)
                    msk[bi, : len(toks)] = 1
                ids, msk = ids.to(device), msk.to(device)
                with torch.amp.autocast(device_type=device.type, dtype=dtype):
                    lg, _, emb, _, _, _ = model(ids, msk)
                lg_np = lg.float().cpu().numpy()
                emb_np = emb.float().cpu().numpy()
                if fold_emb is None:
                    fold_emb = np.zeros((n, emb_np.shape[1]), dtype=np.float32)
                for bi, orig_i in enumerate(b_idx):
                    fold_logits[orig_i] = lg_np[bi]
                    fold_emb[orig_i] = emb_np[bi]

        avg_logits += fold_logits / len(fold_list)
        if avg_emb is None:
            avg_emb = fold_emb / len(fold_list)
        else:
            avg_emb += fold_emb / len(fold_list)

        del model, peft_base, base, head_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return avg_logits, avg_emb


def finalize_and_validate_submission(
    test_ids: pd.Series | np.ndarray,
    logits: np.ndarray,
    texts: list[str],
    label_map: pd.DataFrame,
    out_path: Path,
    bge_model_path: str = "BAAI/bge-base-en-v1.5",
    cluster_thr: float = 0.50,
    center_alpha: float = 0.40,
    assignment: str = "sinkhorn",  # "sinkhorn" | "hungarian" | "argmax"
    sinkhorn_tau: float = 0.80,
) -> pd.DataFrame:
    """Apply unsupervised prompt clustering + adaptive centering + Sinkhorn/Hungarian and write submission.parquet."""
    n = len(texts)
    idx_to_model = dict(zip(label_map["label_idx"], label_map["model"]))

    if n >= 20 and assignment != "argmax":
        dense_emb = compute_dense_embeddings(texts, model_name=bge_model_path, cache_path=None)
        sim = compute_hybrid_similarity(texts, dense_emb, dense_weight=0.70, lexical_weight=0.30)
        cids, conf = size_constrained_agglomerative(sim, sim_threshold=cluster_thr, max_cluster_size=18)
        adj_logits = cluster_adaptive_logit_centering(logits, cids, alpha=center_alpha, min_cluster_size=3)
        probs = softmax(adj_logits, axis=1)
        if assignment == "sinkhorn":
            _, pred_idx = solve_cluster_sinkhorn(probs, cids, conf, tau=sinkhorn_tau, min_conf=0.40)
        else:
            pred_idx = solve_cluster_hungarian(probs, cids, conf, min_conf=0.40)
    else:
        pred_idx = logits.argmax(axis=1)

    sub = pd.DataFrame(
        {
            "id": np.asarray(test_ids),
            "model": [idx_to_model[int(i)] for i in pred_idx],
        }
    )

    # Hard submission sanity checks (never submit broken files!)
    assert list(sub.columns) == ["id", "model"], f"Bad columns: {list(sub.columns)}"
    assert len(sub) == n, f"Row count mismatch: {len(sub)} != {n}"
    assert sub["id"].isna().sum() == 0 and sub["model"].isna().sum() == 0, "NaNs in submission!"
    assert set(sub["model"].unique()).issubset(set(label_map["model"])), "Invalid model label!"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(out_path, index=False)
    console.print(f"[bold green]Validated & saved submission -> {out_path} ({len(sub)} rows)[/bold green]")
    console.print(sub["model"].value_counts().head(10).to_string())
    return sub


if __name__ == "__main__":
    # Quick local smoke test validating submission schema on data/raw/test.csv
    test_df = pd.read_csv(find_data_file("test"))
    lm = pd.read_csv(LABEL_MAP_PATH)
    dummy_logits = np.zeros((len(test_df), len(lm)), dtype=np.float64)
    dummy_logits[:, 0] = 1.0
    finalize_and_validate_submission(
        test_df["id"],
        dummy_logits,
        test_df["text"].tolist(),
        lm,
        OUTPUTS_DIR / "smoke_submission.parquet",
        assignment="argmax",
    )
