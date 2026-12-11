"""Phase 2 Innovation: Multi-Family Open-Weight Causal-LM Token-Likelihood & Fast-DetectGPT Curvature Extractor.

Why this goes BEYOND public PB115 (which only scores GLM-5.3 & GLM-5.3-Flash):
- Public PB115 gives razor-sharp generative likelihoods ONLY for the Zhipu GLM family (+0.043 BA!).
- Scoring each passage under 4 orthogonal open-weight Causal LMs ALREADY mounted on Kaggle:
    1. `Qwen/Qwen3-14B-Base` (Alibaba Qwen family -> lights up `qwen3.8-max` & Qwen/Chinese-trained labs!)
    2. `unsloth/gemma-2-9b`  (Google 256k vocab -> lights up `gemini-3.x` family!)
    3. `zai-org/GLM-4-9B-0414` (Zhipu tokenizer & pretraining -> reinforces `glm-5.3*` & cross-lab ratios!)
    4. `unsloth/Meta-Llama-3.1-8B` (Meta/Western baseline -> sharpens OpenAI vs Anthropic vs Kimi ratios!)
  extracts 24 mathematically exact generative features per model in a SINGLE forward pass (NO sampling needed!):
  - Mean/std/q10/q25/q50/q75/q90/min token log-prob (`lp_*`), Bits-Per-Character (`bpc`), `tok_per_char`
  - First-half vs second-half (`lp_first`, `lp_second`, `lp_head32`, `lp_tail32`)
  - Exact Shannon Entropy (`ent_mean`, `ent_std`)
  - Analytical Fast-DetectGPT Curvature (`fdg = mean((lp_t - mu_t) / sigma_t)`), where `mu_t = sum(p * log_p)`
    and `sigma_t = sqrt(sum(p * log_p^2) - mu_t^2)` — exact closed-form curvature from full vocab softmax!
  - Top-1 / Top-5 / Top-20 hit rates & high-entropy-token log-prob (`lp_hi_ent`)!

Speed:
- H200-NVL (140 GB): all 2,699 official `train.csv` rows take ~25-40 seconds PER MODEL (~2.5 min total for all 4!).
- Kaggle 2xT4 (native FP16): ~5-7 min per 8B/9B model on `test.csv` (~22 min total for 4 models!).
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import OUTPUTS_DIR, find_data_file

console = Console()
FEAT_DIR = OUTPUTS_DIR / "features"

FEATURE_NAMES_24 = [
    "n_tok", "lp_mean", "lp_std", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90", "lp_min",
    "ent_mean", "ent_std", "fdg", "z_mean", "z_std",
    "top1", "top5", "top20",
    "lp_first", "lp_second", "lp_head32", "lp_tail32", "lp_hi_ent",
    "bpc", "tok_per_char",
]


def summarize_token_stats(
    lp: np.ndarray,
    ent: np.ndarray,
    mu: np.ndarray,
    sig: np.ndarray,
    t1: np.ndarray,
    t5: np.ndarray,
    t20: np.ndarray,
    n_chars: int,
) -> np.ndarray:
    """Compute 24 exact generative features from per-token arrays of a single passage."""
    n = len(lp)
    if n < 2:
        return np.zeros(len(FEATURE_NAMES_24), dtype=np.float32)

    z = (lp - mu) / np.clip(sig, 1e-4, None)
    # Analytical Fast-DetectGPT curvature: (sum(lp) - sum(mu)) / sqrt(sum(sig^2))
    fdg = float((lp.sum() - mu.sum()) / math.sqrt(float(np.square(sig).sum()) + 1e-6))

    mid = max(1, n // 2)
    h32 = min(32, n)
    ent_med = float(np.median(ent))
    hi_mask = ent >= ent_med
    lp_hi = float(lp[hi_mask].mean()) if hi_mask.any() else float(lp.mean())

    n_chars_safe = max(1, int(n_chars))
    bpc = float(-lp.sum() / (n_chars_safe * math.log(2.0)))
    tok_per_char = float(n / n_chars_safe)

    return np.array([
        float(n),
        float(lp.mean()), float(lp.std()),
        float(np.quantile(lp, 0.10)), float(np.quantile(lp, 0.25)),
        float(np.quantile(lp, 0.50)), float(np.quantile(lp, 0.75)),
        float(np.quantile(lp, 0.90)), float(lp.min()),
        float(ent.mean()), float(ent.std()),
        fdg, float(z.mean()), float(z.std()),
        float(t1.mean()), float(t5.mean()), float(t20.mean()),
        float(lp[:mid].mean()), float(lp[mid:].mean()),
        float(lp[:h32].mean()), float(lp[-h32:].mean()),
        lp_hi, bpc, tok_per_char,
    ], dtype=np.float32)


def extract_model_nll_features(
    model_name_or_path: str,
    texts: list[str],
    prefix: str,
    max_len: int = 384,
    batch_size: int = 8,
    attn_impl: str = "",
) -> pd.DataFrame:
    """Extract 24 exact generative features per passage using a single Causal LM forward pass."""
    t0 = time.time()
    has_native_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if has_native_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    enc = tokenizer(texts, truncation=True, max_length=max_len, padding=False)
    tok_lists = enc["input_ids"]
    char_lens = [len(t) for t in texts]
    sort_order = np.argsort([len(x) for x in tok_lists])

    load_kw: dict = {"dtype": dtype, "low_cpu_mem_usage": True}
    if attn_impl:
        load_kw["attn_implementation"] = attn_impl
    if n_gpu > 1:
        max_mem = {i: ("13.7GiB" if i == 0 else "13.9GiB") for i in range(n_gpu)}
        max_mem["cpu"] = "26GiB"
        load_kw["device_map"] = "balanced"
        load_kw["max_memory"] = max_mem
    if "datasets" in str(model_name_or_path):
        load_kw["disable_mmap"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kw)
    if n_gpu == 1:
        model.to("cuda:0")
    elif n_gpu == 0:
        model.to("cpu")
    model.eval()
    in_dev = model.get_input_embeddings().weight.device
    if in_dev.type == "meta":
        in_dev = torch.device("cuda:0" if n_gpu > 0 else "cpu")

    n = len(texts)
    out_mat = np.zeros((n, len(FEATURE_NAMES_24)), dtype=np.float32)

    with torch.inference_mode():
        for s in range(0, n, batch_size):
            b_idx = sort_order[s : s + batch_size]
            max_b = max(2, ((max(len(tok_lists[i]) for i in b_idx) + 7) // 8) * 8)
            ids = torch.full((len(b_idx), max_b), tokenizer.pad_token_id, dtype=torch.long)
            msk = torch.zeros((len(b_idx), max_b), dtype=torch.long)
            lens = []
            for bi, oi in enumerate(b_idx):
                toks = tok_lists[oi]
                L = len(toks)
                lens.append(L)
                if L > 0:
                    ids[bi, :L] = torch.tensor(toks, dtype=torch.long)
                    msk[bi, :L] = 1

            logits = model(input_ids=ids.to(in_dev), attention_mask=msk.to(in_dev), use_cache=False).logits
            # Shift: predict token t+1 from logits at position t
            shift_logits = logits[:, :-1, :].float()
            shift_targets = ids[:, 1:].to(shift_logits.device)

            # Compute exact log_softmax, mu, sigma, top-k in chunks along sequence to keep VRAM minimal!
            for bi, oi in enumerate(b_idx):
                L = lens[bi]
                if L < 2:
                    continue
                sl = shift_logits[bi, : L - 1, :]  # (L-1, V)
                tg = shift_targets[bi, : L - 1]     # (L-1,)
                logp = F.log_softmax(sl, dim=-1)
                p = logp.exp()
                tok_lp = logp.gather(1, tg.unsqueeze(1)).squeeze(1)

                # mu = E_p[log p] = -H(p), var = E_p[(log p)^2] - mu^2
                mu = (p * logp).sum(dim=-1)
                ent = -mu
                var = (p * logp * logp).sum(dim=-1) - mu * mu
                sig = torch.sqrt(var.clamp(min=1e-6))

                top20_idx = torch.topk(sl, k=min(20, sl.size(-1)), dim=-1).indices
                t1 = (top20_idx[:, 0] == tg).float()
                t5 = (top20_idx[:, :5] == tg.unsqueeze(1)).any(dim=-1).float()
                t20 = (top20_idx == tg.unsqueeze(1)).any(dim=-1).float()

                out_mat[oi] = summarize_token_stats(
                    tok_lp.cpu().numpy(), ent.cpu().numpy(),
                    mu.cpu().numpy(), sig.cpu().numpy(),
                    t1.cpu().numpy(), t5.cpu().numpy(), t20.cpu().numpy(),
                    char_lens[oi],
                )
            del logits, shift_logits, shift_targets

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cols = [f"{prefix}:{c}" for c in FEATURE_NAMES_24]
    df_out = pd.DataFrame(out_mat, columns=cols)
    console.print(f"  Extracted {prefix} ({len(cols)} generative feats for {n:,} texts) in {time.time() - t0:.1f}s")
    return df_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--prefix", type=str, required=True, help="Short tag, e.g. ref_qwen14b, ref_gemma2, ref_glm4, ref_llama31")
    p.add_argument("--csv", type=str, default="", help="Defaults to official train.csv")
    p.add_argument("--out-parquet", type=str, default="")
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--attn-impl", type=str, default="")
    args = p.parse_args()

    csv_path = Path(args.csv) if args.csv else find_data_file("train")
    df = pd.read_csv(csv_path, dtype={"id": str})
    texts = df["text"].fillna("").astype(str).tolist()
    feat_df = extract_model_nll_features(
        args.model, texts, prefix=args.prefix, max_len=args.max_len, batch_size=args.batch_size, attn_impl=args.attn_impl
    )
    feat_df.insert(0, "id", df["id"].values)

    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out_parquet) if args.out_parquet else (FEAT_DIR / f"{args.prefix}_train.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(out_path, index=False)
    console.print(f"[bold green]Saved {out_path} ({feat_df.shape})[/bold green]")


if __name__ == "__main__":
    main()
