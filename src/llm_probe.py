"""Step 3A: Single-pass Causal LLM Multi-Layer Hidden State + Token Log-Prob Fingerprint Extractor.

In ONE forward pass per passage (dynamic length-sorted batching, BF16/FP16 on MPS/CUDA), extracts:
1. Multi-layer Mean & Std pooled hidden states at strategic shallow/mid/deep layers
   (shallow/mid layers retain strong syntactic/rhythmic/stylistic fingerprints that final layers discard).
2. Rich token-level log-prob / perplexity / entropy / rank / surprisal-excess / punctuation-NLL / zlib features.

Works identically on Apple Silicon MPS, Colab A100/H100 CUDA, and Kaggle offline GPU notebooks.
"""

from __future__ import annotations

import argparse
import gc
import math
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rich.console import Console
from scipy.stats import kurtosis, skew
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import PROCESSED_DATA_DIR, find_data_file

console = Console()
LLM_FEATS_DIR = PROCESSED_DATA_DIR / "llm_feats"


def get_device_and_dtype() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    if torch.backends.mps.is_available():
        # bfloat16 is supported on Apple Silicon (M3/M4) in PyTorch 2.x and avoids fp16 overflow in logits
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def pick_probe_layers(num_hidden_layers: int) -> list[int]:
    """Select 9 strategic layers spanning shallow (style/rhythm), middle (syntax), and deep (semantics)."""
    fracs = [0.08, 0.17, 0.25, 0.33, 0.44, 0.56, 0.69, 0.83, 1.00]
    layers = sorted({max(1, min(num_hidden_layers, int(round(f * num_hidden_layers)))) for f in fracs})
    return layers


def extract_llm_features(
    model_name: str,
    tag: str,
    texts: list[str],
    batch_size: int = 8,
    max_length: int = 448,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    LLM_FEATS_DIR.mkdir(parents=True, exist_ok=True)
    layers_path = LLM_FEATS_DIR / f"{tag}_layers.npz"
    logprob_path = LLM_FEATS_DIR / f"{tag}_logprobs.parquet"

    if layers_path.exists() and logprob_path.exists() and not overwrite:
        console.print(f"[yellow]Cached LLM features already exist for {tag}. Skipping extraction.[/yellow]")
        return layers_path, logprob_path

    device, dtype = get_device_and_dtype()
    console.rule(f"[bold cyan]Extracting LLM Multi-Layer & Log-Prob Features: {model_name}")
    console.print(f"Device: [green]{device}[/green] | dtype: [green]{dtype}[/green] | N={len(texts)} | bs={batch_size}")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()

    num_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size
    probe_layers = pick_probe_layers(num_layers)
    console.print(f"Model layers={num_layers}, hidden={hidden_size} | Probing layers: {probe_layers}")

    # Pre-tokenize and sort by token length for minimal padding waste
    n = len(texts)
    enc_all = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
        padding=False,
    )
    seq_lens = np.array([len(ids) for ids in enc_all["input_ids"]], dtype=np.int32)
    sort_order = np.argsort(seq_lens)

    # Identify punctuation token IDs once for punctuation-specific NLL statistics
    punct_chars = set(".,;:!?—–-\"'“”‘’()")
    punct_token_ids = set()
    vocab = tokenizer.get_vocab()
    for tok_str, tid in vocab.items():
        cleaned = tok_str.replace("Ġ", "").replace("▁", "").strip()
        if cleaned and all(ch in punct_chars for ch in cleaned):
            punct_token_ids.add(tid)

    # Allocate storage in original row order (float16 saves 50% disk/RAM with negligible precision loss)
    mean_pooled = {L: np.zeros((n, hidden_size), dtype=np.float16) for L in probe_layers}
    std_pooled = {L: np.zeros((n, hidden_size), dtype=np.float16) for L in probe_layers}
    logprob_rows: list[dict | None] = [None] * n

    with torch.inference_mode():
        for start in tqdm(range(0, n, batch_size), desc=f"Forward {tag}"):
            batch_idx = sort_order[start : start + batch_size]
            batch_ids = [enc_all["input_ids"][i] for i in batch_idx]
            max_b_len = max(len(x) for x in batch_ids)

            input_ids = torch.full((len(batch_idx), max_b_len), tokenizer.pad_token_id, dtype=torch.long)
            attn_mask = torch.zeros((len(batch_idx), max_b_len), dtype=torch.long)
            for bi, ids in enumerate(batch_ids):
                L_i = len(ids)
                input_ids[bi, :L_i] = torch.tensor(ids, dtype=torch.long)
                attn_mask[bi, :L_i] = 1

            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)

            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )

            # 1. Pool selected hidden layers (float32 accumulation for stability)
            mask_f = attn_mask.unsqueeze(-1).to(torch.float32)  # (B, T, 1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)  # (B, 1)

            for L in probe_layers:
                h = out.hidden_states[L].to(torch.float32)  # (B, T, H)
                h_mean = (h * mask_f).sum(dim=1) / denom
                diff_sq = ((h - h_mean.unsqueeze(1)) ** 2) * mask_f
                h_std = torch.sqrt((diff_sq.sum(dim=1) / denom).clamp(min=1e-8))

                h_mean_np = h_mean.cpu().numpy().astype(np.float16)
                h_std_np = h_std.cpu().numpy().astype(np.float16)
                for bi, orig_i in enumerate(batch_idx):
                    mean_pooled[L][orig_i] = h_mean_np[bi]
                    std_pooled[L][orig_i] = h_std_np[bi]

            # 2. Exact token-level log-prob, entropy, and rank statistics
            # Shift logits/targets by 1 for next-token prediction
            shift_logits = out.logits[:, :-1, :].to(torch.float32)  # (B, T-1, V)
            shift_targets = input_ids[:, 1:]  # (B, T-1)
            shift_mask = attn_mask[:, 1:]  # (B, T-1)

            log_probs = F.log_softmax(shift_logits, dim=-1)
            # True next-token log-prob
            token_logp = log_probs.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
            token_nll = -token_logp

            # Predictive entropy H(p_t) = -sum(p * log p)
            probs = log_probs.exp()
            token_ent = -(probs * log_probs).sum(dim=-1)  # (B, T-1)

            # Exact token rank: count how many vocab tokens have strictly higher logit than target
            target_logit = shift_logits.gather(dim=-1, index=shift_targets.unsqueeze(-1))
            token_rank = (shift_logits > target_logit).sum(dim=-1)  # 0-indexed rank (0 = top-1)

            # Move small per-token vectors to CPU
            nll_cpu = token_nll.cpu().numpy()
            ent_cpu = token_ent.cpu().numpy()
            rank_cpu = token_rank.cpu().numpy()
            tgt_cpu = shift_targets.cpu().numpy()
            msk_cpu = shift_mask.cpu().numpy()

            for bi, orig_i in enumerate(batch_idx):
                valid_len = int(msk_cpu[bi].sum())
                if valid_len < 2:
                    logprob_rows[orig_i] = {f"{tag}_n_toks": valid_len}
                    continue

                nlls = nll_cpu[bi, :valid_len]
                ents = ent_cpu[bi, :valid_len]
                ranks = rank_cpu[bi, :valid_len]
                tgts = tgt_cpu[bi, :valid_len]
                excess = nlls - ents  # surprisal excess (Binoculars / Fast-DetectGPT signal)

                q = max(valid_len // 4, 1)
                nll_q1 = float(nlls[:q].mean())
                nll_q4 = float(nlls[-q:].mean())
                nll_mid = float(nlls[q:-q].mean()) if valid_len > 2 * q else float(nlls.mean())

                # Punctuation-specific NLL
                p_mask = np.array([int(t) in punct_token_ids for t in tgts], dtype=bool)
                punct_nll = float(nlls[p_mask].mean()) if p_mask.any() else float(nlls.mean())
                non_punct_nll = float(nlls[~p_mask].mean()) if (~p_mask).any() else float(nlls.mean())

                raw_text = texts[orig_i]
                zlib_bytes = len(zlib.compress(raw_text.encode("utf-8")))
                char_len = max(len(raw_text), 1)
                nll_mean = float(nlls.mean())
                ent_mean = float(ents.mean())

                logprob_rows[orig_i] = {
                    f"{tag}_n_toks": valid_len,
                    f"{tag}_chars_per_tok": char_len / valid_len,
                    f"{tag}_nll_mean": nll_mean,
                    f"{tag}_nll_std": float(nlls.std()),
                    f"{tag}_nll_p10": float(np.percentile(nlls, 10)),
                    f"{tag}_nll_p25": float(np.percentile(nlls, 25)),
                    f"{tag}_nll_p50": float(np.percentile(nlls, 50)),
                    f"{tag}_nll_p75": float(np.percentile(nlls, 75)),
                    f"{tag}_nll_p90": float(np.percentile(nlls, 90)),
                    f"{tag}_nll_p95": float(np.percentile(nlls, 95)),
                    f"{tag}_nll_skew": float(skew(nlls)) if valid_len > 3 else 0.0,
                    f"{tag}_nll_kurt": float(kurtosis(nlls)) if valid_len > 4 else 0.0,
                    f"{tag}_nll_q1": nll_q1,
                    f"{tag}_nll_mid": nll_mid,
                    f"{tag}_nll_q4": nll_q4,
                    f"{tag}_nll_slope": nll_q4 - nll_q1,
                    f"{tag}_nll_burstiness": float(np.abs(np.diff(nlls)).mean()),
                    f"{tag}_ent_mean": ent_mean,
                    f"{tag}_ent_std": float(ents.std()),
                    f"{tag}_ent_p50": float(np.percentile(ents, 50)),
                    f"{tag}_ent_p90": float(np.percentile(ents, 90)),
                    f"{tag}_nll_to_ent_ratio": nll_mean / (ent_mean + 1e-6),
                    f"{tag}_excess_mean": float(excess.mean()),
                    f"{tag}_excess_std": float(excess.std()),
                    f"{tag}_excess_p90": float(np.percentile(excess, 90)),
                    f"{tag}_log_rank_mean": float(np.log1p(ranks).mean()),
                    f"{tag}_log_rank_std": float(np.log1p(ranks).std()),
                    f"{tag}_frac_top1": float((ranks == 0).mean()),
                    f"{tag}_frac_top5": float((ranks < 5).mean()),
                    f"{tag}_frac_top20": float((ranks < 20).mean()),
                    f"{tag}_frac_top100": float((ranks < 100).mean()),
                    f"{tag}_frac_gt1000": float((ranks >= 1000).mean()),
                    f"{tag}_punct_nll": punct_nll,
                    f"{tag}_non_punct_nll": non_punct_nll,
                    f"{tag}_punct_nll_diff": punct_nll - non_punct_nll,
                    f"{tag}_zlib_per_tok": zlib_bytes / valid_len,
                    f"{tag}_zlib_to_nll": (zlib_bytes / valid_len) / (nll_mean + 1e-6),
                }

            del out, shift_logits, log_probs, probs
            if device.type == "mps":
                torch.mps.empty_cache()

    # Save artifacts
    save_dict = {"probe_layers": np.array(probe_layers, dtype=np.int32)}
    for L in probe_layers:
        save_dict[f"mean_L{L}"] = mean_pooled[L]
        save_dict[f"std_L{L}"] = std_pooled[L]
    np.savez(layers_path, **save_dict)

    lp_df = pd.DataFrame(logprob_rows)
    lp_df.to_parquet(logprob_path, index=False)

    elapsed = time.time() - t0
    console.print(
        f"[bold green]Done {tag} in {elapsed:.1f}s![/bold green]\n"
        f"  Layers  -> {layers_path} ({layers_path.stat().st_size / 1e6:.1f} MB)\n"
        f"  LogProb -> {logprob_path} (shape={lp_df.shape})"
    )

    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    return layers_path, logprob_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base")
    parser.add_argument("--tag", type=str, default="qwen3_4b_base")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=448)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    train_df = pd.read_csv(find_data_file("train"))
    extract_llm_features(
        model_name=args.model,
        tag=args.tag,
        texts=train_df["text"].tolist(),
        batch_size=args.batch_size,
        max_length=args.max_length,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
