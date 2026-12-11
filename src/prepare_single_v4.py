"""Curate v4 Pure Single-Passage Balanced External Pool (~140k-160k rows) from Open Pool v20.

CRITICAL DISCOVERY (confirmed by LB 0.482 forensics + Kaggle discussions 765699/750390/750213):
- Hidden test.csv has ONLY ~1-2 passages per prompt (NOT 18-per-prompt clusters!).
- Therefore we do NOT need `panel_size >= 10` (which threw away 93% of Open Pool v20!).
- Instead we curate up to `max_per_class = 10,000` strictly clean, route-verified, zero-train-overlap
  single passages per model across ALL 18 classes (~140k-160k rows, 7x more data than v3!),
  prioritizing `style_score * match_weight` and respecting Open Pool v14/v20 findings
  (e.g., excluding `gen_reasoning == 'off'` for `kimi-k3` where real test passages use reasoning on).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.config import PROCESSED_DATA_DIR, ROOT_DIR, find_data_file
from src.validation import LABEL_MAP_PATH

console = Console()
EXT_POOL_PATH = ROOT_DIR / "data" / "external" / "open_pool" / "ntl_open_pool.parquet"
OUT_PATH = PROCESSED_DATA_DIR / "ext_single_v4.parquet"


def build_single_passage_v4(max_per_class: int = 10000, max_cos_train: float = 0.65) -> pd.DataFrame:
    train_df = pd.read_csv(find_data_file("train"))
    label_map = pd.read_csv(LABEL_MAP_PATH)
    valid_models = sorted(label_map["model"].tolist())
    train_texts = set(train_df["text"].astype(str).str.strip().tolist())

    console.rule("[bold cyan]Curating Pure Single-Passage Balanced v4 Pool (Open Pool v20)")
    df = pd.read_parquet(EXT_POOL_PATH)
    console.print(f"Raw Open Pool v20 rows: {len(df):,}")

    # 1. Strict compliance, routing safety, zero-train-leakage, and exact surface-domain match
    mask = (
        df["model"].isin(valid_models)
        & (~df["flag_kb_proxy_after_ruling"].fillna(False))
        & (~df["flag_gemini37_routing_risk"].fillna(False))
        & (~df["flag_near_train_prompt"].fillna(False))
        & (~df["flag_train_prompt_regen"].fillna(False))
        & (df["max_cos_train"].fillna(0.0) < max_cos_train)
        & (df["max_sim_train_prompt"].fillna(0.0) < max_cos_train)
        & (df["n_words"].between(36, 275))
        & (~df["text"].str.contains("\n", na=False))
        & (~df["text"].str.contains(r"\*\*", regex=True, na=False))
        & (~df["text"].astype(str).str.strip().isin(train_texts))
    )
    clean = df[mask].copy()

    # Open Pool v14/v20 finding: real kimi-k3 is reasoning-on; drop explicitly reasoning='off' kimi-k3 rows
    if "gen_reasoning" in clean.columns:
        bad_kimi = (clean["model"] == "kimi-k3") & (clean["gen_reasoning"].astype(str).str.lower() == "off")
        n_bad_kimi = int(bad_kimi.sum())
        if n_bad_kimi > 0:
            clean = clean[~bad_kimi].copy()
            console.print(f"Filtered {n_bad_kimi:,} reasoning=off kimi-k3 rows (Open Pool v14/v20 rule)")

    # Quality ranking: prioritize competition-matched style_score and match_weight
    clean["quality_score"] = (
        clean["style_score"].fillna(0.5).clip(0.05, 2.0)
        * (0.4 + clean["match_weight"].fillna(0.5).clip(0.05, 2.5))
    )
    clean = clean.sort_values("quality_score", ascending=False)
    clean = clean.drop_duplicates(subset=["prompt_canon", "model"], keep="first")
    clean = clean.drop_duplicates(subset=["text"], keep="first")
    console.print(f"Strictly clean deduplicated pool: {len(clean):,} rows across {clean['prompt_canon'].nunique():,} prompts")

    # 2. Balanced per-class selection (up to max_per_class highest-fidelity rows per model)
    parts = []
    for m in valid_models:
        sub = clean[clean["model"] == m].sort_values("quality_score", ascending=False)
        parts.append(sub.head(max_per_class))
    curated = pd.concat(parts, ignore_index=True)
    # Shuffle deterministically
    curated = curated.sample(frac=1.0, random_state=42).reset_index(drop=True)

    out = pd.DataFrame(
        {
            "id": curated["id"].astype(str).values,
            "prompt_id": ("ext_" + curated["prompt_canon"].astype(str)).values,
            "text": curated["text"].astype(str).values,
            "model": curated["model"].astype(str).values,
            "match_weight": curated["match_weight"].fillna(1.0).clip(0.25, 2.0).astype(np.float32).values,
        }
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    # Forensic alignment summary
    tbl = Table(title=f"Pure Single-Passage v4 Pool ({len(out):,} rows, cap={max_per_class:,}/class) vs Official Train")
    for c in ["Model", "v4 Rows", "Mean Wt", "Train Em", "v4 Em", "Train Curly'", "v4 Curly'", "Train MedW", "v4 MedW"]:
        tbl.add_column(c, justify="right" if c != "Model" else "left")

    def em_rate(s):
        return (s.str.count("\u2014") * 100.0 / s.str.split().str.len().clip(lower=1)).mean()

    def csq_rate(s):
        return (s.str.count("\u2019") * 100.0 / s.str.split().str.len().clip(lower=1)).mean()

    for m in valid_models:
        tr_t = train_df.loc[train_df["model"] == m, "text"]
        ex_sub = out[out["model"] == m]
        ex_t = ex_sub["text"]
        tbl.add_row(
            m,
            f"{len(ex_t):,}",
            f"{ex_sub['match_weight'].mean():.2f}",
            f"{em_rate(tr_t):.2f}",
            f"{em_rate(ex_t):.2f}",
            f"{csq_rate(tr_t):.2f}",
            f"{csq_rate(ex_t):.2f}",
            f"{tr_t.str.split().str.len().median():.0f}",
            f"{ex_t.str.split().str.len().median():.0f}",
        )
    console.print(tbl)
    console.print(
        f"[bold green]Saved {OUT_PATH.name}:[/bold green] {len(out):,} rows "
        f"({OUT_PATH.stat().st_size / 1e6:.1f} MB)"
    )
    return out


if __name__ == "__main__":
    build_single_passage_v4(max_per_class=10000, max_cos_train=0.65)
