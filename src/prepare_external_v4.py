"""Curate v4 Scaled External Pool (~90k-100k rows) + Dedicated Hard-Group Matched-Prompt Specialist Pools.

Produces 3 strictly route-verified, zero-train-overlap parquet files from `ntl_open_pool.parquet`:
1. `data/processed/ext_curated_v4.parquet`: ~5,500-6,000 matched panels (~85k-95k rows, 4x larger than v3!)
   for Stage-1 Shared Pre-Finetuning of 18-class flagship backbones (Qwen3-14B, Gemma-3-12B, GLM-4-9B, Llama-3.1-8B).
2. `data/processed/ext_spec_glm_fable.parquet`: Matched-prompt panels (size >= 2) strictly containing
   `{glm-5.3, glm-5.3-flash, claude-fable-5}` — directly attacking 30.3% of ALL v3 competition errors!
3. `data/processed/ext_spec_gemini_flash.parquet`: Matched-prompt panels (size >= 2) strictly containing
   `{gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash}` — directly attacking 14.1% of ALL v3 errors!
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


def load_strictly_clean_pool(max_cos_train: float = 0.65) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    train_df = pd.read_csv(find_data_file("train"))
    label_map = pd.read_csv(LABEL_MAP_PATH)
    valid_models = set(label_map["model"].tolist())
    train_texts = set(train_df["text"].astype(str).str.strip().tolist())

    df = pd.read_parquet(EXT_POOL_PATH)
    console.print(f"Raw open_pool rows: {len(df):,}")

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
    clean["quality_score"] = (
        clean["style_score"].fillna(0.5).clip(0.0, 2.0)
        * (0.5 + clean["match_weight"].fillna(0.5).clip(0.0, 2.0))
    )
    clean = clean.sort_values("quality_score", ascending=False)
    clean = clean.drop_duplicates(subset=["prompt_canon", "model"], keep="first")
    clean = clean.drop_duplicates(subset=["text"], keep="first")
    console.print(
        f"Strictly clean deduplicated rows: [bold green]{len(clean):,}[/bold green] "
        f"across [bold green]{clean['prompt_canon'].nunique():,}[/bold green] unique prompts"
    )
    return clean, train_df, valid_models


def save_compact(df: pd.DataFrame, out_path) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "id": df["id"].astype(str).values,
            "prompt_id": ("ext_" + df["prompt_canon"].astype(str)).values,
            "text": df["text"].astype(str).values,
            "model": df["model"].astype(str).values,
            "match_weight": df["match_weight"].fillna(1.0).clip(0.25, 2.0).astype(np.float32).values,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    console.print(
        f"  Saved [bold green]{out_path.name}[/bold green]: {len(out):,} rows, "
        f"{out['prompt_id'].nunique():,} prompts ({out_path.stat().st_size / 1e6:.1f} MB)"
    )
    return out


def build_all_v4_pools() -> None:
    console.rule("[bold cyan]Building v4 Scaled 18-Class Pool + Hard-Group Specialist Pools")
    clean, train_df, valid_models = load_strictly_clean_pool(max_cos_train=0.65)

    # 1. Scaled 18-Class Matched-Panel Pool (`ext_curated_v4.parquet`)
    # Prioritize complete panels + rare/hard models (`qwen3.8-max`, `gemini-3.7-flash`, `glm-5.3*`, `claude-fable-5`)
    priority_models = {"qwen3.8-max", "gemini-3.7-flash", "claude-fable-5", "glm-5.3", "glm-5.3-flash"}
    clean["is_priority"] = clean["model"].isin(priority_models).astype(np.float32)
    pstats = (
        clean.groupby("prompt_canon")
        .agg(panel_size=("model", "nunique"), mean_q=("quality_score", "mean"), prio=("is_priority", "sum"))
        .reset_index()
    )
    pstats_v4 = pstats[pstats["panel_size"] >= 8].copy()
    pstats_v4["rank_score"] = pstats_v4["panel_size"] * 1.0 + pstats_v4["prio"] * 1.8 + pstats_v4["mean_q"] * 2.0
    pstats_v4 = pstats_v4.sort_values("rank_score", ascending=False)
    chosen_v4 = set(pstats_v4.head(6000)["prompt_canon"].tolist())
    v4_df = save_compact(clean[clean["prompt_canon"].isin(chosen_v4)], PROCESSED_DATA_DIR / "ext_curated_v4.parquet")

    tbl = Table(title=f"v4 Scaled Pool Class Distribution ({len(v4_df):,} rows across {v4_df['prompt_id'].nunique():,} panels)")
    tbl.add_column("Model")
    tbl.add_column("v4 Rows", justify="right")
    for m, cnt in v4_df["model"].value_counts().sort_index().items():
        tbl.add_row(m, f"{cnt:,}")
    console.print(tbl)

    # 2. Hard-Group Specialist 1: {glm-5.3, glm-5.3-flash, claude-fable-5} (matched prompts with >= 2 of the 3!)
    g1_models = ["glm-5.3", "glm-5.3-flash", "claude-fable-5"]
    sub1 = clean[clean["model"].isin(g1_models)].copy()
    ps1 = sub1.groupby("prompt_canon").agg(sz=("model", "nunique"), mq=("quality_score", "mean")).reset_index()
    ps1 = ps1[ps1["sz"] >= 2].sort_values(["sz", "mq"], ascending=[False, False])
    chosen_g1 = set(ps1.head(12000)["prompt_canon"].tolist())
    spec1 = save_compact(sub1[sub1["prompt_canon"].isin(chosen_g1)], PROCESSED_DATA_DIR / "ext_spec_glm_fable.parquet")
    console.print("  GLM/Fable specialist breakdown:", dict(spec1["model"].value_counts()))

    # 3. Hard-Group Specialist 2: {gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash} (matched prompts with >= 2 of the 3!)
    g2_models = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
    sub2 = clean[clean["model"].isin(g2_models)].copy()
    ps2 = sub2.groupby("prompt_canon").agg(sz=("model", "nunique"), mq=("quality_score", "mean")).reset_index()
    ps2 = ps2[ps2["sz"] >= 2].sort_values(["sz", "mq"], ascending=[False, False])
    chosen_g2 = set(ps2.head(10000)["prompt_canon"].tolist())
    spec2 = save_compact(sub2[sub2["prompt_canon"].isin(chosen_g2)], PROCESSED_DATA_DIR / "ext_spec_gemini_flash.parquet")
    console.print("  Gemini-Flash specialist breakdown:", dict(spec2["model"].value_counts()))


if __name__ == "__main__":
    build_all_v4_pools()
