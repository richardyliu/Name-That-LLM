"""Curate an ultra-clean, route-verified, zero-train-overlap, 1-per-(prompt, model) external
training pool from `crtproduction/name-that-llm-open-pool` for Stage-1 pre-finetuning.

Hard anti-leakage & domain-fidelity rules:
1. Exclude ALL rows flagged for KB proxy ruling, Gemini-3.7 routing risk, or near/regen train prompts.
2. Exclude any row with `max_cos_train >= 0.65` or `max_sim_train_prompt >= 0.65` or exact text match.
3. Match official `train.csv` surface domain strictly: single paragraph (no newlines), 36..275 words,
   no markdown headings/bold/bullets (`**`, `\n- `, `# `).
4. Deduplicate strictly to AT MOST 1 passage per `(prompt_canon, model)` — selecting the passage with
   highest `style_score * (0.5 + match_weight)` so typography aligns tightly with official `train.csv`.
5. Keep rich matched panels (`panel_size >= 10`) prioritized by panel completeness and covering rare
   classes (`qwen3.8-max`, `gemini-3.7-flash`) + hard triangles (`claude-fable-5`, `glm-5.3*`),
   producing a compact ~30k-row high-density pool (`ext_curated_v3.parquet`) ideal for
   Stage-1 Shared In-Batch LOO-Centered LoRA Pre-Finetuning -> Stage-2 5-Fold Official Calibration!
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
OUT_CURATED_PATH = PROCESSED_DATA_DIR / "ext_curated_v3.parquet"


def build_curated_external(
    target_panels: int = 2000,
    min_panel_size: int = 10,
    max_cos_train: float = 0.65,
) -> pd.DataFrame:
    train_df = pd.read_csv(find_data_file("train"))
    label_map = pd.read_csv(LABEL_MAP_PATH)
    valid_models = set(label_map["model"].tolist())
    train_texts = set(train_df["text"].astype(str).str.strip().tolist())

    console.rule("[bold cyan]Curating Route-Verified External Pool (v3)")
    df = pd.read_parquet(EXT_POOL_PATH)
    console.print(f"Raw open_pool rows: {len(df):,}")

    # 1. Strict compliance, routing safety, anti-leakage, and surface-format filters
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
    console.print(f"After strict compliance + anti-leakage + prose filter: {len(clean):,} rows")

    # 2. Deduplicate strictly to 1 best passage per (prompt_canon, model)
    clean["quality_score"] = (
        clean["style_score"].fillna(0.5).clip(0.0, 2.0)
        * (0.5 + clean["match_weight"].fillna(0.5).clip(0.0, 2.0))
    )
    clean = clean.sort_values("quality_score", ascending=False)
    clean = clean.drop_duplicates(subset=["prompt_canon", "model"], keep="first")
    clean = clean.drop_duplicates(subset=["text"], keep="first")
    console.print(f"After 1-per-(prompt_canon, model) dedup: {len(clean):,} rows across {clean['prompt_canon'].nunique():,} prompts")

    # 3. Rank prompt panels: prioritize complete panels + panels containing rarer classes
    # (`qwen3.8-max`, `gemini-3.7-flash`) and our hardest triangle (`claude-fable-5`, `glm-5.3`, `glm-5.3-flash`)
    rare_bonus_models = {"qwen3.8-max", "gemini-3.7-flash", "claude-fable-5", "glm-5.3", "glm-5.3-flash"}
    clean["is_priority"] = clean["model"].isin(rare_bonus_models).astype(np.float32)

    panel_stats = (
        clean.groupby("prompt_canon")
        .agg(
            panel_size=("model", "nunique"),
            mean_q=("quality_score", "mean"),
            priority_cnt=("is_priority", "sum"),
        )
        .reset_index()
    )
    panel_stats = panel_stats[panel_stats["panel_size"] >= min_panel_size].copy()
    # Composite panel score: full panels + rare/hard models + high typography fidelity
    panel_stats["rank_score"] = (
        panel_stats["panel_size"] * 1.0
        + panel_stats["priority_cnt"] * 1.5
        + panel_stats["mean_q"] * 2.0
    )
    panel_stats = panel_stats.sort_values("rank_score", ascending=False)

    chosen_prompts = set(panel_stats.head(target_panels)["prompt_canon"].tolist())
    curated = clean[clean["prompt_canon"].isin(chosen_prompts)].copy()

    # Compact schema matching official train.csv (`id`, `prompt_id`, `text`, `model`, `match_weight`)
    out = pd.DataFrame(
        {
            "id": curated["id"].astype(str).values,
            "prompt_id": ("ext_" + curated["prompt_canon"].astype(str)).values,
            "text": curated["text"].astype(str).values,
            "model": curated["model"].astype(str).values,
            "match_weight": curated["match_weight"].fillna(1.0).clip(0.25, 2.0).astype(np.float32).values,
        }
    )

    OUT_CURATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_CURATED_PATH, index=False)

    # Forensic typography alignment check vs official train.csv!
    tbl = Table(title=f"Curated External v3 ({len(out):,} rows, {out['prompt_id'].nunique():,} panels) vs Official Train")
    for c in ["Model", "Ext Cnt", "Train Em", "Ext Em", "Train Curly'", "Ext Curly'", "Train MedW", "Ext MedW"]:
        tbl.add_column(c, justify="right" if c != "Model" else "left")

    def em_rate(s):
        return (s.str.count("\u2014") * 100.0 / s.str.split().str.len().clip(lower=1)).mean()

    def csq_rate(s):
        return (s.str.count("\u2019") * 100.0 / s.str.split().str.len().clip(lower=1)).mean()

    for m in sorted(valid_models):
        tr_t = train_df.loc[train_df["model"] == m, "text"]
        ex_t = out.loc[out["model"] == m, "text"]
        tbl.add_row(
            m,
            str(len(ex_t)),
            f"{em_rate(tr_t):.2f}",
            f"{em_rate(ex_t):.2f}",
            f"{csq_rate(tr_t):.2f}",
            f"{csq_rate(ex_t):.2f}",
            f"{tr_t.str.split().str.len().median():.0f}",
            f"{ex_t.str.split().str.len().median():.0f}",
        )
    console.print(tbl)
    console.print(
        f"[bold green]Saved curated v3 pool ->[/bold green] {OUT_CURATED_PATH} "
        f"({OUT_CURATED_PATH.stat().st_size / 1e6:.1f} MB)"
    )
    return out


if __name__ == "__main__":
    build_curated_external(target_panels=2000, min_panel_size=10, max_cos_train=0.65)
