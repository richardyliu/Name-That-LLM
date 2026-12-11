"""Step 1: Comprehensive EDA for Name That LLM.

Inspects raw train/test datasets, prompt structure, class/lab distribution,
length distributions, and fine-grained typography/stylometry fingerprints
(including within-lab sibling comparisons).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.config import (
    LENGTH_BINS,
    LENGTH_LABELS,
    OUTPUTS_DIR,
    PLOTS_DIR,
    detect_columns,
    find_data_file,
    infer_lab,
)

console = Console()


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def extract_quick_stylometry(texts: pd.Series) -> pd.DataFrame:
    """Extract lossless surface/typography/formatting fingerprints per passage."""
    rows = []
    for raw in texts.fillna("").astype(str):
        n_chars = max(len(raw), 1)
        words = raw.split()
        n_words = max(len(words), 1)
        lower_words = [w.strip(".,!?;:\"'()[]{}").lower() for w in words]
        lower_words = [w for w in lower_words if w]
        unique_words = len(set(lower_words))
        ttr = unique_words / max(len(lower_words), 1)

        sents = [s.strip() for s in re.split(r"[.!?]+", raw) if s.strip()]
        n_sents = max(len(sents), 1)
        sent_lens = [len(s.split()) for s in sents] if sents else [0]

        n_em_dash = raw.count("\u2014")  # —
        n_spaced_em = raw.count(" \u2014 ")
        n_en_dash = raw.count("\u2013")  # –
        n_double_hyphen = raw.count("--")
        n_curly_dquote = raw.count("\u201c") + raw.count("\u201d")
        n_straight_dquote = raw.count('"')
        n_curly_squote = raw.count("\u2018") + raw.count("\u2019")
        n_straight_squote = raw.count("'")
        n_semicolon = raw.count(";")
        n_colon = raw.count(":")
        n_excl = raw.count("!")
        n_qmark = raw.count("?")
        n_newlines = raw.count("\n")
        n_double_newlines = raw.count("\n\n")
        n_bold_md = len(re.findall(r"\*\*[^*]+\*\*", raw))
        n_bullet_lines = len(re.findall(r"(?m)^\s*[-*•]\s+", raw))
        n_numbered_lines = len(re.findall(r"(?m)^\s*\d+[.)]\s+", raw))
        n_non_ascii = sum(1 for ch in raw if ord(ch) > 127)

        rows.append(
            {
                "n_chars": len(raw),
                "n_words": len(words),
                "avg_word_len": sum(len(w) for w in words) / n_words,
                "n_sents": n_sents,
                "avg_sent_words": float(np.mean(sent_lens)),
                "std_sent_words": float(np.std(sent_lens)),
                "ttr": ttr,
                "em_dash_per_100w": n_em_dash * 100.0 / n_words,
                "spaced_em_ratio": n_spaced_em / n_em_dash if n_em_dash > 0 else np.nan,
                "en_dash_per_100w": n_en_dash * 100.0 / n_words,
                "double_hyphen_per_100w": n_double_hyphen * 100.0 / n_words,
                "curly_dq_per_100w": n_curly_dquote * 100.0 / n_words,
                "straight_dq_per_100w": n_straight_dquote * 100.0 / n_words,
                "curly_sq_per_100w": n_curly_squote * 100.0 / n_words,
                "straight_sq_per_100w": n_straight_squote * 100.0 / n_words,
                "semicolon_per_100w": n_semicolon * 100.0 / n_words,
                "colon_per_100w": n_colon * 100.0 / n_words,
                "excl_per_100w": n_excl * 100.0 / n_words,
                "qmark_per_100w": n_qmark * 100.0 / n_words,
                "newlines_per_100w": n_newlines * 100.0 / n_words,
                "para_breaks_per_100w": n_double_newlines * 100.0 / n_words,
                "has_bold_md": int(n_bold_md > 0),
                "has_bullets": int(n_bullet_lines > 0),
                "has_numbered": int(n_numbered_lines > 0),
                "non_ascii_per_1k": n_non_ascii * 1000.0 / n_chars,
            }
        )
    return pd.DataFrame(rows, index=texts.index)


def save_plots(train_df: pd.DataFrame, test_df: pd.DataFrame | None, target_col: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Word length distribution by model
    order = (
        train_df.groupby(target_col)["n_words"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    plt.figure(figsize=(12, 7))
    sns.boxplot(data=train_df, y=target_col, x="n_words", order=order, showfliers=False)
    plt.title("Word Count Distribution by Model (Train)")
    plt.xlabel("Word Count")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "word_count_by_model.png", dpi=150)
    plt.close()

    # 2. Train vs Test length overlay (skip tiny placeholder test.csv)
    if test_df is not None and "n_words" in test_df.columns and len(test_df) >= 20:
        plt.figure(figsize=(10, 5))
        sns.kdeplot(train_df["n_words"], label="Train", fill=True, alpha=0.35)
        sns.kdeplot(test_df["n_words"], label="Test", fill=True, alpha=0.35)
        plt.title("Word Count Distribution: Train vs Test")
        plt.xlabel("Word Count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "train_vs_test_word_count.png", dpi=150)
        plt.close()

    # 3. Normalized stylometric fingerprint heatmap
    style_cols = [
        "n_words",
        "avg_word_len",
        "avg_sent_words",
        "ttr",
        "em_dash_per_100w",
        "curly_dq_per_100w",
        "straight_dq_per_100w",
        "curly_sq_per_100w",
        "straight_sq_per_100w",
        "semicolon_per_100w",
        "colon_per_100w",
        "newlines_per_100w",
        "has_bold_md",
        "has_bullets",
        "non_ascii_per_1k",
    ]
    prof = train_df.groupby(["lab", target_col])[style_cols].mean()
    prof_z = (prof - prof.mean(axis=0)) / (prof.std(axis=0) + 1e-8)
    prof_z.index = [f"{lab} | {mdl}" for lab, mdl in prof_z.index]

    plt.figure(figsize=(14, 9))
    sns.heatmap(prof_z, cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5, linewidths=0.3)
    plt.title("Z-Scored Surface Stylometry Fingerprint by Lab & Model")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "stylometry_heatmap.png", dpi=150)
    plt.close()


def run_eda() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    train_path = find_data_file("train")
    train_df = load_table(train_path)
    cols = detect_columns(train_df, is_train=True)

    console.rule("[bold cyan]Name That LLM — Step 1 EDA")
    console.print(f"[green]Loaded train:[/green] {train_path} | shape={train_df.shape}")
    console.print(f"Detected train columns: {cols}")

    test_df = None
    test_cols = None
    try:
        test_path = find_data_file("test")
        test_df = load_table(test_path)
        test_cols = detect_columns(test_df, is_train=False)
        console.print(f"[green]Loaded test:[/green]  {test_path} | shape={test_df.shape}")
        console.print(f"Detected test columns:  {test_cols}")
    except FileNotFoundError:
        console.print("[yellow]Warning: test file not found; running train-only EDA.[/yellow]")

    text_col = cols["text"]
    target_col = cols["target"]
    prompt_col = cols["prompt_id"]
    if not text_col or not target_col:
        raise ValueError(f"Could not detect text/target columns from {list(train_df.columns)}")

    train_df["lab"] = train_df[target_col].map(infer_lab)

    # Extract surface stylometry
    console.print("Extracting lossless surface stylometry features...")
    train_style = extract_quick_stylometry(train_df[text_col])
    train_df = pd.concat([train_df, train_style], axis=1)
    train_df["len_bucket"] = pd.cut(train_df["n_words"], bins=LENGTH_BINS, labels=LENGTH_LABELS)

    if test_df is not None and test_cols["text"]:
        test_style = extract_quick_stylometry(test_df[test_cols["text"]])
        test_df = pd.concat([test_df, test_style], axis=1)
        test_df["len_bucket"] = pd.cut(test_df["n_words"], bins=LENGTH_BINS, labels=LENGTH_LABELS)

    # Build markdown report
    md: list[str] = ["# Name That LLM — Step 1 EDA Report\n"]
    md.append("## 1. Dataset Overview\n")
    md.append(f"- **Train path**: `{train_path.name}`, shape: `{train_df.shape}`")
    md.append(f"- **Train columns**: `{list(train_df.columns[:len(cols) + 2])}` (mapped: `{cols}`)")
    md.append(f"- **Missing values in train**: `{train_df[[c for c in cols.values() if c]].isna().sum().to_dict()}`")
    md.append(f"- **Exact duplicate texts in train**: `{train_df[text_col].duplicated().sum()}`")
    if test_df is not None:
        md.append(f"- **Test path**: `{test_path.name}`, shape: `{test_df.shape}`")
        md.append(f"- **Test columns**: `{list(test_df.columns[:len(test_cols) + 2])}` (mapped: `{test_cols}`)")
        overlap = set(train_df[text_col]).intersection(set(test_df[test_cols["text"]]))
        md.append(f"- **Exact train/test text overlap**: `{len(overlap)}`")

    # Prompt structure
    md.append("\n## 2. Prompt Structure\n")
    if prompt_col:
        n_prompts = train_df[prompt_col].nunique()
        per_prompt = train_df.groupby(prompt_col).size()
        uniq_models_per_prompt = train_df.groupby(prompt_col)[target_col].nunique()
        md.append(f"- **Unique `prompt_id`s in train**: `{n_prompts}`")
        md.append(f"- **Rows per prompt value counts**: `{per_prompt.value_counts().to_dict()}`")
        md.append(
            f"- **Unique models per prompt value counts**: `{uniq_models_per_prompt.value_counts().to_dict()}`"
        )
        has_dup_model_in_prompt = (per_prompt != uniq_models_per_prompt).sum()
        md.append(f"- **Prompts with duplicate model entries**: `{has_dup_model_in_prompt}`")
    else:
        md.append("- No `prompt_id` column detected in train!")

    # Class & lab distribution
    md.append("\n## 3. Target Models & Lab Distribution\n")
    model_stats = (
        train_df.groupby(["lab", target_col])
        .agg(
            count=(target_col, "size"),
            med_words=("n_words", "median"),
            mean_words=("n_words", "mean"),
            pct_short_60w=("n_words", lambda s: (s < 60).mean() * 100),
            em_dash=("em_dash_per_100w", "mean"),
            spaced_em=("spaced_em_ratio", "mean"),
            curly_dq=("curly_dq_per_100w", "mean"),
            straight_dq=("straight_dq_per_100w", "mean"),
            curly_sq=("curly_sq_per_100w", "mean"),
            straight_sq=("straight_sq_per_100w", "mean"),
            bold_pct=("has_bold_md", lambda s: s.mean() * 100),
            bullet_pct=("has_bullets", lambda s: s.mean() * 100),
            newlines=("newlines_per_100w", "mean"),
        )
        .reset_index()
    )
    md.append(model_stats.to_markdown(index=False, floatfmt=".2f"))

    # Length bucket comparison Train vs Test
    md.append("\n## 4. Word Length Bucket Distribution (Train vs Test)\n")
    tr_b = train_df["len_bucket"].value_counts(normalize=True).reindex(LENGTH_LABELS) * 100
    b_df = pd.DataFrame({"train_pct": tr_b})
    b_df["train_cnt"] = train_df["len_bucket"].value_counts().reindex(LENGTH_LABELS)
    if test_df is not None and "len_bucket" in test_df.columns:
        b_df["test_pct"] = test_df["len_bucket"].value_counts(normalize=True).reindex(LENGTH_LABELS) * 100
        b_df["test_cnt"] = test_df["len_bucket"].value_counts().reindex(LENGTH_LABELS)
    md.append(b_df.to_markdown(floatfmt=".2f"))

    # Train vs Test aggregate stylometry drift check
    if test_df is not None:
        md.append("\n## 5. Train vs Test Surface Feature Drift Check\n")
        drift_cols = [
            "n_words",
            "avg_word_len",
            "avg_sent_words",
            "ttr",
            "em_dash_per_100w",
            "curly_dq_per_100w",
            "straight_dq_per_100w",
            "curly_sq_per_100w",
            "straight_sq_per_100w",
            "newlines_per_100w",
            "has_bold_md",
            "has_bullets",
        ]
        drift_df = pd.DataFrame(
            {
                "train_mean": train_df[drift_cols].mean(),
                "test_mean": test_df[drift_cols].mean(),
                "train_median": train_df[drift_cols].median(),
                "test_median": test_df[drift_cols].median(),
            }
        )
        md.append(drift_df.to_markdown(floatfmt=".3f"))

    report_path = OUTPUTS_DIR / "eda_report.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # Pretty print key table to terminal
    tbl = Table(title="Model Stylometry & Length Summary (Train)")
    for col_name in ["lab", target_col, "count", "med_words", "em_dash", "curly_dq", "straight_dq", "curly_sq", "bold_pct"]:
        tbl.add_column(col_name)
    for _, r in model_stats.iterrows():
        tbl.add_row(
            str(r["lab"]),
            str(r[target_col]),
            str(int(r["count"])),
            f"{r['med_words']:.1f}",
            f"{r['em_dash']:.2f}",
            f"{r['curly_dq']:.2f}",
            f"{r['straight_dq']:.2f}",
            f"{r['curly_sq']:.2f}",
            f"{r['bold_pct']:.1f}%",
        )
    console.print(tbl)

    save_plots(train_df, test_df, target_col)
    console.print(f"[bold green]Saved EDA report ->[/bold green] {report_path}")
    console.print(f"[bold green]Saved plots      ->[/bold green] {PLOTS_DIR}")


if __name__ == "__main__":
    run_eda()
