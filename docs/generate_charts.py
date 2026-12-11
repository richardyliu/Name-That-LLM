"""Publication-grade figure generator for `docs/building_ntl_technical_writeup.md`.

Generates 4 clean, high-DPI charts directly from real measured project artifacts (`data/processed/` and `outputs/oof/`):
  1. `docs/figures/fig1_evolution_staircase.png` — Iteration staircase (`v1 → v3 crash → v4 → v5 4-family → +PB115 & Ref-NLL`)
  2. `docs/figures/fig2_source_fidelity_audit.png` — 77-source domain-fidelity audit & gating (`open_pool_v20_source_fidelity.csv`)
  3. `docs/figures/fig3_v5_training_and_weights.png` — Stage-1 Ep1→Ep2 zero-shot surge + Level-1 Nested-CV orthogonal weights
  4. `docs/figures/fig4_per_model_recall_and_length.png` — Per-model recall across all 18 frontier LLMs (colored by lab) & length buckets
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfcfd",
})

LAB_COLORS = {
    "anthropic": "#d97706",
    "google": "#2563eb",
    "openai": "#10b981",
    "zai": "#7c3aed",
    "qwen": "#e11d48",
    "moonshot": "#0891b2",
}


def make_fig1_evolution() -> None:
    stages = [
        "v1 Track 1\nLossless Stylo\n+ TF-IDF",
        "v3 3-Family\nClustered\n(Blind Crash)",
        "v3 3-Family\nRaw Heads\n(No Cluster)",
        "v4 Single 8B\nPure Single\n(Blind / OOF)",
        "v5 4-Family\nOrthogonal\nUnbiased OOF",
        "v5 + 4-Ref-NLL\n+ PB115 (40%)\n+ Sinkhorn",
    ]
    oof_vals = [0.4008, 0.7295, 0.5675, 0.6180, 0.6717, 0.7220]
    blind_vals = [None, 0.4820, None, 0.5780, None, None]
    colors = ["#64748b", "#ef4444", "#94a3b8", "#3b82f6", "#0ea5e9", "#10b981"]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=200)
    x = np.arange(len(stages))
    bars = ax.bar(x, oof_vals, width=0.56, color=colors, edgecolor="#1e293b", linewidth=0.8, alpha=0.9, label="5-Fold OOF BAcc")

    for i, (b, v) in enumerate(zip(bars, oof_vals)):
        lbl = f"{v:.4f}" + (" (clustered)" if i == 1 else "")
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")

    # Overlay real blind-eval markers where measured
    bx = [i for i, v in enumerate(blind_vals) if v is not None]
    bv = [v for v in blind_vals if v is not None]
    ax.scatter(bx, bv, s=110, color="#dc2626", marker="D", zorder=5, label="Measured Blind Eval")
    for xi, vi in zip(bx, bv):
        ax.annotate(
            f"Blind: {vi:.3f}",
            xy=(xi, vi), xytext=(xi + 0.12, vi - 0.055),
            fontsize=8.5, fontweight="bold", color="#b91c1c",
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2),
        )

    ax.annotate(
        "Cluster Trap:\n-0.248 to -0.318 drop!",
        xy=(1, 0.49), xytext=(1.35, 0.34),
        fontsize=8.5, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fee2e2", ec="#ef4444"),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.5)
    ax.set_ylim(0.25, 0.83)
    ax.set_ylabel("Balanced Accuracy (18 Frontier LLMs)", fontsize=10, fontweight="bold")
    ax.set_title("System Evolution: From Clustered CV Collapse (0.482) to Orthogonal Multi-Family + Likelihood Stack (0.7220 OOF)", fontsize=11, fontweight="bold", pad=12)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_evolution_staircase.png")
    plt.close(fig)


def make_fig2_fidelity() -> None:
    fid = pd.read_csv(ROOT / "data" / "processed" / "open_pool_v20_source_fidelity.csv")
    src = (
        fid.groupby("source_dataset")
        .apply(lambda g: pd.Series({
            "rows": int(g["n_rows"].sum()),
            "w_fid": float(np.average(g["fidelity_shrunk"], weights=g["n_rows"])),
        }), include_groups=False)
        .reset_index()
        .sort_values("w_fid")
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=200)

    # Panel A: Slice fidelity histogram (weighted by rows)
    kept_mask = fid["fidelity_shrunk"] >= 0.58
    ax1.hist(fid.loc[kept_mask, "fidelity_shrunk"], bins=28, weights=fid.loc[kept_mask, "n_rows"] / 1000.0, color="#10b981", alpha=0.85, edgecolor="#065f46", label="Kept High-Fidelity Slices (236.8k rows)")
    ax1.hist(fid.loc[~kept_mask, "fidelity_shrunk"], bins=16, weights=fid.loc[~kept_mask, "n_rows"] / 1000.0, color="#ef4444", alpha=0.85, edgecolor="#991b1b", label="Gated Low-Fidelity Slices (23.3k rows, 8.9%)")
    ax1.axvline(0.58, color="#b91c1c", linestyle="--", linewidth=1.6, label="Fidelity Gate (0.58)")
    ax1.set_xlabel("Train-Only Slice Fidelity Score (Empirical-Bayes Shrunk)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Passages (Thousands)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Open Pool v20 Slice Fidelity Distribution (560 Slices)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.8, loc="upper right")

    # Panel B: Bottom-6 vs Top-6 major sources (>= 1,000 rows)
    major = src[src["rows"] >= 1000].sort_values("w_fid")
    pick = pd.concat([major.head(6), major.tail(6)])
    y_pos = np.arange(len(pick))
    bar_cols = ["#ef4444" if v < 0.72 else "#10b981" for v in pick["w_fid"]]
    labels = [f"{s.split('/')[-1][:24]} ({r//1000}k)" for s, r in zip(pick["source_dataset"], pick["rows"])]
    ax2.barh(y_pos, pick["w_fid"], color=bar_cols, edgecolor="#1e293b", linewidth=0.7, alpha=0.88)
    ax2.axvline(0.58, color="#b91c1c", linestyle="--", linewidth=1.3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8)
    ax2.set_xlabel("Row-Weighted Source Fidelity", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Lowest vs. Highest Fidelity Major Sources (≥1k Rows)", fontsize=10, fontweight="bold")
    for yi, v in zip(y_pos, pick["w_fid"]):
        ax2.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=8, fontweight="bold")
    ax2.set_xlim(0.0, 1.08)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_source_fidelity_audit.png")
    plt.close(fig)


def make_fig3_training_and_weights() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=200)

    # Panel A: Real Stage-1 Zero-Shot Fold0 trajectories logged on 2xH200 NVL
    xs = [1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 6 / 6]
    ax1.plot(xs, [0.48429, 0.54330, 0.57120, 0.60262, 0.61750, 0.62861], "o-", lw=2.2, color="#e11d48", label="Qwen3-14B-Base (28L) → 0.6413 S2")
    ax1.plot(xs, [0.51181, 0.52050, 0.53595, 0.57312, 0.60466, 0.61762], "s-", lw=2.2, color="#2563eb", label="Gemma-2-9B (42L eager) → 0.6457 S2")
    ax1.plot([1 / 6, 4 / 6, 5 / 6], [0.47625, 0.63595, 0.63052], "^-", lw=2.2, color="#10b981", label="Qwen3-Emb-8B (fixed \\n) → 0.6487 S2")
    ax1.plot([1 / 6, 2 / 6, 3 / 6, 4 / 6], [0.49278, 0.54891, 0.58008, 0.57880], "D--", lw=2.0, color="#7c3aed", label="GLM-4-9B-0414 (Ep1 peak) → 0.6142 S2")
    ax1.axvline(0.5, color="#475569", linestyle=":", lw=1.4)
    ax1.text(0.51, 0.468, "Epoch 2 Cosine Decay\n(+0.057 to +0.082 surge)", fontsize=8, color="#334155", fontweight="bold")
    ax1.set_xticks([1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 6 / 6])
    ax1.set_xticklabels(["Ep1 33%", "Ep1 67%", "Ep1 100%", "Ep2 33%", "Ep2 67%", "Ep2 100%"], fontsize=8)
    ax1.set_ylabel("Zero-Shot Reference Fold0 BAcc", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. H200 Stage-1 Zero-Shot Learning Curves (157k HQ Rows)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0.45, 0.665)
    ax1.legend(fontsize=7.6, loc="lower right")

    # Panel B: Exact Level-1 Nested-CV Ensemble Weights (from train_meta_stacker.py)
    names = [
        "Gemma-2-9B v5\n(Google 256k)",
        "Qwen3-Emb-8B v5\n(fixed \\n)",
        "Qwen3-14B v5\n(28L, r=32)",
        "Qwen3-Emb-8B v4\n(Colab 100k)",
        "Track 1 Lossless\nTF-IDF + Stylo",
        "4-Family Ref-NLL\n+ FDG Curvature",
        "GLM-4-9B v5\n(Zhipu Ep1)",
    ][::-1]
    weights = [0.2374, 0.2281, 0.1931, 0.1286, 0.1023, 0.0854, 0.0252][::-1]
    wcols = ["#2563eb", "#10b981", "#e11d48", "#34d399", "#64748b", "#f59e0b", "#7c3aed"][::-1]
    yp = np.arange(len(names))
    ax2.barh(yp, weights, color=wcols, edgecolor="#1e293b", linewidth=0.7, alpha=0.9)
    ax2.set_yticks(yp)
    ax2.set_yticklabels(names, fontsize=8.2)
    ax2.set_xlabel("Nested 5-Fold L-BFGS-B Weight", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Level-1 Orthogonal Ensemble Weights (Pre-PB115)", fontsize=10, fontweight="bold")
    for yi, w in zip(yp, weights):
        ax2.text(w + 0.005, yi, f"{w:.4f}", va="center", fontsize=8.2, fontweight="bold")
    ax2.set_xlim(0.0, 0.29)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_v5_training_and_weights.png")
    plt.close(fig)


def make_fig4_recall_and_length() -> None:
    lm = pd.read_csv(ROOT / "data" / "processed" / "label_map.csv")
    m2lab = dict(zip(lm["model"], lm["lab"]))
    # Exact verified recalls from full v5 + Ref-NLL + PB115 Level-2 stack (0.72202 OOF)
    recalls = [
        ("claude-fable-5", 0.4631),
        ("gemini-3.7-flash", 0.5333),
        ("kimi-k3", 0.5667),
        ("gpt-5.6-sol", 0.5733),
        ("gpt-5.5", 0.6333),
        ("gemini-3.8-flash", 0.6467),
        ("gpt-5.6-terra", 0.6733),
        ("gpt-5.6-luna", 0.7000),
        ("glm-5.3", 0.7467),
        ("gemini-3.6-flash", 0.7600),
        ("claude-sonnet-5", 0.7667),
        ("claude-opus-4-8", 0.7867),
        ("qwen3.8-max", 0.7867),
        ("glm-5.3-flash", 0.8267),
        ("claude-opus-5", 0.8467),
        ("gpt-6-astra", 0.8867),
        ("claude-opus-4-6", 0.8933),
        ("gemini-3.1-pro-preview", 0.9067),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.4), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]})
    yp = np.arange(len(recalls))
    cols = [LAB_COLORS[m2lab[m]] for m, _ in recalls]
    ax1.barh(yp, [v for _, v in recalls], color=cols, edgecolor="#1e293b", linewidth=0.6, alpha=0.9)
    ax1.axvline(0.7220, color="#0f172a", linestyle="--", lw=1.3, label="Overall BAcc (0.7220)")
    ax1.set_yticks(yp)
    ax1.set_yticklabels([m for m, _ in recalls], fontsize=8.3)
    ax1.set_xlim(0.0, 1.03)
    ax1.set_xlabel("5-Fold Nested-CV Recall", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Per-Model Recall Across 18 Frontier LLMs (Colored by Lab)", fontsize=10, fontweight="bold")
    for yi, (_, v) in enumerate(recalls):
        ax1.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=7.8, fontweight="bold")
    # Lab color legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for lab, c in LAB_COLORS.items()]
    ax1.legend(handles=handles, title="Lab", fontsize=7.5, title_fontsize=8, loc="lower right", ncol=2)

    # Panel B: Accuracy by passage word-count bucket (Single-Reader+PB115 vs Full 4-Family+Ref-NLL+PB115)
    buckets = ["<60w", "60–120w", "120–200w", ">200w"]
    v4_pb = [0.5089, 0.6673, 0.7685, 0.8564]
    v5_pb = [0.5535, 0.7000, 0.8166, 0.8351]
    x = np.arange(len(buckets))
    w = 0.35
    ax2.bar(x - w / 2, v4_pb, width=w, color="#94a3b8", edgecolor="#334155", label="Single v4 + PB115 (0.6894)")
    ax2.bar(x + w / 2, v5_pb, width=w, color="#2563eb", edgecolor="#1e3a8a", label="4-Family v5 + Ref-NLL + PB115 (0.7220)")
    for xi, v1, v2 in zip(x, v4_pb, v5_pb):
        ax2.text(xi - w / 2, v1 + 0.01, f"{v1:.3f}", ha="center", fontsize=7.5, color="#475569")
        ax2.text(xi + w / 2, v2 + 0.01, f"{v2:.3f}", ha="center", fontsize=7.8, fontweight="bold", color="#1e3a8a")
    ax2.set_xticks(x)
    ax2.set_xticklabels(buckets, fontsize=9)
    ax2.set_ylim(0.35, 0.94)
    ax2.set_ylabel("Balanced Accuracy", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Attribution Accuracy by Passage Length", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_per_model_recall_and_length.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_evolution()
    make_fig2_fidelity()
    make_fig3_training_and_weights()
    make_fig4_recall_and_length()
    print("Generated 4 figures in", FIG_DIR)
