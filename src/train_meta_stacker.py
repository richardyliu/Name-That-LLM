"""Phase 2 Pillar 3: Strict 5-Fold Prompt-Grouped Level-2 Meta-Stacker (Zero Test Clustering!).

Fuses ALL orthogonal signals available at any stage (automatically discovers whatever is present!):
  1. Multi-family Pure Single-Passage Readers (`*_v6_s2`, `*_v5_s2`, `*_v4_s2`) — calibrated log-probs + entropy + margin
  2. PB115 (`GLM-5.3` + `GLM-5.3-Flash`) 115 Token-Aligned Likelihoods (both 18-class & 3-class GLM marginal log-odds!)
  3. Multi-Family Reference Causal-LM NLL + Fast-DetectGPT Curvature (`outputs/features/ref_*_train.parquet` + cross-family deltas!)
  4. Lossless Stylometry Sibling Residual (190 punctuation/typography/cadence features preserving total lab mass!)
  5. Mild Global Prior-Preserving Sinkhorn (strictly validated on BOTH full 5-fold OOF and 20 realistic 1-2/prompt skewed scenarios!)

Saves a lightweight deployment artifact (`outputs/meta/meta_stacker_v2.joblib`) ready for Kaggle submission.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.baseline_stylo import print_eval_report
from src.config import N_FOLDS, OUTPUTS_DIR, SEED, find_data_file
from src.eval_single_passage import (
    generate_realistic_1to2_scenarios,
    mass_preserving_sibling_residual_cv,
    mild_global_sinkhorn,
)
from src.features import extract_stylometry_features
from src.optimize_ensemble import optimize_convex_lbfgs_nested_cv
from src.pb115_engine import PB115_DIR, apply_pb115_hybrid_blend, train_and_evaluate_pb115
from src.postprocess import fit_temperature
from src.validation import FOLDS_PATH, LABEL_MAP_PATH, evaluate_predictions

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

console = Console()
OOF_DIR = OUTPUTS_DIR / "oof"
FEAT_DIR = OUTPUTS_DIR / "features"
META_DIR = OUTPUTS_DIR / "meta"


def load_ref_nll_matrix(train_ids: list[str]) -> tuple[np.ndarray | None, list[str]]:
    """Load all `outputs/features/ref_*_train.parquet` files and append cross-family NLL/FDG/BPC deltas."""
    files = sorted(FEAT_DIR.glob("ref_*_train.parquet"))
    if not files:
        return None, []
    dfs = []
    prefixes = []
    for fp in files:
        df = pd.read_parquet(fp)
        df["id"] = df["id"].astype(str)
        df = df.set_index("id").loc[train_ids]
        dfs.append(df)
        prefixes.append(fp.stem.replace("_train", ""))
    merged = pd.concat(dfs, axis=1)

    # Add pairwise cross-family differential signals (huge for separating Qwen / Gemini / GLM / Claude / GPT!)
    diff_cols: dict[str, np.ndarray] = {}
    for i in range(len(prefixes)):
        for j in range(i + 1, len(prefixes)):
            p1, p2 = prefixes[i], prefixes[j]
            for stat in ("lp_mean", "lp_q50", "bpc", "fdg", "ent_mean", "top1"):
                c1, c2 = f"{p1}:{stat}", f"{p2}:{stat}"
                if c1 in merged.columns and c2 in merged.columns:
                    diff_cols[f"xdelta:{p1}-{p2}:{stat}"] = (
                        merged[c1].to_numpy(dtype=np.float32) - merged[c2].to_numpy(dtype=np.float32)
                    )
    if diff_cols:
        merged = pd.concat([merged, pd.DataFrame(diff_cols, index=merged.index)], axis=1)
    X = np.nan_to_num(merged.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X, list(merged.columns)


def fit_ref_nll_oof(X_ref: np.ndarray, y: np.ndarray, folds: np.ndarray, n_classes: int) -> tuple[np.ndarray, dict]:
    """Train strict 5-fold prompt-grouped LR + LightGBM classifier on Multi-Family Ref-NLL features."""
    oof_lr = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_lgb = np.zeros((len(y), n_classes), dtype=np.float64)
    for f in range(N_FOLDS):
        tr, va = (folds != f), (folds == f)
        lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler(quantile_range=(5.0, 95.0))),
            ("clf", LogisticRegression(C=0.20, max_iter=1200, class_weight="balanced", random_state=SEED)),
        ]).fit(X_ref[tr], y[tr])
        oof_lr[va] = lr.predict_proba(X_ref[va])
        if HAS_LGB:
            mdl = lgb.LGBMClassifier(
                objective="multiclass", num_class=n_classes,
                n_estimators=220, learning_rate=0.035, num_leaves=15, min_child_samples=25,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
                reg_alpha=1.5, reg_lambda=5.0, class_weight="balanced",
                random_state=SEED + f, n_jobs=-1, verbose=-1,
            ).fit(X_ref[tr], y[tr])
            oof_lgb[va] = mdl.predict_proba(X_ref[va])
    probs = (0.50 * oof_lr + 0.50 * oof_lgb) if HAS_LGB else oof_lr
    lp = np.log(np.clip(probs, 1e-7, 1.0))
    lp -= logsumexp(lp, axis=1, keepdims=True)

    full_lr = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", RobustScaler(quantile_range=(5.0, 95.0))),
        ("clf", LogisticRegression(C=0.20, max_iter=1200, class_weight="balanced", random_state=SEED)),
    ]).fit(X_ref, y)
    full_lgb = None
    if HAS_LGB:
        full_lgb = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_classes,
            n_estimators=220, learning_rate=0.035, num_leaves=15, min_child_samples=25,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            reg_alpha=1.5, reg_lambda=5.0, class_weight="balanced",
            random_state=SEED, n_jobs=-1, verbose=-1,
        ).fit(X_ref, y)
    return lp, {"lr": full_lr, "lgb": full_lgb}


def tune_pb115_weights_nested_cv(
    reader_lp: np.ndarray,
    pb18_lp: np.ndarray,
    pb3_p: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    g53_idx: int,
    gf_idx: int,
    max_cover: float = 0.40,
) -> tuple[np.ndarray, dict]:
    """Optimize `(w18, w3)` via nested 5-fold prompt-grouped CV minimizing log-loss (zero BA overfit!)."""
    oof_out = np.zeros_like(reader_lp, dtype=np.float64)
    ws = []
    for f in range(N_FOLDS):
        tr, va = (folds != f), (folds == f)
        def obj(params: np.ndarray) -> float:
            w18, w3 = float(params[0]), float(params[1])
            bl = apply_pb115_hybrid_blend(reader_lp[tr], pb18_lp[tr], pb3_p[tr], g53_idx, gf_idx, w18=w18, w3=w3, max_cover=max_cover)
            return float(log_loss(y[tr], np.exp(bl)))
        res = minimize(obj, x0=np.array([0.20, 0.40]), bounds=[(0.0, 0.80), (0.0, 1.20)], method="L-BFGS-B")
        w18_f, w3_f = float(res.x[0]), float(res.x[1])
        ws.append((w18_f, w3_f))
        oof_out[va] = apply_pb115_hybrid_blend(reader_lp[va], pb18_lp[va], pb3_p[va], g53_idx, gf_idx, w18=w18_f, w3=w3_f, max_cover=max_cover)
    mean_w18 = float(np.mean([w[0] for w in ws]))
    mean_w3 = float(np.mean([w[1] for w in ws]))
    return oof_out, {"w18": mean_w18, "w3": mean_w3, "max_cover": max_cover}


def build_meta_stacker(max_cover: float = 0.40) -> None:
    train_df = pd.read_csv(find_data_file("train"), dtype={"id": str})
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    y = folds_df["label_idx"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    n_words = folds_df["n_words"].to_numpy()
    m2i = dict(zip(label_map["model"], label_map["label_idx"]))
    g53_idx, gf_idx = int(m2i["glm-5.3"]), int(m2i["glm-5.3-flash"])
    n_classes = len(label_map)

    console.rule("[bold cyan]Phase 2 Level-2 Meta-Stacker (Strict 5-Fold Prompt-Grouped Nested CV)")

    # 1. Discover all single-passage reader OOFs (v6 Phase2 + v5 H200 + v4)
    pool: dict[str, np.ndarray] = {}
    for pat in ("*_v6*_logits.npy", "*_v5*_logits.npy", "*_v4*_logits.npy"):
        for p in sorted(OOF_DIR.glob(pat)):
            name = p.stem.replace("_logits", "")
            lg = np.load(p)
            console.print(f"  [bold green]Reader {name:<30}[/bold green] OOF BAcc = {balanced_accuracy_score(y, lg.argmax(1)):.5f}")
            pool[name] = lg
    assert pool, "No v4/v5/v6 single-passage reader OOFs found in outputs/oof/!"

    # 2. Optional Multi-Family Reference Causal-LM NLL + FDG Curvature head
    X_ref, ref_cols = load_ref_nll_matrix(train_df["id"].tolist())
    ref_bundle = None
    if X_ref is not None:
        ref_lp, ref_bundle = fit_ref_nll_oof(X_ref, y, folds, n_classes)
        console.print(f"  [bold magenta]Multi-Family Ref-NLL ({len(ref_cols)} feats)[/bold magenta] OOF BAcc = {balanced_accuracy_score(y, ref_lp.argmax(1)):.5f}")
        pool["ref_nll_multifamily"] = ref_lp

    # Optional Track 1 lossless TF-IDF + stylometry
    t1_path = OOF_DIR / "track1_blend_logits.npy"
    if t1_path.exists():
        t1_lg = np.load(t1_path)
        console.print(f"  [cyan]Track1 Lossless TFIDF+Stylo[/cyan]          OOF BAcc = {balanced_accuracy_score(y, t1_lg.argmax(1)):.5f}")
        pool["track1_tfidf_stylo"] = t1_lg

    # Convex Nested-CV blend of readers (+ Ref-NLL + Track1)
    ens_raw, weights = optimize_convex_lbfgs_nested_cv(pool, y, folds, l2_reg=0.015)
    T_ens = fit_temperature(ens_raw, y)
    reader_lp = log_softmax(ens_raw / T_ens, axis=1)

    console.print("\n[bold]Level-1 Nested-CV Ensemble Weights:[/bold]")
    for k, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        if w >= 0.005:
            console.print(f"  {k:<32}: {w:.4f}")

    # 3. Pillar 2: PB115 (GLM-5.3 + GLM-5.3-Flash) Token-Aligned Likelihood Stage
    pb18_path = OOF_DIR / "pb115_18cls_logits.npy"
    pb3_path = OOF_DIR / "pb115_3cls_probs.npy"
    if (not pb18_path.exists() or not pb3_path.exists()) and PB115_DIR.exists():
        train_and_evaluate_pb115(PB115_DIR)

    has_pb115 = pb18_path.exists() and pb3_path.exists()
    pb_cfg = None
    if has_pb115:
        pb18_lp = np.load(pb18_path).astype(np.float64)
        pb3_p = np.load(pb3_path).astype(np.float64)
        pb40_lp, pb_cfg = tune_pb115_weights_nested_cv(reader_lp, pb18_lp, pb3_p, y, folds, g53_idx, gf_idx, max_cover=max_cover)
        pb100_lp, _ = tune_pb115_weights_nested_cv(reader_lp, pb18_lp, pb3_p, y, folds, g53_idx, gf_idx, max_cover=1.00)
        console.print(
            f"\n[bold magenta]PB115 Nested-CV Calibrated Weights (cover={max_cover:.0%}):[/bold magenta] "
            f"w18={pb_cfg['w18']:.4f}, w3={pb_cfg['w3']:.4f}"
        )
    else:
        pb40_lp = reader_lp
        pb100_lp = reader_lp

    # 4. Mass-Preserving Lossless-Stylometry Sibling Residual + Mild Global Prior-Preserving Sinkhorn
    X_stylo = np.nan_to_num(extract_stylometry_features(train_df["text"]).to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sib_lp = mass_preserving_sibling_residual_cv(pb40_lp, X_stylo, y, folds, label_map, C=0.03, strength=0.12, margin_cap=0.65)
    sink_lp = mild_global_sinkhorn(pb40_lp, blend_w=0.25, target_mix=0.35)
    full_lp = mild_global_sinkhorn(sib_lp, blend_w=0.25, target_mix=0.35)

    scenarios = generate_realistic_1to2_scenarios(folds_df, n_scenarios=20)
    tbl = Table(title="Phase 2 Level-2 Meta-Stacker Ablation (Full 5-Fold OOF & 20 Realistic 1-2/Prompt Skewed Tests)")
    for c in ["Stage", "Full OOF BAcc", "LogLoss", "1-2/Prompt Skew", "Std"]:
        tbl.add_column(c, justify="right" if c != "Stage" else "left")

    variants = [
        ("1. Multi-Family Readers Only", reader_lp, False),
        (f"2. + PB115 Hybrid ({max_cover:.0%} Kaggle Cover)", pb40_lp, False),
        ("2b. + PB115 Hybrid (100% Cover Upper Bound)", pb100_lp, False),
        ("3. + PB115 + Mild Global Sinkhorn (0.25/0.35)", sink_lp, True),
        ("4. + PB115 + Stylo Sibling Residual + Mild Sinkhorn", full_lp, True),
    ]
    best_bacc = -1.0
    best_lp = reader_lp
    best_name = ""
    for name, lp, apply_sink_per_sc in variants:
        bf = balanced_accuracy_score(y, lp.argmax(1))
        ll = log_loss(y, np.exp(lp))
        sc_scores = []
        for idx in scenarios:
            if apply_sink_per_sc:
                src = sib_lp[idx] if "Residual" in name else pb40_lp[idx]
                pred = mild_global_sinkhorn(src, blend_w=0.25, target_mix=0.35).argmax(1)
            else:
                pred = lp[idx].argmax(1)
            sc_scores.append(balanced_accuracy_score(y[idx], pred))
        tbl.add_row(name, f"{bf:.5f}", f"{ll:.4f}", f"{np.mean(sc_scores):.5f}", f"{np.std(sc_scores):.5f}")
        if not name.startswith("2b.") and bf > best_bacc:
            best_bacc = bf
            best_lp = lp
            best_name = name

    console.print(tbl)
    rep = evaluate_predictions(y, best_lp.argmax(1), n_words=n_words, label_map=label_map)
    print_eval_report(f"Best Phase 2 Zero-Cluster Pipeline: {best_name}", rep)

    # Save serializable deployment metadata
    META_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "weights": weights,
        "T_ens": float(T_ens),
        "pb_cfg": pb_cfg,
        "ref_cols": ref_cols,
        "ref_bundle": ref_bundle,
        "best_stage": best_name,
        "best_oof_bacc": float(best_bacc),
    }
    joblib.dump(artifact, META_DIR / "meta_stacker_v2.joblib", compress=3)
    console.print(f"[bold green]Saved deployment artifact -> {META_DIR / 'meta_stacker_v2.joblib'}[/bold green]")


if __name__ == "__main__":
    build_meta_stacker(max_cover=0.40)
