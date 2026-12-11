"""Phase 2 Pillar 2: PB115 (GLM-5.3 + GLM-5.3-Flash) Token-Aligned Likelihood & Hybrid Calibration Engine.

Uses the 115 exact token-aligned generative likelihood features (54 summary/diff + 61 paired head/tail/high-entropy/
Fast-DetectGPT/rank-diff features from `data/external/pb115/`, matching `lumibee/ntl-prefixb-full-115` bit-for-bit):
1. Builds strict 5-fold prompt-grouped OOF predictions for BOTH:
   - Full 18-class generative likelihood classifier (LogisticRegression + LightGBM blend)
   - Dedicated 3-class `[other, glm-5.3, glm-5.3-flash]` marginal log-odds classifier (razor-sharp GLM discriminator!)
2. Implements coverage-gated hybrid calibration (`compute_pb115_delta`) that matches Kaggle 2xT4 test-time budgets
   (scoring only the top `max_cover` fraction of passages by reader `P(glm-5.3) + P(glm-5.3-flash)`!).
3. Saves OOF logits (`outputs/oof/pb115_18cls_logits.npy` & `outputs/oof/pb115_3cls_probs.npy`) + serializable
   full-train inference artifact (`outputs/meta/pb115_models.joblib`) for instant Kaggle submission integration.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, logsumexp
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import N_FOLDS, OUTPUTS_DIR, ROOT_DIR, SEED, find_data_file
from src.validation import FOLDS_PATH, LABEL_MAP_PATH

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

console = Console()
PB115_DIR = ROOT_DIR / "data" / "external" / "pb115"
OOF_DIR = OUTPUTS_DIR / "oof"
META_DIR = OUTPUTS_DIR / "meta"


def load_pb115_train_matrix(pb115_dir: Path = PB115_DIR) -> tuple[np.ndarray, list[str], dict]:
    """Load and align all 115 PB115 features strictly to official `train.csv` row order."""
    train_df = pd.read_csv(find_data_file("train"), usecols=["id", "model"], dtype={"id": str})
    spec = json.loads((pb115_dir / "spec.json").read_text())
    f_df = pd.read_csv(pb115_dir / "flash_features.csv", dtype={"id": str}).set_index("id")
    g_df = pd.read_csv(pb115_dir / "glm53_features.csv", dtype={"id": str}).set_index("id")
    p_df = pd.read_parquet(pb115_dir / "paired_token_features.parquet")

    ids = train_df["id"].tolist()
    assert set(ids).issubset(set(f_df.index)) and set(ids).issubset(set(g_df.index)), "PB115 ID mismatch with train.csv!"
    f_al = f_df.loc[ids]
    g_al = g_df.loc[ids]
    if "id" in p_df.columns:
        p_al = p_df.assign(id=p_df["id"].astype(str)).set_index("id").loc[ids]
    elif p_df.index.dtype == object or p_df.index.astype(str).isin(ids).all():
        p_al = p_df.copy()
        p_al.index = p_al.index.astype(str)
        p_al = p_al.loc[ids]
    else:
        assert len(p_df) == len(ids), f"Unexpected paired_token_features length {len(p_df)} != {len(ids)}"
        p_al = p_df.reset_index(drop=True)

    cols: dict[str, np.ndarray] = {}
    for c in spec["features_54"]:
        if c.startswith("flash:"):
            cols[c] = f_al[c.split(":", 1)[1]].to_numpy(dtype=np.float32)
        elif c.startswith("glm53:"):
            cols[c] = g_al[c.split(":", 1)[1]].to_numpy(dtype=np.float32)
        elif c.startswith("d:"):
            base = c.split(":", 1)[1]
            cols[c] = (g_al[base].to_numpy(dtype=np.float32) - f_al[base].to_numpy(dtype=np.float32))
    for c in spec["features_61"]:
        cols[c] = p_al[c].to_numpy(dtype=np.float32)

    feat_names = list(spec["features_54"]) + list(spec["features_61"])
    X = np.column_stack([np.nan_to_num(cols[c], nan=0.0, posinf=0.0, neginf=0.0) for c in feat_names]).astype(np.float32)
    return X, feat_names, spec


def _make_lr_pipeline(C: float = 0.25) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", RobustScaler(quantile_range=(5.0, 95.0))),
        ("clf", LogisticRegression(C=C, max_iter=1500, class_weight="balanced", random_state=SEED)),
    ])


def _fit_lgb(X_tr: np.ndarray, y_tr: np.ndarray, n_classes: int, seed: int = SEED):
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=n_classes,
        n_estimators=260,
        learning_rate=0.035,
        num_leaves=15,
        min_child_samples=25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.55,
        reg_alpha=1.5,
        reg_lambda=5.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)
    return model


def p3_to_marginal_logodds_18(p3: np.ndarray, g53_idx: int, gf_idx: int, n_classes: int = 18) -> np.ndarray:
    """Convert 3-class `[other, glm-5.3, glm-5.3-flash]` probs -> zero-baseline 18-class marginal log-odds."""
    p3 = np.clip(p3, 1e-6, 1.0 - 1e-6)
    p3 = p3 / p3.sum(axis=1, keepdims=True)
    p_other_each = p3[:, 0] / float(n_classes - 2)
    delta = np.zeros((len(p3), n_classes), dtype=np.float64)
    delta[:, g53_idx] = np.log(p3[:, 1]) - np.log(p_other_each)
    delta[:, gf_idx] = np.log(p3[:, 2]) - np.log(p_other_each)
    return delta


def _mean_entropy(logits: np.ndarray) -> float:
    lp = log_softmax(logits, axis=1)
    p = np.exp(lp)
    return float(-(p * lp).sum(axis=1).mean())


def match_temp_to_entropy(logits: np.ndarray, target_h: float) -> float:
    res = minimize_scalar(
        lambda t: (_mean_entropy(logits / t) - target_h) ** 2,
        bounds=(0.15, 8.0),
        method="bounded",
    )
    return float(res.x)


def apply_pb115_hybrid_blend(
    reader_logits: np.ndarray,
    pb18_logp: np.ndarray,
    pb3_probs: np.ndarray,
    g53_idx: int,
    gf_idx: int,
    w18: float = 0.22,
    w3: float = 0.45,
    max_cover: float = 1.0,
) -> np.ndarray:
    """Blend PB115 18-class log-probs + 3-class GLM marginal log-odds onto reader log-probs.
    Supports Kaggle 2xT4 coverage gating (`max_cover=0.40` -> only modifies top 40% GLM-candidate rows!).
    """
    r_lp = log_softmax(reader_logits, axis=1)
    n, c = r_lp.shape
    if max_cover < 1.0:
        r_p = np.exp(r_lp)
        glm_score = r_p[:, g53_idx] + r_p[:, gf_idx]
        k = max(1, int(round(n * max_cover)))
        sel = np.argsort(-glm_score)[:k]
        mask = np.zeros(n, dtype=bool)
        mask[sel] = True
    else:
        mask = np.ones(n, dtype=bool)

    m3 = p3_to_marginal_logodds_18(pb3_probs, g53_idx, gf_idx, n_classes=c)
    out = r_lp.copy()
    out[mask] = r_lp[mask] + w18 * pb18_logp[mask] + w3 * m3[mask]
    return out - logsumexp(out, axis=1, keepdims=True)


def train_and_evaluate_pb115(pb115_dir: Path = PB115_DIR) -> dict:
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    y = folds_df["label_idx"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    m2i = dict(zip(label_map["model"], label_map["label_idx"]))
    g53_idx, gf_idx = int(m2i["glm-5.3"]), int(m2i["glm-5.3-flash"])
    n_classes = len(label_map)

    X, feat_names, spec = load_pb115_train_matrix(pb115_dir)
    # 3-class target: 0=other, 1=glm-5.3, 2=glm-5.3-flash
    y3 = np.where(y == g53_idx, 1, np.where(y == gf_idx, 2, 0)).astype(np.int64)

    oof_18_lr = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_18_lgb = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_3_lr = np.zeros((len(y), 3), dtype=np.float64)
    oof_3_lgb = np.zeros((len(y), 3), dtype=np.float64)

    for f in range(N_FOLDS):
        tr, va = (folds != f), (folds == f)
        lr18 = _make_lr_pipeline(C=0.18).fit(X[tr], y[tr])
        oof_18_lr[va] = lr18.predict_proba(X[va])

        lr3 = _make_lr_pipeline(C=0.15).fit(X[tr], y3[tr])
        oof_3_lr[va] = lr3.predict_proba(X[va])

        if HAS_LGB:
            lgb18 = _fit_lgb(X[tr], y[tr], n_classes, seed=SEED + f)
            oof_18_lgb[va] = lgb18.predict_proba(X[va])
            lgb3 = _fit_lgb(X[tr], y3[tr], 3, seed=SEED + 100 + f)
            oof_3_lgb[va] = lgb3.predict_proba(X[va])

    if HAS_LGB:
        oof_18_p = 0.50 * oof_18_lr + 0.50 * oof_18_lgb
        oof_3_p = 0.45 * oof_3_lr + 0.55 * oof_3_lgb
    else:
        oof_18_p = oof_18_lr
        oof_3_p = oof_3_lr

    oof_18_lp = np.log(np.clip(oof_18_p, 1e-7, 1.0))
    oof_18_lp -= logsumexp(oof_18_lp, axis=1, keepdims=True)

    bacc_18 = balanced_accuracy_score(y, oof_18_lp.argmax(1))
    bacc_3 = balanced_accuracy_score(y3, oof_3_p.argmax(1))
    auc_g53 = roc_auc_score((y == g53_idx).astype(int), oof_3_p[:, 1])
    auc_gf = roc_auc_score((y == gf_idx).astype(int), oof_3_p[:, 2])

    console.rule("[bold magenta]Phase 2 Pillar 2: PB115 (GLM-5.3 + GLM-5.3-Flash) 5-Fold Prompt-Grouped OOF")
    console.print(f"  PB115 Standalone 18-Class OOF BAcc = [bold cyan]{bacc_18:.5f}[/bold cyan]")
    console.print(f"  PB115 3-Class [Other / GLM-5.3 / Flash] BAcc = [bold green]{bacc_3:.5f}[/bold green]")
    console.print(f"  ROC-AUC: glm-5.3 = [bold green]{auc_g53:.5f}[/bold green] | glm-5.3-flash = [bold green]{auc_gf:.5f}[/bold green]")

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OOF_DIR / "pb115_18cls_logits.npy", oof_18_lp.astype(np.float32))
    np.save(OOF_DIR / "pb115_3cls_probs.npy", oof_3_p.astype(np.float32))

    # Fit full-train deployment bundle for Kaggle test-time PB115 inference
    full_lr18 = _make_lr_pipeline(C=0.18).fit(X, y)
    full_lr3 = _make_lr_pipeline(C=0.15).fit(X, y3)
    bundle = {
        "feat_names": feat_names,
        "spec": spec,
        "g53_idx": g53_idx,
        "gf_idx": gf_idx,
        "lr18": full_lr18,
        "lr3": full_lr3,
        "lgb18": _fit_lgb(X, y, n_classes, seed=SEED) if HAS_LGB else None,
        "lgb3": _fit_lgb(X, y3, 3, seed=SEED + 100) if HAS_LGB else None,
    }
    joblib.dump(bundle, META_DIR / "pb115_models.joblib", compress=3)

    # Measure immediate OOF gain on top of our existing pure single-passage model(s)!
    tbl = Table(title="Measured PB115 Gain on Top of Existing Single-Passage Models (Strict 5-Fold OOF)")
    for col in ["Base Reader", "Base OOF", "+PB115 (40% Cover)", "+PB115 (100% Cover)", "Delta (40%)"]:
        tbl.add_column(col, justify="right" if col != "Base Reader" else "left")

    for p in sorted(list(OOF_DIR.glob("*_v5*_logits.npy")) + list(OOF_DIR.glob("*_v4*_logits.npy"))):
        name = p.stem.replace("_logits", "")
        lg = np.load(p)
        base_b = balanced_accuracy_score(y, lg.argmax(1))
        b40 = balanced_accuracy_score(y, apply_pb115_hybrid_blend(lg, oof_18_lp, oof_3_p, g53_idx, gf_idx, max_cover=0.40).argmax(1))
        b100 = balanced_accuracy_score(y, apply_pb115_hybrid_blend(lg, oof_18_lp, oof_3_p, g53_idx, gf_idx, max_cover=1.00).argmax(1))
        tbl.add_row(name, f"{base_b:.5f}", f"{b40:.5f}", f"{b100:.5f}", f"{b40 - base_b:+.5f}")
    console.print(tbl)
    return {"bacc_18": bacc_18, "bacc_3": bacc_3, "auc_g53": auc_g53, "auc_gf": auc_gf}


if __name__ == "__main__":
    train_and_evaluate_pb115()
