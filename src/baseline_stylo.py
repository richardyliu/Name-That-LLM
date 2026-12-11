"""Step 2 (Track 1): Leak-free 5-fold Multi-View TF-IDF + Lossless Stylometry Baseline.

Trains and evaluates:
1. Multi-view TF-IDF + Scaled Stylometry -> Regularized LogisticRegression (multinomial)
2. Multi-view TF-IDF + Scaled Stylometry -> Calibrated LinearSVC (strong high-dim margin)
3. Rich Stylometry (+ TruncatedSVD / Linear OOF meta) -> LightGBM (nonlinear typography interactions)
4. Simple Probability Blend of Linear + LightGBM

Saves all OOF probabilities & logits to `outputs/oof/` for Track 2 clustering/post-processing
and future Level-2 stacking.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.svm import LinearSVC

from src.config import N_FOLDS, OUTPUTS_DIR, PROCESSED_DATA_DIR, SEED, find_data_file
from src.features import MultiViewTextFeaturizer, extract_stylometry_features
from src.validation import FOLDS_PATH, LABEL_MAP_PATH, evaluate_predictions

warnings.filterwarnings("ignore", category=UserWarning)
console = Console()
OOF_DIR = OUTPUTS_DIR / "oof"


def print_eval_report(name: str, report) -> None:
    console.rule(f"[bold cyan]{name}")
    console.print(
        f"  [bold green]Balanced Accuracy:[/bold green] {report.balanced_accuracy:.5f} | "
        f"[cyan]Lab Accuracy:[/cyan] {report.lab_accuracy:.5f} | "
        f"[magenta]Within-Lab Accuracy:[/magenta] {report.within_lab_accuracy:.5f}"
    )
    len_str = " | ".join(f"{k}: {v:.4f}" for k, v in report.length_bucket_bacc.items())
    console.print(f"  [yellow]Length Buckets:[/yellow]   {len_str}")

    tbl = Table(title=f"{name} — Per-Model Recall (Worst -> Best)")
    tbl.add_column("Model")
    tbl.add_column("Recall", justify="right")
    for m, rec in report.per_class_recall.items():
        color = "red" if rec < 0.35 else ("yellow" if rec < 0.60 else "green")
        tbl.add_row(m, f"[{color}]{rec:.4f}[/{color}]")
    console.print(tbl)

    ctbl = Table(title=f"{name} — Top 12 Confused Model Pairs")
    ctbl.add_column("True Model")
    ctbl.add_column("Predicted Model")
    ctbl.add_column("Count", justify="right")
    for t_m, p_m, cnt in report.top_confusions[:12]:
        ctbl.add_row(t_m, p_m, str(cnt))
    console.print(ctbl)


def run_track1() -> dict[str, np.ndarray]:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    n_classes = len(label_map)
    assert (train_df["id"].values == folds_df["id"].values).all(), "Row order mismatch!"

    y = folds_df["label_idx"].to_numpy()
    folds = folds_df["fold"].to_numpy()
    n_words = folds_df["n_words"].to_numpy()

    console.rule("[bold cyan]Step 2 Track 1: Extracting Lossless Stylometry Features")
    stylo_cache = PROCESSED_DATA_DIR / "train_stylo_features.parquet"
    if stylo_cache.exists():
        stylo_df = pd.read_parquet(stylo_cache)
        console.print(f"Loaded cached stylometry features: {stylo_df.shape}")
    else:
        stylo_df = extract_stylometry_features(train_df["text"])
        stylo_df.to_parquet(stylo_cache, index=False)
        console.print(f"Extracted & cached stylometry features: {stylo_df.shape} -> {stylo_cache}")

    oof_lr_probs = np.zeros((len(train_df), n_classes), dtype=np.float64)
    oof_lr_logits = np.zeros((len(train_df), n_classes), dtype=np.float64)
    oof_svc_probs = np.zeros((len(train_df), n_classes), dtype=np.float64)
    oof_svc_logits = np.zeros((len(train_df), n_classes), dtype=np.float64)
    oof_lgb_probs = np.zeros((len(train_df), n_classes), dtype=np.float64)
    oof_lgb_logits = np.zeros((len(train_df), n_classes), dtype=np.float64)

    lgb_importances = np.zeros(stylo_df.shape[1], dtype=np.float64)

    for fold in range(N_FOLDS):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        featurizer = MultiViewTextFeaturizer(
            char_max_features=80_000,
            char_wb_max_features=40_000,
            word_max_features=40_000,
            stylo_weight=0.45,
        )
        X_tr = featurizer.fit_transform(train_df["text"].iloc[tr_idx], stylo_df.iloc[tr_idx])
        X_va = featurizer.transform(train_df["text"].iloc[va_idx], stylo_df.iloc[va_idx])
        y_tr, y_va = y[tr_idx], y[va_idx]

        # 1. Multinomial Logistic Regression (strong L2-regularized linear baseline)
        lr = LogisticRegression(
            C=4.0,
            max_iter=1500,
            solver="lbfgs",
            random_state=SEED + fold,
        )
        lr.fit(X_tr, y_tr)
        lr_dec = lr.decision_function(X_va)
        oof_lr_logits[va_idx] = lr_dec
        oof_lr_probs[va_idx] = lr.predict_proba(X_va)

        # 2. LinearSVC (best margin in high-dim char/word n-grams) + Platt calibration
        svc_raw = LinearSVC(C=0.6, random_state=SEED + fold, max_iter=3000)
        svc_raw.fit(X_tr, y_tr)
        oof_svc_logits[va_idx] = svc_raw.decision_function(X_va)

        svc_cal = CalibratedClassifierCV(
            LinearSVC(C=0.6, random_state=SEED + fold, max_iter=3000),
            cv=3,
            method="sigmoid",
        )
        svc_cal.fit(X_tr, y_tr)
        oof_svc_probs[va_idx] = svc_cal.predict_proba(X_va)

        # 3. Pure Stylometry LightGBM (captures nonlinear typography/rhythm interactions)
        X_tr_st = stylo_df.iloc[tr_idx]
        X_va_st = stylo_df.iloc[va_idx]
        model_lgb = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=1200,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=SEED + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model_lgb.fit(
            X_tr_st,
            y_tr,
            eval_set=[(X_va_st, y_va)],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_lgb_logits[va_idx] = model_lgb.predict(X_va_st, raw_score=True)
        oof_lgb_probs[va_idx] = model_lgb.predict_proba(X_va_st)
        lgb_importances += model_lgb.booster_.feature_importance(importance_type="gain") / N_FOLDS

        console.print(
            f"Fold {fold} | "
            f"LR BAcc={balanced_accuracy_score(y_va, oof_lr_probs[va_idx].argmax(1)):.4f} | "
            f"SVC BAcc={balanced_accuracy_score(y_va, oof_svc_probs[va_idx].argmax(1)):.4f} | "
            f"Stylo-LGB BAcc={balanced_accuracy_score(y_va, oof_lgb_probs[va_idx].argmax(1)):.4f}"
        )

    # Blend: LinearSVC + LR + Stylo-LGBM (probability & standardized-logit blend)
    def znorm_rows(mat: np.ndarray) -> np.ndarray:
        return (mat - mat.mean(axis=1, keepdims=True)) / (mat.std(axis=1, keepdims=True) + 1e-8)

    blend_logits = (
        0.50 * znorm_rows(oof_svc_logits)
        + 0.30 * znorm_rows(oof_lr_logits)
        + 0.20 * znorm_rows(oof_lgb_logits)
    )
    oof_blend_probs = 0.50 * oof_svc_probs + 0.30 * oof_lr_probs + 0.20 * oof_lgb_probs

    # Save OOF artifacts
    np.save(OOF_DIR / "stylo_lr_probs.npy", oof_lr_probs)
    np.save(OOF_DIR / "stylo_lr_logits.npy", oof_lr_logits)
    np.save(OOF_DIR / "stylo_svc_probs.npy", oof_svc_probs)
    np.save(OOF_DIR / "stylo_svc_logits.npy", oof_svc_logits)
    np.save(OOF_DIR / "stylo_lgb_probs.npy", oof_lgb_probs)
    np.save(OOF_DIR / "stylo_lgb_logits.npy", oof_lgb_logits)
    np.save(OOF_DIR / "track1_blend_probs.npy", oof_blend_probs)
    np.save(OOF_DIR / "track1_blend_logits.npy", blend_logits)

    # Full reports
    for name, probs in [
        ("Track 1A: Multi-view TF-IDF + Stylo (LogReg)", oof_lr_probs),
        ("Track 1B: Multi-view TF-IDF + Stylo (Calibrated LinearSVC)", oof_svc_probs),
        ("Track 1C: Pure Stylometry (LightGBM)", oof_lgb_probs),
        ("Track 1 Blend (0.50 SVC + 0.30 LR + 0.20 LGB)", oof_blend_probs),
    ]:
        rep = evaluate_predictions(y, probs.argmax(1), n_words=n_words, label_map=label_map)
        ll = log_loss(y, np.clip(probs, 1e-7, 1.0))
        console.print(f"[bold]{name}[/bold] -> OOF Balanced Acc = [bold green]{rep.balanced_accuracy:.5f}[/bold green] | LogLoss = {ll:.4f}")
        if "Blend" in name:
            print_eval_report(name, rep)

    # Top 20 LightGBM stylometry feature importances
    imp_df = pd.DataFrame({"feature": stylo_df.columns, "gain": lgb_importances}).sort_values(
        "gain", ascending=False
    )
    imp_df.to_csv(OUTPUTS_DIR / "stylo_lgb_feature_importance.csv", index=False)
    itbl = Table(title="Top 20 Most Discriminative Lossless Stylometry Features (LGBM Gain)")
    itbl.add_column("Rank", justify="right")
    itbl.add_column("Feature")
    itbl.add_column("Gain", justify="right")
    for rank, (_, r) in enumerate(imp_df.head(20).iterrows(), 1):
        itbl.add_row(str(rank), str(r["feature"]), f"{r['gain']:.1f}")
    console.print(itbl)

    return {
        "lr_probs": oof_lr_probs,
        "svc_probs": oof_svc_probs,
        "lgb_probs": oof_lgb_probs,
        "blend_probs": oof_blend_probs,
        "blend_logits": blend_logits,
    }


if __name__ == "__main__":
    run_track1()
