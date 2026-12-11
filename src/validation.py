"""Step 1: Frozen 5-fold StratifiedGroupKFold + Evaluation Diagnostics + Unbalanced Test Simulator.

All downstream models (TF-IDF, GBDT, DeBERTa, LLM LoRA, Set Transformer, Post-processing)
MUST evaluate on the exact frozen splits generated here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    LENGTH_BINS,
    LENGTH_LABELS,
    N_FOLDS,
    PROCESSED_DATA_DIR,
    SEED,
    detect_columns,
    find_data_file,
    infer_lab,
)

console = Console()
FOLDS_PATH = PROCESSED_DATA_DIR / "folds.parquet"
LABEL_MAP_PATH = PROCESSED_DATA_DIR / "label_map.csv"


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def create_frozen_folds(overwrite: bool = False) -> pd.DataFrame:
    """Create and freeze 5-fold StratifiedGroupKFold grouped by prompt_id."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if FOLDS_PATH.exists() and not overwrite:
        console.print(f"[yellow]Frozen folds already exist at {FOLDS_PATH}. Loading...[/yellow]")
        return pd.read_parquet(FOLDS_PATH)

    train_path = find_data_file("train")
    df = load_table(train_path)
    cols = detect_columns(df, is_train=True)
    id_col = cols["id"]
    prompt_col = cols["prompt_id"]
    text_col = cols["text"]
    target_col = cols["target"]

    if not prompt_col or not target_col or not text_col:
        raise ValueError(f"Missing required columns in train: {cols}")

    # Deterministic sorted label encoding
    classes = sorted(df[target_col].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    label_map_df = pd.DataFrame(
        {
            "label_idx": list(range(len(classes))),
            "model": classes,
            "lab": [infer_lab(c) for c in classes],
        }
    )
    label_map_df.to_csv(LABEL_MAP_PATH, index=False)

    out = pd.DataFrame(
        {
            "row_idx": np.arange(len(df), dtype=np.int64),
            "id": df[id_col].values if id_col else np.arange(len(df)),
            "prompt_id": df[prompt_col].values,
            "model": df[target_col].values,
            "label_idx": df[target_col].map(label_to_idx).astype(np.int64).values,
            "lab": df[target_col].map(infer_lab).values,
            "n_words": df[text_col].fillna("").astype(str).str.split().str.len().astype(np.int32).values,
        }
    )

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    out["fold"] = -1
    for fold, (_, val_idx) in enumerate(
        sgkf.split(out, out["label_idx"], groups=out["prompt_id"])
    ):
        out.loc[val_idx, "fold"] = fold

    assert (out["fold"] >= 0).all(), "Some rows were not assigned a fold!"

    # Hard verification: ZERO prompt_id leakage across folds
    prompt_fold_counts = out.groupby("prompt_id")["fold"].nunique()
    leaked = (prompt_fold_counts > 1).sum()
    assert leaked == 0, f"Prompt leakage detected: {leaked} prompts span multiple folds!"

    out.to_parquet(FOLDS_PATH, index=False)
    console.print(f"[bold green]Created frozen {N_FOLDS}-fold StratifiedGroupKFold ->[/bold green] {FOLDS_PATH}")
    console.print(f"[bold green]Saved label map ({len(classes)} classes) ->[/bold green] {LABEL_MAP_PATH}")

    # Summary table
    tbl = Table(title="Frozen 5-Fold Split Summary")
    tbl.add_column("Fold")
    tbl.add_column("Rows")
    tbl.add_column("Unique Prompts")
    tbl.add_column("Min Class Count")
    tbl.add_column("Max Class Count")
    for f in range(N_FOLDS):
        sub = out[out["fold"] == f]
        vc = sub["label_idx"].value_counts()
        tbl.add_row(str(f), str(len(sub)), str(sub["prompt_id"].nunique()), str(vc.min()), str(vc.max()))
    console.print(tbl)
    return out


@dataclass
class EvalReport:
    balanced_accuracy: float
    lab_accuracy: float
    within_lab_accuracy: float
    per_class_recall: dict[str, float]
    length_bucket_bacc: dict[str, float]
    top_confusions: list[tuple[str, str, int]]


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_words: np.ndarray | None = None,
    label_map: pd.DataFrame | None = None,
) -> EvalReport:
    """Comprehensive diagnostic evaluation matching competition metric & sibling error analysis."""
    if label_map is None:
        label_map = pd.read_csv(LABEL_MAP_PATH)
    idx_to_model = dict(zip(label_map["label_idx"], label_map["model"]))
    idx_to_lab = dict(zip(label_map["label_idx"], label_map["lab"]))
    n_classes = len(label_map)

    bacc = float(balanced_accuracy_score(y_true, y_pred))

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    recalls = {}
    for i in range(n_classes):
        denom = cm[i].sum()
        recalls[idx_to_model[i]] = float(cm[i, i] / denom) if denom > 0 else np.nan

    true_labs = np.array([idx_to_lab[int(y)] for y in y_true])
    pred_labs = np.array([idx_to_lab[int(y)] for y in y_pred])
    lab_acc = float((true_labs == pred_labs).mean())

    same_lab_mask = true_labs == pred_labs
    within_lab_acc = (
        float((y_true[same_lab_mask] == y_pred[same_lab_mask]).mean())
        if same_lab_mask.any()
        else 0.0
    )

    length_bacc: dict[str, float] = {}
    if n_words is not None:
        buckets = pd.cut(n_words, bins=LENGTH_BINS, labels=LENGTH_LABELS)
        for lbl in LENGTH_LABELS:
            mask = np.asarray(buckets == lbl)
            if mask.sum() > 0:
                length_bacc[lbl] = float(balanced_accuracy_score(y_true[mask], y_pred[mask]))

    # Top off-diagonal confusions
    confusions = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                confusions.append((idx_to_model[i], idx_to_model[j], int(cm[i, j])))
    confusions.sort(key=lambda x: x[2], reverse=True)

    return EvalReport(
        balanced_accuracy=bacc,
        lab_accuracy=lab_acc,
        within_lab_accuracy=within_lab_acc,
        per_class_recall=dict(sorted(recalls.items(), key=lambda kv: kv[1])),
        length_bucket_bacc=length_bacc,
        top_confusions=confusions[:15],
    )


class TestSetSimulator:
    """Simulates hidden test set regimes from OOF folds:
    - Unseen prompts (grouped by prompt_id)
    - Unequal class frequencies (Dirichlet-sampled per-class retention probabilities)
    - Incomplete prompt clusters (at most 1 passage per model per prompt, variable cluster size)
    - Hidden prompt_id during inference
    """

    def __init__(
        self,
        folds_df: pd.DataFrame,
        n_scenarios: int = 20,
        min_keep_prob: float = 0.25,
        max_keep_prob: float = 0.95,
        seed: int = SEED,
    ):
        self.folds_df = folds_df.reset_index(drop=True)
        self.n_scenarios = n_scenarios
        self.min_keep_prob = min_keep_prob
        self.max_keep_prob = max_keep_prob
        self.seed = seed

    def generate_scenarios(self, fold: int | None = None) -> list[dict]:
        """Return a list of reproducible simulated test scenarios.

        Each scenario dict contains:
          - scenario_id: int
          - indices: np.ndarray of row indices into folds_df
          - class_keep_probs: np.ndarray of shape (n_classes,)
          - true_priors: np.ndarray of shape (n_classes,)
        """
        df = self.folds_df if fold is None else self.folds_df[self.folds_df["fold"] == fold]
        n_classes = int(self.folds_df["label_idx"].nunique())
        rng = np.random.default_rng(self.seed + (0 if fold is None else fold * 1000))

        scenarios = []
        for s_id in range(self.n_scenarios):
            # Sample uneven class retention rates (mix of mild and severe imbalance)
            if s_id % 3 == 0:
                # Mild imbalance
                raw = rng.uniform(0.55, 0.95, size=n_classes)
            elif s_id % 3 == 1:
                # Severe skew (some models 3-4x more frequent than others)
                raw = rng.beta(0.8, 0.8, size=n_classes)
                raw = self.min_keep_prob + raw * (self.max_keep_prob - self.min_keep_prob)
            else:
                # Lab-correlated imbalance (e.g. one provider under-represented)
                raw = rng.uniform(self.min_keep_prob, self.max_keep_prob, size=n_classes)

            # Sample rows independently per (prompt, model) according to class keep_prob
            row_probs = raw[df["label_idx"].to_numpy()]
            keep_mask = rng.random(len(df)) < row_probs

            # Guarantee every class has at least 5 samples for well-defined balanced accuracy
            labels = df["label_idx"].to_numpy()
            for c in range(n_classes):
                c_idx = np.where(labels == c)[0]
                if keep_mask[c_idx].sum() < 5 and len(c_idx) >= 5:
                    chosen = rng.choice(c_idx, size=5, replace=False)
                    keep_mask[chosen] = True

            kept_pos = df.index.to_numpy()[keep_mask]
            rng.shuffle(kept_pos)  # Destroy prompt ordering just like test.csv

            kept_labels = self.folds_df.loc[kept_pos, "label_idx"].to_numpy()
            counts = np.bincount(kept_labels, minlength=n_classes).astype(np.float64)
            true_priors = counts / counts.sum()

            scenarios.append(
                {
                    "scenario_id": s_id,
                    "indices": kept_pos,
                    "class_keep_probs": raw,
                    "true_priors": true_priors,
                }
            )
        return scenarios

    def evaluate_postprocessor(
        self,
        oof_probs: np.ndarray,
        predict_fn,
        fold: int | None = None,
    ) -> dict[str, float]:
        """Benchmark any inference/post-processing function across all unbalanced test scenarios.

        predict_fn(probs_subset, row_indices) -> pred_labels (np.ndarray of shape [M])
        Note: predict_fn MUST NOT peek at true prompt_id or labels!
        """
        scenarios = self.generate_scenarios(fold=fold)
        raw_scores = []
        post_scores = []

        for sc in scenarios:
            idx = sc["indices"]
            y_true = self.folds_df.loc[idx, "label_idx"].to_numpy()
            p_sub = oof_probs[idx]

            raw_pred = p_sub.argmax(axis=1)
            post_pred = predict_fn(p_sub, idx)

            raw_scores.append(balanced_accuracy_score(y_true, raw_pred))
            post_scores.append(balanced_accuracy_score(y_true, post_pred))

        raw_arr = np.array(raw_scores)
        post_arr = np.array(post_scores)
        diff = post_arr - raw_arr
        return {
            "raw_mean": float(raw_arr.mean()),
            "raw_std": float(raw_arr.std()),
            "post_mean": float(post_arr.mean()),
            "post_std": float(post_arr.std()),
            "gain_mean": float(diff.mean()),
            "gain_min": float(diff.min()),
            "win_rate": float((diff > 0).mean()),
        }


if __name__ == "__main__":
    folds = create_frozen_folds(overwrite=False)
    sim = TestSetSimulator(folds, n_scenarios=20)
    scenarios = sim.generate_scenarios(fold=0)
    sizes = [len(s["indices"]) for s in scenarios]
    cluster_sizes = [
        folds.loc[s["indices"]].groupby("prompt_id").size().mean() for s in scenarios
    ]
    console.print(
        f"[cyan]Simulator sanity check (20 scenarios on fold 0):[/cyan] "
        f"avg rows={np.mean(sizes):.0f} (min={min(sizes)}, max={max(sizes)}), "
        f"avg models/prompt={np.mean(cluster_sizes):.1f}"
    )
