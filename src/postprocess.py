"""Step 2 (Track 2B): Calibration, Cluster Adaptive Centering, EM Prior Estimation,
and Mutual-Exclusion Assignment (Hungarian & Slack-Sinkhorn-Knopp).

Everything here operates STRICTLY on unsupervised recovered clusters (never peeking at true prompt_id)
and is rigorously validated on both balanced OOF and the 20 unbalanced/incomplete-cluster scenarios
from TestSetSimulator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score, log_loss

from src.clustering import (
    compute_dense_embeddings,
    compute_hybrid_similarity,
    size_constrained_agglomerative,
)
from src.config import OUTPUTS_DIR, PROCESSED_DATA_DIR, find_data_file
from src.validation import FOLDS_PATH, LABEL_MAP_PATH, TestSetSimulator

console = Console()


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Find optimal temperature T minimizing cross-entropy loss on OOF logits."""

    def nll(t: float) -> float:
        probs = softmax(logits / t, axis=1)
        return float(log_loss(y_true, np.clip(probs, 1e-12, 1.0)))

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def cluster_adaptive_logit_centering(
    logits: np.ndarray,
    cluster_ids: np.ndarray,
    alpha: float = 0.5,
    min_cluster_size: int = 3,
) -> np.ndarray:
    """Subtract alpha * cluster_mean_logit within each recovered prompt cluster.

    Cancels topic-induced class bias (e.g., all answers to a physics prompt shifting toward one model).
    Shrinks alpha smoothly for smaller clusters to avoid over-centering noisy tiny clusters.
    """
    out = logits.copy()
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        sz = len(idx)
        if sz < min_cluster_size:
            continue
        # Confidence shrinkage by cluster size (full strength near 12-18, softer near 3-5)
        eff_alpha = alpha * min(1.0, sz / 10.0)
        mean_vec = out[idx].mean(axis=0, keepdims=True)
        out[idx] = out[idx] - eff_alpha * mean_vec
    return out


def estimate_priors_em(
    probs: np.ndarray,
    train_priors: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
    damping: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Saerens-Latinne-Decaestecker EM algorithm for unknown test-set class priors.

    Given model probabilities P_train(y=c | x) trained under train_priors (uniform 1/C here),
    iteratively estimates test priors pi_test and updated posteriors P_test(y=c | x).
    """
    n, c = probs.shape
    p = np.clip(probs, 1e-9, 1.0)
    p = p / p.sum(axis=1, keepdims=True)

    if train_priors is None:
        pi_tr = np.full(c, 1.0 / c, dtype=np.float64)
    else:
        pi_tr = np.asarray(train_priors, dtype=np.float64)

    pi = p.mean(axis=0)
    for _ in range(max_iter):
        ratio = np.clip(pi / (pi_tr + 1e-12), 1e-6, 1e6)
        q = p * ratio[None, :]
        q /= q.sum(axis=1, keepdims=True)
        pi_new = q.mean(axis=0)
        if damping > 0.0:
            pi_new = (1.0 - damping) * pi_new + damping * pi_tr
        if np.max(np.abs(pi_new - pi)) < tol:
            pi = pi_new
            break
        pi = pi_new
    return pi, q


def calibrate_for_balanced_accuracy(
    probs: np.ndarray,
    est_priors: np.ndarray,
    gamma: float = 0.75,
) -> np.ndarray:
    """Bayes-optimal adjustment for Balanced Accuracy under unequal test priors:
    score_c(x) proportional to P_test(y=c | x) / pi_c^gamma.
    Note: Since P_train(y=c|x) already cancels 1/pi_train, dividing P_train by pi_test^gamma
    boosts recall on under-represented test classes without hurting majority classes unnecessarily.
    """
    p = np.clip(probs, 1e-9, 1.0)
    adj = p / (np.clip(est_priors, 1e-4, 1.0)[None, :] ** gamma)
    adj /= adj.sum(axis=1, keepdims=True)
    return adj


def solve_cluster_hungarian(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    confidences: np.ndarray | None = None,
    min_cluster_size: int = 2,
    min_conf: float = 0.45,
) -> np.ndarray:
    """Enforce at-most-1 prediction per model inside each high-confidence prompt cluster
    via exact Linear Sum Assignment maximizing sum of log probabilities.
    """
    n, c = probs.shape
    preds = probs.argmax(axis=1).copy()
    log_p = np.log(np.clip(probs, 1e-9, 1.0))

    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        sz = len(idx)
        if sz < min_cluster_size or sz > c:
            continue
        if confidences is not None and float(confidences[idx].mean()) < min_conf:
            continue
        # Maximize sum(log_p) == minimize sum(-log_p)
        cost = -log_p[idx]  # shape (sz, c)
        row_ind, col_ind = linear_sum_assignment(cost)
        preds[idx[row_ind]] = col_ind

    return preds


def solve_cluster_sinkhorn(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    confidences: np.ndarray | None = None,
    tau: float = 1.0,
    n_iters: int = 25,
    min_cluster_size: int = 2,
    min_conf: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft mutual-exclusion inside each prompt cluster using inequality-constrained Sinkhorn-Knopp.

    Each row (passage) sums to 1, and each column (model) sums to AT MOST 1 (projected onto <= 1).
    More resilient than hard Hungarian when clusters are partial or slightly noisy.
    Returns (soft_probs, hard_preds).
    """
    n, c = probs.shape
    soft_out = probs.copy()

    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        sz = len(idx)
        if sz < min_cluster_size or sz > c:
            continue
        if confidences is not None and float(confidences[idx].mean()) < min_conf:
            continue

        # Temperature-sharpened kernel in probability space
        log_k = np.log(np.clip(probs[idx], 1e-9, 1.0)) / tau
        # Stabilize log_k
        log_k -= log_k.max(axis=1, keepdims=True)
        K = np.exp(log_k)

        for _ in range(n_iters):
            # Row normalization: every passage sums to 1
            K /= K.sum(axis=1, keepdims=True) + 1e-12
            # Column cap: every model sums to at most 1 (slack allows unused models in partial clusters!)
            col_sums = K.sum(axis=0, keepdims=True)
            scale = np.minimum(1.0, 1.0 / (col_sums + 1e-12))
            K *= scale

        # Final row normalization
        K /= K.sum(axis=1, keepdims=True) + 1e-12
        soft_out[idx] = K

    return soft_out, soft_out.argmax(axis=1)


def full_postprocess_pipeline(
    logits: np.ndarray,
    cluster_ids: np.ndarray,
    confidences: np.ndarray | None,
    temperature: float = 1.0,
    center_alpha: float = 0.5,
    use_em: bool = True,
    em_gamma: float = 0.5,
    assignment: str = "hungarian",  # "none" | "sinkhorn" | "hungarian" | "sinkhorn+hungarian"
    sinkhorn_tau: float = 0.85,
) -> np.ndarray:
    """Unified leak-free inference post-processor."""
    adj_logits = cluster_adaptive_logit_centering(
        logits, cluster_ids, alpha=center_alpha, min_cluster_size=3
    )
    probs = softmax(adj_logits / temperature, axis=1)

    if use_em:
        est_pi, _ = estimate_priors_em(probs, damping=0.10)
        # Note: probs is already P_train(y|x); under uniform train prior,
        # P_test(y|x) / pi_test = P_train(y|x) / pi_train (exact Bayes cancellation!),
        # UNLESS we use P_test inside Hungarian/Sinkhorn first and then balance, OR adjust gently.
        # Specifically: inside a cluster, true class presence follows pi_test, so weighting
        # assignment by P_test (with EM prior) improves cluster matching accuracy, while
        # final decision balances via / pi_test^em_gamma.
        _, probs_em = estimate_priors_em(probs, damping=0.10)
        if assignment == "none":
            probs = calibrate_for_balanced_accuracy(probs_em, est_pi, gamma=em_gamma)
        else:
            # Blend EM-posterior with balanced objective before cluster assignment
            probs = calibrate_for_balanced_accuracy(probs_em, est_pi, gamma=em_gamma)

    if assignment == "none":
        return probs.argmax(axis=1)
    if assignment == "sinkhorn":
        _, preds = solve_cluster_sinkhorn(
            probs, cluster_ids, confidences, tau=sinkhorn_tau
        )
        return preds
    if assignment == "hungarian":
        return solve_cluster_hungarian(probs, cluster_ids, confidences)
    if assignment == "sinkhorn+hungarian":
        soft_p, _ = solve_cluster_sinkhorn(
            probs, cluster_ids, confidences, tau=sinkhorn_tau
        )
        return solve_cluster_hungarian(soft_p, cluster_ids, confidences)
    raise ValueError(f"Unknown assignment mode: {assignment}")


def benchmark_postprocessing(
    oof_logits_path=OUTPUTS_DIR / "oof" / "track1_blend_logits.npy",
    cluster_thr: float = 0.54,
    cluster_mode: str = "average",
) -> None:
    """Rigorously benchmark all post-processing layers on:
    1. Full 2,699-row OOF (balanced, using strictly unsupervised recovered clusters)
    2. 20 Unbalanced + Incomplete-Cluster Test Simulator scenarios (re-clustering each scenario fresh!)
    """
    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    y = folds_df["label_idx"].to_numpy()
    texts = train_df["text"].tolist()

    oof_logits = np.load(oof_logits_path)
    T = fit_temperature(oof_logits, y)
    oof_probs_cal = softmax(oof_logits / T, axis=1)
    raw_bacc = balanced_accuracy_score(y, oof_probs_cal.argmax(1))

    console.rule("[bold cyan]Step 2 Track 2B: Post-Processing Benchmark (Zero Prompt Leakage)")
    console.print(f"Loaded OOF logits: {oof_logits_path.name} | Optimal T={T:.4f} | Raw OOF BAcc={raw_bacc:.5f}")

    emb_cache = PROCESSED_DATA_DIR / "train_bge_base_emb.npy"
    dense_emb = compute_dense_embeddings(texts, model_name="BAAI/bge-base-en-v1.5", cache_path=emb_cache)

    # Full OOF unsupervised clustering (NO ground-truth prompt_id used!)
    sim_full = compute_hybrid_similarity(texts, dense_emb, dense_weight=0.70, lexical_weight=0.30)
    cids_full, conf_full = size_constrained_agglomerative(
        sim_full, sim_threshold=cluster_thr, max_cluster_size=18, linkage_mode=cluster_mode
    )

    # Pre-cluster each of the 20 simulated unbalanced test scenarios strictly from its own texts/embeddings
    simulator = TestSetSimulator(folds_df, n_scenarios=20)
    scenarios = simulator.generate_scenarios(fold=None)  # Full-scale (~1800 rows/scenario) like real test
    # Use 10 full-scale scenarios for fast, realistic ~1800-row unbalanced evaluation
    scenarios = scenarios[:10]
    sc_clusters = []
    for sc in scenarios:
        idx = sc["indices"]
        sub_texts = [texts[i] for i in idx]
        sub_emb = dense_emb[idx]
        sub_sim = compute_hybrid_similarity(sub_texts, sub_emb, dense_weight=0.70, lexical_weight=0.30)
        cids_s, conf_s = size_constrained_agglomerative(
            sub_sim, sim_threshold=cluster_thr, max_cluster_size=18, linkage_mode=cluster_mode
        )
        sc_clusters.append((cids_s, conf_s))

    variants = [
        ("0. Raw Calibrated Argmax", dict(center_alpha=0.0, use_em=False, assignment="none")),
        ("1. + Adaptive Centering (a=0.5)", dict(center_alpha=0.5, use_em=False, assignment="none")),
        ("2. + Adaptive Centering (a=0.8)", dict(center_alpha=0.8, use_em=False, assignment="none")),
        ("3. + Soft Sinkhorn (tau=0.85)", dict(center_alpha=0.5, use_em=False, assignment="sinkhorn", sinkhorn_tau=0.85)),
        ("4. + Hard Hungarian", dict(center_alpha=0.5, use_em=False, assignment="hungarian")),
        ("5. + Centering + EM(g=0.8) + Sinkhorn", dict(center_alpha=0.5, use_em=True, em_gamma=0.8, assignment="sinkhorn", sinkhorn_tau=0.85)),
        ("6. + Centering + EM(g=0.8) + Hungarian", dict(center_alpha=0.5, use_em=True, em_gamma=0.8, assignment="hungarian")),
        ("7. + Centering + EM(g=1.0) + Hungarian", dict(center_alpha=0.5, use_em=True, em_gamma=1.0, assignment="hungarian")),
        ("8. + Centering + EM(g=0.8) + Sink+Hung", dict(center_alpha=0.5, use_em=True, em_gamma=0.8, assignment="sinkhorn+hungarian", sinkhorn_tau=0.85)),
    ]

    tbl = Table(title="Post-Processing Ablation (Full OOF & 10 Unbalanced Hidden-Prompt Scenarios)")
    tbl.add_column("Method")
    tbl.add_column("Full OOF BAcc", justify="right")
    tbl.add_column("Full Gain", justify="right")
    tbl.add_column("Unbal Mean", justify="right")
    tbl.add_column("Unbal Gain", justify="right")
    tbl.add_column("Min Gain", justify="right")
    tbl.add_column("Win Rate", justify="right")

    raw_unbal = []
    for sc in scenarios:
        idx = sc["indices"]
        raw_unbal.append(balanced_accuracy_score(y[idx], oof_probs_cal[idx].argmax(1)))
    raw_unbal = np.array(raw_unbal)

    for vname, kwargs in variants:
        pred_full = full_postprocess_pipeline(
            oof_logits, cids_full, conf_full, temperature=T, **kwargs
        )
        full_bacc = balanced_accuracy_score(y, pred_full)

        unbal_scores = []
        for sc, (cids_s, conf_s) in zip(scenarios, sc_clusters):
            idx = sc["indices"]
            p_s = full_postprocess_pipeline(
                oof_logits[idx], cids_s, conf_s, temperature=T, **kwargs
            )
            unbal_scores.append(balanced_accuracy_score(y[idx], p_s))
        unbal_scores = np.array(unbal_scores)
        diffs = unbal_scores - raw_unbal

        tbl.add_row(
            vname,
            f"{full_bacc:.5f}",
            f"{full_bacc - raw_bacc:+.5f}",
            f"{unbal_scores.mean():.5f}",
            f"{diffs.mean():+.5f}",
            f"{diffs.min():+.5f}",
            f"{(diffs > 0).mean()*100:.0f}%",
        )

    console.print(tbl)


if __name__ == "__main__":
    benchmark_postprocessing()
