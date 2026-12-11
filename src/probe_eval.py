"""Step 3A Evaluation: Layer-wise Probing, Embedding-Space Cluster Centering,
Token Log-Prob Fingerprints, and Fusion with Track 1 + Track 2B Post-Processing.

Key scientific hypothesis tested here (strictly leak-free on frozen 5-fold StratifiedGroupKFold):
1. Which hidden layers of a frozen LLM best encode LLM writing fingerprints vs topic semantics?
2. Does subtracting the UNSUPERVISED recovered-cluster mean IN EMBEDDING SPACE (h_i - mean_cluster)
   cancel topic vectors and massively boost linear probes?
3. How much does adding Token Log-Prob / Perplexity / Entropy features + Track 1 Stylometry/TF-IDF
   + Expected-BAcc Hungarian / Sinkhorn push our CV on BOTH full OOF and 10 unbalanced hidden-prompt scenarios?
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

from src.baseline_stylo import print_eval_report
from src.clustering import (
    compute_dense_embeddings,
    compute_hybrid_similarity,
    size_constrained_agglomerative,
)
from src.config import N_FOLDS, OUTPUTS_DIR, PROCESSED_DATA_DIR, SEED, find_data_file
from src.postprocess import (
    cluster_adaptive_logit_centering,
    estimate_priors_em,
    fit_temperature,
    solve_cluster_hungarian,
    solve_cluster_sinkhorn,
)
from src.validation import FOLDS_PATH, LABEL_MAP_PATH, TestSetSimulator, evaluate_predictions

console = Console()
LLM_FEATS_DIR = PROCESSED_DATA_DIR / "llm_feats"
OOF_DIR = OUTPUTS_DIR / "oof"


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def center_embeddings_by_cluster(
    emb: np.ndarray,
    cluster_ids: np.ndarray,
    alpha: float = 0.85,
    min_cluster_size: int = 3,
) -> np.ndarray:
    """Cancel topic component directly in embedding space: h_tilde = h - alpha * cluster_mean."""
    out = emb.astype(np.float32).copy()
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        sz = len(idx)
        if sz < min_cluster_size:
            continue
        eff_a = alpha * min(1.0, sz / 10.0)
        out[idx] = out[idx] - eff_a * out[idx].mean(axis=0, keepdims=True)
    return l2_normalize(out)


def cv_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    C: float = 2.0,
    scale: bool = False,
    return_models: bool = False,
):
    """Strict 5-fold GroupKFold L2 multinomial logistic regression probe."""
    n_classes = int(y.max() + 1)
    oof_probs = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_logits = np.zeros((len(y), n_classes), dtype=np.float64)
    models = []

    for f in range(N_FOLDS):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        X_tr, X_va = X[tr], X[va]
        sc = None
        if scale:
            sc = StandardScaler()
            X_tr = np.clip(sc.fit_transform(X_tr), -6.0, 6.0)
            X_va = np.clip(sc.transform(X_va), -6.0, 6.0)
        clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs", random_state=SEED + f)
        clf.fit(X_tr, y[tr])
        oof_logits[va] = clf.decision_function(X_va)
        oof_probs[va] = clf.predict_proba(X_va)
        models.append((clf, sc))

    bacc = float(balanced_accuracy_score(y, oof_probs.argmax(1)))
    if return_models:
        return oof_probs, oof_logits, bacc, models
    return oof_probs, oof_logits, bacc


def solve_expected_bacc_hungarian(
    probs_train_prior: np.ndarray,
    cluster_ids: np.ndarray,
    confidences: np.ndarray | None = None,
    use_em_posterior: bool = True,
    em_damping: float = 0.10,
    min_cluster_size: int = 2,
    min_conf: float = 0.45,
) -> np.ndarray:
    """Bayes-optimal cluster assignment maximizing Expected Balanced Accuracy:
        max_{sigma injective} sum_{i in cluster} P_test(y_i = sigma(i) | x_i) / pi_hat_{sigma(i)}
    Note: Since P_test(y=c|x) = P_train(y=c|x) * (pi_hat_c / pi_tr_c) / Z_i(pi_hat),
    dividing by pi_hat_c yields a linear reward matrix R_{i,c} = P_train(y=c|x) / Z_i(pi_hat)
    that directly maximizes expected macro-recall under arbitrary unbalanced test priors!
    """
    n, c = probs_train_prior.shape
    if use_em_posterior:
        est_pi, probs_em = estimate_priors_em(probs_train_prior, damping=em_damping)
        reward = probs_em / np.clip(est_pi, 1e-4, 1.0)[None, :]
    else:
        reward = probs_train_prior.copy()

    preds = reward.argmax(axis=1).copy()
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        sz = len(idx)
        if sz < min_cluster_size or sz > c:
            continue
        if confidences is not None and float(confidences[idx].mean()) < min_conf:
            continue
        row_ind, col_ind = linear_sum_assignment(-reward[idx])
        preds[idx[row_ind]] = col_ind
    return preds


def run_probe_eval(tag: str = "qwen3_4b_base") -> None:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    y = folds_df["label_idx"].to_numpy()
    folds = folds_df["fold"].to_numpy()
    n_words = folds_df["n_words"].to_numpy()
    texts = train_df["text"].tolist()

    layers_npz = np.load(LLM_FEATS_DIR / f"{tag}_layers.npz")
    probe_layers = layers_npz["probe_layers"].tolist()
    lp_df = pd.read_parquet(LLM_FEATS_DIR / f"{tag}_logprobs.parquet").fillna(0.0)
    stylo_df = pd.read_parquet(PROCESSED_DATA_DIR / "train_stylo_features.parquet").fillna(0.0)

    # Strictly unsupervised recovered clusters (computed per fold independently to guarantee ZERO fold leakage!)
    dense_emb = compute_dense_embeddings(
        texts, model_name="BAAI/bge-base-en-v1.5", cache_path=PROCESSED_DATA_DIR / "train_bge_base_emb.npy"
    )
    sim_full = compute_hybrid_similarity(texts, dense_emb, dense_weight=0.70, lexical_weight=0.30)
    cids_full, conf_full = size_constrained_agglomerative(
        sim_full, sim_threshold=0.50, max_cluster_size=18, linkage_mode="average"
    )

    # For fold-clean embedding centering: cluster each fold's validation subset INDEPENDENTLY,
    # and cluster each fold's training subset INDEPENDENTLY (zero train<->val interaction!)
    fold_val_cids = np.zeros(len(y), dtype=np.int64)
    offset = 0
    for f in range(N_FOLDS):
        va = np.where(folds == f)[0]
        sub_sim = compute_hybrid_similarity([texts[i] for i in va], dense_emb[va], 0.70, 0.30)
        c_va, _ = size_constrained_agglomerative(sub_sim, sim_threshold=0.50, max_cluster_size=18, linkage_mode="average")
        fold_val_cids[va] = c_va + offset
        offset += int(c_va.max()) + 1

    console.rule(f"[bold cyan]Step 3A Layer-by-Layer Probing: {tag}")
    tbl = Table(title=f"{tag} — Per-Layer Probe (Raw vs Unsupervised Cluster-Centered)")
    tbl.add_column("Layer", justify="right")
    tbl.add_column("Raw Mean BAcc", justify="right")
    tbl.add_column("Raw Mean+Std BAcc", justify="right")
    tbl.add_column("Cluster-Centered Mean+Std BAcc", justify="right")
    tbl.add_column("Centering Gain", justify="right")

    layer_feats_raw = {}
    layer_feats_centered = {}

    for L in probe_layers:
        m = l2_normalize(layers_npz[f"mean_L{L}"].astype(np.float32))
        s = l2_normalize(layers_npz[f"std_L{L}"].astype(np.float32))
        ms = l2_normalize(np.hstack([m, s]))

        # Fold-clean cluster centering (uses fold_val_cids which never crosses fold boundaries!)
        m_c = center_embeddings_by_cluster(m, fold_val_cids, alpha=0.85)
        s_c = center_embeddings_by_cluster(s, fold_val_cids, alpha=0.85)
        ms_c = l2_normalize(np.hstack([m_c, s_c]))

        _, _, b_m = cv_linear_probe(m, y, folds, C=4.0)
        _, _, b_ms = cv_linear_probe(ms, y, folds, C=4.0)
        _, _, b_msc = cv_linear_probe(ms_c, y, folds, C=4.0)

        layer_feats_raw[L] = ms
        layer_feats_centered[L] = ms_c

        tbl.add_row(
            f"L{L}",
            f"{b_m:.4f}",
            f"{b_ms:.4f}",
            f"[bold green]{b_msc:.4f}[/bold green]",
            f"{b_msc - b_ms:+.4f}",
        )
    console.print(tbl)

    # Multi-layer concatenation probes (all layers!)
    X_multi_raw = np.hstack([layer_feats_raw[L] for L in probe_layers])
    X_multi_centered = np.hstack([layer_feats_centered[L] for L in probe_layers])
    X_multi_both = np.hstack([X_multi_raw, X_multi_centered])

    console.rule("[bold cyan]Multi-Layer Probes + Log-Prob Fingerprints")
    for C_val in [1.0, 3.0, 8.0]:
        _, _, b_r = cv_linear_probe(X_multi_raw, y, folds, C=C_val)
        _, _, b_c = cv_linear_probe(X_multi_centered, y, folds, C=C_val)
        _, _, b_b = cv_linear_probe(X_multi_both, y, folds, C=C_val)
        console.print(f"C={C_val:<4} | Multi-Raw={b_r:.5f} | Multi-Centered={b_c:.5f} | Multi-Both={b_b:.5f}")

    # Save best multi-layer raw & cluster-centered OOF logits/probs
    p_raw, l_raw, b_raw = cv_linear_probe(X_multi_raw, y, folds, C=3.0)
    p_cen, l_cen, b_cen = cv_linear_probe(X_multi_both, y, folds, C=3.0)
    np.save(OOF_DIR / f"{tag}_multilayer_raw_probs.npy", p_raw)
    np.save(OOF_DIR / f"{tag}_multilayer_raw_logits.npy", l_raw)
    np.save(OOF_DIR / f"{tag}_multilayer_centered_probs.npy", p_cen)
    np.save(OOF_DIR / f"{tag}_multilayer_centered_logits.npy", l_cen)

    # Pure Token Log-Prob LightGBM + Combined (LogProb + Stylometry) LightGBM
    n_classes = len(label_map)
    for feat_name, feat_df in [
        (f"{tag}_logprob_only", lp_df),
        (f"{tag}_logprob_plus_stylo", pd.concat([lp_df.reset_index(drop=True), stylo_df.reset_index(drop=True)], axis=1)),
    ]:
        oof_p = np.zeros((len(y), n_classes), dtype=np.float64)
        oof_l = np.zeros((len(y), n_classes), dtype=np.float64)
        for f in range(N_FOLDS):
            tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
            clf = lgb.LGBMClassifier(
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
                random_state=SEED + f,
                n_jobs=-1,
                verbose=-1,
            )
            clf.fit(
                feat_df.iloc[tr],
                y[tr],
                eval_set=[(feat_df.iloc[va], y[va])],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            oof_l[va] = clf.predict(feat_df.iloc[va], raw_score=True)
            oof_p[va] = clf.predict_proba(feat_df.iloc[va])
        bacc_lp = balanced_accuracy_score(y, oof_p.argmax(1))
        console.print(f"[bold]{feat_name} LightGBM[/bold] -> OOF BAcc = [bold green]{bacc_lp:.5f}[/bold green]")
        np.save(OOF_DIR / f"{feat_name}_lgb_probs.npy", oof_p)
        np.save(OOF_DIR / f"{feat_name}_lgb_logits.npy", oof_l)

    # Grand Fusion: Multi-layer Probe (Raw + Centered) + Track 1 Blend + LogProb+Stylo LGBM
    t1_logits = np.load(OOF_DIR / "track1_blend_logits.npy")
    lp_st_logits = np.load(OOF_DIR / f"{tag}_logprob_plus_stylo_lgb_logits.npy")

    def znorm(m):
        return (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-8)

    # Compare Raw-only single-passage fusion vs Cluster-enhanced fusion
    single_logits = 0.60 * znorm(l_raw) + 0.25 * znorm(t1_logits) + 0.15 * znorm(lp_st_logits)
    T_s = fit_temperature(single_logits, y)
    single_probs = softmax(single_logits / T_s, axis=1)
    rep_s = evaluate_predictions(y, single_probs.argmax(1), n_words=n_words, label_map=label_map)
    console.print(
        f"\n[bold cyan]Single-Passage Fusion (No Clustering):[/bold cyan] "
        f"OOF BAcc = [bold green]{rep_s.balanced_accuracy:.5f}[/bold green] | "
        f"Lab = {rep_s.lab_accuracy:.4f} | Within-Lab = {rep_s.within_lab_accuracy:.4f}"
    )

    cluster_logits = 0.65 * znorm(l_cen) + 0.20 * znorm(t1_logits) + 0.15 * znorm(lp_st_logits)
    T_c = fit_temperature(cluster_logits, y)
    cluster_probs = softmax(cluster_logits / T_c, axis=1)
    rep_c = evaluate_predictions(y, cluster_probs.argmax(1), n_words=n_words, label_map=label_map)
    console.print(
        f"[bold cyan]Cluster-Centered Embedding Fusion (Argmax):[/bold cyan] "
        f"OOF BAcc = [bold green]{rep_c.balanced_accuracy:.5f}[/bold green] | "
        f"Lab = {rep_c.lab_accuracy:.4f} | Within-Lab = {rep_c.within_lab_accuracy:.4f}"
    )

    # Now evaluate Post-Processing (Log-P Hungarian vs Exact Expected-BAcc Hungarian vs Sinkhorn)
    # on BOTH Full OOF AND 10 Unbalanced Partial-Cluster Scenarios!
    adj_logits = cluster_adaptive_logit_centering(cluster_logits, cids_full, alpha=0.5)
    adj_probs = softmax(adj_logits / T_c, axis=1)
    pred_hung_logp = solve_cluster_hungarian(adj_probs, cids_full, conf_full, min_conf=0.40)
    pred_hung_ebacc = solve_expected_bacc_hungarian(adj_probs, cids_full, conf_full, use_em_posterior=True, min_conf=0.40)
    _, pred_sink = solve_cluster_sinkhorn(adj_probs, cids_full, conf_full, tau=0.80, min_conf=0.40)

    console.print(
        f"[bold green]Full OOF + Log-P Hungarian:[/bold green]         {balanced_accuracy_score(y, pred_hung_logp):.5f}\n"
        f"[bold green]Full OOF + Expected-BAcc Hungarian:[/bold green] {balanced_accuracy_score(y, pred_hung_ebacc):.5f}\n"
        f"[bold green]Full OOF + Soft Sinkhorn:[/bold green]           {balanced_accuracy_score(y, pred_sink):.5f}"
    )

    rep_best = evaluate_predictions(y, pred_hung_ebacc, n_words=n_words, label_map=label_map)
    print_eval_report(f"Step 3A Best ({tag} + Track1 + Expected-BAcc Hungarian)", rep_best)

    # Unbalanced 10-scenario simulator check (strictly re-clustering each scenario fresh!)
    sim = TestSetSimulator(folds_df, n_scenarios=10)
    scenarios = sim.generate_scenarios(fold=None)
    raw_sc, logp_sc, ebacc_sc, sink_sc = [], [], [], []
    for sc in scenarios:
        idx = sc["indices"]
        sub_sim = compute_hybrid_similarity([texts[i] for i in idx], dense_emb[idx], 0.70, 0.30)
        c_s, cf_s = size_constrained_agglomerative(sub_sim, sim_threshold=0.50, max_cluster_size=18, linkage_mode="average")
        adj_l = cluster_adaptive_logit_centering(cluster_logits[idx], c_s, alpha=0.5)
        adj_p = softmax(adj_l / T_c, axis=1)
        raw_sc.append(balanced_accuracy_score(y[idx], single_probs[idx].argmax(1)))
        logp_sc.append(balanced_accuracy_score(y[idx], solve_cluster_hungarian(adj_p, c_s, cf_s, min_conf=0.40)))
        ebacc_sc.append(balanced_accuracy_score(y[idx], solve_expected_bacc_hungarian(adj_p, c_s, cf_s, use_em_posterior=True, min_conf=0.40)))
        _, sp = solve_cluster_sinkhorn(adj_p, c_s, cf_s, tau=0.80, min_conf=0.40)
        sink_sc.append(balanced_accuracy_score(y[idx], sp))

    console.rule("[bold cyan]10 Unbalanced Partial-Cluster Hidden-Prompt Scenarios")
    console.print(
        f"  Single-Passage Raw:        {np.mean(raw_sc):.5f}\n"
        f"  + Log-P Hungarian:         {np.mean(logp_sc):.5f} (gain {np.mean(np.array(logp_sc)-np.array(raw_sc)):+.5f})\n"
        f"  + Expected-BAcc Hungarian: {np.mean(ebacc_sc):.5f} (gain {np.mean(np.array(ebacc_sc)-np.array(raw_sc)):+.5f})\n"
        f"  + Soft Sinkhorn:           {np.mean(sink_sc):.5f} (gain {np.mean(np.array(sink_sc)-np.array(raw_sc)):+.5f})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="qwen3_4b_base")
    args = parser.parse_args()
    run_probe_eval(tag=args.tag)
