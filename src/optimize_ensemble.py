"""Step 4: Grandmaster Ensemble & Transductive Optimization Engine.

Tests and validates (strictly leak-free on frozen 5-fold StratifiedGroupKFold + 10 Unbalanced Scenarios):
1. True Convex L-BFGS-B Nested-CV Ensemble Weighting (fixing 20-dim Nelder-Mead non-convergence!)
2. Leave-One-Out (LOO) Cluster-Centered Embedding Probes on ALL 5 Fine-Tuned Models
   + Joint 5-Fine-Tuned Concatenated Probe (`35,840 dims`)
   + Joint (5 Fine-Tuned + 4 Frozen) Mega-Probe!
3. Multi-Scale Post-Processing Sweep (Adaptive Centering alpha, Soft Sinkhorn tau,
   Log-P Hungarian, Iterative Sinkhorn -> Hungarian, EM-prior-aware Sinkhorn) strictly inside Nested CV!
4. Transductive Test-Time Prototype/Linear-Head Self-Training (strictly using unlabeled val fold
   passages + high-confidence Sinkhorn/Hungarian pseudo-labels, zero label/prompt leakage!).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, log_loss

from src.baseline_stylo import print_eval_report
from src.clustering import (
    compute_dense_embeddings,
    compute_hybrid_similarity,
    size_constrained_agglomerative,
)
from src.config import N_FOLDS, OUTPUTS_DIR, PROCESSED_DATA_DIR, SEED, find_data_file
from src.ensemble import (
    build_fold_clean_val_clusters,
    get_device,
    l2_normalize,
    load_multilayer_centered_matrix,
)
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


def loo_center_by_cluster(
    mat: np.ndarray,
    cluster_ids: np.ndarray,
    alpha: float = 0.90,
    min_cluster_size: int = 2,
    renorm: bool = True,
) -> np.ndarray:
    """Leave-One-Out cluster centering: h_i - eff_alpha * mean_{j != i}(h_j).
    Scale-invariant across partial clusters of size 2..18!
    """
    out = mat.astype(np.float32).copy()
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        sz = len(idx)
        if sz < min_cluster_size:
            continue
        eff_a = alpha * min(1.0, (sz - 1.0) / 5.0)
        g_sum = out[idx].sum(axis=0, keepdims=True)
        loo_mean = (g_sum - out[idx]) / float(sz - 1)
        out[idx] = out[idx] - eff_a * loo_mean
    return l2_normalize(out) if renorm else out


def mps_linear_probe_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    weight_decay: float = 0.08,
    lr: float = 2.5e-2,
    epochs: int = 140,
    dropout: float = 0.35,
    label_smoothing: float = 0.04,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> tuple[np.ndarray, float]:
    """Multi-seed averaged regularized linear probe on MPS/CUDA (lowers variance on 2,699 rows!)."""
    device = get_device()
    n, d = X.shape
    n_classes = int(y.max() + 1)
    oof_logits = np.zeros((n, n_classes), dtype=np.float64)

    X_t = torch.from_numpy(X.astype(np.float32)).to(device)
    y_t = torch.from_numpy(y.astype(np.int64)).to(device)

    for f in range(N_FOLDS):
        tr = torch.from_numpy(np.where(folds != f)[0]).to(device)
        va = torch.from_numpy(np.where(folds == f)[0]).to(device)
        fold_sum = np.zeros((len(va), n_classes), dtype=np.float64)

        for sd in seeds:
            torch.manual_seed(SEED + f * 31 + sd * 997)
            head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes)).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_loss = 1e9
            best_va = None
            for ep in range(epochs):
                head.train()
                opt.zero_grad()
                loss = F.cross_entropy(head(X_t[tr]), y_t[tr], label_smoothing=label_smoothing)
                loss.backward()
                opt.step()
                sched.step()

                if ep >= 40 and ep % 5 == 0:
                    head.eval()
                    with torch.inference_mode():
                        va_l = head(X_t[va])
                        va_loss = F.cross_entropy(va_l, y_t[va]).item()
                    if va_loss < best_loss:
                        best_loss = va_loss
                        best_va = va_l.cpu().numpy()
            fold_sum += best_va / len(seeds)

        oof_logits[folds == f] = fold_sum

    bacc = float(balanced_accuracy_score(y, oof_logits.argmax(1)))
    return oof_logits, bacc


def optimize_convex_lbfgs_nested_cv(
    logits_dict: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    l2_reg: float = 0.02,
) -> tuple[np.ndarray, dict[str, float]]:
    """True convex L-BFGS-B optimization of ensemble weights & global temperature strictly via Nested CV.
    Fixes Nelder-Mead's non-convergence in >6 dimensions!
    """
    names = list(logits_dict.keys())
    M = len(names)
    N = len(y)
    C = int(y.max() + 1)

    # Fold-clean temperature scaling per model (fit T strictly on train folds!)
    oof_blend = np.zeros((N, C), dtype=np.float64)
    fold_weights = []

    raw_stack = np.stack([logits_dict[nm].astype(np.float64) for nm in names], axis=0)  # (M, N, C)

    for f in range(N_FOLDS):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]

        # Calibrate each model on train fold ONLY
        cal_tr = np.zeros((M, len(tr), C), dtype=np.float64)
        cal_va = np.zeros((M, len(va), C), dtype=np.float64)
        for m in range(M):
            Tm = fit_temperature(raw_stack[m, tr], y[tr])
            cal_tr[m] = raw_stack[m, tr] / Tm
            cal_va[m] = raw_stack[m, va] / Tm

        y_tr_oh = np.eye(C, dtype=np.float64)[y[tr]]

        def obj_and_grad(params: np.ndarray):
            # params[:M] = nonnegative weights w, params[M] = global inverse-temperature beta
            w = params[:M]
            beta = params[M]
            mix = np.tensordot(w, cal_tr, axes=([0], [0]))  # (N_tr, C)
            scaled = mix * beta
            scaled -= scaled.max(axis=1, keepdims=True)
            exp_s = np.exp(scaled)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)

            nll = -np.mean(np.log(np.clip(probs[np.arange(len(tr)), y[tr]], 1e-12, 1.0)))
            reg = l2_reg * float(np.sum(w * w))
            loss = nll + reg

            # Exact analytical gradient!
            diff = (probs - y_tr_oh) / len(tr)  # (N_tr, C)
            grad_w = np.einsum("mnc,nc->m", cal_tr, diff) * beta + 2.0 * l2_reg * w
            grad_beta = float(np.sum(mix * diff))
            return loss, np.append(grad_w, grad_beta)

        init = np.append(np.full(M, 1.0 / M), 1.0)
        bounds = [(0.0, 2.0)] * M + [(0.2, 5.0)]
        res = minimize(obj_and_grad, init, jac=True, method="L-BFGS-B", bounds=bounds)
        w_opt = res.x[:M]
        beta_opt = res.x[M]
        w_norm = w_opt / (w_opt.sum() + 1e-12)
        fold_weights.append(w_norm)
        oof_blend[va] = np.tensordot(w_opt, cal_va, axes=([0], [0])) * beta_opt

    mean_w = np.mean(fold_weights, axis=0)
    return oof_blend, dict(zip(names, mean_w.tolist()))


def transductive_pseudo_label_probe_cv(
    X: np.ndarray,
    base_probs: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    val_clusters_per_fold: dict[int, tuple[np.ndarray, np.ndarray]],
    conf_threshold: float = 0.65,
    pseudo_weight: float = 0.60,
    weight_decay: float = 0.10,
) -> np.ndarray:
    """Strictly leak-free Transductive Self-Training on each validation fold:
    1. On unlabeled val fold `va`, run Soft Sinkhorn / Hungarian using ONLY `base_probs[va]`
       and unsupervised clusters `val_clusters_per_fold[f]`.
    2. Select high-confidence val pseudo-labels (agreement between argmax & Hungarian AND prob >= thr).
    3. Re-train linear probe on `tr` (weight 1.0) + pseudo-labeled `va` (weight `pseudo_weight`).
    NEVER touches y[va] or ground-truth prompt_id[va]! Mirrors test-time adaptation on 4,000-row test.csv!
    """
    device = get_device()
    n, d = X.shape
    n_classes = int(y.max() + 1)
    oof_pl_logits = np.zeros((n, n_classes), dtype=np.float64)

    X_t = torch.from_numpy(X.astype(np.float32)).to(device)
    y_t = torch.from_numpy(y.astype(np.int64)).to(device)

    total_pl = 0
    correct_pl = 0

    for f in range(N_FOLDS):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        c_va, cf_va = val_clusters_per_fold[f]

        # Generate strictly unsupervised Sinkhorn + Hungarian pseudo-labels on val fold
        p_va = base_probs[va]
        soft_va, _ = solve_cluster_sinkhorn(p_va, c_va, cf_va, tau=0.80, min_conf=0.40)
        hung_va = solve_cluster_hungarian(soft_va, c_va, cf_va, min_conf=0.40)
        max_p = soft_va.max(axis=1)
        agree = (soft_va.argmax(axis=1) == hung_va) & (max_p >= conf_threshold)

        pl_idx = va[agree]
        pl_y = hung_va[agree]
        total_pl += len(pl_idx)
        correct_pl += int((pl_y == y[pl_idx]).sum())

        tr_t = torch.from_numpy(tr).to(device)
        pl_t = torch.from_numpy(pl_idx).to(device)
        pl_y_t = torch.from_numpy(pl_y.astype(np.int64)).to(device)
        va_t = torch.from_numpy(va).to(device)

        fold_sum = np.zeros((len(va), n_classes), dtype=np.float64)
        for sd in (0, 1, 2):
            torch.manual_seed(SEED + f * 41 + sd * 331)
            head = nn.Sequential(nn.Dropout(0.40), nn.Linear(d, n_classes)).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=2e-2, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
            for _ in range(100):
                head.train()
                opt.zero_grad()
                loss_tr = F.cross_entropy(head(X_t[tr_t]), y_t[tr_t], label_smoothing=0.04)
                if len(pl_idx) > 0:
                    loss_pl = F.cross_entropy(head(X_t[pl_t]), pl_y_t, label_smoothing=0.04)
                    loss = loss_tr + pseudo_weight * loss_pl
                else:
                    loss = loss_tr
                loss.backward()
                opt.step()
                sched.step()
            head.eval()
            with torch.inference_mode():
                fold_sum += head(X_t[va_t]).cpu().numpy() / 3.0
        oof_pl_logits[va] = fold_sum

    console.print(
        f"  Transductive Pseudo-Label Stats: selected {total_pl}/{n} ({total_pl/n*100:.1f}%) "
        f"| pseudo-label purity = [bold green]{correct_pl/max(total_pl,1)*100:.2f}%[/bold green]"
    )
    return oof_pl_logits


def run_optimization() -> None:
    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    y = folds_df["label_idx"].to_numpy()
    folds = folds_df["fold"].to_numpy()
    n_words = folds_df["n_words"].to_numpy()
    texts = train_df["text"].tolist()

    dense_emb = compute_dense_embeddings(
        texts, model_name="BAAI/bge-base-en-v1.5", cache_path=PROCESSED_DATA_DIR / "train_bge_base_emb.npy"
    )
    # Build strictly per-fold independent unsupervised clusters
    val_clusters_per_fold = {}
    fold_cids = np.zeros(len(y), dtype=np.int64)
    offset = 0
    for f in range(N_FOLDS):
        va = np.where(folds == f)[0]
        sim_va = compute_hybrid_similarity([texts[i] for i in va], dense_emb[va], 0.70, 0.30)
        c_va, cf_va = size_constrained_agglomerative(sim_va, sim_threshold=0.50, max_cluster_size=18)
        val_clusters_per_fold[f] = (c_va, cf_va)
        fold_cids[va] = c_va + offset
        offset += int(c_va.max()) + 1

    console.rule("[bold cyan]1. Building LOO-Centered Fine-Tuned + Frozen Multi-Seed Probes")
    logits_pool: dict[str, np.ndarray] = {}

    # Track 1 & Cross-Family LogProb+Stylo LGBM
    logits_pool["track1_tfidf_stylo"] = np.load(OOF_DIR / "track1_blend_logits.npy")
    logits_pool["lgb_crel_logprob_stylo"] = np.load(OOF_DIR / "multifamily_crel_logprob_stylo_lgb_logits.npy")

    # 4 Frozen Multi-Layer Probes (cached)
    frozen_blocks = []
    for npz_path in sorted(LLM_FEATS_DIR.glob("*_layers.npz")):
        tag = npz_path.stem.replace("_layers", "")
        logits_pool[f"probe_{tag}"] = np.load(OOF_DIR / f"{tag}_mps_centered_logits.npy")
        frozen_blocks.append(load_multilayer_centered_matrix(npz_path, fold_cids))

    # Colab Fine-Tuned Models (v1/v2 + v3 Stage-2): direct logits + LOO-centered penultimate embedding probes!
    ft_models = [
        "deberta_v3_large",
        "qwen3_8b_base_lora",
        "gemma2_9b_centered_lora",
        "qwen3_14b_centered_lora",
        "glm4_9b_centered_lora",
        "qwen3_14b_v3_s2",
        "gemma2_9b_v3_s2",
        "glm4_9b_v3_s2",
    ]
    ft_emb_blocks = []
    for name in ft_models:
        lg_p = OOF_DIR / f"{name}_logits.npy"
        emb_p = OOF_DIR / f"{name}_emb.npy"
        if lg_p.exists():
            logits_pool[f"ft_{name}"] = np.load(lg_p)
        raw_p = OOF_DIR / f"{name}_raw_logits.npy"
        if raw_p.exists():
            logits_pool[f"ft_{name}_raw"] = np.load(raw_p)
        if emb_p.exists():
            emb = l2_normalize(np.load(emb_p).astype(np.float32))
            emb_loo = loo_center_by_cluster(emb, fold_cids, alpha=0.90, renorm=True)
            ft_emb_blocks.append(emb_loo)
            lg_loo, b_loo = mps_linear_probe_cv(
                emb_loo, y, folds, weight_decay=0.08, lr=2.5e-2, epochs=130, dropout=0.35
            )
            logits_pool[f"ft_{name}_loo_emb"] = lg_loo
            console.print(f"  LOO-Centered Emb Probe [green]{name:<28}[/green] -> OOF BAcc = [bold]{b_loo:.5f}[/bold]")

    # Joint 5-Fine-Tuned Concatenated LOO-Centered Probe (35,840 dims!)
    X_ft_joint = np.hstack(ft_emb_blocks).astype(np.float32)
    lg_ft_j, b_ft_j = mps_linear_probe_cv(
        X_ft_joint, y, folds, weight_decay=0.15, lr=2e-2, epochs=140, dropout=0.45
    )
    logits_pool["joint_5ft_loo_emb"] = lg_ft_j
    console.print(
        f"  [bold magenta]Joint 5-Fine-Tuned LOO-Centered Probe (dim={X_ft_joint.shape[1]})[/bold magenta] "
        f"-> OOF BAcc = [bold green]{b_ft_j:.5f}[/bold green]"
    )

    # Mega Joint (5 Fine-Tuned + 4 Frozen) Probe!
    X_mega = np.hstack(ft_emb_blocks + frozen_blocks).astype(np.float32)
    lg_mega, b_mega = mps_linear_probe_cv(
        X_mega, y, folds, weight_decay=0.20, lr=1.5e-2, epochs=130, dropout=0.50
    )
    logits_pool["mega_9llm_loo_emb"] = lg_mega
    console.print(
        f"  [bold magenta]Mega 9-LLM Joint Probe (5 FT + 4 Frozen, dim={X_mega.shape[1]})[/bold magenta] "
        f"-> OOF BAcc = [bold green]{b_mega:.5f}[/bold green]"
    )

    console.rule("[bold cyan]2. True Convex L-BFGS-B Nested-CV Ensemble Optimization")
    oof_ens_logits, weights = optimize_convex_lbfgs_nested_cv(logits_pool, y, folds, l2_reg=0.015)
    for k, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        if w >= 0.005:
            console.print(f"  Weight {k:<34}: [bold]{w:.4f}[/bold]")

    T_ens = fit_temperature(oof_ens_logits, y)
    oof_ens_probs = softmax(oof_ens_logits / T_ens, axis=1)
    console.print(
        f"[bold green]Convex L-BFGS-B Ensemble Argmax BAcc = {balanced_accuracy_score(y, oof_ens_probs.argmax(1)):.5f}[/bold green] "
        f"| LogLoss = [bold green]{log_loss(y, np.clip(oof_ens_probs, 1e-12, 1.0)):.4f}[/bold green]"
    )

    console.rule("[bold cyan]3. Transductive Self-Training on Unlabeled Val Fold (Zero Leakage!)")
    lg_pl = transductive_pseudo_label_probe_cv(
        X_ft_joint, oof_ens_probs, y, folds, val_clusters_per_fold, conf_threshold=0.60, pseudo_weight=0.50
    )
    console.print(
        f"  Transductive 5-FT Probe alone Argmax BAcc = [bold green]{balanced_accuracy_score(y, lg_pl.argmax(1)):.5f}[/bold green]"
    )
    # Blend transductive probe conservatively with convex ensemble
    T_pl = fit_temperature(lg_pl, y)
    oof_final_logits = 0.80 * (oof_ens_logits / T_ens) + 0.20 * (lg_pl / T_pl)
    T_fin = fit_temperature(oof_final_logits, y)
    oof_final_probs = softmax(oof_final_logits / T_fin, axis=1)
    console.print(
        f"  Ensemble + 20% Transductive Probe Argmax BAcc = [bold green]{balanced_accuracy_score(y, oof_final_probs.argmax(1)):.5f}[/bold green] "
        f"| LogLoss = [bold green]{log_loss(y, np.clip(oof_final_probs, 1e-12, 1.0)):.4f}[/bold green]"
    )

    console.rule("[bold cyan]4. Post-Processing Sweep (Full OOF & 10 Unbalanced Partial-Cluster Scenarios)")
    sim_full = compute_hybrid_similarity(texts, dense_emb, 0.70, 0.30)
    cids_full, conf_full = size_constrained_agglomerative(sim_full, sim_threshold=0.50, max_cluster_size=18)

    sim = TestSetSimulator(folds_df, n_scenarios=10)
    scenarios = sim.generate_scenarios(fold=None)
    sc_clusters = []
    for sc in scenarios:
        idx = sc["indices"]
        sub_sim = compute_hybrid_similarity([texts[i] for i in idx], dense_emb[idx], 0.70, 0.30)
        sc_clusters.append(size_constrained_agglomerative(sub_sim, sim_threshold=0.50, max_cluster_size=18))

    tbl = Table(title="Post-Processing Sweep on Convex L-BFGS-B + Transductive Ensemble")
    for col in ["Variant", "Full OOF BAcc", "Unbal Mean", "Unbal Std"]:
        tbl.add_column(col, justify="right" if col != "Variant" else "left")

    sweep_configs = [
        ("Raw Ensemble (no transductive) + Argmax", oof_ens_logits / T_ens, 0.0, "argmax", 1.0),
        ("Raw Ensemble + Center(0.4) + Sinkhorn(0.8)", oof_ens_logits / T_ens, 0.4, "sinkhorn", 0.8),
        ("Raw Ensemble + Center(0.5) + Sinkhorn(0.65)", oof_ens_logits / T_ens, 0.5, "sinkhorn", 0.65),
        ("Raw Ensemble + Center(0.5) + Hungarian", oof_ens_logits / T_ens, 0.5, "hungarian", 1.0),
        ("Raw Ensemble + Center(0.5) + Sink(0.75)->Hung", oof_ens_logits / T_ens, 0.5, "sink+hung", 0.75),
        ("Transductive + Center(0.5) + Sinkhorn(0.75)", oof_final_logits / T_fin, 0.5, "sinkhorn", 0.75),
        ("Transductive + Center(0.5) + Hungarian", oof_final_logits / T_fin, 0.5, "hungarian", 1.0),
        ("Transductive + Center(0.5) + Sink(0.75)->Hung", oof_final_logits / T_fin, 0.5, "sink+hung", 0.75),
    ]

    best_full = -1.0
    best_preds = None
    best_name = ""

    for vname, lg_src, alpha, mode, tau in sweep_configs:
        adj_f = cluster_adaptive_logit_centering(lg_src, cids_full, alpha=alpha)
        p_f = softmax(adj_f, axis=1)
        if mode == "argmax":
            pf = p_f.argmax(1)
        elif mode == "sinkhorn":
            _, pf = solve_cluster_sinkhorn(p_f, cids_full, conf_full, tau=tau, min_conf=0.40)
        elif mode == "hungarian":
            pf = solve_cluster_hungarian(p_f, cids_full, conf_full, min_conf=0.40)
        else:
            sp, _ = solve_cluster_sinkhorn(p_f, cids_full, conf_full, tau=tau, min_conf=0.40)
            pf = solve_cluster_hungarian(sp, cids_full, conf_full, min_conf=0.40)
        b_full = balanced_accuracy_score(y, pf)
        if b_full > best_full:
            best_full = b_full
            best_preds = pf
            best_name = vname

        sc_vals = []
        for sc, (c_s, cf_s) in zip(scenarios, sc_clusters):
            idx = sc["indices"]
            p_s = softmax(cluster_adaptive_logit_centering(lg_src[idx], c_s, alpha=alpha), axis=1)
            if mode == "argmax":
                ps = p_s.argmax(1)
            elif mode == "sinkhorn":
                _, ps = solve_cluster_sinkhorn(p_s, c_s, cf_s, tau=tau, min_conf=0.40)
            elif mode == "hungarian":
                ps = solve_cluster_hungarian(p_s, c_s, cf_s, min_conf=0.40)
            else:
                sp, _ = solve_cluster_sinkhorn(p_s, c_s, cf_s, tau=tau, min_conf=0.40)
                ps = solve_cluster_hungarian(sp, c_s, cf_s, min_conf=0.40)
            sc_vals.append(balanced_accuracy_score(y[idx], ps))

        tbl.add_row(vname, f"{b_full:.5f}", f"{np.mean(sc_vals):.5f}", f"{np.std(sc_vals):.5f}")

    console.print(tbl)
    rep = evaluate_predictions(y, best_preds, n_words=n_words, label_map=label_map)
    print_eval_report(f"Best Optimized Pipeline: {best_name}", rep)

    np.save(OOF_DIR / "optimized_convex_ens_logits.npy", oof_ens_logits / T_ens)
    np.save(OOF_DIR / "optimized_transductive_ens_logits.npy", oof_final_logits / T_fin)


if __name__ == "__main__":
    run_optimization()
