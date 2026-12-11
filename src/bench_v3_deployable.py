"""Strict Leak-Free Benchmark of the 100% Kaggle-Deployable 3-Family v3 Stack.

Uses ONLY artifacts inside `yongleliu/name-that-llm-ckpts-v3`:
- qwen3_14b_v3_s2 (centered logits, raw logits, emb)
- gemma2_9b_v3_s2 (centered logits, raw logits, emb)
- glm4_9b_v3_s2   (centered logits, raw logits, emb)

Evaluates on frozen 5-fold StratifiedGroupKFold (Full OOF + 20 Unbalanced Partial-Cluster Scenarios)
and prints exact deployable weights, temperatures, Transductive head gain, and per-class confusion audit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, log_loss

from src.baseline_stylo import print_eval_report
from src.clustering import (
    compute_dense_embeddings,
    compute_hybrid_similarity,
    size_constrained_agglomerative,
)
from src.config import N_FOLDS, OUTPUTS_DIR, PROCESSED_DATA_DIR, SEED, find_data_file
from src.ensemble import get_device, l2_normalize
from src.optimize_ensemble import (
    loo_center_by_cluster,
    mps_linear_probe_cv,
    optimize_convex_lbfgs_nested_cv,
    transductive_pseudo_label_probe_cv,
)
from src.postprocess import (
    cluster_adaptive_logit_centering,
    fit_temperature,
    solve_cluster_hungarian,
    solve_cluster_sinkhorn,
)
from src.validation import FOLDS_PATH, LABEL_MAP_PATH, TestSetSimulator, evaluate_predictions

console = Console()
OOF_DIR = OUTPUTS_DIR / "oof"
V3_MODELS = ["qwen3_14b_v3_s2", "gemma2_9b_v3_s2", "glm4_9b_v3_s2"]


def main() -> None:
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

    console.rule("[bold cyan]1. Individual 3-Family v3 Performance (Strict 5-Fold OOF)")
    logits_3only: dict[str, np.ndarray] = {}
    logits_3plus_emb: dict[str, np.ndarray] = {}
    v3_embs = []

    for m in V3_MODELS:
        lg = np.load(OOF_DIR / f"{m}_logits.npy")
        raw = np.load(OOF_DIR / f"{m}_raw_logits.npy")
        emb = l2_normalize(np.load(OOF_DIR / f"{m}_emb.npy").astype(np.float32))
        emb_loo = loo_center_by_cluster(emb, fold_cids, alpha=0.90, renorm=True)
        v3_embs.append(emb_loo)

        T_c = fit_temperature(lg, y)
        T_r = fit_temperature(raw, y)
        p_c = softmax(lg / T_c, axis=1)
        p_r = softmax(raw / T_r, axis=1)
        console.print(
            f"  [green]{m:<18}[/green] | Raw BAcc={balanced_accuracy_score(y, raw.argmax(1)):.5f} (T={T_r:.3f}) "
            f"| Centered BAcc=[bold]{balanced_accuracy_score(y, lg.argmax(1)):.5f}[/bold] (T={T_c:.3f}, LL={log_loss(y, np.clip(p_c, 1e-12, 1.0)):.4f})"
        )
        logits_3only[f"{m}_cen"] = lg
        logits_3only[f"{m}_raw"] = raw
        logits_3plus_emb[f"{m}_cen"] = lg
        logits_3plus_emb[f"{m}_raw"] = raw

        lg_probe, b_probe = mps_linear_probe_cv(emb_loo, y, folds, weight_decay=0.08, lr=2.5e-2, epochs=130, dropout=0.35)
        logits_3plus_emb[f"{m}_loo_probe"] = lg_probe
        console.print(f"    -> LOO-Emb Probe BAcc = {b_probe:.5f}")

    X_v3_joint = np.hstack(v3_embs).astype(np.float32)
    lg_joint, b_joint = mps_linear_probe_cv(
        X_v3_joint, y, folds, weight_decay=0.12, lr=2.0e-2, epochs=140, dropout=0.45
    )
    logits_3plus_emb["v3_3fam_joint_emb"] = lg_joint
    console.print(
        f"  [bold magenta]Pure 3-Family v3 Joint LOO-Emb Probe (dim={X_v3_joint.shape[1]})[/bold magenta] -> OOF BAcc = [bold green]{b_joint:.5f}[/bold green]"
    )

    console.rule("[bold cyan]2. Convex L-BFGS-B Nested-CV (Deployable 3-Family Logits vs +Emb Probes)")
    ens_3lg, w_3lg = optimize_convex_lbfgs_nested_cv(logits_3only, y, folds, l2_reg=0.01)
    T_3lg = fit_temperature(ens_3lg, y)
    p_3lg = softmax(ens_3lg / T_3lg, axis=1)
    console.print(
        f"  [bold]3-Family Logits Only[/bold]: Argmax BAcc = [bold green]{balanced_accuracy_score(y, p_3lg.argmax(1)):.5f}[/bold green] "
        f"| LogLoss = [bold green]{log_loss(y, np.clip(p_3lg, 1e-12, 1.0)):.4f}[/bold green]"
    )
    for k, w in sorted(w_3lg.items(), key=lambda kv: -kv[1]):
        console.print(f"    w[{k:<22}] = {w:.4f}")

    ens_3full, w_3full = optimize_convex_lbfgs_nested_cv(logits_3plus_emb, y, folds, l2_reg=0.015)
    T_3full = fit_temperature(ens_3full, y)
    p_3full = softmax(ens_3full / T_3full, axis=1)
    console.print(
        f"  [bold]3-Family Logits + LOO-Emb Probes[/bold]: Argmax BAcc = [bold green]{balanced_accuracy_score(y, p_3full.argmax(1)):.5f}[/bold green] "
        f"| LogLoss = [bold green]{log_loss(y, np.clip(p_3full, 1e-12, 1.0)):.4f}[/bold green]"
    )
    for k, w in sorted(w_3full.items(), key=lambda kv: -kv[1]):
        if w >= 0.005:
            console.print(f"    w[{k:<26}] = {w:.4f}")

    console.rule("[bold cyan]3. Test-Time Transductive Self-Training on Pure 3-Family v3 Embeddings")
    lg_pl = transductive_pseudo_label_probe_cv(
        X_v3_joint, p_3full, y, folds, val_clusters_per_fold, conf_threshold=0.60, pseudo_weight=0.50, weight_decay=0.12
    )
    T_pl = fit_temperature(lg_pl, y)
    console.print(
        f"  Pure 3-Family Transductive Probe alone Argmax BAcc = [bold green]{balanced_accuracy_score(y, lg_pl.argmax(1)):.5f}[/bold green]"
    )
    # Test blend weights of Transductive probe
    for pw in (0.15, 0.25, 0.35):
        mix_lg = (1.0 - pw) * (ens_3full / T_3full) + pw * (lg_pl / T_pl)
        T_m = fit_temperature(mix_lg, y)
        pm = softmax(mix_lg / T_m, axis=1)
        console.print(
            f"  Blend (1-{pw:.2f}) Ens + {pw:.2f} Transductive -> Argmax BAcc = [bold green]{balanced_accuracy_score(y, pm.argmax(1)):.5f}[/bold green] "
            f"| LogLoss = {log_loss(y, np.clip(pm, 1e-12, 1.0)):.4f}"
        )

    best_tr_lg = 0.75 * (ens_3full / T_3full) + 0.25 * (lg_pl / T_pl)
    T_tr = fit_temperature(best_tr_lg, y)

    console.rule("[bold cyan]4. Post-Processing Sweep (Full OOF & 20 Unbalanced Partial-Cluster Scenarios)")
    sim_full = compute_hybrid_similarity(texts, dense_emb, 0.70, 0.30)
    cids_full, conf_full = size_constrained_agglomerative(sim_full, sim_threshold=0.50, max_cluster_size=18)

    sim = TestSetSimulator(folds_df, n_scenarios=20)
    scenarios = sim.generate_scenarios(fold=None)
    sc_clusters = []
    for sc in scenarios:
        idx = sc["indices"]
        sub_sim = compute_hybrid_similarity([texts[i] for i in idx], dense_emb[idx], 0.70, 0.30)
        sc_clusters.append(size_constrained_agglomerative(sub_sim, sim_threshold=0.50, max_cluster_size=18))

    tbl = Table(title="100% Kaggle-Deployable 3-Family v3 Pipeline (Full OOF + 20 Unbalanced Scenarios)")
    for col in ["Variant", "Full OOF BAcc", "20-Scen Unbal Mean", "Std"]:
        tbl.add_column(col, justify="right" if col != "Variant" else "left")

    configs = [
        ("3-Fam Logits Only + Argmax", ens_3lg / T_3lg, 0.0, "argmax", 1.0),
        ("3-Fam Logits Only + Cen(0.45) + Sink(0.75)", ens_3lg / T_3lg, 0.45, "sinkhorn", 0.75),
        ("3-Fam Logits Only + Cen(0.45) + Sink(0.70)", ens_3lg / T_3lg, 0.45, "sinkhorn", 0.70),
        ("3-Fam Logits Only + Cen(0.45) + Hungarian", ens_3lg / T_3lg, 0.45, "hungarian", 1.0),
        ("3-Fam +EmbProbe + Cen(0.45) + Sink(0.75)", ens_3full / T_3full, 0.45, "sinkhorn", 0.75),
        ("3-Fam +EmbProbe + Cen(0.45) + Hungarian", ens_3full / T_3full, 0.45, "hungarian", 1.0),
        ("3-Fam +Transductive + Cen(0.40) + Sink(0.75)", best_tr_lg / T_tr, 0.40, "sinkhorn", 0.75),
        ("3-Fam +Transductive + Cen(0.50) + Sink(0.75)", best_tr_lg / T_tr, 0.50, "sinkhorn", 0.75),
        ("3-Fam +Transductive + Cen(0.50) + Sink(0.65)", best_tr_lg / T_tr, 0.50, "sinkhorn", 0.65),
        ("3-Fam +Transductive + Cen(0.50) + Hungarian", best_tr_lg / T_tr, 0.50, "hungarian", 1.0),
        ("3-Fam +Transductive + Cen(0.50) + Sink(0.75)->Hung", best_tr_lg / T_tr, 0.50, "sink+hung", 0.75),
    ]

    best_unbal = -1.0
    best_unbal_preds = None
    best_unbal_name = ""
    for vname, lg_src, alpha, mode, tau in configs:
        p_f = softmax(cluster_adaptive_logit_centering(lg_src, cids_full, alpha=alpha), axis=1)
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

        um = float(np.mean(sc_vals))
        tbl.add_row(vname, f"{b_full:.5f}", f"{um:.5f}", f"{np.std(sc_vals):.5f}")
        if um > best_unbal:
            best_unbal = um
            best_unbal_preds = pf
            best_unbal_name = vname

    console.print(tbl)
    rep = evaluate_predictions(y, best_unbal_preds, n_words=n_words, label_map=label_map)
    print_eval_report(f"Best Kaggle-Deployable v3 Pipeline (by Unbal Sim): {best_unbal_name}", rep)


if __name__ == "__main__":
    main()
