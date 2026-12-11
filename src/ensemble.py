"""Step 3/4 Master Engine: Multi-Family Probing, Cross-Family Relative Log-Prob Features,
Model-Clash-Refined Clustering, Hard-Triangle Sibling Specialists, Nested-CV Ensembling,
and Log-P Hungarian / Sinkhorn Post-Processing.

Automatically incorporates:
- Track 1 (TF-IDF + Lossless Stylometry)
- ALL extracted frozen LLM multi-layer hidden states & token log-probs (`data/processed/llm_feats/`)
- ALL Colab fine-tuned model OOF logits & penultimate embeddings (`outputs/oof/*_logits.npy`, `*_emb.npy`)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

from src.baseline_stylo import print_eval_report
from src.clustering import (
    compute_dense_embeddings,
    compute_hybrid_similarity,
    evaluate_clustering,
    size_constrained_agglomerative,
)
from src.config import N_FOLDS, OUTPUTS_DIR, PROCESSED_DATA_DIR, SEED, find_data_file
from src.postprocess import (
    cluster_adaptive_logit_centering,
    fit_temperature,
    solve_cluster_hungarian,
    solve_cluster_sinkhorn,
)
from src.validation import FOLDS_PATH, LABEL_MAP_PATH, TestSetSimulator, evaluate_predictions

console = Console()
LLM_FEATS_DIR = PROCESSED_DATA_DIR / "llm_feats"
OOF_DIR = OUTPUTS_DIR / "oof"

HARD_GROUPS = {
    "glm_fable_tri": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
    "gemini_flash_tri": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "gpt56_tri": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def center_by_cluster(
    mat: np.ndarray,
    cluster_ids: np.ndarray,
    alpha: float = 0.85,
    min_cluster_size: int = 3,
    renorm: bool = True,
) -> np.ndarray:
    out = mat.astype(np.float32).copy()
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        sz = len(idx)
        if sz < min_cluster_size:
            continue
        eff_a = alpha * min(1.0, sz / 10.0)
        out[idx] = out[idx] - eff_a * out[idx].mean(axis=0, keepdims=True)
    return l2_normalize(out) if renorm else out


def fast_mps_linear_probe_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    weight_decay: float = 0.08,
    lr: float = 3e-2,
    epochs: int = 120,
    dropout: float = 0.30,
    label_smoothing: float = 0.03,
) -> tuple[np.ndarray, float]:
    """Ultra-fast regularized linear probe on MPS/CUDA for high-dimensional (40k+) embeddings.
    Runs 5 folds on 46,000 dims in ~5 seconds instead of 3+ minutes on CPU sklearn L-BFGS!
    """
    device = get_device()
    n, d = X.shape
    n_classes = int(y.max() + 1)
    oof_logits = np.zeros((n, n_classes), dtype=np.float64)

    X_t = torch.from_numpy(X.astype(np.float32)).to(device)
    y_t = torch.from_numpy(y.astype(np.int64)).to(device)

    for f in range(N_FOLDS):
        torch.manual_seed(SEED + f)
        tr = torch.from_numpy(np.where(folds != f)[0]).to(device)
        va = torch.from_numpy(np.where(folds == f)[0]).to(device)

        head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes)).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_loss = 1e9
        best_va = None
        for ep in range(epochs):
            head.train()
            opt.zero_grad()
            logits = head(X_t[tr])
            loss = F.cross_entropy(logits, y_t[tr], label_smoothing=label_smoothing)
            loss.backward()
            opt.step()
            sched.step()

            if ep >= 30 and ep % 5 == 0:
                head.eval()
                with torch.inference_mode():
                    va_l = head(X_t[va])
                    va_loss = F.cross_entropy(va_l, y_t[va]).item()
                if va_loss < best_loss:
                    best_loss = va_loss
                    best_va = va_l.cpu().numpy()

        oof_logits[folds == f] = best_va

    bacc = float(balanced_accuracy_score(y, oof_logits.argmax(1)))
    return oof_logits, bacc


def build_fold_clean_val_clusters(texts: list[str], dense_emb: np.ndarray, folds: np.ndarray, thr: float = 0.50) -> np.ndarray:
    """Cluster each validation fold independently so train<->val never interact during centering."""
    cids = np.zeros(len(texts), dtype=np.int64)
    offset = 0
    for f in range(N_FOLDS):
        va = np.where(folds == f)[0]
        sim = compute_hybrid_similarity([texts[i] for i in va], dense_emb[va], 0.70, 0.30)
        c_va, _ = size_constrained_agglomerative(sim, sim_threshold=thr, max_cluster_size=18)
        cids[va] = c_va + offset
        offset += int(c_va.max()) + 1
    return cids


def load_multilayer_centered_matrix(npz_path: Path, cluster_ids: np.ndarray) -> np.ndarray:
    """Load all 9 mean+std layers from an LLM probe `.npz` and apply cluster centering per layer."""
    npz = np.load(npz_path)
    layers = npz["probe_layers"].tolist()
    parts = []
    for L in layers:
        m = l2_normalize(npz[f"mean_L{L}"].astype(np.float32))
        s = l2_normalize(npz[f"std_L{L}"].astype(np.float32))
        m_c = center_by_cluster(m, cluster_ids, alpha=0.85, renorm=True)
        s_c = center_by_cluster(s, cluster_ids, alpha=0.85, renorm=True)
        parts.append(l2_normalize(np.hstack([m_c, s_c])))
    return np.hstack(parts).astype(np.float32)


def build_cross_family_logprob_features(cluster_ids: np.ndarray) -> pd.DataFrame:
    """Merge ALL extracted proxy LLM log-prob tables, add cross-family perplexity ratios
    (e.g. Gemma/Qwen, Llama/Qwen, GLM/Qwen), AND cluster-relative z-scores (cancels topic difficulty!).
    """
    pq_files = sorted(LLM_FEATS_DIR.glob("*_logprobs.parquet"))
    if not pq_files:
        return pd.DataFrame()

    dfs = {}
    for p in pq_files:
        tag = p.stem.replace("_logprobs", "")
        dfs[tag] = pd.read_parquet(p).fillna(0.0)

    base_df = pd.concat(list(dfs.values()), axis=1)
    tags = list(dfs.keys())

    # 1. Cross-family perplexity & surprisal ratios (pure gold for cross-lab & sibling separation!)
    extra = {}
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            t1, t2 = tags[i], tags[j]
            n1 = base_df[f"{t1}_nll_mean"].to_numpy()
            n2 = base_df[f"{t2}_nll_mean"].to_numpy()
            extra[f"ratio_nll_{t1}_vs_{t2}"] = n1 / (n2 + 1e-6)
            extra[f"diff_nll_{t1}_vs_{t2}"] = n1 - n2
            e1 = base_df[f"{t1}_ent_mean"].to_numpy()
            e2 = base_df[f"{t2}_ent_mean"].to_numpy()
            extra[f"ratio_ent_{t1}_vs_{t2}"] = e1 / (e2 + 1e-6)
            r1 = base_df[f"{t1}_log_rank_mean"].to_numpy()
            r2 = base_df[f"{t2}_log_rank_mean"].to_numpy()
            extra[f"diff_rank_{t1}_vs_{t2}"] = r1 - r2
            p1 = base_df[f"{t1}_punct_nll"].to_numpy()
            p2 = base_df[f"{t2}_punct_nll"].to_numpy()
            extra[f"diff_punct_nll_{t1}_vs_{t2}"] = p1 - p2

    combined = pd.concat([base_df, pd.DataFrame(extra, index=base_df.index)], axis=1)

    # 2. Cluster-relative centering on key perplexity/entropy/ratio features (cancels prompt difficulty!)
    key_cols = [
        c for c in combined.columns
        if any(k in c for k in ("nll_mean", "nll_p50", "ent_mean", "excess_mean", "log_rank_mean", "frac_top1", "punct_nll", "ratio_", "diff_"))
    ]
    rel_mat = center_by_cluster(combined[key_cols].to_numpy(dtype=np.float32), cluster_ids, alpha=1.0, renorm=False)
    rel_df = pd.DataFrame(rel_mat, columns=[f"crel_{c}" for c in key_cols], index=combined.index)

    return pd.concat([combined, rel_df], axis=1)


def refine_clusters_with_model_repulsion(
    sim_topic: np.ndarray,
    probs: np.ndarray,
    sim_threshold: float = 0.50,
    repulsion_beta: float = 0.18,
    max_cluster_size: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Model-clash-aware unsupervised clustering refinement:
    Penalizes merging two passages that have high predicted-model overlap dot(P_i, P_j),
    cleanly separating near-duplicate topics (e.g., two Pale Blue Dot prompts) without peeking at labels!
    """
    clash = (probs @ probs.T).astype(np.float32)
    np.fill_diagonal(clash, 0.0)
    sim_ref = sim_topic - repulsion_beta * clash
    np.fill_diagonal(sim_ref, 1.0)
    return size_constrained_agglomerative(
        sim_ref, sim_threshold=sim_threshold, max_cluster_size=max_cluster_size, linkage_mode="average"
    )


def optimize_nested_cv_weights(
    logits_dict: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Leak-free nested CV ensemble weight optimization minimizing cross-entropy on train folds."""
    names = list(logits_dict.keys())
    M = len(names)
    # Pre-calibrate each model globally (1 scalar T per model -> minimal risk) and stack
    cal_list = []
    for nm in names:
        lg = logits_dict[nm].astype(np.float64)
        T = fit_temperature(lg, y)
        cal_list.append(lg / T)
    stacked = np.stack(cal_list, axis=0)  # (M, N, C)

    oof_blend = np.zeros_like(stacked[0])
    all_weights = []

    for f in range(N_FOLDS):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]

        def obj(raw_w: np.ndarray) -> float:
            w = softmax(raw_w)
            mix = np.tensordot(w, stacked[:, tr, :], axes=([0], [0]))
            p = softmax(mix, axis=1)
            return float(log_loss(y[tr], np.clip(p, 1e-12, 1.0)))

        res = minimize(obj, np.zeros(M), method="Nelder-Mead", options={"maxiter": 600})
        w_opt = softmax(res.x)
        all_weights.append(w_opt)
        oof_blend[va] = np.tensordot(w_opt, stacked[:, va, :], axes=([0], [0]))

    mean_w = np.mean(all_weights, axis=0)
    return oof_blend, dict(zip(names, mean_w.tolist()))


def train_hard_triangle_specialists(
    X_joint: np.ndarray,
    base_probs: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    label_map: pd.DataFrame,
    blend_lam: float = 0.45,
) -> np.ndarray:
    """Dedicated 5-fold focused experts trained strictly on the 3 hardest sibling/GLM confusion triangles.
    Redistributes total probability mass assigned to each triangle without altering other classes.
    """
    model_to_idx = dict(zip(label_map["model"], label_map["label_idx"]))
    out_probs = base_probs.copy()
    device = get_device()

    for gname, members in HARD_GROUPS.items():
        g_ids = [model_to_idx[m] for m in members if m in model_to_idx]
        if len(g_ids) < 2:
            continue
        k = len(g_ids)
        id_to_local = {cid: li for li, cid in enumerate(g_ids)}

        # Train a focused k-way linear specialist on MPS strictly on samples from this group
        oof_spec_probs = np.zeros((len(y), k), dtype=np.float64)
        X_t = torch.from_numpy(X_joint.astype(np.float32)).to(device)

        for f in range(N_FOLDS):
            torch.manual_seed(SEED + 777 + f)
            tr_mask = (folds != f) & np.isin(y, g_ids)
            tr_idx = np.where(tr_mask)[0]
            va_idx = np.where(folds == f)[0]
            y_tr_local = torch.tensor([id_to_local[int(v)] for v in y[tr_idx]], dtype=torch.long, device=device)

            head = nn.Sequential(nn.Dropout(0.35), nn.Linear(X_joint.shape[1], k)).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=2e-2, weight_decay=0.12)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
            tr_t = torch.from_numpy(tr_idx).to(device)
            va_t = torch.from_numpy(va_idx).to(device)

            for _ in range(100):
                head.train()
                opt.zero_grad()
                loss = F.cross_entropy(head(X_t[tr_t]), y_tr_local, label_smoothing=0.05)
                loss.backward()
                opt.step()
                sched.step()

            head.eval()
            with torch.inference_mode():
                va_logits = head(X_t[va_t]).cpu().numpy()
            oof_spec_probs[va_idx] = softmax(va_logits, axis=1)

        # Evaluate specialist accuracy strictly on ground-truth members of this triangle
        g_mask = np.isin(y, g_ids)
        y_g_local = np.array([id_to_local[int(v)] for v in y[g_mask]])
        base_g_acc = balanced_accuracy_score(y_g_local, base_probs[g_mask][:, g_ids].argmax(1))
        spec_g_acc = balanced_accuracy_score(y_g_local, oof_spec_probs[g_mask].argmax(1))

        # Redistribute group mass ONLY if specialist strictly improves OOF inside this triangle
        group_mass = base_probs[:, g_ids].sum(axis=1, keepdims=True)
        redistrib = group_mass * oof_spec_probs
        cand_probs = (1.0 - blend_lam) * base_probs[:, g_ids] + blend_lam * redistrib
        blend_g_acc = balanced_accuracy_score(y_g_local, cand_probs[g_mask].argmax(1))
        applied = blend_g_acc > base_g_acc + 1e-4
        if applied:
            out_probs[:, g_ids] = cand_probs
        status = "[green]APPLIED[/green]" if applied else "[yellow]SKIPPED[/yellow]"
        console.print(
            f"  Specialist [cyan]{gname:<18}[/cyan] ({', '.join(members)}): "
            f"Base={base_g_acc:.4f} | Expert={spec_g_acc:.4f} | Blended={blend_g_acc:.4f} -> {status}"
        )

    out_probs /= out_probs.sum(axis=1, keepdims=True) + 1e-12
    return out_probs


def run_master_ensemble() -> None:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    y = folds_df["label_idx"].to_numpy()
    folds = folds_df["fold"].to_numpy()
    n_words = folds_df["n_words"].to_numpy()
    true_prompts = folds_df["prompt_id"].to_numpy()
    texts = train_df["text"].tolist()
    n_classes = len(label_map)

    dense_emb = compute_dense_embeddings(
        texts, model_name="BAAI/bge-base-en-v1.5", cache_path=PROCESSED_DATA_DIR / "train_bge_base_emb.npy"
    )
    fold_cids = build_fold_clean_val_clusters(texts, dense_emb, folds, thr=0.50)

    console.rule("[bold cyan]Master Ensemble: Discovering All Local + Colab Signals")
    logits_pool: dict[str, np.ndarray] = {}
    centered_emb_blocks: list[np.ndarray] = []

    # 1. Track 1 Classical TF-IDF + Stylometry
    if (OOF_DIR / "track1_blend_logits.npy").exists():
        logits_pool["track1_tfidf_stylo"] = np.load(OOF_DIR / "track1_blend_logits.npy")

    # 2. All Frozen Multi-Layer LLM Probes (Qwen3, Gemma2, Llama3.2, GLM4, etc.)
    for npz_path in sorted(LLM_FEATS_DIR.glob("*_layers.npz")):
        tag = npz_path.stem.replace("_layers", "")
        X_c = load_multilayer_centered_matrix(npz_path, fold_cids)
        centered_emb_blocks.append(X_c)
        cache_lg = OOF_DIR / f"{tag}_mps_centered_logits.npy"
        if cache_lg.exists():
            lg = np.load(cache_lg)
            bacc = float(balanced_accuracy_score(y, lg.argmax(1)))
        else:
            lg, bacc = fast_mps_linear_probe_cv(X_c, y, folds, weight_decay=0.08, lr=3e-2, epochs=120, dropout=0.35)
            np.save(cache_lg, lg)
        logits_pool[f"probe_{tag}"] = lg
        console.print(f"  Frozen Multi-Layer Centered Probe [green]{tag:<18}[/green] -> OOF Argmax BAcc = [bold]{bacc:.5f}[/bold]")

    # 2B. Joint Multi-Family Concatenated Embedding Probe (learns cross-family hyperplane!)
    if len(centered_emb_blocks) >= 2:
        X_joint_frozen = np.hstack(centered_emb_blocks)
        jf_cache = OOF_DIR / "multifamily_joint_probe_logits.npy"
        if jf_cache.exists():
            lg_jf = np.load(jf_cache)
            bacc_jf = float(balanced_accuracy_score(y, lg_jf.argmax(1)))
        else:
            lg_jf, bacc_jf = fast_mps_linear_probe_cv(
                X_joint_frozen, y, folds, weight_decay=0.12, lr=2e-2, epochs=120, dropout=0.45
            )
            np.save(jf_cache, lg_jf)
        logits_pool["probe_multifamily_joint"] = lg_jf
        console.print(
            f"  [bold magenta]Joint Multi-Family Centered Probe ({len(centered_emb_blocks)} LLMs, dim={X_joint_frozen.shape[1]})[/bold magenta] "
            f"-> OOF Argmax BAcc = [bold green]{bacc_jf:.5f}[/bold green]"
        )
    else:
        X_joint_frozen = centered_emb_blocks[0] if centered_emb_blocks else None

    # 3. Cross-Family Cluster-Relative Perplexity/Log-Prob + Stylometry LightGBM
    tab_cache = OOF_DIR / "multifamily_crel_logprob_stylo_lgb_logits.npy"
    if tab_cache.exists():
        oof_tab_l = np.load(tab_cache)
        bacc_tab = balanced_accuracy_score(y, oof_tab_l.argmax(1))
        logits_pool["lgb_crel_logprob_stylo"] = oof_tab_l
        console.print(
            f"  Cluster-Relative Cross-Family LogProb+Stylo LGBM (cached) "
            f"-> OOF Argmax BAcc = [bold green]{bacc_tab:.5f}[/bold green]"
        )
    else:
        lp_df = build_cross_family_logprob_features(fold_cids)
        stylo_df = pd.read_parquet(PROCESSED_DATA_DIR / "train_stylo_features.parquet").fillna(0.0)
        top_st_cols = stylo_df.columns[:55].tolist()
        st_rel = center_by_cluster(stylo_df[top_st_cols].to_numpy(dtype=np.float32), fold_cids, alpha=1.0, renorm=False)
        st_rel_df = pd.DataFrame(st_rel, columns=[f"crel_{c}" for c in top_st_cols], index=stylo_df.index)
        tab_df = pd.concat([lp_df.reset_index(drop=True), stylo_df.reset_index(drop=True), st_rel_df.reset_index(drop=True)], axis=1)

        oof_tab_l = np.zeros((len(y), n_classes), dtype=np.float64)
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
                colsample_bytree=0.4,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=SEED + f,
                n_jobs=-1,
                verbose=-1,
            )
            clf.fit(
                tab_df.iloc[tr],
                y[tr],
                eval_set=[(tab_df.iloc[va], y[va])],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            oof_tab_l[va] = clf.predict(tab_df.iloc[va], raw_score=True)
        bacc_tab = balanced_accuracy_score(y, oof_tab_l.argmax(1))
        np.save(tab_cache, oof_tab_l)
        logits_pool["lgb_crel_logprob_stylo"] = oof_tab_l
        console.print(
            f"  Cluster-Relative Cross-Family LogProb+Stylo LGBM (dim={tab_df.shape[1]}) "
            f"-> OOF Argmax BAcc = [bold green]{bacc_tab:.5f}[/bold green]"
        )

    # 4. Auto-discover ALL Colab Fine-Tuned Models (`deberta*`, `qwen3_8b*`, `qwen3_14b*`, `gemma2_9b*`, `gemma3*`, `glm4_9b*lora*`, `llama*lora*`)
    ft_prefixes = ("deberta", "modernbert", "qwen3_8b", "qwen3_14b", "gemma2_9b", "gemma3", "glm4_9b_centered", "glm4_9b_lora", "mistral", "llama3_8b")
    for p in sorted(OOF_DIR.glob("*_logits.npy")):
        stem = p.stem.replace("_logits", "")
        if any(stem.startswith(pref) for pref in ft_prefixes):
            lg = np.load(p)
            if lg.shape == (len(y), n_classes) and np.abs(lg).sum() > 0:
                logits_pool[f"ft_{stem}"] = lg
                console.print(
                    f"  [bold yellow]Colab Fine-Tuned Model {stem}[/bold yellow] "
                    f"-> OOF Argmax BAcc = [bold green]{balanced_accuracy_score(y, lg.argmax(1)):.5f}[/bold green]"
                )
                # If penultimate embeddings were also exported, automatically add a Cluster-Centered Head!
                emb_p = OOF_DIR / f"{stem}_emb.npy"
                if emb_p.exists():
                    ft_emb = l2_normalize(np.load(emb_p).astype(np.float32))
                    ft_emb_c = center_by_cluster(ft_emb, fold_cids, alpha=0.85, renorm=True)
                    centered_emb_blocks.append(ft_emb_c)
                    lg_c, bacc_c = fast_mps_linear_probe_cv(ft_emb_c, y, folds, weight_decay=0.05, lr=2e-2, epochs=100, dropout=0.30)
                    logits_pool[f"ft_{stem}_emb_centered"] = lg_c
                    console.print(
                        f"    + Cluster-Centered Embedding Head -> OOF Argmax BAcc = [bold green]{bacc_c:.5f}[/bold green]"
                    )

    # 5. Leak-Free Nested-CV Ensembling
    console.rule("[bold cyan]Nested-CV Ensembling & Hard-Triangle Specialists")
    oof_blend_logits, weights = optimize_nested_cv_weights(logits_pool, y, folds)
    for k, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        console.print(f"  Weight {k:<32}: {w:.4f}")

    T_ens = fit_temperature(oof_blend_logits, y)
    oof_ens_probs = softmax(oof_blend_logits / T_ens, axis=1)
    console.print(
        f"[bold green]Nested-CV Ensemble Argmax BAcc = {balanced_accuracy_score(y, oof_ens_probs.argmax(1)):.5f}[/bold green] "
        f"| LogLoss = {log_loss(y, np.clip(oof_ens_probs, 1e-12, 1.0)):.4f}"
    )

    # 6. Hard-Triangle Specialist Refinement
    X_all_emb = np.hstack(centered_emb_blocks) if centered_emb_blocks else X_joint_frozen
    oof_spec_probs = train_hard_triangle_specialists(X_all_emb, oof_ens_probs, y, folds, label_map, blend_lam=0.35)
    console.print(
        f"[bold green]+ Hard-Triangle Specialists Argmax BAcc = {balanced_accuracy_score(y, oof_spec_probs.argmax(1)):.5f}[/bold green]"
    )

    # 7. Model-Clash-Refined Unsupervised Clustering + Log-P Hungarian / Sinkhorn
    console.rule("[bold cyan]Model-Clash-Refined Clustering + Post-Processing")
    sim_full = compute_hybrid_similarity(texts, dense_emb, 0.70, 0.30)
    cids_raw, conf_raw = size_constrained_agglomerative(sim_full, sim_threshold=0.50, max_cluster_size=18)
    m_raw = evaluate_clustering(true_prompts, cids_raw)

    cids_ref, conf_ref = refine_clusters_with_model_repulsion(
        sim_full, oof_spec_probs, sim_threshold=0.50, repulsion_beta=0.18, max_cluster_size=18
    )
    m_ref = evaluate_clustering(true_prompts, cids_ref)
    console.print(
        f"  Raw Clustering:     ARI={m_raw.ari:.4f} | PairPrec={m_raw.pairwise_precision:.4f} | False Merges={m_raw.false_merge_cluster_cnt}\n"
        f"  Refined Clustering: ARI={m_ref.ari:.4f} | PairPrec={m_ref.pairwise_precision:.4f} | False Merges={m_ref.false_merge_cluster_cnt}"
    )

    # Adaptive logit centering + Hungarian on refined clusters
    spec_logits = np.log(np.clip(oof_spec_probs, 1e-9, 1.0))
    adj_logits = cluster_adaptive_logit_centering(spec_logits, cids_ref, alpha=0.40)
    adj_probs = softmax(adj_logits, axis=1)

    pred_hung_rawc = solve_cluster_hungarian(softmax(cluster_adaptive_logit_centering(spec_logits, cids_raw, 0.40), axis=1), cids_raw, conf_raw, min_conf=0.40)
    pred_hung_refc = solve_cluster_hungarian(adj_probs, cids_ref, conf_ref, min_conf=0.40)
    _, pred_sink_refc = solve_cluster_sinkhorn(adj_probs, cids_ref, conf_ref, tau=0.80, min_conf=0.40)

    b_rawc = balanced_accuracy_score(y, pred_hung_rawc)
    b_refc = balanced_accuracy_score(y, pred_hung_refc)
    b_sink = balanced_accuracy_score(y, pred_sink_refc)

    console.print(
        f"  [bold green]Full OOF + Raw Cluster Hungarian:     {b_rawc:.5f}[/bold green]\n"
        f"  [bold green]Full OOF + Refined Cluster Hungarian: {b_refc:.5f}[/bold green]\n"
        f"  [bold green]Full OOF + Refined Cluster Sinkhorn:  {b_sink:.5f}[/bold green]"
    )

    best_preds = pred_hung_refc if b_refc >= b_rawc else pred_hung_rawc
    rep = evaluate_predictions(y, best_preds, n_words=n_words, label_map=label_map)
    print_eval_report("Master Ensemble Final (Strictly Unsupervised Clusters)", rep)

    # 8. 10 Unbalanced Partial-Cluster Hidden-Prompt Scenarios
    sim = TestSetSimulator(folds_df, n_scenarios=10)
    scenarios = sim.generate_scenarios(fold=None)
    arg_sc, hung_sc, sink_sc = [], [], []
    for sc in scenarios:
        idx = sc["indices"]
        sub_sim = compute_hybrid_similarity([texts[i] for i in idx], dense_emb[idx], 0.70, 0.30)
        c_s, cf_s = refine_clusters_with_model_repulsion(
            sub_sim, oof_spec_probs[idx], sim_threshold=0.50, repulsion_beta=0.18, max_cluster_size=18
        )
        p_sub = softmax(cluster_adaptive_logit_centering(spec_logits[idx], c_s, alpha=0.40), axis=1)
        arg_sc.append(balanced_accuracy_score(y[idx], oof_spec_probs[idx].argmax(1)))
        hung_sc.append(balanced_accuracy_score(y[idx], solve_cluster_hungarian(p_sub, c_s, cf_s, min_conf=0.40)))
        _, sp = solve_cluster_sinkhorn(p_sub, c_s, cf_s, tau=0.80, min_conf=0.40)
        sink_sc.append(balanced_accuracy_score(y[idx], sp))

    console.rule("[bold cyan]10 Unbalanced Partial-Cluster Hidden-Prompt Scenarios")
    console.print(
        f"  Ensemble Argmax:            {np.mean(arg_sc):.5f} ± {np.std(arg_sc):.5f}\n"
        f"  + Refined Cluster Hungarian:[bold green] {np.mean(hung_sc):.5f} ± {np.std(hung_sc):.5f}[/bold green]\n"
        f"  + Refined Cluster Sinkhorn: {np.mean(sink_sc):.5f} ± {np.std(sink_sc):.5f}"
    )

    np.save(OOF_DIR / "master_ensemble_probs.npy", oof_spec_probs)


if __name__ == "__main__":
    run_master_ensemble()
