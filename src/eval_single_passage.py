"""Strict Zero-Clustering Single-Passage CV, Mass-Preserving Sibling Residual, and Realistic 1-2/Prompt Simulator.

Replaces prompt-cluster post-processing (which backfired on LB 0.482 because hidden test has ~1-2 passages/prompt!)
with 100% single-passage, LB-faithful validation and post-processing:
1. Evaluates all models strictly on single-passage logits (ZERO test clustering, ZERO centering, ZERO Hungarian).
2. Evaluates on 20 realistic hidden-test scenarios: 1-2 passages per prompt + unequal/skewed class mixes!
3. Validates Mass-Preserving Lossless-Stylometry Sibling Residual + Mild Prior-Preserving Sinkhorn strictly via Nested CV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

from src.baseline_stylo import print_eval_report
from src.config import N_FOLDS, OUTPUTS_DIR, SEED, find_data_file
from src.features import extract_stylometry_features
from src.optimize_ensemble import optimize_convex_lbfgs_nested_cv
from src.postprocess import fit_temperature
from src.validation import FOLDS_PATH, LABEL_MAP_PATH, evaluate_predictions

console = Console()
OOF_DIR = OUTPUTS_DIR / "oof"


def mild_global_sinkhorn(
    log_probs: np.ndarray,
    blend_w: float = 0.25,
    target_mix: float = 0.35,
    n_iters: int = 80,
) -> np.ndarray:
    """Mild global prior-preserving Sinkhorn (NO prompt clustering!).
    Blends (1 - blend_w) * log(P) + blend_w * log(Q) where Q softly pulls marginals toward
    (1 - target_mix) * marginal(P) + target_mix * uniform. Safe under skewed test class mixes!
    """
    n, c = log_probs.shape
    p = np.exp(log_probs - logsumexp(log_probs, axis=1, keepdims=True))
    p = np.clip(p, 1e-9, 1.0)
    marg = p.mean(axis=0)
    target = (1.0 - target_mix) * marg + target_mix * (1.0 / c)
    target = target / target.sum()

    q = p.copy()
    for _ in range(n_iters):
        q /= q.sum(axis=1, keepdims=True) + 1e-12
        col = q.mean(axis=0, keepdims=True)
        q *= (target[None, :] / (col + 1e-12))
    q /= q.sum(axis=1, keepdims=True) + 1e-12
    return (1.0 - blend_w) * np.log(p) + blend_w * np.log(np.clip(q, 1e-9, 1.0))


def mass_preserving_sibling_residual_cv(
    base_log_probs: np.ndarray,
    X_stylo: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    label_map: pd.DataFrame,
    C: float = 0.03,
    strength: float = 0.12,
    margin_cap: float = 0.65,
) -> np.ndarray:
    """Per-lab lossless-stylometry sibling residual preserving total lab probability mass (`logsumexp`).
    Strictly fit inside prompt-grouped 5-fold CV (zero leakage, zero clustering!).
    """
    n, c = base_log_probs.shape
    out = base_log_probs.copy()
    p_base = np.exp(base_log_probs - logsumexp(base_log_probs, axis=1, keepdims=True))
    top2 = np.sort(p_base, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    gate = np.clip((margin_cap - margin) / margin_cap, 0.0, 1.0) * strength

    # Group class indices by lab (only multi-model labs: openai, anthropic, google, zai)
    lab_groups: dict[str, list[int]] = {}
    for _, row in label_map.iterrows():
        lab_groups.setdefault(str(row["lab"]), []).append(int(row["label_idx"]))
    multi_labs = {lab: sorted(idxs) for lab, idxs in lab_groups.items() if len(idxs) >= 2}

    for f in range(N_FOLDS):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        for lab, idxs in multi_labs.items():
            tr_sub = tr[np.isin(y[tr], idxs)]
            idx_to_local = {gi: li for li, gi in enumerate(idxs)}
            y_tr_loc = np.array([idx_to_local[int(v)] for v in y[tr_sub]], dtype=np.int64)

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_stylo[tr_sub])
            X_va_s = scaler.transform(X_stylo[va])

            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr_s, y_tr_loc)
            sib_lp = np.log(np.clip(clf.predict_proba(X_va_s), 1e-9, 1.0))  # (len(va), k)

            # Mass-preserving within-lab update!
            cur = out[np.ix_(va, idxs)]
            lab_mass = logsumexp(cur, axis=1, keepdims=True)
            cur_within = cur - lab_mass
            updated_within = (1.0 - gate[va, None]) * cur_within + gate[va, None] * sib_lp
            updated_within -= logsumexp(updated_within, axis=1, keepdims=True)
            out[np.ix_(va, idxs)] = lab_mass + updated_within

    return out - logsumexp(out, axis=1, keepdims=True)


def generate_realistic_1to2_scenarios(folds_df: pd.DataFrame, n_scenarios: int = 20, seed: int = SEED) -> list[np.ndarray]:
    """Mimics the REAL hidden test layout: ~1-2 passages per prompt + skewed/unequal class counts!"""
    rng = np.random.default_rng(seed)
    prompts = folds_df["prompt_id"].unique()
    scenarios = []
    for _ in range(n_scenarios):
        # Skewed Dirichlet class weights (ratio ~4:1 between frequent and rare models)
        cls_w = rng.dirichlet(np.full(18, 2.5))
        chosen = []
        for pid in prompts:
            sub = folds_df[folds_df["prompt_id"] == pid]
            k = int(rng.choice([1, 1, 2, 2, 3], p=[0.35, 0.15, 0.30, 0.10, 0.10]))
            w = cls_w[sub["label_idx"].to_numpy()]
            w = w / w.sum()
            pick = rng.choice(sub.index.to_numpy(), size=min(k, len(sub)), replace=False, p=w)
            chosen.extend(pick.tolist())
        scenarios.append(np.array(sorted(chosen), dtype=np.int64))
    return scenarios


def main() -> None:
    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    y = folds_df["label_idx"].to_numpy()
    folds = folds_df["fold"].to_numpy()
    n_words = folds_df["n_words"].to_numpy()

    console.rule("[bold cyan]Strict Zero-Clustering Single-Passage Benchmark (LB-Faithful!)")
    X_stylo = extract_stylometry_features(train_df["text"]).to_numpy(dtype=np.float32)
    X_stylo = np.nan_to_num(X_stylo, nan=0.0, posinf=0.0, neginf=0.0)

    # Auto-discover all single-passage v5 & v4 models + legacy v3 raw heads + Track 1
    pool: dict[str, np.ndarray] = {}
    for pat in ("*_v5*_logits.npy", "*_v4*_logits.npy"):
        for p in sorted(OOF_DIR.glob(pat)):
            name = p.stem.replace("_logits", "")
            lg = np.load(p)
            tag = "v5" if "_v5" in name else "v4"
            console.print(f"  [bold green]{tag} Single-Passage {name:<28}[/bold green] OOF BAcc = {balanced_accuracy_score(y, lg.argmax(1)):.5f}")
            pool[name] = lg

    for m in ["qwen3_14b_v3_s2", "gemma2_9b_v3_s2", "glm4_9b_v3_s2"]:
        rp = OOF_DIR / f"{m}_raw_logits.npy"
        if rp.exists():
            lg = np.load(rp)
            console.print(f"  [yellow]v3 Raw Fallback   {m:<28}[/yellow] OOF BAcc = {balanced_accuracy_score(y, lg.argmax(1)):.5f}")
            pool[f"{m}_raw"] = lg

    t1 = OOF_DIR / "track1_blend_logits.npy"
    if t1.exists():
        lg = np.load(t1)
        console.print(f"  [cyan]Track1 TFIDF+Stylo[/cyan]                             OOF BAcc = {balanced_accuracy_score(y, lg.argmax(1)):.5f}")
        pool["track1_tfidf_stylo"] = lg

    ens, weights = optimize_convex_lbfgs_nested_cv(pool, y, folds, l2_reg=0.015)
    T_ens = fit_temperature(ens, y)
    base_lp = log_softmax(ens / T_ens, axis=1)

    console.print("\n[bold]Convex L-BFGS-B Single-Passage Weights:[/bold]")
    for k, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        if w >= 0.005:
            console.print(f"  {k:<32}: {w:.4f}")

    # Evaluate on Full OOF + 20 Realistic 1-2/Prompt Skewed Scenarios
    scenarios = generate_realistic_1to2_scenarios(folds_df, n_scenarios=20)

    sib_lp = mass_preserving_sibling_residual_cv(base_lp, X_stylo, y, folds, label_map, C=0.03, strength=0.14, margin_cap=0.65)
    sink_lp = mild_global_sinkhorn(base_lp, blend_w=0.25, target_mix=0.35)
    both_lp = mild_global_sinkhorn(sib_lp, blend_w=0.25, target_mix=0.35)

    tbl = Table(title="Single-Passage Post-Processing (Full Prompt-Grouped OOF & 20 Realistic 1-2/Prompt Skewed Scenarios)")
    for c in ["Variant", "Full OOF BAcc", "LogLoss", "1-2/Prompt Skew Mean", "Std"]:
        tbl.add_column(c, justify="right" if c != "Variant" else "left")

    best_score = -1.0
    best_lp = base_lp
    best_name = ""
    for name, lp in [
        ("1. Pure Single-Passage Ensemble Argmax", base_lp),
        ("2. + Mass-Preserving Stylo Sibling Residual", sib_lp),
        ("3. + Mild Global Sinkhorn (0.25/0.35)", sink_lp),
        ("4. + Sibling Residual + Mild Sinkhorn", both_lp),
    ]:
        b_full = balanced_accuracy_score(y, lp.argmax(1))
        ll = log_loss(y, np.exp(lp))
        sc_vals = []
        for idx in scenarios:
            if "Sinkhorn" in name:
                src = sib_lp[idx] if "Residual" in name else base_lp[idx]
                p_sc = mild_global_sinkhorn(src, blend_w=0.25, target_mix=0.35).argmax(1)
            else:
                p_sc = lp[idx].argmax(1)
            sc_vals.append(balanced_accuracy_score(y[idx], p_sc))
        sm = float(np.mean(sc_vals))
        tbl.add_row(name, f"{b_full:.5f}", f"{ll:.4f}", f"{sm:.5f}", f"{np.std(sc_vals):.5f}")
        if b_full > best_score:
            best_score = b_full
            best_lp = lp
            best_name = name

    console.print(tbl)
    rep = evaluate_predictions(y, best_lp.argmax(1), n_words=n_words, label_map=label_map)
    print_eval_report(f"Best Zero-Cluster Single-Passage Pipeline: {best_name}", rep)


if __name__ == "__main__":
    main()
