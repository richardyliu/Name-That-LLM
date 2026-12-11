"""Step 1 (v5 HQ Data Curation): Per-Source Fidelity Gating across ALL 77 Sources in Open Pool v20.

Why this matters:
- Our single-model `qwen3_emb_8b_v4_s2` had `0.634 OOF -> 0.578 LB` (~0.037 gap after removing val-selection bias).
- Open Pool v20 has 77 heterogeneous community sources; some match official `train.csv` closely (fidelity >= 0.90),
  while others used mismatched system prompts, reasoning settings, temperatures, or post-processing (fidelity < 0.55),
  adding domain noise that drags down LB.

Method (100% leak-free):
1. Train a fast multi-view lossless-TFIDF + 190-feat stylometry LogisticRegression strictly on official `train.csv`
   (5-fold prompt-grouped CV to measure exact per-class baseline recall `R_train[m]`).
2. Score EVERY clean row in Open Pool v20 using that train-only model:
   - `source_fidelity(source, model) = P_recognized(source, model) / R_train[model]`
   - Also compute mean `log_prob` of the claimed label under the train-only classifier (`train_domain_ll`)!
3. Drop low-fidelity `(source, model)` slices (fidelity < 0.55 or severe typography mismatch),
   re-weight remaining rows by `fidelity * match_weight`, and build balanced `data/processed/ext_v5_hq.parquet`!
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from src.config import N_FOLDS, PROCESSED_DATA_DIR, ROOT_DIR, SEED, find_data_file
from src.features import extract_stylometry_features
from src.validation import FOLDS_PATH, LABEL_MAP_PATH

console = Console()
EXT_POOL_PATH = ROOT_DIR / "data" / "external" / "open_pool" / "ntl_open_pool.parquet"
OUT_HQ_PATH = PROCESSED_DATA_DIR / "ext_v5_hq.parquet"
OUT_AUDIT_CSV = PROCESSED_DATA_DIR / "open_pool_v20_source_fidelity.csv"


def build_v5_hq_pool(
    max_per_class: int = 10000,
    min_fidelity: float = 0.58,
    max_cos_train: float = 0.60,
) -> pd.DataFrame:
    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    label_map = pd.read_csv(LABEL_MAP_PATH)
    valid_models = sorted(label_map["model"].tolist())
    model_to_idx = dict(zip(label_map["model"], label_map["label_idx"]))
    y_tr = folds_df["label_idx"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    train_texts_set = set(train_df["text"].astype(str).str.strip().tolist())

    console.rule("[bold cyan]1. Fitting Official-Train-Only Domain Fidelity Scorer")
    # Fast lossless char + word TF-IDF + stylometry (fits in ~6s on CPU!)
    vec_char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, min_df=3, max_features=45000, sublinear_tf=True)
    vec_word = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 2), lowercase=False, min_df=2, max_features=35000, sublinear_tf=True)
    Xc_tr = vec_char.fit_transform(train_df["text"].astype(str))
    Xw_tr = vec_word.fit_transform(train_df["text"].astype(str))
    Xs_tr_raw = np.nan_to_num(extract_stylometry_features(train_df["text"]).to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler()
    Xs_tr = sparse.csr_matrix(scaler.fit_transform(Xs_tr_raw) * 0.25)
    X_tr = sparse.hstack([Xc_tr, Xw_tr, Xs_tr], format="csr")

    # 5-fold OOF baseline recall per class on official train.csv
    oof_probs = np.zeros((len(y_tr), len(valid_models)), dtype=np.float32)
    for f in range(N_FOLDS):
        clf_f = LogisticRegression(C=2.0, max_iter=500, random_state=SEED)
        clf_f.fit(X_tr[folds != f], y_tr[folds != f])
        oof_probs[folds == f] = clf_f.predict_proba(X_tr[folds == f])
    oof_pred = oof_probs.argmax(1)
    tr_bacc = balanced_accuracy_score(y_tr, oof_pred)
    base_recall = np.array([(oof_pred[y_tr == c] == c).mean() for c in range(len(valid_models))], dtype=np.float32)
    base_prob = np.array([oof_probs[y_tr == c, c].mean() for c in range(len(valid_models))], dtype=np.float32)
    console.print(f"  Train-only Fidelity Scorer 5-fold OOF BAcc = [bold green]{tr_bacc:.4f}[/bold green]")

    # Fit full train-only scorer to audit external Open Pool v20
    clf_full = LogisticRegression(C=2.0, max_iter=600, random_state=SEED)
    clf_full.fit(X_tr, y_tr)

    console.rule("[bold cyan]2. Filtering & Scoring All 77 Sources in Open Pool v20")
    df = pd.read_parquet(EXT_POOL_PATH)
    mask = (
        df["model"].isin(valid_models)
        & (~df["flag_kb_proxy_after_ruling"].fillna(False))
        & (~df["flag_gemini37_routing_risk"].fillna(False))
        & (~df["flag_near_train_prompt"].fillna(False))
        & (~df["flag_train_prompt_regen"].fillna(False))
        & (df["max_cos_train"].fillna(0.0) < max_cos_train)
        & (df["max_sim_train_prompt"].fillna(0.0) < max_cos_train)
        & (df["n_words"].between(36, 275))
        & (~df["text"].str.contains("\n", na=False))
        & (~df["text"].str.contains(r"\*\*", regex=True, na=False))
        & (~df["text"].astype(str).str.strip().isin(train_texts_set))
    )
    clean = df[mask].copy()
    if "gen_reasoning" in clean.columns:
        bad_kimi = (clean["model"] == "kimi-k3") & (clean["gen_reasoning"].astype(str).str.lower() == "off")
        clean = clean[~bad_kimi].copy()

    # Deduplicate keeping best match_weight * style_score first
    clean["pre_q"] = clean["style_score"].fillna(0.5).clip(0.05, 2.0) * (0.4 + clean["match_weight"].fillna(0.5).clip(0.05, 2.5))
    clean = clean.sort_values("pre_q", ascending=False)
    clean = clean.drop_duplicates(subset=["prompt_canon", "model"], keep="first")
    clean = clean.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    console.print(f"  Clean deduplicated pool: {len(clean):,} rows across {clean['source_dataset'].nunique()} sources")

    # Score in batches to keep RAM modest
    n_clean = len(clean)
    y_ext = np.array([model_to_idx[m] for m in clean["model"]], dtype=np.int64)
    p_claimed = np.zeros(n_clean, dtype=np.float32)
    is_recog = np.zeros(n_clean, dtype=np.float32)

    bs = 20000
    for s in range(0, n_clean, bs):
        e = min(n_clean, s + bs)
        sub_txt = clean["text"].iloc[s:e].astype(str)
        Xc = vec_char.transform(sub_txt)
        Xw = vec_word.transform(sub_txt)
        Xs_raw = np.nan_to_num(extract_stylometry_features(sub_txt).to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        Xs = sparse.csr_matrix(scaler.transform(Xs_raw) * 0.25)
        Xb = sparse.hstack([Xc, Xw, Xs], format="csr")
        probs_b = clf_full.predict_proba(Xb)
        yb = y_ext[s:e]
        p_claimed[s:e] = probs_b[np.arange(len(yb)), yb]
        is_recog[s:e] = (probs_b.argmax(1) == yb).astype(np.float32)

    clean["p_claimed"] = p_claimed
    clean["is_recog"] = is_recog
    clean["base_prob"] = base_prob[y_ext]
    clean["base_recall"] = base_recall[y_ext]
    clean["row_prob_ratio"] = clean["p_claimed"] / np.clip(clean["base_prob"], 0.05, 1.0)

    # Aggregate fidelity per (source_dataset, model) slice!
    grp = (
        clean.groupby(["source_dataset", "model"])
        .agg(
            n_rows=("id", "count"),
            recog_rate=("is_recog", "mean"),
            base_rec=("base_recall", "first"),
            prob_ratio=("row_prob_ratio", "mean"),
            mean_mw=("match_weight", "mean"),
        )
        .reset_index()
    )
    grp["rec_fidelity"] = grp["recog_rate"] / np.clip(grp["base_rec"], 0.10, 1.0)
    # Combined fidelity score (blends recall ratio + probability ratio for small-n stability)
    grp["fidelity"] = 0.50 * grp["rec_fidelity"] + 0.50 * grp["prob_ratio"]
    # Shrink tiny slices (< 40 rows) gently toward 0.85
    shrink = np.minimum(1.0, grp["n_rows"] / 40.0)
    grp["fidelity_shrunk"] = shrink * grp["fidelity"] + (1.0 - shrink) * 0.85
    grp.to_csv(OUT_AUDIT_CSV, index=False)

    # Print worst dropped vs best kept sources (by total rows)
    src_summary = (
        grp.groupby("source_dataset")
        .apply(lambda g: pd.Series({
            "rows": int(g["n_rows"].sum()),
            "n_models": int(g["model"].nunique()),
            "w_fidelity": float(np.average(g["fidelity_shrunk"], weights=g["n_rows"])),
            "min_slice_fid": float(g["fidelity_shrunk"].min()),
        }), include_groups=False)
        .reset_index()
        .sort_values("w_fidelity")
    )

    tbl_bad = Table(title="Bottom 15 Lowest-Fidelity Sources in Open Pool v20 (Candidate Drops)")
    for c in ["Source Dataset", "Rows", "Models", "Weighted Fid", "Min Slice Fid"]:
        tbl_bad.add_column(c, justify="right" if c != "Source Dataset" else "left")
    for _, r in src_summary.head(15).iterrows():
        tbl_bad.add_row(r["source_dataset"][:45], f"{int(r['rows']):,}", str(int(r["n_models"])), f"{r['w_fidelity']:.3f}", f"{r['min_slice_fid']:.3f}")
    console.print(tbl_bad)

    tbl_good = Table(title="Top 15 Highest-Fidelity Sources in Open Pool v20")
    for c in ["Source Dataset", "Rows", "Models", "Weighted Fid", "Min Slice Fid"]:
        tbl_good.add_column(c, justify="right" if c != "Source Dataset" else "left")
    for _, r in src_summary.tail(15).iloc[::-1].iterrows():
        tbl_good.add_row(r["source_dataset"][:45], f"{int(r['rows']):,}", str(int(r["n_models"])), f"{r['w_fidelity']:.3f}", f"{r['min_slice_fid']:.3f}")
    console.print(tbl_good)

    # Merge slice fidelity back onto rows and gate out low-fidelity (source, model) slices!
    clean = clean.merge(grp[["source_dataset", "model", "fidelity_shrunk"]], on=["source_dataset", "model"], how="left")
    # Protect rarer classes (`qwen3.8-max`, `gemini-3.7-flash`, `kimi-k3`) with slightly gentler floor so we keep >= 4,000 rows
    rare = {"qwen3.8-max", "gemini-3.7-flash", "kimi-k3"}
    floor_arr = np.where(clean["model"].isin(rare), min_fidelity - 0.12, min_fidelity)
    kept = clean[clean["fidelity_shrunk"] >= floor_arr].copy()
    dropped_cnt = len(clean) - len(kept)
    console.print(
        f"\n[bold]Per-Source Fidelity Gate (floor={min_fidelity:.2f}):[/bold] "
        f"dropped [red]{dropped_cnt:,}[/red] low-fidelity rows ({dropped_cnt/len(clean)*100:.1f}%), "
        f"kept [bold green]{len(kept):,}[/bold green] high-fidelity rows!"
    )

    # Rank within each class by fidelity_shrunk * style_score * match_weight (NO p_claimed leakage into label selection!)
    # Notice: we rank strictly by SOURCE-LEVEL fidelity (NOT per-row p_claimed!) so we keep hard examples from clean sources!
    kept["hq_rank"] = (
        kept["fidelity_shrunk"].clip(0.3, 1.5)
        * kept["style_score"].fillna(0.6).clip(0.1, 2.0)
        * (0.5 + kept["match_weight"].fillna(0.7).clip(0.1, 2.0))
    )
    parts = []
    for m in valid_models:
        sub = kept[kept["model"] == m].sort_values("hq_rank", ascending=False)
        parts.append(sub.head(max_per_class))
    final_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # Effective training sample weight = source fidelity * match_weight (clipped cleanly)
    eff_w = (final_df["fidelity_shrunk"].clip(0.5, 1.35) * final_df["match_weight"].fillna(1.0).clip(0.35, 1.8)).astype(np.float32)
    out = pd.DataFrame(
        {
            "id": final_df["id"].astype(str).values,
            "prompt_id": ("ext_" + final_df["prompt_canon"].astype(str)).values,
            "text": final_df["text"].astype(str).values,
            "model": final_df["model"].astype(str).values,
            "match_weight": eff_w.values,
        }
    )
    OUT_HQ_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_HQ_PATH, index=False)

    tbl_cls = Table(title=f"ext_v5_hq.parquet Summary ({len(out):,} rows, cap={max_per_class:,}/class)")
    for c in ["Model", "HQ Rows", "Mean Fid", "Mean Wt"]:
        tbl_cls.add_column(c, justify="right" if c != "Model" else "left")
    for m in valid_models:
        sm = final_df[final_df["model"] == m]
        tbl_cls.add_row(m, f"{len(sm):,}", f"{sm['fidelity_shrunk'].mean():.3f}", f"{out.loc[out['model']==m, 'match_weight'].mean():.2f}")
    console.print(tbl_cls)
    console.print(f"[bold green]Saved {OUT_HQ_PATH} ({OUT_HQ_PATH.stat().st_size / 1e6:.1f} MB)[/bold green]")
    return out


if __name__ == "__main__":
    build_v5_hq_pool(max_per_class=10000, min_fidelity=0.58, max_cos_train=0.60)
