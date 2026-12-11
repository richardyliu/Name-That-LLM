"""Step 2 (Track 2A): Unsupervised Prompt Recovery (Clustering) Engine.

Recovers hidden `prompt_id` clusters from unlabeled passages using a hybrid of:
1. Dense semantic embeddings (SentenceTransformers on MPS/CUDA/CPU)
2. Lexical TF-IDF entity/word similarity (ultra-high precision on proper nouns, technical terms, numbers)

Key Grandmaster design principle:
FALSE MERGES (merging two distinct prompts into one cluster) are far more destructive than
mild over-splitting, because downstream mutual-exclusion (Hungarian/Sinkhorn) enforces <=1 per model
within each cluster. Therefore we build size-constrained average/complete-linkage clustering with
strict max_cluster_size <= 18 and an explicit per-cluster purity/confidence score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.table import Table
from scipy.cluster.hierarchy import linkage
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.config import OUTPUTS_DIR, PROCESSED_DATA_DIR, find_data_file
from src.validation import FOLDS_PATH, TestSetSimulator

console = Console()


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_lexical_similarity(texts: list[str] | pd.Series) -> np.ndarray:
    """Compute L2-normalized word/bigram TF-IDF cosine similarity focusing on topic/content words."""
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.25,  # drop generic words that appear across many prompts
        token_pattern=r"(?u)\b[a-zA-Z0-9]{3,}\b",
        dtype=np.float32,
    )
    X = vec.fit_transform(texts)
    sim = (X @ X.T).toarray().astype(np.float32)
    np.fill_diagonal(sim, 1.0)
    return sim


def compute_dense_embeddings(
    texts: list[str] | pd.Series,
    model_name: str = "BAAI/bge-base-en-v1.5",
    cache_path=None,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute L2-normalized dense semantic embeddings with disk caching."""
    if cache_path is not None and cache_path.exists():
        emb = np.load(cache_path)
        if len(emb) == len(texts):
            return emb

    from sentence_transformers import SentenceTransformer

    device = get_device()
    console.print(f"Encoding {len(texts)} passages with [cyan]{model_name}[/cyan] on [green]{device}[/green]...")
    model = SentenceTransformer(model_name, device=device)
    emb = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, emb)
    return emb


def compute_hybrid_similarity(
    texts: list[str] | pd.Series,
    dense_emb: np.ndarray | None = None,
    dense_weight: float = 0.70,
    lexical_weight: float = 0.30,
) -> np.ndarray:
    """Fuse dense semantic cosine similarity with lexical content-word TF-IDF cosine similarity."""
    sim_lex = compute_lexical_similarity(texts)
    if dense_emb is None:
        return sim_lex
    sim_dense = (dense_emb @ dense_emb.T).astype(np.float32)
    np.clip(sim_dense, -1.0, 1.0, out=sim_dense)
    sim = dense_weight * sim_dense + lexical_weight * sim_lex
    np.fill_diagonal(sim, 1.0)
    return sim


def size_constrained_agglomerative(
    sim_matrix: np.ndarray,
    sim_threshold: float = 0.42,
    max_cluster_size: int = 18,
    linkage_mode: str = "average",
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy size-constrained agglomerative clustering on a similarity matrix.

    Guarantees:
    - Every cluster has size <= max_cluster_size (crucial: <=18 models per prompt).
    - Two clusters are merged ONLY if their inter-cluster similarity >= sim_threshold
      AND merged size <= max_cluster_size.
    - Returns (cluster_ids, sample_confidence) where sample_confidence is each item's
      mean similarity to its cluster peers (0.0 for singletons).
    """
    n = sim_matrix.shape[0]
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    if n == 1:
        return np.array([0], dtype=np.int64), np.array([0.0], dtype=np.float32)

    # Candidate edges above threshold, sorted descending by similarity
    tri_i, tri_j = np.triu_indices(n, k=1)
    edge_sims = sim_matrix[tri_i, tri_j]
    valid = edge_sims >= sim_threshold
    tri_i, tri_j, edge_sims = tri_i[valid], tri_j[valid], edge_sims[valid]
    order = np.argsort(-edge_sims)

    # Union-Find with explicit member lists so we can verify exact average/complete linkage
    parent = np.arange(n, dtype=np.int64)
    members: dict[int, list[int]] = {i: [i] for i in range(n)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idx in order:
        u = int(tri_i[idx])
        v = int(tri_j[idx])
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        mu, mv = members[ru], members[rv]
        if len(mu) + len(mv) > max_cluster_size:
            continue

        # Check true inter-cluster linkage similarity (prevents chaining / false merges!)
        sub_sim = sim_matrix[np.ix_(mu, mv)]
        if linkage_mode == "complete":
            link_sim = float(sub_sim.min())
        else:
            link_sim = float(sub_sim.mean())

        if link_sim < sim_threshold:
            continue

        # Merge smaller into larger
        if len(mu) < len(mv):
            ru, rv = rv, ru
            mu, mv = mv, mu
        parent[rv] = ru
        mu.extend(mv)
        del members[rv]

    # Re-index cluster ids densely 0..K-1 and compute per-sample cluster cohesion confidence
    cluster_ids = np.empty(n, dtype=np.int64)
    confidences = np.zeros(n, dtype=np.float32)
    for new_cid, (_, mlist) in enumerate(members.items()):
        arr = np.array(mlist, dtype=np.int64)
        cluster_ids[arr] = new_cid
        if len(arr) > 1:
            sub = sim_matrix[np.ix_(arr, arr)]
            # Mean similarity of each item to all other items in the cluster
            confidences[arr] = (sub.sum(axis=1) - 1.0) / (len(arr) - 1)
        else:
            confidences[arr] = 0.0

    return cluster_ids, confidences


@dataclass
class ClusteringMetrics:
    ari: float
    nmi: float
    pairwise_precision: float
    pairwise_recall: float
    pairwise_f1: float
    n_true_prompts: int
    n_pred_clusters: int
    pure_cluster_frac: float
    false_merge_cluster_cnt: int
    mean_cluster_size: float
    max_cluster_size: int


def evaluate_clustering(true_prompts: np.ndarray, pred_clusters: np.ndarray) -> ClusteringMetrics:
    """Compute exact prompt-recovery metrics, emphasizing false-merge rate (pairwise precision)."""
    ari = float(adjusted_rand_score(true_prompts, pred_clusters))
    nmi = float(normalized_mutual_info_score(true_prompts, pred_clusters))

    # Pairwise precision & recall computed efficiently via contingency table
    df_c = pd.DataFrame({"t": true_prompts, "p": pred_clusters})
    ct = df_c.groupby(["t", "p"]).size().to_numpy(dtype=np.int64)
    tp_pairs = int(np.sum(ct * (ct - 1) // 2))

    p_sizes = df_c.groupby("p").size().to_numpy(dtype=np.int64)
    t_sizes = df_c.groupby("t").size().to_numpy(dtype=np.int64)
    pred_pairs = int(np.sum(p_sizes * (p_sizes - 1) // 2))
    true_pairs = int(np.sum(t_sizes * (t_sizes - 1) // 2))

    prec = tp_pairs / max(pred_pairs, 1)
    rec = tp_pairs / max(true_pairs, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    # Pure cluster rate: fraction of predicted clusters containing only 1 true prompt_id
    prompts_per_pred = df_c.groupby("p")["t"].nunique()
    pure_frac = float((prompts_per_pred == 1).mean())
    false_merge_cnt = int((prompts_per_pred > 1).sum())

    return ClusteringMetrics(
        ari=ari,
        nmi=nmi,
        pairwise_precision=float(prec),
        pairwise_recall=float(rec),
        pairwise_f1=float(f1),
        n_true_prompts=int(len(t_sizes)),
        n_pred_clusters=int(len(p_sizes)),
        pure_cluster_frac=pure_frac,
        false_merge_cluster_cnt=false_merge_cnt,
        mean_cluster_size=float(p_sizes.mean()),
        max_cluster_size=int(p_sizes.max()),
    )


def benchmark_clustering() -> dict:
    """Benchmark Lexical vs Dense vs Hybrid clustering on full 2,699 OOF & simulated test sets."""
    train_df = pd.read_csv(find_data_file("train"))
    folds_df = pd.read_parquet(FOLDS_PATH)
    true_prompts = folds_df["prompt_id"].to_numpy()
    texts = train_df["text"].tolist()

    console.rule("[bold cyan]Step 2 Track 2A: Unsupervised Prompt Clustering Benchmark")
    emb_cache = PROCESSED_DATA_DIR / "train_bge_base_emb.npy"
    dense_emb = compute_dense_embeddings(texts, model_name="BAAI/bge-base-en-v1.5", cache_path=emb_cache)

    sim_lex = compute_lexical_similarity(texts)
    sim_dense = (dense_emb @ dense_emb.T).astype(np.float32)
    np.fill_diagonal(sim_dense, 1.0)
    sim_hybrid = 0.70 * sim_dense + 0.30 * sim_lex
    np.fill_diagonal(sim_hybrid, 1.0)

    tbl = Table(title="Full 2,699-Row (150 Hidden Prompts) Unsupervised Prompt Recovery")
    for col in [
        "Method", "Threshold", "ARI", "Pair Prec", "Pair Rec", "Pair F1",
        "Pred K", "Pure %", "False Merges", "Mean Sz",
    ]:
        tbl.add_column(col, justify="right" if col != "Method" else "left")

    best_cfg = None
    best_score = -1.0

    configs = [
        ("Lexical TF-IDF (avg)", sim_lex, "average", [0.12, 0.16, 0.20]),
        ("Dense BGE-base (avg)", sim_dense, "average", [0.68, 0.72, 0.76]),
        ("Hybrid 0.7D+0.3L (avg)", sim_hybrid, "average", [0.50, 0.54, 0.58, 0.62]),
        ("Hybrid 0.7D+0.3L (comp)", sim_hybrid, "complete", [0.46, 0.50, 0.54]),
    ]

    for name, smat, mode, thresholds in configs:
        for thr in thresholds:
            cids, _ = size_constrained_agglomerative(
                smat, sim_threshold=thr, max_cluster_size=18, linkage_mode=mode
            )
            m = evaluate_clustering(true_prompts, cids)
            tbl.add_row(
                name,
                f"{thr:.2f}",
                f"{m.ari:.4f}",
                f"{m.pairwise_precision:.4f}",
                f"{m.pairwise_recall:.4f}",
                f"{m.pairwise_f1:.4f}",
                str(m.n_pred_clusters),
                f"{m.pure_cluster_frac*100:.1f}%",
                str(m.false_merge_cluster_cnt),
                f"{m.mean_cluster_size:.1f}",
            )
            # Prioritize ultra-high precision (>=0.995) with maximum F1/ARI
            score = m.ari - max(0.0, 0.995 - m.pairwise_precision) * 5.0
            if score > best_score:
                best_score = score
                best_cfg = (name, mode, thr, m, cids)

    console.print(tbl)

    # Save best recovered full-OOF clusters (strictly unsupervised!)
    name, mode, thr, m, best_cids = best_cfg
    console.print(
        f"[bold green]Best Unsupervised Clustering:[/bold green] {name} @ thr={thr:.2f} | "
        f"ARI={m.ari:.4f} | PairPrec={m.pairwise_precision:.4f} | PairRec={m.pairwise_recall:.4f} | "
        f"Pure={m.pure_cluster_frac*100:.1f}% (False merges: {m.false_merge_cluster_cnt})"
    )

    # Also test robustness across 20 unbalanced/incomplete-cluster scenarios on Fold 0
    sim = TestSetSimulator(folds_df, n_scenarios=20)
    scenarios = sim.generate_scenarios(fold=0)
    sc_aris, sc_precs, sc_recs, sc_fms = [], [], [], []
    for sc in scenarios:
        idx = sc["indices"]
        sub_texts = [texts[i] for i in idx]
        sub_emb = dense_emb[idx]
        sub_sim = compute_hybrid_similarity(sub_texts, sub_emb, dense_weight=0.70, lexical_weight=0.30)
        cids, _ = size_constrained_agglomerative(
            sub_sim, sim_threshold=thr, max_cluster_size=18, linkage_mode=mode
        )
        sm = evaluate_clustering(true_prompts[idx], cids)
        sc_aris.append(sm.ari)
        sc_precs.append(sm.pairwise_precision)
        sc_recs.append(sm.pairwise_recall)
        sc_fms.append(sm.false_merge_cluster_cnt)

    console.print(
        f"[cyan]Unbalanced Partial-Cluster Test Simulator (20 scenarios):[/cyan] "
        f"ARI={np.mean(sc_aris):.4f}±{np.std(sc_aris):.4f} | "
        f"PairPrec={np.mean(sc_precs):.4f} | PairRec={np.mean(sc_recs):.4f} | "
        f"Avg False Merges={np.mean(sc_fms):.2f}"
    )

    # Cache recovered clusters for downstream Track 2B post-processing tests
    np.save(PROCESSED_DATA_DIR / "oof_recovered_clusters.npy", best_cids)
    return {"best_name": name, "best_mode": mode, "best_thr": thr, "metrics": m}


if __name__ == "__main__":
    benchmark_clustering()
