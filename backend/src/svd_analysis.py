"""
svd_analysis.py

Month 3, Objective 2 (Section 3.1.6 of the proposal).

Builds the multi-agent matrix X in R^(n x T) -- one row per agent, one
column per day, entry = that agent's end-of-day cash level -- then applies
truncated SVD to find low-dimensional behavioral archetypes across agents.
This is the quantitative answer to Research Question 2.

Note on representation: since withdrawal/deposit transactions conserve
cash + float (see matrix.py's reducibility finding), cash alone fully
determines an agent's state here (float = (initial_cash + initial_float)
- cash). Using end-of-day cash as the single per-agent-per-day feature is
therefore not a simplification that loses information -- it's a complete
summary of the agent's state at that point in time, given the current model.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

from simulator import DAYS_PER_RUN, INITIAL_CASH


def build_agent_day_matrix(logs_dir: Path, days: int = DAYS_PER_RUN,
                             max_agents: int | None = None) -> tuple[np.ndarray, list[int]]:
    """
    Build X in R^(n x T): row i = agent i's end-of-day cash level for each
    of `days` days. If an agent has no transactions on a given day (0 events
    sampled that day), their cash level is carried forward unchanged from
    the previous day, since no transaction means no state change.

    Returns (X, agent_ids) where agent_ids[i] gives the agent_id for row i.
    """
    agent_files = sorted(
        logs_dir.glob("agent_*.csv"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    if max_agents is not None:
        agent_files = agent_files[:max_agents]
    if not agent_files:
        raise FileNotFoundError(
            f"No agent_*.csv files found in {logs_dir}. Run simulator.py first."
        )

    n = len(agent_files)
    X = np.full((n, days), float(INITIAL_CASH))
    agent_ids = []

    for row, f in enumerate(agent_files):
        agent_id = int(f.stem.split("_")[1])
        agent_ids.append(agent_id)

        df = pd.read_csv(f, usecols=["day", "cash"])
        last_by_day = df.groupby("day")["cash"].last()

        current_cash = float(INITIAL_CASH)
        for day in range(days):
            if day in last_by_day.index:
                current_cash = float(last_by_day.loc[day])
            X[row, day] = current_cash

    return X, agent_ids


def compute_svd(X: np.ndarray) -> dict:
    """
    Compute the full SVD of X and return components needed for a scree plot
    (singular value spectrum) and low-dimensional agent embeddings.
    """
    # X is mean-centered per column (per day) before SVD, so components
    # capture deviation in behavior across agents rather than being
    # dominated by the shared overall trend across all agents.
    column_means = X.mean(axis=0)
    X_centered = X - column_means

    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

    total_variance = np.sum(S ** 2)
    explained_variance_ratio = (S ** 2) / total_variance if total_variance > 0 else np.zeros_like(S)

    return {
        "U": U,
        "S": S,
        "Vt": Vt,
        "column_means": column_means,
        "explained_variance_ratio": explained_variance_ratio,
    }


def get_archetypes(svd_result: dict, k: int = 3, seed: int = 42) -> dict:
    """
    Project agents onto the top-k singular components and cluster them into
    k archetypes using k-means. Returns cluster assignments and centroids.
    """
    U = svd_result["U"]
    S = svd_result["S"]

    # Low-dimensional embedding: each agent's coordinates in the top-k
    # singular directions, scaled by singular value magnitude.
    embedding = U[:, :k] * S[:k]

    np.random.seed(seed)
    centroids, labels = kmeans2(embedding, k, minit="++", seed=seed)

    cluster_sizes = {int(c): int(np.sum(labels == c)) for c in range(k)}

    return {
        "embedding": embedding,
        "labels": labels,
        "centroids": centroids,
        "cluster_sizes": cluster_sizes,
    }


def save_results(svd_result: dict, archetype_result: dict, agent_ids: list[int],
                  output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        singular_values=svd_result["S"],
        explained_variance_ratio=svd_result["explained_variance_ratio"],
        embedding=archetype_result["embedding"],
        labels=archetype_result["labels"],
        centroids=archetype_result["centroids"],
        agent_ids=np.array(agent_ids),
    )


if __name__ == "__main__":
    backend_root = Path(__file__).resolve().parent.parent
    logs_dir = backend_root / "outputs" / "transaction_logs"
    output_path = backend_root / "outputs" / "matrices" / "svd_archetypes.npz"

    print(f"Building agent x day matrix from logs in {logs_dir} ...")
    X, agent_ids = build_agent_day_matrix(logs_dir)
    print(f"X shape: {X.shape} ({len(agent_ids)} agents x {X.shape[1]} days)")

    print("\nComputing SVD ...")
    svd_result = compute_svd(X)
    print("Top 10 singular values:", np.round(svd_result["S"][:10], 3))
    print("Explained variance ratio (top 10):",
          np.round(svd_result["explained_variance_ratio"][:10], 4))
    print(f"Top 3 components explain {svd_result['explained_variance_ratio'][:3].sum():.1%} of variance")

    K = 3
    print(f"\nClustering into {K} archetypes ...")
    archetype_result = get_archetypes(svd_result, k=K)
    print(f"Cluster sizes: {archetype_result['cluster_sizes']}")

    print("\nSaving results ...")
    save_results(svd_result, archetype_result, agent_ids, output_path)
    print(f"Saved to {output_path}")