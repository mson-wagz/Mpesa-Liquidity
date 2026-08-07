from pathlib import Path

import numpy as np

from simulator import generate_agent_profile
from svd_analysis import build_agent_day_matrix, compute_svd, get_archetypes


def validate_archetypes(archetype_result: dict, agent_ids: list[int]) -> None:
    print("=" * 70)
    print("ARCHETYPE / CLUSTER VALIDATION")
    print("=" * 70)
    centroids = archetype_result["centroids"]
    labels = archetype_result["labels"]

    print("Cluster Centroids (in top-k component space):")
    print(centroids)
    print(f"\nCluster sizes: {archetype_result['cluster_sizes']}")

    print("\nCluster interpretation (mean underlying agent parameters per cluster):")
    for cluster in sorted(set(labels)):
        mask = labels == cluster
        cluster_agent_ids = np.array(agent_ids)[mask]
        profiles = [generate_agent_profile(int(aid), int(aid)) for aid in cluster_agent_ids]
        mean_p = np.mean([p["p_withdrawal"] for p in profiles])
        mean_size = np.mean([p["mean_txn_size_units"] for p in profiles])
        mean_freq = np.mean([p["txns_per_day"] for p in profiles])
        print(f"  Cluster {cluster} (n={mask.sum()}): "
              f"mean p_withdrawal={mean_p:.3f}, mean size={mean_size:.2f}, mean freq={mean_freq:.2f}")


if __name__ == "__main__":
    backend_root = Path(__file__).resolve().parent.parent
    logs_dir = backend_root / "outputs" / "transaction_logs"

    X, agent_ids = build_agent_day_matrix(logs_dir)
    svd_result = compute_svd(X)
    archetype_result = get_archetypes(svd_result, k=3)
    validate_archetypes(archetype_result, agent_ids)