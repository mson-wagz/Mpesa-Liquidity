from pathlib import Path

import matplotlib.pyplot as plt

from svd_analysis import build_agent_day_matrix, compute_svd, get_archetypes


def visualize_archetypes(archetype_result: dict, output_path: Path) -> None:
    embedding = archetype_result["embedding"]
    labels = archetype_result["labels"]

    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="viridis", s=10)
    plt.title("Agent Archetypes (Top-2 Components)")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved to {output_path}")
    plt.show()


if __name__ == "__main__":
    backend_root = Path(__file__).resolve().parent.parent
    logs_dir = backend_root / "outputs" / "transaction_logs"
    fig_path = backend_root / "outputs" / "svd_archetypes_scatter.png"

    X, agent_ids = build_agent_day_matrix(logs_dir)
    svd_result = compute_svd(X)
    archetype_result = get_archetypes(svd_result, k=3)
    visualize_archetypes(archetype_result, fig_path)