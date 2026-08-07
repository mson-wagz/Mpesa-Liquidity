from pathlib import Path

import numpy as np

from svd_analysis import build_agent_day_matrix, compute_svd


def validate_svd_outputs(svd_result: dict) -> None:
    print("=" * 70)
    print("SVD OUTPUT VALIDATION")
    print("=" * 70)
    S = svd_result["S"]
    evr = svd_result["explained_variance_ratio"]

    print("Top 10 Singular Values:", np.round(S[:10], 3))
    print("Explained Variance Ratio (Top 10):", np.round(evr[:10], 4))
    print(f"Top 3 components explain {evr[:3].sum():.1%} of variance")

    ratio = S[0] / S[1] if S[1] > 0 else float("inf")
    print(f"\nRatio of singular value 1 to 2: {ratio:.2f}")
    if ratio > 1.5:
        print("-> Clear leading component: structure looks meaningful, not noise-driven.")
    else:
        print("-> WARNING: leading component is not clearly dominant -- check agent")
        print("   heterogeneity is actually active (see simulator.py, Section 3.2.1.5).")


if __name__ == "__main__":
    backend_root = Path(__file__).resolve().parent.parent
    logs_dir = backend_root / "outputs" / "transaction_logs"

    X, agent_ids = build_agent_day_matrix(logs_dir)
    svd_result = compute_svd(X)
    validate_svd_outputs(svd_result)