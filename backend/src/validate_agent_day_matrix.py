from pathlib import Path

import numpy as np

from simulator import DAYS_PER_RUN
from svd_analysis import build_agent_day_matrix


def validate_agent_day_matrix(X: np.ndarray, agent_ids: list[int]) -> None:
    print("=" * 70)
    print("AGENT-DAY MATRIX VALIDATION")
    print("=" * 70)
    print(f"X shape: {X.shape}  (expected: [n_agents, {DAYS_PER_RUN}])")
    print(f"\nFirst 5 agents x first 5 days:\n{X[:5, :5]}")

    assert not np.isnan(X).any(), "X contains NaN values -- missing-day handling likely broken"
    assert X.min() >= 0, "X contains negative cash values -- invalid"

    print(f"\nNo NaNs: OK")
    print(f"Value range: [{X.min():.1f}, {X.max():.1f}] (state space bound: [0, 20])")
    print(f"\nRow 0 (agent {agent_ids[0]}) full 30-day trajectory:\n{X[0]}")


if __name__ == "__main__":
    backend_root = Path(__file__).resolve().parent.parent
    logs_dir = backend_root / "outputs" / "transaction_logs"

    X, agent_ids = build_agent_day_matrix(logs_dir)
    validate_agent_day_matrix(X, agent_ids)