"""
matrix.py

Month 3, Objective 1 (Section 3.1.2, 3.1.3 of the proposal).

Builds the empirical transition matrix P from simulated transaction logs,
then computes the spectral gap (1 - lambda_2) and an associated mixing
time bound -- the quantitative answer to Research Question 1.

State encoding: each (cash, float) pair is mapped to a single integer
index via index = cash * (F_MAX + 1) + float, so the 441 states become
rows/columns 0..440 of P. This matches the |S| = 441 = 21 x 21 count
from Section 3.1.1.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from state import C_MAX, F_MAX

N_STATES = (C_MAX + 1) * (F_MAX + 1)  # 441


def state_to_index(cash: int, float_: int) -> int:
    """Map a (cash, float) pair to a row/column index in [0, N_STATES)."""
    return cash * (F_MAX + 1) + float_


def index_to_state(index: int) -> tuple[int, int]:
    """Inverse of state_to_index — mostly useful for interpreting results."""
    cash = index // (F_MAX + 1)
    float_ = index % (F_MAX + 1)
    return cash, float_


def build_transition_matrix(logs_dir: Path, max_agents: int | None = None) -> np.ndarray:
    """
    Build the empirical, row-stochastic transition matrix P (N_STATES x N_STATES)
    by counting observed (state_t -> state_t+1) transitions across all agent
    logs in logs_dir, then normalizing each row to sum to 1.

    Uses a vectorized bincount over flattened (from_idx, to_idx) pairs rather
    than incrementing a sparse matrix one transition at a time -- this is
    substantially faster across ~4 million total transitions (10,000 agents
    x ~380 events each).

    Rows that never appear in the data (an agent never visited that state)
    are left as all-zero rows in the raw count matrix; these are converted
    to a self-loop (P[i][i] = 1) so P remains a valid stochastic matrix for
    eigenvalue computation -- this is noted explicitly, since it's a modeling
    choice (an unvisited state has no observed behavior to estimate from).
    """
    counts = np.zeros(N_STATES * N_STATES, dtype=np.int64)

    agent_files = sorted(logs_dir.glob("agent_*.csv"))
    if max_agents is not None:
        agent_files = agent_files[:max_agents]
    if not agent_files:
        raise FileNotFoundError(
            f"No agent_*.csv files found in {logs_dir}. Run simulator.py first."
        )

    for f in agent_files:
        df = pd.read_csv(f, usecols=["cash", "float"])
        cash = df["cash"].to_numpy()
        float_ = df["float"].to_numpy()
        idx = cash * (F_MAX + 1) + float_

        from_idx = idx[:-1]
        to_idx = idx[1:]
        flat_idx = from_idx * N_STATES + to_idx
        counts += np.bincount(flat_idx, minlength=N_STATES * N_STATES)

    counts = counts.reshape(N_STATES, N_STATES).astype(np.float64)
    row_sums = counts.sum(axis=1)

    P = np.zeros_like(counts)
    unvisited_states = 0
    for i in range(N_STATES):
        if row_sums[i] == 0:
            P[i, i] = 1.0  # self-loop for states never observed
            unvisited_states += 1
        else:
            P[i, :] = counts[i, :] / row_sums[i]

    if unvisited_states > 0:
        print(f"Note: {unvisited_states}/{N_STATES} states were never visited "
              f"in the data and were given a self-loop (P[i,i]=1).")

    return P


def get_reachable_diagonal_states(initial_cash: int, initial_float: int) -> list[tuple[int, int]]:
    """
    Return the states reachable from a given starting (cash, float), given
    that withdrawal/deposit transactions conserve cash + float (see module
    docstring note in matrix.py's analysis below). This is the single
    diagonal c + f = initial_cash + initial_float, clipped to the valid
    state space [0, C_MAX] x [0, F_MAX].
    """
    total = initial_cash + initial_float
    states = []
    for c in range(max(0, total - F_MAX), min(C_MAX, total) + 1):
        f = total - c
        if 0 <= f <= F_MAX:
            states.append((c, f))
    return states


def build_diagonal_transition_matrix(logs_dir: Path, initial_cash: int, initial_float: int,
                                       max_agents: int | None = None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """
    Build the empirical transition matrix restricted to the single diagonal
    of states reachable from (initial_cash, initial_float).

    IMPORTANT FINDING: withdrawal (c,f)->(c-w,f+w) and deposit (c,f)->(c+d,f-d)
    both conserve c+f exactly. This means a chain started at one (cash,float)
    pair can only ever visit the 21 states on that single diagonal, out of the
    theoretical 441 -- the full 441-state chain is reducible into up to 41
    non-communicating diagonals under these transaction rules alone. This
    function restricts the spectral analysis to the one diagonal actually
    populated by the data, which gives a meaningful (non-degenerate) result.
    See discussion in project notes: rebalancing actions (Month 4 DQN) are
    what would let an agent cross between diagonals; ordinary transaction-
    serving does not.
    """
    diagonal_states = get_reachable_diagonal_states(initial_cash, initial_float)
    n = len(diagonal_states)
    state_index = {s: i for i, s in enumerate(diagonal_states)}

    counts = np.zeros((n, n), dtype=np.float64)

    agent_files = sorted(logs_dir.glob("agent_*.csv"))
    if max_agents is not None:
        agent_files = agent_files[:max_agents]
    if not agent_files:
        raise FileNotFoundError(
            f"No agent_*.csv files found in {logs_dir}. Run simulator.py first."
        )

    skipped_off_diagonal = 0
    for f in agent_files:
        df = pd.read_csv(f, usecols=["cash", "float"])
        cash = df["cash"].to_numpy()
        float_ = df["float"].to_numpy()

        for t in range(len(cash) - 1):
            s_from = (int(cash[t]), int(float_[t]))
            s_to = (int(cash[t + 1]), int(float_[t + 1]))
            if s_from in state_index and s_to in state_index:
                counts[state_index[s_from], state_index[s_to]] += 1
            else:
                skipped_off_diagonal += 1

    if skipped_off_diagonal > 0:
        print(f"Note: {skipped_off_diagonal} transitions were off this diagonal "
              f"(unexpected given current conservation property) and were skipped.")

    row_sums = counts.sum(axis=1, keepdims=True)
    unvisited = 0
    P = np.zeros_like(counts)
    for i in range(n):
        if row_sums[i, 0] == 0:
            P[i, i] = 1.0
            unvisited += 1
        else:
            P[i, :] = counts[i, :] / row_sums[i, 0]

    if unvisited > 0:
        print(f"Note: {unvisited}/{n} diagonal states never visited, given self-loop.")

    return P, diagonal_states


def compute_spectral_gap(P: np.ndarray) -> dict:
    """
    Compute the spectral gap (1 - lambda_2) and an associated mixing time
    bound, per Section 3.1.3.

    lambda_1 = 1 always holds for a row-stochastic matrix (Perron-Frobenius).
    lambda_2 is the eigenvalue with second-largest magnitude; a small gap
    (lambda_2 close to 1) indicates slow mixing -- i.e. an agent's state
    distribution takes a long time to "forget" a shock and return to its
    long-run behavior. This is the quantitative answer to Research Question 1.

    Uses dense np.linalg.eigvals -- fine at N_STATES=441 (441x441 dense
    eigendecomposition is fast, well under a second).
    """
    eigenvalues = np.linalg.eigvals(P)
    eigenvalues = sorted(eigenvalues, key=lambda x: -abs(x))

    lambda_1 = eigenvalues[0].real
    lambda_2 = eigenvalues[1]
    lambda_2_magnitude = abs(lambda_2)

    spectral_gap = 1 - lambda_2_magnitude

    eps = 0.01
    mixing_time_bound = (np.log(1 / eps) / spectral_gap) if spectral_gap > 1e-10 else float("inf")

    return {
        "lambda_1": round(float(lambda_1), 6),
        "lambda_2_real": round(float(lambda_2.real), 6),
        "lambda_2_imag": round(float(lambda_2.imag), 6),
        "lambda_2_magnitude": round(float(lambda_2_magnitude), 6),
        "spectral_gap": round(float(spectral_gap), 6),
        "mixing_time_bound_eps_0.01": round(float(mixing_time_bound), 2)
            if mixing_time_bound != float("inf") else None,
    }


def save_matrix(P: np.ndarray, output_path: Path) -> None:
    """Save P as a dense .npz file for the API to load later."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, P=P)


if __name__ == "__main__":
    backend_root = Path(__file__).resolve().parent.parent
    logs_dir = backend_root / "outputs" / "transaction_logs"
    matrices_dir = backend_root / "outputs" / "matrices"

    print("=" * 70)
    print("PART 1: Full 441-state matrix (documents the reducibility finding)")
    print("=" * 70)
    P_full = build_transition_matrix(logs_dir)
    nonzero = int(np.count_nonzero(P_full))
    print(f"P shape: {P_full.shape}, nonzero entries: {nonzero}")
    full_results = compute_spectral_gap(P_full)
    for k, v in full_results.items():
        print(f"  {k}: {v}")
    print("  (spectral_gap ~ 0 is EXPECTED here: withdrawal/deposit transactions")
    print("   conserve cash+float, so the full chain is reducible into up to 41")
    print("   non-communicating diagonals. See PART 2 for the meaningful analysis.)")

    print()
    print("=" * 70)
    print("PART 2: Diagonal-restricted matrix (the meaningful spectral analysis)")
    print("=" * 70)
    from simulator import INITIAL_CASH, INITIAL_FLOAT
    P_diag, diagonal_states = build_diagonal_transition_matrix(
        logs_dir, INITIAL_CASH, INITIAL_FLOAT
    )
    print(f"Reachable diagonal (c+f={INITIAL_CASH + INITIAL_FLOAT}): {len(diagonal_states)} states")
    print(f"P_diag shape: {P_diag.shape}")
    diag_results = compute_spectral_gap(P_diag)
    for k, v in diag_results.items():
        print(f"  {k}: {v}")

    print("\nSaving matrices ...")
    save_matrix(P_full, matrices_dir / "transition_matrix_full.npz")
    np.savez_compressed(
        matrices_dir / "transition_matrix_diagonal.npz",
        P=P_diag,
        states=np.array(diagonal_states),
    )
    print(f"Saved to {matrices_dir}/")