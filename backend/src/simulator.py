"""
simulator.py

Discrete-event transactional simulator (Month 2 deliverable, Section 3.2.1).

Each simulated "day" consists of a number of transaction events. Each event
is a withdrawal (probability p) or deposit (probability 1-p), with a size
drawn from a calibrated distribution.

Agents are HETEROGENEOUS: each agent draws its own (p_withdrawal, mean
transaction size, transaction frequency) around the population-level CBK-
calibrated means, rather than every agent sharing identical parameters.
This is required for Month 3's SVD/archetype analysis to find real
behavioral structure rather than noise-driven clustering.

Calibration source: CBK "Mobile Payments" monthly statistics (Total Agent
Cash in Cash Out, Volume + Value), 12-month average ending May 2026.
  - Average transaction size: ~KSh 3,191
  - Average transactions/agent/day: ~12.7

NOTE: CBK's published series reports combined cash-in + cash-out volume/value;
it does NOT disaggregate withdrawals vs deposits, nor agent-to-agent
dispersion. The withdrawal probability mean/spread and heterogeneity ranges
below are therefore ASSUMPTIONS, not observed figures. State this explicitly
in your methodology write-up.
"""

import csv
import math
import random
from pathlib import Path

from state import AgentState, apply_withdrawal, apply_deposit, C_MAX, F_MAX, KSH_PER_UNIT

# --- Population-level calibrated parameters (from CBK data, see docstring above) ---
# These are POPULATION MEANS -- each individual agent's own parameters vary
# around these (see generate_agent_profile below), rather than every agent
# sharing one identical global value. Without this, SVD/archetype analysis
# in Month 3 finds no structure, since statistically identical agents produce
# only noise-driven clustering, not real behavioral segments.
P_WITHDRAWAL_MEAN = 0.5          # ASSUMPTION — not observed in CBK data, document this
MEAN_TXN_SIZE_KSH = 3_191        # from CBK 12-month average (Jun 2025-May 2026)
MEAN_TXN_SIZE_UNITS = max(1, MEAN_TXN_SIZE_KSH / KSH_PER_UNIT)
TXNS_PER_AGENT_PER_DAY_MEAN = 12.7   # from CBK: (monthly volume / active agents) / 30

# --- Agent-level heterogeneity spread (ASSUMPTIONS -- CBK's data is aggregate
# only and gives no agent-to-agent dispersion; these ranges are a modeling
# choice representing plausible variation, e.g. urban/high-footfall agents
# vs. rural/low-footfall agents. Document explicitly as assumptions.) ---
P_WITHDRAWAL_STD = 0.12           # spread around 0.5; clipped to [0.15, 0.85]
TXN_SIZE_SCALE_CV = 0.4           # per-agent multiplier on mean transaction size
FREQUENCY_SCALE_CV = 0.35         # per-agent multiplier on transaction frequency

# Log-normal shape parameter (coefficient of variation) for the *within-agent*
# transaction-size distribution. Real transaction-size data is right-skewed:
# many small transactions, a long tail of large ones. CV=1.0 is a standard,
# moderate-skew default used when the true dispersion isn't known from public
# data — this is still an ASSUMPTION (CBK's series gives only the mean, not
# distribution shape), but log-normal is a far more defensible functional
# form than a symmetric Gaussian.
TXN_SIZE_CV = 1.0

# Fixed simulation parameters (decide once, keep consistent — see PRD Section 5)
INITIAL_CASH = C_MAX // 2
INITIAL_FLOAT = F_MAX // 2
DAYS_PER_RUN = 30


def generate_agent_profile(agent_id: int, seed: int) -> dict:
    """
    Draw one agent's individual parameters, varying around the population-
    level CBK-calibrated means. Each agent keeps these fixed for their whole
    simulated run, representing a stable "type" of agent (e.g. a busier vs.
    quieter location) rather than parameters that drift day to day.
    """
    rng = random.Random(seed * 7919 + 1)  # distinct stream from the main sim rng

    p_withdrawal = rng.gauss(P_WITHDRAWAL_MEAN, P_WITHDRAWAL_STD)
    p_withdrawal = min(0.85, max(0.15, p_withdrawal))

    size_scale = max(0.2, rng.gauss(1.0, TXN_SIZE_SCALE_CV))
    freq_scale = max(0.2, rng.gauss(1.0, FREQUENCY_SCALE_CV))

    return {
        "agent_id": agent_id,
        "p_withdrawal": p_withdrawal,
        "mean_txn_size_units": MEAN_TXN_SIZE_UNITS * size_scale,
        "txns_per_day": TXNS_PER_AGENT_PER_DAY_MEAN * freq_scale,
    }


def sample_transaction_size(rng: random.Random, mean_txn_size_units: float) -> int:
    """
    Draw a transaction size in discrete units from a log-normal distribution
    calibrated to this agent's own mean_txn_size_units, with coefficient of
    variation TXN_SIZE_CV. Log-normal is used because real transaction-size
    data is right-skewed (many small transactions, a long tail of large
    ones) — a symmetric distribution understates that tail.
    """
    sigma = math.sqrt(math.log(1 + TXN_SIZE_CV ** 2))
    mu = math.log(max(mean_txn_size_units, 1e-6)) - (sigma ** 2) / 2
    size = max(1, round(rng.lognormvariate(mu, sigma)))
    return min(size, C_MAX)  # can't exceed the whole state space in one txn


def simulate_agent(agent_id: int, days: int = DAYS_PER_RUN, seed: int | None = None) -> list[dict]:
    """
    Run a discrete-event simulation for a single agent over `days` days.
    Returns a list of transaction-level log records (dicts), one per event,
    suitable for writing straight to CSV.
    """
    seed = agent_id if seed is None else seed
    profile = generate_agent_profile(agent_id, seed)

    rng = random.Random(seed)
    state = AgentState(cash=INITIAL_CASH, float_=INITIAL_FLOAT)
    log: list[dict] = []
    t = 0

    for day in range(days):
        n_events = max(0, round(rng.gauss(profile["txns_per_day"], 2)))
        for _ in range(n_events):
            is_withdrawal = rng.random() < profile["p_withdrawal"]
            size = sample_transaction_size(rng, profile["mean_txn_size_units"])

            if is_withdrawal:
                new_state = apply_withdrawal(state, size)
                txn_type = "withdrawal"
            else:
                new_state = apply_deposit(state, size)
                txn_type = "deposit"

            stockout = new_state is None
            if not stockout:
                state = new_state

            log.append({
                "t": t,
                "day": day,
                "agent_id": agent_id,
                "txn_type": txn_type,
                "size": size,
                "cash": state.cash,
                "float": state.float_,
                "stockout": int(stockout),
                "is_boundary": int(state.is_boundary),
            })
            t += 1

    return log


def write_log_csv(log: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not log:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log[0].keys())
        writer.writeheader()
        writer.writerows(log)


def run_multi_agent_simulation(n_agents: int, days: int = DAYS_PER_RUN,
                                 output_dir: str | None = None) -> None:
    """
    Run and save simulations for n_agents independent agents.
    Output always lands in backend/outputs/transaction_logs regardless of
    which directory you run this script from.
    """
    if output_dir is None:
        # backend/src/simulator.py -> backend/outputs/transaction_logs
        backend_root = Path(__file__).resolve().parent.parent
        out_dir = backend_root / "outputs" / "transaction_logs"
    else:
        out_dir = Path(output_dir)

    for agent_id in range(n_agents):
        log = simulate_agent(agent_id, days=days, seed=agent_id)
        write_log_csv(log, out_dir / f"agent_{agent_id}.csv")
        stockout_rate = sum(r["stockout"] for r in log) / len(log) if log else 0
        print(f"agent_{agent_id}: {len(log)} events, stockout_rate={stockout_rate:.3f}")
    print(f"\nOutput written to: {out_dir.resolve()}")


if __name__ == "__main__":
    # Calibration fixed (log-normal transaction sizes, KSH_PER_UNIT=2000 ->
    # daily-capacity interpretation of C_MAX/F_MAX) and performance confirmed
    # (~0.8ms/agent -> N=10,000 agents in well under a minute). Scaling to
    # the proposal's target N.
    run_multi_agent_simulation(n_agents=10_000, days=DAYS_PER_RUN)
    print("\nDone. Check outputs/transaction_logs/agent_0.csv etc.")