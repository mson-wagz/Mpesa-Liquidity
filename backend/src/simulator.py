"""
simulator.py

Discrete-event transactional simulator (Month 2 deliverable, Section 3.2.1).

Each simulated "day" consists of a number of transaction events. Each event
is a withdrawal (probability p) or deposit (probability 1-p), with a size
drawn from a calibrated distribution.

Calibration source: CBK "Mobile Payments" monthly statistics (Total Agent
Cash in Cash Out, Volume + Value), 12-month average ending May 2026.
  - Average transaction size: ~KSh 3,191 -> ~0.64 units at KSH_PER_UNIT=5000
  - Average transactions/agent/day: ~12.7

NOTE: CBK's published series reports combined cash-in + cash-out volume/value;
it does NOT disaggregate withdrawals vs deposits. The withdrawal probability
p below is therefore an ASSUMPTION (p=0.5), not an observed figure. State
this explicitly in your methodology write-up.
"""

import csv
import math
import random
from pathlib import Path

from state import AgentState, apply_withdrawal, apply_deposit, C_MAX, F_MAX, KSH_PER_UNIT

# --- Calibrated parameters (from CBK data, see docstring above) ---
P_WITHDRAWAL = 0.5              # ASSUMPTION — not observed in CBK data, document this
MEAN_TXN_SIZE_KSH = 3_191       # from CBK 12-month average (Jun 2025-May 2026)
MEAN_TXN_SIZE_UNITS = max(1, MEAN_TXN_SIZE_KSH / KSH_PER_UNIT)
TXNS_PER_AGENT_PER_DAY = 12.7   # from CBK: (monthly volume / active agents) / 30

# Log-normal shape parameter (coefficient of variation). Real transaction-size
# data is right-skewed: many small transactions, a long tail of large ones.
# CV=1.0 is a standard, moderate-skew default used when the true dispersion
# isn't known from public data — this is still an ASSUMPTION (CBK's series
# gives only the mean, not the distribution shape), but log-normal is a far
# more defensible functional form than a symmetric Gaussian. Revisit if you
# find a real dispersion estimate (e.g. a std. dev. or percentile breakdown).
TXN_SIZE_CV = 1.0

# Derive log-normal (mu, sigma) parameters so the distribution's mean equals
# MEAN_TXN_SIZE_UNITS, given the target coefficient of variation.
# For X ~ LogNormal(mu, sigma): E[X] = exp(mu + sigma^2/2), CV^2 = exp(sigma^2) - 1
_SIGMA = math.sqrt(math.log(1 + TXN_SIZE_CV ** 2))
_MU = math.log(MEAN_TXN_SIZE_UNITS) - (_SIGMA ** 2) / 2

# Fixed simulation parameters (decide once, keep consistent — see PRD Section 5)
INITIAL_CASH = C_MAX // 2
INITIAL_FLOAT = F_MAX // 2
DAYS_PER_RUN = 30


def sample_transaction_size(rng: random.Random) -> int:
    """
    Draw a transaction size in discrete units from a log-normal distribution
    calibrated to MEAN_TXN_SIZE_UNITS (mean) with coefficient of variation
    TXN_SIZE_CV. Log-normal is used because real transaction-size data is
    right-skewed (many small transactions, a long tail of large ones) —
    a symmetric distribution understates that tail.
    """
    size = max(1, round(rng.lognormvariate(_MU, _SIGMA)))
    return min(size, C_MAX)  # can't exceed the whole state space in one txn


def simulate_agent(agent_id: int, days: int = DAYS_PER_RUN, seed: int | None = None) -> list[dict]:
    """
    Run a discrete-event simulation for a single agent over `days` days.
    Returns a list of transaction-level log records (dicts), one per event,
    suitable for writing straight to CSV.
    """
    rng = random.Random(seed)
    state = AgentState(cash=INITIAL_CASH, float_=INITIAL_FLOAT)
    log: list[dict] = []
    t = 0

    for day in range(days):
        n_events = max(0, round(rng.gauss(TXNS_PER_AGENT_PER_DAY, 2)))
        for _ in range(n_events):
            is_withdrawal = rng.random() < P_WITHDRAWAL
            size = sample_transaction_size(rng)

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