"""
state.py

Defines the agent state space per Section 3.1.1 of the proposal.

State: s_t = (c_t, f_t)
  c_t = cash held by agent at time t (discrete units)
  f_t = float held by agent at time t (discrete units)

State space: S = {0, 1, ..., C_max} x {0, 1, ..., F_max}
Ruin boundaries:
  - Cash-out ruin:  c_t = 0  (agent cannot serve a withdrawal)
  - Float-out ruin: f_t = 0  (agent cannot serve a deposit)
"""

from dataclasses import dataclass

# --- Fixed parameters (decide these once, keep them consistent everywhere) ---
C_MAX = 20
F_MAX = 20

# What one discrete unit represents in real KSh.
#
# C_MAX/F_MAX represent an agent's approximate DAILY operating capacity,
# not total wealth or a bank balance. This choice matters: CBK data gives
# ~12.7 transactions/agent/day at an average of ~KSh 3,191 each, i.e. roughly
# KSh 40,500 in daily transaction volume per agent. Setting KSH_PER_UNIT so
# that C_MAX (=20 units) corresponds to that daily volume keeps the average
# transaction size at a sensible few units (not sub-1, which would force
# rounding error to dominate the simulated dynamics).
#
# KSH_PER_UNIT = 2,000  =>  C_MAX (20 units) ≈ KSh 40,000 daily capacity
#                        =>  avg transaction (KSh 3,191) ≈ 1.6 units
#
# This is a modeling choice, not an observed CBK figure — document it as
# such in your methodology (Section 3.1.1 doesn't mandate a specific real-
# world KSh mapping, only a bounded integer lattice).
KSH_PER_UNIT = 2_000


@dataclass(frozen=True)
class AgentState:
    """Immutable representation of an agent's (cash, float) position."""
    cash: int
    float_: int

    def __post_init__(self):
        if not (0 <= self.cash <= C_MAX):
            raise ValueError(f"cash={self.cash} outside [0, {C_MAX}]")
        if not (0 <= self.float_ <= F_MAX):
            raise ValueError(f"float={self.float_} outside [0, {F_MAX}]")

    @property
    def is_cash_ruin(self) -> bool:
        """Agent has zero cash — cannot serve a withdrawal."""
        return self.cash == 0

    @property
    def is_float_ruin(self) -> bool:
        """Agent has zero float — cannot serve a deposit."""
        return self.float_ == 0

    @property
    def is_boundary(self) -> bool:
        return self.is_cash_ruin or self.is_float_ruin

    def as_tuple(self):
        return (self.cash, self.float_)


def is_valid_state(cash: int, float_: int) -> bool:
    """Check whether (cash, float) lies inside the defined state space S."""
    return 0 <= cash <= C_MAX and 0 <= float_ <= F_MAX


def apply_withdrawal(state: AgentState, w: int) -> AgentState | None:
    """
    Apply a withdrawal of size w.
    Rule (Section 3.1.2): (c, f) -> (c - w, f + w) if c >= w.
    Returns None if the transaction cannot be served (would violate c >= w
    or push float above F_MAX) — this is a rejected/stockout event.
    """
    new_cash = state.cash - w
    new_float = state.float_ + w
    if new_cash < 0 or new_float > F_MAX:
        return None
    return AgentState(new_cash, new_float)


def apply_deposit(state: AgentState, d: int) -> AgentState | None:
    """
    Apply a deposit of size d.
    Rule (Section 3.1.2): (c, f) -> (c + d, f - d) if f >= d.
    Returns None if the transaction cannot be served (would violate f >= d
    or push cash above C_MAX) — this is a rejected/stockout event.
    """
    new_cash = state.cash + d
    new_float = state.float_ - d
    if new_float < 0 or new_cash > C_MAX:
        return None
    return AgentState(new_cash, new_float)


if __name__ == "__main__":
    # Manual hand-verified test case (do this by hand first, then confirm code matches).
    # Start at (c=10, f=10), withdraw w=2 -> expect (8, 12)
    s0 = AgentState(cash=10, float_=10)
    s1 = apply_withdrawal(s0, w=2)
    assert s1 is not None and s1.as_tuple() == (8, 12), f"Got {s1}"
    print(f"Withdrawal test passed: {s0.as_tuple()} --w=2--> {s1.as_tuple()}")

    # Deposit test: (8,12), deposit d=3 -> expect (11, 9)
    s2 = apply_deposit(s1, d=3)
    assert s2 is not None and s2.as_tuple() == (11, 9), f"Got {s2}"
    print(f"Deposit test passed: {s1.as_tuple()} --d=3--> {s2.as_tuple()}")

    # Boundary test: cash ruin
    s3 = AgentState(cash=0, float_=15)
    assert s3.is_cash_ruin and not s3.is_float_ruin
    print(f"Boundary test passed: {s3.as_tuple()} is_cash_ruin={s3.is_cash_ruin}")

    # Rejected withdrawal (insufficient cash)
    s4 = AgentState(cash=1, float_=5)
    result = apply_withdrawal(s4, w=5)
    assert result is None
    print(f"Rejected withdrawal test passed: withdrawal of 5 from cash=1 returns None")

    print("\nAll state.py sanity checks passed.")