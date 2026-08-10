import random
from dataclasses import dataclass

from state import AgentState, apply_withdrawal, apply_deposit, C_MAX, F_MAX
from simulator import (
    generate_agent_profile,
    sample_transaction_size,
    INITIAL_CASH,
    INITIAL_FLOAT,
)

WAIT = 0
REBALANCE = 1
ACTIONS = [WAIT, REBALANCE]

REBALANCE_COST = 2.0     
STOCKOUT_PENALTY = 1.0   


REBALANCE_TARGET_CASH = INITIAL_CASH
REBALANCE_TARGET_FLOAT = INITIAL_FLOAT

EPISODE_LENGTH_DAYS = 30 


@dataclass
class StepResult:
    next_state: tuple[int, int]
    reward: float
    done: bool
    info: dict


class AgentLiquidityEnv:

    def __init__(self, agent_id: int, seed: int | None = None):
        self.agent_id = agent_id
        self.seed = seed if seed is not None else agent_id
        self.profile = generate_agent_profile(agent_id, self.seed)
        self.rng = random.Random(self.seed)
        self.day = 0
        self.state = AgentState(cash=INITIAL_CASH, float_=INITIAL_FLOAT)

    def reset(self) -> tuple[int, int]:
        self.rng = random.Random(self.seed)
        self.day = 0
        self.state = AgentState(cash=INITIAL_CASH, float_=INITIAL_FLOAT)
        return self.state.as_tuple()

    def _simulate_one_day(self) -> int:

        n_events = max(0, round(self.rng.gauss(self.profile["txns_per_day"], 2)))
        n_stockouts = 0

        for _ in range(n_events):
            is_withdrawal = self.rng.random() < self.profile["p_withdrawal"]
            size = sample_transaction_size(self.rng, self.profile["mean_txn_size_units"])

            if is_withdrawal:
                new_state = apply_withdrawal(self.state, size)
            else:
                new_state = apply_deposit(self.state, size)

            if new_state is None:
                n_stockouts += 1
            else:
                self.state = new_state

        return n_stockouts

    def step(self, action: int) -> StepResult:
        if action not in ACTIONS:
            raise ValueError(f"Invalid action {action}, must be one of {ACTIONS}")

        reward = 0.0

        if action == REBALANCE:
            self.state = AgentState(cash=REBALANCE_TARGET_CASH, float_=REBALANCE_TARGET_FLOAT)
            reward -= REBALANCE_COST

        n_stockouts = self._simulate_one_day()
        reward -= STOCKOUT_PENALTY * n_stockouts

        self.day += 1
        done = self.day >= EPISODE_LENGTH_DAYS

        info = {
            "day": self.day,
            "action": "REBALANCE" if action == REBALANCE else "WAIT",
            "n_stockouts": n_stockouts,
            "cash": self.state.cash,
            "float": self.state.float_,
        }

        return StepResult(
            next_state=self.state.as_tuple(),
            reward=reward,
            done=done,
            info=info,
        )


if __name__ == "__main__":
    env = AgentLiquidityEnv(agent_id=0)
    state = env.reset()
    print(f"Initial state: {state}")

    total_reward = 0.0
    step_count = 0
    done = False
    while not done:
        result = env.step(WAIT)
        total_reward += result.reward
        step_count += 1
        done = result.done
        if step_count <= 5 or done:
            print(f"Day {result.info['day']}: action={result.info['action']}, "
                  f"stockouts={result.info['n_stockouts']}, "
                  f"state={result.next_state}, reward={result.reward:.1f}")

    print(f"\nEpisode finished: {step_count} steps, total_reward={total_reward:.1f}")
    assert step_count == EPISODE_LENGTH_DAYS, "Episode length mismatch"
    assert 0 <= result.next_state[0] <= C_MAX, "Cash out of bounds"
    assert 0 <= result.next_state[1] <= F_MAX, "Float out of bounds"
    print("All sanity checks passed.")