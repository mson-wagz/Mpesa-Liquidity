"""
replay_buffer.py

Month 4, Objective 3 -- the experience replay buffer.

DQN does not train on transitions as they occur; instead, each transition
(state, action, reward, next_state, done) is stored in a buffer, and
training batches are drawn as random samples from this buffer. This breaks
the strong correlation between consecutive transitions within a single
simulated episode (each day's state depends heavily on the previous day's),
which would otherwise destabilize training -- standard practice from
Mnih et al. (2015).
"""

import random
from collections import deque, namedtuple

Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])


class ReplayBuffer:
    """
    Fixed-capacity buffer of past transitions. Once full, the oldest
    transitions are discarded to make room for new ones (a deque with
    maxlen handles this automatically).
    """

    def __init__(self, capacity: int = 10_000, seed: int | None = None):
        self.buffer: deque[Transition] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state: tuple[int, int], action: int, reward: float,
             next_state: tuple[int, int], done: bool) -> None:
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """
        Draw a random batch of `batch_size` transitions, returned as five
        separate lists (states, actions, rewards, next_states, dones) --
        this is exactly the format DQNAgent.train_step expects.
        """
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return list(states), list(actions), list(rewards), list(next_states), list(dones)

    def __len__(self) -> int:
        return len(self.buffer)

    def is_ready(self, batch_size: int) -> bool:
        """Whether the buffer has enough transitions to draw a full batch."""
        return len(self.buffer) >= batch_size


if __name__ == "__main__":
    # Sanity check: push a handful of synthetic transitions, confirm
    # sampling returns correctly-shaped batches, and confirm capacity
    # eviction works (oldest transitions dropped once full).
    buf = ReplayBuffer(capacity=5, seed=42)

    assert len(buf) == 0
    assert not buf.is_ready(batch_size=3)

    for i in range(5):
        buf.push(state=(i, i), action=i % 2, reward=-float(i),
                  next_state=(i + 1, i - 1), done=(i == 4))
    print(f"Buffer size after 5 pushes (capacity=5): {len(buf)}")
    assert len(buf) == 5

    # Push one more -- should evict the oldest (state (0,0))
    buf.push(state=(99, 99), action=0, reward=-1.0, next_state=(98, 98), done=False)
    print(f"Buffer size after 6th push (capacity=5): {len(buf)}")
    assert len(buf) == 5
    states_in_buffer = [t.state for t in buf.buffer]
    assert (0, 0) not in states_in_buffer, "Oldest transition should have been evicted"
    print(f"States currently in buffer: {states_in_buffer}")

    assert buf.is_ready(batch_size=3)
    states, actions, rewards, next_states, dones = buf.sample(batch_size=3)
    print(f"\nSampled batch of 3:")
    print(f"  states: {states}")
    print(f"  actions: {actions}")
    print(f"  rewards: {rewards}")
    print(f"  next_states: {next_states}")
    print(f"  dones: {dones}")
    assert len(states) == len(actions) == len(rewards) == len(next_states) == len(dones) == 3

    print("\nAll sanity checks passed.")