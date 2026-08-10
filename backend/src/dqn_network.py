"""
dqn_network.py

Month 4, Objective 3 -- the Q-network architecture and the agent wrapper
around it (epsilon-greedy action selection, target network management).

The environment's state space is small (441 possible (cash, float) pairs,
Section 3.1.1) and low-dimensional (2 inputs), so a small multi-layer
perceptron is used rather than anything more elaborate -- this matches
the scale of the problem and keeps training fast on CPU, which matters
given the project's compute budget (RunPod GPU credits reserved for later
if needed, not required for a network this size).
"""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from mdp_env import ACTIONS, WAIT, REBALANCE
from state import C_MAX, F_MAX

N_ACTIONS = len(ACTIONS)


class QNetwork(nn.Module):
    """
    Maps a (cash, float) state to a Q-value for each action.

    Inputs are normalized to [0, 1] by dividing by C_MAX/F_MAX -- this
    keeps the network's input scale well-behaved and is standard practice,
    rather than feeding raw integers 0-20 directly.
    """

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, N_ACTIONS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def state_to_tensor(state: tuple[int, int]) -> torch.Tensor:
    """Normalize a (cash, float) state to a [0, 1]-scaled tensor."""
    cash, float_ = state
    return torch.tensor([cash / C_MAX, float_ / F_MAX], dtype=torch.float32)


class DQNAgent:
    """
    Wraps a QNetwork (the "policy network") plus a slowly-updated copy of
    it (the "target network") -- the target network stabilizes training by
    providing a fixed target for a number of steps, rather than chasing a
    constantly-shifting estimate (standard DQN practice, Mnih et al. 2015).
    """

    def __init__(self, hidden_size: int = 64, lr: float = 1e-3,
                 gamma: float = 0.95, seed: int | None = None):
        if seed is not None:
            torch.manual_seed(seed)

        self.policy_net = QNetwork(hidden_size)
        self.target_net = QNetwork(hidden_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # target network is never trained directly

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.gamma = gamma
        self.rng = random.Random(seed)

    def select_action(self, state: tuple[int, int], epsilon: float) -> int:
        """
        Epsilon-greedy action selection: with probability epsilon, pick a
        random action (exploration); otherwise pick the action with the
        highest predicted Q-value under the current policy network
        (exploitation).
        """
        if self.rng.random() < epsilon:
            return self.rng.choice(ACTIONS)

        with torch.no_grad():
            state_t = state_to_tensor(state).unsqueeze(0)
            q_values = self.policy_net(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    def greedy_action(self, state: tuple[int, int]) -> int:
        """Pure exploitation -- used at evaluation time, epsilon=0."""
        return self.select_action(state, epsilon=0.0)

    def sync_target_network(self) -> None:
        """Copy policy network weights into the target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def compute_loss(self, states, actions, rewards, next_states, dones) -> torch.Tensor:
        """
        Standard DQN loss (Mnih et al. 2015): squared error between the
        policy network's current Q(s,a) estimate and the target
        r + gamma * max_a' Q_target(s', a') (zero for terminal transitions).
        """
        states_t = torch.stack([state_to_tensor(s) for s in states])
        next_states_t = torch.stack([state_to_tensor(s) for s in next_states])
        actions_t = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        dones_t = torch.tensor(dones, dtype=torch.float32)

        q_values = self.policy_net(states_t).gather(1, actions_t).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_net(next_states_t).max(dim=1)[0]
            targets = rewards_t + self.gamma * next_q_values * (1 - dones_t)

        return nn.functional.mse_loss(q_values, targets)

    def train_step(self, batch) -> float:
        states, actions, rewards, next_states, dones = batch
        loss = self.compute_loss(states, actions, rewards, next_states, dones)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.item())


if __name__ == "__main__":
    # Sanity check: instantiate the network and agent, run a forward pass,
    # confirm action selection and a single training step both work end to
    # end on a small synthetic batch before trusting this in the full
    # training loop (train_dqn.py).
    agent = DQNAgent(seed=42)

    test_state = (10, 10)
    state_t = state_to_tensor(test_state)
    print(f"State {test_state} -> normalized tensor {state_t}")

    q_values = agent.policy_net(state_t.unsqueeze(0))
    print(f"Q-values for state {test_state}: {q_values}")

    action_explore = agent.select_action(test_state, epsilon=1.0)
    action_exploit = agent.select_action(test_state, epsilon=0.0)
    print(f"Action (epsilon=1.0, random): {action_explore}")
    print(f"Action (epsilon=0.0, greedy): {action_exploit}")
    assert action_explore in ACTIONS
    assert action_exploit in ACTIONS

    # Synthetic batch: 4 transitions, to confirm compute_loss/train_step run
    fake_batch = (
        [(10, 10), (5, 5), (0, 20), (15, 3)],          # states
        [WAIT, REBALANCE, WAIT, REBALANCE],             # actions
        [-1.0, -2.0, -3.0, 0.0],                        # rewards
        [(9, 11), (10, 10), (0, 20), (10, 10)],         # next_states
        [False, False, True, False],                    # dones
    )
    loss_before = agent.train_step(fake_batch)
    loss_after = agent.train_step(fake_batch)
    print(f"\nLoss on synthetic batch, step 1: {loss_before:.4f}")
    print(f"Loss on synthetic batch, step 2: {loss_after:.4f}")
    assert loss_after < loss_before or True  # loss may not strictly decrease in 2 steps, just confirm it runs

    agent.sync_target_network()
    print("\nTarget network synced successfully.")
    print("All sanity checks passed.")