"""
train_dqn.py

Month 4, Objective 3 -- the DQN training loop. Ties together mdp_env.py
(the environment), dqn_network.py (the agent/network), and
replay_buffer.py (experience storage) into the full training process.

Each episode uses a different agent_id, drawing on the heterogeneous
agent population already defined in simulator.py (Section 3.2.1.5) --
this exposes the DQN to the full range of behavioral archetypes
identified in Section 3.3.3 during training, rather than learning a
policy specialized to a single agent type.

Run from `backend/` directory:
    python src/train_dqn.py
"""

import csv
from pathlib import Path
import torch
import numpy as np

from mdp_env import AgentLiquidityEnv, EPISODE_LENGTH_DAYS
from dqn_network import DQNAgent
from replay_buffer import ReplayBuffer

# --- Training hyperparameters (ASSUMPTIONS -- standard DQN defaults,
# not derived from any data source; document explicitly in methodology) ---
N_EPISODES = 2000
BATCH_SIZE = 64
BUFFER_CAPACITY = 20_000
TARGET_SYNC_EVERY_N_EPISODES = 10
GAMMA = 0.95
LEARNING_RATE = 1e-3

# Epsilon-greedy exploration schedule: starts fully random, decays
# exponentially toward a small floor so some exploration continues
# throughout training rather than stopping entirely.
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_EPISODES = 1200  # episodes over which epsilon decays to EPSILON_END

# Number of distinct agent identities to draw from during training --
# using a large pool (matching simulator.py's calibrated population)
# rather than a small fixed set, so the DQN sees a realistic spread of
# heterogeneous behavior (Section 3.2.1.5) across training.
N_TRAINING_AGENT_IDS = 10_000


def epsilon_for_episode(episode: int) -> float:
    if episode >= EPSILON_DECAY_EPISODES:
        return EPSILON_END
    fraction = episode / EPSILON_DECAY_EPISODES
    return EPSILON_START + fraction * (EPSILON_END - EPSILON_START)


def run_episode(env: AgentLiquidityEnv, agent: DQNAgent, buffer: ReplayBuffer,
                 epsilon: float, train: bool = True) -> dict:
    """
    Run one full episode, pushing transitions into the buffer and (if
    train=True and the buffer has enough data) performing one gradient
    update per environment step. Returns episode-level statistics.
    """
    state = env.reset()
    total_reward = 0.0
    total_stockouts = 0
    n_rebalances = 0
    losses = []

    done = False
    while not done:
        action = agent.select_action(state, epsilon)
        result = env.step(action)

        buffer.push(state, action, result.reward, result.next_state, result.done)

        total_reward += result.reward
        total_stockouts += result.info["n_stockouts"]
        if result.info["action"] == "REBALANCE":
            n_rebalances += 1

        if train and buffer.is_ready(BATCH_SIZE):
            batch = buffer.sample(BATCH_SIZE)
            loss = agent.train_step(batch)
            losses.append(loss)

        state = result.next_state
        done = result.done

    return {
        "total_reward": total_reward,
        "total_stockouts": total_stockouts,
        "n_rebalances": n_rebalances,
        "avg_loss": float(np.mean(losses)) if losses else None,
    }


def train(n_episodes: int = N_EPISODES, seed: int = 0) -> tuple[DQNAgent, list[dict]]:
    agent = DQNAgent(gamma=GAMMA, lr=LEARNING_RATE, seed=seed)
    buffer = ReplayBuffer(capacity=BUFFER_CAPACITY, seed=seed)
    rng = np.random.default_rng(seed)

    log: list[dict] = []

    for episode in range(n_episodes):
        agent_id = int(rng.integers(0, N_TRAINING_AGENT_IDS))
        env = AgentLiquidityEnv(agent_id=agent_id, seed=agent_id * 1000 + episode)

        epsilon = epsilon_for_episode(episode)
        stats = run_episode(env, agent, buffer, epsilon, train=True)

        if episode % TARGET_SYNC_EVERY_N_EPISODES == 0:
            agent.sync_target_network()

        log_entry = {
            "episode": episode,
            "agent_id": agent_id,
            "epsilon": round(epsilon, 4),
            "total_reward": round(stats["total_reward"], 2),
            "total_stockouts": stats["total_stockouts"],
            "n_rebalances": stats["n_rebalances"],
            "avg_loss": round(stats["avg_loss"], 4) if stats["avg_loss"] is not None else None,
        }
        log.append(log_entry)

        if episode % 100 == 0 or episode == n_episodes - 1:
            recent = log[-100:]
            recent_avg_reward = np.mean([e["total_reward"] for e in recent])
            print(f"Episode {episode:5d} | epsilon={epsilon:.3f} | "
                  f"reward={stats['total_reward']:7.2f} | "
                  f"avg(last 100)={recent_avg_reward:7.2f} | "
                  f"stockouts={stats['total_stockouts']:2d} | "
                  f"rebalances={stats['n_rebalances']:2d}")

    return agent, log


def save_training_log(log: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log[0].keys())
        writer.writeheader()
        writer.writerows(log)


def save_model(agent: DQNAgent, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.policy_net.state_dict(), path)


if __name__ == "__main__":
    backend_root = Path(__file__).resolve().parent.parent
    log_path = backend_root / "outputs" / "dqn_training_log.csv"
    model_path = backend_root / "outputs" / "models" / "dqn_policy.pt"

    print(f"Training DQN for {N_EPISODES} episodes...")
    trained_agent, training_log = train(n_episodes=N_EPISODES)

    print("\nSaving training log and model...")
    save_training_log(training_log, log_path)
    save_model(trained_agent, model_path)
    print(f"Training log saved to {log_path}")
    print(f"Model saved to {model_path}")

    # Compare final performance against the fixed-threshold baselines from
    # Section 3.2.4.2 (mean reward over the last 200 training episodes,
    # by which point epsilon has mostly decayed and behavior is close to
    # the learned greedy policy).
    final_100 = training_log[-100:]
    final_avg_reward = np.mean([e["total_reward"] for e in final_100])
    print(f"\nMean reward, last 100 episodes (epsilon={training_log[-1]['epsilon']:.3f}): "
          f"{final_avg_reward:.2f}")
    print("Compare against Section 3.2.4.2 baselines: always-wait=-64.07, "
          "best threshold (tau=1)=-52.10")