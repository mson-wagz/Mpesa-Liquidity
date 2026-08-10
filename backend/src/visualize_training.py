import numpy as np
import matplotlib.pyplot as plt
import torch
from dqn_network import DQNAgent

def plot_state_action_heatmap(agent: DQNAgent):
    """
    Plot a heatmap of the preferred action for each (cash, float) state using Matplotlib.

    Args:
        agent (DQNAgent): The trained DQN agent.
    """
    C_MAX, F_MAX = 20, 20  # Replace with actual C_MAX and F_MAX
    heatmap = np.zeros((C_MAX + 1, F_MAX + 1))

    # Populate the heatmap with the preferred action for each state
    for cash in range(C_MAX + 1):
        for float_ in range(F_MAX + 1):
            state = (cash, float_)  # State as (cash, float)
            action = agent.greedy_action(state)  # Use greedy action selection
            heatmap[cash, float_] = action

    # Create the heatmap using Matplotlib
    plt.figure(figsize=(8, 6))
    plt.imshow(heatmap, origin="lower", cmap="viridis", aspect="auto")
    plt.colorbar(label="Preferred Action")
    plt.title("State-Action Heatmap")
    plt.xlabel("Float")
    plt.ylabel("Cash")
    plt.xticks(ticks=np.arange(0, F_MAX + 1, step=5), labels=np.arange(0, F_MAX + 1, step=5))
    plt.yticks(ticks=np.arange(0, C_MAX + 1, step=5), labels=np.arange(0, C_MAX + 1, step=5))
    plt.show()

# Example usage
if __name__ == "__main__":
    # Instantiate the agent with default parameters
    agent = DQNAgent(hidden_size=64, lr=1e-3, gamma=0.95, seed=42)
    agent.policy_net.load_state_dict(torch.load("../outputs/models/dqn_policy.pt"))
    agent.policy_net.eval()  # Set the policy network to evaluation mode

    # Plot the state-action heatmap
    plot_state_action_heatmap(agent)