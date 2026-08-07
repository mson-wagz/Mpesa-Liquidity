import glob

import pandas as pd
import matplotlib.pyplot as plt

TARGET_MEAN_UNITS = 1.6  # population-level calibration target, see Section 3.2.1.1

# --- 1. Single agent ---
logs = pd.read_csv("../outputs/transaction_logs/agent_0.csv")

print("=== agent_0: Transaction Size Summary (individual agent) ===")
print(logs["size"].describe())
print(f"(Note: an individual agent's mean will vary from the {TARGET_MEAN_UNITS} unit")
print(" population target, since each agent has its own randomly-drawn parameters.)\n")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

logs["size"].hist(bins=30, ax=axes[0])
axes[0].set_title("agent_0: Transaction Size Distribution")
axes[0].set_xlabel("Transaction Size (units)")
axes[0].set_ylabel("Frequency")

# --- 2. Pooled sample across many agents ---
sample_files = sorted(glob.glob("../outputs/transaction_logs/agent_*.csv"))[:500]
all_sizes = pd.concat([pd.read_csv(f)["size"] for f in sample_files])

print(f"=== Pooled Transaction Size Summary ({len(sample_files)} agents) ===")
print(all_sizes.describe())
print(f"(This pooled mean should sit close to the {TARGET_MEAN_UNITS} unit population target.)\n")

all_sizes.hist(bins=30, ax=axes[1])
axes[1].set_title(f"Pooled Transaction Size Distribution ({len(sample_files)} agents)")
axes[1].set_xlabel("Transaction Size (units)")
axes[1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("../outputs/transaction_size_histograms.png")
print("Saved plot to ../outputs/transaction_size_histograms.png")
plt.show()