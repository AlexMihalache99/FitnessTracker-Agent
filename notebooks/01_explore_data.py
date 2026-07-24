"""
Quick exploration starter. Run with `python notebooks/01_explore_data.py`,
or paste cell-by-cell into Jupyter (`jupyter notebook`) if you prefer
notebook-style interactive exploration.
"""

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "workout_log.csv"

df = pd.read_csv(DATA_PATH)
print(df.head())
print(df.describe())

fig, ax = plt.subplots(figsize=(10, 5))
for lift, group in df.groupby("lift"):
    ax.plot(group["week"], group["estimated_1rm_kg"], label=lift)
ax.set_xlabel("Week")
ax.set_ylabel("Estimated 1RM (kg)")
ax.set_title("Simulated strength progression")
ax.legend()
plt.tight_layout()
plt.savefig(Path(__file__).resolve().parent / "progression.png")
print("Saved chart to notebooks/progression.png")
