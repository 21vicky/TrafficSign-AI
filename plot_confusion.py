
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "confusion_matrix.csv"
OUTPUT_PATH = BASE_DIR / "confusion_matrix.png"

# Load confusion matrix
cm = np.loadtxt(CSV_PATH, delimiter=",", dtype=int)

# Create visualization
fig, ax = plt.subplots(figsize=(16, 14))

image = ax.imshow(cm, cmap="Blues", interpolation="nearest")

fig.colorbar(image, ax=ax, label="Number of Predictions")

# Axis labels
classes = np.arange(43)

ax.set_xticks(classes)
ax.set_yticks(classes)

ax.set_xlabel("Predicted Class", fontsize=12)
ax.set_ylabel("Actual Class", fontsize=12)

ax.set_title(
    "TrafficSign AI - Confusion Matrix",
    fontsize=17,
    fontweight="bold",
    pad=20
)

# Tick labels
ax.set_xticklabels(classes, fontsize=8)
ax.set_yticklabels(classes, fontsize=8)

plt.setp(
    ax.get_xticklabels(),
    rotation=90,
    ha="center"
)

# Layout
plt.tight_layout()

# Save image
plt.savefig(
    OUTPUT_PATH,
    dpi=200,
    bbox_inches="tight"
)

print("Confusion matrix visualization saved!")
print(f"Location: {OUTPUT_PATH}")

plt.show()
