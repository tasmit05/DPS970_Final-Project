import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

files = [
    "baseline_results.json",
    "lr_results.json",
    "nb_results.json"
]

models = [
    "Keyword Baseline",
    "Logistic Regression",
    "Naive Bayes"
]

metrics = ["accuracy", "precision", "recall", "f1"]

results = []

for file in files:
    with open(OUTPUT_DIR / file) as f:
        results.append(json.load(f)["metrics"])

x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))

for i, model in enumerate(models):
    values = [results[i][m] * 100 for m in metrics]

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=model
    )

    ax.bar_label(bars, fmt="%.2f", fontsize=8)

ax.set_ylabel("Score (%)")
ax.set_title("SMS Spam Detection - Model Comparison")
ax.set_xticks(x)
ax.set_xticklabels(
    ["Accuracy", "Precision", "Recall", "F1-score"]
)
ax.set_ylim(0, 110)
ax.legend(loc="lower right")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "model_comparison.png",
    dpi=300
)
plt.close()

print("Model comparison graph saved successfully.")