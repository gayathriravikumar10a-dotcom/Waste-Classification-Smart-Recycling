import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = ROOT / "evaluation"
GRAPHS_DIR = ROOT / "outputs" / "graphs"

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

# Results collected from the two completed evaluations
results = [
    {
        "Model": "Custom CNN",
        "Accuracy": 0.1868,
        "Macro Precision": 0.1319,
        "Macro Recall": 0.2183,
        "Macro F1-score": 0.1413,
        "Training Time (minutes)": 9.32,
        "Inference Time (ms/image)": 7.81
    },
    {
        "Model": "MobileNetV2",
        "Accuracy": 0.8316,
        "Macro Precision": 0.8048,
        "Macro Recall": 0.7973,
        "Macro F1-score": 0.7993,
        "Training Time (minutes)": 9.14,
        "Inference Time (ms/image)": 18.92
    }
]

df = pd.DataFrame(results)

# Save comparison CSV
csv_path = EVALUATION_DIR / "model_comparison.csv"
df.to_csv(csv_path, index=False)

# Save comparison JSON
json_path = EVALUATION_DIR / "model_comparison.json"
with open(json_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

# Print comparison table
print("\n========== FINAL MODEL COMPARISON ==========\n")
print(df.to_string(index=False))

# Plot classification metrics
metric_columns = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1-score"
]

metric_df = df.set_index("Model")[metric_columns]

ax = metric_df.plot(
    kind="bar",
    figsize=(11, 6),
    ylim=(0, 1),
    width=0.7
)

ax.set_title("Custom CNN vs MobileNetV2 - Classification Performance")
ax.set_ylabel("Score")
ax.set_xlabel("Model")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    GRAPHS_DIR / "model_performance_comparison.png",
    dpi=300
)
plt.close()

# Plot execution time comparison
time_columns = [
    "Training Time (minutes)",
    "Inference Time (ms/image)"
]

time_df = df.set_index("Model")[time_columns]

ax = time_df.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.7
)

ax.set_title("Model Training and Inference Time Comparison")
ax.set_ylabel("Time")
ax.set_xlabel("Model")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    GRAPHS_DIR / "model_time_comparison.png",
    dpi=300
)
plt.close()

print("\nComparison files saved:")
print("evaluation/model_comparison.csv")
print("evaluation/model_comparison.json")
print("outputs/graphs/model_performance_comparison.png")
print("outputs/graphs/model_time_comparison.png")

print("\nMODEL COMPARISON COMPLETED SUCCESSFULLY!")
