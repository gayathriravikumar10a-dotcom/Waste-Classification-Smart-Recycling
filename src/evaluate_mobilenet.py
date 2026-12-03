import time
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
EVAL_DIR = PROJECT_ROOT / "evaluation"
GRAPH_DIR = OUTPUT_DIR / "graphs"

EVAL_DIR.mkdir(exist_ok=True)
GRAPH_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

print("Loading MobileNetV2...")
model = tf.keras.models.load_model(
    MODEL_DIR / "mobilenetv2_best.keras"
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "test",
    image_size=(224, 224),
    batch_size=32,
    label_mode="int",
    class_names=CLASS_NAMES,
    shuffle=False
)

y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

# Warm-up.
for images, _ in test_ds.take(1):
    model(images, training=False)

# Measure inference.
start_time = time.perf_counter()
predictions = model.predict(test_ds, verbose=1)
total_inference_time = time.perf_counter() - start_time

y_pred = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)
f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

inference_ms = total_inference_time / len(y_true) * 1000

print("\n========== MOBILENETV2 TEST RESULTS ==========")
print(f"Test images: {len(y_true)}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1-score: {f1:.4f}")
print(f"Total inference time: {total_inference_time:.4f} seconds")
print(f"Inference time per image: {inference_ms:.2f} ms")

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

with open(EVAL_DIR / "mobilenetv2_classification_report.txt", "w") as file:
    file.write(report)

metrics = {
    "model": "MobileNetV2",
    "test_images": int(len(y_true)),
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(f1),
    "total_inference_time_seconds": float(total_inference_time),
    "inference_time_ms_per_image": float(inference_ms)
}

with open(EVAL_DIR / "mobilenetv2_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(9, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)
plt.title("MobileNetV2 - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "mobilenetv2_confusion_matrix.png", dpi=300)
plt.close()

print("\nEvaluation files saved:")
print("evaluation/mobilenetv2_metrics.json")
print("evaluation/mobilenetv2_classification_report.txt")
print("outputs/graphs/mobilenetv2_confusion_matrix.png")

print("\nMOBILENETV2 EVALUATION COMPLETED SUCCESSFULLY!")
