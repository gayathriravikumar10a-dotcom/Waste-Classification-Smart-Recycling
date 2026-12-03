import time
import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from mobilenet_model import build_mobilenet_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 25
SEED = 42

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=CLASS_NAMES,
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "validation",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=CLASS_NAMES,
    shuffle=False
)

# Calculate balanced class weights.
y_train = np.concatenate([labels.numpy() for _, labels in train_ds])

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=y_train
)

class_weights = {
    i: float(weight) for i, weight in enumerate(weights)
}

print("\nCLASS WEIGHTS:")
for name, weight in zip(CLASS_NAMES, weights):
    print(f"{name}: {weight:.4f}")

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

model = build_mobilenet_model()

best_model_path = MODEL_DIR / "mobilenetv2_best.keras"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_model_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

print("\n========== MOBILENETV2 TRAINING ==========")

start_time = time.time()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

training_time = time.time() - start_time

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(OUTPUT_DIR / "mobilenetv2_history.json", "w") as file:
    json.dump(history_data, file, indent=4)

print("\n========== TRAINING COMPLETED ==========")
print(f"Training time: {training_time / 60:.2f} minutes")
print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
print(f"Best model: {best_model_path}")
print("MOBILENETV2 TRAINING COMPLETED SUCCESSFULLY!")
