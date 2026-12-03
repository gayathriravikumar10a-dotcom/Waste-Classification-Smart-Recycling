import json

with open("outputs/custom_cnn_history.json", "r") as file:
    history = json.load(file)

print("Epochs trained:", len(history["loss"]))
print("Best validation accuracy:", max(history["val_accuracy"]))
print("Best validation loss:", min(history["val_loss"]))

print("\n========== EPOCH-WISE TRAINING HISTORY ==========")
print(f"{'Epoch':<8}{'Train Acc':<15}{'Val Acc':<15}{'Train Loss':<15}{'Val Loss':<15}")

for i in range(len(history["loss"])):
    print(
        f"{i+1:<8}"
        f"{history['accuracy'][i]:<15.4f}"
        f"{history['val_accuracy'][i]:<15.4f}"
        f"{history['loss'][i]:<15.4f}"
        f"{history['val_loss'][i]:<15.4f}"
    )
