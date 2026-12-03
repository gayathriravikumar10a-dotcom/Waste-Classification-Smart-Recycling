from pathlib import Path
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Automatically locate the directory containing all six class folders.
dataset_dir = None

for folder in [RAW_DIR] + list(RAW_DIR.rglob("*")):
    if folder.is_dir():
        existing = {p.name.lower() for p in folder.iterdir() if p.is_dir()}
        if set(CLASSES).issubset(existing):
            dataset_dir = folder
            break

if dataset_dir is None:
    raise FileNotFoundError(
        "Could not locate a directory containing all six class folders."
    )

print("=" * 55)
print("WASTE CLASSIFICATION - DATASET ANALYSIS")
print("=" * 55)
print(f"\nDataset location: {dataset_dir}")

records = []
class_counts = {}
sample_images = {}

for class_name in CLASSES:
    class_dir = dataset_dir / class_name
    image_files = [
        p for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    class_counts[class_name] = len(image_files)
    sample_images[class_name] = image_files[:3]

    for image_path in image_files:
        try:
            with Image.open(image_path) as image:
                records.append({
                    "filename": image_path.name,
                    "class": class_name,
                    "width": image.width,
                    "height": image.height,
                    "format": image.format
                })
        except Exception as error:
            print(f"Unreadable image: {image_path.name} - {error}")

df = pd.DataFrame(records)

print("\n========== CLASS DISTRIBUTION ==========")
for class_name, count in class_counts.items():
    print(f"{class_name:<12}: {count}")

print(f"\nTOTAL VALID IMAGES: {len(df)}")

print("\n========== IMAGE DIMENSIONS ==========")
print(df[["width", "height"]].describe())

print("\n========== IMAGE FORMATS ==========")
print(df["format"].value_counts())

print("\n========== CLASS PERCENTAGES ==========")
for class_name, count in class_counts.items():
    percentage = count / len(df) * 100 if len(df) else 0
    print(f"{class_name:<12}: {percentage:.2f}%")

# Save detailed image information.
df.to_csv(OUTPUT_DIR / "dataset_summary.csv", index=False)

# Save class counts.
pd.DataFrame([
    {"Class": name, "Image_Count": count}
    for name, count in class_counts.items()
]).to_csv(OUTPUT_DIR / "class_distribution.csv", index=False)

# Plot class distribution.
plt.figure(figsize=(10, 6))
plt.bar(class_counts.keys(), class_counts.values())
plt.title("Waste Dataset - Class Distribution")
plt.xlabel("Waste Category")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(GRAPH_DIR / "class_distribution.png", dpi=300)
plt.close()

# Display sample images.
fig, axes = plt.subplots(6, 3, figsize=(10, 18))

for row, class_name in enumerate(CLASSES):
    images = sample_images[class_name]

    for col in range(3):
        ax = axes[row, col]
        ax.axis("off")

        if col < len(images):
            try:
                with Image.open(images[col]) as image:
                    ax.imshow(image.convert("RGB"))
                ax.set_title(class_name if col == 0 else "")
            except Exception:
                ax.set_title("Image unavailable")

fig.suptitle("Sample Images from Six Waste Categories", fontsize=16)
plt.tight_layout()
plt.savefig(GRAPH_DIR / "sample_images.png", dpi=300)
plt.close()

print("\n========== OUTPUTS SAVED ==========")
print("outputs/dataset_summary.csv")
print("outputs/class_distribution.csv")
print("outputs/graphs/class_distribution.png")
print("outputs/graphs/sample_images.png")
print("\nDATASET ANALYSIS COMPLETED SUCCESSFULLY!")
