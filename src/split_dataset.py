from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Find the directory containing all six class folders.
dataset_dir = None

for folder in [RAW_DIR] + list(RAW_DIR.rglob("*")):
    if folder.is_dir():
        subfolders = {p.name.lower() for p in folder.iterdir() if p.is_dir()}
        if set(CLASSES).issubset(subfolders):
            dataset_dir = folder
            break

if dataset_dir is None:
    raise FileNotFoundError("Dataset directory not found.")

records = []

for class_name in CLASSES:
    class_dir = dataset_dir / class_name

    for image_path in class_dir.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in EXTENSIONS:
            records.append({
                "filepath": str(image_path),
                "label": class_name
            })

df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No images found.")

# 70% training, 30% temporary.
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

# Split temporary set equally into validation and testing.
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=42
)

splits = {
    "train": train_df,
    "validation": val_df,
    "test": test_df
}

# Copy images into separate split folders.
for split_name, split_df in splits.items():
    for _, row in split_df.iterrows():
        source = Path(row["filepath"])
        destination_dir = PROCESSED_DIR / split_name / row["label"]
        destination_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(source, destination_dir / source.name)

# Save split manifest.
manifest = pd.concat([
    split_df.assign(split=split_name)
    for split_name, split_df in splits.items()
], ignore_index=True)

manifest.to_csv(PROCESSED_DIR / "split_manifest.csv", index=False)

print("\n========== DATASET SPLIT SUMMARY ==========")

for split_name, split_df in splits.items():
    print(f"\n{split_name.upper()}: {len(split_df)} images")
    print(split_df["label"].value_counts().sort_index().to_string())

print("\n========== TOTALS ==========")
print(f"Training:   {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Testing:    {len(test_df)}")
print(f"Total:      {len(df)}")

print("\nDATASET SPLITTING COMPLETED SUCCESSFULLY!")
