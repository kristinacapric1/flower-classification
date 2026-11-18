import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch

from flower_classifier.data import (
    load_manifest,
    create_dataloader,
    get_class_distribution
)

manifest_path = (
    PROJECT_ROOT
    / "artifacts"
    / "data_preparation"
    / "accepted_manifest.csv"
)

print("TESTIRANJE UCITAVANJA PODATAKA")
print("=" * 55)

df = load_manifest(manifest_path)

print("\nBroj fotografija:", len(df))
print("\nBroj fotografija po klasama:")

for class_name, count in get_class_distribution(df).items():
    print(f"{class_name}: {count}")

loader = create_dataloader(
    dataframe=df,
    batch_size=8,
    image_size=160,
    training=False,
    num_workers=0
)

images, labels = next(iter(loader))

print("\nProvera prvog batch-a:")
print("Oblik slika:", tuple(images.shape))
print("Oblik oznaka:", tuple(labels.shape))
print("Tip podataka:", images.dtype)
print("Minimalna vrednost:", round(images.min().item(), 4))
print("Maksimalna vrednost:", round(images.max().item(), 4))
print("Oznake:", labels.tolist())

assert images.shape == (8, 3, 160, 160)
assert labels.shape == (8,)
assert labels.min().item() >= 0
assert labels.max().item() < 5

print("\nTEST UCITAVANJA PODATAKA JE USPESAN.")
