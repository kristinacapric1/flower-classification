import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from flower_classifier.data import (
    load_manifest,
    create_dataloader,
    get_class_distribution
)

DEVELOPMENT_PATH = (
    PROJECT_ROOT / "artifacts" / "experiment_data"
    / "development_folds.csv"
)

TEST_PATH = (
    PROJECT_ROOT / "artifacts" / "experiment_data"
    / "independent_test.csv"
)

print("=" * 65)
print("PROVERA EKSPERIMENTALNE PODELE PODATAKA")
print("=" * 65)

development = load_manifest(DEVELOPMENT_PATH)
independent_test = load_manifest(TEST_PATH)

assert len(development) == 3116
assert len(independent_test) == 550

assert "fold" in development.columns

development["fold"] = development["fold"].astype(int)

assert set(development["fold"].unique()) == {1, 2, 3, 4, 5}

assert not development["sha256"].isin(
    independent_test["sha256"]
).any()

print("\nRazvojni skup:", len(development))
print("Nezavisni test skup:", len(independent_test))

print("\nRASPODELA RAZVOJNOG SKUPA:")
for name, count in get_class_distribution(development).items():
    print(f"{name}: {count}")

print("\nPROVERA PET FOLDOVA")

for fold in range(1, 6):

    train_df = development[
        development["fold"] != fold
    ].copy()

    validation_df = development[
        development["fold"] == fold
    ].copy()

    assert len(train_df) + len(validation_df) == 3116
    assert len(train_df) > len(validation_df)

    overlap = set(train_df["sha256"]) & set(validation_df["sha256"])
    assert len(overlap) == 0

    print(
        f"Fold {fold}: "
        f"trening = {len(train_df)}, "
        f"validacija = {len(validation_df)}"
    )

    print("  Validacione klase:", get_class_distribution(validation_df))

    loader = create_dataloader(
        dataframe=validation_df,
        batch_size=8,
        image_size=160,
        training=False,
        num_workers=0
    )

    images, labels = next(iter(loader))

    assert images.shape == (8, 3, 160, 160)
    assert labels.shape == (8,)

print("\nPROVERA NEZAVISNOG TEST SKUPA")

test_loader = create_dataloader(
    dataframe=independent_test,
    batch_size=8,
    image_size=160,
    training=False,
    num_workers=0
)

test_images, test_labels = next(iter(test_loader))

assert test_images.shape == (8, 3, 160, 160)

print("Prvi testni batch:", tuple(test_images.shape))
print("Broj testnih fotografija:", len(independent_test))

print("\nSVE PROVERE SU USPESNO ZAVRSENE.")
