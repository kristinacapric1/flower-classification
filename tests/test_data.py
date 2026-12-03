"""Provere podele podataka: stratifikacija, nepreklapanje i potpunost."""

from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]


@pytest.fixture(scope="module")
def accepted():
    return pd.read_csv(PROJECT_ROOT / "artifacts" / "data_preparation" / "accepted_manifest.csv")


@pytest.fixture(scope="module")
def development():
    return pd.read_csv(PROJECT_ROOT / "artifacts" / "experiment_data" / "development_folds.csv")


@pytest.fixture(scope="module")
def test_split():
    return pd.read_csv(PROJECT_ROOT / "artifacts" / "experiment_data" / "independent_test.csv")


def test_cleaned_dataset_size(accepted):
    assert len(accepted) == 3666
    assert set(accepted["class"]) == set(CLASS_NAMES)


def test_no_duplicate_files_after_cleaning(accepted):
    assert accepted["sha256"].is_unique
    assert accepted["path"].is_unique


def test_split_sizes(development, test_split):
    assert len(development) == 3116
    assert len(test_split) == 550


def test_no_overlap_between_development_and_test(development, test_split):
    assert not set(development["sha256"]) & set(test_split["sha256"])
    assert not set(development["path"]) & set(test_split["path"])


def test_every_accepted_image_used_exactly_once(accepted, development, test_split):
    used = pd.concat([development["path"], test_split["path"]])
    assert used.is_unique
    assert set(used) == set(accepted["path"])


def test_test_split_is_stratified(accepted, test_split):
    share = test_split["class"].value_counts() / accepted["class"].value_counts()
    assert share.between(0.14, 0.16).all()


def test_folds_are_complete_and_stratified(development):
    assert sorted(development["fold"].unique()) == [1, 2, 3, 4, 5]
    table = pd.crosstab(development["fold"], development["class"])
    # Stratifikacija: broj primera jedne klase razlikuje se medju foldovima najvise za 1.
    assert (table.max() - table.min()).max() <= 1


def test_split_is_reproducible(accepted, development, test_split):
    """Ponovljena podela sa istim seed-om daje isti testni skup."""
    from sklearn.model_selection import train_test_split

    _, test_again = train_test_split(
        accepted, test_size=0.15, random_state=42, stratify=accepted["class"]
    )
    assert set(test_again["path"]) == set(test_split["path"])
