"""Provere analize: zbirne vrednosti se poklapaju sa sacuvanim rezultatima."""

import numpy as np
import pandas as pd
import pytest

from flower_classifier import analysis as A


@pytest.fixture(scope="module")
def detail():
    return A.load_fold_results()


def test_all_30_runs_present(detail):
    assert len(detail) == 30
    assert detail.groupby("configuration").size().eq(5).all()


def test_summary_matches_saved_configuration_summary(detail):
    summary = A.summarize_configurations(detail)
    saved = pd.read_csv(A.RUNS_DIR / "configuration_summary.csv").set_index("configuration")
    for column in ["accuracy_mean", "macro_f1_mean", "macro_f1_std"]:
        assert np.allclose(summary[column], saved.loc[summary.index, column])


def test_out_of_fold_covers_development_set():
    for config in A.CONFIGS:
        probabilities, targets = A.load_out_of_fold(config)
        assert probabilities.shape == (3116, 5)
        assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4)
        assert np.bincount(targets).tolist() == [538, 763, 544, 593, 678]


def test_out_of_fold_f1_matches_fold_results(detail):
    """Macro-F1 iz sacuvanih verovatnoca odgovara metrikama po foldu."""
    from sklearn.metrics import f1_score

    for config in A.CONFIGS:
        for fold in A.FOLDS:
            fold_dir = A.RUNS_DIR / config / f"fold_{fold}"
            probabilities = np.load(fold_dir / "validation_probabilities.npy")
            targets = np.load(fold_dir / "validation_targets.npy")
            f1 = f1_score(targets, probabilities.argmax(1), average="macro")
            saved = detail[(detail["configuration"] == config) & (detail["fold"] == fold)]["macro_f1"].iloc[0]
            assert f1 == pytest.approx(saved, abs=1e-6)


def test_best_configuration_by_cv(detail):
    summary = A.summarize_configurations(detail)
    assert summary["macro_f1_mean"].idxmax() == "resnet18_finetune"
