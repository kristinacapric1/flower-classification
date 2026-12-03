"""Zbirne tabele i grafikoni iz sacuvanih rezultata (bez ponovnog obucavanja).

Pokretanje:
    python scripts/analyze_results.py

Tabele:     artifacts/analysis/*.csv
Grafikoni:  artifacts/figures/results/*.png
Ako postoje rezultati scripts/evaluate_test.py, prave se i grafikoni za test skup.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flower_classifier import analysis as A  # noqa: E402


TABLE_DIR = PROJECT_ROOT / "artifacts" / "analysis"
FIG_DIR = PROJECT_ROOT / "artifacts" / "figures" / "results"


def save(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Grafikon:", path.relative_to(PROJECT_ROOT))


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    detail = A.load_fold_results()
    histories = A.load_histories()

    summary = A.summarize_configurations(detail)
    dynamics = A.training_dynamics(histories, detail)
    f1_by_class = A.per_class_f1_table()
    roc_pr = A.roc_pr_table()
    best, second = summary.sort_values("macro_f1_mean", ascending=False).index[:2]
    significance = A.paired_test(detail, best, second)

    summary.to_csv(TABLE_DIR / "cv_summary.csv")
    dynamics.to_csv(TABLE_DIR / "training_dynamics.csv")
    f1_by_class.to_csv(TABLE_DIR / "per_class_f1.csv")
    roc_pr.to_csv(TABLE_DIR / "roc_pr_auc.csv")
    detail.pivot(index="configuration", columns="fold", values="macro_f1").reindex(A.CONFIGS) \
        .to_csv(TABLE_DIR / "macro_f1_by_fold.csv")
    (TABLE_DIR / "paired_test.json").write_text(json.dumps(significance, indent=2), encoding="utf-8")

    for config in (best, second):
        probabilities, targets = A.load_out_of_fold(config)
        A.per_class_metrics(targets, probabilities.argmax(1)).to_csv(TABLE_DIR / f"per_class_{config}.csv")

    save(A.plot_f1_by_fold(detail), "01_macro_f1_by_fold")
    save(A.plot_learning_curves(histories), "02_learning_curves_loss")
    save(A.plot_validation_f1_curves(histories), "03_validation_macro_f1")
    save(A.plot_confusion_grid(), "04_confusion_matrices_cv")
    save(A.plot_per_class_f1(f1_by_class), "05_per_class_f1")
    save(A.plot_roc_pr_all(), "06_roc_pr_all_configs")
    probabilities, targets = A.load_out_of_fold(best)
    save(A.plot_roc_pr_per_class(probabilities, targets, f"{A.CONFIG_IDS[best]} {best} — validacija (out-of-fold)"),
         "07_roc_pr_per_class_best")
    save(A.plot_resources(summary), "08_resources")
    save(A.plot_tradeoff(summary), "09_f1_vs_inference")

    test = A.load_test_results()
    if test is not None:
        probabilities, targets = A.load_test_ensemble(best)
        save(A.plot_confusion_single(targets, probabilities.argmax(1),
                                     f"Test skup (n = {len(targets)}): {A.CONFIG_IDS[best]} {best}, ansambl 5 foldova"),
             "10_confusion_test_best")
        save(A.plot_roc_pr_per_class(probabilities, targets,
                                     f"{A.CONFIG_IDS[best]} {best} — nezavisni test skup"),
             "11_roc_pr_test_best")
    else:
        print("Rezultati test skupa ne postoje (pokrenite scripts/evaluate_test.py).")

    if A.hparam_search_available():
        hp_by_fold, hp_summary, hp_tests = A.hparam_search_results()
        hp_summary.to_csv(TABLE_DIR / "hparam_summary.csv")
        hp_tests.to_csv(TABLE_DIR / "hparam_paired_tests.csv", index=False)
        save(A.plot_hparam_search(hp_by_fold), "12_hparam_search_learning_rate")
    else:
        print("Rezultati pretrage hiperparametara ne postoje (pokrenite scripts/run_hparam_search.py).")

    print("\nZBIRNI REZULTATI (5-fold CV):")
    print(summary[["id", "accuracy_mean", "macro_f1_mean", "macro_f1_std", "rank_macro_f1"]].round(4).to_string())
    print(f"\nUpareni test {best} vs {second}: t = {significance['t_statistic']:.3f}, "
          f"p = {significance['t_p_value']:.3f}")
    print(f"\nTabele: {TABLE_DIR}")


if __name__ == "__main__":
    main()
