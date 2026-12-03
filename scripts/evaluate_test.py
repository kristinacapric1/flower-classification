"""Evaluacija sacuvanih modela na nezavisnom test skupu (550 fotografija).

Test skup nije koriscen ni za obucavanje, ni za izbor epohe, ni za izbor
konfiguracije. Za svaku konfiguraciju i svaki fold ucitava se best_model.pth
i racunaju se metrike na test skupu. Dodatno se racuna i ansambl pet fold-modela
(usrednjavanje verovatnoca, soft voting).

Pokretanje (svih 6 konfiguracija x 5 foldova, nekoliko minuta na CPU):
    python scripts/evaluate_test.py

Samo jedna konfiguracija:
    python scripts/evaluate_test.py --configs resnet18_finetune
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flower_classifier.analysis import CONFIGS, FOLDS, per_class_metrics
from flower_classifier.configs import get_hparam_search
from flower_classifier.data import CLASS_NAMES, create_dataloader, load_manifest
from flower_classifier.engine import DEVICE, calculate_metrics, evaluate_model
from flower_classifier.predict import load_classifier
from flower_classifier.utils import save_environment, set_seed


RUNS_DIR = PROJECT_ROOT / "artifacts" / "final_runs"
HPARAM_DIR = PROJECT_ROOT / "artifacts" / "hparam_search"
HPARAM_CONFIGS = list(get_hparam_search())
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "test_evaluation"
TEST_MANIFEST = PROJECT_ROOT / "artifacts" / "experiment_data" / "independent_test.csv"


def ranking_metrics(targets, probabilities):
    onehot = np.eye(len(CLASS_NAMES))[targets]
    return {
        "macro_auc": roc_auc_score(onehot, probabilities, average="macro"),
        "macro_ap": average_precision_score(onehot, probabilities, average="macro"),
    }


def evaluate_run(config_name, fold, test_df, batch_size):
    runs_dir = HPARAM_DIR if config_name in HPARAM_CONFIGS else RUNS_DIR
    checkpoint_path = runs_dir / config_name / f"fold_{fold}" / "best_model.pth"
    model, config, class_names, checkpoint = load_classifier(checkpoint_path, device=DEVICE)

    if class_names != CLASS_NAMES:
        raise ValueError(f"Redosled klasa u checkpoint-u se razlikuje: {class_names}")

    loader = create_dataloader(
        test_df,
        batch_size=batch_size,
        image_size=config.image_size,
        training=False,
        num_workers=0,
    )

    result = evaluate_model(model, loader, nn.CrossEntropyLoss())
    targets = result["targets"].astype(int)
    probabilities = result["probabilities"]

    run_dir = OUTPUT_DIR / config_name / f"fold_{fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "test_probabilities.npy", probabilities)
    np.save(run_dir / "test_targets.npy", targets)

    row = {
        "configuration": config_name,
        "fold": fold,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "test_loss": result["loss"],
        **result["metrics"],
        **ranking_metrics(targets, probabilities),
        "inference_time_per_image_ms": result["inference_time_per_image_ms"],
        "inference_images_per_second": result["inference_images_per_second"],
    }

    with open(run_dir / "summary.json", "w", encoding="utf-8") as file:
        json.dump(row, file, indent=4, ensure_ascii=False, default=float)

    return row


def merge_with_existing(new_rows, filename, evaluated_configs):
    """Zadrzava ranije rezultate drugih konfiguracija (npr. pri evaluaciji samo jedne)."""
    path = OUTPUT_DIR / filename
    if not path.exists():
        return new_rows
    old_rows = pd.read_csv(path)
    old_rows = old_rows[~old_rows["configuration"].isin(evaluated_configs)]
    return pd.concat([old_rows, new_rows], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Evaluacija modela na nezavisnom test skupu.")
    parser.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS + HPARAM_CONFIGS)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    set_seed(42)
    torch.set_grad_enabled(False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    environment = save_environment(OUTPUT_DIR / "environment.json")

    test_df = load_manifest(TEST_MANIFEST)
    print(f"Nezavisni test skup: {len(test_df)} fotografija")
    print(f"Uredjaj: {DEVICE} | torch {environment['packages']['torch']}")

    rows = []
    total = len(args.configs) * len(FOLDS)

    for config_name in args.configs:
        for fold in FOLDS:
            row = evaluate_run(config_name, fold, test_df, args.batch_size)
            rows.append(row)
            print(f"[{len(rows):2d}/{total}] {config_name:<24} fold {fold} | "
                  f"acc {row['accuracy']:.4f} | macro-F1 {row['macro_f1']:.4f} | "
                  f"AUC {row['macro_auc']:.4f}")

    by_fold = merge_with_existing(pd.DataFrame(rows), "test_results_by_fold.csv", args.configs)
    by_fold.to_csv(OUTPUT_DIR / "test_results_by_fold.csv", index=False)

    summary_rows = []
    for config_name in args.configs:
        part = by_fold[by_fold["configuration"] == config_name]

        probabilities, targets = [], None
        for fold in FOLDS:
            run_dir = OUTPUT_DIR / config_name / f"fold_{fold}"
            probabilities.append(np.load(run_dir / "test_probabilities.npy"))
            targets = np.load(run_dir / "test_targets.npy").astype(int)
        ensemble_probabilities = np.mean(probabilities, axis=0)
        ensemble_predictions = ensemble_probabilities.argmax(axis=1)

        ensemble_metrics = calculate_metrics(targets, ensemble_predictions)
        ensemble_ranking = ranking_metrics(targets, ensemble_probabilities)

        summary_rows.append({
            "configuration": config_name,
            "accuracy_mean": part["accuracy"].mean(),
            "accuracy_std": part["accuracy"].std(ddof=1),
            "macro_f1_mean": part["macro_f1"].mean(),
            "macro_f1_std": part["macro_f1"].std(ddof=1),
            "macro_auc_mean": part["macro_auc"].mean(),
            "ensemble_accuracy": ensemble_metrics["accuracy"],
            "ensemble_macro_f1": ensemble_metrics["macro_f1"],
            "ensemble_macro_auc": ensemble_ranking["macro_auc"],
            "ensemble_macro_ap": ensemble_ranking["macro_ap"],
        })

        per_class = per_class_metrics(targets, ensemble_predictions)
        per_class.to_csv(OUTPUT_DIR / f"per_class_ensemble_{config_name}.csv")

    summary = merge_with_existing(pd.DataFrame(summary_rows), "test_summary.csv", args.configs)
    summary.to_csv(OUTPUT_DIR / "test_summary.csv", index=False)

    pd.set_option("display.width", 160)
    print("\nREZULTATI NA NEZAVISNOM TEST SKUPU")
    print(summary.round(4).to_string(index=False))
    print(f"\nRezultati su sacuvani u: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
