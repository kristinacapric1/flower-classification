import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT / "src"))

from flower_classifier.utils import save_environment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    "cnn_3blocks_baseline",
    "cnn_4blocks_strong_aug",
    "resnet18_frozen",
    "resnet18_finetune",
    "mobilenetv2_frozen",
    "mobilenetv2_finetune",
]
FOLDS = [1, 2, 3, 4, 5]


def aggregate_results(output_folder):
    root = PROJECT_ROOT / "artifacts" / output_folder
    rows = []
    for config in CONFIGS:
        for fold in FOLDS:
            summary_path = root / config / f"fold_{fold}" / "summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"Nedostaje rezultat: {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            row = {
                "configuration": config,
                "fold": fold,
                "best_epoch": summary["best_epoch"],
                "epochs_completed": summary["epochs_completed"],
                "training_time_seconds": summary["training_time_seconds"],
                "inference_time_seconds": summary["inference_time_seconds"],
                "inference_time_per_image_ms": summary["inference_time_per_image_ms"],
                "inference_images_per_second": summary["inference_images_per_second"],
                "model_size_mb": summary["model_size_mb"],
                "total_parameters": summary["total_parameters"],
                "trainable_parameters": summary["trainable_parameters"],
            }
            row.update(summary["validation_metrics"])
            rows.append(row)

    detail = pd.DataFrame(rows)
    detail.to_csv(root / "all_folds_results.csv", index=False)

    metric_columns = [
        "accuracy", "macro_precision", "macro_recall", "macro_f1",
        "weighted_precision", "weighted_recall", "weighted_f1",
        "training_time_seconds", "inference_time_per_image_ms",
        "inference_images_per_second", "model_size_mb",
    ]
    aggregate_rows = []
    for config, group in detail.groupby("configuration", sort=False):
        item = {"configuration": config, "folds_completed": len(group)}
        for metric in metric_columns:
            item[f"{metric}_mean"] = group[metric].mean()
            item[f"{metric}_std"] = group[metric].std(ddof=1)
        aggregate_rows.append(item)

    aggregate = pd.DataFrame(aggregate_rows)
    aggregate.to_csv(root / "configuration_summary.csv", index=False)
    print("\\nZBIRNI REZULTATI:")
    print(aggregate[[
        "configuration", "folds_completed",
        "accuracy_mean", "macro_f1_mean", "macro_f1_std"
    ]].to_string(index=False))
    print(f"\\nRezultati su sacuvani u: {root}")
    return detail, aggregate


def main():
    parser = argparse.ArgumentParser(
        description="Automatsko zavrsno pokretanje Flower Classification eksperimenata."
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--resume", action="store_true",
                        help="Preskoci foldove koji vec imaju summary i sacuvan najbolji model.")
    args = parser.parse_args()

    output_folder = "final_runs"
    log_dir = PROJECT_ROOT / "artifacts" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "final_experiments.log"

    environment = save_environment()
    print(f"Okruzenje: Python {environment['python_version']}, "
          f"torch {environment['packages']['torch']}, "
          f"uredjaj {environment['device']}")
    print(f"Verzije biblioteka sacuvane u: {PROJECT_ROOT / 'artifacts' / 'environment.json'}")

    total = len(CONFIGS) * len(FOLDS)
    completed = 0
    print(f"Plan: {len(CONFIGS)} konfiguracija x {len(FOLDS)} foldova = {total} eksperimenata")
    print(f"Maksimalan broj epoha po eksperimentu: {args.epochs}")
    print(f"Early Stopping: patience={args.patience}, min_delta={args.min_delta}")
    print(f"Batch size: {args.batch_size}")
    print(f"Log: {log_path}")

    with log_path.open("a", encoding="utf-8") as log:
        for config in CONFIGS:
            for fold in FOLDS:
                target_dir = (
                    PROJECT_ROOT / "artifacts" / output_folder
                    / config / f"fold_{fold}"
                )
                summary_file = target_dir / "summary.json"
                model_file = target_dir / "best_model.pth"

                if args.resume and summary_file.exists() and model_file.exists():
                    completed += 1
                    print(f"[{completed}/{total}] PRESKOCENO (vec zavrseno): {config}, fold {fold}")
                    continue

                command = [
                    sys.executable, str(PROJECT_ROOT / "scripts" / "run_fold.py"),
                    "--config", config,
                    "--fold", str(fold),
                    "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--patience", str(args.patience),
                    "--min-delta", str(args.min_delta),
                    "--output-folder", output_folder,
                ]
                heading = f"\n===== {config} | fold {fold} | {completed + 1}/{total} =====\n"
                print(heading, flush=True)
                log.write(heading)
                log.flush()

                process = subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()

                return_code = process.wait()
                if return_code != 0:
                    print(f"\nGRESKA: {config}, fold {fold}. Prekidam seriju da se greska ne sakrije.")
                    print(f"Detalji su u logu: {log_path}")
                    sys.exit(return_code)

                completed += 1

    print(f"\nSvi eksperimenti su zavrseni: {completed}/{total}.")
    aggregate_results(output_folder)


if __name__ == "__main__":
    main()
