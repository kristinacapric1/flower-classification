"""Optimizacija hiperparametara: pretraga stope ucenja za resnet18_finetune.

Najbolja konfiguracija iz unakrsne validacije (resnet18_finetune, lr = 1e-4)
ponovo se obucava sa lr = 3e-4 i lr = 3e-5 na istih 5 foldova, sa istim
seed-ovima, augmentacijom i early stopping-om. Tako se dobija pretraga po
mrezi od tri vrednosti stope ucenja (3e-5, 1e-4, 3e-4), uparena po foldovima.
Svako pokretanje se loguje u MLflow (eksperiment Flower_Classification).

Pokretanje (10 obucavanja, oko 3-4 sata na CPU):
    python scripts/run_hparam_search.py

Nastavak prekinutog pokretanja (preskace zavrsene foldove):
    python scripts/run_hparam_search.py --resume

Samo zbirna tabela iz vec zavrsenih pokretanja:
    python scripts/run_hparam_search.py --summary-only
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flower_classifier.analysis import FOLDS, hparam_search_results  # noqa: E402
from flower_classifier.configs import get_hparam_search  # noqa: E402
from flower_classifier.utils import save_environment  # noqa: E402


OUTPUT_FOLDER = "hparam_search"


def run_all(args):
    configs = list(get_hparam_search())
    log_dir = PROJECT_ROOT / "artifacts" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "hparam_search.log"

    environment = save_environment(PROJECT_ROOT / "artifacts" / OUTPUT_FOLDER / "environment.json")
    total = len(configs) * len(FOLDS)

    print(f"Pretraga stope ucenja: {len(configs)} vrednosti x {len(FOLDS)} foldova = {total} obucavanja")
    print(f"Okruzenje: Python {environment['python_version']}, torch {environment['packages']['torch']}, "
          f"uredjaj {environment['device']}")
    print(f"Log: {log_path}\n")

    completed = 0
    with log_path.open("a", encoding="utf-8") as log:
        for config in configs:
            for fold in FOLDS:
                target = PROJECT_ROOT / "artifacts" / OUTPUT_FOLDER / config / f"fold_{fold}"
                if args.resume and (target / "summary.json").exists() and (target / "best_model.pth").exists():
                    completed += 1
                    print(f"[{completed}/{total}] PRESKOCENO (vec zavrseno): {config}, fold {fold}")
                    continue

                heading = f"\n===== {config} | fold {fold} | {completed + 1}/{total} =====\n"
                print(heading, flush=True)
                log.write(heading)
                log.flush()

                command = [
                    sys.executable, str(PROJECT_ROOT / "scripts" / "run_fold.py"),
                    "--config", config,
                    "--fold", str(fold),
                    "--epochs", "15",
                    "--batch-size", "32",
                    "--patience", "4",
                    "--min-delta", "0.001",
                    "--output-folder", OUTPUT_FOLDER,
                ]
                process = subprocess.Popen(
                    command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                )
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()

                if process.wait() != 0:
                    print(f"\nGRESKA: {config}, fold {fold}. Detalji su u logu: {log_path}")
                    sys.exit(1)

                completed += 1

    print(f"\nPretraga je zavrsena: {completed}/{total}.")


def main():
    parser = argparse.ArgumentParser(description="Pretraga stope ucenja za resnet18_finetune.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    if not args.summary_only:
        run_all(args)

    by_fold, summary, tests = hparam_search_results()
    output_dir = PROJECT_ROOT / "artifacts" / OUTPUT_FOLDER
    by_fold.to_csv(output_dir / "hparam_results_by_fold.csv", index=False)
    summary.to_csv(output_dir / "hparam_summary.csv")
    tests.to_csv(output_dir / "hparam_paired_tests.csv", index=False)

    print("\nREZULTATI PRETRAGE (5-fold CV, ResNet18 fine-tune):")
    printable = summary.round(4)
    printable["learning_rate"] = summary["learning_rate"].map(lambda value: f"{value:.0e}")
    print(printable.to_string())
    print("\nUpareni t-test u odnosu na lr = 1e-4:")
    print(tests.round(4).to_string(index=False))
    print(f"\nNajbolja stopa ucenja po Macro-F1: {summary['macro_f1_mean'].idxmax()}")
    print(f"Rezultati: {output_dir}")


if __name__ == "__main__":
    main()
