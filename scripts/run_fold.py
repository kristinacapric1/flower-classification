import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flower_classifier.engine import train_one_fold


parser = argparse.ArgumentParser(
    description="Treniranje jednog Flower Classification eksperimenta."
)

parser.add_argument(
    "--config",
    required=True,
    help="Naziv konfiguracije."
)

parser.add_argument(
    "--fold",
    type=int,
    required=True,
    choices=[1, 2, 3, 4, 5]
)

parser.add_argument(
    "--epochs",
    type=int,
    default=None
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=None
)

parser.add_argument("--patience", type=int, default=4)
parser.add_argument("--min-delta", type=float, default=0.001)
parser.add_argument("--output-folder", default="final_runs")

args = parser.parse_args()

train_one_fold(
    config_name=args.config,
    fold=args.fold,
    epochs_override=args.epochs,
    batch_size_override=args.batch_size,
    early_stopping_patience=args.patience,
    early_stopping_min_delta=args.min_delta,
    output_folder=args.output_folder
)
