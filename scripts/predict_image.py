"""Klasifikacija jedne fotografije sacuvanim modelom.

Primer:
    python scripts/predict_image.py putanja/do/slike.jpg
    python scripts/predict_image.py slika.jpg --checkpoint artifacts/final_runs/mobilenetv2_finetune/fold_1/best_model.pth
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flower_classifier.predict import DEFAULT_CHECKPOINT, load_classifier, predict_image


LABELS_SR = {
    "daisy": "Bela rada",
    "dandelion": "Maslačak",
    "roses": "Ruža",
    "sunflowers": "Suncokret",
    "tulips": "Lala",
}


def main():
    parser = argparse.ArgumentParser(description="Klasifikacija jedne fotografije cveta.")
    parser.add_argument("image", help="Putanja do fotografije (JPG, PNG, WEBP).")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT),
                        help="Putanja do best_model.pth (podrazumevano ResNet18 fine-tune, fold 1).")
    args = parser.parse_args()

    model, config, class_names, checkpoint = load_classifier(args.checkpoint)
    ranking = predict_image(args.image, model, config, class_names)

    print(f"Model: {checkpoint['configuration']} (fold {checkpoint['fold']}, epoha {checkpoint['epoch']})")
    print(f"Fotografija: {args.image}\n")
    for class_name, probability in ranking:
        print(f"  {LABELS_SR.get(class_name, class_name):<10} {class_name:<11} {probability * 100:6.2f}%")

    best_class, best_probability = ranking[0]
    print(f"\nPredviđanje: {LABELS_SR.get(best_class, best_class)} ({best_probability * 100:.2f}%)")


if __name__ == "__main__":
    main()
