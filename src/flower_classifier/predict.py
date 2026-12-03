"""Ucitavanje sacuvanog checkpoint-a i klasifikacija nove fotografije."""

from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image, ImageOps

from flower_classifier.configs import get_experiment
from flower_classifier.data import CLASS_NAMES, get_transforms
from flower_classifier.models import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "final_runs" / "resnet18_finetune" / "fold_1" / "best_model.pth"
)


def load_classifier(checkpoint_path=DEFAULT_CHECKPOINT, device="cpu"):
    """Ponovo gradi arhitekturu iz naziva konfiguracije i ucitava sacuvane tezine.

    ImageNet tezine se ne preuzimaju (pretrained=False), jer checkpoint vec
    sadrzi sve parametre obucenog modela.
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint nije pronadjen: {checkpoint_path}")

    # Checkpoint je napravljen u ovom projektu (pored tezina sadrzi i metrike),
    # pa se ucitava sa weights_only=False.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = replace(get_experiment(checkpoint["configuration"]), pretrained=False)
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    class_names = list(checkpoint.get("class_names", CLASS_NAMES))

    return model, config, class_names, checkpoint


def prepare_image(image, image_size):
    """EXIF orijentacija, RGB i ista validaciona transformacija kao u obucavanju."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)

    image = ImageOps.exif_transpose(image).convert("RGB")
    _, validation_transform = get_transforms(image_size=image_size)

    return validation_transform(image).unsqueeze(0)


def predict_image(image, model, config, class_names, device="cpu"):
    """Vraca listu (klasa, verovatnoca) sortiranu od najverovatnije klase."""
    tensor = prepare_image(image, config.image_size).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

    ranking = sorted(
        zip(class_names, probabilities.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )

    return ranking
