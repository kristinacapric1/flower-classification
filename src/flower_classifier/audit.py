"""Ucitavanje, validacija, ciscenje i opisna obelezja skupa fotografija.

Funkcije ovog modula koriste se u Jupyter svesci notebooks/01_data_audit.ipynb.
Pravila ciscenja ista su kao u scripts/prepare_dataset.py, pa sveska moze da
proveri da li ponovo dobija isti prihvaceni skup (accepted_manifest.csv).
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "flower_photos"

CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def sha256_file(path):
    """SHA-256 otisak sadrzaja datoteke (otkriva potpune datotecne duplikate)."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def image_features(path):
    """Ucitava jednu fotografiju i racuna njena opisna obelezja.

    Fotografija se ispravlja prema EXIF orijentaciji i pretvara u RGB.
    Osvetljenost je srednja vrednost luminanse (0.299 R + 0.587 G + 0.114 B).
    """
    path = Path(path)

    with Image.open(path) as image:
        image_format = image.format
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        rgb.load()

    width, height = rgb.size
    pixels = np.asarray(rgb, dtype=np.float32)

    mean_r, mean_g, mean_b = pixels.reshape(-1, 3).mean(axis=0)
    brightness = 0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b

    return {
        "width": width,
        "height": height,
        "aspect_ratio": width / height,
        "megapixels": width * height / 1e6,
        "file_size_kb": path.stat().st_size / 1024,
        "format": image_format,
        "mean_r": float(mean_r),
        "mean_g": float(mean_g),
        "mean_b": float(mean_b),
        "brightness": float(brightness),
    }


def collect_inventory(data_dir=DATA_DIR, classes=CLASS_NAMES):
    """Prolazi kroz foldere klasa i pravi inventar svih fotografija.

    Za svaku datoteku belezi da li moze da se otvori; neispravne datoteke
    ostaju u inventaru sa readable=False i opisom greske.
    """
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Skup nije pronadjen: {data_dir}. "
            "Prvo pokrenite scripts/download_data.py"
        )

    rows = []

    for class_name in classes:
        class_dir = data_dir / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(f"Nedostaje folder klase: {class_dir}")

        for path in sorted(class_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            row = {
                "path": path.relative_to(data_dir).as_posix(),
                "class": class_name,
            }

            try:
                row.update(image_features(path))
                row["sha256"] = sha256_file(path)
                row["readable"] = True
                row["error"] = ""
            except Exception as error:
                row["readable"] = False
                row["error"] = f"{type(error).__name__}: {error}"

            rows.append(row)

    return pd.DataFrame(rows)


def clean_inventory(inventory):
    """Primenjuje pravila ciscenja i vraca (prihvaceni, iskljuceni) skup.

    Pravila (ista kao u scripts/prepare_dataset.py):
    1. necitljive datoteke se iskljucuju;
    2. potpuni duplikati unutar iste klase: zadrzava se prvi po putanji;
    3. potpuni duplikat koji se javlja u vise klasa (konflikt oznake):
       iskljucuju se sve kopije, jer se ne zna koja je oznaka tacna.
    """
    inventory = inventory.copy()
    inventory["status"] = "accepted"
    inventory["reason"] = "unique_image"

    unreadable = ~inventory["readable"]
    inventory.loc[unreadable, ["status", "reason"]] = ["excluded", "unreadable"]

    readable = inventory[~unreadable].sort_values("path")

    for _, group in readable.groupby("sha256"):
        if len(group) == 1:
            continue

        if group["class"].nunique() > 1:
            inventory.loc[group.index, ["status", "reason"]] = [
                "excluded",
                "cross_class_duplicate_label_conflict",
            ]
        else:
            inventory.loc[group.index[0], "reason"] = "unique_representative"
            inventory.loc[group.index[1:], ["status", "reason"]] = [
                "excluded",
                "exact_duplicate_same_class",
            ]

    accepted = inventory[inventory["status"] == "accepted"].reset_index(drop=True)
    excluded = inventory[inventory["status"] == "excluded"].reset_index(drop=True)

    return accepted, excluded


def describe_by_class(dataframe, columns):
    """Opisna statistika (srednja vrednost, std, min, medijana, max) po klasi."""
    return (
        dataframe.groupby("class")[columns]
        .agg(["mean", "std", "min", "median", "max"])
        .reindex(CLASS_NAMES)
    )
