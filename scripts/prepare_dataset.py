from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image
import hashlib
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "flower_photos"
OUTPUT_DIR = ROOT / "artifacts" / "data_preparation"

CLASSES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset nije pronađen: {DATA_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    unreadable = []
    total = 0

    print("Pregledam fotografije i računam SHA-256...")

    for class_name in CLASSES:
        class_dir = DATA_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(f"Nedostaje folder klase: {class_dir}")

        for path in sorted(class_dir.iterdir()):
            if not path.is_file():
                continue

            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            total += 1

            try:
                with Image.open(path) as image:
                    image.verify()

                with Image.open(path) as image:
                    width, height = image.size
                    image_format = image.format

                record = {
                    "path": path.relative_to(DATA_DIR).as_posix(),
                    "class": class_name,
                    "width": width,
                    "height": height,
                    "format": image_format,
                    "sha256": sha256_file(path),
                    "status": "",
                    "reason": ""
                }

                groups[record["sha256"]].append(record)

            except Exception as error:
                unreadable.append({
                    "path": path.relative_to(DATA_DIR).as_posix(),
                    "class": class_name,
                    "status": "excluded",
                    "reason": f"unreadable: {type(error).__name__}: {error}"
                })

    accepted = []
    excluded = []

    for file_hash, records in groups.items():
        records = sorted(records, key=lambda item: item["path"])
        labels = {record["class"] for record in records}

        if len(labels) > 1:
            for record in records:
                record["status"] = "excluded"
                record["reason"] = "cross_class_duplicate_label_conflict"
                excluded.append(record)

        elif len(records) > 1:
            accepted.append(records[0])
            records[0]["status"] = "accepted"
            records[0]["reason"] = "unique_representative"

            for record in records[1:]:
                record["status"] = "excluded"
                record["reason"] = "exact_duplicate_same_class"
                excluded.append(record)

        else:
            records[0]["status"] = "accepted"
            records[0]["reason"] = "unique_image"
            accepted.append(records[0])

    excluded.extend(unreadable)

    accepted.sort(key=lambda item: (item["class"], item["path"]))
    excluded.sort(key=lambda item: (item["class"], item["path"]))

    fields = [
        "path", "class", "width", "height",
        "format", "sha256", "status", "reason"
    ]

    def write_csv(filename, rows):
        with (OUTPUT_DIR / filename).open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write_csv("accepted_manifest.csv", accepted)
    write_csv("excluded_manifest.csv", excluded)
    write_csv("complete_manifest.csv", accepted + excluded)

    class_counts = Counter(item["class"] for item in accepted)
    exclusion_counts = Counter(item["reason"] for item in excluded)

    summary = {
        "original_image_files": total,
        "readable_unique_images": len(accepted),
        "excluded_images": len(excluded),
        "class_counts": dict(sorted(class_counts.items())),
        "exclusion_reasons": dict(sorted(exclusion_counts.items())),
        "dataset_path": str(DATA_DIR),
        "original_images_modified": False
    }

    with (OUTPUT_DIR / "preparation_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\nPRIPREMA SKUPA ZAVRŠENA")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nIzveštaji su sačuvani u: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
