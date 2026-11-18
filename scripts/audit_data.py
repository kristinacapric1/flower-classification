from pathlib import Path
import json, hashlib
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "flower_photos"
OUT = ROOT / "artifacts" / "data_audit"
CLASSES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Nema skupa podataka: {DATA}. Prvo pokrenite scripts/download_data.py")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, bad = [], []
    for label in CLASSES:
        folder = DATA / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Nedostaje klasa: {folder}")
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            try:
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.load()
                    width, height = im.size
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                rows.append({"path": str(path.relative_to(DATA)), "class": label,
                             "width": width, "height": height,
                             "file_size_bytes": path.stat().st_size,
                             "sha256": digest})
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                bad.append({"path": str(path), "error": str(exc)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "image_inventory.csv", index=False, encoding="utf-8-sig")
    counts = df.groupby("class").size().reindex(CLASSES, fill_value=0).rename("count").reset_index()
    counts.to_csv(OUT / "class_counts.csv", index=False, encoding="utf-8-sig")
    duplicates = (df[df.duplicated("sha256", keep=False)]
                  .sort_values("sha256"))
    duplicates.to_csv(OUT / "duplicate_groups.csv", index=False, encoding="utf-8-sig")
    (OUT / "unreadable_files.json").write_text(json.dumps(bad, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "total_readable_images": int(len(df)),
        "unreadable_files": len(bad),
        "exact_duplicate_files_in_groups": int(len(duplicates)),
        "classes": {r["class"]: int(r["count"]) for _, r in counts.iterrows()},
        "dataset_path": str(DATA),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Izveštaji: {OUT}")

if __name__ == "__main__":
    main()
