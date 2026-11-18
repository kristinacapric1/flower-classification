from pathlib import Path
import hashlib
import tarfile
import requests
import certifi

URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
ARCHIVE = DATA_DIR / "flower_photos.tgz"
TARGET = DATA_DIR / "flower_photos"

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and any(TARGET.iterdir()):
        print(f"Skup već postoji: {TARGET}")
        return
    print("Preuzimanje skupa fotografija preko requests + certifi...")
    print(f"CA bundle: {certifi.where()}")
    try:
        with requests.get(URL, stream=True, timeout=(30, 180),
                         verify=certifi.where()) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            downloaded = 0
            with ARCHIVE.open("wb") as out:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        out.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            print(f"\rПреузето: {downloaded/total:.1%}", end="")
        print("\nПреузимање завршено.")
    except Exception:
        ARCHIVE.unlink(missing_ok=True)
        raise
    print("Распаковање архиве...")
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        # Reject archive members that attempt path traversal.
        root = DATA_DIR.resolve()
        for member in tar.getmembers():
            destination = (DATA_DIR / member.name).resolve()
            if root not in destination.parents and destination != root:
                raise RuntimeError(f"Неисправна путања у архиви: {member.name}")
        tar.extractall(DATA_DIR)
    if not TARGET.exists():
        raise FileNotFoundError(f"Архива није садржала очекивани директоријум: {TARGET}")
    print(f"Скуп је спреман: {TARGET}")

if __name__ == "__main__":
    main()
