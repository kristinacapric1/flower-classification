from pathlib import Path
import hashlib
import requests
import certifi

DESTINATION = Path("artifacts/pretrained")
DESTINATION.mkdir(parents=True, exist_ok=True)

WEIGHTS = {
    "resnet18-f37072fd.pth": {
        "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "sha256_prefix": "f37072fd"
    },
    "mobilenet_v2-7ebf99e0.pth": {
        "url": "https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth",
        "sha256_prefix": "7ebf99e0"
    }
}

session = requests.Session()

for filename, info in WEIGHTS.items():
    destination = DESTINATION / filename

    if destination.exists():
        print(f"\nProvera postojeceg fajla: {filename}")
    else:
        print(f"\nPreuzimanje: {filename}")

        response = session.get(
            info["url"],
            stream=True,
            timeout=(20, 180),
            verify=certifi.where()
        )
        response.raise_for_status()

        temporary = destination.with_suffix(".download")

        with open(temporary, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

        temporary.replace(destination)

    digest = hashlib.sha256(destination.read_bytes()).hexdigest()

    if not digest.startswith(info["sha256_prefix"]):
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 provera nije prosla za {filename}: {digest}"
        )

    print("SHA256 provera: USPESNA")
    print("Velicina:", round(destination.stat().st_size / (1024 * 1024), 2), "MB")

print("\nSVE TEZINE SU PREUZETE I PROVERENE.")
