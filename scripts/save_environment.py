"""Cuva verzije biblioteka, podatke o racunaru i Git commit u artifacts/environment.json.

Pokretanje:
    python scripts/save_environment.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flower_classifier.utils import save_environment


def main():
    info = save_environment()

    print("INFORMACIJE O OKRUZENJU")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"\nSacuvano u: {PROJECT_ROOT / 'artifacts' / 'environment.json'}")


if __name__ == "__main__":
    main()
