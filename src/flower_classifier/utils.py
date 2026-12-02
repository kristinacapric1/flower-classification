"""Pomocne funkcije za reproduktivnost eksperimenata.

- set_seed: fiksiranje seed vrednosti za Python, NumPy i PyTorch
- get_environment_info: verzije biblioteka, operativni sistem, hardver i Git commit
- save_environment: cuvanje informacija o okruzenju u artifacts/environment.json
"""

import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]

KEY_PACKAGES = [
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "Pillow",
    "matplotlib",
    "seaborn",
    "mlflow",
    "streamlit",
    "jupyter",
]


def set_seed(seed=42):
    """Fiksira seed za sve generatore slucajnih brojeva."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit():
    """Vraca hes trenutnog Git commit-a ili None ako Git nije dostupan."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def get_package_versions(packages=None):
    """Vraca verzije kljucnih biblioteka instaliranih u okruzenju."""
    versions = {}

    for package in packages or KEY_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None

    return versions


def get_memory_gb():
    """Ukupna RAM memorija u GB (ako je psutil dostupan)."""
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        return None


def get_environment_info():
    """Skuplja informacije o okruzenju potrebne za reproduktivnost."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": get_memory_gb(),
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "git_commit": get_git_commit(),
        "packages": get_package_versions(),
    }


def save_environment(path=None):
    """Cuva informacije o okruzenju u JSON datoteku i vraca ih."""
    path = Path(path) if path else PROJECT_ROOT / "artifacts" / "environment.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    info = get_environment_info()

    with open(path, "w", encoding="utf-8") as file:
        json.dump(info, file, indent=4, ensure_ascii=False)

    return info
