import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

import torch

from flower_classifier.configs import get_all_experiments
from flower_classifier.models import build_model, count_parameters

print("TESTIRANJE SVIH ŠEST KONFIGURACIJA")
print("=" * 60)

for name, config in get_all_experiments().items():

    print(f"\nKonfiguracija: {name}")

    model = build_model(config)
    model.eval()

    test_input = torch.randn(
        2, 3, config.image_size, config.image_size
    )

    with torch.no_grad():
        output = model(test_input)

    parameters = count_parameters(model)

    assert output.shape == (2, 5), (
        f"Pogrešan oblik izlaza: {output.shape}"
    )

    print("Izlaz modela:", tuple(output.shape))
    print("Ukupno parametara:", parameters["total_parameters"])
    print("Parametara za treniranje:", parameters["trainable_parameters"])
    print("Zamrznutih parametara:", parameters["frozen_parameters"])
    print("Model uspešno testiran.")

print("\nSVIH ŠEST KONFIGURACIJA JE PROŠLO TEST.")
