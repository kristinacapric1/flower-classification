"""Provere arhitektura: broj parametara i oblik izlaza za svih 6 konfiguracija."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from flower_classifier.configs import get_all_experiments  # noqa: E402
from flower_classifier.models import build_model, count_parameters  # noqa: E402


# Vrednosti zabelezene tokom izvrsavanja (summary.json / all_folds_results.csv).
EXPECTED_PARAMETERS = {
    "cnn_3blocks_baseline": (110_853, 110_853),
    "cnn_4blocks_strong_aug": (422_917, 422_917),
    "resnet18_frozen": (11_179_077, 2_565),
    "resnet18_finetune": (11_179_077, 11_179_077),
    "mobilenetv2_frozen": (2_230_277, 6_405),
    "mobilenetv2_finetune": (2_230_277, 2_230_277),
}


@pytest.mark.parametrize("name", list(EXPECTED_PARAMETERS))
def test_parameter_counts(name):
    # pretrained=False: arhitektura je ista, a ImageNet tezine nisu potrebne za proveru.
    config = replace(get_all_experiments()[name], pretrained=False)
    info = count_parameters(build_model(config))
    assert (info["total_parameters"], info["trainable_parameters"]) == EXPECTED_PARAMETERS[name]


@pytest.mark.parametrize("name", list(EXPECTED_PARAMETERS))
def test_output_shape(name):
    config = replace(get_all_experiments()[name], pretrained=False)
    model = build_model(config).eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, config.image_size, config.image_size))
    assert tuple(output.shape) == (2, 5)
