"""Untrained Level 3 classifiers must discriminate inputs at benchmark tolerances."""

from pathlib import Path
from runpy import run_path

import pytest
import torch

LEVEL3 = Path(__file__).resolve().parents[3] / "KernelBench" / "level3"


@pytest.mark.parametrize("filename", [
    "10_ResNet101.py",
    "11_VGG16.py",
    "12_VGG19.py",
    "19_MobileNetV1.py",
    "20_MobileNetV2.py",
])
@torch.no_grad()
def test_classifier_rejects_repeated_logits(filename):
    source = run_path(str(LEVEL3 / filename))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = source["Model"](*source["get_init_inputs"]()).eval()
        torch.random.default_generator.manual_seed(137)
        x = source["get_inputs"]()[0][:2]
        if torch.cuda.is_available():
            model, x = model.cuda().half(), x.cuda().half()
        elif torch.backends.mps.is_available():
            model, x = model.to("mps").half(), x.to("mps").half()
        logits = model(x)

    assert logits.shape == (2, 1000)
    assert torch.isfinite(logits).all()
    # A kernel returning the first image's prediction for both inputs must
    # fail even with the wider FP16/BF16 correctness tolerance.
    assert not torch.allclose(logits[0], logits[1], atol=1e-2, rtol=1e-2)
