"""Regression test for the Level 3 MobileNetV2 inverted residual blocks."""

from pathlib import Path
from runpy import run_path

import torch


@torch.no_grad()
def test_mobilenet_v2_adds_input_only_on_shape_preserving_blocks():
    level3 = Path(__file__).resolve().parents[3] / "KernelBench" / "level3"
    source = run_path(str(level3 / "20_MobileNetV2.py"))
    model = source["Model"](*source["get_init_inputs"]()).eval()

    skips = 0
    for block in model.features[3:20]:
        # Make the linear projection a constant, so we can distinguish
        # a residual sum from either the input or the projection alone.
        projection = block[-1]
        projection.weight.zero_()
        projection.bias.fill_(2)
        x = torch.full((1, block[0].in_channels, 4, 4), -3.0)
        y = block(x)
        if y.shape == x.shape:
            skips += 1
            torch.testing.assert_close(y, x + 2)
        else:
            torch.testing.assert_close(y, torch.full_like(y, 2))

    assert skips == 10
