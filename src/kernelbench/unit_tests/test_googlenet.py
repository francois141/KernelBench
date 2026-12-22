"""Regression tests for both Level 3 versions of the Inception block."""

from pathlib import Path
from runpy import run_path

import pytest
import torch
from torch import nn

LEVEL3 = Path(__file__).resolve().parents[3] / "KernelBench" / "level3"


@pytest.mark.parametrize(
    "filename, block_name",
    [
        ("6_GoogleNetInceptionModule.py", "Model"),
        ("7_GoogleNetInceptionV1.py", "InceptionModule"),
    ],
)
@torch.no_grad()
def test_inception_rectifies_reductions_and_branch_outputs(filename, block_name):
    block = run_path(str(LEVEL3 / filename))[block_name](1, 2, 1, 2, 1, 2, 2)
    for layer in block.modules():
        if isinstance(layer, nn.Conv2d):
            # Each reduction produces -1. Without its ReLU, the next negative
            # filter turns it into an extra +1 on both output channels.
            layer.weight.fill_(-1)
            layer.bias.copy_(torch.tensor([-1.0, 1.0])[:layer.out_channels])

    output = block(torch.zeros(1, 1, 1, 1))
    expected = torch.tensor([0.0, 1.0] * 4).view(1, 8, 1, 1)
    torch.testing.assert_close(output, expected)
