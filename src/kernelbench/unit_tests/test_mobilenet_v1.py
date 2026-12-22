"""MobileNetV1 should accept smaller images and match its ReLU6 checkpoints."""

from pathlib import Path
from runpy import run_path

import torch
from torch import nn

LEVEL3 = Path(__file__).resolve().parents[3] / "KernelBench" / "level3"


@torch.no_grad()
def test_mobilenet_v1_caps_both_depthwise_and_pointwise_outputs():
    model = run_path(str(LEVEL3 / "19_MobileNetV1.py"))["Model"]().eval()
    # Drive each activation beyond six, including the stem.
    norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    assert sum(isinstance(layer, nn.ReLU6) for layer in model.modules()) == len(norms) == 27
    for norm in norms:
        norm.weight.zero_()
        norm.bias.fill_(8)

    x = torch.zeros(1, 3, 32, 32)
    for block in model.model[:-1]:
        for layer in block:
            x = layer(x)
            if isinstance(layer, (nn.ReLU, nn.ReLU6)):
                torch.testing.assert_close(x, torch.full_like(x, 6))


@torch.no_grad()
def test_mobilenet_v1_pools_the_entire_feature_map():
    model = run_path(str(LEVEL3 / "19_MobileNetV1.py"))["Model"]().eval()
    x = torch.rand(1, 3, 128, 256)
    expected = model.fc(model.model[:-1](x).mean(dim=(2, 3)))
    torch.testing.assert_close(model(x), expected)
