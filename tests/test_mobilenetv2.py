"""Checks for E2 (MobileNetV2) and E3 (MobileNetV2 + SE). Run from the repo root:

    python tests/test_mobilenetv2.py

Downloads the ImageNet weights once (~14 MB). Prints OK when every check passes.
"""
import math
import os
import sys

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models.mobilenetv2 import InvertedResidual

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import get_model  # noqa: E402
from src.models.mobilenetv2 import SEBlock, build_mobilenetv2_se  # noqa: E402

E2_PARAMS = 2_236_682   # results/benchmark_*.csv
NUM_CLASSES = 10


def count(model):
    return sum(p.numel() for p in model.parameters())


def blocks(model):
    return [(i, m) for i, m in enumerate(model.features) if isinstance(m, InvertedResidual)]


def check_weight_names(e2, e3):
    """(a) names match torchvision; ImageNet weights are really loaded."""
    ref = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1).state_dict()
    sd2, sd3 = e2.state_dict(), e3.state_dict()
    assert set(sd2) == set(ref), "E2 keys differ from torchvision"
    assert set(ref) <= set(sd3), "E3 lost some torchvision keys"
    extra = set(sd3) - set(ref)
    assert extra, "E3 has no SE weights"
    for k, v in ref.items():
        if k.startswith("classifier.1"):
            assert sd2[k].shape[0] == NUM_CLASSES and sd3[k].shape[0] == NUM_CLASSES
            continue
        assert torch.equal(sd2[k], v), f"E2 pretrained weight not loaded: {k}"
        assert torch.equal(sd3[k], v), f"E3 pretrained weight not loaded: {k}"
    # every extra key belongs to an SE block, and no SE key exists in E2
    se_names = {n for n, m in e3.named_modules() if isinstance(m, SEBlock)}
    assert all(any(k.startswith(n + ".") for n in se_names) for k in extra)
    # a fresh (pretrained=False) model loads the checkpoint strictly, as evaluate.py does
    get_model("mobilenetv2", NUM_CLASSES, pretrained=False).load_state_dict(sd2)
    get_model("mobilenetv2_se", NUM_CLASSES, pretrained=False).load_state_dict(sd3)


def check_linear_bottleneck(model):
    """(b) project 1x1 conv + BN, no activation after it."""
    for i, b in blocks(model):
        proj, bn = b.conv[-2], b.conv[-1]
        assert isinstance(proj, nn.Conv2d) and proj.kernel_size == (1, 1), f"features.{i}"
        assert isinstance(bn, nn.BatchNorm2d), f"features.{i}"
        # nothing in the block runs after the BN of the projection
        assert not any(isinstance(m, (nn.ReLU, nn.ReLU6)) for m in list(b.conv)[-2:])
        # and the depthwise part really is depthwise and ends with ReLU6
        dw = b.conv[-3]
        assert dw[0].groups == dw[0].in_channels == dw[0].out_channels, f"features.{i}"
        assert isinstance(dw[2], nn.ReLU6)


def check_skip(model):
    """(c) skip only when stride == 1 and in_channels == out_channels."""
    n_skip = 0
    for i, b in blocks(model):
        dw = b.conv[-3][0]
        inp =(b.conv[0][0] if isinstance(b.conv[0], nn.Sequential) else b.conv[0]).in_channels
        expected = dw.stride == (1, 1) and inp == b.out_channels
        assert b.use_res_connect == expected, f"features.{i}"
        n_skip += expected
    # MobileNetV2 (t,c,n,s table): 17 blocks, 10 with skip
    assert len(blocks(model)) == 17 and n_skip == 10, n_skip


def check_se(e3, reduction=16):
    """(d) SE after depthwise, before project, only in features.11-17, reduction 16, near identity."""
    for i, b in blocks(e3):
        dw = b.conv[-3]
        ses = [m for m in b.modules() if isinstance(m, SEBlock)]
        if 11 <= i <= 17:
            assert len(ses) == 1 and dw[-1] is ses[0], f"SE not right after depthwise in features.{i}"
            c = dw[0].out_channels
            assert ses[0].fc1.out_channels == c // reduction and ses[0].fc2.out_channels == c
            assert b.conv[-2].in_channels == c   # next layer is the projection
        else:
            assert not ses, f"unexpected SE in features.{i}"
    se = next(m for m in e3.modules() if isinstance(m, SEBlock))
    x = torch.randn(2, se.fc1.in_channels, 8, 8)
    y = se(x)
    assert torch.allclose(y, x * (1 / (1 + math.exp(-3))), atol=1e-6), "SE init is not ~identity"


def check_forward(model):
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 128, 128))
    assert out.shape == (2, NUM_CLASSES)


def check_gradients(e3):
    """SE weights must receive gradient (fc2 at once, fc1 after fc2 moves away from 0)."""
    e3.train()
    loss = e3(torch.randn(4, 3, 128, 128)).logsumexp(1).mean()
    loss.backward()
    se = next(m for m in e3.modules() if isinstance(m, SEBlock))
    assert se.fc2.weight.grad is not None and se.fc2.weight.grad.abs().sum() > 0
    e3.zero_grad()


def main():
    torch.manual_seed(0)
    e2 = get_model("mobilenetv2", NUM_CLASSES, pretrained=True)
    e3 = get_model("mobilenetv2_se", NUM_CLASSES, pretrained=True)

    check_weight_names(e2, e3)
    for m in (e2, e3):
        check_linear_bottleneck(m)
        check_skip(m)
        check_forward(m)
    check_se(e3)
    check_gradients(e3)

    p2, p3 = count(e2), count(e3)
    assert p2 == E2_PARAMS, p2
    p3_r4 = count(build_mobilenetv2_se(NUM_CLASSES, pretrained=False, reduction=4))
    print(f"E2 mobilenetv2    params: {p2:,}")
    print(f"E3 mobilenetv2_se params: {p3:,}  (+{p3 - p2:,}, +{(p3 - p2) / p2:.1%})")
    print(f"   SE reduction 4 would be: {p3_r4:,}  (+{p3_r4 - p2:,}, +{(p3_r4 - p2) / p2:.1%})")
    print("OK")


if __name__ == "__main__":
    main()
