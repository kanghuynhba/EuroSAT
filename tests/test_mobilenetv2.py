"""Checks for the self-built E2 (MobileNetV2) and E3 (MobileNetV2 + SE). From the repo root:

    python tests/test_mobilenetv2.py

No download needed. Prints OK when every check passes.
"""
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models import get_model  # noqa: E402
from src.models.mobilenetv2 import (InvertedResidual, SEBlock,  # noqa: E402
                                    build_mobilenetv2_se)

NUM_CLASSES = 10


def count(model):
    return sum(p.numel() for p in model.parameters())


def blocks(model):
    return [(i, m) for i, m in enumerate(model.features) if isinstance(m, InvertedResidual)]


def build(name, seed=42):
    torch.manual_seed(seed)
    return get_model(name, NUM_CLASSES, pretrained=False)


def check_self_built():
    """Model code does not use torchvision.models, and pretrained weights are refused."""
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "src", "models", "mobilenetv2.py"), encoding="utf-8").read()
    assert "torchvision" not in src.split('"""', 2)[2], "model code must not import torchvision"
    for name in ("mobilenetv2", "mobilenetv2_se"):
        try:
            get_model(name, NUM_CLASSES, pretrained=True)
        except ValueError:
            continue
        raise AssertionError(f"{name} accepted pretrained=True")


def check_same_as_reference(e2):
    """(a) Same architecture as the reference MobileNetV2 (torchvision, random init, test only):
    identical parameter names/shapes, and identical outputs once the weights are copied."""
    from torchvision.models import mobilenet_v2
    ref = mobilenet_v2(weights=None, num_classes=NUM_CLASSES)
    sd_ref, sd = ref.state_dict(), e2.state_dict()
    assert sd.keys() == sd_ref.keys(), set(sd) ^ set(sd_ref)
    assert all(sd[k].shape == sd_ref[k].shape for k in sd)
    e2.load_state_dict(sd_ref)
    e2.eval(), ref.eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        assert torch.allclose(e2(x), ref(x), atol=1e-5), "output differs from reference"


def check_linear_bottleneck(model):
    """(b) project 1x1 conv + BN with no activation after it; depthwise really is depthwise."""
    for i, b in blocks(model):
        proj, bn = b.conv[-2], b.conv[-1]
        assert isinstance(proj, nn.Conv2d) and proj.kernel_size == (1, 1), f"features.{i}"
        assert isinstance(bn, nn.BatchNorm2d), f"features.{i}"
        dw = b.conv[-3]
        assert dw[0].groups == dw[0].in_channels == dw[0].out_channels, f"features.{i}"
        assert isinstance(dw[2], nn.ReLU6)
    # functional check: a block output can be negative (no ReLU at the end)
    b = model.features[2].eval()
    with torch.no_grad():
        assert (b(torch.randn(1, 16, 8, 8)) < 0).any()


def check_skip(model):
    """(c) skip only when stride == 1 and in_channels == out_channels; 17 blocks, 10 with skip."""
    n_skip = 0
    for i, b in blocks(model):
        dw = b.conv[-3][0]
        inp = (b.conv[0][0] if isinstance(b.conv[0], nn.Sequential) else b.conv[0]).in_channels
        expected = dw.stride == (1, 1) and inp == b.out_channels
        assert b.use_res_connect == expected, f"features.{i}"
        n_skip += expected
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
            assert b.conv[-2].in_channels == c
        else:
            assert not ses, f"unexpected SE in features.{i}"
    se = next(m for m in e3.modules() if isinstance(m, SEBlock))
    x = torch.randn(2, se.fc1.in_channels, 8, 8)
    assert torch.allclose(se(x), x * (1 / (1 + math.exp(-3))), atol=1e-6), "SE init is not ~identity"


def check_fair_init():
    """Same seed -> E2 and E3 share every common weight, and the global RNG ends in the same state."""
    e2 = build("mobilenetv2")
    r2 = torch.rand(3)
    e3 = build("mobilenetv2_se")
    r3 = torch.rand(3)
    sd2, sd3 = e2.state_dict(), e3.state_dict()
    assert set(sd2) <= set(sd3)
    assert all(torch.equal(sd2[k], sd3[k]) for k in sd2), "E2/E3 shared weights differ"
    assert torch.equal(r2, r3), "building E3 changed the RNG stream"
    # but it is a real random init: another seed gives other weights
    assert not torch.equal(build("mobilenetv2", seed=1).state_dict()["features.0.0.weight"],
                           sd2["features.0.0.weight"])


def check_forward_backward(model):
    model.train()
    out = model(torch.randn(4, 3, 128, 128))
    assert out.shape == (4, NUM_CLASSES)
    out.logsumexp(1).mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    model.zero_grad()


def check_checkpoint_roundtrip(model, name):
    """evaluate.py builds the model with pretrained=False and loads the state_dict strictly."""
    get_model(name, NUM_CLASSES, pretrained=False).load_state_dict(model.state_dict())


def main():
    check_self_built()
    e2, e3 = build("mobilenetv2"), build("mobilenetv2_se")
    for m, name in ((e2, "mobilenetv2"), (e3, "mobilenetv2_se")):
        check_linear_bottleneck(m)
        check_skip(m)
        check_forward_backward(m)
        check_checkpoint_roundtrip(m, name)
    check_se(e3)
    check_fair_init()
    check_same_as_reference(build("mobilenetv2"))

    p2, p3 = count(e2), count(e3)
    assert p2 == 2_236_682, p2
    p3_r4 = count(build_mobilenetv2_se(NUM_CLASSES, reduction=4))
    print(f"E2 mobilenetv2    params: {p2:,}")
    print(f"E3 mobilenetv2_se params: {p3:,}  (+{p3 - p2:,}, +{(p3 - p2) / p2:.1%})")
    print(f"   SE reduction 4 would be: {p3_r4:,}  (+{p3_r4 - p2:,}, +{(p3_r4 - p2) / p2:.1%})")
    print("OK")


if __name__ == "__main__":
    main()
