"""Tests for the self-built ResNet18 (E1).

    python -m tests.test_resnet18        (from the repo root)

torchvision is imported ONLY here, as a reference to check the implementation.
The model used for training (src/models/resnet18.py) does not use torchvision.models.
"""
import torch
import torch.nn as nn
import torchvision
from torch.utils.flop_counter import FlopCounterMode

from src.models import get_model
from src.models.resnet18 import BasicBlock, build_resnet18, build_resnet18_custom

torch.manual_seed(42)
IMG = 128


def test_output_and_feature_shapes():
    model = build_resnet18(10).eval()
    x = torch.randn(2, 3, IMG, IMG)
    assert model(x).shape == (2, 10)
    assert model.forward_features(x).shape == (2, 512, 4, 4)


def test_same_as_torchvision_reference():
    ours = build_resnet18(10).eval()
    ref = torchvision.models.resnet18(weights=None, num_classes=10).eval()
    ours_sd, ref_sd = ours.state_dict(), ref.state_dict()
    assert list(ours_sd) == list(ref_sd), "layer names differ from the reference"
    for k in ref_sd:
        assert ours_sd[k].shape == ref_sd[k].shape, k
    # same weights -> same output: the forward pass is the same computation
    ours.load_state_dict(ref_sd)
    x = torch.randn(4, 3, IMG, IMG)
    assert torch.allclose(ours(x), ref(x), atol=1e-5)


def test_param_count():
    n = sum(p.numel() for p in build_resnet18(10).parameters())
    assert n == 11_181_642, n


def test_residual_blocks():
    blocks = [m for m in build_resnet18(10).modules() if isinstance(m, BasicBlock)]
    assert len(blocks) == 8
    # projection shortcut only where the shape changes (first block of layer2..4)
    assert sum(b.downsample is not None for b in blocks) == 3


def test_zero_init_residual():
    for m in build_resnet18(10).modules():
        if isinstance(m, BasicBlock):
            assert torch.count_nonzero(m.bn2.weight) == 0


def test_registry_and_no_pretrained():
    assert isinstance(get_model("resnet18", 10, pretrained=False), nn.Module)
    try:
        get_model("resnet18", 10, pretrained=True)
    except ValueError:
        pass
    else:
        raise AssertionError("pretrained=True must be refused")


def test_can_overfit_one_batch():
    model = build_resnet18(10).train()
    x, y = torch.randn(16, 3, IMG, IMG), torch.randint(0, 10, (16,))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(30):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, loss.item()


def test_custom_stem():
    """E1b: conv 3x3 stride 2, no maxpool -> layer4 at 8x8; only conv1 changes."""
    model = build_resnet18_custom(10).eval()
    x = torch.randn(2, 3, IMG, IMG)
    assert model(x).shape == (2, 10)
    assert model.forward_features(x).shape == (2, 512, 8, 8)
    assert isinstance(model.maxpool, nn.Identity)
    assert model.conv1.weight.shape == (64, 3, 3, 3)
    n = sum(p.numel() for p in model.parameters())
    assert n == 11_181_642 - 64 * 3 * 7 * 7 + 64 * 3 * 3 * 3 == 11_173_962, n
    assert sum(b.downsample is not None for b in model.modules() if isinstance(b, BasicBlock)) == 3


def test_custom_registry_and_no_pretrained():
    assert isinstance(get_model("resnet18_custom", 10, pretrained=False), nn.Module)
    try:
        get_model("resnet18_custom", 10, pretrained=True)
    except ValueError:
        pass
    else:
        raise AssertionError("pretrained=True must be refused")


def gmacs(model):
    with FlopCounterMode(display=False) as fc:
        model.eval()(torch.randn(1, 3, IMG, IMG))
    return fc.get_total_flops() / 2e9


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print()
    for name, build in [("E1  resnet18       ", build_resnet18), ("E1b resnet18_custom", build_resnet18_custom)]:
        model = build(10)
        n = sum(p.numel() for p in model.parameters())
        print(f"{name} params {n:,} | {gmacs(model):.2f} GMACs per {IMG}x{IMG} image")
    print(f"All {len(tests)} tests passed.")
