"""E1 - ResNet18 (owner: Person B).

Built from basic PyTorch layers (no torchvision.models) and trained from scratch
(random init, no pretrained weights), following He et al., 2016 (ResNet-18, Table 1).

Layer names follow torchvision's ResNet18 so tests/test_resnet18.py can check this
implementation against it (same parameter shapes and same output for the same weights).

Input 128x128 (configs/default.yaml): the standard stem (conv 7x7 stride 2 + maxpool)
reduces 128 -> 32, then layer1..layer4 give 32 -> 32 -> 16 -> 8 -> 4.
The total stride is 32, the same as MobileNetV2 (E2), so both models see the
same input and end with a 4x4 feature map.

E1b - resnet18_custom: the same network with a stem for small images.
EuroSAT tiles are 64x64, upscaled to 128. The standard stem shrinks them to 32x32
before layer1 and throws away detail. The custom stem is one conv 3x3 stride 2 and
no maxpool: 128 -> 64, so layer1..layer4 work at 64 -> 32 -> 16 -> 8 (the native
resolution). Same blocks and almost the same parameters, about 4x the compute.
"""
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """Residual block: out = ReLU(F(x) + shortcut(x)), F = conv3x3-BN-ReLU-conv3x3-BN."""

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        # shortcut: identity when shapes match, otherwise 1x1 conv + BN (projection)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)  # F(x) + x


class ResNet18(nn.Module):
    """stem -> 4 stages x 2 BasicBlock -> global avg pool -> Linear(512, num_classes)."""

    def __init__(self, num_classes=10, zero_init_residual=True, small_input=False):
        super().__init__()
        if small_input:
            # E1b stem: 128 -> 64 (conv 3x3 stride 2), no maxpool
            self.conv1 = nn.Conv2d(3, 64, 3, 2, 1, bias=False)
        else:
            # standard stem: 128 -> 64 (conv 7x7 stride 2) -> 32 (maxpool)
            self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity() if small_input else nn.MaxPool2d(3, 2, 1)
        # sizes for a 128x128 input: standard stem / small_input stem
        self.layer1 = self._make_layer(64, 64, stride=1)     # 32x32 / 64x64
        self.layer2 = self._make_layer(64, 128, stride=2)    # 16x16 / 32x32
        self.layer3 = self._make_layer(128, 256, stride=2)   # 8x8   / 16x16
        self.layer4 = self._make_layer(256, 512, stride=2)   # 4x4   / 8x8
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)
        self._init_weights(zero_init_residual)

    @staticmethod
    def _make_layer(in_ch, out_ch, stride, num_blocks=2):
        # first block may downsample (stride 2); the rest keep the size
        blocks = [BasicBlock(in_ch, out_ch, stride)]
        blocks += [BasicBlock(out_ch, out_ch, 1) for _ in range(num_blocks - 1)]
        return nn.Sequential(*blocks)

    def _init_weights(self, zero_init_residual):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # last BN of each block starts at gamma = 0, so every block starts as an
        # identity mapping; this helps training from scratch (Goyal et al., 2017)
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.zeros_(m.bn2.weight)

    def forward_features(self, x):
        """Feature map of layer4: (B, 512, 4, 4) for 128x128 input, (B, 512, 8, 8) with
        small_input. Used for Grad-CAM."""
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)

    def forward(self, x):
        x = torch.flatten(self.avgpool(self.forward_features(x)), 1)
        return self.fc(x)  # logits


def build_resnet18(num_classes=10, pretrained=False):
    """Signature used by src/models/__init__.py (get_model)."""
    if pretrained:
        raise ValueError("E1 is trained from scratch: set train.pretrained: false "
                         "in configs/default.yaml")
    return ResNet18(num_classes=num_classes)


def build_resnet18_custom(num_classes=10, pretrained=False):
    """E1b: ResNet18 with the small-image stem (conv 3x3 stride 2, no maxpool)."""
    if pretrained:
        raise ValueError("E1b is trained from scratch: set train.pretrained: false "
                         "in configs/default.yaml")
    return ResNet18(num_classes=num_classes, small_input=True)
