"""E2 - MobileNetV2 and E3 - MobileNetV2 + SE (owner: Person C).

Built from basic PyTorch layers (no torchvision.models) and trained from scratch
(random init, no pretrained weights), following Sandler et al., 2018:
    E2: MobileNetV2, width 1.0, last Linear -> num_classes.
    E3: same network + Squeeze-and-Excitation (Hu et al., 2018) in the deep
        blocks features.11-17, after the depthwise conv and before the linear
        1x1 projection. Everything else is identical to E2.

Layer names follow torchvision's MobileNetV2 so tests can check this
implementation against it (tests/test_mobilenetv2.py).
"""
import torch
import torch.nn as nn

# (t, c, n, s): expansion, output channels, repeats, stride of the first block
CONFIG = [
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
]
SE_BLOCKS = range(11, 18)   # features.11 .. features.17 (stages c = 96, 160, 320)
SE_REDUCTION = 16
SE_INIT_BIAS = 3.0          # sigmoid(3) ~= 0.953 -> SE starts close to identity


class ConvBNReLU6(nn.Sequential):
    """Conv k x k (no bias) -> BatchNorm -> ReLU6."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, (kernel_size - 1) // 2,
                      groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )
        self.out_channels = out_ch


class SEBlock(nn.Module):
    """Squeeze (global avg pool) -> Excitation (FC-ReLU-FC-sigmoid) -> Scale."""

    def __init__(self, channels, reduction=SE_REDUCTION):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.fc1.weight, mode="fan_out")
        nn.init.zeros_(self.fc1.bias)
        # near-identity start: every channel weight = sigmoid(3) ~= 0.95
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, SE_INIT_BIAS)

    def forward(self, x):
        s = self.gate(self.fc2(self.relu(self.fc1(self.pool(x)))))
        return x * s


class InvertedResidual(nn.Module):
    """expand 1x1 (ReLU6) -> depthwise 3x3 (ReLU6) -> [SE] -> project 1x1 (linear)."""

    def __init__(self, inp, oup, stride, expand_ratio, use_se=False, reduction=SE_REDUCTION):
        super().__init__()
        assert stride in (1, 2)
        hidden = inp * expand_ratio
        self.use_res_connect = stride == 1 and inp == oup
        self.out_channels = oup

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU6(inp, hidden, kernel_size=1))
        depthwise = ConvBNReLU6(hidden, hidden, kernel_size=3, stride=stride, groups=hidden)
        if use_se:
            depthwise.append(SEBlock(hidden, reduction))   # after ReLU6, before projection
        layers += [
            depthwise,
            nn.Conv2d(hidden, oup, kernel_size=1, bias=False),   # linear bottleneck:
            nn.BatchNorm2d(oup),                                 # no activation here
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=10, use_se=False, reduction=SE_REDUCTION, dropout=0.2):
        super().__init__()
        rng = torch.get_rng_state()   # see _init_weights
        in_ch, last_ch = 32, 1280
        features = [ConvBNReLU6(3, in_ch, stride=2)]
        for t, c, n, s in CONFIG:
            for i in range(n):
                idx = len(features)
                features.append(InvertedResidual(in_ch, c, s if i == 0 else 1, t,
                                                 use_se=use_se and idx in SE_BLOCKS,
                                                 reduction=reduction))
                in_ch = c
        features.append(ConvBNReLU6(in_ch, last_ch, kernel_size=1))
        self.features = nn.Sequential(*features)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(last_ch, num_classes))
        self._init_weights(rng)

    def _init_weights(self, rng):
        """Random init (He et al. for conv). The RNG is rewound so that, for the same
        seed, E2 and E3 get identical weights in every shared layer and leave the global
        RNG in the same state: the only difference between them is the SE blocks."""
        torch.set_rng_state(rng)
        for m in self.modules():
            if any(m is p for se in self._se_blocks() for p in se.modules()):
                continue
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
        after_base = torch.get_rng_state()
        for se in self._se_blocks():
            se.reset_parameters()
        torch.set_rng_state(after_base)

    def _se_blocks(self):
        return [m for m in self.modules() if isinstance(m, SEBlock)]

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(x)


def _check_pretrained(pretrained):
    if pretrained:
        raise ValueError("MobileNetV2 is self-built and trained from scratch: "
                         "set train.pretrained: false in the config")


def build_mobilenetv2(num_classes=10, pretrained=False):
    _check_pretrained(pretrained)
    return MobileNetV2(num_classes=num_classes, use_se=False)


def build_mobilenetv2_se(num_classes=10, pretrained=False, reduction=SE_REDUCTION):
    _check_pretrained(pretrained)
    return MobileNetV2(num_classes=num_classes, use_se=True, reduction=reduction)
