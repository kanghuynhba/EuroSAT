"""E2 - MobileNetV2 and E3 - MobileNetV2 + SE (owner: Person C).

E2: torchvision MobileNetV2 (ImageNet pretrained), last Linear -> num_classes.
E3: same model + Squeeze-and-Excitation (Hu et al., 2018) in the deep
    inverted residual blocks features.11-17, placed after the depthwise conv
    and before the linear 1x1 projection. Everything else is identical to E2.
"""
import torch.nn as nn
from torchvision import models
from torchvision.models.mobilenetv2 import InvertedResidual

SE_BLOCKS = range(11, 18)   # features.11 .. features.17 (stages c=96, 160, 320)
SE_REDUCTION = 16
SE_INIT_BIAS = 3.0          # sigmoid(3) ~= 0.953 -> SE starts close to identity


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
        # near-identity start so the pretrained features are not disturbed:
        # weights 0 -> every channel weight = sigmoid(3) ~= 0.95
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, SE_INIT_BIAS)

    def forward(self, x):
        s = self.gate(self.fc2(self.relu(self.fc1(self.pool(x)))))
        return x * s


def build_mobilenetv2(num_classes=10, pretrained=True):
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    # classifier = [Dropout, Linear(1280, 1000)] -> replace the Linear
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def build_mobilenetv2_se(num_classes=10, pretrained=True, reduction=SE_REDUCTION):
    model = build_mobilenetv2(num_classes=num_classes, pretrained=pretrained)
    for i in SE_BLOCKS:
        block = model.features[i]
        assert isinstance(block, InvertedResidual)
        # block.conv = [expand 1x1 (if t>1), depthwise 3x3 (Conv-BN-ReLU6), project 1x1, BN]
        # Appending SE to the depthwise Sequential puts it after ReLU6 and before the
        # projection, and keeps every torchvision weight name unchanged (SE only adds keys).
        depthwise = block.conv[-3]
        depthwise.append(SEBlock(depthwise.out_channels, reduction))
    return model
