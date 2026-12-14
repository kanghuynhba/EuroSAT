"""E1 - ResNet18 (owner: Person B).

Minimal working version so the shared pipeline can be tested end to end.
B: keep the function name and signature, change the inside if needed.
"""
import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes=10, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    # replace the ImageNet head (1000 classes) with a 10-class head
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
