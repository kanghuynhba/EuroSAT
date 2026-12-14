"""E2 - MobileNetV2 and E3 - MobileNetV2 + SE (owner: Person C).

build_mobilenetv2 is a minimal working version so the pipeline can be tested.
build_mobilenetv2_se is left for C (E3 is optional).
"""
import torch.nn as nn
from torchvision import models


def build_mobilenetv2(num_classes=10, pretrained=True):
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    # classifier = [Dropout, Linear(1280, 1000)] -> replace the Linear
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def build_mobilenetv2_se(num_classes=10, pretrained=True):
    # TODO (C): start from build_mobilenetv2(...) and insert SE blocks
    # into some of model.features[i]. Keep everything else the same as E2.
    raise NotImplementedError("E3 (MobileNetV2 + SE) is not implemented yet")
