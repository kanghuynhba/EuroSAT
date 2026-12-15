"""Model registry. train.py / evaluate.py / benchmark.py only call get_model(name).

To add a model: write a build function in its own file and add it to MODELS.
"""
from src.models.mobilenetv2 import build_mobilenetv2, build_mobilenetv2_se
from src.models.resnet18 import build_resnet18, build_resnet18_custom

MODELS = {
    "resnet18": build_resnet18,          # E1 (Person B)
    "resnet18_custom": build_resnet18_custom,  # E1b (Person B): small-image stem
    "mobilenetv2": build_mobilenetv2,    # E2 (Person C)
    "mobilenetv2_se": build_mobilenetv2_se,  # E3 (Person C, optional)
}


def get_model(name, num_classes=10, pretrained=True):
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(MODELS)}")
    return MODELS[name](num_classes=num_classes, pretrained=pretrained)
