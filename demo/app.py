"""Demo (owner: Person B) - TODO.

Plan (section 9 of the proposal):
- upload an image (64x64 EuroSAT tile or any RGB image)
- show predicted label + top-k probabilities from BOTH resnet18 and mobilenetv2
- show inference time of each model
- if the image is from the test set, show the true label

Useful pieces already in the repo:
    from src.evaluate import load_checkpoint      # loads checkpoints/<model>_best.pt
    from src.dataset import get_transforms        # use get_transforms(128, train=False)

Run from the repo root:  python -m demo.app
"""
