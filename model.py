"""
model.py
========
Defines the EfficientNet-B0-based deepfake classifier used throughout the
project (train.py, predict.py, load_model.py, gradcam.py).

Design notes
------------
- We use torchvision's `efficientnet_b0` with ImageNet-pretrained weights as
  the backbone, and replace the final classification layer with a small
  custom head suited to binary (real/fake) classification.
- The model outputs raw logits of shape (batch, 2). Softmax is applied
  downstream (predict.py) to obtain probabilities — this is standard
  practice since `nn.CrossEntropyLoss` expects raw logits during training.
- `features` (the convolutional backbone) is exposed as a named attribute so
  that gradcam.py can hook into `model.backbone.features[-1]` (the final
  conv block) for Grad-CAM without needing to know internal implementation
  details of torchvision's EfficientNet class.
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

import config


class DeepfakeDetector(nn.Module):
    """
    EfficientNet-B0 backbone + custom binary classification head.

    Attributes
    ----------
    backbone : nn.Module
        The full torchvision EfficientNet-B0 module (features + avgpool),
        with its own `classifier` replaced by nn.Identity() so that we can
        insert our own head and still access `backbone.features` directly
        for Grad-CAM.
    classifier : nn.Sequential
        Custom classification head mapping the 1280-dim EfficientNet-B0
        feature vector to `num_classes` logits.
    """

    # EfficientNet-B0's final feature dimension (before the original 1000-way
    # ImageNet classifier). This is an architectural constant of B0.
    BACKBONE_OUT_FEATURES = 1280

    def __init__(self, num_classes: int = config.NUM_CLASSES, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()

        if pretrained:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        else:
            weights = None

        self.backbone = efficientnet_b0(weights=weights)

        # torchvision's EfficientNet classifier is:
        #   nn.Sequential(nn.Dropout(p, inplace=True), nn.Linear(1280, 1000))
        # We discard it entirely and replace with Identity so `backbone(x)`
        # returns the pooled 1280-dim feature vector directly.
        self.backbone.classifier = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(self.BACKBONE_OUT_FEATURES, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5, inplace=False),
            nn.Linear(256, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input batch of shape (B, 3, H, W), already normalized with
            ImageNet mean/std (see config.IMAGENET_MEAN / IMAGENET_STD).

        Returns
        -------
        torch.Tensor
            Raw logits of shape (B, num_classes). Apply softmax externally
            to obtain class probabilities.
        """
        features = self.backbone(x)          # (B, 1280)
        logits = self.classifier(features)    # (B, num_classes)
        return logits

    def get_conv_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the raw convolutional feature map (before global pooling),
        i.e. the output of `backbone.features`. Used by gradcam.py as a
        convenience if a direct forward pass through the conv stack alone
        is needed. Shape: (B, 1280, H', W').
        """
        return self.backbone.features(x)


def build_model(pretrained: bool = True) -> DeepfakeDetector:
    """
    Factory function that constructs a DeepfakeDetector and moves it to the
    device configured in config.py.
    """
    model = DeepfakeDetector(num_classes=config.NUM_CLASSES, pretrained=pretrained)
    model = model.to(config.DEVICE)
    return model


def save_model(model: nn.Module, path: str, extra: dict = None) -> None:
    """
    Saves model state_dict plus optional metadata (epoch, optimizer state,
    metrics, etc.) to `path`. Always saves state_dict (not the whole model
    object) — this is the recommended, version-robust PyTorch practice.
    """
    payload = {
        "model_state_dict": model.state_dict(),
        "model_name": config.MODEL_NAME,
        "num_classes": config.NUM_CLASSES,
        "class_names": config.CLASS_NAMES,
        "img_size": config.IMG_SIZE,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_model(path: str = config.MODEL_PATH, device: torch.device = None, pretrained_backbone: bool = False) -> DeepfakeDetector:
    """
    Loads a DeepfakeDetector from a checkpoint saved by `save_model`.

    Parameters
    ----------
    path : str
        Path to the .pth checkpoint file.
    device : torch.device, optional
        Device to load the model onto. Defaults to config.DEVICE.
    pretrained_backbone : bool
        Whether to initialize the backbone with ImageNet weights before
        loading the checkpoint's state_dict. Since the checkpoint overwrites
        all weights anyway, this is normally False (faster, no download
        needed) — but is kept as an option for architecture-only inspection.

    Returns
    -------
    DeepfakeDetector
        Model in eval() mode, on the target device.
    """
    device = device or config.DEVICE

    if not torch.cuda.is_available():
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    else:
        checkpoint = torch.load(path, map_location=device, weights_only=False)

    num_classes = checkpoint.get("num_classes", config.NUM_CLASSES)
    model = DeepfakeDetector(num_classes=num_classes, pretrained=pretrained_backbone)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    # Quick sanity check: build the model and run a dummy forward pass.
    m = build_model(pretrained=True)
    dummy = torch.randn(2, 3, config.IMG_SIZE, config.IMG_SIZE).to(config.DEVICE)
    out = m(dummy)
    print(f"Model: {config.MODEL_NAME} | Device: {config.DEVICE}")
    print(f"Output shape: {tuple(out.shape)} (expected: (2, {config.NUM_CLASSES}))")
    total_params = sum(p.numel() for p in m.parameters())
    trainable_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
