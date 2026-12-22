"""
load_model.py
==============
Provides a cached, process-wide singleton loader for the trained
DeepfakeDetector model, used by predict.py, gradcam.py, and app.py.

Loading an EfficientNet-B0 checkpoint from disk takes a non-trivial amount
of time (weight deserialization + moving to device). Flask's app.py serves
many requests from a single long-running process, so the model must be
loaded exactly ONCE at process startup (or on first use) and then reused —
never reloaded per-request.

Public API
----------
get_model(path=None, force_reload=False) -> DeepfakeDetector
    Returns the cached model instance, loading it from disk on first call.

is_model_loaded() -> bool
    Whether the model has already been loaded into memory.

model_info() -> dict
    Metadata about the currently loaded checkpoint (epoch, val_acc, etc.),
    useful for a "model info" panel in the UI.
"""

import os
import threading
from typing import Optional

import torch

import config
from model import DeepfakeDetector, load_model as _load_model_from_checkpoint
import utils

logger = utils.get_logger("load_model")

_model_lock = threading.Lock()
_cached_model: Optional[DeepfakeDetector] = None
_cached_metadata: dict = {}
_cached_path: Optional[str] = None


def get_model(path: str = config.MODEL_PATH, force_reload: bool = False) -> DeepfakeDetector:
    """
    Returns a cached, eval-mode DeepfakeDetector instance. Thread-safe:
    uses a lock so concurrent Flask request threads don't race to load the
    model twice.

    Parameters
    ----------
    path : str
        Path to the .pth checkpoint. Defaults to config.MODEL_PATH.
    force_reload : bool
        If True, reloads from disk even if a model is already cached
        (useful after retraining, to hot-swap the model without restarting
        the Flask process).

    Returns
    -------
    DeepfakeDetector
        Loaded model, in eval() mode, on config.DEVICE.

    Raises
    ------
    FileNotFoundError
        If no checkpoint exists at `path`. The caller (app.py) should catch
        this and show a clear "model not trained yet" message rather than
        crashing.
    """
    global _cached_model, _cached_metadata, _cached_path

    with _model_lock:
        if _cached_model is not None and not force_reload and _cached_path == path:
            return _cached_model

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No trained model found at '{path}'. "
                f"Run `python train.py` first to train and save a model."
            )

        logger.info(f"Loading model checkpoint from: {path} (device={config.DEVICE})")
        checkpoint = torch.load(path, map_location=config.DEVICE, weights_only=False)

        model = DeepfakeDetector(num_classes=checkpoint.get("num_classes", config.NUM_CLASSES), pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(config.DEVICE)
        model.eval()

        _cached_model = model
        _cached_path = path
        _cached_metadata = {
            "model_name": checkpoint.get("model_name", config.MODEL_NAME),
            "class_names": checkpoint.get("class_names", config.CLASS_NAMES),
            "class_to_idx": checkpoint.get("class_to_idx"),
            "epoch": checkpoint.get("epoch"),
            "val_acc": checkpoint.get("val_acc"),
            "val_loss": checkpoint.get("val_loss"),
            "img_size": checkpoint.get("img_size", config.IMG_SIZE),
            "checkpoint_path": path,
            "device": str(config.DEVICE),
        }

        logger.info(
            f"Model loaded successfully. "
            f"Trained epoch={_cached_metadata['epoch']}, "
            f"val_acc={_cached_metadata['val_acc']}, "
            f"classes={_cached_metadata['class_names']}"
        )

        return _cached_model


def is_model_loaded() -> bool:
    return _cached_model is not None


def model_info() -> dict:
    """Returns metadata about the currently cached model checkpoint."""
    return dict(_cached_metadata)


def model_exists(path: str = config.MODEL_PATH) -> bool:
    """Checks whether a trained model checkpoint exists on disk, without loading it."""
    return os.path.exists(path)


if __name__ == "__main__":
    try:
        m = get_model()
        print("Model loaded successfully.")
        print("Metadata:", model_info())
        total_params = sum(p.numel() for p in m.parameters())
        print(f"Total parameters: {total_params:,}")
    except FileNotFoundError as e:
        print(str(e))
