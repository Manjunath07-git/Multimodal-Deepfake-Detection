"""
train.py
========
Production training script for the EfficientNet-B0 deepfake classifier.

Usage
-----
    python train.py
    python train.py --epochs 20 --batch-size 32 --lr 5e-5
    python train.py --resume            # resume from last checkpoint

Dataset layout expected (already provided, NOT re-split by this script):
    dataset/Train/real/*.jpg
    dataset/Train/fake/*.jpg
    dataset/Test/real/*.jpg
    dataset/Test/fake/*.jpg

Features
--------
- EfficientNet-B0 backbone (ImageNet-pretrained) via model.py
- Separate train/val transform pipelines (augmentation only on train)
- AdamW optimizer with weight decay
- ReduceLROnPlateau LR scheduler (reduces LR when val loss plateaus)
- Early stopping (stops training if val loss doesn't improve for N epochs)
- Best-model checkpointing (models/deepfake_model.pth) based on val accuracy
- Last-epoch checkpoint for resuming interrupted training
- tqdm progress bars for both train and val loops
- Training/validation loss & accuracy curves saved as PNG
- Full logging to both console and logs/train.log
- CPU/GPU auto-detection (from config.py), with CPU-specific tuning
"""

import argparse
import os
import time
from typing import Tuple

import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for headless/CPU training
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from tqdm import tqdm

import config
import utils
from model import build_model, save_model

logger = utils.get_logger("train", log_file="train.log")


# ==========================================================================
# DATA LOADING
# ==========================================================================
def build_dataloaders(
    batch_size: int,
    num_workers: int,
    data_root: str = config.DATASET_DIR,
) -> Tuple[DataLoader, DataLoader, ImageFolder, ImageFolder]:
    """
    Builds train/val DataLoaders from the pre-split dataset/Train and
    dataset/Test directories using torchvision's ImageFolder, which expects
    the exact `<root>/<class_name>/*.jpg` layout already present in this
    project's dataset.

    ImageFolder assigns class indices alphabetically, so with subfolders
    "fake" and "real": fake -> 0, real -> 1. This matches config.CLASS_NAMES.
    """
    train_dir = os.path.join(data_root, "Train")
    test_dir = os.path.join(data_root, "Test")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"Training directory not found: {train_dir}\n"
            f"Expected structure: <data-root>/Train/real/, <data-root>/Train/fake/"
        )
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(
            f"Test directory not found: {test_dir}\n"
            f"Expected structure: <data-root>/Test/real/, <data-root>/Test/fake/"
        )

    train_transform = utils.get_train_transforms()
    val_transform = utils.get_val_transforms()

    train_dataset = ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = ImageFolder(root=test_dir, transform=val_transform)

    if train_dataset.classes != config.CLASS_NAMES:
        logger.warning(
            f"ImageFolder class order {train_dataset.classes} differs from "
            f"config.CLASS_NAMES {config.CLASS_NAMES}. Using ImageFolder's order; "
            f"downstream prediction code that relies on config.CLASS_NAMES must match."
        )

    pin_memory = config.DEVICE.type == "cuda"

    # Celeb-DF contains substantially more fake than real face frames.  A
    # weighted sampler gives each class an equal chance of appearing in every
    # epoch, preventing the model from learning that "fake" is the safest
    # default answer.  This is particularly important for real-world videos
    # that may not have the same source/compression characteristics as the
    # Celeb-DF fake videos.
    class_counts = torch.bincount(torch.tensor(train_dataset.targets), minlength=len(train_dataset.classes))
    sample_weights = torch.tensor(
        [1.0 / class_counts[label].item() for label in train_dataset.targets],
        dtype=torch.double,
    )
    train_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )

    return train_loader, val_loader, train_dataset, val_dataset


# ==========================================================================
# EARLY STOPPING
# ==========================================================================
class EarlyStopping:
    """
    Stops training when validation loss has not improved by at least
    `min_delta` for `patience` consecutive epochs.
    """

    def __init__(self, patience: int = config.EARLY_STOPPING_PATIENCE, min_delta: float = config.EARLY_STOPPING_MIN_DELTA):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Returns True if this epoch's val_loss is a new best."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False


# ==========================================================================
# TRAIN / VALIDATE ONE EPOCH
# ==========================================================================
def train_one_epoch(model, loader, criterion, optimizer, device, epoch, total_epochs) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Train]", unit="batch", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.GRAD_CLIP_NORM)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({
            "loss": f"{running_loss / total:.4f}",
            "acc": f"{100 * correct / total:.2f}%",
        })

    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, epoch, total_epochs) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Val]  ", unit="batch", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({
            "loss": f"{running_loss / total:.4f}",
            "acc": f"{100 * correct / total:.2f}%",
        })

    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


# ==========================================================================
# PLOTTING
# ==========================================================================
def plot_training_curves(history: dict, save_path: str) -> None:
    """Saves a 2-panel PNG: (1) loss curves, (2) accuracy curves."""
    epochs_range = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs_range, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs_range, history["val_loss"], label="Val Loss", marker="o", markersize=3)
    axes[0].set_title("Loss vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_range, history["train_acc"], label="Train Accuracy", marker="o", markersize=3)
    axes[1].plot(epochs_range, history["val_acc"], label="Val Accuracy", marker="o", markersize=3)
    axes[1].set_title("Accuracy vs. Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Deepfake Detector (EfficientNet-B0) Training History")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"Training curves saved to: {save_path}")


# ==========================================================================
# MAIN TRAINING LOOP
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(description="Train the EfficientNet-B0 deepfake detector.")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument(
        "--data-root",
        default=config.DATASET_DIR,
        help=("Dataset root containing Train/fake, Train/real, Test/fake and Test/real. "
              "Use dataset/VideoFrames after running prepare_video_dataset.py."),
    )
    parser.add_argument("--resume", action="store_true", help="Resume training from the last checkpoint.")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=2,
                         help="Number of initial epochs to train only the classifier head "
                              "with the backbone frozen (faster warmup, more stable on CPU).")
    args = parser.parse_args()

    utils.set_seed(config.RANDOM_SEED)

    logger.info("=" * 70)
    logger.info("MULTIMODAL DEEPFAKE DETECTION — TRAINING")
    logger.info("=" * 70)
    logger.info(f"Device: {config.DEVICE}")
    if config.DEVICE.type == "cpu":
        logger.info(f"CPU threads configured: {torch.get_num_threads()}")
    logger.info(f"Model: {config.MODEL_NAME} | Image size: {config.IMG_SIZE}")
    logger.info(f"Epochs: {args.epochs} | Batch size: {args.batch_size} | LR: {args.lr}")
    logger.info(f"Dataset root: {os.path.abspath(args.data_root)}")

    # ----------------------------------------------------------------
    # Data
    # ----------------------------------------------------------------
    train_loader, val_loader, train_ds, val_ds = build_dataloaders(
        args.batch_size, args.num_workers, args.data_root
    )
    logger.info(f"Train samples: {len(train_ds)} | Val (Test) samples: {len(val_ds)}")
    logger.info(f"Classes (ImageFolder order): {train_ds.classes} -> indices {train_ds.class_to_idx}")

    # ----------------------------------------------------------------
    # Model / Loss / Optimizer / Scheduler
    # ----------------------------------------------------------------
    model = build_model(pretrained=True)

    # The training sampler is class-balanced, so use an unweighted loss here.
    # Applying class weights as well would compensate for the imbalance twice.
    class_counts = _count_classes(train_ds)
    class_weights = _compute_class_weights(class_counts, train_ds.classes)
    logger.info(f"Class counts: {dict(zip(train_ds.classes, class_counts))}")
    logger.info(f"Sampling weights (used to balance training batches): {dict(zip(train_ds.classes, class_weights.tolist()))}")

    # label_smoothing=0.1 softens the training targets (e.g. instead of
    # training the model to output exactly [0, 1] for a "real" label, it
    # trains toward something like [0.05, 0.95]). This discourages the
    # model from becoming extremely overconfident on training-distribution
    # patterns, which empirically tends to improve behavior on inputs that
    # don't closely match the training data (e.g. images from a different
    # source/compression pipeline than the training set).
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE,
        min_lr=config.LR_SCHEDULER_MIN_LR,
    )
    early_stopping = EarlyStopping()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    start_epoch = 1
    best_val_acc = 0.0

    # ----------------------------------------------------------------
    # Resume from checkpoint if requested
    # ----------------------------------------------------------------
    if args.resume and os.path.exists(config.CHECKPOINT_PATH):
        logger.info(f"Resuming from checkpoint: {config.CHECKPOINT_PATH}")
        ckpt = torch.load(config.CHECKPOINT_PATH, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        history = ckpt.get("history", history)
        early_stopping.best_loss = ckpt.get("early_stopping_best_loss", float("inf"))
        early_stopping.counter = ckpt.get("early_stopping_counter", 0)
        logger.info(f"Resumed at epoch {start_epoch}, best_val_acc so far: {best_val_acc:.2f}%")

    # ----------------------------------------------------------------
    # Optional backbone freeze warmup (helps CPU training converge faster
    # by first only training the newly-initialized classifier head).
    # ----------------------------------------------------------------
    if args.freeze_backbone_epochs > 0 and start_epoch == 1:
        logger.info(f"Freezing backbone for the first {args.freeze_backbone_epochs} epoch(s) (head-only warmup).")
        _set_backbone_trainable(model, False)

    # ----------------------------------------------------------------
    # Training loop
    # ----------------------------------------------------------------
    total_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        if args.freeze_backbone_epochs > 0 and epoch == args.freeze_backbone_epochs + 1:
            logger.info("Unfreezing backbone — fine-tuning full network from now on.")
            _set_backbone_trainable(model, True)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE, epoch, args.epochs
        )
        val_loss, val_acc = validate_one_epoch(
            model, val_loader, criterion, config.DEVICE, epoch, args.epochs
        )

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        epoch_time = time.time() - epoch_start
        logger.info(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.2e} | Time: {utils.format_duration(epoch_time)}"
        )

        # ---- Best model saving (based on validation accuracy) ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_model(model, config.MODEL_PATH, extra={
                "epoch": epoch,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "class_to_idx": train_ds.class_to_idx,
            })
            logger.info(f"  -> New best model saved (val_acc={val_acc:.2f}%) to {config.MODEL_PATH}")

        # ---- Last-epoch checkpoint (for resuming) ----
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "history": history,
            "early_stopping_best_loss": early_stopping.best_loss,
            "early_stopping_counter": early_stopping.counter,
            "class_to_idx": train_ds.class_to_idx,
        }, config.CHECKPOINT_PATH)

        utils.save_json(history, config.TRAINING_HISTORY_PATH)

        # ---- Early stopping check ----
        is_best = early_stopping.step(val_loss)
        if early_stopping.should_stop:
            logger.info(
                f"Early stopping triggered at epoch {epoch} "
                f"(no val_loss improvement for {early_stopping.patience} epochs)."
            )
            break

    total_time = time.time() - total_start
    logger.info("=" * 70)
    logger.info(f"Training complete in {utils.format_duration(total_time)}")
    logger.info(f"Best validation accuracy: {best_val_acc:.2f}%")
    logger.info(f"Best model saved at: {config.MODEL_PATH}")
    logger.info("=" * 70)

    plot_path = os.path.join(config.PLOTS_DIR, "training_curves.png")
    plot_training_curves(history, plot_path)


# ==========================================================================
# HELPERS
# ==========================================================================
def _count_classes(dataset: ImageFolder) -> list:
    """Counts number of samples per class, in the order of dataset.classes."""
    counts = [0] * len(dataset.classes)
    for _, label in dataset.samples:
        counts[label] += 1
    return counts


def _compute_class_weights(class_counts: list, class_names: list) -> torch.Tensor:
    """
    Computes inverse-frequency class weights for CrossEntropyLoss, so that
    an imbalanced dataset (e.g. more fake than real samples) doesn't bias
    the model toward the majority class.
    """
    total = sum(class_counts)
    num_classes = len(class_counts)
    weights = [total / (num_classes * max(c, 1)) for c in class_counts]
    return torch.tensor(weights, dtype=torch.float32)


def _set_backbone_trainable(model, trainable: bool) -> None:
    """Freezes or unfreezes all parameters in the EfficientNet backbone
    (leaves the custom classifier head always trainable)."""
    for param in model.backbone.parameters():
        param.requires_grad = trainable


if __name__ == "__main__":
    main()
