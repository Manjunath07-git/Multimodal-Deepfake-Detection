"""
config.py
=========
Central configuration module for the Multimodal Deepfake Detection System.

Every other module (train.py, predict.py, app.py, model.py, face_detector.py,
gradcam.py, utils.py, load_model.py) imports its constants from here. This is
the single source of truth for paths, hyperparameters, and runtime settings.

Keeping configuration centralized avoids inconsistencies (e.g. one file using
IMG_SIZE=224 and another using 256) which is one of the most common causes of
subtle, hard-to-debug bugs in ML pipelines.
"""

import os
import torch

# --------------------------------------------------------------------------
# BASE DIRECTORY
# --------------------------------------------------------------------------
# All paths are resolved relative to the directory this file lives in, so the
# project works regardless of the current working directory it's launched
# from (e.g. `python train.py` vs `python /full/path/to/train.py`).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# DATASET PATHS
# --------------------------------------------------------------------------
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "Train")
TEST_DIR = os.path.join(DATASET_DIR, "Test")

TRAIN_REAL_DIR = os.path.join(TRAIN_DIR, "real")
TRAIN_FAKE_DIR = os.path.join(TRAIN_DIR, "fake")
TEST_REAL_DIR = os.path.join(TEST_DIR, "real")
TEST_FAKE_DIR = os.path.join(TEST_DIR, "fake")

# Original labelled videos and face crops extracted from them.  Keeping these
# separate from the image dataset avoids accidentally mixing video frames into
# an image-only experiment.
VIDEO_SOURCE_DIR = os.path.join(DATASET_DIR, "VideoSources")
VIDEO_FRAME_DIR = os.path.join(DATASET_DIR, "VideoFrames")

# --------------------------------------------------------------------------
# MODEL / CHECKPOINT PATHS
# --------------------------------------------------------------------------
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "deepfake_model.pth")          # best model (final deliverable)
CHECKPOINT_PATH = os.path.join(MODELS_DIR, "checkpoint_last.pth")     # last-epoch checkpoint (resume training)
TRAINING_HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")

# --------------------------------------------------------------------------
# STATIC / UPLOAD / OUTPUT PATHS (Flask)
# --------------------------------------------------------------------------
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(STATIC_DIR, "uploads")
GRADCAM_DIR = os.path.join(STATIC_DIR, "gradcam")
FRAMES_TEMP_DIR = os.path.join(STATIC_DIR, "temp_frames")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

for _d in (UPLOAD_DIR, GRADCAM_DIR, FRAMES_TEMP_DIR, LOGS_DIR, PLOTS_DIR):
    os.makedirs(_d, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_CONTENT_LENGTH_MB = 100  # Flask MAX_CONTENT_LENGTH in megabytes

# --------------------------------------------------------------------------
# DEVICE CONFIGURATION (CPU / GPU AUTO-DETECTION)
# --------------------------------------------------------------------------
# The target machine has no NVIDIA GPU (integrated graphics only), but the
# codebase must still transparently support CUDA if it's ever run on a GPU
# machine (e.g. cloud deployment, lab PC, demo day upgrade).
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()  # automatic mixed precision only helps on CUDA

# torch.set_num_threads is tuned for CPU-bound training on a typical i7.
if DEVICE.type == "cpu":
    try:
        cpu_count = os.cpu_count() or 4
        torch.set_num_threads(max(1, cpu_count - 1))
    except Exception:
        pass

# --------------------------------------------------------------------------
# MODEL HYPERPARAMETERS
# --------------------------------------------------------------------------
MODEL_NAME = "efficientnet_b0"
NUM_CLASSES = 2
CLASS_NAMES = ["fake", "real"]   # index 0 = fake, index 1 = real (alphabetical, matches ImageFolder default)
LABEL_REAL = "real"
LABEL_FAKE = "fake"

IMG_SIZE = 224                # EfficientNet-B0's native input resolution
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# --------------------------------------------------------------------------
# TRAINING HYPERPARAMETERS
# --------------------------------------------------------------------------
BATCH_SIZE = 16                # conservative default for CPU-only training on 16GB RAM
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = min(4, os.cpu_count() or 2)

# LR scheduler (ReduceLROnPlateau)
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 3
LR_SCHEDULER_MIN_LR = 1e-7

# Early stopping
EARLY_STOPPING_PATIENCE = 7
EARLY_STOPPING_MIN_DELTA = 1e-4

# Gradient clipping (stabilizes CPU training with small batch sizes)
GRAD_CLIP_NORM = 1.0

# Reproducibility
RANDOM_SEED = 42

# --------------------------------------------------------------------------
# FACE DETECTION (MediaPipe)
# --------------------------------------------------------------------------
FACE_DETECTION_CONFIDENCE = 0.5
FACE_DETECTION_MODEL_SELECTION = 1     # 0 = short-range (<2m), 1 = full-range (better for varied photos/video)
FACE_CROP_MARGIN = 0.35                 # extra margin around detected face bbox, as fraction of box size
FACE_MIN_SIZE_PX = 40                   # ignore faces smaller than this (likely noise/false positive)

# --------------------------------------------------------------------------
# VIDEO PREDICTION
# --------------------------------------------------------------------------
VIDEO_FRAME_SAMPLE_RATE = 15    # analyze 1 out of every N frames
VIDEO_MAX_FRAMES = 60           # hard cap on frames analyzed per video (keeps CPU inference time bounded)
VIDEO_MIN_FRAMES_REQUIRED = 3   # minimum usable (face-containing) frames needed for a confident verdict

# --------------------------------------------------------------------------
# PREDICTION / DECISION THRESHOLDS
# --------------------------------------------------------------------------
DECISION_THRESHOLD = 0.5        # probability >= threshold => classified as REAL

# --------------------------------------------------------------------------
# GRAD-CAM
# --------------------------------------------------------------------------
# For EfficientNet-B0 (torchvision implementation), the last convolutional
# block before pooling is `features[-1]` (the final MBConv + Conv1x1+BN+SiLU
# stage). This is the standard target layer for Grad-CAM on EfficientNet.
GRADCAM_TARGET_LAYER = "features.8"
GRADCAM_ALPHA = 0.45             # heatmap overlay opacity

# --------------------------------------------------------------------------
# FLASK APP CONFIG
# --------------------------------------------------------------------------
FLASK_SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-in-production")
FLASK_DEBUG = os.environ.get("FLASK_DEBUG", "1") == "1"
FLASK_HOST = os.environ.get("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.environ.get("FLASK_PORT", "5000"))
