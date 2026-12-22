"""
utils.py
========
General-purpose utilities shared across the project:

- Video frame extraction (uniform sampling with a hard cap)
- Image preprocessing transforms (torchvision) shared between train/predict
- Confidence aggregation for multi-frame video predictions
- File/upload utilities (allowed extensions, safe filenames, cleanup)
- Logging setup

Keeping these here avoids duplicating logic between train.py, predict.py,
and app.py.
"""

import os
import io
import time
import uuid
import logging
import json
import subprocess
from typing import List, Tuple, Optional

import cv2
import numpy as np
from PIL import Image
import torch
import imageio_ffmpeg
from torchvision import transforms
from werkzeug.utils import secure_filename

import config


# ==========================================================================
# LOGGING
# ==========================================================================
def get_logger(name: str, log_file: Optional[str] = None, level=logging.INFO) -> logging.Logger:
    """
    Creates (or retrieves) a logger with a consistent format across the
    project. If `log_file` is given, logs are also written to that file
    inside config.LOGS_DIR, in addition to stdout.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        # Already configured (avoid duplicate handlers on repeated calls).
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        os.makedirs(config.LOGS_DIR, exist_ok=True)
        file_path = os.path.join(config.LOGS_DIR, log_file)
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ==========================================================================
# IMAGE TRANSFORMS (shared between training and inference)
# ==========================================================================
class RandomJPEGCompression:
    """
    Randomly re-encodes a PIL image through JPEG at a random quality level,
    simulating the repeated compression real-world images accumulate as
    they're downloaded, resized, re-uploaded, screenshotted, and shared
    across platforms (WhatsApp, social media, Google Images, etc.).

    Training data is typically a single clean, high-quality export from the
    source dataset — the model never sees this kind of quality degradation
    unless we simulate it. Without this, the model can partly key off
    "how clean/uncompressed does this image look" as a real/fake signal,
    which is exactly the kind of dataset-specific shortcut that fails to
    generalize to images pulled from the wild.

    Parameters
    ----------
    quality_range : Tuple[int, int]
        Min/max JPEG quality (1-100, lower = more compression artifacts).
    p : float
        Probability of applying compression to a given image. When not
        applied, the image passes through unchanged (some training
        examples should stay clean so the model doesn't *only* learn from
        degraded inputs).
    """

    def __init__(self, quality_range: Tuple[int, int] = (25, 85), p: float = 0.35):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if np.random.rand() > self.p:
            return img

        quality = int(np.random.randint(self.quality_range[0], self.quality_range[1] + 1))
        buffer = io.BytesIO()
        # Ensure RGB mode - JPEG doesn't support alpha channels (RGBA/P modes fail to save).
        rgb_img = img.convert("RGB") if img.mode != "RGB" else img
        rgb_img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


class RandomDownscaleUpscale:
    """
    Randomly downsamples then upsamples a PIL image back to its original
    size, simulating the resolution loss from images being resized down
    for web display/thumbnails and then viewed/re-uploaded at a mismatched
    resolution — another common real-world quality gap versus clean
    dataset images.
    """

    def __init__(self, scale_range: Tuple[float, float] = (0.4, 0.9), p: float = 0.25):
        self.scale_range = scale_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if np.random.rand() > self.p:
            return img

        w, h = img.size
        scale = float(np.random.uniform(self.scale_range[0], self.scale_range[1]))
        small_w, small_h = max(1, int(w * scale)), max(1, int(h * scale))
        downscaled = img.resize((small_w, small_h), Image.BILINEAR)
        return downscaled.resize((w, h), Image.BILINEAR)


def get_train_transforms() -> transforms.Compose:
    """
    Training-time transforms: includes data augmentation to improve
    generalization (random flips, rotation, color jitter, slight affine
    perturbation, simulated compression/resolution degradation) plus
    standard ImageNet normalization.

    The compression/downscale augmentations are applied on the PIL image
    BEFORE ToTensor/Normalize, since they operate on actual image bytes
    (JPEG re-encoding) or spatial resampling — not tensor operations.
    """
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.15),
        RandomJPEGCompression(quality_range=(25, 85), p=0.35),
        RandomDownscaleUpscale(scale_range=(0.4, 0.9), p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
    ])


def get_val_transforms() -> transforms.Compose:
    """
    Validation/test/inference-time transforms: deterministic resize +
    normalization only. No augmentation, since we want a stable, repeatable
    prediction for a given input.
    """
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])


def preprocess_face_for_model(face_bgr: np.ndarray) -> torch.Tensor:
    """
    Converts a cropped face (BGR numpy array, as returned by face_detector.py)
    into a normalized tensor ready for the model, using the same transform
    pipeline as validation/inference.

    Returns
    -------
    torch.Tensor
        Shape (3, IMG_SIZE, IMG_SIZE), NOT yet batched (caller should
        unsqueeze(0) or torch.stack a list of these).
    """
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(face_rgb)
    transform = get_val_transforms()
    return transform(pil_image)


# ==========================================================================
# VIDEO FRAME EXTRACTION
# ==========================================================================
def extract_frames(
    video_path: str,
    sample_rate: int = config.VIDEO_FRAME_SAMPLE_RATE,
    max_frames: int = config.VIDEO_MAX_FRAMES,
) -> List[np.ndarray]:
    """
    Extracts frames from a video by uniform sampling.

    Reads every `sample_rate`-th frame from the video, stopping once
    `max_frames` frames have been collected. This bounds both memory usage
    and CPU inference time regardless of video length.

    Parameters
    ----------
    video_path : str
        Path to the video file on disk.
    sample_rate : int
        Take 1 out of every `sample_rate` frames.
    max_frames : int
        Hard cap on the number of frames returned.

    Returns
    -------
    List[np.ndarray]
        List of frames in BGR format (as read by OpenCV).

    Raises
    ------
    IOError
        If the video file cannot be opened.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")

    frames = []
    frame_idx = 0

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # If the video is short, adapt the sample rate downward so we still
        # get a reasonable number of frames instead of just 1-2.
        effective_sample_rate = sample_rate
        if total_frames > 0:
            estimated_samples = total_frames // sample_rate
            if estimated_samples < config.VIDEO_MIN_FRAMES_REQUIRED and total_frames > 0:
                effective_sample_rate = max(1, total_frames // max(config.VIDEO_MIN_FRAMES_REQUIRED, 1))

        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % effective_sample_rate == 0:
                frames.append(frame)
            frame_idx += 1
    finally:
        cap.release()

    return frames


def get_video_metadata(video_path: str) -> dict:
    """
    Returns basic metadata about a video file: fps, frame_count, duration_sec,
    width, height. Useful for displaying video info in the UI.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = frame_count / fps if fps > 0 else 0.0
    finally:
        cap.release()

    return {
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": round(duration_sec, 2),
    }


# ==========================================================================
# CONFIDENCE AGGREGATION
# ==========================================================================
def aggregate_frame_predictions(frame_probs_real: List[float]) -> dict:
    """
    Aggregates per-frame "probability of REAL" scores from a video into a
    single final verdict.

    We use the mean probability across frames as the primary signal (robust
    to occasional noisy frames), and additionally report the fraction of
    frames individually classified as fake, plus min/max/std, so the UI can
    show a fuller picture (e.g. "18/20 frames flagged as fake").

    Parameters
    ----------
    frame_probs_real : List[float]
        Per-frame probability that the frame's face is REAL, each in [0, 1].

    Returns
    -------
    dict with keys:
        label : "real" | "fake"
        confidence : float (0-100), confidence in the *predicted label*
        mean_prob_real : float (0-1)
        std_prob_real : float
        num_frames_analyzed : int
        num_frames_flagged_fake : int
        fake_frame_ratio : float (0-1)
    """
    if not frame_probs_real:
        return {
            "label": config.LABEL_FAKE,
            "confidence": 0.0,
            "mean_prob_real": 0.0,
            "std_prob_real": 0.0,
            "num_frames_analyzed": 0,
            "num_frames_flagged_fake": 0,
            "fake_frame_ratio": 0.0,
        }

    probs = np.array(frame_probs_real, dtype=np.float64)
    mean_prob_real = float(np.mean(probs))
    std_prob_real = float(np.std(probs))

    num_frames = len(probs)
    num_fake_frames = int(np.sum(probs < config.DECISION_THRESHOLD))
    fake_ratio = num_fake_frames / num_frames

    is_real = mean_prob_real >= config.DECISION_THRESHOLD
    label = config.LABEL_REAL if is_real else config.LABEL_FAKE
    confidence = mean_prob_real * 100 if is_real else (1 - mean_prob_real) * 100

    return {
        "label": label,
        "confidence": round(confidence, 2),
        "mean_prob_real": round(mean_prob_real, 4),
        "std_prob_real": round(std_prob_real, 4),
        "num_frames_analyzed": num_frames,
        "num_frames_flagged_fake": num_fake_frames,
        "fake_frame_ratio": round(fake_ratio, 4),
    }


# ==========================================================================
# FILE / UPLOAD UTILITIES
# ==========================================================================
def allowed_file(filename: str) -> bool:
    """Returns True if the filename has an allowed image or video extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in config.ALLOWED_IMAGE_EXTENSIONS or ext in config.ALLOWED_VIDEO_EXTENSIONS


def get_file_type(filename: str) -> Optional[str]:
    """Returns 'image', 'video', or None based on the file extension."""
    if "." not in filename:
        return None
    ext = filename.rsplit(".", 1)[1].lower()
    if ext in config.ALLOWED_IMAGE_EXTENSIONS:
        return "image"
    if ext in config.ALLOWED_VIDEO_EXTENSIONS:
        return "video"
    return None


def generate_unique_filename(original_filename: str) -> str:
    """
    Generates a collision-safe, filesystem-safe filename by combining a
    timestamp, a short UUID, and the sanitized original name. This prevents
    both filename collisions and path-traversal / injection issues from
    user-supplied filenames.
    """
    safe_name = secure_filename(original_filename)
    if "." in safe_name:
        base, ext = safe_name.rsplit(".", 1)
    else:
        base, ext = safe_name, ""

    timestamp = int(time.time())
    short_uuid = uuid.uuid4().hex[:8]

    unique_base = f"{timestamp}_{short_uuid}_{base}"[:100]  # cap length
    return f"{unique_base}.{ext}" if ext else unique_base


def save_upload(file_storage, upload_dir: str = config.UPLOAD_DIR) -> Tuple[str, str]:
    """
    Saves a Flask `FileStorage` object to disk with a unique, safe filename.

    Returns
    -------
    Tuple[str, str]
        (absolute_path_on_disk, unique_filename)
    """
    os.makedirs(upload_dir, exist_ok=True)
    unique_filename = generate_unique_filename(file_storage.filename)
    dest_path = os.path.join(upload_dir, unique_filename)
    file_storage.save(dest_path)
    return dest_path, unique_filename


def make_video_browser_playable(video_path: str) -> str:
    """Create an H.264/AAC MP4 copy that modern browsers can play.

    OpenCV can analyze dataset videos encoded with MPEG-4 Part 2 (mp4v/FMP4),
    but Chrome commonly cannot play them in an HTML video element. The
    original upload is retained for analysis; this compatible copy is only
    used for display on the report page.
    """
    base, _ = os.path.splitext(video_path)
    playable_path = f"{base}_browser.mp4"
    if os.path.exists(playable_path) and os.path.getsize(playable_path) > 0:
        return playable_path

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", video_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "128k", playable_path,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not os.path.exists(playable_path):
        try:
            if os.path.exists(playable_path):
                os.remove(playable_path)
        except OSError:
            pass
        detail = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "unknown FFmpeg error"
        raise RuntimeError(f"Browser video conversion failed: {detail}")
    return playable_path


def cleanup_old_files(directory: str, max_age_seconds: int = 3600) -> int:
    """
    Deletes files in `directory` older than `max_age_seconds`. Intended to
    be called periodically (or on each new prediction request) to prevent
    the uploads/temp_frames folders from growing unbounded during a demo
    or long-running server session.

    Returns the number of files deleted.
    """
    if not os.path.isdir(directory):
        return 0

    now = time.time()
    deleted = 0
    for fname in os.listdir(directory):
        fpath = os.path.join(directory, fname)
        try:
            if os.path.isfile(fpath) and (now - os.path.getmtime(fpath)) > max_age_seconds:
                os.remove(fpath)
                deleted += 1
        except OSError:
            continue
    return deleted


# ==========================================================================
# JSON HISTORY HELPERS (used by train.py to persist training curves)
# ==========================================================================
def save_json(data: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ==========================================================================
# MISC
# ==========================================================================
def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Sets random seeds across python/numpy/torch for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_duration(seconds: float) -> str:
    """Formats a duration in seconds as 'Xm Ys' or 'Xh Ym Zs'."""
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
