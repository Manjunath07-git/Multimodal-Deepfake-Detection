"""
predict.py
==========
Unified prediction pipeline for both images and videos.

Pipeline (identical philosophy for both modalities — always face-first):

    Image:  Upload -> Face Detection -> Crop -> EfficientNet-B0 -> Prediction -> Confidence
    Video:  Upload -> Extract Frames -> Face Detection -> Crop -> EfficientNet-B0
                    -> Predict Each Frame -> Average Confidence -> Final Prediction

This module never classifies a raw, un-cropped frame. If no face is found,
the caller receives an explicit "no_face_detected" error rather than a
silent (and meaningless) whole-frame prediction.

Public API
----------
predict_image(image_path, generate_gradcam=False)   -> dict
predict_video(video_path, generate_gradcam=False)    -> dict
predict(file_path, generate_gradcam=False)           -> dict   (auto-detects type)
"""

import os
import time
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
import utils
from face_detector import FaceDetector
from load_model import get_model
from utils import preprocess_face_for_model, extract_frames, aggregate_frame_predictions, get_file_type

logger = utils.get_logger("predict")


# ==========================================================================
# CORE SINGLE-FACE INFERENCE
# ==========================================================================
@torch.no_grad()
def _predict_face_tensor(model, face_bgr: np.ndarray) -> dict:
    """
    Runs the model on a single cropped face and returns raw probabilities.

    Returns
    -------
    dict:
        prob_fake : float (0-1)
        prob_real : float (0-1)
        predicted_class : int
        predicted_label : str
    """
    tensor = preprocess_face_for_model(face_bgr).unsqueeze(0).to(config.DEVICE)
    logits = model(tensor)
    probs = F.softmax(logits, dim=1)[0]  # shape (num_classes,)

    prob_fake = float(probs[config.CLASS_NAMES.index(config.LABEL_FAKE)].item())
    prob_real = float(probs[config.CLASS_NAMES.index(config.LABEL_REAL)].item())
    predicted_class = int(torch.argmax(probs).item())

    return {
        "prob_fake": prob_fake,
        "prob_real": prob_real,
        "predicted_class": predicted_class,
        "predicted_label": config.CLASS_NAMES[predicted_class],
    }


# ==========================================================================
# IMAGE PREDICTION
# ==========================================================================
def predict_image(image_path: str, generate_gradcam: bool = False, gradcam_save_dir: str = config.GRADCAM_DIR) -> dict:
    """
    Predicts REAL/FAKE for a single uploaded image.

    Parameters
    ----------
    image_path : str
        Path to the image file on disk.
    generate_gradcam : bool
        If True, also generates a Grad-CAM heatmap overlay and saves it to
        `gradcam_save_dir`, returning its path in the result.
    gradcam_save_dir : str
        Directory to save the Grad-CAM overlay image, if requested.

    Returns
    -------
    dict:
        success : bool
        error : str | None
        label : "real" | "fake" | None
        confidence : float (0-100) | None
        prob_real : float (0-1) | None
        prob_fake : float (0-1) | None
        face_detected : bool
        num_faces_detected : int
        gradcam_path : str | None
        inference_time_sec : float
    """
    start_time = time.time()
    result = {
        "success": False,
        "error": None,
        "label": None,
        "confidence": None,
        "prob_real": None,
        "prob_fake": None,
        "face_detected": False,
        "num_faces_detected": 0,
        "gradcam_path": None,
        "inference_time_sec": 0.0,
    }

    image = cv2.imread(image_path)
    if image is None:
        result["error"] = "Could not read the uploaded image. The file may be corrupted or in an unsupported format."
        return result

    with FaceDetector() as detector:
        boxes = detector.detect_faces(image)

    result["num_faces_detected"] = len(boxes)

    if not boxes:
        result["error"] = "No face was detected in the uploaded image. Please upload a clear photo containing a visible face."
        result["inference_time_sec"] = round(time.time() - start_time, 3)
        return result

    result["face_detected"] = True

    largest_box = boxes[0]
    face_crop = image[largest_box.y_min:largest_box.y_max, largest_box.x_min:largest_box.x_max]

    model = get_model()
    pred = _predict_face_tensor(model, face_crop)

    is_real = pred["predicted_label"] == config.LABEL_REAL
    confidence = pred["prob_real"] * 100 if is_real else pred["prob_fake"] * 100

    result["success"] = True
    result["label"] = pred["predicted_label"]
    result["confidence"] = round(confidence, 2)
    result["prob_real"] = round(pred["prob_real"], 4)
    result["prob_fake"] = round(pred["prob_fake"], 4)
    result["face_box"] = {
        "x_min": largest_box.x_min, "y_min": largest_box.y_min,
        "x_max": largest_box.x_max, "y_max": largest_box.y_max,
    }

    if generate_gradcam:
        try:
            from gradcam import generate_gradcam_for_face
            os.makedirs(gradcam_save_dir, exist_ok=True)
            fname = f"gradcam_{os.path.splitext(os.path.basename(image_path))[0]}.jpg"
            save_path = os.path.join(gradcam_save_dir, fname)
            gc_result = generate_gradcam_for_face(model, face_crop, save_path=save_path)
            result["gradcam_path"] = gc_result["overlay_path"]
        except Exception as e:
            logger.warning(f"Grad-CAM generation failed (non-fatal): {e}")
            result["gradcam_path"] = None

    result["inference_time_sec"] = round(time.time() - start_time, 3)
    logger.info(
        f"Image prediction: {os.path.basename(image_path)} -> "
        f"{result['label']} ({result['confidence']}%) in {result['inference_time_sec']}s"
    )
    return result


# ==========================================================================
# VIDEO PREDICTION
# ==========================================================================
def predict_video(
    video_path: str,
    generate_gradcam: bool = False,
    gradcam_save_dir: str = config.GRADCAM_DIR,
    sample_rate: int = config.VIDEO_FRAME_SAMPLE_RATE,
    max_frames: int = config.VIDEO_MAX_FRAMES,
) -> dict:
    """
    Predicts REAL/FAKE for an uploaded video via frame-by-frame analysis.

    Pipeline: extract frames -> detect+crop face per frame -> classify each
    face crop -> average per-frame "probability of real" -> final verdict.

    Frames in which no face is detected are skipped entirely (never
    penalized or counted toward the average) — a face-free frame carries no
    deepfake-relevant signal.

    Returns
    -------
    dict:
        success : bool
        error : str | None
        label : "real" | "fake" | None
        confidence : float (0-100) | None
        mean_prob_real : float | None
        num_frames_extracted : int
        num_frames_analyzed : int   (frames where a face was found & classified)
        num_frames_flagged_fake : int
        fake_frame_ratio : float | None
        frame_predictions : List[dict]  (per-analyzed-frame breakdown)
        gradcam_path : str | None   (Grad-CAM on the single most-confident fake frame, if requested)
        inference_time_sec : float
    """
    start_time = time.time()
    result = {
        "success": False,
        "error": None,
        "label": None,
        "confidence": None,
        "mean_prob_real": None,
        "num_frames_extracted": 0,
        "num_frames_analyzed": 0,
        "num_frames_flagged_fake": 0,
        "fake_frame_ratio": None,
        "frame_predictions": [],
        "gradcam_path": None,
        "inference_time_sec": 0.0,
    }

    try:
        frames = extract_frames(video_path, sample_rate=sample_rate, max_frames=max_frames)
    except IOError as e:
        result["error"] = f"Could not open the uploaded video: {e}"
        return result

    result["num_frames_extracted"] = len(frames)

    if not frames:
        result["error"] = "No frames could be extracted from the uploaded video. The file may be corrupted."
        result["inference_time_sec"] = round(time.time() - start_time, 3)
        return result

    model = get_model()

    frame_probs_real: List[float] = []
    frame_predictions: List[dict] = []
    most_fake_frame: Optional[np.ndarray] = None
    most_fake_prob = 1.1  # anything below this is more "fake" (lower prob_real)

    with FaceDetector() as detector:
        for idx, frame in enumerate(frames):
            face_crop = detector.crop_largest_face(frame)
            if face_crop is None:
                continue  # skip frames with no detectable face

            pred = _predict_face_tensor(model, face_crop)
            frame_probs_real.append(pred["prob_real"])
            frame_predictions.append({
                "frame_index": idx,
                "label": pred["predicted_label"],
                "prob_real": round(pred["prob_real"], 4),
                "prob_fake": round(pred["prob_fake"], 4),
            })

            if pred["prob_real"] < most_fake_prob:
                most_fake_prob = pred["prob_real"]
                most_fake_frame = face_crop

    if len(frame_probs_real) < config.VIDEO_MIN_FRAMES_REQUIRED:
        result["error"] = (
            f"Could only detect a usable face in {len(frame_probs_real)} frame(s) "
            f"out of {len(frames)} analyzed — not enough to make a confident prediction. "
            f"Please upload a video with a clearer, more consistently visible face."
        )
        result["num_frames_analyzed"] = len(frame_probs_real)
        result["frame_predictions"] = frame_predictions
        result["inference_time_sec"] = round(time.time() - start_time, 3)
        return result

    agg = aggregate_frame_predictions(frame_probs_real)

    result["success"] = True
    result["label"] = agg["label"]
    result["confidence"] = agg["confidence"]
    result["mean_prob_real"] = agg["mean_prob_real"]
    result["num_frames_analyzed"] = agg["num_frames_analyzed"]
    result["num_frames_flagged_fake"] = agg["num_frames_flagged_fake"]
    result["fake_frame_ratio"] = agg["fake_frame_ratio"]
    result["frame_predictions"] = frame_predictions

    if generate_gradcam and most_fake_frame is not None:
        try:
            from gradcam import generate_gradcam_for_face
            os.makedirs(gradcam_save_dir, exist_ok=True)
            fname = f"gradcam_{os.path.splitext(os.path.basename(video_path))[0]}.jpg"
            save_path = os.path.join(gradcam_save_dir, fname)
            gc_result = generate_gradcam_for_face(model, most_fake_frame, save_path=save_path)
            result["gradcam_path"] = gc_result["overlay_path"]
        except Exception as e:
            logger.warning(f"Grad-CAM generation failed (non-fatal): {e}")
            result["gradcam_path"] = None

    result["inference_time_sec"] = round(time.time() - start_time, 3)
    logger.info(
        f"Video prediction: {os.path.basename(video_path)} -> "
        f"{result['label']} ({result['confidence']}%) | "
        f"{result['num_frames_analyzed']}/{result['num_frames_extracted']} frames analyzed | "
        f"{result['inference_time_sec']}s"
    )
    return result


# ==========================================================================
# UNIFIED ENTRY POINT (auto file-type detection)
# ==========================================================================
def predict(file_path: str, generate_gradcam: bool = False) -> dict:
    """
    Auto-detects whether `file_path` is an image or video (by extension)
    and routes to the appropriate prediction function.

    Returns
    -------
    dict
        Same shape as predict_image()/predict_video(), plus a "media_type"
        key set to "image" or "video". If the file type cannot be
        determined, returns a dict with success=False and an error message.
    """
    file_type = get_file_type(file_path)

    if file_type == "image":
        result = predict_image(file_path, generate_gradcam=generate_gradcam)
        result["media_type"] = "image"
        return result

    if file_type == "video":
        result = predict_video(file_path, generate_gradcam=generate_gradcam)
        result["media_type"] = "video"
        return result

    return {
        "success": False,
        "error": f"Unsupported file type for '{os.path.basename(file_path)}'. "
                 f"Allowed image types: {sorted(config.ALLOWED_IMAGE_EXTENSIONS)}. "
                 f"Allowed video types: {sorted(config.ALLOWED_VIDEO_EXTENSIONS)}.",
        "media_type": None,
    }


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image_or_video> [--gradcam]")
        sys.exit(1)

    path = sys.argv[1]
    use_gradcam = "--gradcam" in sys.argv

    output = predict(path, generate_gradcam=use_gradcam)
    print(json.dumps(output, indent=2, default=str))
