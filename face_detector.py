"""
face_detector.py
=================
Face detection and cropping using Google MediaPipe.

This module is the single gatekeeper between "raw uploaded pixels" and
"pixels the classifier is allowed to see". The deepfake model should NEVER
be run on a full, un-cropped frame -- deepfake artifacts are concentrated in
the face region, and classifying the whole frame introduces massive
background noise that hurts accuracy and generalization.

Public API
----------
FaceDetector
    Class wrapping a MediaPipe FaceDetection instance.
    - detect_faces(image)      -> list[FaceBox]
    - crop_faces(image)        -> list[np.ndarray]  (cropped face images, BGR)
    - crop_largest_face(image) -> np.ndarray | None
"""

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import mediapipe as mp

import config


@dataclass
class FaceBox:
    """Represents a single detected face's bounding box and confidence."""
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    confidence: float

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)


class FaceDetector:
    """
    Thin, reusable wrapper around mediapipe.solutions.face_detection.

    A single instance should be created once and reused across many
    detect/crop calls (creating a new mediapipe graph per call is expensive).
    Use as a context manager or call `.close()` explicitly when done.
    """

    def __init__(
        self,
        min_detection_confidence: float = config.FACE_DETECTION_CONFIDENCE,
        model_selection: int = config.FACE_DETECTION_MODEL_SELECTION,
        margin: float = config.FACE_CROP_MARGIN,
        min_face_size: int = config.FACE_MIN_SIZE_PX,
    ):
        self._mp_face_detection = mp.solutions.face_detection
        self._detector = self._mp_face_detection.FaceDetection(
            min_detection_confidence=min_detection_confidence,
            model_selection=model_selection,
        )
        self.margin = margin
        self.min_face_size = min_face_size

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    # ------------------------------------------------------------------
    # Core detection
    # ------------------------------------------------------------------
    def detect_faces(self, image_bgr: np.ndarray) -> List[FaceBox]:
        """
        Detects all faces in a BGR image (as read by cv2.imread / cv2.VideoCapture).

        Parameters
        ----------
        image_bgr : np.ndarray
            Image array in BGR channel order, shape (H, W, 3).

        Returns
        -------
        List[FaceBox]
            One entry per detected face, sorted by descending area (largest
            face first). Faces smaller than `self.min_face_size` are
            filtered out as likely false positives / noise.
        """
        if image_bgr is None or image_bgr.size == 0:
            return []

        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # MediaPipe expects a non-writeable array for performance; this is
        # an optimization hint, not a strict requirement.
        image_rgb.flags.writeable = False
        results = self._detector.process(image_rgb)
        image_rgb.flags.writeable = True

        boxes: List[FaceBox] = []
        if results.detections:
            for detection in results.detections:
                rel_box = detection.location_data.relative_bounding_box
                confidence = detection.score[0] if detection.score else 0.0

                # Convert relative (0-1) coordinates to absolute pixel coords.
                x_min = rel_box.xmin * w
                y_min = rel_box.ymin * h
                box_w = rel_box.width * w
                box_h = rel_box.height * h
                x_max = x_min + box_w
                y_max = y_min + box_h

                # Apply margin (expand box outward on all sides).
                margin_w = box_w * self.margin
                margin_h = box_h * self.margin
                x_min -= margin_w
                y_min -= margin_h
                x_max += margin_w
                y_max += margin_h

                # Clamp to image bounds.
                x_min = int(max(0, x_min))
                y_min = int(max(0, y_min))
                x_max = int(min(w, x_max))
                y_max = int(min(h, y_max))

                box = FaceBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, confidence=float(confidence))

                if box.width < self.min_face_size or box.height < self.min_face_size:
                    continue  # discard implausibly small detections

                boxes.append(box)

        boxes.sort(key=lambda b: b.area, reverse=True)
        return boxes

    # ------------------------------------------------------------------
    # Cropping helpers
    # ------------------------------------------------------------------
    def crop_faces(self, image_bgr: np.ndarray, max_faces: Optional[int] = None) -> List[np.ndarray]:
        """
        Detects and crops all faces in an image.

        Parameters
        ----------
        image_bgr : np.ndarray
            Input BGR image.
        max_faces : int, optional
            If provided, only the top-N largest faces are cropped and returned.

        Returns
        -------
        List[np.ndarray]
            Cropped face images (BGR), largest first. Empty list if no face found.
        """
        boxes = self.detect_faces(image_bgr)
        if max_faces is not None:
            boxes = boxes[:max_faces]

        crops = []
        for box in boxes:
            face_crop = image_bgr[box.y_min:box.y_max, box.x_min:box.x_max]
            if face_crop.size == 0:
                continue
            crops.append(face_crop)
        return crops

    def crop_largest_face(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Convenience method: detects faces and returns only the largest crop
        (by bounding-box area), or None if no face was detected.

        This is the primary method used by predict.py for single-image
        inference, since a well-composed portrait/selfie typically has one
        dominant subject face.
        """
        crops = self.crop_faces(image_bgr, max_faces=1)
        return crops[0] if crops else None

    def has_face(self, image_bgr: np.ndarray) -> bool:
        """Returns True if at least one valid face is detected."""
        return len(self.detect_faces(image_bgr)) > 0


# --------------------------------------------------------------------------
# Module-level convenience functions (for simple one-off calls without
# manually managing a FaceDetector instance's lifecycle).
# --------------------------------------------------------------------------

def detect_and_crop_largest_face(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    One-shot convenience function: creates a temporary FaceDetector,
    detects, crops the largest face, and cleans up.

    NOTE: For repeated calls (e.g. per video frame), prefer instantiating
    `FaceDetector` once and reusing it -- this function pays MediaPipe's
    graph-initialization cost on every call.
    """
    with FaceDetector() as detector:
        return detector.crop_largest_face(image_bgr)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python face_detector.py <path_to_image>")
        sys.exit(1)

    img_path = sys.argv[1]
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read image: {img_path}")
        sys.exit(1)

    with FaceDetector() as fd:
        boxes = fd.detect_faces(img)
        print(f"Detected {len(boxes)} face(s):")
        for i, b in enumerate(boxes):
            print(f"  Face {i}: bbox=({b.x_min},{b.y_min},{b.x_max},{b.y_max}) "
                  f"size={b.width}x{b.height} confidence={b.confidence:.3f}")

        crop = fd.crop_largest_face(img)
        if crop is not None:
            out_path = "face_detector_test_crop.jpg"
            cv2.imwrite(out_path, crop)
            print(f"Saved largest face crop to {out_path}")
        else:
            print("No face detected.")
