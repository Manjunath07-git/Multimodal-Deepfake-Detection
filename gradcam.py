"""
gradcam.py
==========
Grad-CAM (Gradient-weighted Class Activation Mapping) for the EfficientNet-B0
deepfake detector.

Grad-CAM produces a coarse heatmap over the input image showing which
spatial regions most influenced the model's prediction for a given class.
For deepfake detection this is valuable explainability: it lets a viewer see
*where* on the face the model found evidence of manipulation (e.g. around
the eyes, mouth, or blending boundary at the jawline).

Implementation approach
------------------------
We register a forward hook (to capture activations) and a full backward
hook (to capture gradients) on the target convolutional layer
(`config.GRADCAM_TARGET_LAYER`, i.e. `backbone.features[-1]` — the last
MBConv/Conv block of EfficientNet-B0, right before global average pooling).
This is the standard target layer choice for Grad-CAM on CNN classifiers.

Algorithm (Selvaraju et al., 2017):
    1. Forward pass -> get activations A (shape C x H x W) at target layer.
    2. Backward pass w.r.t. the target class logit -> get gradients dY/dA.
    3. Global-average-pool the gradients over spatial dims -> per-channel
       importance weights alpha_c.
    4. Weighted sum of activation channels: L = ReLU(sum_c alpha_c * A_c).
    5. Upsample L to input resolution, normalize to [0, 1], overlay as a
       heatmap on the original image.
"""

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
from model import DeepfakeDetector


class GradCAM:
    """
    Grad-CAM wrapper around a DeepfakeDetector model.

    Usage
    -----
        model = load_model()
        cam_generator = GradCAM(model)
        heatmap, overlay = cam_generator.generate(input_tensor, original_bgr_image, target_class=None)
        cam_generator.remove_hooks()
    """

    def __init__(self, model: DeepfakeDetector, target_layer_name: str = config.GRADCAM_TARGET_LAYER):
        self.model = model
        self.model.eval()

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self.target_layer = self._resolve_layer(target_layer_name)
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._backward_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    # ------------------------------------------------------------------
    def _resolve_layer(self, dotted_name: str) -> torch.nn.Module:
        """
        Resolves a dotted attribute path (e.g. 'features.8') against
        `model.backbone`, returning the corresponding nn.Module.

        `config.GRADCAM_TARGET_LAYER` = "features.8" means:
        model.backbone.features[8] -- the final Conv2dNormActivation block
        of EfficientNet-B0's feature extractor (index 8, i.e. the 9th and
        last stage), which produces the richest, most class-discriminative
        spatial feature map before global pooling.
        """
        module = self.model.backbone
        for part in dotted_name.split("."):
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)
        return module

    def _save_activation(self, module, input_, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        # grad_output is a tuple; grad_output[0] has the same shape as the
        # forward activation output.
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self._forward_handle.remove()
        self._backward_handle.remove()

    # ------------------------------------------------------------------
    def _compute_cam(self, input_tensor: torch.Tensor, target_class: Optional[int]) -> Tuple[np.ndarray, int, float]:
        """
        Runs a forward + backward pass and computes the raw (unresized)
        Grad-CAM map.

        Returns
        -------
        (cam, predicted_class, class_probability)
            cam : np.ndarray, shape (H', W'), values in [0, 1]
            predicted_class : int, the class index used for the backward pass
            class_probability : float, softmax probability of that class
        """
        input_tensor = input_tensor.to(config.DEVICE)
        input_tensor.requires_grad_(True)

        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)              # (1, num_classes)
        probs = F.softmax(logits, dim=1)                # (1, num_classes)

        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        class_score = logits[:, target_class].sum()
        class_score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM hooks did not capture activations/gradients. "
                "Verify config.GRADCAM_TARGET_LAYER points to a valid module."
            )

        activations = self.activations[0]   # (C, H', W')
        gradients = self.gradients[0]        # (C, H', W')

        # Global-average-pool gradients over spatial dims -> per-channel weight.
        weights = gradients.mean(dim=(1, 2))  # (C,)

        # Weighted combination of activation channels.
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for c in range(activations.shape[0]):
            cam += weights[c] * activations[c]

        cam = F.relu(cam)  # Grad-CAM only keeps features with a *positive* influence

        cam = cam.cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        class_probability = float(probs[0, target_class].item())
        return cam, target_class, class_probability

    # ------------------------------------------------------------------
    def generate(
        self,
        input_tensor: torch.Tensor,
        original_bgr_image: np.ndarray,
        target_class: Optional[int] = None,
        alpha: float = config.GRADCAM_ALPHA,
    ) -> Tuple[np.ndarray, np.ndarray, int, float]:
        """
        Generates the Grad-CAM heatmap and an overlay image.

        Parameters
        ----------
        input_tensor : torch.Tensor
            Preprocessed model input, shape (1, 3, IMG_SIZE, IMG_SIZE).
        original_bgr_image : np.ndarray
            The original (unnormalized) BGR face crop, used as the base for
            the overlay so the visualization looks natural (not the
            normalized tensor's washed-out colors).
        target_class : int, optional
            Class index to explain. If None, uses the model's predicted class.
        alpha : float
            Heatmap overlay opacity (0 = invisible, 1 = fully opaque heatmap).

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, int, float]
            (heatmap_colored, overlay_image, predicted_class, class_probability)
            Both images are BGR uint8, resized to match `original_bgr_image`.
        """
        cam, pred_class, class_prob = self._compute_cam(input_tensor, target_class)

        h, w = original_bgr_image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0, 1)

        heatmap_uint8 = np.uint8(255 * cam_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        base_image = original_bgr_image.copy()
        if base_image.dtype != np.uint8:
            base_image = np.uint8(np.clip(base_image, 0, 255))

        overlay = cv2.addWeighted(heatmap_colored, alpha, base_image, 1 - alpha, 0)

        return heatmap_colored, overlay, pred_class, class_prob


def generate_gradcam_for_face(
    model: DeepfakeDetector,
    face_bgr: np.ndarray,
    save_path: Optional[str] = None,
) -> dict:
    """
    High-level convenience function used by predict.py / app.py: takes a
    raw cropped face (BGR numpy array), runs Grad-CAM, optionally saves the
    overlay image to disk, and returns a summary dict.

    Returns
    -------
    dict with keys:
        predicted_class : int
        predicted_label : str ("real" | "fake")
        class_probability : float
        overlay_path : str | None (only set if save_path was provided)
    """
    from utils import preprocess_face_for_model

    tensor = preprocess_face_for_model(face_bgr).unsqueeze(0)

    cam_gen = GradCAM(model)
    try:
        _, overlay, pred_class, class_prob = cam_gen.generate(tensor, face_bgr)
    finally:
        cam_gen.remove_hooks()

    result = {
        "predicted_class": pred_class,
        "predicted_label": config.CLASS_NAMES[pred_class],
        "class_probability": round(class_prob, 4),
        "overlay_path": None,
    }

    if save_path:
        cv2.imwrite(save_path, overlay)
        result["overlay_path"] = save_path
        result["overlay_image"] = overlay
    else:
        result["overlay_image"] = overlay

    return result


if __name__ == "__main__":
    import sys
    from load_model import get_model
    from face_detector import detect_and_crop_largest_face

    if len(sys.argv) < 2:
        print("Usage: python gradcam.py <path_to_image>")
        sys.exit(1)

    img_path = sys.argv[1]
    image = cv2.imread(img_path)
    if image is None:
        print(f"Could not read image: {img_path}")
        sys.exit(1)

    face = detect_and_crop_largest_face(image)
    if face is None:
        print("No face detected in image.")
        sys.exit(1)

    model = get_model()
    result = generate_gradcam_for_face(model, face, save_path="gradcam_test_output.jpg")
    print(f"Prediction: {result['predicted_label']} (probability={result['class_probability']:.4f})")
    print(f"Grad-CAM overlay saved to: {result['overlay_path']}")
