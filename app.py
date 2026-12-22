"""
app.py
======
Flask web application for the Multimodal Deepfake Detection System.

Routes
------
GET  /                  -> index.html (upload UI)
POST /predict            -> handles upload (image or video), runs the full
                             pipeline, and renders result.html
GET  /result/<id>        -> re-render a past result (session-based)
GET  /api/predict         -> JSON API version of /predict (for programmatic use)
GET  /api/health          -> health check / model status
GET  /uploads/<filename>  -> serve uploaded media
GET  /gradcam/<filename>  -> serve Grad-CAM overlay images
"""

import os
import traceback
from datetime import datetime

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, send_from_directory, jsonify, session
)
from werkzeug.exceptions import RequestEntityTooLarge

import config
import utils
from predict import predict
from load_model import get_model, model_exists, model_info, is_model_loaded

logger = utils.get_logger("app", log_file="app.log")

app = Flask(__name__)
app.config["SECRET_KEY"] = config.FLASK_SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH_MB * 1024 * 1024
app.config["UPLOAD_FOLDER"] = config.UPLOAD_DIR


# ==========================================================================
# STARTUP: attempt to warm-load the model so the first request isn't slow
# ==========================================================================
def _warm_load_model():
    if model_exists():
        try:
            get_model()
            logger.info("Model warm-loaded successfully at startup.")
        except Exception as e:
            logger.error(f"Failed to warm-load model at startup: {e}")
    else:
        logger.warning(
            f"No trained model found at {config.MODEL_PATH}. "
            f"The app will start, but predictions will fail until you run `python train.py`."
        )


_warm_load_model()


# ==========================================================================
# ROUTES — PAGES
# ==========================================================================
@app.route("/", methods=["GET"])
def index():
    """Renders the upload / landing page."""
    utils.cleanup_old_files(config.UPLOAD_DIR, max_age_seconds=3600)
    utils.cleanup_old_files(config.GRADCAM_DIR, max_age_seconds=3600)

    context = {
        "model_ready": model_exists(),
        "max_upload_mb": config.MAX_CONTENT_LENGTH_MB,
        "allowed_image_ext": sorted(config.ALLOWED_IMAGE_EXTENSIONS),
        "allowed_video_ext": sorted(config.ALLOWED_VIDEO_EXTENSIONS),
    }
    return render_template("index.html", **context)


@app.route("/predict", methods=["POST"])
def predict_route():
    """
    Handles the upload form submission: saves the file, runs the full
    detection pipeline (face detection -> EfficientNet-B0 -> Grad-CAM),
    and renders result.html with the outcome.
    """
    if not model_exists():
        flash("No trained model is available yet. Please train the model first (python train.py).", "error")
        return redirect(url_for("index"))

    if "file" not in request.files:
        flash("No file was uploaded. Please select an image or video.", "error")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("No file was selected. Please choose an image or video to analyze.", "error")
        return redirect(url_for("index"))

    if not utils.allowed_file(file.filename):
        flash(
            f"Unsupported file type. Allowed: "
            f"{', '.join(sorted(config.ALLOWED_IMAGE_EXTENSIONS | config.ALLOWED_VIDEO_EXTENSIONS))}.",
            "error",
        )
        return redirect(url_for("index"))

    try:
        saved_path, unique_filename = utils.save_upload(file, upload_dir=config.UPLOAD_DIR)
    except Exception as e:
        logger.error(f"Failed to save uploaded file: {e}")
        flash("Failed to save the uploaded file. Please try again.", "error")
        return redirect(url_for("index"))

    media_type = utils.get_file_type(unique_filename)
    display_filename = unique_filename
    if media_type == "video":
        try:
            display_filename = os.path.basename(utils.make_video_browser_playable(saved_path))
        except Exception as e:
            # OpenCV may still infer from the source video, so do not reject a
            # prediction solely because its browser conversion failed.
            logger.warning(f"Could not create browser-compatible video: {e}")

    try:
        result = predict(saved_path, generate_gradcam=True)
    except Exception as e:
        logger.error(f"Prediction pipeline crashed: {e}\n{traceback.format_exc()}")
        flash("An unexpected error occurred while analyzing the file. Please try a different file.", "error")
        return redirect(url_for("index"))

    if not result.get("success"):
        flash(result.get("error", "Prediction failed for an unknown reason."), "error")
        # Still show the result page in a "failed" state if we at least have
        # partial info (e.g. no face detected), so the user sees *why*.
        return render_template(
            "result.html",
            success=False,
            error=result.get("error"),
            media_type=media_type,
            uploaded_filename=unique_filename,
            display_filename=display_filename,
            result=result,
            model_meta=model_info(),
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    gradcam_filename = os.path.basename(result["gradcam_path"]) if result.get("gradcam_path") else None

    return render_template(
        "result.html",
        success=True,
        error=None,
        media_type=media_type,
        uploaded_filename=unique_filename,
        display_filename=display_filename,
        gradcam_filename=gradcam_filename,
        result=result,
        model_meta=model_info(),
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


# ==========================================================================
# ROUTES — JSON API
# ==========================================================================
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    JSON API endpoint for programmatic access (e.g. curl, Postman, a
    separate frontend). Accepts multipart/form-data with a "file" field.
    """
    if not model_exists():
        return jsonify({"success": False, "error": "Model not trained yet. Run `python train.py` first."}), 503

    if "file" not in request.files:
        return jsonify({"success": False, "error": "No 'file' field in the request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected."}), 400

    if not utils.allowed_file(file.filename):
        return jsonify({"success": False, "error": "Unsupported file type."}), 400

    generate_gradcam = request.form.get("gradcam", "false").lower() == "true"

    try:
        saved_path, unique_filename = utils.save_upload(file, upload_dir=config.UPLOAD_DIR)
        result = predict(saved_path, generate_gradcam=generate_gradcam)
        result["media_type"] = utils.get_file_type(unique_filename)
        result["filename"] = unique_filename
        status_code = 200 if result.get("success") else 422
        return jsonify(result), status_code
    except Exception as e:
        logger.error(f"API prediction crashed: {e}\n{traceback.format_exc()}")
        return jsonify({"success": False, "error": "Internal server error during prediction."}), 500


@app.route("/api/health", methods=["GET"])
def api_health():
    """Health check endpoint reporting model/device status."""
    return jsonify({
        "status": "ok",
        "model_trained": model_exists(),
        "model_loaded_in_memory": is_model_loaded(),
        "model_info": model_info() if is_model_loaded() else None,
        "device": str(config.DEVICE),
    })


# ==========================================================================
# ROUTES — STATIC MEDIA SERVING
# ==========================================================================
@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(config.UPLOAD_DIR, filename)


@app.route("/gradcam/<path:filename>")
def serve_gradcam(filename):
    return send_from_directory(config.GRADCAM_DIR, filename)


# ==========================================================================
# ERROR HANDLERS
# ==========================================================================
@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    flash(f"File is too large. Maximum allowed size is {config.MAX_CONTENT_LENGTH_MB} MB.", "error")
    return redirect(url_for("index")), 413


@app.errorhandler(404)
def handle_404(e):
    return render_template("index.html", model_ready=model_exists(),
                            max_upload_mb=config.MAX_CONTENT_LENGTH_MB,
                            allowed_image_ext=sorted(config.ALLOWED_IMAGE_EXTENSIONS),
                            allowed_video_ext=sorted(config.ALLOWED_VIDEO_EXTENSIONS),
                            not_found=True), 404


@app.errorhandler(500)
def handle_500(e):
    logger.error(f"Internal server error: {e}")
    flash("An internal server error occurred. Please try again.", "error")
    return redirect(url_for("index")), 500


# ==========================================================================
# ENTRY POINT
# ==========================================================================
if __name__ == "__main__":
    logger.info("=" * 70)
    logger.info("MULTIMODAL DEEPFAKE DETECTION — FLASK SERVER")
    logger.info("=" * 70)
    logger.info(f"Device: {config.DEVICE}")
    logger.info(f"Model trained: {model_exists()}")
    logger.info(f"Starting server on http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.FLASK_DEBUG)
