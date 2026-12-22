/**
 * main.js
 * =======
 * Client-side behavior for the MultiGuard AI upload page:
 *   - Drag & drop file handling
 *   - Click-to-browse fallback
 *   - Image / video preview before submission
 *   - File size / type display
 *   - Loading/processing overlay with a scanning animation on submit
 *
 * No external dependencies. Progressive enhancement: the form works via a
 * plain HTML POST even if JavaScript fails to load.
 */

(function () {
  "use strict";

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const dropzoneContent = document.getElementById("dropzone-content");
  const dropzonePreview = document.getElementById("dropzone-preview");
  const previewMedia = document.getElementById("preview-media");
  const previewFilename = document.getElementById("preview-filename");
  const previewFilesize = document.getElementById("preview-filesize");
  const previewClear = document.getElementById("preview-clear");
  const submitBtn = document.getElementById("submit-btn");
  const uploadForm = document.getElementById("upload-form");
  const processingOverlay = document.getElementById("processing-overlay");
  const scanLabel = document.getElementById("scan-label");

  if (!dropzone) {
    // Not on the intake page (e.g. this script loaded on result.html by mistake).
    return;
  }

  const ALLOWED_EXTENSIONS = [
    "jpg", "jpeg", "png", "bmp", "webp",
    "mp4", "avi", "mov", "mkv", "webm",
  ];
  const IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp"];

  // ------------------------------------------------------------------
  // Helpers
  // ------------------------------------------------------------------
  function getExtension(filename) {
    const parts = filename.split(".");
    return parts.length > 1 ? parts.pop().toLowerCase() : "";
  }

  function isAllowedFile(file) {
    return ALLOWED_EXTENSIONS.includes(getExtension(file.name));
  }

  function formatFileSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function showPreview(file) {
    const ext = getExtension(file.name);
    const objectUrl = URL.createObjectURL(file);

    previewMedia.innerHTML = "";

    if (IMAGE_EXTENSIONS.includes(ext)) {
      const img = document.createElement("img");
      img.src = objectUrl;
      img.alt = "Preview of selected image";
      previewMedia.appendChild(img);
    } else {
      const video = document.createElement("video");
      video.src = objectUrl;
      video.muted = true;
      video.playsInline = true;
      video.autoplay = true;
      video.loop = true;
      previewMedia.appendChild(video);
    }

    previewFilename.textContent = file.name;
    previewFilesize.textContent = formatFileSize(file.size);

    dropzoneContent.hidden = true;
    dropzonePreview.hidden = false;
    submitBtn.disabled = false;
  }

  function clearPreview() {
    previewMedia.innerHTML = "";
    fileInput.value = "";
    dropzoneContent.hidden = false;
    dropzonePreview.hidden = true;
    submitBtn.disabled = true;
  }

  function handleFile(file) {
    if (!file) return;

    if (!isAllowedFile(file)) {
      alert(
        `Unsupported file type ".${getExtension(file.name)}". ` +
        `Allowed types: ${ALLOWED_EXTENSIONS.join(", ")}.`
      );
      clearPreview();
      return;
    }

    // Assign the dropped/selected file to the actual <input type="file">
    // so it's included in the form submission.
    const dataTransfer = new DataTransfer();
    dataTransfer.items.add(file);
    fileInput.files = dataTransfer.files;

    showPreview(file);
  }

  // ------------------------------------------------------------------
  // Click to browse
  // ------------------------------------------------------------------
  dropzone.addEventListener("click", (e) => {
    if (dropzonePreview.hidden === false) return; // don't reopen picker if a preview is shown
    fileInput.click();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length > 0) {
      handleFile(fileInput.files[0]);
    }
  });

  // ------------------------------------------------------------------
  // Drag & drop
  // ------------------------------------------------------------------
  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
      handleFile(files[0]);
    }
  });

  // ------------------------------------------------------------------
  // Clear / remove selected file
  // ------------------------------------------------------------------
  if (previewClear) {
    previewClear.addEventListener("click", (e) => {
      e.stopPropagation();
      clearPreview();
    });
  }

  // ------------------------------------------------------------------
  // Loading overlay on submit
  // ------------------------------------------------------------------
  const SCAN_MESSAGES_IMAGE = [
    "Isolating face regions…",
    "Extracting classifier features…",
    "Running EfficientNet-B0 inference…",
    "Rendering Grad-CAM thermal scan…",
  ];
  const SCAN_MESSAGES_VIDEO = [
    "Sampling video frames…",
    "Isolating face regions per frame…",
    "Running EfficientNet-B0 inference…",
    "Averaging frame-level confidence…",
    "Rendering Grad-CAM thermal scan…",
  ];

  if (uploadForm) {
    uploadForm.addEventListener("submit", (e) => {
      if (!fileInput.files || fileInput.files.length === 0) {
        e.preventDefault();
        return;
      }

      const ext = getExtension(fileInput.files[0].name);
      const messages = IMAGE_EXTENSIONS.includes(ext) ? SCAN_MESSAGES_IMAGE : SCAN_MESSAGES_VIDEO;

      processingOverlay.hidden = false;
      submitBtn.disabled = true;

      let i = 0;
      scanLabel.textContent = messages[0];
      const interval = setInterval(() => {
        i = (i + 1) % messages.length;
        scanLabel.textContent = messages[i];
      }, 1800);

      // Safety net: if navigation somehow doesn't happen (e.g. network
      // error), stop the interval and re-enable the form after 60s.
      setTimeout(() => {
        clearInterval(interval);
      }, 60000);
    });
  }
})();
