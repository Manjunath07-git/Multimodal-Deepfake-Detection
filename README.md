# MultiGuard AI

MultiGuard AI is a Flask web application for detecting manipulated faces in images and videos. It uses an EfficientNet-B0 classifier, MediaPipe face detection, and Grad-CAM visual explanations.

## Features

- Upload image or video files for analysis.
- Detects and crops faces before classification.
- Classifies faces as **real** or **fake**.
- Samples multiple frames for video analysis and combines their scores.
- Generates a Grad-CAM heatmap to show the regions that influenced a prediction.
- Converts uploaded videos to browser-compatible H.264 MP4 for playback in the report page.

## Technology

- Python and Flask
- PyTorch and torchvision EfficientNet-B0
- OpenCV and MediaPipe
- Grad-CAM

## Project layout

```text
app.py                       Flask web application
train.py                     EfficientNet-B0 training script
predict.py                   Image and video prediction pipeline
prepare_video_dataset.py     Creates labelled face-frame datasets from videos
model.py                     Model architecture
face_detector.py             MediaPipe face detection and cropping
gradcam.py                   Prediction heatmap generation
templates/                   Website HTML pages
static/                      CSS, JavaScript, uploads, and generated heatmaps
dataset/                     Local training data (not included in Git)
models/                      Local trained model weights (not included in Git)
```

## Model architecture and analysis flow

```mermaid
flowchart TD
    A[User uploads image or video] --> B{File type}
    B -->|Image| C[Read image]
    B -->|Video| D[Convert a browser-playable copy]
    D --> E[Sample frames across the video]
    C --> F[MediaPipe face detection]
    E --> F
    F --> G[Crop the largest detected face]
    G --> H[Resize to 224 x 224 and normalise pixels]
    H --> I[EfficientNet-B0 feature extractor]
    I --> J[Custom binary classification head]
    J --> K[Probability: real or fake]
    K --> L{Input type}
    L -->|Image| M[Final image verdict]
    L -->|Video| N[Aggregate predictions from usable frames]
    N --> O[Final video verdict]
    M --> P[Grad-CAM heatmap and report]
    O --> P
```

### What each model stage does

| Stage | Role |
|---|---|
| MediaPipe face detection | Finds faces so that the classifier focuses on facial details rather than the whole background. |
| Face crop and preprocessing | Expands the face crop slightly, resizes it to `224 × 224`, and applies the same normalisation used during training. |
| EfficientNet-B0 | Extracts visual patterns such as texture, blending, lighting, and compression artefacts. |
| Binary classification head | Converts EfficientNet features into two scores: `fake` and `real`. |
| Video aggregation | Combines scores from multiple usable video frames into one video-level verdict. |
| Grad-CAM | Produces the thermal explanation image showing the face regions that most influenced the classification. |

## Why the `models` folder looks empty on GitHub

The repository includes `models/.gitkeep` only to preserve the folder structure. Trained weights such as `models/deepfake_model.pth` and resumable checkpoints are deliberately excluded by `.gitignore` because they are large generated binary files. The Celeb-DF dataset and other training data are also excluded for the same reason and because their licences apply separately.

Create your own local model file by training it:

```powershell
.\venv\Scripts\python.exe train.py --data-root ".\dataset\VideoFrames" --epochs 10
```

After training, the application loads this local file automatically:

```text
models/deepfake_model.pth
```

## Setup

```powershell
git clone <your-repository-url>
cd Deepfake-Detection-EfficientNet
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the website

```powershell
.\venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` in a browser.

## Train with video data

Place labelled videos in this structure:

```text
dataset/VideoSources/
  Train/real/
  Train/fake/
  Test/real/
  Test/fake/
```

Create face frames, then train:

```powershell
.\venv\Scripts\python.exe prepare_video_dataset.py --frames-per-video 32
.\venv\Scripts\python.exe train.py --data-root ".\dataset\VideoFrames" --epochs 10
```

The Celeb-DF dataset is not included in this repository. Download it separately and follow its licence and terms of use.

## Disclaimer

Predictions are probabilistic and should be treated as supporting evidence, not proof. Do not use the application as the sole basis for high-impact decisions.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
