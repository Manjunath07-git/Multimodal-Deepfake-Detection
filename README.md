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
