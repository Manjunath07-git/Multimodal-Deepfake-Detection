"""Prepare labelled real/fake videos for EfficientNet-B0 training.

Input layout (put the ORIGINAL videos here):
    dataset/VideoSources/Train/real/*.mp4
    dataset/VideoSources/Train/fake/*.mp4
    dataset/VideoSources/Test/real/*.mp4
    dataset/VideoSources/Test/fake/*.mp4

Output layout (created automatically):
    dataset/VideoFrames/Train/real/<video-name>/frame_0001.jpg
    ...

All frames from one source video stay in its original split. This is vital:
putting frames from the same video in both Train and Test makes accuracy look
good while producing unreliable predictions on new videos.

Usage:
    python prepare_video_dataset.py
    python prepare_video_dataset.py --frames-per-video 40
    python prepare_video_dataset.py --celeb-zip dataset/Celeb-DF.zip
"""

import argparse
import os
import shutil
import zipfile
from pathlib import Path

import cv2

import config
from face_detector import FaceDetector


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
SPLITS = ("Train", "Test")
LABELS = ("real", "fake")


def import_celeb_df_archive(archive_path: Path, destination_root: Path, overwrite: bool) -> int:
    """Extract Celeb-DF videos into the project's labelled source layout.

    The official archive includes Celeb-real and YouTube-real folders and a
    Celeb-synthesis folder.  Its List_of_testing_videos.txt is used exactly
    as supplied, so source videos never end up in both Train and Test.
    """
    if not archive_path.is_file():
        raise FileNotFoundError(f"Celeb-DF archive not found: {archive_path}")

    with zipfile.ZipFile(archive_path) as archive:
        try:
            test_list = archive.read("List_of_testing_videos.txt").decode("utf-8")
        except KeyError as exc:
            raise ValueError("This archive does not contain List_of_testing_videos.txt.") from exc

        # Lines use the format: `1 Folder/video.mp4`; retain only the archive path.
        test_videos = {
            line.split(maxsplit=1)[1].replace("\\", "/")
            for line in test_list.splitlines()
            if line.strip() and len(line.split(maxsplit=1)) == 2
        }
        extracted = 0
        for member in archive.infolist():
            source_path = member.filename.replace("\\", "/")
            parts = source_path.split("/")
            if len(parts) != 2 or Path(source_path).suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            source_folder, filename = parts
            if source_folder in {"Celeb-real", "YouTube-real"}:
                label = "real"
            elif source_folder == "Celeb-synthesis":
                label = "fake"
            else:
                continue

            split = "Test" if source_path in test_videos else "Train"
            # Prefix avoids collisions between the two real-video folders.
            target = destination_root / split / label / f"{source_folder}_{filename}"
            if target.exists() and not overwrite:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, open(target, "wb") as destination:
                shutil.copyfileobj(source, destination)
            extracted += 1

    print(f"Imported {extracted} Celeb-DF video(s) into {destination_root}.")
    return extracted


def sampled_frame_numbers(frame_count: int, frames_per_video: int) -> list[int]:
    """Return evenly spaced frame positions, without duplicates."""
    if frame_count <= 0:
        return []
    count = min(frame_count, frames_per_video)
    if count == 1:
        return [0]
    return sorted({round(i * (frame_count - 1) / (count - 1)) for i in range(count)})


def extract_video_faces(video_path: Path, output_dir: Path, frames_per_video: int) -> int:
    """Extract the largest usable face from uniformly sampled video frames."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"[skip] Cannot open: {video_path}")
        return 0

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_numbers = sampled_frame_numbers(frame_count, frames_per_video)
    saved = 0
    output_dir.mkdir(parents=True, exist_ok=True)

    with FaceDetector() as detector:
        for frame_number in frame_numbers:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, frame = capture.read()
            if not ok:
                continue
            face = detector.crop_largest_face(frame)
            if face is None:
                continue
            destination = output_dir / f"frame_{saved + 1:04d}.jpg"
            if cv2.imwrite(str(destination), face):
                saved += 1

    capture.release()
    if saved == 0:
        # Do not leave empty video folders; ImageFolder does not need them.
        output_dir.rmdir()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract face crops from labelled real/fake videos.")
    parser.add_argument("--source", default=config.VIDEO_SOURCE_DIR, help="Root containing Train/Test and real/fake video folders.")
    parser.add_argument("--output", default=config.VIDEO_FRAME_DIR, help="Where extracted face-frame folders are written.")
    parser.add_argument("--frames-per-video", type=int, default=32, help="Uniformly sampled frames per source video.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing extracted frames for an individual video.")
    parser.add_argument(
        "--celeb-zip",
        help=("Optional Celeb-DF ZIP file. It is imported into --source using its "
              "official real/fake folders and List_of_testing_videos.txt split."),
    )
    args = parser.parse_args()

    if args.frames_per_video < 3:
        parser.error("--frames-per-video must be at least 3")

    source_root = Path(args.source)
    output_root = Path(args.output)
    if args.celeb_zip:
        import_celeb_df_archive(Path(args.celeb_zip), source_root, args.overwrite)
    if not source_root.is_dir():
        parser.error(f"Video source folder does not exist: {source_root}")

    videos_seen = faces_saved = 0
    for split in SPLITS:
        for label in LABELS:
            input_dir = source_root / split / label
            if not input_dir.is_dir():
                print(f"[skip] Missing expected folder: {input_dir}")
                continue
            for video_path in sorted(input_dir.iterdir()):
                if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                videos_seen += 1
                target_dir = output_root / split / label / video_path.stem
                if target_dir.exists():
                    if not args.overwrite:
                        print(f"[keep] {target_dir}")
                        continue
                    shutil.rmtree(target_dir)
                saved = extract_video_faces(video_path, target_dir, args.frames_per_video)
                faces_saved += saved
                print(f"[done] {split}/{label}/{video_path.name}: {saved} face frame(s)")

    print(f"\nFinished: {videos_seen} video(s), {faces_saved} face frame(s).")
    print(f"Train with: python train.py --data-root \"{output_root}\" --epochs 20")


if __name__ == "__main__":
    main()
