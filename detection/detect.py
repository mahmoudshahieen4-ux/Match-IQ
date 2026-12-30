import argparse
import json
import math
import re
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
FRAMES_ROOT = ROOT / "outputs" / "frames"
DETECT_ROOT = ROOT / "outputs" / "detect"
JSON_ROOT = ROOT / "outputs" / "detections"
MODEL_PATH = ROOT / "yolo11s.pt"
TARGET_CLASSES = [0, 32]
CONFIDENCE = 0.25
IMAGE_SIZE = 1280


def natural_key(path: Path) -> list[object]:
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", path.name)]


def detect_folder(
    frames_dir: Path,
    model: YOLO,
    confidence: float = CONFIDENCE,
    image_size: int = IMAGE_SIZE,
) -> Path:
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Frame directory does not exist: {frames_dir}")
    if not 0 <= confidence <= 1 or not math.isfinite(confidence):
        raise ValueError("confidence must be a finite number between 0 and 1")
    if image_size <= 0:
        raise ValueError("image_size must be positive")

    image_paths = sorted(frames_dir.glob("*.jpg"), key=natural_key)
    if not image_paths:
        raise ValueError(f"No JPEG frames found in {frames_dir}")

    metadata_path = frames_dir / "metadata.json"
    frame_metadata = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        frame_metadata = {entry["frame"]: entry for entry in metadata.get("frames", [])}

    out_json = JSON_ROOT / f"{frames_dir.name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    detect_dir = DETECT_ROOT / frames_dir.name
    detect_dir.mkdir(parents=True, exist_ok=True)
    for stale_frame in detect_dir.glob("frame_*.jpg"):
        stale_frame.unlink()

    all_frames = []
    for frame_index, image_path in enumerate(image_paths):
        result = model.predict(
            source=str(image_path),
            classes=TARGET_CLASSES,
            conf=confidence,
            imgsz=image_size,
            save=False,
            verbose=False,
        )[0]
        metadata = frame_metadata.get(image_path.name, {})
        detections = []
        frame_height, frame_width = result.orig_shape
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                coordinates = [float(value) for value in box.xyxy[0].tolist()]
                score = float(box.conf[0])
                if (
                    not all(math.isfinite(value) for value in coordinates)
                    or coordinates[2] <= coordinates[0]
                    or coordinates[3] <= coordinates[1]
                    or coordinates[0] < 0
                    or coordinates[1] < 0
                    or coordinates[2] > frame_width
                    or coordinates[3] > frame_height
                    or not math.isfinite(score)
                    or not 0 <= score <= 1
                ):
                    continue
                detections.append({
                    "class_id": class_id,
                    "class_name": model.names[class_id],
                    "confidence": round(score, 4),
                    "bbox": [round(value, 1) for value in coordinates],
                })
        all_frames.append({
            "frame_index": int(metadata.get("frame_index", frame_index)),
            "source_frame_index": metadata.get("source_frame_index"),
            "timestamp": metadata.get("timestamp"),
            "frame": image_path.name,
            "detections": detections,
        })
        annotated = result.plot()
        if not cv2.imwrite(str(detect_dir / image_path.name), annotated):
            raise OSError(f"Unable to write annotated frame: {detect_dir / image_path.name}")

    out_json.write_text(json.dumps(all_frames, indent=2), encoding="utf-8")
    print(f"[DONE] {frames_dir.name}: {len(all_frames)} frames -> {out_json}")
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO11 detection on extracted frames.")
    parser.add_argument("--match", help="Process one match directory, e.g. match_1")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--confidence", type=float, default=CONFIDENCE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {args.model}")
    folders = [FRAMES_ROOT / args.match] if args.match else sorted(
        (path for path in FRAMES_ROOT.iterdir() if path.is_dir()), key=natural_key
    )
    if not folders:
        raise FileNotFoundError(f"No frame folders found in {FRAMES_ROOT}")

    model = YOLO(str(args.model))
    for folder in folders:
        detect_folder(folder, model, args.confidence, args.image_size)


if __name__ == "__main__":
    main()
