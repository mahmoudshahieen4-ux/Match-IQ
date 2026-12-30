import argparse
import json
import math
import re
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs" / "frames"
TARGET_FPS = 5.0
RESIZE_TO = (1280, 720)


def natural_key(path: Path) -> list[object]:
    return [
        int(token) if token.isdigit() else token.lower()
        for token in re.split(r"(\d+)", path.name)
    ]


def match_id_for_video(video_path: Path) -> str:
    match = re.fullmatch(r"match\s*\((\d+)\)", video_path.stem, re.IGNORECASE)
    if match:
        return f"match_{int(match.group(1))}"
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", video_path.stem).strip("_")
    if not safe_name:
        raise ValueError("Cannot derive a match ID from video filename")
    return safe_name


def extract_frames(
    video_path: Path,
    output_root: Path = OUT_DIR,
    target_fps: float = TARGET_FPS,
    resize_to: tuple[int, int] = RESIZE_TO,
) -> dict[str, object]:
    video_path = Path(video_path)
    output_root = Path(output_root)
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {video_path}")
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("target_fps must be a positive finite number")
    if len(resize_to) != 2 or any(width <= 0 for width in resize_to):
        raise ValueError("resize_to must contain two positive dimensions")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video: {video_path}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(source_fps) or source_fps <= 0:
        capture.release()
        raise ValueError("Video FPS metadata is invalid")

    match_id = match_id_for_video(video_path)
    frames_dir = output_root / match_id
    frames_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = frames_dir / "metadata.json"
    previous_metadata: dict[str, object] | None = None
    if metadata_path.is_file():
        try:
            previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous_metadata = None
    previous_processing = (
        previous_metadata.get("processing_metadata")
        if previous_metadata and isinstance(previous_metadata, dict)
        else None
    )
    same_sampling = (
        isinstance(previous_processing, dict)
        and previous_processing.get("target_fps") == target_fps
        and previous_processing.get("frame_width") == resize_to[0]
        and previous_processing.get("frame_height") == resize_to[1]
    )
    duration = frame_count / source_fps if frame_count > 0 else 0.0
    sampled_frames: list[dict[str, object]] = []

    source_index = 0
    output_index = 0
    next_sample_time = 0.0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        timestamp = source_index / source_fps
        if timestamp + 1e-9 >= next_sample_time:
            resized = cv2.resize(frame, resize_to, interpolation=cv2.INTER_AREA)
            frame_name = f"frame_{output_index:05d}.jpg"
            frame_path = frames_dir / frame_name
            if not (same_sampling and frame_path.is_file()) and not cv2.imwrite(str(frame_path), resized):
                capture.release()
                raise IOError(f"Cannot write frame: {frame_path}")
            sampled_frames.append(
                {
                    "frame_index": output_index,
                    "source_frame_index": source_index,
                    "timestamp": timestamp,
                    "frame": frame_name,
                }
            )
            output_index += 1
            next_sample_time = output_index / target_fps
        source_index += 1

    capture.release()
    metadata = {
        "match_id": match_id,
        "video": video_path.name,
        "video_metadata": {
            "fps": source_fps,
            "width": source_width,
            "height": source_height,
            "frame_count": frame_count,
            "duration": duration,
        },
        "processing_metadata": {
            "target_fps": target_fps,
            "frame_width": resize_to[0],
            "frame_height": resize_to[1],
        },
        "frames": sampled_frames,
    }
    (frames_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract timestamp-based MatchIQ frames")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--target-fps", type=float, default=TARGET_FPS)
    parser.add_argument("--width", type=int, default=RESIZE_TO[0])
    parser.add_argument("--height", type=int, default=RESIZE_TO[1])
    args = parser.parse_args()
    extract_frames(
        args.video,
        target_fps=args.target_fps,
        resize_to=(args.width, args.height),
    )


if __name__ == "__main__":
    main()
