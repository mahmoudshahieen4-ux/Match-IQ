import argparse
import json
import math
import re
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs" / "frames"
TARGET_FPS = 5.0
RESIZE_TO = (1280, 720)


def natural_key(path: Path) -> list[object]:
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", path.name)]


def match_id_for_video(video_path: Path) -> str:
    match = re.fullmatch(r"match\s*\((\d+)\)", video_path.stem, re.IGNORECASE)
    if match:
        return f"match_{int(match.group(1))}"
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", video_path.stem).strip("_")
    if not safe_name:
        raise ValueError(f"Cannot derive a match ID from video filename: {video_path.name}")
    return safe_name


def extract_frames(
    video_path: Path,
    output_root: Path = OUT_DIR,
    target_fps: float = TARGET_FPS,
    resize_to: tuple[int, int] = RESIZE_TO,
) -> dict[str, object]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {video_path}")
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("target_fps must be a positive finite number")
    if len(resize_to) != 2 or min(resize_to) <= 0:
        raise ValueError("resize_to must contain positive width and height")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Unable to open input video: {video_path}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(source_fps) or source_fps <= 0 or source_width <= 0 or source_height <= 0:
        capture.release()
        raise ValueError(f"Video has invalid metadata: {video_path}")

    match_id = match_id_for_video(video_path)
    save_dir = output_root / match_id
    save_dir.mkdir(parents=True, exist_ok=True)

    sampled_frames: list[dict[str, object]] = []
    source_index = 0
    sample_index = 0
    next_sample_time = 0.0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            timestamp = source_index / source_fps
            if timestamp + 1e-9 >= next_sample_time:
                if frame.shape[1] != resize_to[0] or frame.shape[0] != resize_to[1]:
                    frame = cv2.resize(frame, resize_to, interpolation=cv2.INTER_AREA)
                frame_name = f"frame_{sample_index:05d}.jpg"
                frame_path = save_dir / frame_name
                if frame_path.is_file():
                    cached_frame = cv2.imread(str(frame_path))
                    if (
                        cached_frame is None
                        or cached_frame.shape[1] != resize_to[0]
                        or cached_frame.shape[0] != resize_to[1]
                    ):
                        raise ValueError(
                            f"Existing extracted frame is unreadable or has the wrong size: {frame_path}"
                        )
                elif not cv2.imwrite(str(frame_path), frame):
                    raise OSError(f"Unable to write extracted frame: {frame_path}")
                sampled_frames.append({
                    "frame_index": sample_index,
                    "source_frame_index": source_index,
                    "timestamp": round(timestamp, 6),
                    "frame": frame_name,
                })
                sample_index += 1
                next_sample_time = sample_index / target_fps
            source_index += 1
    finally:
        capture.release()

    metadata = {
        "match_id": match_id,
        "video_filename": video_path.name,
        "video_metadata": {
            "fps": source_fps,
            "width": source_width,
            "height": source_height,
            "frame_count": source_frame_count,
            "duration": source_frame_count / source_fps if source_frame_count else 0.0,
        },
        "processing_metadata": {
            "target_fps": target_fps,
            "frame_width": resize_to[0],
            "frame_height": resize_to[1],
        },
        "frames": sampled_frames,
    }
    (save_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract evenly sampled frames from match videos.")
    parser.add_argument("--video", type=Path, help="Process one video; otherwise process data/*.mp4")
    parser.add_argument("--target-fps", type=float, default=TARGET_FPS)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--width", type=int, default=RESIZE_TO[0])
    parser.add_argument("--height", type=int, default=RESIZE_TO[1])
    args = parser.parse_args()

    videos = [args.video] if args.video else sorted(DATA_DIR.glob("*.mp4"), key=natural_key)
    if not videos:
        raise FileNotFoundError(f"No input videos found in {DATA_DIR}")
    for video in videos:
        result = extract_frames(video, args.output_dir, args.target_fps, (args.width, args.height))
        print(
            f"[DONE] {video.name}: {len(result['frames'])} frames at target "
            f"{args.target_fps:g} FPS -> {args.output_dir / result['match_id']}"
        )


if __name__ == "__main__":
    main()
