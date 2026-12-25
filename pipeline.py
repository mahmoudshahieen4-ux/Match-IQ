import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from match_data import build_match_document
from preprocess import extract_frames


ROOT = Path(__file__).resolve().parent
MODULE_ROOT = ROOT / "matchiq-football-analysis"
TEAM_MODULE_ROOT = MODULE_ROOT / "team_classifiaction"
sys.path.insert(0, str(MODULE_ROOT))
sys.path.insert(0, str(TEAM_MODULE_ROOT))

import tracking
import feature_extractor
import jersey_cropper
import team_assigner
import team_classifier
import team_visualizer


LOGGER = logging.getLogger("matchiq.pipeline")
MODEL_PATH = ROOT / "yolo11s.pt"
MATCH_OUTPUT_ROOT = ROOT / "outputs" / "matches"
CONFIDENCE = 0.25
IMAGE_SIZE = 1280
N_CLUSTERS = 2


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def read_assignments(path: Path) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    assignments = {}
    for row in read_csv(path):
        if not row.get("track_id") or not row.get("team_cluster"):
            continue
        try:
            track_id = int(row["track_id"])
            team_id = int(row["team_cluster"])
            confidence = float(row["voting_confidence"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid team assignment in {path}: {row}") from error
        assignments[track_id] = {
            "team_id": team_id,
            "team_confidence": confidence,
        }
    return assignments


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )
    json.loads(temporary_path.read_text(encoding="utf-8"))
    temporary_path.replace(path)


def run_match(
    video_path: Path,
    target_fps: float = 5.0,
    confidence: float = CONFIDENCE,
    image_size: int = IMAGE_SIZE,
    team_clusters: int = N_CLUSTERS,
    classify_teams: bool = True,
) -> Path:
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {video_path}")
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    if team_clusters < 2:
        raise ValueError("team_clusters must be at least 2")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO model weights not found: {MODEL_PATH}")

    feature_model = feature_extractor.load_model() if classify_teams else None
    match = extract_frames(video_path, target_fps=target_fps)
    match_id = str(match["match_id"])
    frames_dir = ROOT / "outputs" / "frames" / match_id

    LOGGER.info("Loading YOLO11 model: %s", MODEL_PATH)
    detector = YOLO(str(MODEL_PATH))
    tracking.CONFIDENCE = confidence
    tracking.IMAGE_SIZE = image_size
    tracking.process_match(frames_dir, model=detector)

    if classify_teams:
        jersey_cropper.process_match(match_id)
        if feature_model is None:
            raise RuntimeError("ResNet18 feature model was not initialized")
        feature_extractor.process_match(match_id, feature_model)
        team_classifier.process_match(match_id, n_clusters=team_clusters)
        team_assigner.process_match(match_id)

    tracking_csv = ROOT / "outputs" / "tracking" / match_id / "tracking_detections.csv"
    assignment_csv = (
        ROOT
        / "outputs"
        / "team_classification"
        / "final"
        / match_id
        / "player_team_assignments.csv"
    )
    metadata = json.loads(
        (frames_dir / "metadata.json").read_text(encoding="utf-8")
    )
    processing_metadata = {
        **metadata["processing_metadata"],
        "detector": "YOLO11s",
        "tracker": "BoT-SORT",
        "confidence_threshold": confidence,
        "image_size": image_size,
        "class_ids": [0, 32],
        "team_classifier": "ResNet18 + K-Means" if classify_teams else None,
        "team_clusters": team_clusters if classify_teams else None,
        "reid_enabled": False,
    }
    document = build_match_document(
        match_id=match_id,
        frame_metadata=metadata["frames"],
        tracking_rows=read_csv(tracking_csv),
        assignments=read_assignments(assignment_csv) if classify_teams else {},
        video_metadata=metadata["video_metadata"],
        processing_metadata=processing_metadata,
    )

    output_path = MATCH_OUTPUT_ROOT / f"{match_id}.json"
    write_json(output_path, document)
    write_json(
        ROOT / "outputs" / "detections" / f"{match_id}.json",
        document["frames"],
    )

    team_visualizer.VIDEO_FPS = target_fps
    team_visualizer.process_match(match_id)
    LOGGER.info(
        "Completed %s: %d frames, %d tracked players, %d ball detections -> %s",
        match_id,
        document["statistics"]["total_processed_frames"],
        document["statistics"]["unique_tracked_players"],
        document["statistics"]["total_ball_detections"],
        output_path,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run preprocessing, YOLO11/BoT-SORT, team classification, and export."
    )
    parser.add_argument("--video", required=True, type=Path, help="Input match video")
    parser.add_argument("--target-fps", type=float, default=5.0)
    parser.add_argument("--confidence", type=float, default=CONFIDENCE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--team-clusters", type=int, default=N_CLUSTERS)
    parser.add_argument("--skip-team-classification", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    output_path = run_match(
        args.video.resolve(),
        target_fps=args.target_fps,
        confidence=args.confidence,
        image_size=args.image_size,
        team_clusters=args.team_clusters,
        classify_teams=not args.skip_team_classification,
    )
    print(f"[DONE] Unified match data: {output_path}")


if __name__ == "__main__":
    main()
