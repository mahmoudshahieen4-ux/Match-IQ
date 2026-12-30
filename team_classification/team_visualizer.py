import csv
import re
import cv2
import colorsys

from pathlib import Path
from collections import defaultdict


# =====================================
# Paths and Settings
# =====================================

ROOT = Path(__file__).resolve().parents[1]
FRAMES_ROOT = ROOT / "outputs" / "frames"
TRACKING_ROOT = ROOT / "outputs" / "tracking"

ASSIGNMENTS_ROOT = Path(
    ROOT / "outputs" / "team_classification" / "final"
)

OUTPUT_ROOT = Path(
    ROOT / "outputs" / "team_classification" / "visualization"
)

VIDEO_FPS = 5

# OpenCV uses BGR format
TEAM_COLORS = {
    0: (0, 0, 255),       # Red
    1: (255, 0, 0),       # Blue
}

UNKNOWN_COLOR = (128, 128, 128)
OUT_OF_PITCH_COLOR = (190, 190, 190)
PITCH_TOP_RATIO = 0.42


def team_color(team_id):
    if team_id in TEAM_COLORS:
        return TEAM_COLORS[team_id]
    red, green, blue = colorsys.hsv_to_rgb((team_id * 0.61803398875) % 1, 0.75, 0.95)
    return (round(blue * 255), round(green * 255), round(red * 255))

# =====================================
# Natural Sorting
# =====================================

def natural_key(name):

    name = str(name)

    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    ]


# =====================================
# Load Player Team Assignments
# =====================================

def load_team_assignments(csv_path):

    assignments = {}
    confidences = {}
    roles = {}

    with open(csv_path, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        for row in reader:

            track_id = row["track_id"]
            role = row.get("role", "")
            roles[track_id] = role or "unknown"
            if row.get("team_cluster"):
                team_id = int(row["team_cluster"])
                assignments[track_id] = team_id
            roles[track_id] = row.get("role", "player")
            try:
                confidences[track_id] = float(row["voting_confidence"])
            except (KeyError, TypeError, ValueError):
                confidences[track_id] = None

    return assignments, confidences, roles


# =====================================
# Load Tracking Detections
# =====================================

def load_tracking_data(csv_path):

    detections_by_frame = defaultdict(list)

    with open(csv_path, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        required_columns = {
            "image", "track_id", "class",
            "x1", "y1", "x2", "y2"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "Tracking CSV is missing bounding box columns. "
                "Please regenerate it using the updated tracking.py."
            )

        for row in reader:

            detections_by_frame[row["image"]].append(row)

    return detections_by_frame


# =====================================
# Draw Player Information
# =====================================

def draw_detection(frame, detection, assignments, confidences=None, roles=None):

    class_name = detection.get("class", "")
    track_id = detection.get("track_id", "")

    if class_name == "sports ball":
        color = (0, 191, 255)
        label = f"Ball {float(detection['confidence']):.2f}"
    else:
        is_out_of_pitch = str(detection.get("on_pitch", "")).lower() == "false"
        role = (roles or {}).get(track_id, "unknown")

        team_id = None if is_out_of_pitch else assignments.get(track_id)

        if is_out_of_pitch:
            color = OUT_OF_PITCH_COLOR
            team_label = "Outside pitch"
        elif team_id is None:
            color = UNKNOWN_COLOR
            team_label = (
                "Referee" if role == "referee"
                else "Goalkeeper" if role == "goalkeeper"
                else "Pitch state uncertain"
            )
            if role == "referee":
                color = (0, 165, 255)
            elif role == "goalkeeper":
                color = (255, 0, 255)

        else:
            color = team_color(team_id)
            team_label = f"Team {team_id + 1}"
            confidence = (confidences or {}).get(track_id)
            if confidence is not None:
                team_label += f" {confidence:.0%}"
        label = " | ".join(
            value for value in (
                f"ID: {track_id}" if track_id else "",
                team_label,
                f"{float(detection['confidence']):.2f}",
            ) if value
        )

    x1 = int(float(detection["x1"]))
    y1 = int(float(detection["y1"]))
    x2 = int(float(detection["x2"]))
    y2 = int(float(detection["y2"]))

    height, width = frame.shape[:2]

    # Keep coordinates inside the frame
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))

    if x2 <= x1 or y2 <= y1:
        return

    # Draw bounding box
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    # Player label
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2

    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness
    )

    # Background for text
    label_y = max(y1, text_height + 10)

    cv2.rectangle(
        frame,
        (x1, label_y - text_height - 8),
        (x1 + text_width + 8, label_y + baseline),
        color,
        -1
    )

    cv2.putText(
        frame,
        label,
        (x1 + 4, label_y - 4),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


# =====================================
# Draw Team Legend
# =====================================

def draw_legend(frame, team_ids):

    font = cv2.FONT_HERSHEY_SIMPLEX

    for index, team_id in enumerate(sorted(team_ids)):
        cv2.putText(
            frame,
            f"TEAM {team_id + 1}",
            (25, 35 + index * 35),
            font,
            0.8,
            team_color(team_id),
            2,
            cv2.LINE_AA
        )


# =====================================
# Process One Match
# =====================================

def process_match(match_name):

    print(f"\n[INFO] Processing match: {match_name}")

    frames_dir = FRAMES_ROOT / match_name

    tracking_csv = (
        TRACKING_ROOT
        / match_name
        / "tracking_with_pitch.csv"
    )

    assignments_csv = (
        ASSIGNMENTS_ROOT
        / match_name
        / "player_team_assignments.csv"
    )

    output_dir = OUTPUT_ROOT / match_name

    annotated_dir = output_dir / "annotated_frames"

    annotated_dir.mkdir(parents=True, exist_ok=True)
    for stale_frame in annotated_dir.glob("frame_*.jpg"):
        stale_frame.unlink()

    output_video = output_dir / "team_classified.mp4"
    if output_video.is_file():
        output_video.unlink()

    # Check input files
    if not frames_dir.exists():
        print(f"[ERROR] Frames directory not found: {frames_dir}")
        return

    if not tracking_csv.exists():
        print(f"[ERROR] Tracking CSV not found: {tracking_csv}")
        return

    # Load data
    assignments, confidences, roles = (
        load_team_assignments(assignments_csv)
        if assignments_csv.exists()
        else ({}, {}, {})
    )

    detections_by_frame = load_tracking_data(tracking_csv)

    image_paths = sorted(
        frames_dir.glob("*.jpg"),
        key=natural_key
    )

    if not image_paths:
        print("[ERROR] No frames found.")
        return

    print(f"[INFO] Frames: {len(image_paths)}")
    print(f"[INFO] Assigned players: {len(assignments)}")

    video_writer = None

    try:

        for index, image_path in enumerate(image_paths):

            frame = cv2.imread(str(image_path))

            if frame is None:
                print(f"[WARNING] Could not read: {image_path}")
                continue

            # Get detections for current frame
            detections = detections_by_frame.get(
                image_path.name,
                []
            )

            # Draw players
            for detection in detections:

                draw_detection(
                    frame,
                    detection,
                    assignments,
                    confidences,
                    roles
                )

            # Draw legend
            if assignments:
                draw_legend(frame, set(assignments.values()))

            # Initialize video writer
            if video_writer is None:

                height, width = frame.shape[:2]

                fourcc = cv2.VideoWriter_fourcc(
                    *"mp4v"
                )

                video_writer = cv2.VideoWriter(
                    str(output_video),
                    fourcc,
                    VIDEO_FPS,
                    (width, height)
                )

                if not video_writer.isOpened():
                    raise OSError(f"Could not create output video: {output_video}")

            # Save annotated frame
            if not cv2.imwrite(str(annotated_dir / image_path.name), frame):
                raise OSError(f"Could not write annotated frame: {annotated_dir / image_path.name}")

            # Add frame to video
            video_writer.write(frame)

            if (index + 1) % 100 == 0:
                print(
                    f"[INFO] Processed "
                    f"{index + 1}/{len(image_paths)} frames"
                )

    finally:

        if video_writer is not None:
            video_writer.release()

    print("\n[DONE] Visualization completed.")

    print(f"[VIDEO] {output_video}")
    print(f"[FRAMES] {annotated_dir}")


# =====================================
# Main
# =====================================

if __name__ == "__main__":

    if not FRAMES_ROOT.exists():
        print("[ERROR] Frames directory not found.")
        raise SystemExit(1)

    matches = sorted(
        [path.name
        for path in FRAMES_ROOT.iterdir()
        if path.is_dir()] , key=lambda name: natural_key(name)
    )

    if not matches:
        print("[ERROR] No match folders found.")
        raise SystemExit(1)

    for match_name in matches:
        process_match(match_name)

    print("\n[FINISHED] All matches processed.")
