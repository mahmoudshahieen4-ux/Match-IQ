import math
from collections import defaultdict
from typing import Any

PITCH_TOP_RATIO = 0.42


def _finite_number(value: Any, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be numeric") from error
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _track_id(value: Any) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        track_id = int(value)
    except (TypeError, ValueError):
        return None
    return track_id if track_id >= 0 else None


def build_match_document(
    match_id: str,
    frame_metadata: list[dict[str, Any]],
    tracking_rows: list[dict[str, Any]],
    assignments: dict[int, dict[str, Any]],
    video_metadata: dict[str, Any],
    processing_metadata: dict[str, Any],
) -> dict[str, Any]:
    frames_by_index: dict[int, dict[str, Any]] = {}
    frames_by_name: dict[str, dict[str, Any]] = {}
    for entry in frame_metadata:
        frame_index = int(entry["frame_index"])
        frame_name = str(entry["frame"])
        timestamp = _finite_number(entry["timestamp"], "frame timestamp")
        if (
            frame_index < 0
            or timestamp < 0
            or frame_index in frames_by_index
            or frame_name in frames_by_name
        ):
            raise ValueError("Frame metadata has a negative or duplicate frame index")
        frame = {
            "frame_index": frame_index,
            "source_frame_index": entry.get("source_frame_index"),
            "timestamp": timestamp,
            "frame": frame_name,
            "detections": [],
        }
        frames_by_index[frame_index] = frame
        frames_by_name[frame_name] = frame

    seen_detections: set[tuple[Any, ...]] = set()
    frame_width = processing_metadata.get("frame_width")
    frame_height = processing_metadata.get("frame_height")
    for row in tracking_rows:
        frame_name = str(row.get("image", ""))
        frame = frames_by_name.get(frame_name)
        if frame is None:
            try:
                frame = frames_by_index.get(int(row["frame"]))
            except (KeyError, TypeError, ValueError):
                frame = None
        if frame is None:
            raise ValueError(f"Tracking record references an unknown frame: {frame_name}")

        class_name = str(row.get("class", "")).strip()
        try:
            class_id = int(row["class_id"]) if row.get("class_id") not in (None, "") else (
                0 if class_name == "person" else 32 if class_name == "sports ball" else -1
            )
        except (TypeError, ValueError):
            raise ValueError(f"Invalid class ID for frame {frame_name}")
        if not class_name or class_id < 0:
            raise ValueError(f"Invalid class data for frame {frame_name}")

        coordinates = [
            _finite_number(row.get(key), f"bbox {key}")
            for key in ("x1", "y1", "x2", "y2")
        ]
        x1, y1, x2, y2 = coordinates
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid bounding box in frame {frame_name}")
        if (
            (isinstance(frame_width, (int, float)) and x2 > frame_width)
            or (isinstance(frame_height, (int, float)) and y2 > frame_height)
        ):
            raise ValueError(f"Bounding box exceeds frame bounds in frame {frame_name}")
        confidence = _finite_number(row.get("confidence"), "detection confidence")
        if not 0 <= confidence <= 1:
            raise ValueError(f"Detection confidence is outside [0, 1] in frame {frame_name}")

        track_id = _track_id(row.get("track_id"))
        team_id = None
        team_confidence = None
        on_pitch_value = str(row.get("on_pitch", "")).strip().lower()
        on_pitch = True if on_pitch_value == "true" else False if on_pitch_value == "false" else None
        is_out_of_pitch = on_pitch is False
        role = (
            "out_of_pitch_person"
            if class_name == "person" and on_pitch is False
            else "unknown"
            if class_name == "person" and on_pitch is None
            else "outfield_player"
            if class_name == "person" and on_pitch is True
            else "sports_ball"
            if class_name == "sports ball"
            else "unknown"
        )
        assignment = (
            assignments.get(track_id)
            if role == "outfield_player" and track_id is not None
            else None
        )
        if assignment is not None:
            try:
                candidate_cluster = (
                    int(assignment["team_id"])
                    if assignment.get("team_id") is not None
                    else -1
                )
                candidate_confidence = _finite_number(
                    assignment["team_confidence"], "team confidence"
                )
                assignment_role = str(assignment.get("role", "player"))
            except (KeyError, TypeError, ValueError):
                candidate_cluster, candidate_confidence, assignment_role = -1, 0.0, "unknown"
            if (
                assignment_role == "player"
                and candidate_cluster >= 0
                and 0 <= candidate_confidence <= 1
            ):
                team_id = candidate_cluster + 1
                team_confidence = candidate_confidence
                role = "player"
            elif assignment_role in ("referee", "goalkeeper", "unknown"):
                role = assignment_role

        detection = {
            "class_id": class_id,
            "class_name": class_name,
            "confidence": confidence,
            "bbox": coordinates,
            "track_id": track_id,
            "team_id": team_id,
            "team_confidence": team_confidence,
            "role": role,
            "is_out_of_pitch": is_out_of_pitch,
            "on_pitch": on_pitch,
        }
        unique_key = (
            frame["frame_index"], class_id, track_id, tuple(coordinates)
        )
        if unique_key in seen_detections:
            continue
        seen_detections.add(unique_key)
        frame["detections"].append(detection)

    frames = [frames_by_index[index] for index in sorted(frames_by_index)]
    person_detections = [
        detection
        for frame in frames
        for detection in frame["detections"]
        if detection["class_name"] == "person"
    ]
    on_pitch_person_detections = [
        detection
        for detection in person_detections
        if detection.get("on_pitch") is True
    ]
    off_pitch_person_detections = [
        detection
        for detection in person_detections
        if detection.get("on_pitch") is False
    ]
    tracked_ids = {
        detection["track_id"]
        for detection in on_pitch_person_detections
        if detection["track_id"] is not None
        and detection.get("role") != "referee"
    }
    ball_detections = sum(
        detection["class_name"] == "sports ball"
        for frame in frames
        for detection in frame["detections"]
    )
    team_players = {
        team_id: {
            detection["track_id"]
            for detection in on_pitch_person_detections
            if detection["team_id"] == team_id and detection["track_id"] is not None
        }
        for team_id in {
            detection["team_id"]
            for detection in on_pitch_person_detections
            if detection["team_id"] is not None
        }
    }
    tracked_timestamps: dict[int, list[float]] = defaultdict(list)
    for frame in frames:
        for detection in frame["detections"]:
            if (
                detection["class_name"] == "person"
                and detection.get("on_pitch") is True
                and detection["track_id"] is not None
            ):
                tracked_timestamps[detection["track_id"]].append(frame["timestamp"])
    tracking_durations = {
        str(track_id): round(max(timestamps) - min(timestamps), 3)
        for track_id, timestamps in tracked_timestamps.items()
    }
    total_detections = sum(len(frame["detections"]) for frame in frames)
    role_tracks = {
        role: {
            detection["track_id"]
            for frame in frames
            for detection in frame["detections"]
            if (
                detection.get("on_pitch") is True
                and detection.get("role") == role
                and detection["track_id"] is not None
            )
        }
        for role in ("referee", "goalkeeper", "unknown")
    }
    unassigned_pitch_tracks = {
        detection["track_id"]
        for detection in on_pitch_person_detections
        if (
            detection["track_id"] is not None
            and detection.get("role") in ("player", "outfield_player", "unknown")
            and detection["team_id"] is None
        )
    }
    unassigned_pitch_detections = sum(
        detection["team_id"] is None
        and detection.get("role") in ("player", "outfield_player", "unknown")
        for detection in on_pitch_person_detections
    )

    return {
        "schema_version": 2,
        "match_id": match_id,
        "video_metadata": video_metadata,
        "processing_metadata": processing_metadata,
        "statistics": {
            "total_processed_frames": len(frames),
            "total_person_detections": len(on_pitch_person_detections),
            "on_pitch_person_detections": len(on_pitch_person_detections),
            "off_pitch_person_detections": len(off_pitch_person_detections),
            "unknown_pitch_person_detections": sum(
                detection.get("on_pitch") is None
                for detection in person_detections
            ),
            "unique_tracked_players": len(tracked_ids),
            "total_ball_detections": ball_detections,
            "players_per_team": {
                str(team_id): len(track_ids)
                for team_id, track_ids in sorted(team_players.items())
            },
            "referee_tracks": len(role_tracks["referee"]),
            "goalkeeper_tracks": len(role_tracks["goalkeeper"]),
            "unknown_pitch_tracks": len(role_tracks["unknown"]),
            "unassigned_pitch_tracks": len(unassigned_pitch_tracks),
            "unassigned_pitch_detections": unassigned_pitch_detections,
            "average_detections_per_frame": (
                total_detections / len(frames) if frames else 0.0
            ),
            "tracking_duration_seconds": tracking_durations,
        },
        "frames": frames,
    }
