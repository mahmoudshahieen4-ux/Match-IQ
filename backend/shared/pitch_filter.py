import json
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


DEFAULT_GREEN_H_RANGE = (35, 95)
DEFAULT_GREEN_S_MIN = 35
DEFAULT_GREEN_V_MIN = 25


def estimate_green_mask(
    frame: np.ndarray,
    h_range: tuple[int, int] = DEFAULT_GREEN_H_RANGE,
    s_min: int = DEFAULT_GREEN_S_MIN,
    v_min: int = DEFAULT_GREEN_V_MIN,
) -> tuple[np.ndarray, dict]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width = frame.shape[:2]

    lower = np.array([max(0, h_range[0]), s_min, v_min], dtype=np.uint8)
    upper = np.array([min(179, h_range[1]), 255, 255], dtype=np.uint8)
    broad = cv2.inRange(hsv, lower, upper)

    strip = hsv[max(0, int(height * 0.35)):height]
    green_pixels = strip[
        (strip[:, :, 1] >= s_min)
        & (strip[:, :, 2] >= v_min)
        & (strip[:, :, 0] >= h_range[0])
        & (strip[:, :, 0] <= h_range[1])
    ]
    dominant_h = None
    if green_pixels.size:
        histogram = np.bincount(green_pixels[:, 0].astype(np.int32), minlength=180)
        peak = int(np.argmax(histogram))
        if peak >= h_range[0] and peak <= h_range[1]:
            dominant_h = peak
            adaptive = cv2.inRange(
                hsv,
                np.array([max(h_range[0], peak - 10), s_min, v_min], dtype=np.uint8),
                np.array([min(h_range[1], peak + 12), 255, 255], dtype=np.uint8),
            )
            broad = cv2.bitwise_or(broad, adaptive)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(broad, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    largest = np.zeros_like(mask)
    selected_component = -1
    if count > 1:
        components = []
        for component in range(1, count):
            x, y, w, h, area = stats[component]
            center_y = y + h / 2
            lower_score = max(0, center_y / max(height, 1))
            components.append((area * (0.5 + lower_score), component))
        _, selected_component = max(components)
        largest = np.where(labels == selected_component, 255, 0).astype(np.uint8)

    padded = cv2.copyMakeBorder(
        largest, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 255)
    filled = cv2.bitwise_or(padded, cv2.bitwise_not(flood))
    mask = filled[1:-1, 1:-1]

    green_fraction = float(np.mean(mask > 0))
    return mask, {
        "dominant_hue": dominant_h,
        "green_fraction": round(green_fraction, 4),
        "component": selected_component,
        "hsv_range": [h_range[0], h_range[1]],
    }


def detect_touchline(
    frame: np.ndarray,
    grass_mask: np.ndarray,
    min_line_fraction: float = 0.55,
) -> dict:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white_lines = cv2.inRange(
        hsv,
        np.array([0, 0, 165], dtype=np.uint8),
        np.array([179, 90, 255], dtype=np.uint8),
    )
    lines = cv2.HoughLinesP(
        white_lines,
        rho=1,
        theta=np.pi / 180,
        threshold=max(20, frame.shape[1] // 16),
        minLineLength=max(30, frame.shape[1] // 6),
        maxLineGap=20,
    )
    height, width = grass_mask.shape[:2]
    candidates = []
    if lines is not None:
        for line in lines.reshape(-1, 4):
            x1, y1, x2, y2 = map(int, line)
            dx = x2 - x1
            dy = y2 - y1
            length = math.hypot(dx, dy)
            if length == 0:
                continue
            sample_count = max(10, int(length / 8))
            positions = np.linspace(0.1, 0.9, sample_count)
            line_x = np.clip(
                np.rint(x1 + positions * dx).astype(int), 0, width - 1
            )
            line_y = np.clip(
                np.rint(y1 + positions * dy).astype(int), 0, height - 1
            )
            if float(np.mean(white_lines[line_y, line_x] > 0)) < min_line_fraction:
                continue

            normal_x = -dy / length
            normal_y = dx / length
            offset = max(4, int(min(height, width) * 0.018))
            plus_x = np.clip(np.rint(line_x + normal_x * offset).astype(int), 0, width - 1)
            plus_y = np.clip(np.rint(line_y + normal_y * offset).astype(int), 0, height - 1)
            minus_x = np.clip(np.rint(line_x - normal_x * offset).astype(int), 0, width - 1)
            minus_y = np.clip(np.rint(line_y - normal_y * offset).astype(int), 0, height - 1)
            plus_grass = float(np.mean(grass_mask[plus_y, plus_x] > 0))
            minus_grass = float(np.mean(grass_mask[minus_y, minus_x] > 0))
            inside_side = 1 if plus_grass >= minus_grass else -1
            inside_fraction = max(plus_grass, minus_grass)
            outside_fraction = min(plus_grass, minus_grass)
            if (
                inside_fraction < min_line_fraction
                or inside_fraction - outside_fraction < 0.25
            ):
                continue
            candidates.append(
                (
                    length * (inside_fraction - outside_fraction),
                    {
                        "visible": True,
                        "line": [x1, y1, x2, y2],
                        "inside_side": inside_side,
                        "grass_boundary_y": (
                            (y1 + y2) // 2
                            if abs(dy) <= max(3, length * 0.08)
                            else None
                        ),
                    },
                )
            )

    if not candidates:
        return {
            "visible": False,
            "line": None,
            "inside_side": None,
            "grass_boundary_y": None,
        }
    return max(candidates, key=lambda candidate: candidate[0])[1]


def load_manual_polygon(match_id: str, config_path: Path | None = None) -> list[list[float]] | None:
    if config_path is None:
        config_path = Path(__file__).resolve().parent / "pitch_config.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    match_config = config.get(match_id, {})
    polygon = match_config.get("pitch_polygon")
    if not isinstance(polygon, list) or len(polygon) < 3:
        return None
    if not all(isinstance(point, list) and len(point) == 2 for point in polygon):
        return None
    return polygon


def footpoint_is_on_pitch(
    bbox: Iterable[float],
    grass_mask: np.ndarray,
    touchline: dict | None = None,
    polygon: list[list[float]] | None = None,
) -> bool:
    x1, y1, x2, y2 = map(float, bbox)
    height, width = grass_mask.shape[:2]
    foot_x = int(np.clip((x1 + x2) / 2, 0, width - 1))
    foot_y = int(np.clip(y2, 0, height - 1))

    if polygon is not None:
        polygon_array = np.array(polygon, dtype=np.float32)
        polygon_array[:, 0] *= width
        polygon_array[:, 1] *= height
        return cv2.pointPolygonTest(polygon_array, (float(foot_x), float(foot_y)), False) >= 0

    strip_start = max(0, foot_y - 2)
    strip_end = min(height, foot_y + 7)
    strip_width = max(3, int((x2 - x1) * 0.12))
    strip = grass_mask[
        strip_start:strip_end,
        max(0, foot_x - strip_width):min(width, foot_x + strip_width + 1),
    ]
    grass_fraction = float(np.mean(strip > 0)) if strip.size else 0.0

    if not grass_fraction >= 0.55:
        return False
    if touchline and touchline.get("visible"):
        line = touchline.get("line")
        if line is not None:
            x1, y1, x2, y2 = line
            side = (x2 - x1) * (foot_y - y1) - (y2 - y1) * (foot_x - x1)
            projection = (
                ((foot_x - x1) * (x2 - x1) + (foot_y - y1) * (y2 - y1))
                / max((x2 - x1) ** 2 + (y2 - y1) ** 2, 1)
            )
            if 0 <= projection <= 1 and side * touchline["inside_side"] < -4:
                return False
        else:
            boundary_y = touchline.get("grass_boundary_y")
            if boundary_y is not None and foot_y < boundary_y - 4:
                return False
    return True


def aggregate_track_pitch_states(
    states: dict[int, list[bool | None]],
) -> dict[int, bool | None]:
    result = {}
    for track_id, track_states in states.items():
        valid = [state for state in track_states if state is not None]
        if not valid:
            result[track_id] = None
            continue
        true_count = sum(valid)
        ratio = true_count / len(valid)
        if ratio > 0.5:
            result[track_id] = True
        else:
            result[track_id] = False
    return result


def process_tracking_csv(
    tracking_csv: Path,
    frames_dir: Path,
    output_csv: Path,
    manual_polygon: list[list[float]] | None = None,
) -> tuple[dict[int, bool | None], dict]:
    import csv

    rows = []
    states: dict[int, list[bool | None]] = {}
    touchline_counts = {"visible": 0, "fallback": 0}
    frame_cache: dict[str, tuple[np.ndarray, dict]] = {}
    with tracking_csv.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            rows.append(row)

    required = {"frame", "image", "track_id", "class", "x1", "y1", "x2", "y2"}
    if rows and not required.issubset(fieldnames):
        raise ValueError("Tracking CSV is missing required pitch-filter columns")
    if "on_pitch" not in fieldnames:
        fieldnames.extend(["on_pitch", "pitch_line_status", "foot_x", "foot_y"])

    for row in rows:
        if row.get("class") != "person":
            row["on_pitch"] = ""
            row["pitch_line_status"] = "ball_or_no_track"
            continue
        image_name = row["image"]
        cached = frame_cache.get(image_name)
        if cached is None:
            frame = cv2.imread(str(frames_dir / image_name))
            if frame is None:
                raise FileNotFoundError(
                    f"Pitch filtering could not read frame: {frames_dir / image_name}"
                )
            grass_mask, grass_info = estimate_green_mask(frame)
            touchline_status = detect_touchline(frame, grass_mask)
            frame_cache[image_name] = (grass_mask, touchline_status)
        else:
            grass_mask, touchline_status = cached
        try:
            bbox = [
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"]),
            ]
        except (TypeError, ValueError):
            raise ValueError(
                f"Pitch filtering received an invalid bbox for track {row.get('track_id')}"
            )

        on_pitch = footpoint_is_on_pitch(
            bbox,
            grass_mask,
            touchline_status,
            manual_polygon,
        )
        foot_x = int((bbox[0] + bbox[2]) / 2)
        foot_y = int(bbox[3])
        row["on_pitch"] = "true" if on_pitch else "false"
        row["pitch_line_status"] = (
            "touchline_visible" if touchline_status["visible"] else "touchline_fallback_grass"
        )
        row["foot_x"] = str(foot_x)
        row["foot_y"] = str(foot_y)
        touchline_counts["visible" if touchline_status["visible"] else "fallback"] += 1
        if row.get("track_id"):
            try:
                track_id = int(row["track_id"])
            except ValueError as error:
                raise ValueError(f"Invalid person track ID: {row['track_id']}") from error
            states.setdefault(track_id, []).append(on_pitch)

    track_states = aggregate_track_pitch_states(states)
    for row in rows:
        if row.get("class") == "person" and row.get("track_id"):
            final_state = track_states.get(int(row["track_id"]))
            row["on_pitch"] = (
                "" if final_state is None
                else "true" if final_state
                else "false"
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "touchline_visible_detections": touchline_counts["visible"],
        "grass_fallback_detections": touchline_counts["fallback"],
        "grass_mask_status": "adaptive_hsv",
        "track_decision_threshold": 0.5,
        "track_states": {
            str(track_id): state
            for track_id, state in track_states.items()
        },
        "manual_polygon_used": manual_polygon is not None,
    }
    return track_states, metadata


def save_debug_frames(
    frames_dir: Path,
    tracking_csv: Path,
    output_dir: Path,
    frame_indices: Iterable[int] | None = None,
) -> list[str]:
    import csv

    rows = []
    with tracking_csv.open("r", newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    output_dir.mkdir(parents=True, exist_ok=True)
    available = sorted(frames_dir.glob("frame_*.jpg"))
    if frame_indices is None:
        frame_indices = sorted(set([0, len(available) // 2, len(available) - 1]))
    saved = []
    for frame_index in frame_indices:
        if frame_index < 0 or frame_index >= len(available):
            continue
        frame_path = available[frame_index]
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        mask, _ = estimate_green_mask(frame)
        touchline = detect_touchline(frame, mask)
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(frame, 0.72, mask_bgr, 0.28, 0)
        for row in rows:
            if row.get("image") != frame_path.name or row.get("class") != "person":
                continue
            try:
                x1, y1, x2, y2 = map(float, (
                    row["x1"], row["y1"], row["x2"], row["y2"]
                ))
            except (KeyError, TypeError, ValueError):
                continue
            foot_x = int((x1 + x2) / 2)
            foot_y = int(y2)
            state = str(row.get("on_pitch", "")).lower()
            color = (0, 255, 0) if state == "true" else (0, 0, 255) if state == "false" else (0, 255, 255)
            cv2.rectangle(
                overlay,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                color,
                2,
            )
            cv2.circle(overlay, (foot_x, foot_y), 4, color, -1)
        if touchline["visible"] and touchline["grass_boundary_y"] is not None:
            cv2.line(
                overlay,
                (0, touchline["grass_boundary_y"]),
                (frame.shape[1], touchline["grass_boundary_y"]),
                (255, 255, 255),
                2,
            )
        debug_path = output_dir / frame_path.name
        cv2.imwrite(str(debug_path), overlay)
        saved.append(str(debug_path))
    return saved
