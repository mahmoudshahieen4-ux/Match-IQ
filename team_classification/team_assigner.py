import re
import csv
from pathlib import Path
from collections import defaultdict, Counter
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.shared import team_color

import cv2
import numpy as np
from sklearn.cluster import KMeans


# =========================
# Paths
# =========================

CLUSTERS_ROOT = ROOT / "outputs" / "team_classification" / "clusters"
OUTPUT_ROOT = ROOT / "outputs" / "team_classification" / "final"
MINIMUM_VOTING_CONFIDENCE = 0.6


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def build_track_descriptors(rows):
    track_samples = defaultdict(list)
    track_weights = defaultdict(list)
    for row in rows:
        track_id = row.get("track_id")
        crop_path = row.get("crop_path")
        if not track_id or not crop_path:
            continue
        descriptor = team_color.read_descriptor(crop_path)
        if not descriptor.any():
            continue
        try:
            weight = max(0.25, min(1.0, float(row.get("quality_weight", "1.0"))))
        except (TypeError, ValueError):
            weight = 1.0
        track_samples[track_id].append(descriptor)
        track_weights[track_id].append(weight)

    descriptors = {}
    track_quality = {}
    for track_id, samples in track_samples.items():
        descriptor = team_color.weighted_track_descriptor(
            samples,
            track_weights[track_id],
        )
        descriptors[track_id] = descriptor
        similarities = [
            team_color.descriptor_similarity(sample, descriptor)
            for sample in samples
        ]
        track_quality[track_id] = {
            "sample_count": len(samples),
            "color_stability": float(np.median(similarities)),
        }
    return descriptors, track_quality


def build_track_positions(rows):
    positions = defaultdict(list)
    for row in rows:
        track_id = row.get("track_id")
        try:
            center_x = float(row.get("center_x", ""))
            center_y = float(row.get("center_y", ""))
        except (TypeError, ValueError):
            continue
        if center_x >= 0 and center_y >= 0:
            positions[track_id].append((center_x, center_y))
    return positions


def classify_track_colors(
    descriptors,
    match_name,
    minimum_confidence=MINIMUM_VOTING_CONFIDENCE,
    track_positions=None,
    track_quality=None,
    n_clusters=2,
):
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2")

    referee_ids: set[str] = set()
    goalkeeper_ids: set[str] = set()
    team_1_ids: set[str] = set()
    team_2_ids: set[str] = set()

    if not descriptors:
        return {}
    track_ids = sorted(descriptors, key=int)
    if len(track_ids) < n_clusters:
        return {
            track_id: {
                "team_cluster": (
                    0 if track_id in team_1_ids
                    else 1 if track_id in team_2_ids
                    else ""
                ),
                "role": (
                    "referee" if track_id in referee_ids
                    else "goalkeeper" if track_id in goalkeeper_ids
                    else "player" if track_id in team_1_ids | team_2_ids
                    else "unknown"
                ),
                "voting_confidence": (
                    1.0 if track_id in referee_ids | goalkeeper_ids | team_1_ids | team_2_ids
                    else 0.0
                ),
                "outlier": track_id in referee_ids | goalkeeper_ids,
            }
            for track_id in track_ids
        }

    matrix = np.stack([descriptors[track_id] for track_id in track_ids]).astype(np.float32)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(matrix)
    centers = kmeans.cluster_centers_

    initial_distances = np.array([
        1.0 - team_color.descriptor_similarity(descriptor, centers[cluster])
        for descriptor, cluster in zip(matrix, cluster_labels)
    ])
    initial_median = float(np.median(initial_distances))
    initial_mad = float(np.median(np.abs(initial_distances - initial_median)))
    inlier_threshold = max(0.28, initial_median + 3.0 * initial_mad)
    inliers = initial_distances <= inlier_threshold
    if (
        int(inliers.sum()) >= 4
        and len(set(cluster_labels[inliers].tolist())) == n_clusters
    ):
        kmeans.fit(matrix[inliers])
        centers = kmeans.cluster_centers_

    assignments = {}
    for track_id, descriptor, _cluster in zip(track_ids, matrix, cluster_labels):
        similarities = [
            team_color.descriptor_similarity(descriptor, center)
            for center in centers
        ]
        center_distances = np.maximum(0.0, 1.0 - np.asarray(similarities))
        closest_indices = np.argsort(center_distances)
        closest = int(closest_indices[0])
        distance = float(center_distances[closest])
        second_distance = float(center_distances[closest_indices[1]])
        confidence = max(
            0.0,
            min(1.0, 1.0 - distance / max(second_distance, 1e-6)),
        )
        confident_cluster = closest if confidence >= minimum_confidence else ""
        assignments[track_id] = {
            "team_cluster": confident_cluster,
            "role": "player" if confident_cluster != "" else "unknown",
            "voting_confidence": round(confidence, 4),
            "outlier": False,
            "color_distance": round(distance, 4),
        }

    fit_distances = np.array([
        assignment["color_distance"]
        for track_id, assignment in assignments.items()
        if initial_distances[track_ids.index(track_id)] <= inlier_threshold
    ])
    if fit_distances.size == 0:
        fit_distances = np.array([
            assignment["color_distance"] for assignment in assignments.values()
        ])
    median_distance = float(np.median(fit_distances))
    median_absolute_deviation = float(
        np.median(np.abs(fit_distances - median_distance))
    )
    outlier_threshold = max(0.22, median_distance + 3.0 * median_absolute_deviation)

    positions = track_positions or {}
    quality = track_quality or {}
    candidate_outliers = set()
    for track_id, assignment in assignments.items():
        sample_info = quality.get(track_id, {})
        if (
            assignment["color_distance"] > outlier_threshold
            and sample_info.get("sample_count", 0) >= 3
            and sample_info.get("color_stability", 0.0) >= 0.72
        ):
            candidate_outliers.add(track_id)

    central_referees = set()
    near_goalkeepers = set()
    for track_id in candidate_outliers:
        track_points = positions.get(track_id, [])
        if not track_points:
            continue
        xs = np.asarray([point[0] for point in track_points], dtype=np.float32) / 1280.0
        ys = np.asarray([point[1] for point in track_points], dtype=np.float32) / 720.0
        near_goal_fraction = float(np.mean((xs <= 0.10) | (xs >= 0.90)))
        central_fraction = float(
            np.mean((xs >= 0.25) & (xs <= 0.75) & (ys >= 0.15) & (ys <= 0.85))
        )
        if near_goal_fraction >= 0.5:
            near_goalkeepers.add(track_id)
        elif central_fraction >= 0.5:
            central_referees.add(track_id)

    referee_tracks = set(referee_ids)
    referee_tracks.update(central_referees)
    referee_seeds = list(central_referees)
    for track_id in candidate_outliers - referee_tracks - near_goalkeepers:
        if len(candidate_outliers - near_goalkeepers) == 1:
            referee_tracks.add(track_id)
            continue
        descriptor = descriptors[track_id]
        if any(
            team_color.descriptor_similarity(descriptor, descriptors[seed]) >= 0.78
            for seed in referee_seeds
        ):
            track_points = positions.get(track_id, [])
            if track_points:
                ys = np.asarray(
                    [point[1] for point in track_points], dtype=np.float32
                ) / 720.0
                if float(np.mean((ys <= 0.18) | (ys >= 0.82))) >= 0.4:
                    referee_tracks.add(track_id)

    for track_id, assignment in assignments.items():
        if track_id in referee_tracks:
            assignment["team_cluster"] = ""
            assignment["role"] = "referee"
            assignment["voting_confidence"] = 1.0
            assignment["outlier"] = True
        elif track_id in goalkeeper_ids or track_id in near_goalkeepers:
            assignment["team_cluster"] = ""
            assignment["role"] = "goalkeeper"
            assignment["voting_confidence"] = 1.0 if track_id in goalkeeper_ids else assignment["voting_confidence"]
            assignment["outlier"] = True
        elif track_id in team_1_ids or track_id in team_2_ids:
            assignment["team_cluster"] = 0 if track_id in team_1_ids else 1
            assignment["role"] = "player"
            assignment["voting_confidence"] = 1.0
            assignment["outlier"] = False
        elif assignment["role"] == "unknown":
            assignment["team_cluster"] = ""
        else:
            assignment["role"] = "player"
            assignment["outlier"] = track_id in candidate_outliers
            if assignment["outlier"]:
                assignment["voting_confidence"] = min(
                    assignment["voting_confidence"], minimum_confidence - 0.01
                )
    return assignments


def aggregate_team_assignments(
    player_predictions,
    minimum_confidence=MINIMUM_VOTING_CONFIDENCE,
):
    final_assignments = []
    for track_id, predictions in player_predictions.items():
        counts = Counter(predictions)
        most_common = counts.most_common()
        total_predictions = len(predictions)
        confidence = most_common[0][1] / total_predictions
        tied = len(most_common) > 1 and most_common[0][1] == most_common[1][1]
        final_team = (
            most_common[0][0]
            if confidence >= minimum_confidence and not tied
            else ""
        )
        final_assignments.append({
            "track_id": track_id,
            "team_cluster": final_team,
            "total_crops": total_predictions,
            "team_votes": most_common[0][1],
            "voting_confidence": round(confidence, 4),
        })
    return final_assignments

# =========================
# Process One Match
# =========================

def process_match(match_name, n_clusters=2):
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2")

    print(f"\n[INFO] Assigning teams: {match_name}")

    input_csv = (
        CLUSTERS_ROOT
        / match_name
        / "crop_team_predictions.csv"
    )

    output_dir = OUTPUT_ROOT / match_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / "player_team_assignments.csv"
    if output_csv.is_file():
        output_csv.unlink()

    if input_csv.exists():
        with input_csv.open("r", encoding="utf-8-sig") as source:
            rows = list(csv.DictReader(source))
    else:
        print(
            f"[WARNING] Predictions file not found: {input_csv}; "
            "on-pitch players will remain unknown."
        )
        rows = []

    # Group predictions by track_id
    player_predictions = defaultdict(list)

    for row in rows:
        track_id = row.get("track_id", "")
        if track_id and row.get("team_cluster"):
            player_predictions[track_id].append(int(row["team_cluster"]))

    pitch_csv = ROOT / "outputs" / "tracking" / match_name / "tracking_with_pitch.csv"
    if not pitch_csv.is_file():
        raise FileNotFoundError(f"Pitch-filtered tracking file not found: {pitch_csv}")
    with pitch_csv.open("r", newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            track_id = row.get("track_id", "")
            if (
                row.get("class") == "person"
                and row.get("on_pitch", "").lower() == "true"
                and track_id
            ):
                player_predictions.setdefault(track_id, [])

    # Majority Voting
    descriptors, track_quality = build_track_descriptors(rows)
    positions = build_track_positions(rows)
    color_assignments = classify_track_colors(
        descriptors,
        match_name,
        track_positions=positions,
        track_quality=track_quality,
        n_clusters=n_clusters,
    )
    missing_descriptors = sorted(
        set(player_predictions) - set(color_assignments),
        key=int,
    )
    explicit_roles: dict[str, dict[str, object]] = {}
    for track_id in missing_descriptors:
        if track_id in explicit_roles:
            color_assignments[track_id] = explicit_roles[track_id]
    missing_descriptors = sorted(
        set(player_predictions) - set(color_assignments),
        key=int,
    )
    final_assignments = []
    for track_id, predictions in player_predictions.items():
        if predictions:
            fallback = aggregate_team_assignments({track_id: predictions})[0]
            fallback.update({
                "role": (
                    "player" if fallback["team_cluster"] != "" else "unknown"
                ),
                "outlier": False,
            })
        else:
            fallback = {
                "track_id": track_id,
                "team_cluster": "",
                "total_crops": 0,
                "team_votes": 0,
                "voting_confidence": 0.0,
                "role": "unknown",
                "outlier": False,
            }
        color_assignment = color_assignments.get(track_id)
        if color_assignment is not None:
            fallback.update({
                "team_cluster": color_assignment["team_cluster"],
                "voting_confidence": color_assignment["voting_confidence"],
                "role": color_assignment["role"],
                "outlier": color_assignment["outlier"],
            })
        if fallback["team_cluster"] == "" and fallback["role"] == "unknown":
            print(
                f"[WARNING] Player {track_id} has no team or role assignment."
            )
        final_assignments.append(fallback)

    # Save final assignments
    fieldnames = [
        "track_id",
        "team_cluster",
        "total_crops",
        "team_votes",
        "voting_confidence",
        "role",
        "outlier",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(final_assignments)

    # Statistics
    team_counts = Counter(
        row["team_cluster"] for row in final_assignments if row["team_cluster"] != ""
    )

    print("\n[RESULTS]")
    print(f"Total players: {len(final_assignments)}")

    for team_id, count in sorted(team_counts.items()):
        print(f"Team {team_id}: {count} players")

    print(f"\n[DONE] Saved to: {output_csv}")


# =========================
# Main
# =========================

if __name__ == "__main__":

    if not CLUSTERS_ROOT.exists():
        print(f"[ERROR] Clusters directory not found: {CLUSTERS_ROOT}")
        raise SystemExit(1)

    matches = sorted(
        [path.name for path in CLUSTERS_ROOT.iterdir()
        if path.is_dir()] , key=natural_key
    )

    if not matches:
        print("[ERROR] No match folders found.")
        raise SystemExit(1)

    for match_name in matches:
        process_match(match_name)

    print("\n[FINISHED] Team assignment completed.")
