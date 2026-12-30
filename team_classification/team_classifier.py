import re
import csv
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize


# =========================
# Paths
# =========================

ROOT = Path(__file__).resolve().parents[1]
FEATURES_ROOT = ROOT / "outputs" / "team_classification" / "features"
OUTPUT_ROOT = ROOT / "outputs" / "team_classification" / "clusters"

N_CLUSTERS = 2
RANDOM_STATE = 42

def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]

# =========================
# Process One Match
# =========================

def process_match(match_name, n_clusters=N_CLUSTERS):

    print(f"\n[INFO] Clustering match: {match_name}")

    input_csv = FEATURES_ROOT / match_name / "player_features.csv"

    output_dir = OUTPUT_ROOT / match_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / "crop_team_predictions.csv"
    if output_csv.exists():
        output_csv.unlink()

    if not input_csv.exists():
        print(f"[ERROR] Features file not found: {input_csv}")
        return

    # Read feature data
    with open(input_csv, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        source_fieldnames = reader.fieldnames or []
        rows = list(reader)

    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2")
    if len(rows) < n_clusters:
        print(f"[WARNING] Need at least {n_clusters} valid crop vectors; leaving assignments unknown.")
        for row in rows:
            row["team_cluster"] = ""
        fieldnames = list(rows[0].keys()) if rows else source_fieldnames.copy()
        if "team_cluster" not in fieldnames:
            fieldnames.append("team_cluster")
        with output_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return

    # Extract the 512 feature columns
    feature_columns = [
        f"feature_{index}" for index in range(512)
    ]

    features = np.array(
        [
            [float(row[column]) for column in feature_columns]
            for row in rows
        ],
        dtype=np.float32
    )
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite feature values found in {input_csv}")

    # Normalize feature vectors
    features = normalize(features, norm="l2")

    print(f"[INFO] Number of crops: {len(features)}")
    print(f"[INFO] Feature shape: {features.shape}")

    # K-Means clustering
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=10
    )
    weights = np.array([
        max(0.25, min(1.0, float(row.get("quality_weight", "1.0"))))
        for row in rows
    ], dtype=np.float32)
    kmeans.fit(features, sample_weight=weights)
    cluster_labels = kmeans.predict(features)

    # Add cluster assignment to each crop
    for row, cluster_id in zip(rows, cluster_labels):
        row["team_cluster"] = int(cluster_id)

    # Save predictions
    fieldnames = list(rows[0].keys())

    with open(output_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Print cluster statistics
    unique, counts = np.unique(cluster_labels, return_counts=True)

    print("\n[RESULTS]")
    for cluster_id, count in zip(unique, counts):
        print(f"Cluster {cluster_id}: {count} crops")

    print(f"\n[DONE] Results saved to: {output_csv}")


# =========================
# Main
# =========================

if __name__ == "__main__":

    if not FEATURES_ROOT.exists():
        print(f"[ERROR] Features directory not found: {FEATURES_ROOT}")
        raise SystemExit(1)

    matches = sorted(
        [path.name for path in FEATURES_ROOT.iterdir()
        if path.is_dir()] , key=natural_key
    )

    if not matches:
        print("[ERROR] No match folders found.")
        raise SystemExit(1)

    for match_name in matches:
        process_match(match_name)

    print("\n[FINISHED] Team clustering completed.")
