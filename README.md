# MatchIQ Football Analysis

MatchIQ is a local football-video pipeline and read-only Next.js dashboard. It processes one video at a time with timestamp-aware frame sampling, YOLO11s person/ball detection, persistent BoT-SORT tracking, optional ResNet18/K-Means jersey clustering, unified JSON export, and annotated frames/video.

## Install

Requirements: Python 3.10+, Node.js 20+, and the YOLO weights `yolo11s.pt` in this directory.

```powershell
python -m pip install -r requirements.txt
```

ResNet18's pretrained torchvision weights download on first team-classification run if they are not cached. CUDA-enabled PyTorch is optional; CPU execution works but is slower.

## Process a match

Run from this directory:

```powershell
python pipeline.py --video "data\match (1).mp4"
```

Process every video and resume only incomplete or differently configured matches with:

```powershell
python pipeline.py --all
```

Use `--target-fps`, `--confidence`, `--image-size`, and `--team-clusters` to configure processing. `--skip-team-classification` leaves team values unknown while still producing detections, tracks, visualizations, and unified match data.

## Outputs

- Canonical data: `outputs/matches/<match_id>.json`
- Original sampled frames and sampling metadata: `outputs/frames/<match_id>/`
- Detection and tracking CSVs/images: `outputs/tracking/<match_id>/`, `outputs/detect/<match_id>/`
- Jersey crops, feature vectors, cluster votes, assignments, and final visualizations: `outputs/team_classification/`

The JSON includes video/processing metadata, one ordered record per sampled frame (including empty frames), detections keyed by frame and track ID, nullable team assignments/confidence, and statistics that distinguish detections from unique tracked players. Team labels are arbitrary visual clusters, not official club identities.

## Dashboard

```powershell
cd dashboard
npm install
npm run dev
```

The dashboard reads `outputs/matches/` first and legacy `outputs/detections/` as a fallback. It provides original, detection, tracking, and team-classification frame views. Set `MATCHIQ_DATA_DIR` to use another output directory.

## Tests

```powershell
python -m unittest discover -s tests
cd dashboard
npm run lint
npm run build
```

No ground-truth annotations or pitch calibration are included. Possession, speed/distance in meters, pitch-space heatmaps, and official team identification are not implemented. See [the detailed architecture, schema, and limitations](matchiq-football-analysis/README.md).
