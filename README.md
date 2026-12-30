# MatchIQ Football Analysis

MatchIQ is a local football-video analysis project with a Next.js dashboard.
It extracts sampled frames, detects people and balls with YOLO11, tracks
objects with BoT-SORT, performs optional visual team clustering, exports
unified match JSON, and provides annotated frames and video.

## Project structure

```text
frontend/                 Next.js dashboard and API
backend/
  pipeline/               End-to-end match processing
  shared/                 Match JSON, pitch filtering, and team helpers
preprocessing/            Timestamp-aware frame extraction
detection/                YOLO11 detection
tracking/                 BoT-SORT tracking and configuration
team_classification/      Jersey crops, features, clustering, roles, and visualization
data/                     Source match videos
outputs/                  Generated frames and analysis results
tests/                    Python tests
```

Generated data and media are kept under `outputs/` and `data/`. These folders
are not project documentation or implementation duplicates.

## Installation

Requirements: Python 3.10+, Node.js 20+, and `yolo11s.pt` in the repository
root.

```powershell
python -m pip install -r requirements.txt
cd frontend
npm install
cd ..
```

ResNet18 weights may download automatically on the first team-classification
run. CUDA is optional; CPU mode is supported.

## Run the pipeline

Process one match:

```powershell
python -m backend.pipeline.pipeline --video "data\match (1).mp4"
```

Process all configured videos:

```powershell
python -m backend.pipeline.pipeline --all
```

Useful options include `--target-fps`, `--confidence`, `--image-size`,
`--team-clusters`, and `--skip-team-classification`.

Standalone frame extraction and detection are available through:

```powershell
python -m preprocessing.preprocess --video "data\match (1).mp4" --target-fps 5
python -m detection.detect --match match_1
```

## Run the dashboard

```powershell
cd frontend
npm run dev
```

Open `http://localhost:3000`. The dashboard reads
`outputs/matches/<match_id>.json` first and falls back to legacy
`outputs/detections/<match_id>.json`.

Set `MATCHIQ_DATA_DIR` if processed data is stored outside the repository.

## Processing flow

```text
data/*.mp4
  -> preprocessing/preprocess.py
  -> detection/detect.py
  -> tracking/tracking.py
  -> team_classification/
  -> backend/shared/match_data.py
  -> outputs/matches/<match_id>.json
  -> frontend/
```

## Generated outputs

- `outputs/frames/<match_id>/`: sampled original frames and metadata
- `outputs/detect/<match_id>/`: detection images
- `outputs/tracking/<match_id>/`: tracking CSV and annotated frames
- `outputs/team_classification/`: crops, features, clusters, assignments, and visualizations
- `outputs/matches/<match_id>.json`: canonical unified match data
- `outputs/detections/<match_id>.json`: legacy compatibility data

The unified JSON includes video metadata, processing metadata, ordered frames,
bounding boxes, confidence values, track IDs, team IDs, roles, and pitch state.
Team IDs are visual clusters, not official club identities.

## Pitch and team classifications

Pitch filtering uses a grass mask, visible touchline evidence, footpoint
position, and track-level majority decisions.

Team classification uses ResNet18 visual features and K-Means. Ambiguous
players remain unknown rather than being forced into a team. Referee and
goalkeeper roles use explicit overrides or image-based heuristics and should
not be interpreted as measured ground-truth detections.

## Tests

```powershell
python -m unittest discover -s tests
cd frontend
npm run lint
npm run build
```
