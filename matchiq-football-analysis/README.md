# MatchIQ Football Analysis

MatchIQ is a local video-analysis pipeline with a Next.js dashboard. It detects people and sports balls, tracks detections with BoT-SORT, optionally groups player appearance features into two unlabeled visual clusters, and exports annotated images/video and unified JSON. It does not identify real clubs or calculate calibrated pitch analytics.

## Architecture

From the repository root:

```text
data/*.mp4
  -> preprocess.py (time-based frame sampling)
  -> pipeline.py (YOLO11 detection + persistent BoT-SORT tracking)
  -> team_classifiaction/ (jersey crops -> pretrained ResNet18 -> K-Means -> temporal vote)
  -> match_data.py (join by frame and track ID; calculate supported statistics)
  -> team_visualizer.py (annotated frames and MP4)
  -> dashboard/ (read-only Next.js UI and API)
```

`detect.py` is also available for standalone YOLO detection. The end-to-end runner uses `YOLO.track` so the same inference pass provides detections and track IDs; it does not re-run the detector for a separate tracking pass.

## Installation

Use Python 3.10 or newer and Node.js 20 or newer. Install Python dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

The YOLO stage uses the checked-in `yolo11s.pt`. ResNet18 uses the pretrained torchvision weights and downloads them from PyTorch on first use if they are not cached. A CUDA-enabled PyTorch installation can accelerate inference; CPU mode is supported but slower.

## Run the pipeline

```powershell
python pipeline.py --video "data\match (1).mp4"
python pipeline.py --all
```

`--all` processes every input video, skips results that are complete and match the selected settings, and reports per-match failures while continuing. Options include `--target-fps`, `--confidence`, `--image-size`, and `--team-clusters` (at least two clusters). Use `--skip-team-classification` when the ResNet18 weights are unavailable or only detection/tracking is required; team assignments then remain unknown. Run frame extraction or standalone detection with:

```powershell
python preprocess.py --video "data\match (1).mp4" --target-fps 5
python detect.py --match match_1
```

BoT-SORT is configured in `matchiq-football-analysis/custom_botsort.yaml`. `persist=True` is applied across the ordered frames of a match. ReID is disabled: this configuration does not require an appearance model, and enabling ReID adds inference cost and model/dependency requirements without project-specific evidence that it improves these clips.

## Outputs

```text
outputs/
  frames/<match_id>/                 # resized frames and metadata.json
  tracking/<match_id>/               # tracking_detections.csv and pixel stats
  team_classification/
    crops/<match_id>/
    features/<match_id>/
    clusters/<match_id>/
    final/<match_id>/
    visualization/<match_id>/
      annotated_frames/
      team_classified.mp4
  detections/<match_id>.json          # frame records, compatible with the dashboard
  matches/<match_id>.json             # canonical unified match document
```

The unified document has `schema_version`, `match_id`, `video_metadata`, `processing_metadata`, `statistics`, and ordered `frames`. Each frame includes its sampled `frame_index`, original `source_frame_index`, timestamp in seconds, filename, and detections. Each detection contains `class_id`, `class_name`, `confidence`, pixel `bbox` (`[x1, y1, x2, y2]`), nullable `track_id`, nullable `team_id`, and nullable `team_confidence`. Team IDs are arbitrary K-Means clusters, not official team identities. Low-vote or unavailable classifications are `null`.

Derived statistics count detections separately from unique tracked players and report person detections, ball detections, unique IDs, assigned unique players by team, average detections per processed frame, and observed track durations. No metric is described as real-world distance.

## Dashboard

```powershell
cd dashboard
npm install
npm run dev
```

The dashboard prefers `outputs/matches/<match_id>.json` and falls back to legacy `outputs/detections/<match_id>.json`. `MATCHIQ_DATA_DIR` can point to another output directory containing `matches/`, `detections/`, `frames/`, and generated visualization folders. The UI displays local processed data only; it does not run models.

## Tests

From the repository root:

```powershell
python -m unittest discover -s tests
```

Dashboard checks:

```powershell
cd dashboard
npm run lint
npm run build
```

## Implemented limitations

- COCO person and sports-ball detection; goalkeeper/referee roles are not distinguished.
- Tracking IDs can switch under occlusion/camera cuts. The tracker reports image-space coordinates only.
- ResNet18/K-Means produces appearance clusters that can be uncertain; clusters 0 and 1 have no known team names.
- There is no pitch calibration or camera-motion compensation suitable for metric pitch coordinates. Possession, speed, distance in meters, formations, and pitch-space heatmaps are not implemented.
- No labeled ground truth is included, so detection, tracking, and team-classification evaluation metrics have not been calculated.
