# MatchIQ Dashboard

Read-only Next.js dashboard for locally processed MatchIQ matches. It prefers the unified `outputs/matches/<match_id>.json` document and falls back to legacy `outputs/detections/<match_id>.json` files. It never runs object-detection or tracking models.

## Run locally

```powershell
cd dashboard
npm install
npm run dev
```

By default, the API reads the repository's `outputs/` directory. Set `MATCHIQ_DATA_DIR` to another output directory containing `matches/` or legacy `detections/`, along with `frames/` and the generated annotation folders.

## Unified data contract

The API validates match IDs, JSON records, bounding boxes, confidences, and frame filenames. It uses:

- Match metadata: original FPS, dimensions, duration, configured detector, tracker, and target sampling rate.
- Frame viewer: original, detection-only, tracking, and final team-classification visualizations, with frame navigation and source timestamps.
- Frame records: sampled and source frame indices, timestamps, image filenames, and detections.
- Detection records: class, confidence, pixel-space bounding box, nullable tracking ID, nullable team cluster, and nullable classification confidence.
- Derived statistics: frame count, person and ball detection counts, unique tracked players, unique players per team, and average detections per frame.

Legacy detection arrays remain readable, but they do not contain tracking or team assignments and therefore cannot provide unique-player analytics. Annotated image requests use the final team visualization when available and fall back to the legacy detector visualization.

## Project structure

```text
dashboard/
├── app/api/matches/[id]/             # validated match data and frame image endpoints
├── components/                       # overview, analytics, and frame viewer
└── lib/                              # schema parsing, safe paths, and derived summaries
```
