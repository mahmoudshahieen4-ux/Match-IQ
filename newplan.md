# Role & Objective

Act as a Senior Computer Vision Engineer, Machine Learning Engineer, Python Backend Engineer, and Full-Stack Developer.

Your task is to thoroughly audit, debug, repair, and improve the existing **MatchIQ Football Analysis System**.

This is an existing project, not a greenfield project. You must understand its current architecture and implementation before making changes.

Your primary objective is to transform the current collection of partially connected scripts into a reliable, integrated football video analysis pipeline with a functional Next.js dashboard.

**Critical rule:** Never claim that a feature works unless it is actually implemented, connected, executed, and verified.

---

# 1. Understand the Existing Architecture First

Inspect the entire repository before editing anything.

Pay special attention to:

- `preprocess.py`
- `detect.py`
- `tracking.py`
- `custom_botsort.yaml`
- `team_classifiaction/`
- `jersey_cropper.py`
- `feature_extractor.py`
- `team_classifier.py`
- `team_assigner.py`
- `team_integration.py`
- `team_visualizer.py`
- `dashboard/`
- `README.md`
- Existing output folders and generated data.

Identify:

1. What is actually implemented?
2. What works independently?
3. What is broken?
4. Which scripts are disconnected?
5. Which output formats are incompatible?
6. Which dashboard components display incomplete or misleading information?
7. Which README claims do not match the code?
8. Which dependencies, configurations, and execution commands are missing?

Do not assume that the documentation accurately describes the implementation.

Before modifying files, produce a concise technical audit and an implementation plan.

Then proceed with the actual repairs. Do not stop after writing recommendations.

# 2. Repair and Integrate the Computer Vision Pipeline

The target pipeline should be:

Input Video
→ Frame Preprocessing
→ YOLO11 Object Detection
→ BoT-SORT Object Tracking
→ Player/Jersey Cropping
→ ResNet18 Feature Extraction
→ K-Means Team Classification
→ Team Assignment
→ Unified Match Data
→ Visualization
→ Dashboard.

## A. Preprocessing

Review `preprocess.py`.

Requirements:

- Correctly read video metadata.
- Extract frames using a configurable target FPS.
- Handle invalid videos and missing files.
- Preserve the correct frame order.
- Save frame indices and timestamps.
- Use consistent image dimensions.
- Avoid unnecessary image processing.
- Ensure that output directories are created automatically.

Important: Verify that the frame sampling logic produces the intended FPS. Do not assume that rounding the frame interval always gives exactly the requested FPS.

## B. Object Detection

Review `detect.py`.

Requirements:

- Use the existing YOLO11 model and pretrained weights unless there is a documented technical reason to change them.
- Detect at least:
  - Person.
  - Sports ball.
- Preserve bounding boxes, class IDs, class names, and confidence scores.
- Validate detection coordinates.
- Handle frames with zero detections.
- Save structured results.
- Make confidence thresholds and inference settings configurable.
- Avoid unnecessary model reloads.

Do not train a new YOLO model unless a suitable labeled dataset exists and training is explicitly justified.

## C. Object Tracking

Review `tracking.py` and `custom_botsort.yaml`.

Requirements:

- Use the tracker actually configured in the project.
- Ensure `persist=True` is correctly applied across consecutive frames.
- Associate detections with tracking IDs.
- Preserve frame indices and timestamps.
- Handle frames without detections.
- Prevent accidental mixing of different video sequences.
- Validate tracking IDs before exporting results.

Investigate ID switches and tracking instability.

Evaluate whether enabling ReID would improve the system. Do not enable it blindly; explain the computational cost and verify model/dependency compatibility.

Important:

Do not describe pixel displacement as real-world distance.

If displacement is calculated using bounding box centers, label it explicitly as pixel displacement.

## D. Team Classification

Review the entire `team_classifiaction` module.

Preserve and improve the existing approach:

1. Extract player jersey crops.
2. Extract visual features using pretrained ResNet18.
3. Apply K-Means clustering.
4. Assign team labels to tracked players.
5. Use temporal majority voting to reduce classification noise.

Requirements:

- Validate bounding box coordinates.
- Avoid empty or invalid crops.
- Improve jersey crop selection.
- Ensure consistent preprocessing for ResNet18.
- Use the correct device (CPU/GPU).
- Handle missing feature vectors.
- Exclude detections that should not be classified as outfield players when their class can be reliably identified.
- Make the number of clusters configurable.
- Ensure that each player's final assignment is consistent across frames.

Important limitations:

- K-Means cluster 0 and cluster 1 are arbitrary labels, not actual team names.
- Do not claim that the system recognizes official club identities.
- Do not assume that the two clusters always correspond perfectly to the two teams.
- Clearly handle uncertain assignments.

Add an appropriate mechanism for low-confidence or unknown team assignments rather than forcing every detection into a team.

# 3. Create a Unified Match Data Structure

This is one of the highest-priority tasks.

Currently, detection, tracking, and team classification produce separate outputs. The dashboard must not depend on incomplete detection JSON while ignoring the other stages.

Design and implement a unified, documented JSON schema.

Example structure:

{
  "match_id": "match_1",
  "video_metadata": {
    "fps": 25,
    "width": 1280,
    "height": 720,
    "duration": 120
  },
  "processing_metadata": {
    "target_fps": 5,
    "detector": "YOLO11",
    "tracker": "BoT-SORT"
  },
  "frames": [
    {
      "frame_index": 0,
      "timestamp": 0.0,
      "detections": [
        {
          "class_id": 0,
          "class_name": "person",
          "confidence": 0.92,
          "bbox": [100, 120, 200, 400],
          "track_id": 12,
          "team_id": 0,
          "team_confidence": 0.88
        }
      ]
    }
  ]
}

This is an illustrative schema. Adapt it to the actual project and preserve necessary existing fields.

Requirements:

- Detection, tracking, and team data must be joined correctly.
- Use `frame_index` and `track_id` as appropriate.
- Do not join records using row order.
- Handle missing IDs and missing team assignments.
- Prevent duplicate records.
- Preserve timestamps and original frame references.
- Validate the generated JSON.
- Document the schema.

Also generate useful derived statistics:

- Total processed frames.
- Total person detections.
- Unique tracked players.
- Total ball detections.
- Number of players assigned to each team.
- Average detections per frame.
- Tracking duration where available.

Do not confuse total detections with unique players.

# 4. Fix the Visualization System

Review `team_visualizer.py`.

Create final annotated frames that can display:

- Bounding boxes.
- Tracking IDs.
- Team labels.
- Confidence values where useful.
- Different visual styles for different teams.
- Ball detections with a distinct visual style.

Ensure that visualization uses the final integrated tracking and team data, not only raw YOLO detections.

Requirements:

- Correctly match annotations to their original frames.
- Avoid incorrect coordinate scaling.
- Handle missing tracking/team information gracefully.
- Save outputs in a predictable folder structure.
- Generate an annotated video if supported by the existing pipeline.

Do not display fabricated tracking IDs or team labels.

# 5. Repair the Next.js Dashboard

The dashboard is a critical part of this project.

Inspect the existing Next.js, React, TypeScript, Tailwind CSS, and Recharts implementation.

Identify all components that rely on detection-only data.

Update the API and frontend to consume the unified match data.

The dashboard should display:

## Match Overview

- Match identifier.
- Video metadata.
- Processing status.
- Number of processed frames.
- Number of unique tracked players.
- Total ball detections.
- Team distribution.

## Frame Viewer

Provide:

- Original frame.
- Detection visualization.
- Tracking visualization.
- Team classification visualization.
- Frame navigation.
- Correct frame timestamps.
- Clear handling of missing images.

## Analytics

Display only statistics that are supported by actual data.

Examples:

- Unique players.
- Detection counts.
- Team distribution.
- Player tracking durations.
- Average detections per frame.

Do not display possession, running distance, speed, or heatmaps as real analytics unless those features are implemented and their data is available.

## Dashboard API

Requirements:

- Validate match IDs and filenames.
- Handle missing JSON files.
- Handle invalid data.
- Return meaningful HTTP status codes.
- Prevent path traversal.
- Avoid reading unnecessarily large files repeatedly.
- Use appropriate TypeScript types.
- Provide useful loading, empty, and error states.

Preserve the existing visual identity unless a change is necessary for usability.

# 6. Advanced Features: Implement Only After Core Integration

After the current pipeline works reliably, investigate these features separately.

Do not let advanced features destabilize the existing working system.

## A. Homography and Pitch Mapping

If implementing:

- Define pitch reference points.
- Calculate the homography matrix.
- Convert player footpoints to pitch coordinates.
- Account for camera movement and zoom.
- Document assumptions and calibration requirements.

Do not use a fixed homography matrix if the camera movement makes it invalid.

## B. Distance and Speed Estimation

Only calculate real-world distance when valid pitch calibration is available.

Use timestamp differences and transformed player coordinates.

Clearly distinguish:

- Pixel displacement.
- Pitch displacement in meters.
- Estimated speed in meters per second.

If calibration is unavailable, report the feature as unavailable rather than inventing measurements.

## C. Ball Tracking and Possession

Object detection alone is not possession estimation.

A reliable implementation should investigate:

- Ball detection across consecutive frames.
- Ball trajectory association.
- Player-ball proximity.
- Temporal smoothing.
- Uncertain possession states.
- Team possession aggregation.

Avoid assigning possession based only on the nearest player in a single frame.

If the available video quality is insufficient, document that limitation.

## D. Heatmaps

Only generate heatmaps from valid player positions.

Distinguish between:

- Image-space heatmaps.
- Calibrated pitch-space heatmaps.

Do not label image-space positions as real pitch coordinates.

# 7. Evaluation and Testing

Add a proper testing and validation strategy.

At minimum:

### Unit Tests

Test:

- Frame extraction.
- Bounding box validation.
- JSON serialization.
- Detection/tracking merging.
- Team assignment aggregation.
- API validation.
- Missing files and invalid inputs.

### Integration Tests

Verify:

- Preprocessing output can be consumed by detection.
- Detection output can be consumed by tracking.
- Tracking output can be consumed by team classification.
- Team results can be merged into unified JSON.
- Dashboard APIs can read and display the final data.

### Model Evaluation

Where ground-truth annotations are available, evaluate:

- Detection: Precision, Recall, mAP.
- Tracking: IDF1, HOTA, MOTA.
- Team Classification: Accuracy and F1-score.

Do not fabricate evaluation results.

If no labeled ground-truth dataset exists, explain what data is needed to calculate these metrics properly.

# 8. Code Quality and Architecture

Apply professional engineering practices:

- Keep modules focused on one responsibility.
- Avoid unnecessary duplication.
- Use clear function names.
- Add type hints where appropriate.
- Add meaningful logging.
- Centralize configuration.
- Handle exceptions properly.
- Avoid hardcoded paths.
- Make the pipeline reproducible.
- Keep Python and TypeScript data contracts consistent.
- Do not introduce unnecessary dependencies.
- Preserve existing working functionality.

Do not rewrite the entire project just to make the architecture look cleaner.

Prefer minimal, well-justified changes.

# 9. Documentation

Update the README to reflect the actual implementation.

Document:

- System architecture.
- Pipeline stages.
- Dependencies.
- Installation.
- Model requirements.
- Execution commands.
- Output directory structure.
- JSON schema.
- Dashboard startup.
- Known limitations.
- Features that are implemented versus planned.

Ensure the documentation correctly identifies the tracker as BoT-SORT if that is what the code actually uses.

# 10. Execution Strategy

Follow this order:

Phase 1: Repository audit.

Phase 2: Repair preprocessing and detection.

Phase 3: Repair tracking.

Phase 4: Repair team classification.

Phase 5: Integrate all outputs into unified JSON.

Phase 6: Fix final visualization.

Phase 7: Connect the dashboard to the unified data.

Phase 8: Add tests and execute the complete pipeline.

Phase 9: Investigate advanced analytics.

Phase 10: Update documentation.

After each phase:

1. Run the relevant tests.
2. Inspect generated outputs.
3. Verify compatibility with the next stage.
4. Fix discovered issues before proceeding.

Do not silently skip a failed phase.

If a required video, model, dataset, or dependency is unavailable, report the exact blocker and continue with independent tasks where possible.

# 11. Final Acceptance Criteria

The project should not be considered repaired until:

- A valid input video can pass through preprocessing.
- YOLO produces valid detection outputs.
- Tracking generates valid tracking IDs.
- Team classification produces documented assignments or unknown labels.
- All outputs are merged correctly.
- Final annotated frames display actual detection, tracking, and team results.
- The dashboard displays the unified data.
- Dashboard statistics distinguish detections from unique players.
- Missing or invalid inputs are handled safely.
- Tests pass, or remaining failures are documented.
- README accurately reflects the implementation.

# 12. Final Engineering Report

At completion, provide a detailed report containing:

1. Original problems discovered.
2. Problems fixed.
3. Files created, modified, or removed.
4. Technical explanation of important changes.
5. Tests executed and their actual results.
6. Pipeline execution commands.
7. Remaining limitations.
8. Advanced features still not implemented.
9. Any dependencies or hardware requirements.
10. A clear statement of whether the entire pipeline was successfully tested on a real video.

**Final instruction:**

Prioritize correctness, integration, reproducibility, and honest reporting over adding impressive-looking features.

Never fabricate results, never hide errors, never replace real implementation with placeholder data, and never mark a task as completed without verification.