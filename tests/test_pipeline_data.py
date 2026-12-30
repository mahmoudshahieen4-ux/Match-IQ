import csv
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from backend.shared.match_data import build_match_document

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing.preprocess import extract_frames
from tracking import tracking
from team_classification import (
    feature_extractor,
    team_assigner,
)
from team_classification.jersey_cropper import crop_jersey
from team_classification.team_assigner import (
    aggregate_team_assignments,
    classify_track_colors,
)

from backend.shared import pitch_filter
from backend.shared import team_color


class FrameExtractionTests(unittest.TestCase):
    def test_samples_on_target_time_grid_instead_of_rounded_interval(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            video_path = temporary / "match (4).avi"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                20.0,
                (64, 48),
            )
            self.assertTrue(writer.isOpened())
            for index in range(41):
                writer.write(np.full((48, 64, 3), index, dtype=np.uint8))
            writer.release()

            metadata = extract_frames(
                video_path,
                output_root=temporary / "frames",
                target_fps=3.0,
                resize_to=(32, 24),
            )

            sampled = metadata["frames"]
            self.assertEqual(len(sampled), 7)
            self.assertEqual(
                [entry["source_frame_index"] for entry in sampled],
                [0, 7, 14, 20, 27, 34, 40],
            )
            self.assertEqual(
                [entry["frame_index"] for entry in sampled],
                list(range(7)),
            )
            first_frame_path = temporary / "frames" / "match_4" / sampled[0]["frame"]
            first_frame_mtime = first_frame_path.stat().st_mtime_ns
            first_frame = cv2.imread(str(first_frame_path))
            self.assertEqual((first_frame.shape[1], first_frame.shape[0]), (32, 24))

            extract_frames(
                video_path,
                output_root=temporary / "frames",
                target_fps=3.0,
                resize_to=(32, 24),
            )
            self.assertEqual(first_frame_path.stat().st_mtime_ns, first_frame_mtime)

            extract_frames(
                video_path,
                output_root=temporary / "frames",
                target_fps=4.0,
                resize_to=(32, 24),
            )
            self.assertNotEqual(first_frame_path.stat().st_mtime_ns, first_frame_mtime)


class UnifiedMatchDataTests(unittest.TestCase):
    def setUp(self):
        self.frames = [
            {
                "frame_index": 0,
                "source_frame_index": 0,
                "timestamp": 0.0,
                "frame": "frame_00000.jpg",
            },
            {
                "frame_index": 1,
                "source_frame_index": 5,
                "timestamp": 0.5,
                "frame": "frame_00001.jpg",
            },
        ]
        self.tracking_rows = [
            {
                "frame": "1",
                "image": "frame_00001.jpg",
                "track_id": "8",
                "class": "person",
                "on_pitch": "true",
                "confidence": "0.8",
                "x1": "10",
                "y1": "20",
                "x2": "30",
                "y2": "400",
            },
            {
                "frame": "0",
                "image": "frame_00000.jpg",
                "track_id": "",
                "class": "sports ball",
                "confidence": "0.7",
                "x1": "50",
                "y1": "20",
                "x2": "60",
                "y2": "30",
            },
            {
                "frame": "0",
                "image": "frame_00000.jpg",
                "track_id": "7",
                "class": "person",
                "on_pitch": "true",
                "confidence": "0.9",
                "x1": "10",
                "y1": "20",
                "x2": "30",
                "y2": "400",
            },
        ]

    def test_joins_by_frame_and_track_and_counts_unique_players(self):
        document = build_match_document(
            "match_1",
            self.frames,
            self.tracking_rows + [self.tracking_rows[2]],
            {
                7: {"team_id": 0, "team_confidence": 0.9},
                8: {"team_id": None, "team_confidence": 1.0, "role": "referee"},
            },
            {"fps": 25.0, "width": 1920, "height": 1080, "duration": 30.0},
            {"frame_width": 1280, "frame_height": 720},
        )
        self.assertEqual([frame["frame_index"] for frame in document["frames"]], [0, 1])
        self.assertEqual(len(document["frames"][0]["detections"]), 2)
        self.assertEqual(document["frames"][0]["detections"][1]["team_id"], 1)
        self.assertIsNone(document["frames"][1]["detections"][0]["team_id"])
        self.assertEqual(document["statistics"]["total_person_detections"], 2)
        self.assertEqual(document["statistics"]["unique_tracked_players"], 1)
        self.assertEqual(document["statistics"]["total_ball_detections"], 1)
        self.assertEqual(document["statistics"]["players_per_team"], {"1": 1})
        self.assertEqual(document["statistics"]["referee_tracks"], 1)
        self.assertEqual(document["statistics"]["unassigned_pitch_detections"], 0)
        self.assertEqual(document["statistics"]["tracking_duration_seconds"]["7"], 0.0)
        self.assertEqual(document["frames"][0]["detections"][1]["role"], "player")

    def test_out_of_pitch_person_has_no_team_assignment(self):
        outside_row = dict(
            self.tracking_rows[2],
            y1="100",
            y2="250",
            on_pitch="false",
        )
        document = build_match_document(
            "match_1",
            [self.frames[0]],
            [outside_row],
            {7: {"team_id": 0, "team_confidence": 0.9}},
            {"fps": 25.0, "width": 1920, "height": 1080, "duration": 30.0},
            {"frame_width": 1280, "frame_height": 720},
        )
        detection = document["frames"][0]["detections"][0]
        self.assertTrue(detection["is_out_of_pitch"])
        self.assertEqual(detection["role"], "out_of_pitch_person")
        self.assertIsNone(detection["team_id"])

    def test_additional_clusters_keep_their_team_id_in_export(self):
        document = build_match_document(
            "match_1",
            [self.frames[0]],
            [self.tracking_rows[2]],
            {7: {"team_id": 2, "team_confidence": 0.9, "role": "player"}},
            {"fps": 25.0, "width": 1920, "height": 1080, "duration": 30.0},
            {"frame_width": 1280, "frame_height": 720},
        )
        detection = document["frames"][0]["detections"][0]
        self.assertEqual(detection["team_id"], 3)
        self.assertEqual(document["statistics"]["players_per_team"], {"3": 1})

    def test_rejects_invalid_bounding_boxes(self):
        row = dict(self.tracking_rows[2], x2="10")
        with self.assertRaisesRegex(ValueError, "Invalid bounding box"):
            build_match_document(
                "match_1",
                self.frames,
                [row],
                {},
                {},
                {"frame_width": 1280, "frame_height": 720},
            )

    def test_rejects_bounding_boxes_outside_frame(self):
        row = dict(self.tracking_rows[2], x2="1300")
        with self.assertRaisesRegex(ValueError, "exceeds frame bounds"):
            build_match_document(
                "match_1",
                self.frames,
                [row],
                {},
                {},
                {"frame_width": 1280, "frame_height": 720},
            )

    def test_unknown_team_assignment_is_preserved(self):
        document = build_match_document(
            "match_1",
            [self.frames[0]],
            [self.tracking_rows[2]],
            {
                7: {
                    "team_id": None,
                    "team_confidence": 0.0,
                    "role": "unknown",
                }
            },
            {"fps": 25.0, "width": 1920, "height": 1080, "duration": 30.0},
            {"frame_width": 1280, "frame_height": 720},
        )
        detection = document["frames"][0]["detections"][0]
        self.assertIsNone(detection["team_id"])
        self.assertEqual(detection["role"], "unknown")
        self.assertEqual(document["statistics"]["unassigned_pitch_detections"], 1)

class PitchFilterTests(unittest.TestCase):
    def synthetic_frame(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        frame[:80] = (80, 100, 120)
        frame[80:] = (40, 150, 40)
        cv2.line(frame, (20, 120), (280, 120), (255, 255, 255), 2)
        return frame

    def test_person_on_grass_uses_footpoint(self):
        frame = self.synthetic_frame()
        mask, _ = pitch_filter.estimate_green_mask(frame)
        self.assertTrue(pitch_filter.footpoint_is_on_pitch([130, 130, 150, 170], mask))

    def test_green_mask_fills_holes_inside_the_pitch(self):
        frame = self.synthetic_frame()
        cv2.rectangle(frame, (100, 130), (120, 150), (40, 40, 180), -1)
        mask, _ = pitch_filter.estimate_green_mask(frame)
        self.assertGreater(mask[140, 110], 0)

    def test_person_in_stands_is_out(self):
        frame = self.synthetic_frame()
        mask, _ = pitch_filter.estimate_green_mask(frame)
        self.assertFalse(pitch_filter.footpoint_is_on_pitch([130, 20, 150, 70], mask))

    def test_touchline_excludes_person_beyond_visible_line(self):
        frame = self.synthetic_frame()
        mask, _ = pitch_filter.estimate_green_mask(frame)
        touchline = {"visible": True, "grass_boundary_y": 120}
        self.assertFalse(pitch_filter.footpoint_is_on_pitch([130, 80, 150, 110], mask, touchline))

    def test_track_majority_flicker_is_resolved(self):
        states = {12: [True, True, False, True, True], 8: [True, False, None]}
        result = pitch_filter.aggregate_track_pitch_states(states)
        self.assertIs(result[12], True)
        self.assertIs(result[8], False)


class TeamAssignmentTests(unittest.TestCase):
    def test_similar_team_colors_remain_separable_by_descriptor(self):
        red_a = np.full((40, 40, 3), (20, 40, 190), dtype=np.uint8)
        red_b = np.full((40, 40, 3), (25, 45, 185), dtype=np.uint8)
        blue = np.full((40, 40, 3), (180, 60, 30), dtype=np.uint8)
        descriptor_a = team_color.crop_descriptor(red_a)
        descriptor_b = team_color.crop_descriptor(red_b)
        descriptor_blue = team_color.crop_descriptor(blue)
        self.assertGreater(
            team_color.descriptor_similarity(descriptor_a, descriptor_b),
            team_color.descriptor_similarity(descriptor_a, descriptor_blue),
        )

    def test_low_confidence_and_tie_are_unknown(self):
        assignments = aggregate_team_assignments(
            {
                "low": [0, 1, 1, 1, 1, 1],
                "tie": [0, 0, 1, 1],
            },
            minimum_confidence=0.9,
        )
        low = next(row for row in assignments if row["track_id"] == "low")
        tie = next(row for row in assignments if row["track_id"] == "tie")
        self.assertEqual(low["team_cluster"], "")
        self.assertEqual(tie["team_cluster"], "")

    def test_single_majority_below_threshold_is_unknown(self):
        assignment = aggregate_team_assignments(
            {"player": [0, 0, 1]},
            minimum_confidence=0.8,
        )[0]
        self.assertEqual(assignment["team_cluster"], "")
        self.assertEqual(assignment["voting_confidence"], 0.6667)

    def test_invalid_and_small_crops_are_rejected(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        self.assertIsNotNone(crop_jersey(frame, [0, 0, 10, 10]))
        self.assertIsNone(crop_jersey(frame, [0, 0, 3, 10]))
        self.assertIsNone(crop_jersey(frame, [0, 0, 0, 20]))
        self.assertIsNone(crop_jersey(frame, [0, 0, 20]))
        self.assertIsNone(crop_jersey(frame, [0, float("nan"), 20, 20]))

    def test_color_outlier_is_referee_and_players_always_get_a_team(self):
        descriptors = {
            "1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "2": np.array([0.99, 0.01, 0.0], dtype=np.float32),
            "3": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "4": np.array([0.01, 0.99, 0.0], dtype=np.float32),
            "5": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
        quality = {
            track_id: {"sample_count": 5, "color_stability": 0.99}
            for track_id in descriptors
        }
        assignments = classify_track_colors(
            descriptors,
            "synthetic_match",
            track_quality=quality,
        )
        self.assertEqual(assignments["5"]["role"], "referee")
        for track_id in ("1", "2", "3", "4"):
            self.assertEqual(assignments[track_id]["role"], "player")
            self.assertIn(assignments[track_id]["team_cluster"], (0, 1))

    def test_ambiguous_color_is_left_unassigned(self):
        descriptors = {
            **{str(index): np.array([1.0, 0.0, 0.0], dtype=np.float32) for index in range(1, 7)},
            **{str(index): np.array([0.0, 1.0, 0.0], dtype=np.float32) for index in range(7, 13)},
            "13": np.array([0.7071, 0.7071, 0.0], dtype=np.float32),
        }
        quality = {
            track_id: {"sample_count": 1, "color_stability": 1.0}
            for track_id in descriptors
        }
        assignments = classify_track_colors(
            descriptors,
            "ambiguous_match",
            track_quality=quality,
        )
        self.assertEqual(assignments["13"]["team_cluster"], "")
        self.assertEqual(assignments["13"]["role"], "unknown")

    def test_track_assignment_uses_requested_cluster_count(self):
        descriptors = {
            "1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "2": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "3": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
        assignments = classify_track_colors(
            descriptors,
            "three_clusters",
            track_quality={
                track_id: {"sample_count": 1, "color_stability": 1.0}
                for track_id in descriptors
            },
            n_clusters=3,
        )
        self.assertEqual(
            {row["team_cluster"] for row in assignments.values()},
            {0, 1, 2},
        )

    def test_missing_player_crops_are_written_as_unknown(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            tracking_dir = temporary / "outputs" / "tracking" / "no_crops"
            tracking_dir.mkdir(parents=True)
            (tracking_dir / "tracking_with_pitch.csv").write_text(
                "class,on_pitch,track_id\nperson,true,42\n",
                encoding="utf-8",
            )
            with (
                patch.object(
                    team_assigner,
                    "CLUSTERS_ROOT",
                    temporary / "clusters",
                ),
                patch.object(
                    team_assigner,
                    "OUTPUT_ROOT",
                    temporary / "assignments",
                ),
                patch.object(team_assigner, "ROOT", temporary),
            ):
                team_assigner.process_match("no_crops")

            assignment_path = (
                temporary
                / "assignments"
                / "no_crops"
                / "player_team_assignments.csv"
            )
            with assignment_path.open(encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
        self.assertEqual(rows[0]["track_id"], "42")
        self.assertEqual(rows[0]["team_cluster"], "")
        self.assertEqual(rows[0]["role"], "unknown")

    def test_missing_video_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing = Path(temporary_directory) / "missing.mp4"
            with self.assertRaises(FileNotFoundError):
                extract_frames(missing)

class TrackingConfigurationTests(unittest.TestCase):
    def test_botsort_reid_uses_yolo_native_features(self):
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import IterableSimpleNamespace, YAML

        tracker_path = ROOT / "tracking" / "custom_botsort.yaml"
        config = YAML.load(str(tracker_path))
        self.assertTrue(config["with_reid"])
        self.assertEqual(config["model"], "auto")

        args = IterableSimpleNamespace(**config)
        args.device = "cpu"
        tracker = BOTSORT(args)
        self.assertIsNotNone(tracker.encoder)

    def test_tracking_requests_person_and_ball_classes(self):
        class FakeBoxes:
            xyxy = torch.tensor([[2.0, 2.0, 10.0, 10.0]])
            id = torch.tensor([9])
            cls = torch.tensor([32])
            conf = torch.tensor([0.9])

        class FakeResult:
            boxes = FakeBoxes()

            def plot(self, labels=True):
                return np.zeros((20, 20, 3), dtype=np.uint8)

        class FakeModel:
            names = {0: "person", 32: "sports ball"}

            def __init__(self):
                self.track_kwargs = None

            def track(self, _frame, **kwargs):
                self.track_kwargs = kwargs
                return [FakeResult()]

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            frames_dir = temporary / "frames" / "match_1"
            frames_dir.mkdir(parents=True)
            frame_path = frames_dir / "frame_00000.jpg"
            self.assertTrue(
                cv2.imwrite(
                    str(frame_path),
                    np.zeros((20, 20, 3), dtype=np.uint8),
                )
            )
            model = FakeModel()
            with (
                patch.object(tracking, "OUTPUT_DIR", temporary / "tracking"),
                patch.object(tracking, "DETECT_OUTPUT_DIR", temporary / "detect"),
            ):
                tracking.process_match(frames_dir, model)

            self.assertEqual(model.track_kwargs["classes"], [0, 32])
            detection_path = (
                temporary / "tracking" / "match_1" / "tracking_detections.csv"
            )
            with detection_path.open(encoding="utf-8") as source:
                detections = list(csv.DictReader(source))
            self.assertEqual(len(detections), 1)
            self.assertEqual(detections[0]["class"], "sports ball")
            self.assertEqual(detections[0]["track_id"], "9")

class FeatureExtractorTests(unittest.TestCase):
    def test_corrupt_crop_fails_instead_of_shifting_feature_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            valid_crop = temporary / "valid.png"
            invalid_crop = temporary / "invalid.png"
            Image.new("RGB", (8, 8), color="red").save(valid_crop)
            invalid_crop.write_bytes(b"not an image")

            with self.assertRaisesRegex(ValueError, "Unable to read crop image"):
                feature_extractor.extract_batch_features(
                    None,
                    [valid_crop, invalid_crop],
                )


if __name__ == "__main__":
    unittest.main()
