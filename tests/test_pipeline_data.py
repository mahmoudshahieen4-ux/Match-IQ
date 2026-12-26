import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from match_data import build_match_document
from preprocess import extract_frames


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
                "confidence": "0.8",
                "x1": "10",
                "y1": "20",
                "x2": "30",
                "y2": "60",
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
                "confidence": "0.9",
                "x1": "10",
                "y1": "20",
                "x2": "30",
                "y2": "60",
            },
        ]

    def test_joins_by_frame_and_track_and_counts_unique_players(self):
        document = build_match_document(
            "match_1",
            self.frames,
            self.tracking_rows + [self.tracking_rows[2]],
            {7: {"team_id": 0, "team_confidence": 0.9}},
            {"fps": 25.0, "width": 1920, "height": 1080, "duration": 30.0},
            {"frame_width": 1280, "frame_height": 720},
        )

        self.assertEqual([frame["frame_index"] for frame in document["frames"]], [0, 1])
        self.assertEqual(len(document["frames"][0]["detections"]), 2)
        self.assertEqual(document["frames"][0]["detections"][1]["team_id"], 0)
        self.assertIsNone(document["frames"][1]["detections"][0]["team_id"])
        self.assertEqual(document["statistics"]["total_person_detections"], 2)
        self.assertEqual(document["statistics"]["unique_tracked_players"], 2)
        self.assertEqual(document["statistics"]["total_ball_detections"], 1)
        self.assertEqual(document["statistics"]["players_per_team"], {"0": 1})
        self.assertEqual(document["statistics"]["tracking_duration_seconds"]["7"], 0.0)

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


if __name__ == "__main__":
    unittest.main()
