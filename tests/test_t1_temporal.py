import unittest
from copy import deepcopy
from unittest.mock import patch

import cv2
import numpy as np

from src.vision.t1_camera import recover
from src.vision.t1_temporal import _compact_ball, recover_ball
from tests.test_t1_camera import sequence as cameras
from tests.test_t1_occlusion import CLIP, sequence


def path(count, missed):
    result = sequence(count, 0)
    for i, row in enumerate(result["frames"]):
        row.update(
            players=[],
            nearest=None,
            streak=0,
            candidates=[],
            ball=None if i in missed else box(i),
        )
    return result


def box(i, score=0.6):
    return {
        "center": [100 + 6 * i, 210],
        "score": score,
        "bbox": [95 + 6 * i, 205, 10, 10],
    }


class TemporalTests(unittest.TestCase):
    def test_weak_peak_needs_tight_bracket_and_corroboration(self):
        for other in (4, 12):
            result = path(10, {4})
            row = result["frames"][4]
            row["candidates"] = [box(4, 0.035)]
            row["rescan"] = [box(other, 0.03)]
            image = np.zeros((300, 300, 3), np.uint8)
            cv2.circle(image, (124, 210), 4, (245, 245, 245), -1)
            with patch("src.vision.t1_temporal.cv2.VideoCapture") as video:
                video.return_value.retrieve.return_value = (True, image)
                recover_ball(result, CLIP, "preview.mp4")
            self.assertEqual("ball_recovery" in row, other == 4)
            if other == 4:
                self.assertEqual(row["ball_recovery"]["score"], 0.035)
                self.assertNotIn("ball_estimate", row)
            else:
                self.assertEqual(row["ball_estimate"]["basis"], "interpolated")

    def test_reject_sock_and_require_preview_for_new_weak_peaks(self):
        image = np.full((300, 300, 3), (35, 120, 70), np.uint8)
        cv2.rectangle(image, (121, 183), (127, 215), (250, 250, 250), -1)
        self.assertFalse(_compact_ball(image, box(4)))
        result = path(10, {4})
        row = result["frames"][4]
        row["candidates"] = row["rescan"] = [box(4, 0.04)]
        recover_ball(result, CLIP)
        self.assertNotIn("ball_recovery", row)

    def test_single_scale_peak_rejected_on_jersey_or_outside_field(self):
        image = np.full((300, 300, 3), (35, 120, 70), np.uint8)
        cv2.circle(image, (124, 210), 4, (245, 245, 245), -1)
        for mode in ("clear", "jersey", "sideline"):
            result = path(10, {4})
            row = result["frames"][4]
            row["candidates"] = [box(4, 0.06)]
            if mode == "jersey":
                row["players"] = [
                    {
                        "id": 1,
                        "box": [110, 190, 28, 80],
                        "foot": [124, 270],
                        "team": "Team A",
                    }
                ]
            if mode == "sideline":
                row["pitch"] = {"h": np.diag([0.2, 0.5, 1]).flatten().tolist()}
            with patch("src.vision.t1_temporal.cv2.VideoCapture") as video:
                video.return_value.retrieve.return_value = (True, image)
                recover_ball(result, CLIP, "preview.mp4")
            self.assertEqual("ball_recovery" in row, mode == "clear")

    def test_reacquisition_backcast_is_bounded_and_respects_cuts(self):
        for cut in (False, True):
            result = path(16, range(9))
            frames = result["frames"]
            frames[9]["cut"] = cut
            recover_ball(result, CLIP)
            self.assertEqual(result["summary"]["estimated"], 0 if cut else 4)
            self.assertNotIn("ball_estimate", frames[4])
            if not cut:
                e = frames[5]["ball_estimate"]
                self.assertEqual((e["basis"], e["anchor"]), ("backcast", 9))
                np.testing.assert_allclose(e["center"], box(5)["center"])
                self.assertIsNone(frames[5]["ball"])
                self.assertIsNone(frames[5]["owner"])

    def test_longer_bridge_requires_motion_agreement(self):
        result = path(30, range(6, 23))
        frames = result["frames"]
        recover_ball(result, CLIP)
        self.assertEqual(frames[14]["ball_estimate"]["basis"], "interpolated")
        np.testing.assert_allclose(
            frames[14]["ball_estimate"]["center"], box(14)["center"]
        )
        for i in range(23, 30):
            frames[i]["ball"] = box(46 - i)
        recover_ball(result, CLIP)
        self.assertNotIn("ball_estimate", frames[14])

    def test_weaker_peak_between_hits_is_visual_evidence(self):
        for source, scale in [("rescan", 1280), ("candidates", 960)]:
            result = path(8, {4})
            row = result["frames"][4]
            row[source] = [box(4, 0.09)]
            recover_ball(result, CLIP)
            self.assertEqual(row["ball_recovery"]["scale"], scale)
            self.assertEqual(row["ball_recovery"]["score"], 0.09)
            self.assertNotIn("ball_estimate", row)
            self.assertIsNone(row["ball"])
            self.assertEqual(row["streak"], 0)
            self.assertIsNone(row["owner"])

    def test_no_image_evidence_means_interpolation_only(self):
        result = path(10, {4, 5})
        rows = result["frames"]
        rows[5]["reference"] = {"box": [500, 200, 20, 20]}
        recover_ball(result, CLIP)
        self.assertEqual(result["summary"]["recovered"], 0)
        for i in [4, 5]:
            e = rows[i]["ball_estimate"]
            self.assertEqual(e["basis"], "interpolated")
            self.assertEqual(e["until"], 6)
            np.testing.assert_allclose(e["center"], box(i)["center"])
        previous = deepcopy(result)
        recover_ball(result, CLIP)
        self.assertEqual(previous, result)

    def test_detached_false_track_cannot_confirm_itself(self):
        result = path(15, range(4, 12))
        for row in result["frames"][4:12]:
            row["rescan"] = [dict(box(0), center=[811, 250])]
        recover_ball(result, CLIP)
        self.assertEqual(result["summary"]["recovered"], 0)

    def test_limited_extrapolation_and_actual_camera_motion(self):
        result = path(15, range(5, 15))
        result["frames"][5]["pan"] = [-3, 4]
        recover_ball(result, CLIP)
        self.assertEqual(result["summary"]["estimated"], 5)
        e = result["frames"][5]["ball_estimate"]
        self.assertEqual(e["basis"], "predicted")
        np.testing.assert_allclose(e["center"], [124, 214])
        self.assertNotIn("ball_estimate", result["frames"][10])

    def test_cuts_and_ineligible_frames_break_support(self):
        for mode in ("pan", "eligible", "ids"):
            result = path(8, {4})
            row = result["frames"][4]
            if mode == "pan":
                row["pan"] = [300, 0]
            elif mode == "eligible":
                row["eligible"] = False
            else:
                for i, f in enumerate(result["frames"]):
                    f["players"] = [
                        {
                            "id": j + (10 if i >= 4 else 0),
                            "foot": [10, 10],
                            "team": "Red",
                            "box": [5, 0, 10, 10],
                        }
                        for j in range(3)
                    ]
            recover_ball(result, CLIP)
            self.assertNotIn("ball_estimate", row)

    def test_shielding_needs_a_persistent_player_and_no_new_possession(self):
        result = sequence(3, 15)
        recover_ball(result, CLIP)
        e = result["frames"][5]["ball_estimate"]
        self.assertEqual(e["basis"], "screened")
        self.assertEqual(e["blocker"], 8)
        self.assertTrue(all(f["owner"] is None for f in result["frames"]))
        self.assertNotIn("ball_estimate", result["frames"][-1])

    def test_motion_near_same_feet_supports_longer_gap(self):
        result = sequence(3, 16)
        rows = result["frames"]
        rows[-1]["ball"] = {"center": [195, 298]}
        recover_ball(result, CLIP)
        e = rows[12]["ball_estimate"]
        self.assertEqual((e["basis"], e["player_id"]), ("carrier", 8))
        self.assertEqual(e["until"], 18)
        rows[9]["players"] = []
        recover_ball(result, CLIP)
        self.assertNotIn("ball_estimate", rows[12])

    def test_camera_pan_needs_independent_confirmation_and_respects_cuts(self):
        for mode in ("confirmed", "changed", "cut"):
            frames = cameras(4)
            for i, f in enumerate(frames):
                f["pan"] = [2, 0]
                f["players"] = [
                    {
                        "id": j,
                        "foot": [
                            20 * j + (20 if mode == "changed" and i >= 2 else 2 * i),
                            40,
                        ],
                    }
                    for j in range(1, 5)
                ]
            step = np.array([[1.0, 0, 2], [0, 1, 0], [0, 0, 1]])
            recover(
                frames,
                [None, step, None, step],
                105,
                68,
                25,
                cuts={2} if mode == "cut" else (),
            )
            if mode == "confirmed":
                self.assertEqual(frames[3]["pitch"]["assumption"], "player_pan")
                self.assertEqual(frames[3]["pitch"]["shift_px"], [-6, 0])
            else:
                self.assertIsNone(frames[3]["pitch"])
