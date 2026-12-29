import unittest

import cv2
import numpy as np

from src.vision.t1_camera import camera_step, plausible, recover, scene
from src.vision.t1_pitch import mapping


def sequence(count):
    rows = [{"eligible": True, "pitch": None, "players": []} for _ in range(count)]
    rows[0]["pitch"] = mapping((np.eye(3), "landmarks"), 105, 68)
    return rows


class CameraRecoveryTests(unittest.TestCase):
    def test_markings_resolve_divergent_views_without_overwriting_landmarks(self):
        for mode in ("supported", "ambiguous", "conflicting"):
            rows = sequence(5)
            other = np.eye(3)
            other[0, 2] = 22
            rows[4]["pitch"] = mapping((other, "landmarks"), 105, 68)
            for row in rows:
                row["players"] = [{"foot": [x, 40]} for x in range(10, 80, 10)]
            marks = {"Side line top": [[x, 0] for x in np.linspace(0, 1, 40)]}
            if mode != "ambiguous":
                marks["Middle line"] = [[0.5, y] for y in np.linspace(0, 1, 40)]
            lines = {"2": marks}
            if mode == "conflicting":
                lines["3"] = {
                    **marks,
                    "Middle line": [[0.5 - 22 / 105, y] for y in np.linspace(0, 1, 40)],
                }
            recover(rows, [None] + [np.eye(3)] * 4, 105, 68, 25, markings=lines)
            self.assertEqual(rows[4]["pitch"]["source"], "landmarks")
            if mode == "supported":
                self.assertEqual(rows[2]["pitch"]["assumption"], "marking_support")
                self.assertEqual(rows[2]["pitch"]["anchor"], 0)
            else:
                self.assertIsNone(rows[2]["pitch"])

    def test_measured_motion_direction_and_native_scale(self):
        rng = np.random.default_rng(48)
        image = rng.integers(0, 256, (540, 960, 3), dtype=np.uint8)
        shifted = cv2.warpAffine(
            image, np.float32([[1, 0, 10], [0, 1, -5]]), (960, 540)
        )
        step = camera_step(scene(image, []), scene(shifted, []))
        self.assertIsNotNone(step)
        np.testing.assert_allclose(
            np.asarray(step) @ [480, 270, 1], [490, 265, 1], atol=0.25
        )
        self.assertIsNone(
            camera_step(scene(image, []), scene(np.zeros_like(image), []))
        )

    def test_composition_and_reference(self):
        rows = sequence(4)
        original = rows[0]["pitch"]
        step = np.array([[1.01, 0, 2], [0, 1.01, -1], [0, 0, 1]])
        recover(rows, [None, step, step, step], 105, 68, 25)
        self.assertIs(original, rows[0]["pitch"])
        for i in range(1, 4):
            pitch = rows[i]["pitch"]
            self.assertEqual(pitch["source"], "estimated")
            self.assertEqual(pitch["anchor"], 0)
            self.assertFalse(pitch["bidirectional"])
            h = np.array(pitch["h"]).reshape(3, 3)
            np.testing.assert_allclose(
                h @ np.linalg.matrix_power(step, i), np.eye(3), atol=1e-6
            )
        self.assertLess(rows[3]["pitch"]["shift_px"][0], 0)

    def test_no_motion_no_copy_or_crossing_cuts(self):
        for steps, cuts in (
            ([None, np.eye(3), None, np.eye(3)], ()),
            ([None] + [np.eye(3)] * 3, {2}),
        ):
            rows = sequence(4)
            recover(rows, steps, 105, 68, 25, cuts)
            self.assertIsNotNone(rows[1]["pitch"])
            self.assertIsNone(rows[2]["pitch"])
            self.assertIsNone(rows[3]["pitch"])

    def test_rejects_singular_cached_motion(self):
        rows = sequence(2)
        recover(rows, [None, np.zeros((3, 3))], 105, 68, 25)
        self.assertIsNone(rows[1]["pitch"])

    def test_backwards_and_disagreement(self):
        step = np.array([[1, 0, 2], [0, 1, 0], [0, 0, 1]])
        rows = sequence(3)
        rows.reverse()
        recover(rows, [None, step, step], 105, 68, 25)
        self.assertEqual(rows[0]["pitch"]["anchor"], 2)
        self.assertEqual(rows[0]["pitch"]["shift_px"], [4, 0])
        for offset, accepted in ((-4, True), (12, False)):
            rows = sequence(3)
            other = np.eye(3)
            other[0, 2] = offset
            rows[2]["pitch"] = mapping((other, "landmarks"), 105, 68)
            recover(rows, [None, step, step], 105, 68, 25)
            self.assertEqual(rows[1]["pitch"] is not None, accepted)
            if accepted:
                self.assertTrue(rows[1]["pitch"]["bidirectional"])

    def test_no_reanchoring_beyond_limit_or_mapping_filtered_frames(self):
        rows = sequence(115)
        rows[1]["eligible"] = False
        steps = [None] + [np.eye(3)] * 114
        recover(rows, steps, 105, 68, 25)
        self.assertIsNone(rows[1]["pitch"])
        self.assertIsNotNone(rows[75]["pitch"])
        self.assertIsNone(rows[76]["pitch"])
        marks = {
            str(i): {"Side line top": [[x, 0] for x in np.linspace(0, 1, 40)]}
            for i in range(0, 115, 12)
        }
        recover(rows, steps, 105, 68, 25, markings=marks)
        self.assertIsNotNone(rows[100]["pitch"])
        self.assertIsNone(rows[101]["pitch"])

    def test_rejects_projecting_all_players_outside_pitch(self):
        rows = sequence(2)
        rows[0]["players"] = [{"foot": [200, 40]}] * 8
        self.assertFalse(plausible(rows[0]["pitch"], rows[0]["players"]))
        recover(rows, [None, np.eye(3)], 105, 68, 25)
        self.assertTrue(all(f["pitch"] is None for f in rows))
