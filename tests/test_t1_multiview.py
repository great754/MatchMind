"""Offline T1 recovery must stay bounded and separate from observed events."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from scripts.publish_t1_library import load_context, reverse_meta
from scripts.rescan_t1_ball import reverse_windows
from src.vision.t1_camera import recover_context, refine_camera
from src.vision.t1_contacts import _travel
from src.vision.t1_identity import _field_match, bridge_players
from src.vision.t1_pitch import mapping
from src.vision.t1_temporal import recover_ball, search_crops
from tests.test_t1_camera import sequence
from tests.test_t1_continuity import player, row
from tests.test_t1_occlusion import CLIP
from tests.test_t1_temporal import box, path


class BallViews(unittest.TestCase):
    def test_local_search_never_uses_estimates_or_crosses_a_cut(self):
        frames = path(12, range(2, 12))["frames"]
        frames[6]["cut"] = True
        frames[9]["ball_estimate"] = {"center": [100, 200]}
        crops = search_crops(frames, CLIP)
        self.assertEqual(set(crops), set("2345"))
        self.assertEqual(crops["2"][-2:], [480, 270])

    def test_reverse_context_uses_only_consecutive_future_images(self):
        frames = path(9, range(9))["frames"]
        frames[3]["cut"] = True
        frames[6]["eligible"] = False

        class Video:
            index = -1

            def read(self):
                self.index += 1
                return True, np.full((9, 16, 3), self.index, dtype=np.uint8)

        views = list(reverse_windows(Video(), frames))
        self.assertEqual([i for i, _, _ in views], [0, 3])
        self.assertEqual([int(x[0, 0, 0]) for x in views[1][1]], [5, 4, 3])

    def test_changed_preview_or_window_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            preview = root / "video.mp4"
            preview.write_bytes(b"movie")
            clip = dict(CLIP, sha256="original")
            r = path(8, {3})
            meta = reverse_meta(clip, r["frames"], preview)
            r.update(source_sha256="original", ball_sha256=meta["weights"])
            cache = root / "ball-reverse.json"
            cache.write_text(json.dumps({"meta": meta, "candidates": {"3": [box(3)]}}))
            load_context(r, clip, root)
            self.assertEqual(r["frames"][3]["reverse"], [box(3)])
            r["frames"][4]["cut"] = True
            with self.assertRaises(ValueError):
                load_context(r, clip, root)
            r["frames"][4]["cut"] = False
            preview.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_context(r, clip, root)

    def test_extra_image_views_require_shape_and_motion_support(self):
        for mode in ("local", "reverse"):
            for case in ("supported", "far", "shirt", "no contrast", "cut"):
                result = path(10, {4})
                frames = result["frames"]
                hit = box(14 if case == "far" else 4)
                frames[4][mode] = [hit]
                if case == "shirt":
                    frames[4]["players"] = [player(2, 124)]
                    frames[4]["players"][0]["box"] = [100, 180, 48, 60]
                if case == "cut":
                    frames[5 if mode == "reverse" else 4]["cut"] = True
                image = np.full((320, 320, 3), (40, 145, 40), np.uint8)
                if case != "no contrast":
                    cv2.circle(image, (124, 210), 4, (245, 245, 245), -1)
                with patch("src.vision.t1_temporal.cv2.VideoCapture") as cap:
                    cap.return_value.retrieve.return_value = (True, image)
                    recover_ball(result, CLIP, "video.mp4")
                self.assertEqual(
                    frames[4].get("ball_recovery", {}).get("view"),
                    mode if case == "supported" else None,
                    (mode, case),
                )
                self.assertIsNone(frames[4]["ball"])

    def test_sparse_motion_requires_consistency(self):
        for jump in (0, 60):
            r = path(18, [*range(8), 9, 10])
            r["frames"][11]["ball"]["center"][0] += jump
            recover_ball(r, CLIP)
            self.assertEqual("ball_estimate" in r["frames"][7], not jump)
            self.assertNotIn("ball_estimate", r["frames"][3])


class Continuity(unittest.TestCase):
    def test_player_gap_has_two_sightings_and_no_synthetic_detection(self):
        for cut in (False, True):
            frames = [
                row(i, [] if 5 <= i < 10 else [player(1, 100 + 5 * i)])
                for i in range(15)
            ]
            frames[7]["cut"] = cut
            offset = np.array([[i * 2, 0] for i in range(15)])
            count = bridge_players(frames, offset, CLIP)
            self.assertEqual(count, 0 if cut else 5)
            self.assertEqual(frames[7]["players"], [])
            if not cut:
                np.testing.assert_allclose(
                    frames[7]["player_estimates"][0]["foot"], [135, 200]
                )
            self.assertIsNone(frames[7]["owner"])

    def test_pitch_match_requires_velocity_and_appearance(self):
        p = (np.array([22.0, 35]), np.array([4.0, 1]))
        q = (p[0] + p[1], p[1])
        self.assertIsNotNone(_field_match(p, q, 1, 12, 0.1))
        self.assertIsNone(_field_match(p, q, 1, 60, 0.1))
        self.assertIsNone(_field_match(p, (q[0], -p[1]), 1, 12, 0.1))

    def test_directional_flight_can_bridge_one_obstruction(self):
        points = np.array([[10.0 * i, 0.0] for i in range(25)])
        points[7:14] = np.nan
        self.assertTrue(_travel(points, 0, 24, 60, 25, points))
        points[14:] += np.array([60.0, 0])
        self.assertFalse(_travel(points, 0, 24, 60, 25, points))
        points[0] = np.nan
        self.assertFalse(_travel(points, 0, 24, 60, 25, points))

    def test_only_bidirectional_player_pan_extends_across_textureless_run(self):
        for both in (False, True):
            frames = sequence(17)
            if both:
                frames[-1]["pitch"] = frames[0]["pitch"]
            for f in frames:
                f.update(
                    pan=[0, 0],
                    players=[{"id": i, "foot": [i * 20, 30]} for i in range(1, 5)],
                )
            recover_context(frames, [None] * 17, 105, 68, 25, set(), {})
            self.assertEqual(bool(frames[8]["pitch"]), both)

    def test_stabilization_replays_and_never_moves_pinned_poses(self):
        frames = sequence(13)
        for i, f in enumerate(frames):
            m = np.eye(3)
            if i >= 6:
                m[0, 2] = 8
            f["players"] = [{"foot": [x, 30]} for x in (20, 45, 70)]
            f["pitch"] = mapping(
                (m, "landmarks" if i in (0, 12) else "motion"), 105, 68
            )
        steps = [None] + [np.eye(3)] * 12

        def run():
            refine_camera(frames, steps, 105, 68, 25, set(), {"0": {}})
            return [f["pitch"]["h"][2] for f in frames]

        first = run()
        self.assertAlmostEqual(first[6], 4, places=4)
        self.assertEqual((first[0], first[12]), (0, 8))
        self.assertEqual(first, run())
