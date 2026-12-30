import unittest

import cv2
import numpy as np

from src.vision.t1_carrier import recover_carrier
from src.vision.t1_evidence import contact_hit
from src.vision.t1_retention import match
from src.vision.t1_roster import MatchRoster
from tests.test_t1_retention import CLIP, frame, tracks


def sequence():
    rows = [frame(i, 11, 200 + i) for i in range(26)]
    for i, f in enumerate(rows):
        hit = {"bbox": [197 + i, 193, 8, 8], "center": [201 + i, 197], "score": 0.82}
        f.update(
            owner=None,
            ball=hit if i < 9 and i != 6 else None,
            candidates=[hit] if i == 9 else [],
        )
    return rows


class CarrierSearchTests(unittest.TestCase):
    def test_pixels_before_estimates_no_feedback(self):
        rows = sequence()

        def read(i):
            image = np.full((440, 800, 3), (22, 120, 31), np.uint8)
            cv2.circle(image, (201 + i, 197), 4, (245, 245, 245), -1)
            return image

        stats = recover_carrier(rows, CLIP, read)
        self.assertEqual(stats["visual"], 1)
        self.assertEqual(rows[9]["carrier_peak"]["player_id"], 11)
        self.assertNotIn("ball_estimate", rows[9])
        self.assertIsNone(contact_hit(rows[9]))
        self.assertEqual(rows[10]["ball_estimate"]["anchor"], 8)
        self.assertEqual(rows[10]["ball_estimate"]["blocker"], 11)
        self.assertNotIn("ball_estimate", rows[18])
        self.assertTrue(all(f["owner"] is None for f in rows))

    def test_empty_pixels_do_not_count_as_a_visual_hit(self):
        rows = sequence()
        recover_carrier(rows, CLIP, lambda i: np.zeros((440, 800, 3), np.uint8))
        self.assertNotIn("carrier_peak", rows[9])
        self.assertEqual(rows[9]["ball_estimate"]["player_id"], 11)

    def test_veto_competing_players_cuts_marks_and_release(self):
        for reason in ("teammate", "cut", "mark", "release", "exit"):
            rows = sequence()
            if reason == "cut":
                rows[9]["cut"] = True
            if reason == "mark":
                rows[9]["penalty_mark"] = True
            if reason == "exit":
                rows[9]["players"] = []
            if reason == "teammate":
                rows[9]["players"].extend(frame(9, 7, 211)["players"])
            if reason == "release":
                rows[10]["ball"] = dict(rows[8]["ball"], center=[380, 198])
            with self.subTest(reason=reason):
                recover_carrier(rows, CLIP, lambda i: np.zeros((440, 800, 3), np.uint8))
                self.assertNotIn("carrier_peak", rows[9])
                self.assertNotIn("ball_estimate", rows[9])


class EdgeMemoryTests(unittest.TestCase):
    def test_same_side_and_appearance_required_despite_camera_offset(self):
        for incoming, appearance, link in [
            (783, True, True),
            (18, True, False),
            (783, False, False),
            (450, True, False),
        ]:
            with self.subTest(incoming=incoming, appearance=appearance):
                rows = [frame(i, 11, 783, ground=False) for i in range(10)]
                for i in range(10, 51):
                    f = frame(i, 22, incoming, ground=False)
                    if i < 40:
                        f["players"] = []
                    # Align the feet even in the wrong-side trials.
                    f["pan"] = [(incoming - 783) / 30 if i < 40 else 0, 0]
                    rows.append(f)
                paths = tracks(rows)
                if not appearance:
                    paths[22].looks[0] = (np.array([0.0, 1.0]), 3)
                aliases, _ = match(paths, CLIP, [], edges_only=True)
                self.assertEqual(aliases, {22: 11} if link else {})

    def test_reserve_slot_while_player_is_offscreen_and_release_at_cut(self):
        for cut in (False, True):
            r = MatchRoster(CLIP)
            for i in range(20):
                f = frame(
                    i, 11 if i < 10 else 12, 785 if i < 10 else 40, cut=cut and i == 10
                )
                f["pan"] = [10, 0]
                r.observe(f)
            summary = {"clip_stats": {"events": []}}
            r.assign(summary, {"11": 11, "12": 11})
            self.assertEqual(summary["roster"]["11"] == summary["roster"]["12"], cut)
