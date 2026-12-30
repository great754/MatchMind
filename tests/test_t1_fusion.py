import unittest

import numpy as np

from src.vision.t1_contacts import (
    Contact,
    _directional_flight,
    _disrupted_flight,
    _distinct_transfer,
    _ground_transfer,
)
from src.vision.t1_fusion import (
    color_support,
    extend_flight,
    path,
    pixel_peak,
    recover_motion,
    repair_islands,
)


def row(i, *players):
    return {
        "frame": i,
        "eligible": True,
        "pan": [1, 0],
        "players": [
            {"id": pid, "team": "Team A", "box": [x - 10, 50, 20, 50], "foot": [x, 100]}
            for pid, x in players
        ],
    }


class FusionTests(unittest.TestCase):
    def test_pixel_search_requires_isolated_visible_core(self):
        import cv2

        frame = np.full((100, 100, 3), (30, 123, 60), dtype=np.uint8)

        def peak():
            return pixel_peak(frame, [50, 50], 10, 20)

        self.assertIsNone(peak())
        cv2.circle(frame, (48, 51), 5, (0, 226, 197), -1)
        np.testing.assert_allclose(peak()["center"], [48, 51], atol=1)
        cv2.circle(frame, (63, 51), 5, (0, 226, 197), -1)
        self.assertIsNone(peak())
        frame[:] = (0, 226, 197)
        self.assertIsNone(peak())

    def test_motion_search_never_publishes_interpolation_as_evidence(self):
        rows = [row(i) for i in range(14)]
        peaks = [[[100 + 3 * i, 100, 8, 8, 39, 96, 28]] for i in range(14)]
        peaks[6] = []
        peaks[8] *= 2
        selected = [
            {
                "center": [104 + 3 * i, 104],
                "bbox": [100 + 3 * i, 100, 8, 8],
                "chroma_match": True,
            }
            if i < 4 or i >= 10
            else None
            for i in range(14)
        ]
        recover_motion(
            rows, selected, peaks, np.cumsum([f["pan"] for f in rows], axis=0), 50, 1280
        )
        self.assertTrue(selected[5]["motion_search"])
        self.assertIsNone(selected[6])
        self.assertIsNone(selected[8])

    def test_flight_extension_needs_anchors_and_independent_motion(self):
        rows = [row(i) for i in range(25)]
        hits = [
            {"center": [100 + 4 * i, 100], "bbox": [96 + 4 * i, 96, 8, 8], "score": 0.8}
            for i in range(25)
        ]
        selected = [
            dict(h, chroma_match=True) if i < 8 else None for i, h in enumerate(hits)
        ]
        layers = [[(dict(h, visual_component=True), 0.1)] for h in hits]

        def run():
            return extend_flight(
                rows,
                selected,
                layers,
                np.cumsum([f["pan"] for f in rows], axis=0),
                50,
                1280,
            )

        self.assertIn(13, run())
        rows[9] = row(9, (2, 136))
        self.assertFalse(run())
        selected[:] = [None] * 25
        self.assertFalse(run())

    def test_pitch_transfer_requires_measured_travel_and_distinct_holds(self):
        frames = [row(i, (1, 100), (2, 160)) for i in range(41)]
        records = []
        for i, f in enumerate(frames):
            f["pitch"] = {"h": [0.1, 0, 0, 0, 0.1, 0, 0, 0, 1]}
            f["ball"] = {"center": [100 + 3 * max(0, min(20, i - 10)), 100]}
            key = 1 if i <= 10 else 2 if i >= 30 else None
            records.append(
                {"state": "controlled" if key else "free", "possessing_player_id": key}
            )

        def check():
            return _ground_transfer(
                frames,
                [f["ball"] for f in frames],
                {(1, "Team A"): 1, (2, "Team A"): 2},
                records,
                10,
                30,
                1,
                2,
                50,
            )

        self.assertTrue(check())
        frames[20]["cut"] = True
        self.assertFalse(check())
        frames[20]["cut"] = False
        frames[20]["pitch"]["h"][2] = 7
        self.assertFalse(check())
        for f in frames[11:30]:
            f["ball"] = None
        self.assertFalse(check())

    def test_challenge_needs_change_in_velocity(self):
        near = [
            Contact(2, (0, 0), 50, 0.33, True) if 18 <= i <= 22 else None
            for i in range(41)
        ]
        points = np.column_stack([np.arange(41), np.zeros(41)])

        def check():
            return _disrupted_flight(near, points, 0, 40, {1: "A", 2: "B"}, 1, 50)

        self.assertFalse(check())
        points[20:, 0] = 20 + np.arange(21) * 5
        self.assertTrue(check())
        points[20:] = np.nan
        self.assertFalse(check())

    def test_color_requires_independent_agreement(self):
        peaks = [[[10, 10, 6, 6, 44, 110, 25]]] * 20
        hits = [[{"center": [13, 13], "score": 0.5}]] * 20
        self.assertTrue(color_support(hits, peaks, 1280))
        self.assertFalse(color_support(hits, [[]] * 20, 1280))
        self.assertFalse(color_support(hits, peaks[:7] + [[]] * 13, 1280))
        self.assertFalse(color_support(hits[:4], peaks[:4], 1280))

    def test_visual_track_needs_neural_anchors(self):
        rows = [row(i) for i in range(30)]
        layers = [
            [({"center": [i * 2, 100], "visual_component": True}, 0.15)]
            for i in range(30)
        ]
        self.assertFalse(any(path(rows, layers, 50, 1280)))
        for i in (1, 2, 3, 28):
            layers[i] = [({"center": [i * 2, 100], "chroma_match": True}, 1)]
        linked = path(rows, layers, 50, 1280)
        self.assertTrue(linked[12]["corroborated"])
        self.assertNotIn("visual_component", linked[2])

    def test_temporarily_borrowed_number_only(self):
        rows = [row(i, (pid, 100 + i)) for i, pid in enumerate((1, 1, 2, 2, 1, 1))]
        rows.append(row(6, (1, 106), (2, 230)))
        self.assertEqual(repair_islands(rows, 50, 1280), 2)
        self.assertEqual([r["players"][0]["id"] for r in rows], [1] * 7)
        self.assertEqual(rows[-1]["players"][1]["id"], 2)

    def test_ambiguous_or_cut_is_not_relinked(self):
        for cut in (False, True):
            rows = [row(0, (1, 100)), row(1, (2, 101)), row(2, (1, 102))]
            if cut:
                rows[1]["cut"] = True
            else:
                rows[1] = row(1, (2, 101), (3, 108))
            self.assertEqual(repair_islands(rows, 50, 1280), 0)

    def test_no_pass_on_id_flicker_or_occluded_endpoint(self):
        frames = [row(i, (1 if i < 7 else 2, 100 + i)) for i in range(15)]
        hits = [{"center": [100 + i * 8, 100]} for i in range(15)]

        def check():
            return _distinct_transfer(
                frames, {(1, "Team A"): 1, (2, "Team A"): 2}, hits, 0, 14, 1, 2, 50, 50
            )

        self.assertFalse(check())
        frames = [row(i, (1, 100), (2, 212)) for i in range(15)]
        self.assertTrue(check())
        hits[8:] = [None] * 7
        self.assertFalse(check())

    def test_directional_flight_rejects_jumps_and_reversal(self):
        for fps in (25, 50):
            p = np.column_stack([np.linspace(0, 180, fps + 1), np.zeros(fps + 1)])
            p[5:8] = np.nan
            self.assertTrue(_directional_flight(p, 0, fps, 50, fps))
            p[fps // 2, 1] = 60
            self.assertFalse(_directional_flight(p, 0, fps, 50, fps))
            p[1:-1] = np.nan
            self.assertFalse(_directional_flight(p, 0, fps, 50, fps))
