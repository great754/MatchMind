import unittest

import numpy as np

from src.vision.t1_contacts import _directional_flight, _distinct_transfer
from src.vision.t1_fusion import color_support, path, repair_islands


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
