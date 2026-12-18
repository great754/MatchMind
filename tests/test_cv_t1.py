"""Synthetic mechanics tests. The real test_match check runs separately."""

import unittest

from scripts.prepare_t1 import gameplay
from src.vision.t1 import Players, Possession, associate, classify, shirt_votes


def layer(x=None, pan=0, keep=True, score=0.36):
    candidates = [] if x is None else [{"center": [x, 100], "score": score}]
    return {"eligible": keep, "pan": (pan, 0), "candidates": candidates}


class TestT1(unittest.TestCase):
    def test_wide_angle(self):
        self.assertTrue(gameplay(0.50, [70, 180, 200], 1000))
        self.assertFalse(gameplay(0.49, [70, 100, 120], 1000))
        self.assertFalse(gameplay(0.82, [210, 250, 280], 1000))
        self.assertFalse(gameplay(0.88, [100, 100, 450], 1000))
        self.assertFalse(gameplay(0.80, [], 1000))

    def test_presets(self):
        for hue, saturation, value, expected in [
            (120, 150, 160, "Barcelona"),
            (172, 190, 100, "Barcelona"),
            (0, 16, 240, "Real Madrid"),
            (92, 140, 220, "Referee"),
            (47, 140, 120, "Unknown"),
        ]:
            vote = shirt_votes([[hue, saturation, value, 10]], "clasico")
            self.assertEqual(classify([vote]), expected)
        self.assertEqual(classify([shirt_votes([[172, 190, 150, 12]], "test_match")]), "Red")
        self.assertEqual(classify([{"Red": 0.48, "Yellow": 0.45}]), "Unknown")

    def test_player_pan_and_kit_gate(self):
        players = Players("test_match")

        def step(i, x, pan=0, hue=172):
            person = {"box": (x, 50, 20, 80), "score": 0.9, "shirt": [[hue, 176, 208, 12]]}
            return players.step(dict(layer(pan=pan), people=[person]), i/25, (1080, 1080))[0]

        first = step(0, 80)
        after = step(1, 160, 80)
        self.assertEqual(first["id"], after["id"])
        self.assertEqual(after["residual_px_s"], (0, 0))
        step(2, 160)
        step(3, 160)
        step(4, 160, hue=44)
        self.assertNotEqual(step(5, 160, hue=27)["id"], first["id"])
        players.step(layer(keep=False), 6/25, (1080, 1080))
        self.assertNotEqual(step(7, 160)["id"], first["id"])

    def test_real_observations_only(self):
        rows = [layer(10), layer(110, 100), layer(), layer(112), layer(900)]
        linked = associate(rows)
        self.assertEqual([bool(x) for x in linked], [True, True, False, True, False])
        for row, hit in zip(rows, linked):
            if hit:
                self.assertIn(hit, row["candidates"])

    def test_linker_resets_on_excluded_frame(self):
        self.assertEqual(associate([layer(10), layer(10, keep=False), layer(10)]), [None]*3)
        self.assertIsNotNone(associate([layer(20, score=0.85)])[0])

    def test_only_consecutive_proximity_counts(self):
        rule = Possession()
        people = [
            {"id": 1, "foot": (0, 0), "team": "Red"},
            {"id": 2, "foot": (100, 0), "team": "Yellow"},
            {"id": 3, "foot": (45, 0), "team": "Referee"},
        ]
        for _ in range(39):
            self.assertIsNone(rule.step(people, (45, 0)))
        self.assertEqual(rule.step(people, (45, 0)), 1)
        self.assertIsNone(rule.step(people, (80, 0)))
        self.assertEqual(rule.streak, 1)
        self.assertIsNone(rule.step(people, None))
        self.assertEqual(rule.streak, 0)
        rule.step(people, (46, 0))
        self.assertEqual(rule.streak, 0)
        people[1]["foot"] = (80, 0)
        rule.step(people, (40, 0))
        self.assertEqual(rule.streak, 0)
