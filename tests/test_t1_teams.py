"""Checks with synthetic kits, image scales and known control transitions."""

import unittest
from copy import deepcopy

import numpy as np

from src.vision.t1_possession import apply_possession
from src.vision.t1_teams import assign, sample, split_evidence


def kit(body, shorts, trim):
    image = np.full((150, 90, 3), (45, 125, 55), dtype=np.uint8)
    image[23:62, 30:60] = body
    image[30:48, 41:49] = trim
    image[62:80, 30:60] = shorts
    return sample(image, (20, 10, 50, 110))


class KitTests(unittest.TestCase):
    def test_mixed_white_sleeves_numbers_and_shorts(self):
        white = (245, 245, 245)
        samples = {}
        for k in range(9):
            views = []
            for i in range(12):
                color = (68, 25, 96) if k < 4 else white if k < 8 else (15, 15, 15)
                if i in (2, 6):
                    color = white
                q, v = kit(color, white if k < 8 else (20, 20, 20), white)
                views.append((3 * i, q, v))
            samples[k] = views
        labels, _ = assign(samples)
        self.assertEqual(
            [labels[k][0] for k in range(9)],
            ["Team A"] * 4 + ["Team B"] * 4 + ["Other"],
        )

    def test_no_second_team_from_one_mode(self):
        views = [(i, 1, np.ones(8)) for i in range(10)]
        self.assertEqual(assign({i: views for i in range(10)})[0], {})

    def test_crossing_requires_a_sustained_contradiction(self):
        centers = np.array([[0.0, 0.0], [80.0, 80.0]])
        views = [(3 * i, 1.0, centers[int(i >= 10)]) for i in range(20)]
        self.assertEqual(split_evidence(views[:14], centers, 25), [])
        self.assertEqual(
            split_evidence(views, centers, 25), [(0, 27, "Team A"), (30, 57, "Team B")]
        )


def scene(xs, scale=10, other=30, team="Team B"):
    rows = []
    for i, x in enumerate(xs):
        rows.append(
            {
                "frame": i,
                "eligible": True,
                "pitch": {"h": np.diag([1 / scale, 1 / scale, 1.0]).flatten().tolist()},
                "players": [
                    {"foot": [scale * 10, scale * 34], "id": 42, "team": "Team A"},
                    {"foot": [scale * other, scale * 34], "id": 93, "team": team},
                ],
                "ball": {"center": [scale * x, scale * 34]} if x is not None else None,
            }
        )
    return {"frames": rows, "summary": {}}


class MetricTests(unittest.TestCase):
    def test_scale_independent_control_and_recovered_measurement(self):
        for scale in (5, 40):
            result = scene([12] * 12, scale=scale)
            frames = result["frames"]
            frames[3]["ball_recovery"] = frames[3].pop("ball")
            frames[3]["ball"] = None
            apply_possession(result, {"fps": 25})
            self.assertEqual(result["summary"]["spells"], [[5, 11, 42]])
            self.assertEqual(frames[6]["control"]["distance_m"], 2.0)
            self.assertIsNone(
                result["summary"]["team_possession"]["Team A"]["confirmed_pass_share"]
            )
            original = deepcopy(result)
            apply_possession(result, {"fps": 25})
            self.assertEqual(result, original)

    def test_tie_and_unmapped_or_unclassified_players(self):
        result = scene([10.0] * 20, other=10.3)
        apply_possession(result, {"fps": 25})
        self.assertEqual(result["frames"][-1]["control"]["state"], "contested")
        self.assertEqual(result["summary"]["possession_frames"], 0)
        for f in result["frames"]:
            f["players"][0]["team"] = "Unknown"
            f["players"][1]["team"] = "Other"
        apply_possession(result, {"fps": 25})
        self.assertEqual(result["summary"]["possession_frames"], 0)
        result = scene([10.0] * 20)
        for f in result["frames"]:
            f["pitch"] = None
        apply_possession(result, {"fps": 25})
        self.assertEqual(result["summary"]["possession_frames"], 0)

    def test_no_estimate_feedback_or_perpetual_retention(self):
        result = scene([10.0] * 10 + [None] * 501)
        for f in result["frames"][10:]:
            f["ball_estimate"] = {"center": [100, 340]}
        apply_possession(result, {"fps": 25})
        self.assertEqual(result["summary"]["spells"], [[5, 9, 42]])
        self.assertEqual(result["frames"][509]["control"]["attribution"], "retained")
        self.assertIsNone(result["frames"][509]["owner"])
        self.assertEqual(result["frames"][510]["control"]["attribution"], "unknown")

    def test_pass_share_excludes_interceptions_and_missing_evidence(self):
        xs = [10.0] * 15 + list(np.linspace(10, 30, 26)) + [30.0] * 15
        for team, missing, share in [
            ("Team A", False, 1.0),
            ("Team B", False, None),
            ("Team A", True, None),
        ]:
            result = scene(xs, team=team)
            if missing:
                result["frames"][24]["ball"] = None
            apply_possession(result, {"fps": 25})
            stats = result["summary"]["team_possession"]["Team A"]
            self.assertEqual(stats["confirmed_pass_share"], share)
            self.assertEqual(stats["confirmed_passes"], int(share is not None))

    def test_highlight_follows_control_without_retaining_old_owner_in_flight(self):
        result = scene(
            [10.0] * 15 + list(np.linspace(10, 30, 26)) + [30.0] * 15, team="Team A"
        )
        apply_possession(result, {"fps": 25})
        frames = result["frames"]
        self.assertEqual(
            frames[15]["on_ball"],
            {"basis": "control", "player_id": 42, "team": "Team A"},
        )
        self.assertEqual(frames[26]["control"]["player_id"], 42)
        self.assertIsNone(frames[26]["on_ball"])
        self.assertEqual(
            frames[41]["on_ball"],
            {"basis": "candidate", "player_id": 93, "team": "Team A"},
        )
        self.assertEqual(frames[45]["on_ball"]["basis"], "control")
        self.assertEqual(
            result["summary"]["clip_stats"]["events"],
            [
                {
                    "start": 15,
                    "end": 41,
                    "kind": "completed",
                    "player_id": 42,
                    "receiver_id": 93,
                    "team": "Team A",
                }
            ],
        )

    def test_inferred_carrier_is_display_only_and_must_be_in_frame(self):
        result = scene([10.0] * 10 + [None] * 5)
        frames = result["frames"]
        for f in frames[10:]:
            f["ball_estimate"] = {
                "basis": "carrier",
                "player_id": 42,
                "center": [100, 340],
            }
        frames[11]["players"] = []
        frames[12]["ball_estimate"]["basis"] = "predicted"
        frames[13]["players"][0]["team"] = "Other"
        frames[14]["eligible"] = False
        apply_possession(result, {"fps": 25})
        self.assertEqual(frames[10]["on_ball"]["basis"], "occlusion")
        self.assertTrue(all(f["on_ball"] is None for f in frames[11:]))
        self.assertEqual(result["summary"]["possession_frames"], 5)
        self.assertEqual(result["summary"]["clip_stats"]["events"], [])

    def test_shot_candidates_do_not_require_a_guessed_shooter(self):
        for other, shooter in [(85, 93), (30, None)]:
            result = scene([85.0] * 15 + list(np.linspace(85, 104, 25)), other=other)
            apply_possession(result, {"fps": 25})
            events = result["summary"]["clip_stats"]["events"]
            self.assertEqual(len(events), 1)
            self.assertEqual(
                events[0],
                {
                    "kind": "shot",
                    "start": 16,
                    "end": 39,
                    "team": "Team B" if shooter else None,
                    "player_id": shooter,
                    "receiver_id": None,
                },
            )
