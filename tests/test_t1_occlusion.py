import unittest
from copy import deepcopy

from src.vision.t1_occlusion import infer

CLIP = {"width": 960, "height": 540, "fps": 25}


def sequence(observed=6, missing=5):
    frames = []
    for i in range(observed + missing):
        x = 100 + 5 * i
        p = {"id": 8, "team": "Red", "foot": [x, 300], "box": [x - 15, 200, 30, 100]}
        visible = i < observed
        frames.append(
            {
                "frame": i,
                "eligible": True,
                "players": [p],
                "pan": [3, 0],
                "ball": {"center": [x + 8, 298]} if visible else None,
                "nearest": 8 if visible else None,
                "streak": i + 1 if visible else 0,
                "owner": 8 if visible and i >= 39 else None,
            }
        )
    return {"frames": frames, "summary": {}}


class OcclusionTests(unittest.TestCase):
    def test_tracks_carrier_in_current_pixels_and_increases_uncertainty(self):
        result = sequence(40, 20)
        baseline = deepcopy(result["frames"])
        infer(result, CLIP)
        self.assertEqual(result["summary"]["estimated"], 15)
        frames = result["frames"]
        first = frames[40]["ball_estimate"]
        last = frames[54]["ball_estimate"]
        self.assertEqual(
            (first["player_id"], first["basis"], first["anchor"]), (8, "possession", 39)
        )
        self.assertAlmostEqual(first["center"][0], 308, delta=1)
        self.assertGreater(last["center"][0], first["center"][0] + 60)
        self.assertGreater(last["radius_px"], first["radius_px"])
        self.assertNotIn("ball_estimate", frames[55])
        for f in frames:
            f.pop("ball_estimate", None)
        self.assertEqual(frames, baseline)

    def test_provisional_control_cannot_renew_itself(self):
        result = sequence(6, 22)
        infer(result, CLIP)
        first = deepcopy(result)
        infer(result, CLIP)
        self.assertEqual(result, first)
        self.assertEqual(result["summary"]["estimated"], 8)
        self.assertEqual(result["frames"][6]["ball_estimate"]["basis"], "proximity")
        self.assertTrue(all(f["owner"] is None for f in result["frames"]))

    def test_abstains_on_weak_or_competing_support(self):
        for kind in (
            "short",
            "release",
            "referee",
            "ambiguous",
            "above feet",
            "other player",
        ):
            with self.subTest(kind=kind):
                result = sequence(2 if kind == "short" else 6)
                rows = result["frames"]
                if kind == "release":
                    rows[5]["ball"]["center"][0] += 22
                if kind == "referee":
                    rows[5]["players"][0]["team"] = "Referee"
                if kind == "ambiguous":
                    rows[5]["players"].append(dict(rows[5]["players"][0], id=12))
                if kind == "above feet":
                    rows[5]["ball"]["center"][1] = 260
                if kind == "other player":
                    rows[6]["players"].append(
                        dict(rows[6]["players"][0], id=9, foot=[137, 300])
                    )
                infer(result, CLIP)
                self.assertEqual(result["summary"]["estimated"], 0)

    def test_stops_on_loss_or_discontinuity(self):
        for kind in (
            "missing",
            "cut",
            "filtered",
            "jump",
            "changed",
            "zoom",
            "boundary",
        ):
            with self.subTest(kind=kind):
                result = sequence()
                stop = result["frames"][7]
                if kind == "missing":
                    stop["players"] = []
                if kind == "cut":
                    stop["pan"] = [180, 0]
                if kind == "filtered":
                    stop["eligible"] = False
                if kind == "jump":
                    stop["players"][0]["foot"][0] += 170
                if kind == "changed":
                    stop["players"][0]["id"] = 9
                if kind == "zoom":
                    stop["players"][0]["box"][3] = 210
                clip = dict(CLIP, width=140) if kind == "boundary" else CLIP
                infer(result, clip)
                self.assertEqual(result["summary"]["estimated"], 1)

    def test_reacquisition_wins_and_distant_reacquisition_vetoes(self):
        for x, expected in [(148, 2), (810, 0)]:
            result = sequence(6, 3)
            after = result["frames"][8]
            after["ball"] = {"center": [x, 300]}
            infer(result, CLIP)
            self.assertEqual(result["summary"]["estimated"], expected)
            self.assertNotIn("ball_estimate", after)
            self.assertEqual(after["ball"]["center"], [x, 300])

    def test_human_references_have_no_effect(self):
        result = sequence()
        rows = result["frames"]
        rows[6]["reference"] = {"box": [700, 231, 12, 13]}
        infer(result, CLIP)
        self.assertLess(rows[6]["ball_estimate"]["center"][0], 150)
