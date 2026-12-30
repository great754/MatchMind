import unittest
from collections import Counter

import numpy as np

from src.vision.t1_persistence import stable_paths
from src.vision.t1_retention import Retention, collect, match, position_cost

CLIP = {"fps": 25, "width": 800, "height": 440}


def frame(i, pid, x, team="Team A", cut=False, ground=True):
    return {
        "frame": i,
        "cut": cut,
        "pan": [0, 0],
        "eligible": True,
        "pitch": {"h": [0.1, 0, 0, 0, 0.1, 0, 0, 0, 1]} if ground else None,
        "players": [
            {"id": pid, "team": team, "box": [x - 10, 130, 20, 70], "foot": [x, 200]}
        ],
    }


def visible():
    return [frame(i, 1, 100 + i) for i in range(12)] + [
        frame(i, 2, 100 + i, cut=i == 90) for i in range(90, 102)
    ]


def features(tracks, clip, video, encoder):
    for t in tracks.values():
        t.looks = {side: (np.array([1.0, 0.0]), 3) for side in (0, 1)}


def tracks(rows):
    paths = collect(rows, CLIP)
    features(paths, None, None, None)
    return paths


class PersistenceTests(unittest.TestCase):
    def fixes(self, rows, protected=()):
        counts = Counter(p["id"] for f in rows for p in f["players"])
        return stable_paths(rows, CLIP, counts, set(protected))

    def test_position_outweighs_better_shirt_and_prediction_breaks_tie(self):
        def cost(x, sim):
            v = np.array([2.0, 0.0])
            return position_cost(
                (np.zeros(2), v), (np.array([x, 0.0]), v), 1, 1, 9, 4, sim
            )

        self.assertLess(cost(2, 0.90), cost(6, 1.0))
        self.assertLess(cost(2, 0.90), cost(-2, 0.90))

    def test_alternating_track_after_pan(self):
        rows = [
            frame(i, k, 100 + i * 18) for i, k in enumerate([1, 1, 1, 2, 1, 2, 1, 1, 1])
        ]
        for r in rows:
            r["field_pan"] = [17, 0]
        self.assertEqual(self.fixes(rows), {(3, 2): 1, (5, 2): 1})
        self.assertFalse(self.fixes(rows, [2]))
        rows[4]["cut"] = True
        # Only the fully bracketed handoff inside the second shot survives.
        self.assertEqual(self.fixes(rows), {(5, 2): 1})

    def test_breaks_in_both_boundaries_do_not_manufacture_boxes(self):
        rows = [frame(i, 2 if 5 <= i <= 7 else 1, 100 + 2 * i) for i in range(13)]
        rows[4]["players"] = []
        rows[8]["players"] = []
        self.assertEqual(self.fixes(rows), {(i, 2): 1 for i in range(5, 8)})
        self.assertFalse(self.fixes(rows, [2]))
        for reason in ("cut", "owner", "teammate", "implausible", "other_team"):
            from copy import deepcopy

            trial = deepcopy(rows)
            if reason == "cut":
                trial[8]["cut"] = True
            if reason == "owner":
                trial[6]["owner"] = 2
            if reason == "teammate":
                trial[6]["players"].extend(frame(6, 3, 116)["players"])
            if reason == "implausible":
                trial[6]["players"][0]["foot"][1] += 36
            if reason == "other_team":
                trial[6]["players"][0]["team"] = "Team B"
            with self.subTest(reason=reason):
                self.assertFalse(self.fixes(trial))


class ReacquisitionTests(unittest.TestCase):
    def test_joint_assignment_resolves_contested_returns_and_rejects_ties(self):
        from types import SimpleNamespace

        from src.vision.t1_retention import _resolve_competition

        a, b, c, d = [SimpleNamespace(pid=k, time=k * 5) for k in range(4)]
        edges = [(a, c, 0.12, "cut"), (a, d, 0.16, "cut"), (b, c, 0.13, "cut")]
        self.assertEqual(
            {(x.pid, y.pid) for x, y, _, _ in _resolve_competition(edges, 25)},
            {(0, 3), (1, 2)},
        )
        edges.append((b, d, 0.17, "cut"))
        self.assertFalse(list(_resolve_competition(edges, 25)))

    def test_return_across_cut_has_no_fabricated_sightings(self):
        from unittest.mock import patch

        rows = visible()
        rows[-1].update(
            owner=2,
            on_ball={"player_id": 2},
            control={"player_id": 2},
            ball_estimate={"blocker": 2},
        )
        summary = {
            "tracks": 2,
            "boxes": len(rows),
            "clip_stats": {"events": [{"player_id": 2, "receiver_id": None}]},
            "spells": [[101, 101, 2]],
        }
        with patch("src.vision.t1_retention.appearance", features):
            retention = Retention(tracks(rows), CLIP, summary, None, None)
        retention.update(rows[:12])
        retention.update(rows[12:])
        retention.finish()
        self.assertEqual(retention.players, {"1": [0, 101, 24]})
        self.assertEqual(
            summary["returns"], [{"id": 1, "from": 11, "to": 90, "reason": "cut"}]
        )
        self.assertEqual(rows[12]["players"][0]["reacquired_after"], 78)
        self.assertEqual(summary["spells"], [[101, 101, 1]])
        self.assertEqual(rows[-1]["owner"], 1)
        self.assertEqual(retention.carriers[101]["player_id"], 1)
        self.assertEqual(rows[-1]["control"]["player_id"], 1)
        self.assertEqual(rows[-1]["ball_estimate"]["blocker"], 1)
        self.assertEqual(summary["clip_stats"]["events"][0]["player_id"], 1)

    def test_cut_needs_both_position_and_appearance(self):
        for reason in (
            "missing",
            "mismatch",
            "unmapped",
            "impossible",
            "opponent",
            "mixed",
            "keeper",
            "too_late",
        ):
            with self.subTest(reason=reason):
                rows = visible()
                if reason == "unmapped":
                    for r in rows:
                        r["pitch"] = None
                if reason == "impossible":
                    for r in rows[12:]:
                        r["players"][0]["foot"][0] += 500
                if reason == "too_late":
                    for r in rows[12:]:
                        r["frame"] += 220
                paths = tracks(rows)
                if reason == "missing":
                    paths[2].looks.clear()
                if reason == "mismatch":
                    paths[2].looks[0] = (np.array([0.0, 1.0]), 3)
                if reason == "opponent":
                    paths[2].votes.clear()
                    paths[2].votes["Team B"] = 12
                if reason == "mixed":
                    paths[2].votes["Team B"] = 3
                if reason == "keeper":
                    paths[2].blocked = True
                self.assertEqual(match(paths, CLIP, [])[0], {})

    def test_pan_out_and_back_with_camera_displacement(self):
        rows = [frame(i, 1, 18) for i in range(10)]
        for i in range(10, 115):
            f = frame(i, 2, 18)
            if i < 110:
                f["players"] = []
            f["pan"] = [-5 if i < 60 else 5 if i < 110 else 0, 0]
            rows.append(f)
        aliases, links = match(tracks(rows), CLIP, [])
        self.assertEqual(aliases, {2: 1})
        self.assertEqual(links[0]["reason"], "pan")

    def test_ambiguous_teammates_pass_participants_or_overlap_never_merge(self):
        paths = tracks(visible())
        self.assertEqual(
            match(paths, CLIP, [{"player_id": 1, "receiver_id": 2}])[0], {}
        )
        for section in (slice(0, 12), slice(12, None), slice(None)):
            rows = visible()
            for r in rows[section]:
                r["players"].append(
                    frame(r["frame"], 3, 100 + r["frame"])["players"][0]
                )
            aliases, _ = match(tracks(rows), CLIP, [])
            if section == slice(None):
                self.assertNotIn(3, aliases)
                self.assertNotIn(3, aliases.values())
            else:
                self.assertFalse(aliases)
