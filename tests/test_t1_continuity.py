"""Synthetic track/ball paths with known contacts, independent of local footage."""

import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.vision.t1_evidence import contact_hit, prepare_contacts
from src.vision.t1_finish import _continue, _cutback, _net_peaks
from src.vision.t1_goal import goal_posts, refine_shots
from src.vision.t1_identity import number_participants, stabilize
from src.vision.t1_possession import apply_possession

CLIP = {"width": 1000, "height": 600, "fps": 25}


def player(pid, x, team="Team A"):
    return {"id": pid, "foot": [x, 200], "box": [x - 12, 140, 24, 60], "team": team}


def row(i, people, ball=None, pan=0):
    return {
        "frame": i,
        "eligible": True,
        "players": people,
        "ball": None if ball is None else {"center": [ball, 200]},
        "pan": [pan, 0],
        "owner": None,
    }


def scene(xs, other="Team A", pan=0):
    return {
        "summary": {},
        "frames": [
            row(
                i,
                [player(8, 100 + i * pan), player(20, 260 + i * pan, other)],
                None if x is None else x + i * pan,
                pan,
            )
            for i, x in enumerate(xs)
        ],
    }


class FinishEvidence(unittest.TestCase):
    def test_motion_requires_a_coherent_path_through_the_posts(self):
        start = np.array([-0.5, 0.9])
        speed = np.array([0.15, -0.08])
        points = [(i, start + i * speed) for i in (4, 5, 6)]
        self.assertEqual(set(_continue(start, speed, points)), {4, 5, 6})
        self.assertFalse(_continue(start, speed, points[:2]))
        self.assertFalse(_continue(start, -speed, points))
        self.assertFalse(
            _continue(start, speed, [(i, points[0][1]) for i in (4, 5, 6)])
        )
        high = np.array([0, -1])
        self.assertFalse(
            _continue(start + high, speed, [(i, p + high) for i, p in points])
        )

    def test_stationary_spot_is_suppressed_in_the_net(self):
        blank = np.zeros((60, 60, 3), np.uint8)
        spot = blank.copy()
        spot[23:27, 31:35] = 255
        self.assertEqual(len(_net_peaks(spot, spot, spot)), 0)
        self.assertGreater(len(_net_peaks(spot, blank, blank)), 0)

    def test_cutback_needs_a_return_to_play_below_the_goal(self):
        start = np.array([-0.15, 1.68])
        path = [start + i * np.array([-0.06, 0.03]) for i in range(4)]
        self.assertTrue(_cutback(start, [None, *path]))
        self.assertFalse(_cutback(start, [None, *path[:3]]))
        self.assertFalse(_cutback(start, list(reversed(path))))
        self.assertFalse(_cutback(start - [0, 1], [p - [0, 1] for p in path]))


class Identity(unittest.TestCase):
    def test_dormant_prediction_needs_a_unique_same_team_return(self):
        for case in (
            "return",
            "ambiguous",
            "cut",
            "expired",
            "wrong kit",
            "appearance",
            "pitch",
        ):
            start = 95 if case == "expired" else 55
            frames = []
            for i in range(start + 12):
                x = 100 + 6 * i
                people = [player(1, x)] if i < 10 else []
                # A nearby active teammate remains continuously tracked.
                people.append(player(9, x + 100))
                if i >= start:
                    people.append(
                        player(42, x, "Team B" if case == "wrong kit" else "Team A")
                    )
                    if case == "ambiguous":
                        people.append(player(43, x + 1))
                f = row(i, people, pan=4)
                f["cut"] = case == "cut" and i == 25
                f["pitch"] = {"h": [0.05, 0, -0.2 * i, 0, 0.05, 0, 0, 0, 1]}
                if case == "pitch" and i >= start:
                    f["pitch"]["h"][2] += 40
                frames.append(f)
            result = {"frames": frames, "summary": {}}

            def signatures(parts, _, case=case):
                for part in parts:
                    part.appearance = np.full(
                        (8, 3),
                        100.0 if case == "appearance" and part.source == 42 else 30.0,
                    )

            with patch("src.vision.t1_identity._appearance", side_effect=signatures):
                stabilize(result, CLIP, Path("test-video.mp4"))
            first = frames[0]["players"][0]
            returned = frames[start]["players"][1]
            self.assertEqual(
                result["summary"]["predicted_returns"], int(case == "return"), case
            )
            self.assertEqual(first["id"] == returned["id"], case == "return", case)
            self.assertTrue(all(len(f["players"]) == 1 for f in frames[10:start]))
            active = [
                next(p["id"] for p in f["players"] if p["source_id"] == 9)
                for f in frames
            ]
            self.assertEqual(len(set(active)), 2 if case == "cut" else 1, case)
            if case == "return":
                self.assertEqual(returned["reacquired_after"], 45)
                self.assertEqual(returned["roster_number"], first["roster_number"])

    def test_limit_is_per_team_and_never_forces_a_merge(self):
        frames = [
            row(
                i,
                [
                    player(j, 40 * j, "Team A" if j <= 13 else "Team B")
                    for j in range(1, 26)
                ]
                + [player(26, 150, "Other")],
            )
            for i in range(8)
        ]
        result = {"frames": frames, "summary": {}}
        stabilize(result, CLIP)
        self.assertEqual(result["summary"]["tracks"], 26)
        self.assertEqual(set(result["summary"]["roster"].values()), set(range(1, 23)))
        for f in frames:
            self.assertEqual(len({p["id"] for p in f["players"]}), 26)
            self.assertEqual(sum(p["roster_number"] is None for p in f["players"]), 4)
            self.assertIsNone(f["players"][-1]["roster_number"])

    def test_strong_appearance_memory_vetoes_real_turn(self):
        frames = [
            row(i, [player(1, 160 - 5 * abs(i - 12)), player(2, 160 + 5 * abs(i - 12))])
            for i in range(25)
        ]
        result = {"frames": frames, "summary": {}}

        def distinct(requests, path):
            return {
                key: np.array([key[1] * 80])
                for samples in requests.values()
                for key, _ in samples
                if isinstance(key, tuple)
            }

        with patch("src.vision.t1_identity._signatures", side_effect=distinct):
            stabilize(result, CLIP, Path("test-video.mp4"))
        self.assertEqual(result["summary"]["teammate_repairs"], 0)
        self.assertEqual(frames[-1]["players"][0]["id"], 1)

    def test_same_kit_intersection_with_pan_and_missing_box(self):
        for swap in (True, False):
            frames = []
            for i in range(25):
                raw = (2, 1) if swap and i >= 12 else (1, 2)
                players = [player(raw[0], 100 + 13 * i), player(raw[1], 220 + 3 * i)]
                if 11 <= i <= 13:
                    players.pop()
                frames.append(row(i, players, pan=8))
            result = {"frames": frames, "summary": {}}
            frames[18]["ball_estimate"] = {"blocker": frames[18]["players"][0]["id"]}
            stabilize(result, CLIP)
            self.assertEqual(result["summary"]["teammate_repairs"], int(swap))
            paths = [[p["id"] for p in f["players"]] for f in frames]
            self.assertTrue(all(pair == paths[0] for pair in paths[:11] + paths[14:]))
            self.assertEqual(frames[18]["ball_estimate"]["blocker"], paths[0][0])
            self.assertEqual(len(paths[12]), 1)
            before = deepcopy(result)
            stabilize(result, CLIP)
            self.assertEqual(before, result)

    def test_complete_overlap_can_hide_both_boxes(self):
        frames = []
        for i in range(25):
            a, b = (1, 2) if i < 12 else (2, 1)
            people = (
                [] if 9 <= i <= 15 else [player(a, 100 + 5 * i), player(b, 220 - 5 * i)]
            )
            frames.append(row(i, people))
        result = {"frames": frames, "summary": {}}
        stabilize(result, CLIP)
        self.assertEqual(result["summary"]["teammate_repairs"], 1)
        self.assertEqual(frames[12]["players"], [])
        self.assertEqual(frames[0]["players"][0]["id"], frames[-1]["players"][0]["id"])

    def test_close_parallel_runners_keep_their_ids(self):
        frames = [
            row(i, [player(1, 100 + i * 5), player(2, 122 + i * 5)]) for i in range(22)
        ]
        result = {"frames": frames, "summary": {}}
        stabilize(result, CLIP)
        self.assertEqual(result["summary"]["teammate_repairs"], 0)
        self.assertTrue(all([p["id"] for p in f["players"]] == [1, 2] for f in frames))

    def test_reappears_after_pan_and_missed_frames(self):
        result = scene([100] * 17, pan=10)
        for i, f in enumerate(result["frames"]):
            if 6 <= i <= 9:
                f["players"].pop(0)
            elif i > 9:
                f["players"][0]["id"] = 101
        result["frames"][11].update(
            ball=None, ball_estimate={"player_id": 101, "blocker": 20}
        )
        stabilize(result, CLIP)
        self.assertEqual(result["summary"]["tracks"], 2)
        frames = result["frames"]
        self.assertEqual(frames[0]["players"][0]["id"], frames[-1]["players"][0]["id"])
        self.assertEqual(
            frames[11]["ball_estimate"]["player_id"], frames[0]["players"][0]["id"]
        )
        before = deepcopy(result)
        stabilize(result, CLIP)
        self.assertEqual(before, result)

    def test_reciprocal_kit_swap_preserves_both_paths(self):
        frames = [
            row(
                i,
                [
                    player(1 if i < 6 else 2, 100 + 5 * i),
                    player(2 if i < 6 else 1, 160 - 5 * i, "Team B"),
                ],
            )
            for i in range(14)
        ]
        stabilize({"frames": frames, "summary": {}}, CLIP)
        ids = [[p["id"] for p in f["players"]] for f in frames]
        self.assertNotEqual(ids[0][0], ids[0][1])
        self.assertTrue(all(pair == ids[0] for pair in ids))

    def test_never_bridge_opposite_teams_cuts_or_ambiguous_returns(self):
        for scenario in ("different", "cut", "ambiguous", "jump"):
            frames = [row(i, [player(1, 100)]) for i in range(5)]
            for i in range(5, 12):
                players = [
                    player(
                        2,
                        600 if scenario == "jump" else 100,
                        "Team B" if scenario == "different" else "Team A",
                    )
                ]
                if scenario == "ambiguous":
                    players.append(player(3, 100))
                frames.append(row(i, players))
            frames[5]["cut"] = scenario == "cut"
            stabilize({"frames": frames, "summary": {}}, CLIP)
            self.assertNotIn(1, [p["id"] for p in frames[-1]["players"]], scenario)


class Contacts(unittest.TestCase):
    def events(self, result):
        apply_possession(result, CLIP)
        return result["summary"]["clip_stats"]["events"]

    def test_three_near_frames_without_camera_fit_and_ambiguous_feet(self):
        a = scene([101, 102, 103, None])
        self.events(a)
        self.assertEqual([f["owner"] for f in a["frames"]], [8, 8, 8, None])
        b = scene([100] * 5)
        for f in b["frames"]:
            f["players"].append(player(100, 102))
        self.events(b)
        self.assertEqual(b["summary"]["possession_frames"], 0)

    def test_challenge_without_retained_control_is_not_intercepted(self):
        approach = [100] * 6 + list(range(120, 260, 20))
        for ending in (
            [260] * 3 + [None] * 6,
            [260, 254, 246, 230, 200, 160, 120, 100],
        ):
            result = scene(approach + ending, other="Team B")
            self.assertEqual(self.events(result), [])

    def test_opposing_transfer_needs_reliable_kits_at_both_contacts(self):
        for index in (0, 1):
            result = scene(
                [100] * 5 + list(range(120, 260, 20)) + [260] * 7, other="Team B"
            )
            for frame in result["frames"]:
                frame["players"][index]["kit_margin"] = None
            self.assertEqual(self.events(result), [])
            self.assertEqual(result["frames"][-1]["owner"], 20)

    def test_corroborated_recovery_with_primary_support_survives_jump_filter(self):
        result = scene([150, 151, 500, 501, 502, 503, 504, 505, 506, 154, 155])
        frames = result["frames"]
        frames[2].update(
            ball=None, ball_recovery={"center": [500, 200], "corroborated": True}
        )
        prepare_contacts(frames, CLIP)
        self.assertEqual(contact_hit(frames[2])["center"], [500, 200])
        self.assertTrue(all(contact_hit(f) for f in frames[2:9]))

    def test_in_flight_has_no_nearest_player_credit(self):
        result = scene([100] * 5 + list(range(120, 260, 20)) + [260] * 7, pan=4)
        (event,) = self.events(result)
        midpoint = result["frames"][(event["start"] + event["end"]) // 2]
        self.assertEqual(midpoint["control"]["state"], "in_flight")
        self.assertIsNone(midpoint["on_ball"])

    def test_reserve_a_slot_for_a_supported_pass_recipient(self):
        result = {
            "frames": [
                row(i, [player(j, 40 * j) for j in range(1, 13 if i < 6 else 12)])
                for i in range(9)
            ],
            "summary": {
                "clip_stats": {"events": [{"player_id": 1, "receiver_id": 12}]}
            },
        }
        number_participants(result, 25)
        roster = result["summary"]["roster"]
        self.assertIn("12", roster)
        self.assertEqual(len(set(roster.values())), 11)
        self.assertTrue(
            all(
                f["players"][-1]["roster_number"] == roster["12"]
                for f in result["frames"][:6]
            )
        )

    def test_stationary_spot_veto_preserves_raw_evidence_and_real_kicks(self):
        for spot in (110, 940):
            for restart in (True, False):
                xs = (
                    [spot] * 11 + [spot - 15, spot - 29, spot - 42]
                    if restart
                    else [530, 550] + [spot] * 11
                )
                frames = scene(xs, pan=3)["frames"]
                for i, f in enumerate(frames):
                    f["pitch"] = {"h": [0.1, 0, -0.3 * i, 0, 0.1, 14, 0, 0, 1]}
                prepare_contacts(frames, CLIP)
                self.assertTrue(all(f["ball"] is not None for f in frames))
                self.assertEqual(
                    sum(bool(f.get("penalty_mark")) for f in frames),
                    0 if restart else 11,
                )
                self.assertEqual(bool(contact_hit(frames[6])), restart)
                snapshot = deepcopy(frames)
                prepare_contacts(frames, CLIP)
                self.assertEqual(snapshot, frames)

    def test_transfer_and_opposing_touch_are_distinct(self):
        for side, kind in [("Team A", "completed"), ("Team B", "intercepted")]:
            a = scene([100] * 4 + list(range(120, 260, 20)) + [260] * 5, side, pan=7)
            events = self.events(a)
            self.assertEqual(len(events), 1)
            e = events[0]
            self.assertEqual(
                (e["kind"], e["player_id"], e["receiver_id"]), (kind, 8, 20)
            )
            self.assertEqual(
                a["summary"]["team_possession"]["Team A"]["confirmed_passes"],
                int(side == "Team A"),
            )

    def test_one_touch_redirect_with_no_sustained_receiver_control(self):
        approach = [100] * 4 + list(range(120, 261, 20))
        redirection = scene(approach + [235, 215, 195])
        e = self.events(redirection)
        self.assertEqual(
            [(x["reception"], x["receiver_id"]) for x in e], [("touch", 20)]
        )
        self.assertEqual(self.events(scene(approach + [280, 300, 320])), [])
        self.assertEqual(self.events(scene(approach + [None, 215, 195])), [])

    def test_no_pass_on_missing_flight_or_recovery_by_sender(self):
        for xs in (
            [100] * 5 + [None] * 8 + [260] * 6,
            [100] * 5 + [130, 155, 180, 155, 130] + [100] * 6,
        ):
            self.assertEqual(self.events(scene(xs)), [])
        a = scene([100] * 5 + list(range(120, 260, 20)) + [260] * 5)
        a["frames"][7]["cut"] = True
        self.assertEqual(self.events(a), [])

    def test_no_control_from_inference_rescans_alone_or_pan(self):
        a = scene([100] * 8)
        for f in a["frames"]:
            f["ball_recovery"] = f["ball"]
            f["ball"] = None
        self.events(a)
        self.assertEqual(a["summary"]["possession_frames"], 0)
        b = scene([100] * 5 + [None] * 3 + [100] * 6, pan=30)
        for f in b["frames"][8:]:
            f["players"][0]["id"] = 88
        self.assertEqual(self.events(b), [])


class GoalFlights(unittest.TestCase):
    def setUp(self):
        self.clip = {"width": 704, "height": 396, "fps": 25}

    def fixture(self):
        frames = []
        rows = []
        for i in range(17):
            f = row(i, [player(7, 360)], 360 + 13 * i)
            f["ball"].update(center=[360 + 13 * i, 200 - 2 * i], score=0.87)
            frames.append(f)
            rows.append([[[520, 120, 62, 640, 140, 62, 0.98]], []])
        return frames, rows

    def test_detect_post_pair_requires_crossbar(self):
        image = np.zeros((396, 704), np.uint8)
        image[120:190, 520:524] = 255
        image[140:210, 640:644] = 255
        self.assertFalse(goal_posts(image))
        for x in range(520, 644):
            y = 120 + (x - 520) // 6
            image[y : y + 3, x] = 255
        self.assertTrue(goal_posts(image))

    def test_kick_toward_visible_posts_counts_once_and_retains_evidence(self):
        frames, rows = self.fixture()
        result = {"frames": frames, "summary": {}}
        apply_possession(result, self.clip, visual=rows)
        (shot,) = result["summary"]["clip_stats"]["events"]
        self.assertEqual(
            (shot["kind"], shot["player_id"], shot["goal_candidate"]), ("shot", 7, True)
        )
        self.assertTrue(frames[shot["end"]]["shot_view"]["peak"])
        self.assertTrue(
            all(
                f["owner"] is None and f["on_ball"] is None
                for f in frames[shot["start"] + 1 : shot["end"] + 1]
            )
        )
        self.assertEqual(frames[shot["end"]]["control"]["state"], "shot_flight")
        snapshot = deepcopy(result)
        apply_possession(result, self.clip, visual=rows)
        self.assertEqual(result, snapshot)

    def test_corner_delivery_is_not_a_shot(self):
        frames, rows = self.fixture()
        for f in frames:
            # Map the delivery to the corner and the posts to the goal line.
            f["pitch"] = {"h": [0,0,105,-.15,0,121,0,0,1]}
        stats = {"events": []}
        refine_shots(stats, frames, self.clip, rows)
        self.assertEqual(stats["events"], [])

    def test_keeper_conflict_leaves_shooter_unknown(self):
        frames, rows = self.fixture()
        for f in frames:
            keeper = player(8, 580)
            keeper["keeper_team"] = f["players"][0]["team"]
            f["players"].append(keeper)
        stats = {"events": []}
        refine_shots(stats, frames, self.clip, rows)
        shot, = stats["events"]
        self.assertIsNone(shot["team"])
        self.assertIsNone(shot["player_id"])

    def test_no_finishing_bonus_for_cut_pass_or_stationary_ball(self):
        for case in ("cut", "pass", "stationary", "missing goal"):
            frames, rows = self.fixture()
            events = []
            if case == "pass":
                events.append({"kind": "completed", "start": 0, "end": 16})
            if case == "cut":
                for f in frames:
                    f["cut"] = True
            if case == "stationary":
                for f in frames:
                    f["ball"]["center"] = [540, 160]
            if case == "missing goal":
                rows = [[[], []] for _ in frames]
            stats = {"events": events}
            refine_shots(stats, frames, self.clip, rows)
            self.assertEqual(stats["events"], events, case)
            self.assertFalse(any(f.get("shot_view") for f in frames))
