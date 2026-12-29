import unittest

from scripts.unify_t1_match import boundary, shift


def frame(*positions):
    return {
        "eligible": True,
        "players": [
            {"id": i, "team": side, "foot": [x, 80], "box": [x - 10, 0, 20, 80]}
            for i, x, side in positions
        ],
    }


class MatchTests(unittest.TestCase):
    def test_link_follows_position_even_when_local_ids_change(self):
        left = frame((51, 15, "Team A"), (52, 100, "Team B"))
        right = frame((2, 102, "Team B"), (1, 17, "Team A"))
        self.assertEqual(boundary(left, right), {1: 51, 2: 52})
        right["cut"] = True
        self.assertEqual(boundary(left, right), {})

    def test_decline_ambiguous_and_conflicting_links(self):
        left = frame((1, 20, "Team A"), (2, 25, "Team A"))
        self.assertEqual(boundary(left, frame((1, 23, "Team A"))), {})
        self.assertEqual(boundary(left, frame((1, 20, "Team B"))), {})

    def test_match_event_time_and_both_participants(self):
        event = {"start": 10, "end": 22, "player_id": 5, "receiver_id": 7}
        shift(event, {5: 125, 7: 90}, 1500)
        self.assertEqual(
            event, {"start": 1510, "end": 1522, "player_id": 125, "receiver_id": 90}
        )
