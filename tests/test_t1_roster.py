import unittest

from src.vision.t1_roster import MatchRoster


class MatchRosterTests(unittest.TestCase):
    def setUp(self):
        self.roster = MatchRoster()
        self.summary = {"fps": 25, "clip_stats": {"events": []}}

    def show(self, start, team, ids, estimates=()):
        for i in range(start, start + 6):
            self.roster.observe(
                {
                    "frame": i,
                    "players": [{"id": key, "team": team} for key in ids],
                    "player_estimates": [{"id": key} for key in estimates],
                }
            )

    def test_number_limits_and_event_priority(self):
        self.show(0, "Team A", range(501, 514))
        self.show(10, "Team B", range(601, 614))
        self.summary["clip_stats"]["events"].append(
            {"player_id": 513, "receiver_id": 512}
        )
        self.roster.assign(self.summary)
        r = self.summary["roster"]
        self.assertEqual(set(r.values()), set(range(1, 23)))
        self.assertEqual(len(r), 22)
        self.assertTrue(all((int(k) < 600) == (n <= 11) for k, n in r.items()))
        self.assertNotEqual(r["513"], r["512"])

    def test_hard_cut_with_all_numbers_busy_does_not_blank_next_shot(self):
        self.show(0, "Team A", range(1, 12))
        self.show(6, "Team A", range(12, 23))
        self.summary["clip_stats"]["events"] = [{"player_id": 1, "receiver_id": 12}]
        self.roster.assign(self.summary)
        roster = self.summary["roster"]
        for start in [1, 12]:
            self.assertEqual(
                {roster[str(k)] for k in range(start, start + 11)}, set(range(1, 12))
            )
        self.assertNotEqual(roster["1"], roster["12"])

    def test_holds_number_through_cut_and_reuses_only_after_last_sighting(self):
        self.show(0, "Team A", [381])
        self.show(301, "Team A", range(10, 21))
        self.show(601, "Team A", [381])
        self.show(900, "Team A", [], estimates=[381])
        self.show(1000, "Team A", range(40, 51))
        self.show(1400, "Team A", range(60, 71))
        self.summary["returns"] = [{"id": 381}]
        self.roster.assign(self.summary)
        r = self.summary["roster"]
        slot = r["381"]
        self.assertNotIn(slot, [r.get(str(k)) for k in range(10, 21)])
        self.assertIn(slot, [r.get(str(k)) for k in range(40, 51)])
        self.assertIn(slot, [r.get(str(k)) for k in range(60, 71)])

    def test_ambiguous_kits_and_keepers_never_get_opponent_numbers(self):
        self.show(0, "Team A", [44, 45])
        self.show(6, "Team B", [44])
        self.roster.observe(
            {
                "frame": 12,
                "players": [{"id": 45, "team": "Other", "keeper_team": "Team A"}],
            }
        )
        self.roster.assign(self.summary)
        self.assertEqual(self.summary["roster"], {})
        self.assertEqual(self.summary["keeper_ids"], [45])
