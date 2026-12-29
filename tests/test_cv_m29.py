"""M29 must use every human source but keep pseudo-labels and split gates honest."""
import unittest

from src.vision.dataset29 import audit


def frame(identifier, number=8, proposal=False):
    proposals = ([{"source_pipeline": "Gemini 3.1 Pro temporal proposal"}] if proposal else [])
    return {"frame_id": identifier, "recording_id": "clip", "frame": number, "width": 100, "height": 50,
            "context": [{"frame": number - 2}, {"frame": number - 1}, {"frame": number}],
            "proposals": proposals, "original_match_group": "unknown", "match_identity_confirmed": False}


class M29AuditTests(unittest.TestCase):
    def test_all_latest_humans_are_included_but_raw_gemini_is_not_a_target(self):
        value = audit(prior_human_counts={"visible": 10, "not_visible": 2, "uncertain": 1}, prior_identified_match_groups=["known"],
                      m27_batch={"frames": [frame("a")]}, m27_revisions=[{"task_id": "a", "state": "visible", "bbox": [1, 1, 3, 3]}],
                      m28_batch={"frames": [frame("b", proposal=True)]}, m28_revisions=[{"task_id": "b", "state": "not_visible", "bbox": None, "accepted_proposal": "gemini"}])
        self.assertEqual(value["human_authoritative"]["total"], 15)
        self.assertEqual(value["gemini_pseudo_labels"]["raw_m28_proposals"], 1)
        self.assertEqual(value["gemini_pseudo_labels"]["accepted_as_training_targets"], 0)
        self.assertEqual(value["gemini_pseudo_labels"]["human_decisions_assisted_by_a_proposal"], 1)
        self.assertEqual(value["training"]["status"], "blocked")

    def test_bad_context_blocks_training(self):
        broken = frame("a"); broken["context"][-1]["frame"] = 9
        value = audit(prior_human_counts={}, prior_identified_match_groups=["a", "b", "c"],
                      m27_batch={"frames": [broken]}, m27_revisions=[{"task_id": "a", "state": "visible", "bbox": [1, 1, 3, 3]}],
                      m28_batch={"frames": []}, m28_revisions=[])
        self.assertFalse(value["temporal_context"]["passed"])
        self.assertIn("human annotation or temporal-context integrity check failed", value["training"]["blockers"])
