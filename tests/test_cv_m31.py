import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_cv_m31_dataset import _allocate, _candidate_frames, _review_ids, report, set_review_frames_to_broadcast


def source(name, frames=1000):
    return {"recording_id": name, "frames": frames}


class M31DatasetTests(unittest.TestCase):
    def test_allocation_is_exact_and_reserves_broad_short_clip_coverage(self):
        rows = [source("tottenham_arsenal_long", 154954)] + [source(f"clip_{i}") for i in range(10)]
        allocation = _allocate(rows, 1000)
        self.assertEqual(sum(allocation.values()), 1000)
        self.assertEqual(allocation["tottenham_arsenal_long"], 700)
        self.assertTrue(allocation["clip_0"] >= 12)

    def test_temporal_candidate_frames_are_unique_and_have_context(self):
        frames = _candidate_frames(source("clip", 100), 20)
        self.assertEqual(len(frames), 20)
        self.assertEqual(len(set(frames)), 20)
        self.assertGreaterEqual(min(frames), 2)
        self.assertLess(max(frames), 100)

    def test_review_batch_is_deterministic_and_broadcast_only(self):
        rows = [{"frame_id": str(i), "recording_id": "a" if i % 2 else "b", "shot_type": "broadcast_gameplay" if i % 3 else "uncertain"} for i in range(300)]
        ids = _review_ids(rows, 180)
        self.assertEqual(len(ids), 180)
        self.assertEqual(ids, _review_ids(rows, 180))
        self.assertTrue(all(row["shot_type"] == "broadcast_gameplay" for row in rows if row["frame_id"] in ids))

    def test_existing_review_queue_can_be_curated_without_touching_screen_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = [
                {"frame_id": "wide", "review_batch": "m31_representative_180", "shot_type": "broadcast_gameplay", "selection_reason": "wide", "selection_screen": {"green": .3}},
                {"frame_id": "uncertain", "review_batch": "m31_representative_180", "shot_type": "uncertain", "selection_reason": "screen", "selection_screen": {"green": .1}},
            ]
            (root / "m31_large_1000.json").write_text(json.dumps({"frames": frames, "summary": {}}))
            value = set_review_frames_to_broadcast(root)
            result = json.loads((root / "m31_large_1000.json").read_text())
            self.assertEqual(value["changed"], 1)
            self.assertEqual({row["shot_type"] for row in result["frames"]}, {"broadcast_gameplay"})
            self.assertEqual(result["frames"][1]["selection_screen"], {"green": .1})

    def test_calibration_does_not_materialize_pseudo_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            proposal = {"proposal_id": "gemini-pro-full-ball:one", "bbox": [1, 2, 3, 4], "source_pipeline": "Gemini 3.1 Pro full-ball temporal proposal"}
            frames = [{"frame_id": f"id-{i}", "review_batch": "m31_representative_180", "proposals": [{**proposal, "proposal_id": f"gemini-pro-full-ball:{i}"}], "gemini": {"valid": True, "confidence": .95}} for i in range(30)]
            (root / "m31_large_1000.json").write_text(json.dumps({"frames": frames, "summary": {}}))
            revisions = [{"task_id": f"id-{i}", "state": "visible", "bbox": [1, 2, 3, 4], "accepted_proposal": f"gemini-pro-full-ball:{i}"} for i in range(30)]
            (root / "human_revisions.json").write_text(json.dumps(revisions))
            value = report(root)
            self.assertEqual(value["automatic_labels_materialized"], 0)
            self.assertEqual(value["pseudo_labels_eligible"], 30)
            self.assertEqual(value["remaining_review"], 150)
