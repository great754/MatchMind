import unittest

from scripts.train_cv_m32_expanded import _candidate_rows, load_rows, split_rows


class M32DataTests(unittest.TestCase):
    def test_human_only_export_excludes_uncertain_and_duplicate_source_frames(self):
        rows = load_rows()
        self.assertTrue(rows)
        self.assertTrue(all(row["state"] in {"visible", "not_visible"} for row in rows))
        self.assertTrue(all(not row["gemini_is_label"] for row in rows))
        self.assertNotIn("giroud", {row["recording_id"] for row in rows})
        identifiers = [(row["recording_id"], row["frame"]) for row in rows]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertGreater(len(_candidate_rows()), len(rows))

    def test_clip_partition_has_no_temporal_input_overlap(self):
        train, validation, split = split_rows(load_rows())
        train_inputs = {(row["recording_id"], entry["frame"]) for row in train for entry in row["temporal_context"]}
        validation_inputs = {(row["recording_id"], entry["frame"]) for row in validation for entry in row["temporal_context"]}
        self.assertTrue(train and validation)
        self.assertFalse(train_inputs & validation_inputs)
        self.assertFalse(split["independent_match_evaluation"])
