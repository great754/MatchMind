import unittest

from scripts.train_cv_m29_preliminary import split_rows


def row(recording, frame):
    return {"recording_id":recording,"frame":frame,"temporal_context":[{"frame":frame-2},{"frame":frame-1},{"frame":frame}]}


class M29SplitTests(unittest.TestCase):
    def test_validation_clips_and_temporal_windows_are_disjoint(self):
        train, validation, metadata=split_rows([row("other",8),row("m28_youtube_02_03_02_16",8),row("m28_youtube_04_24_04_43",8)])
        self.assertEqual(len(train),1);self.assertEqual(len(validation),2);self.assertEqual(metadata["shared_temporal_input_frames"],0)

    def test_empty_side_is_rejected(self):
        with self.assertRaises(ValueError): split_rows([row("other",8)])
