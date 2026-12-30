import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.publish_t1_library import wide_frames
from scripts.verify_t1_library import ball_report
from src.artifacts.store import AzureBlobArtifactStore
from src.serving.cv_sidecars import resolve_evidence
from src.serving.t1 import create_router
from src.vision.t1_temporal import _moving_runs, _separated_run


class AskTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        folder = self.root / "sample"
        folder.mkdir()
        item = {
            "id": "sample",
            "group": "Originals",
            "fps": 25,
            "frames": 10,
            "sha256": "source",
        }
        (self.root / "index.json").write_text(json.dumps([item]))
        for name in ("video.mp4", "tracking.mp4", "poster.jpg"):
            (folder / name).write_bytes(b"video")
        stats = {
            "frames": 10,
            "fps": 25,
            "observed": 8,
            "gameplay": 10,
            "roster": {"51": 2, "80": 19},
            "spells": [[0, 2, 51], [6, 7, 80]],
            "clip_stats": {
                "events": [
                    {
                        "kind": "intercepted",
                        "team": "Team A",
                        "player_id": 51,
                        "receiver_id": 80,
                        "start": 2,
                        "end": 6,
                    },
                    {
                        "kind": "shot",
                        "team": "Team B",
                        "player_id": 80,
                        "receiver_id": None,
                        "start": 7,
                        "end": 9,
                        "goal_candidate": True,
                    },
                ]
            },
        }
        data = {"source_sha256": "source", "summary": stats}
        (folder / "ready.json").write_text(json.dumps(data))
        data["frames"] = [
            {"frame": i, "players": [{"id": 51}, {"id": 80}]} for i in range(10)
        ]
        data["frames"][6]["on_ball"] = {"player_id": 80, "basis": "control"}
        (folder / "tracks.json").write_text(json.dumps(data))
        app = FastAPI()
        app.include_router(create_router(lambda: None, self.root))
        self.client = TestClient(app)

    def ask(self, q, player=None, **kw):
        body = {
            "question": q,
            "player_id": player,
            "source_sha256": "source",
            "frame": 6,
        }
        return self.client.post("/cv/t1/sample/assistant", json={**body, **kw})

    def test_actor_and_recipient_are_distinct(self):
        a = self.ask("Show my player's stats", 51).json()
        self.assertIn("Player #2", a["text"])
        self.assertIn("0 of 1", a["text"])
        self.assertIn("0 interceptions", a["text"])
        self.assertIn("0.12s", a["text"])
        b = self.ask("Show stats", 80).json()
        self.assertIn("1 interception", b["text"])
        self.assertIn("1 possible goal", b["text"])
        self.assertIn("Player #19", self.ask("Who has the ball?").json()["text"])
        self.assertEqual(len(self.ask("Show all goals", 80).json()["moments"]), 1)
        self.assertFalse(self.ask("Show all goals", 51).json()["moments"])
        self.assertIn("official score", self.ask("What's the score?").json()["text"])
        self.assertFalse(self.ask("Show tackles", 80).json()["moments"])

    def test_no_internal_number_fallback_or_shared_stats(self):
        path = self.root / "sample" / "ready.json"
        data = json.loads(path.read_text())
        tracks = path.with_name("tracks.json")
        timeline = json.loads(tracks.read_text())
        timeline["summary"] = data["summary"]
        for f in timeline["frames"]:
            f["players"] = [{"id": 51 if f["frame"] < 5 else 80}]
        data["summary"]["roster"] = {"51": 2, "80": 2}
        tracks.write_text(json.dumps(timeline))
        path.write_text(json.dumps(data))
        self.assertIn("0 interceptions", self.ask("Show stats", 51).json()["text"])
        self.assertIn("1 interception", self.ask("Show stats", 80).json()["text"])
        del data["summary"]["roster"]
        tracks.write_text(json.dumps(timeline))
        path.write_text(json.dumps(data))
        reply = self.ask("Show stats", 51).json()["text"]
        self.assertIn("Unnumbered player", reply)
        self.assertNotIn("#51", reply)

    def test_filters_and_source_validation(self):
        self.assertEqual(self.ask("Stats", 2).status_code, 409)
        self.assertEqual(self.ask("Stats", frame=10).status_code, 409)
        self.assertEqual(self.ask("Stats", source_sha256="other").status_code, 409)
        self.assertEqual(self.ask(" ").status_code, 422)
        self.assertEqual(self.ask("Passes", events=[]).status_code, 422)
        self.assertFalse(self.ask("Show Team A goals").json()["moments"])
        self.assertEqual(
            self.ask("Show Team B interceptions").json()["moments"][0]["end"], 6
        )
        self.assertFalse(self.ask("Show player #2 passes", 80).json()["moments"])

    def test_unverified_migration_is_not_served(self):
        path = "world_model/cv_passes_v1/sample/"
        registry = {"sample": "outputs/" + path}
        client = MagicMock()
        client.download_blob.return_value.readall.return_value = b"test"
        store = AzureBlobArtifactStore(client, [], self.root / "cache")
        files = [
            {
                "blob_path": path + name,
                "bytes": 4,
                "verified": True,
                "sha256": hashlib.sha256(b"test").hexdigest(),
            }
            for name in ("manifest.json", "events.json", "evidence_frames.jsonl")
        ]
        migration = self.root / "migration.json"
        for good in (True, False):
            if not good:
                files[0]["sha256"] = "bad"
            migration.write_text(
                json.dumps(
                    {"schema_version": "world-model-azure-migration-v1", "files": files}
                )
            )
            self.assertEqual(
                "sample" in resolve_evidence(store, registry, migration), good
            )


class LongGapTests(unittest.TestCase):
    def test_report_separates_rejected_peaks_from_missing_evidence(self):
        hit = {"center": [100, 50]}
        row = {"eligible": True, "ball": None, "reference": {"box": [95, 45, 10, 10]}}
        counts, misses = ball_report(
            [
                {**row, "frame": 0, "ball_recovery": hit},
                {**row, "frame": 1, "contact_ball": None, "wide": [hit]},
                {**row, "frame": 2, "ball_estimate": hit},
                {**row, "frame": 3, "reference": {"box": None}, "ball": hit},
                {**row, "frame": 4, "eligible": False},
            ],
            {"width": 640, "height": 360},
        )
        self.assertEqual(misses, [(1, "selection"), (2, "no_candidate")])
        self.assertEqual(counts["matched"], 1)
        self.assertEqual(counts["visible"], 3)
        self.assertEqual(counts["reviewed_detections"], 2)
        self.assertEqual(counts["estimates"], 1)

    def test_windows_and_motion(self):
        frames = [{"eligible": True, "ball": None} for _ in range(21)]
        frames[7]["cut"] = True
        self.assertEqual(wide_frames(frames, 25), list(range(9, 21)))
        frames[15]["eligible"] = False
        self.assertEqual(wide_frames(frames, 25), [])
        offsets = np.array([[3 * i, 0] for i in range(12)])
        for speed in (0, 6):
            layers = [
                [
                    {
                        "center": [50 + i * (3 + speed), 50],
                        "compact": True,
                        "score": 0.45,
                        "corroborated": True,
                    }
                ]
                for i in range(12)
            ]
            self.assertEqual(
                len(list(_moving_runs(layers, offsets, 10))), 12 if speed else 0
            )
            self.assertFalse(list(_moving_runs(layers[:3], offsets[:3], 10)))

    def test_shoe_and_advertising_are_not_new_tracks(self):
        frames = [
            {"players": [{"foot": [100, 200], "box": [80, 100, 40, 100]}]}
            for _ in range(8)
        ]
        for x, accepted in ((104, False), (162, True), (500, False)):
            run = [
                (
                    i,
                    {
                        "center": [x, 197],
                        "bbox": [x - 5, 192, 10, 10],
                        "corroborated": True,
                    },
                )
                for i in range(8)
            ]
            self.assertEqual(_separated_run(run, frames), accepted)
