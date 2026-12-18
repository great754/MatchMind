import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from scripts.publish_t1_library import diagnostics
from scripts.run_t1 import analyze
from scripts.prepare_t1 import BALL_HASH, MODEL_SHA256
from src.serving.t1 import create_router
from src.vision.t1 import shirt_votes, classify


class T1LibraryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.item = dict(
            id="match",
            group="Originals",
            width=640,
            height=360,
            fps=25,
            frames=3,
            sha256="abc",
        )
        self.folder = self.root / "match"
        self.folder.mkdir()
        (self.root / "index.json").write_text(
            json.dumps([self.item, dict(self.item, id="pending")])
        )
        self.summary = dict(gameplay=2, observed=1, frames=3, fps=25)
        (self.folder / "ready.json").write_text(
            json.dumps(dict(source_sha256="abc", summary=self.summary))
        )
        for name in ("tracking.mp4", "video.mp4", "poster.jpg", "tracks.json"):
            (self.folder / name).write_bytes(b"sample")

        def authorize(authorization: str | None = Header(default=None)):
            if authorization != "Bearer authorized":
                raise HTTPException(401)

        app = FastAPI()
        app.include_router(create_router(authorize, self.root))
        self.client = TestClient(app, headers={"Authorization": "Bearer authorized"})

    def test_allowlisted_authorized_media_and_range(self):
        self.assertEqual(
            self.client.get(
                "/cv/t1/catalog", headers={"Authorization": "no"}
            ).status_code,
            401,
        )
        self.assertEqual(
            self.client.get(
                "/cv/t1/match/video.mp4", headers={"Authorization": "no"}
            ).status_code,
            401,
        )
        response = self.client.get(
            "/cv/t1/match/tracking.mp4", headers={"Range": "bytes=0-2"}
        )
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.content, b"sam")
        self.assertIn("match-T1.mp4", response.headers["content-disposition"])
        self.assertEqual(self.client.get("/cv/t1/no/video.mp4").status_code, 404)
        self.assertEqual(
            self.client.get("/cv/t1/match/detections.json").status_code, 422
        )

    def test_partial_batch(self):
        clips = self.client.get("/cv/t1/catalog").json()["clips"]
        self.assertEqual([c["status"] for c in clips], ["ready", "pending"])
        self.assertEqual(self.client.get("/cv/t1/pending/tracks.json").status_code, 503)
        (self.folder / "ready.json").write_text(
            json.dumps(dict(source_sha256="wrong", summary=self.summary))
        )
        self.assertEqual(self.client.get("/cv/t1/match/tracks.json").status_code, 503)
        self.assertEqual(
            self.client.get("/cv/t1/catalog").json()["clips"][0]["status"], "error"
        )

    def test_no_eligible_gameplay(self):
        rows = [
            dict(
                frame=i, eligible=False, grass=0.3, pan=(0, 0), people=[], candidates=[]
            )
            for i in range(3)
        ]
        data = dict(
            source=self.item,
            frames=rows,
            ball_sha256=BALL_HASH,
            person_sha256=MODEL_SHA256,
        )
        result = analyze(data, "colors", self.item)
        self.assertIsNone(result["summary"]["coverage"])
        self.assertEqual(result["summary"]["filtered_frames"], [0, 1, 2])
        with self.assertRaises(ValueError):
            analyze(data, "colors", dict(self.item, sha256="different"))

    def test_gaps_exclude_filtered_frames_and_spells_reset(self):
        frames = [
            dict(frame=i, players=[], eligible=i != 2, owner=owner, ball=None)
            for i, owner in enumerate([None, None, None, 1, 1, 3, None])
        ]
        for f in frames[3:6]:
            f["ball"] = {"center": [100, 100]}
        result = dict(summary={}, frames=frames)
        diagnostics(result, [], "training", self.item)
        self.assertEqual(result["summary"]["gaps"], [[0, 1], [6, 6]])
        self.assertEqual(result["summary"]["spells"], [[3, 4, 1], [5, 5, 3]])

    def test_other_matches_have_neutral_color_labels(self):
        for hsv, label in [
            ([115, 180, 230], "Blue"),
            ([0, 16, 208], "White"),
            ([90, 180, 240], "Cyan"),
        ]:
            self.assertEqual(classify([shirt_votes([[*hsv, 8]], "colors")]), label)

    def test_sparse_reference_isolation(self):
        clip = dict(width=640, height=360, sha256="xyz")
        frames = [
            dict(
                frame=i,
                players=[],
                eligible=i != 2,
                owner=None,
                ball={"center": [20.0, 20.0]} if i in (0, 1) else None,
            )
            for i in range(4)
        ]
        result = dict(summary={}, frames=frames)
        row = dict(
            width=640,
            height=360,
            video_sha256="xyz",
            state="visible",
            bbox=[16, 16, 8, 8],
        )
        refs = [
            dict(row, frame=0),
            dict(row, frame=1, state="not_visible", bbox=None),
            dict(row, frame=2),
            dict(row, frame=3),
        ]
        diagnostics(result, refs, "training", clip)
        self.assertEqual(
            result["summary"]["references"],
            dict(split="training", eligible=3, visible=2, correct=1, observed=2),
        )
        self.assertTrue(frames[0]["reference"]["matched"])
        self.assertNotIn("reference", frames[2])
        self.assertIsNone(frames[3]["ball"])
        with self.assertRaises(ValueError):
            diagnostics(
                result, [dict(row, frame=0, video_sha256="other")], "training", clip
            )
        with self.assertRaises(ValueError):
            diagnostics(
                result, [dict(row, frame=0, state="uncertain")], "training", clip
            )
