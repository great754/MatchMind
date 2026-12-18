import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.serving.m34 import create_router
from src.vision.m34 import evaluate, replay


def candidate(x, score, name):
    return {"id": name, "center": [x, 20], "bbox": [x-2, 18, 4, 4], "score": score, "confidence": score}


class M34Tests(unittest.TestCase):
    def test_reacquisition_gate_trace(self):
        rows = [{"candidates": [candidate(20, .6, "first")]}]
        rows += [{"candidates": []} for _ in range(9)]
        rows += [{"candidates": [candidate(80, .5, "weak")]}, {"candidates": [candidate(80, .7, "strong")]}]
        result = replay(rows)
        self.assertEqual(result[10]["state"], "LOST")
        self.assertIn("0.65", result[10]["candidates"][0]["reason"])
        self.assertEqual(result[11]["selected"], "strong")
        self.assertIn("Reacquired", result[11]["candidates"][0]["reason"])

    def test_metrics_and_oracle_require_visible_human_reference(self):
        c = candidate(60, .8, "ball")
        frames = replay([{"candidates": [c]}, {"candidates": []}, {"candidates": [c]}])
        labels = {0: {"state": "visible", "box": c["bbox"]},
                  1: {"state": "visible", "box": c["bbox"]}, 2: {"state": "uncertain"}}
        metrics = evaluate(frames, labels, 3)
        self.assertEqual(metrics["scorable"], 2)
        self.assertEqual(metrics["methods"]["kalman"]["tp"], 1)
        self.assertEqual(metrics["methods"]["kalman"]["recall"], .5)
        self.assertEqual(metrics["correct_inferred_frames"], 1)
        self.assertEqual(metrics["oracle_classes"]["no_correct_candidate"], 1)
        self.assertEqual(metrics["oracle_classes"]["invisible_or_ambiguous"], 1)

    def test_review_save_and_sealed_data_on_disposable_fixture(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sha = "a"*64
            item = {"id": "seq", "start": 10, "count": 2, "partition": "sealed",
                    "source_sha256": sha, "width": 100, "height": 100}
            (root/"manifest.json").write_text(json.dumps({"sequences":[item], "m33_checkpoints":{"model":sha}}))
            (root/"seq/frames").mkdir(parents=True)
            (root/"seq/frames/10.jpg").write_bytes(b"fixture")
            app = FastAPI()
            app.include_router(create_router(lambda: None, root))
            client = TestClient(app)
            base = "/cv/m34/sequences/seq"
            self.assertEqual(client.get(base+"/diagnostics/model").json(), {"sealed": True})
            self.assertIsNone(client.get(base+"/review").json()["suggestions"])
            label = {"state":"visible", "box":[7,8,4,5], "assistance":"manual",
                     "human_verified":True, "source_sha256":sha, "reviewer":"Test reviewer"}
            url = base+"/frames/10/decision"
            self.assertEqual(client.post(url,json={**label,"human_verified":False}).status_code,422)
            self.assertEqual(client.post(url,json={**label,"assistance":"model"}).status_code,422)
            self.assertEqual(client.post(url,json={**label,"box":[99,99,4,5]}).status_code,422)
            first = client.post(url,json=label)
            self.assertEqual(first.status_code,200)
            self.assertEqual(first.json(), client.post(url,json=label).json())
            self.assertEqual(client.get(base+"/review").json()["labels"]["10"]["box"],label["box"])
            self.assertEqual(client.get("/cv/m34/queue").json()["sequences"][0]["reviewed"],1)
