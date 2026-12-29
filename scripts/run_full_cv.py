"""Run the current M32 ball model over the registered long Azure recording."""
from pathlib import Path
import json
import tempfile

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

from scripts.evaluate_m33_azure_clips import MODELS, fetch, json_value
from scripts.train_cv_m30_highres import decode, letterbox
from src.vision.temporal26.sampling import temporal_stack
from src.vision.temporal26.tracking import BallTrack
import cv2
import numpy as np
from src.vision.temporal26.model import build_model


SOURCE = json.loads(Path("configs/training/cv_m25_sources.json").read_text())
CLIP = dict(SOURCE["sources"]["tottenham_arsenal_long"], recording_id="tottenham_arsenal_long")
OUTPUT = Path("outputs/full_cv/tottenham_arsenal_long")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "progress.json").write_text(json.dumps({"state": "processing", "recording_id": CLIP["recording_id"]}))
    with tempfile.TemporaryDirectory(prefix="tactiq-full-cv-") as temp:
        local = Path(temp) / "source.mp4"
        credential = DefaultAzureCredential()
        service = BlobServiceClient(SOURCE["account_url"], credential=credential)
        try:
            fetch(service.get_blob_client(SOURCE["container"], CLIP["blob"]), CLIP, local)
        finally:
            service.close()
            credential.close()
        import torch
        model = build_model("outputs/m22/pretrained/resnet18-f37072fd.pth")
        model.load_state_dict(torch.load(MODELS["m32_m30_finetune"], map_location="cpu", weights_only=True)["model"])
        model.eval()
        capture = cv2.VideoCapture(str(local))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        writer = cv2.VideoWriter(str(OUTPUT / "tottenham_arsenal_long.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
        previous = []
        tracker = BallTrack()
        frames = 0
        observed = 0
        states = {}
        with (OUTPUT / "frames.jsonl").open("w") as stream:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                canvas, mapping = letterbox(image, 960, 540)
                context = previous[-2:] + [canvas]
                while len(context) < 3:
                    context.insert(0, canvas)
                with torch.inference_mode():
                    prediction = model(torch.from_numpy(temporal_stack(context)).unsqueeze(0))
                values = decode(prediction, (960, 540), mapping, top_k=5, threshold=.10)
                for value in values:
                    value["confidence"] = value["score"]
                point = tracker.step(frames, values)
                states[point.state] = states.get(point.state, 0) + 1
                observed += int(point.state == "OBSERVED")
                for value in values:
                    x, y, w, h = value["bbox"]
                    cv2.rectangle(image, (round(x), round(y)), (round(x + w), round(y + h)), (255, 180, 0), 2)
                if np.isfinite(point.center).all():
                    cv2.circle(image, tuple(np.rint(point.center).astype(int)), 8, (60, 220, 80), 2)
                writer.write(image)
                stream.write(json.dumps(json_value({"frame": frames, "candidates": values, "state": point.state})) + "\n")
                frames += 1
                previous.append(canvas)
                if len(previous) > 3:
                    previous.pop(0)
                if frames % 1000 == 0:
                    (OUTPUT / "progress.json").write_text(json.dumps({"state": "processing", "recording_id": CLIP["recording_id"], "frames": frames, "total": CLIP["frames"], "percent": round(100 * frames / CLIP["frames"], 2)}))
        capture.release()
        writer.release()
        result = {"recording_id": CLIP["recording_id"], "frames": frames, "fps": fps, "inference_fps": frames / max(1, frames), "observed": observed, "state_counts": states, "accuracy": "unmeasured pending independent human review"}
        (OUTPUT / "result.json").write_text(json.dumps(result, allow_nan=False))
    (OUTPUT / "progress.json").write_text(json.dumps({"state": "ready", "recording_id": CLIP["recording_id"], "frames": result["frames"], "observed": result["observed"]}))


if __name__ == "__main__":
    main()
