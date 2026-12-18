"""Run the two frozen detectors on the pinned Azure test_match source."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from scripts.evaluate_m33_azure_clips import (
    MODELS,
    SIZE,
    digest,
    fetch,
    json_value,
    motion,
)
from scripts.train_cv_m30_highres import decode, letterbox
from src.vision.temporal26.model import build_model
from src.vision.temporal26.sampling import temporal_stack
from src.vision.world.detection import MODEL_SHA256, YoloXDetector

ROOT = Path("outputs/t1")
SOURCE = json.loads(Path("configs/training/cv_m25_sources.json").read_text())
CLIP = SOURCE["sources"]["test_match"]
CHECKPOINT = MODELS["m32_m30_finetune"]
BALL_HASH = "144ddbd03f05b1478934f346aad261b4bf03705c0e8b6d6f8e277600dac88096"
WEIGHTS = Path.home() / "Library/Caches/TactiqAI/models/yolox-s.onnx"


def source_file(directory):
    path = ROOT / "source.mp4"
    if not path.exists():
        from azure.identity import AzureCliCredential
        from azure.storage.blob import BlobServiceClient

        path = Path(directory) / "source.mp4"
        with (
            AzureCliCredential() as credential,
            BlobServiceClient(SOURCE["account_url"], credential) as service,
        ):
            fetch(
                service.get_blob_client(SOURCE["container"], CLIP["blob"]), CLIP, path
            )
    if digest(path) != CLIP["sha256"]:
        raise ValueError("Unexpected test_match video hash")
    return path


def gameplay(grass, heights, height):
    return (
        grass >= 0.50
        and len(heights) >= 3
        and np.median(heights) <= 0.18 * height
        and max(heights) <= 0.32 * height
    )


def inspect_frame(frame, yolo):
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    pitch = cv2.inRange(hsv, (26, 40, 30), (90, 255, 255))
    grass = cv2.countNonZero(pitch) / pitch.size
    people = []
    if grass >= 0.50:
        for person in yolo.detect(frame):
            x, y, w, h = person.bbox
            # Check the region around the feet, including the pitch either side.
            near = pitch[
                int(y + 0.86 * h) : min(height, int(y + 1.14 * h)),
                max(0, int(x - w)) : min(width, int(x + 2 * w)),
            ]
            if (
                h < 0.04 * height
                or not near.size
                or cv2.countNonZero(near) < 0.22 * near.size
            ):
                continue
            torso = hsv[
                int(y + 0.19 * h) : int(y + 0.46 * h),
                int(x + 0.23 * w) : int(x + 0.77 * w),
            ]
            if torso.size:
                histogram = cv2.calcHist(
                    [torso], [0, 1, 2], None, [36, 8, 8], [0, 180, 0, 256, 0, 256]
                )
                bins = np.argwhere(histogram)
                people.append(
                    {
                        "box": person.bbox,
                        "score": person.detection_confidence,
                        "shirt": [
                            [
                                int(a * 5 + 2),
                                int(b * 32 + 16),
                                int(c * 32 + 16),
                                int(histogram[a, b, c]),
                            ]
                            for a, b, c in bins
                        ],
                    }
                )
    keep = gameplay(grass, [p["box"][3] for p in people], height)
    return {"grass": grass, "eligible": bool(keep), "people": people if keep else []}


def infer(path):
    import torch

    if digest(CHECKPOINT) != BALL_HASH:
        raise ValueError("Unexpected M32 weights")
    torch.set_num_threads(4)
    cv2.setNumThreads(3)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = build_model()
    model.load_state_dict(
        torch.load(CHECKPOINT, weights_only=True, map_location="cpu")["model"]
    )
    model.eval().to(device)
    yolo = YoloXDetector(WEIGHTS)
    capture = cv2.VideoCapture(str(path))
    previous, history, rows = None, [], []
    try:
        if abs(capture.get(cv2.CAP_PROP_FPS) - CLIP["fps"]) > 0.001:
            raise ValueError("Unexpected FPS")
        while (read := capture.read())[0]:
            frame = read[1]
            h, w = frame.shape[:2]
            if (w, h) != (CLIP["width"], CLIP["height"]):
                raise ValueError("Unexpected image size")
            row = inspect_frame(frame, yolo)
            row.update(frame=len(rows), pan=(0.0, 0.0), candidates=[])
            if row["eligible"]:
                if previous is not None:
                    row["pan"] = motion(previous, frame)
                canvas, mapping = letterbox(frame, *SIZE)
                history = (history[-2:] if history else [canvas, canvas]) + [canvas]
                with torch.inference_mode():
                    prediction = model(
                        torch.from_numpy(temporal_stack(history))[None].to(device)
                    )
                    values = decode(prediction, SIZE, mapping, top_k=5, threshold=0.05)
                row["candidates"] = [
                    c
                    for c in values
                    if 0 <= c["center"][0] < w and 0 <= c["center"][1] < h
                ]
                previous = frame
            else:
                previous, history = None, []
            rows.append(row)
            if len(rows) % 50 == 0:
                print(
                    f"{device} {len(rows)} frames, {sum(r['eligible'] for r in rows)} gameplay",
                    flush=True,
                )
    finally:
        capture.release()
    if len(rows) != CLIP["frames"]:
        raise ValueError("Incomplete source")
    result = json_value(
        dict(
            source=CLIP,
            ball_sha256=BALL_HASH,
            person_sha256=MODEL_SHA256,
            device=device,
            frames=rows,
        )
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    temp = ROOT / "detections.partial"
    temp.write_text(json.dumps(result, allow_nan=False))
    temp.replace(ROOT / "detections.json")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        infer(source_file(directory))
