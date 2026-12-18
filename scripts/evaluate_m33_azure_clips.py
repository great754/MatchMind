"""Inference-only M33 evaluation over the seven receipt-pinned Azure clips."""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from azure.core import MatchConditions
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

from scripts.train_cv_m30_highres import decode, letterbox
from src.vision.intelligent23.inputs import write
from src.vision.temporal26.linking import link_candidates
from src.vision.temporal26.sampling import temporal_stack
from src.vision.temporal26.tracking import BallTrack
from src.vision.temporal26.model import build_model


RECEIPT = Path("outputs/youtube/aQds7_Drif0_clip_upload.json")
OUTPUT = Path("outputs/m33/azure_aqds7_drif0_v3")
SIZE = (960, 540)
THRESHOLDS = (.10, .15, .25)
MODELS = {
    "m30_960_baseline": Path("outputs/m30/full_960_v1/best.pt"),
    "m32_imagenet": Path("outputs/m32/full_960_imagenet_v1/best.pt"),
    "m32_m30_finetune": Path("outputs/m32/full_960_m30_finetune_v1/best.pt"),
}


def json_value(value):
    """Remove NumPy scalar types before durable evaluation serialization."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fetch(blob, expected: dict, target: Path) -> None:
    props = blob.get_blob_properties()
    if props.etag != expected["etag"] or props.size != expected["bytes"]:
        raise ValueError("Azure clip metadata differs from upload receipt")
    hasher = hashlib.sha256()
    with target.open("wb") as stream:
        for chunk in blob.download_blob(etag=props.etag, match_condition=MatchConditions.IfNotModified).chunks():
            stream.write(chunk); hasher.update(chunk)
    if hasher.hexdigest() != expected["sha256"]:
        raise ValueError("Azure clip hash differs from upload receipt")


def motion(previous: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    a = cv2.cvtColor(cv2.resize(previous, (320, 180)), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(current, (320, 180)), cv2.COLOR_BGR2GRAY)
    points = cv2.goodFeaturesToTrack(a, 100, .01, 7)
    if points is None:
        return (0., 0.)
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    if nxt is None or status is None:
        return (0., 0.)
    good = status.ravel().astype(bool)
    if not np.any(good):
        return (0., 0.)
    delta = np.median(nxt[good] - points[good], axis=0).ravel()
    return (float(delta[0] * previous.shape[1] / 320), float(delta[1] * previous.shape[0] / 180))


def fit(image: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    height, width = image.shape[:2]; scale = min(960 / width, 540 / height)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)))
    canvas = np.zeros((540, 960, 3), dtype=np.uint8)
    top, left = (540 - resized.shape[0]) // 2, (960 - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas, scale, left, top


def render(frames, candidates, track, path: Path, fps: float) -> dict:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 540))
    for frame, values, point in zip(frames, candidates, track):
        canvas, scale, left, top = fit(frame)
        for value in values:
            x, y, width, height = value["bbox"]
            cv2.rectangle(canvas, (round(left + x * scale), round(top + y * scale)),
                          (round(left + (x + width) * scale), round(top + (y + height) * scale)), (255, 180, 0), 1)
        if np.isfinite(point.center).all():
            color = {"OBSERVED": (48, 210, 96), "PREDICTED": (20, 180, 255), "INTERPOLATED": (240, 150, 30), "LOST": (80, 80, 220)}[point.state]
            cv2.circle(canvas, (round(left + point.center[0] * scale), round(top + point.center[1] * scale)), 7, color, 2)
            cv2.putText(canvas, point.state, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, .8, color, 2)
        writer.write(canvas)
    writer.release()
    if not path.exists() or not path.stat().st_size:
        raise ValueError("M33 annotated video was not written")
    return {"path": str(path), "bytes": path.stat().st_size, "candidate_color": "blue", "track_states": "green/orange/red"}


def evaluate_clip(model, device: str, clip: dict, local: Path, output: Path) -> dict:
    capture = cv2.VideoCapture(str(local)); fps = float(capture.get(cv2.CAP_PROP_FPS)); frames = []; stacks = []; raw = []
    started = time.perf_counter()
    import torch
    while True:
        ok, image = capture.read()
        if not ok:
            break
        canvas, mapping = letterbox(image, *SIZE)
        context = stacks[-2:] + [canvas]
        while len(context) < 3:
            context.insert(0, canvas)
        with torch.inference_mode():
            output_model = model(torch.from_numpy(temporal_stack(context)).unsqueeze(0).to(device))
        candidates = json_value(decode(output_model, SIZE, mapping, top_k=5, threshold=min(THRESHOLDS)))
        # M26's decoder calls the neural value ``score``; the existing Kalman
        # association contract calls the same value ``confidence``. Carry both
        # fields so a strong observed candidate can reacquire a lost track.
        for rank, candidate in enumerate(candidates):
            candidate["confidence"] = candidate["score"]
            candidate["id"] = f"frame-{len(frames)}-rank-{rank}"
        raw.append(candidates)
        frames.append(image); stacks.append(canvas)
    capture.release()
    translations = [motion(left, right) for left, right in zip(frames, frames[1:])]
    linked = link_candidates(raw, translations=translations)
    tracker = BallTrack(); causal = [tracker.step(index, values, camera_translation=(0., 0.)) for index, values in enumerate(raw)]
    reconstructed = tracker.interpolate_short_gaps()
    coverage = {str(threshold): sum(any(item["score"] >= threshold for item in row) for row in raw) / len(raw) if raw else 0. for threshold in THRESHOLDS}
    state_counts = Counter(point.state for point in reconstructed)
    lost = 0; longest_lost = 0
    for point in reconstructed:
        lost = lost + 1 if point.state == "LOST" else 0; longest_lost = max(longest_lost, lost)
    payload = {
        "recording_id": clip["recording_id"], "frames": len(frames), "fps": fps,
        "seconds": time.perf_counter() - started, "inference_fps": len(frames) / max(time.perf_counter() - started, .001),
        "candidate_coverage_by_threshold": coverage, "top5_candidate_frames": sum(bool(row) for row in raw),
        "linked_candidate_frames": sum(item is not None for item in linked), "track_state_counts": dict(state_counts),
        "longest_lost_frames": longest_lost, "continuous_ground_truth": False,
        "accuracy": "unmeasured pending independent human review",
        "frames_data": [{"frame": index, "candidates": values, "linked": linked[index], "track": {"state": point.state, "center": json_value(list(point.center)) if np.isfinite(point.center).all() else None, "confidence": json_value(point.confidence)}} for index, (values, point) in enumerate(zip(raw, reconstructed))],
    }
    payload["video"] = render(frames, raw, reconstructed, output / f"{clip['recording_id']}.mp4", fps)
    return payload


def run(output: Path = OUTPUT) -> dict:
    import torch
    if output.exists():
        raise ValueError("M33 output is immutable; choose a fresh output path")
    receipt = json.loads(RECEIPT.read_text())
    if len(receipt.get("clips", [])) != 7:
        raise ValueError("M33 expects the seven verified uploaded clips")
    if any(not path.exists() for path in MODELS.values()):
        raise ValueError("A required frozen checkpoint is missing")
    output.mkdir(parents=True); device = "mps" if torch.backends.mps.is_available() else "cpu"
    credential = DefaultAzureCredential(); service = BlobServiceClient(receipt["account_url"], credential=credential)
    result = {"schema_version": "cv-m33-independent-video-evaluation-v1", "receipt": str(RECEIPT), "container": receipt["container"], "device": device,
              "models": {}, "policy": {"training": False, "gemini": False, "azure_writes": False, "ground_truth": "human review required"}}
    try:
        with tempfile.TemporaryDirectory(prefix="tactiq-m33-") as temporary:
            temporary = Path(temporary)
            for name, checkpoint in MODELS.items():
                model = build_model("outputs/m22/pretrained/resnet18-f37072fd.pth").to(device)
                model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model"]); model.eval()
                model_output = output / name; model_output.mkdir()
                items = []
                for clip in receipt["clips"]:
                    local = temporary / f"{clip['recording_id']}.mp4"
                    fetch(service.get_blob_client(receipt["container"], clip["blob"]), clip["metadata"], local)
                    items.append(evaluate_clip(model, device, clip, local, model_output))
                result["models"][name] = {"checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint), "clips": items}
                write(model_output / "result.json", result["models"][name])
    finally:
        service.close(); credential.close()
    write(output / "result.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
