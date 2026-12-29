"""Cache verified M33 footage and run the existing image-space person tracker."""
import argparse
import json
from pathlib import Path

import cv2
from azure.identity import AzureCliCredential
from azure.storage.blob import BlobServiceClient

from scripts.evaluate_m33_azure_clips import OUTPUT, RECEIPT, digest, fetch
from scripts.run_cv_m20 import timestamps
from src.vision.intelligent23.inputs import write
from src.vision.world.detection import MODEL_SHA256, YoloXDetector
from src.vision.world.tracking import ShortTermTracker


def track_people(source, detector, width, height, fps, expected_frames):
    clock = timestamps(source)
    if len(clock) != expected_frames or any(abs(pts - i / fps) > 2e-6 for i, pts in enumerate(clock)):
        raise ValueError("Source presentation timestamps differ from the M33 prediction clock")
    tracker = ShortTermTracker()
    capture = cv2.VideoCapture(str(source))
    rows = []
    try:
        while (decoded := capture.read())[0]:
            _, image = decoded
            if image.shape[:2] != (height, width):
                raise ValueError("Decoded dimensions differ from the Azure receipt")
            tracks = tracker.update(detector.detect(image), len(rows) / fps, (width, height))
            rows.append([
                {"id": int(track.track_id.split("_")[-1]), "box": [round(v, 2) for v in track.bbox]}
                for track in tracks
            ])
    finally:
        capture.release()
    if len(rows) != expected_frames:
        raise ValueError(f"Decoded {len(rows)} frames, expected {expected_frames}")
    return rows


def run(weights):
    receipt = json.loads(RECEIPT.read_text())
    evaluation = json.loads((OUTPUT / "result.json").read_text())
    baseline = {clip["recording_id"]: clip for clip in evaluation["models"]["m30_960_baseline"]["clips"]}
    cv2.setNumThreads(4)
    detector = YoloXDetector(weights)
    with AzureCliCredential() as credential, BlobServiceClient(receipt["account_url"], credential=credential) as service:
        for clip in receipt["clips"]:
            recording = clip["recording_id"]
            directory = OUTPUT / "overlays" / recording
            directory.mkdir(parents=True, exist_ok=True)
            source = directory / "source.mp4"
            checksum = clip["metadata"]["sha256"]
            if not source.is_file() or digest(source) != checksum:
                temporary = directory / "source.partial.mp4"
                fetch(service.get_blob_client(receipt["container"], clip["blob"]), clip["metadata"], temporary)
                temporary.replace(source)
            width, height = clip["width"], clip["height"]
            fps, frames = baseline[recording]["fps"], baseline[recording]["frames"]
            metadata = {
                "recording_id": recording, "source_sha256": checksum, "detector_sha256": MODEL_SHA256,
                "width": width, "height": height, "fps": fps, "frames": frames,
            }
            path = directory / "people.json"
            if path.is_file():
                existing = json.loads(path.read_text())
                if all(existing.get(key) == value for key, value in metadata.items()) and len(existing.get("people", [])) == frames:
                    print(f"{recording}: cached overlay for {frames} frames", flush=True)
                    continue
            rows = track_people(source, detector, width, height, fps, frames)
            write(path, {**metadata, "people": rows})
            print(f"{recording}: {frames} frames, {sum(map(len, rows))} person boxes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path.home() / "Library/Caches/TactiqAI/models/yolox-s.onnx")
    run(parser.parse_args().weights)
