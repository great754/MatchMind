"""Create the local M34 sequence queue from the existing, pinned M33 export."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.evaluate_m33_azure_clips import OUTPUT, RECEIPT, digest, motion
from scripts.train_cv_m29_preliminary import load_rows as load_prior_rows
from scripts.train_cv_m32_expanded import load_rows
from src.vision.intelligent23.inputs import write
from src.vision.m34 import replay

ROOT = Path("outputs/m34/review_v1")
LENGTH = 125
FINE = "m32_m30_finetune"
# Start frames within the imported clips. The two Arsenal passages are kept
# together on the development side as their underlying match is unresolved.
WINDOWS = [
    ("09_20_09_25", 0, "pilot", "Tight attacking play and potential occlusion", None),
    ("07_28_07_40", 60, "development", "Midfield progression and rapid passes", "Cardiff City–Manchester United, 2018-12-22"),
    ("19_20_19_35", 190, "development", "Distant ball, fast panning and a tracker-loss span", None),
    ("16_36_16_46", 80, "sealed", "Wide broadcast attack into the penalty area", "Chelsea–Fulham, 2018-12-02"),
    ("08_40_08_52", 170, "expansion", "Broadcast attack after an earlier close-up", "Manchester City–Nottingham Forest, 2023-09-23"),
    ("09_32_09_39", 45, "expansion", "Wide-angle attack and camera motion", None),
    ("10_31_10_41", 60, "expansion", "Passes and player overlap approaching goal", None),
]


def comparison(rows, translations, sealed):
    frozen = replay(rows)
    for recorded, traced in zip(rows, frozen):
        track = recorded["track"]
        if track["state"] != traced["state"] or (track["state"] != "LOST" and
                not np.allclose(track["center"], traced["center"], rtol=0, atol=1e-7)):
            raise ValueError("Instrumented replay diverges from the saved M33 result")
    variants = {} if sealed else {
        "threshold_0.15": replay(rows, .15),
        "threshold_0.25": replay(rows, .25),
        "camera_translation": replay(rows, translations=translations),
        "reset_after_4_misses": replay(rows, maximum_missing=4),
    }
    return {"frozen": frozen, **variants}


def run():
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        raise ValueError("M34 preparation already exists. Preserve it with its human revisions.")
    receipt = json.loads(RECEIPT.read_text())
    results = json.loads((OUTPUT / "result.json").read_text())
    source_clips = {clip["recording_id"]: clip for clip in receipt["clips"]}
    models = {name: {clip["recording_id"]: clip for clip in item["clips"]}
              for name, item in results["models"].items()}
    training = load_prior_rows()[1] + load_rows()
    historical_hashes = {row["image_sha256"] for row in training}
    historical_recordings = {row["recording_id"] for row in training}
    # Literal identity and exact decoded-pixel comparisons. This cannot rule
    # out alternate edits of the same original match.
    reviewed_pixels = set()
    for path in {entry["path"] for row in training for entry in row["temporal_context"]}:
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Could not audit training context: {path}")
        reviewed_pixels.add(sha256(image.tobytes()).digest())
    cv2.setNumThreads(4)
    sequences = []
    for slot, (suffix, start, partition, focus, match) in enumerate(WINDOWS, 1):
        recording = f"youtube_aQds7_Drif0_{suffix}"
        clip = source_clips[recording]
        source = OUTPUT / "overlays" / recording / "source.mp4"
        checksum = digest(source)
        if checksum != clip["metadata"]["sha256"]:
            raise ValueError(f"Source hash mismatch: {recording}")
        fps = models[FINE][recording]["fps"]
        output = ROOT / f"sequence-{slot}"
        frames = output / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(source))
        frame_number = 0
        translations, matches = [], []
        previous = None
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if image.shape[:2] != (clip["height"], clip["width"]):
                    raise ValueError("Unexpected source dimensions")
                if previous is not None:
                    translations.append(motion(previous, image))
                previous = image
                if start <= frame_number < start + LENGTH:
                    path = frames / f"{frame_number}.jpg"
                    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 97]):
                        raise ValueError(f"Frame export failed: {path}")
                    if digest(path) in historical_hashes or sha256(image.tobytes()).digest() in reviewed_pixels:
                        matches.append(frame_number)
                frame_number += 1
        finally:
            capture.release()
        if frame_number != models[FINE][recording]["frames"] or start + LENGTH > frame_number:
            raise ValueError("M34 frame clock differs from M33")
        metadata = {
            "id": output.name, "recording": recording, "start": start, "count": LENGTH,
            "partition": partition, "focus": focus, "match": match, "source_sha256": checksum,
            "width": clip["width"], "height": clip["height"], "fps": fps,
            "source_range": [clip["start_seconds"], clip["end_seconds"]],
            "exact_overlap_frames": matches, "recording_overlap": recording in historical_recordings,
            "independence": "diagnostic; historical match identity coverage is incomplete",
        }
        for name, model in models.items():
            runs = comparison(model[recording]["frames_data"], translations, partition == "sealed")
            if "camera_translation" in runs:
                for index, frame in enumerate(runs["frozen"]):
                    frame["camera_translation_proxy"] = list(translations[index - 1]) if index else [0., 0.]
            write(output / f"{name}.json", {key: rows[start:start + LENGTH] for key, rows in runs.items()})
        sequences.append(metadata)
        print(f"{output.name} {suffix}: {LENGTH} frames ({partition}), exact matches: {len(matches)}", flush=True)
    write(manifest, {
        "sequences": sequences, "source_video_id": receipt["source_video_id"],
        "m33_result_sha256": digest(OUTPUT / "result.json"),
        "m33_checkpoints": {name: item["checkpoint_sha256"] for name, item in results["models"].items()},
        "training_contexts_compared": len(reviewed_pixels), "tolerance_diagonal_fraction": .01,
    })


if __name__ == "__main__":
    run()
