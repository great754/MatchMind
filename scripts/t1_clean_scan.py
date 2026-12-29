"""Extract compact fluorescent-ball proposals from verified, overlay-free footage."""

import json
from pathlib import Path

import cv2

from scripts.prepare_t1 import digest
from scripts.prepare_t1_library import atomic
from scripts.run_full_cv import CLIP, SOURCE, fetch

ROOT = Path("outputs/t1/clean")


def source():
    path = ROOT / "source.mp4"
    ROOT.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import BlobServiceClient

        with (
            DefaultAzureCredential() as credential,
            BlobServiceClient(SOURCE["account_url"], credential=credential) as service,
        ):
            temp = path.with_suffix(".partial")
            fetch(
                service.get_blob_client(SOURCE["container"], CLIP["blob"]), CLIP, temp
            )
            temp.replace(path)
    if digest(path) != CLIP["sha256"]:
        raise ValueError("Clean source differs from the Azure receipt")
    return path


def peaks(image):
    """Keep measured color components, including distractors for temporal rejection."""
    height, width = image.shape[:2]
    unit = width / 1280
    mask = cv2.inRange(image, (0, 144, 128), (137, 255, 255))
    candidates = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 2 * unit or max(w, h) > 24 * unit or w > 3 * h or h > 2 * w:
            continue
        if x < w or y < h or x + 2 * w >= width or y + 2 * h >= height:
            continue
        crop = image[y : y + h, x : x + w]
        b, g, r = cv2.mean(crop, mask[y : y + h, x : x + w])[:3]
        if min(g, r) - b < 65 or abs(r - g) > 85 or max(r, g) < 160:
            continue
        outer = image[y - h : y + 2 * h, x - w : x + 2 * w]
        contrast = min(g, r) - min(cv2.mean(outer)[1:3])
        if contrast < 22:
            continue
        candidates.append(
            [
                x,
                y,
                w,
                h,
                round(contrast),
                round(min(g, r) - b),
                round(cv2.contourArea(contour), 1),
            ]
        )
    return candidates


def main():
    cv2.setNumThreads(2)
    path = source()
    video = cv2.VideoCapture(str(path))
    parent = Path("outputs/t1/library") / CLIP["recording_id"]
    excluded = set(
        json.loads((parent / "ready.json").read_text())["summary"]["filtered_frames"]
    )
    try:
        for start in range(0, CLIP["frames"], 5000):
            output = ROOT / f"peaks-{start}.json"
            end = min(start + 5000, CLIP["frames"])
            if output.exists():
                video.set(cv2.CAP_PROP_POS_FRAMES, end)
                continue
            data = {}
            for i in range(start, end):
                if not video.grab():
                    raise ValueError("Truncated clean match")
                if i not in excluded:
                    data[i] = peaks(video.retrieve()[1])
            atomic(output, {"source": CLIP["sha256"], "frames": data})
            print(start, len(data), sum(map(len, data.values())), flush=True)
    finally:
        video.release()


if __name__ == "__main__":
    main()
