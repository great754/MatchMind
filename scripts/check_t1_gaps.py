"""Mask contiguous detector fixes and measure recovery against the hidden centres.

This tests agreement with a detector on easy visible runs. These are not labels.
"""

import gzip
import itertools
import json
from math import dist
from statistics import median

import cv2
import numpy as np

from scripts.t1_rebuild_match import BASE, CLIP, components, source
from src.vision.t1_fusion import recover_motion, search_pixels
from src.vision.t1_temporal import _break


def check():
    video = cv2.VideoCapture(str(source()))
    old = BASE.parent / "fusion"
    index = json.loads((old / "index.json").read_text())
    if index["source_sha256"] != CLIP["sha256"]:
        raise ValueError("Wrong detection source")
    fps, width = CLIP["fps"], CLIP["width"]
    results = {"components": [], "combined": []}
    gaps = hidden = 0
    try:
        for start, _ in index["pages"]:
            with gzip.open(old / f"{start}.gz") as f:
                rows = json.load(f)["frames"]
            # At most one non-overlapping window of each duration per page.
            cursor = 0
            for length in (5, 10, 20):
                size = length + 12
                for i in range(cursor, len(rows) - size + 1):
                    section = rows[i : i + size]
                    if not all(
                        r["ball"] and r["ball"].get("chroma_match") for r in section
                    ):
                        continue
                    if any(_break(a, b, width) for a, b in itertools.pairwise(section)):
                        continue
                    cursor = i + size
                    break
                else:
                    continue
                selected = [
                    f["ball"] if j < 6 or j >= 6 + length else None
                    for j, f in enumerate(section)
                ]
                pan = np.cumsum([r.get("field_pan", r["pan"]) for r in section], axis=0)
                colors = [
                    components(r["frame"] // 5000 * 5000)[str(r["frame"])]
                    for r in section
                ]
                video.set(cv2.CAP_PROP_POS_FRAMES, section[6]["frame"])

                def read_frame(frame):
                    if round(video.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
                        raise ValueError("Bad timestamp")
                    ok, image = video.read()
                    if not ok:
                        raise ValueError("Missing frame")
                    return image

                pixels = search_pixels(section, selected, pan, fps, width, read_frame)
                recover_motion(section, selected, colors, pan, fps, width)
                gaps += 1
                hidden += length
                for j in range(6, 6 + length):
                    for method, hit in (
                        ("components", selected[j]),
                        ("combined", selected[j] or pixels.get(j)),
                    ):
                        if hit:
                            results[method].append(
                                dist(hit["center"], section[j]["ball"]["center"])
                            )
    finally:
        video.release()
    print("Masked windows", gaps, "hidden frames", hidden)
    for method, errors in results.items():
        print(
            method,
            "found",
            len(errors),
            "within 5 pixels",
            sum(x <= 5 for x in errors),
            "median error",
            median(errors) if errors else None,
        )


if __name__ == "__main__":
    check()
