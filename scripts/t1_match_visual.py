"""Cache goalmouth evidence from the verified source on the original frame clock."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor

import cv2

from scripts.t1_clean_scan import CLIP, ROOT, source
from scripts.unify_t1_match import ROOT as LIBRARY
from src.vision.t1_goal import extract

BASE = LIBRARY / CLIP["recording_id"] / "unified"


def cache(page):
    start, end = page
    out = ROOT / f"goal-{start}.gz"
    if out.exists():
        return start
    cv2.setNumThreads(1)
    with gzip.open(BASE / f"{start}.gz") as f:
        frames = json.load(f)["frames"]
    goals = extract(
        ROOT / "source.mp4", dict(CLIP, frames=end - start), frames, offset=start
    )
    tmp = out.with_suffix(".part")
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        f.write(
            json.dumps(
                {"source": CLIP["sha256"], "visual": goals}, separators=(",", ":")
            ).encode()
        )
    tmp.replace(out)
    return start


if __name__ == "__main__":
    source()
    with ProcessPoolExecutor(3) as pool:
        for i in pool.map(
            cache, json.loads((BASE / "index.json").read_text())["pages"]
        ):
            print(i, flush=True)
