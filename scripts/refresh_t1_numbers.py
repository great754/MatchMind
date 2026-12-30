"""Refresh existing T1 display numbers without touching detections or event IDs."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.prepare_t1_library import LIBRARY, atomic
from scripts.publish_t1_library import check_movie
from scripts.run_t1 import export


def refresh(clip, publish):
    name = clip["id"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Invalid recording")
    match = clip["group"] == "Full match"
    folder = LIBRARY / name
    if match:
        folder /= "fusion"
    if not folder.resolve().is_relative_to(LIBRARY.resolve()):
        raise ValueError("Invalid recording location")
    ready = json.loads((folder / "ready.json").read_text())
    if ready.get("player_source_sha256", ready["source_sha256"]) != clip["sha256"]:
        raise ValueError("Mismatched recording")
    summary = ready["summary"]
    if match:
        from scripts.t1_rebuild_match import read
        from src.vision.t1_roster import MatchRoster

        index = json.loads((folder / "index.json").read_text())
        sha = ready["source_sha256"]
        if index["source_sha256"] != sha:
            raise ValueError("Mismatched index")
        roster = MatchRoster(clip)
        for a, b in index["pages"]:
            data = read(folder / f"{a}.gz")
            if data["source_sha256"] != sha or len(data["frames"]) != b - a:
                raise ValueError("Mismatched page")
            for i, frame in enumerate(data["frames"], a):
                if frame["frame"] != i:
                    raise ValueError("Mismatched clock")
                roster.observe(frame)
        roster.assign(summary, summary.get("roster"))
        if set(summary["roster"]) - index["players"].keys():
            raise ValueError("Unknown player")
        print(name, summary["numbering"], flush=True)
    else:
        data = json.loads((folder / "tracks.json").read_text())
        if data["source_sha256"] != clip["sha256"] or data["summary"] != summary:
            raise ValueError("Mismatched tracks")
        slots = list(summary["roster"].values())
        if not set(slots) <= set(range(1, 23)):
            raise ValueError("Invalid short clip roster")
        for frame in data["frames"]:
            for p in frame["players"]:
                number = summary["roster"].get(str(p["id"]))
                if p["roster_number"] != number:
                    raise ValueError("Inconsistent player label")
        print(name, len(set(slots)), flush=True)
    if not publish:
        return
    backup = LIBRARY.parent / "before-numbers" / name
    backup.mkdir(parents=True, exist_ok=True)
    target = folder / ("ready.json" if match else "tracking.mp4")
    with TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp)
        if match:
            atomic(out / target.name, ready)
        else:
            export(folder / "video.mp4", data, out, clip)
            check_movie(out / target.name, clip)
        if not (backup / target.name).exists():
            os.link(target, backup / target.name)
        (out / target.name).replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--only", choices=("short", "match"))
    args = parser.parse_args()
    for item in json.loads((LIBRARY / "index.json").read_text()):
        if args.only is None or (args.only == "match") == (
            item["group"] == "Full match"
        ):
            refresh(item, args.publish)
