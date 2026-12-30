"""Rebuild T1 identities from frozen exports, preserving detections and events."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.prepare_t1_library import LIBRARY, atomic
from scripts.publish_t1_library import check_movie
from scripts.run_t1 import export
from scripts.t1_rebuild_match import CLIP, read, write
from src.vision.t1_carrier import CarrierVideo, recover_carrier
from src.vision.t1_possession import apply_possession
from src.vision.t1_retention import KitEncoder, Retention, collect, retain_short
from src.vision.t1_roster import MatchRoster
from src.vision.world.player_appearance import digest


def long_match(folder, out, clip, ready, encoder, *, tracks=None):
    index = json.loads((folder / "index.json").read_text())
    sha = ready["source_sha256"]
    if index["source_sha256"] != sha or digest(folder / "video.mp4") != sha:
        raise ValueError("Match source mismatch")

    def page(a, b):
        obj = read(folder / f"{a}.gz")
        if (
            obj["source_sha256"] != sha
            or len(obj["frames"]) != b - a
            or any(f["frame"] != j for j, f in enumerate(obj["frames"], a))
        ):
            raise ValueError("Invalid player timeline")
        return obj

    s = ready["summary"]
    if tracks is None:
        frames = (f for a, b in index["pages"] for f in page(a, b)["frames"])
        tracks = collect(frames, clip)
    elif {
        str(k): [t.first[0][0], t.last[-1][0], sum(t.votes.values())]
        for k, t in tracks.items()
    } != index["players"]:
        raise ValueError("Track evidence does not match the recording")
    memory = Retention(tracks, clip, s, folder / "video.mp4", encoder)
    roster = MatchRoster(clip)
    counts = Counter()
    flags = list(index["flags"])
    with CarrierVideo(folder / "video.mp4", clip) as reader:
        for a, b in index["pages"]:
            obj = page(a, b)
            memory.update(obj["frames"])
            counts.update(
                recover_carrier(
                    obj["frames"], clip, reader, yellow=bool(s.get("color_pages"))
                )
            )
            for frame in obj["frames"]:
                roster.observe(frame)
                if frame.get("on_ball"):
                    memory.carriers[frame["frame"]] = frame["on_ball"]
                counts["estimated"] += bool(frame.get("ball_estimate"))
                if frame.get("carrier_peak"):
                    flags[frame["frame"]] = "R"
                elif frame.get("ball_estimate", {}).get("carrier_search"):
                    flags[frame["frame"]] = "I"
            write(out / f"{a}.gz", obj)
    s["estimated"] = counts.pop("estimated", 0)
    s["carrier_search"] = dict(counts)
    index["flags"] = "".join(flags)
    memory.finish()
    roster.assign(s, s.get("roster"))
    for event in s["clip_stats"]["events"]:
        if event["kind"] == "shot":
            continue
        for clock, key in (("start", "player_id"), ("end", "receiver_id")):
            carrier = memory.carriers[event[clock]]
            if carrier["basis"] != "control" or carrier["player_id"] != event[key]:
                raise ValueError("Event disagrees with player index")
    index["players"] = memory.players
    atomic(out / "index.json", index)
    atomic(
        out / "sightings.json",
        {"source_sha256": sha, "players": memory.players, "carriers": memory.carriers},
    )
    os.link(folder / "video.mp4", out / "video.mp4")
    atomic(out / "ready.json", ready)


def rebuild(clip, encoder, publish):
    name = clip["id"]
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Invalid clip")
    long = clip["group"] == "Full match"
    folder = LIBRARY / name
    if long:
        folder = folder / "fusion"
    if not folder.resolve().is_relative_to(LIBRARY.resolve()):
        raise ValueError("Invalid folder")
    ready = json.loads((folder / "ready.json").read_text())
    linked = "returns" in ready["summary"]
    if ready["summary"].get("edge_retention"):
        return
    if long:
        if ready["player_source_sha256"] != clip["sha256"] or any(
            clip[k] != CLIP[k]
            for k in ("recording_id", "frames", "width", "height", "fps")
        ):
            raise ValueError("Wrong player timeline")
        clip = CLIP
    if ready["source_sha256"] != clip["sha256"]:
        raise ValueError("Stale T1 source")
    backup = (
        LIBRARY.parent
        / (
            "before-edge-retention"
            if ready["summary"].get("position_retention")
            else "before-position-retention"
            if linked
            else "before-retention"
        )
        / name
    )
    if publish and backup.exists():
        raise FileExistsError(backup)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        out = Path(tmp) / "new"
        out.mkdir()
        if long:
            long_match(folder, out, clip, ready, encoder)
        else:
            result = json.loads((folder / "tracks.json").read_text())
            if (
                result["source_sha256"] != clip["sha256"]
                or result["summary"] != ready["summary"]
            ):
                raise ValueError("Mismatched tracks")
            n = retain_short(result, clip, folder / "video.mp4", encoder)
            # Replay existing pass attribution after stitching the player timeline.
            # The contact detector still sees only the original observations.
            apply_possession(
                result,
                clip,
                preview=folder / "video.mp4"
                if ready["summary"]["clip_stats"].get("visual_review")
                else None,
            )
            from scripts.publish_t1_library import carrier_search

            carrier_search(result, clip, folder / "video.mp4")
            changed = result["summary"] != ready["summary"]
            ready["summary"] = result["summary"]
            ready["retention_replay"] = True
            if (n or changed) and publish:
                export(folder / "video.mp4", result, out, clip)
                check_movie(out / "tracking.mp4", clip)
        s = ready["summary"]
        print(name, s["tracks"], "tracks", len(s["returns"]), "returns", flush=True)
        if not publish:
            return
        if long:
            backup.parent.mkdir(parents=True, exist_ok=True)
            folder.rename(backup)
            try:
                out.rename(folder)
            except BaseException:
                backup.rename(folder)
                raise
        else:
            backup.mkdir(parents=True)
            # Stage metadata beside its destination. A temporary export
            # directory can disappear before sync clients read the JSON.
            names = ["tracks.json", "ready.json"]
            if (out / "tracking.mp4").exists():
                names.insert(0, "tracking.mp4")
            for key in names:
                os.link(folder / key, backup / key)
            try:
                if "tracking.mp4" in names:
                    (out / "tracking.mp4").replace(folder / "tracking.mp4")
                atomic(folder / "tracks.json", result)
                atomic(folder / "ready.json", ready)
                if (
                    json.loads((folder / "tracks.json").read_text())["summary"]
                    != json.loads((folder / "ready.json").read_text())["summary"]
                ):
                    raise ValueError("Incomplete player export")
            except BaseException:
                for key in names:
                    (backup / key).replace(folder / key)
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Install verified exports, preserving prior timelines",
    )
    args = parser.parse_args()
    encoder = KitEncoder()
    for clip in json.loads((LIBRARY / "index.json").read_text()):
        rebuild(clip, encoder, args.publish)
