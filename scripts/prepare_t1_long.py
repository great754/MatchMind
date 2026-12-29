"""Build the same T1 player timeline for the completed long recording."""

import argparse
import json
from pathlib import Path

from scripts.prepare_t1 import BALL_HASH, MODEL_SHA256, digest, infer
from scripts.prepare_t1_library import atomic
from scripts.publish_t1_library import check_movie, diagnostics
from scripts.run_t1 import analyze, export

ROOT = Path("outputs/full_cv/tottenham_arsenal_long")
DEST = Path("outputs/t1/library/tottenham_arsenal_long")


def publish_summary(result, clip):
    frames = result["frames"]
    if (
        result["source_sha256"] != clip["sha256"]
        or result["person_sha256"] != MODEL_SHA256
        or result["ball_sha256"] != BALL_HASH
        or len(frames) != clip["frames"]
        or any(f["frame"] != i for i, f in enumerate(frames))
    ):
        raise ValueError("Mismatched long recording")
    for name in ("video.mp4", "tracking.mp4"):
        check_movie(DEST / name, clip)
    diagnostics(result, [], None, clip)
    # Avoid loading hundreds of MB of tracks in the API just to retrieve
    # first/last sightings and the number of frames visible.
    players = {}
    for f in frames:
        for p in f["players"]:
            sighting = players.setdefault(str(p["id"]), [f["frame"], f["frame"], 0])
            sighting[1] = f["frame"]
            sighting[2] += 1
    atomic(
        DEST / "sightings.json", {"source_sha256": clip["sha256"], "players": players}
    )
    atomic(
        DEST / "ready.json",
        {"source_sha256": clip["sha256"], "summary": result["summary"]},
    )
    print(
        "Verified",
        len(frames),
        "frames,",
        len(players),
        "tracks,",
        result["summary"]["boxes"],
        "boxes",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-summary",
        action="store_true",
        help="Index completed tracks without rerunning inference or rendering",
    )
    args = parser.parse_args()
    from scripts.t1_clean_scan import source as clean_source

    # The MP4 in full_cv has burned-in boxes. It is a diagnostic render.
    source = None if args.refresh_summary else clean_source()
    index = json.loads(Path("outputs/t1/library/index.json").read_text())
    clip = {
        "recording_id": "tottenham_arsenal_long",
        "width": 1280,
        "height": 720,
        "fps": 50.0,
        "frames": 154954,
        "sha256": next(c["sha256"] for c in index if c["id"] == DEST.name)
        if args.refresh_summary
        else digest(source),
    }
    DEST.mkdir(parents=True, exist_ok=True)
    if args.refresh_summary:
        publish_summary(json.loads((DEST / "tracks.json").read_text()), clip)
        return
    if (DEST / "unified").exists() or (DEST / "fusion").exists():
        raise ValueError(
            "Existing unified export. Use scripts.t1_rebuild_match for a clean replay."
        )
    raw = DEST / "detections.json"
    cached = json.loads(raw.read_text()) if raw.exists() else None
    if cached and cached["source"] != clip:
        raise ValueError(
            "Cached detections belong to another source. Preserve them separately."
        )
    for item in index:
        if item["id"] == clip["recording_id"]:
            item.update(clip)
    Path("outputs/t1/library/index.json").write_text(
        json.dumps(index, separators=(",", ":"))
    )
    if not raw.exists():
        infer(source, clip, DEST)
    # The long recording has no fixture-specific kit metadata.  ``colors``
    # keeps the existing anonymous colour descriptions and is the supported
    # generic preset.  ``default`` is not a valid T1 preset and caused the
    # completed frame scan to fail when player analysis began.
    result = analyze(cached or json.loads(raw.read_text()), "colors", clip)
    result["summary"].update(frames=len(result["frames"]), fps=clip["fps"])
    (DEST / "tracks.json").write_text(json.dumps(result, separators=(",", ":")))
    export(source, result, DEST, clip)
    publish_summary(result, clip)


if __name__ == "__main__":
    main()
