"""Regression checks against frozen short exports and sparse source-reviewed passes."""

import json
from collections import Counter
from pathlib import Path

from scripts.unify_t1_match import NAME, ROOT
from src.vision.t1_fusion import repair_islands
from src.vision.t1_possession import apply_possession


def transfers(data, kind):
    return [
        (e["start"], e["end"])
        for e in data["summary"]["clip_stats"]["events"]
        if e["kind"] == kind
    ]


def matches(reference, predicted, fps):
    pending = list(predicted)
    hits = 0
    for a, b in reference:
        distances = [max(abs(a - i), abs(b - j)) for i, j in pending]
        if distances and min(distances) <= 0.25 * fps:
            pending.pop(distances.index(min(distances)))
            hits += 1
    return hits


def check_short():
    labels = json.loads(
        Path("outputs/m20/human_evaluation_v1/reference_snapshot.json").read_text()
    )["annotations"]
    totals = Counter()
    for clip in json.loads((ROOT / "index.json").read_text()):
        if clip["group"] == "Full match":
            continue
        data = json.loads((ROOT / clip["id"] / "tracks.json").read_text())
        if data["source_sha256"] != clip["sha256"]:
            raise ValueError("Wrong source")
        labels_for_clip = [
            (p["release_frame"], p["receipt_frame"])
            for a in labels
            if a["state"] == "reviewed"
            and a["exhaustive"]
            and a["origin"] == "human"
            and a["source_video_sha256"] == clip["sha256"]
            for p in a["passes"]
            if p["outcome"] == "completed"
        ]
        totals.update(clips=1, reviewed_completions=len(labels_for_clip))
        previous = transfers(data, "completed")
        for stage in ("baseline", "replay"):
            if stage == "replay":
                repair_islands(data["frames"], clip["fps"], clip["width"])
                apply_possession(data, clip)
            events = transfers(data, "completed")
            totals[stage + "_completions"] += len(events)
            totals[stage + "_interceptions"] += len(transfers(data, "intercepted"))
            totals[stage + "_matched"] += matches(labels_for_clip, events, clip["fps"])
        if previous != events:
            print(clip["id"], "changed", previous, events)
    print("Short clip transfer replay", dict(totals))


def check_long():
    folder = ROOT / NAME
    for version in ("unified", "fusion"):
        path = folder / version
        ready = json.loads((path / "ready.json").read_text())
        index = json.loads((path / "index.json").read_text())
        s = ready["summary"]
        completed = transfers(ready, "completed")
        print(
            version,
            {
                k: s.get(k)
                for k in (
                    "gameplay",
                    "observed",
                    "recovered",
                    "estimated",
                    "tracks",
                    "possession_frames",
                    "contact_frames",
                    "repaired_frames",
                )
            },
        )
        print(
            Counter(e["kind"] for e in s["clip_stats"]["events"]),
            "across page boundaries",
            sum(
                any(a < start <= b for start, _ in index["pages"]) for a, b in completed
            ),
        )
        print(
            "possible goals",
            sum(bool(e.get("goal_candidate")) for e in s["clip_stats"]["events"]),
        )
        print("mapped", len(index["mapped"]) - index["mapped"].count("-"))
        if version == "fusion":
            sightings = json.loads((path / "sightings.json").read_text())
            if (
                sightings["source_sha256"] != ready["source_sha256"]
                or sightings["players"] != index["players"]
            ):
                raise ValueError("Stale Ask sightings")
            for e in s["clip_stats"]["events"]:
                if e["kind"] == "shot":
                    continue
                for clock, role in (("start", "player_id"), ("end", "receiver_id")):
                    carrier = sightings["carriers"][str(e[clock])]
                    if carrier["basis"] != "control" or carrier["player_id"] != e[role]:
                        raise ValueError("Ask player and transfer disagree")
        if sum(t["confirmed_passes"] for t in s["team_possession"].values()) != len(
            completed
        ):
            raise ValueError("Team totals mismatch")
        if sum(b - a + 1 for a, b, _ in s["spells"]) != s["possession_frames"]:
            raise ValueError("Control time mismatch")
        if (
            index["source_sha256"] != ready["source_sha256"]
            or sum(n for _, _, n in index["players"].values()) != s["boxes"]
        ):
            raise ValueError("Player index mismatch")


if __name__ == "__main__":
    check_short()
    check_long()
