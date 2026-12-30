"""Build a single source-clock T1 export from disjoint enhanced windows."""

import gzip
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from src.vision.t1_roster import MatchRoster

ROOT = Path("outputs/t1/library")
NAME = "tottenham_arsenal_long"


def boundary(previous, current):
    """Require an unambiguous reciprocal match across consecutive video frames."""
    if not previous or current.get("cut") or not current["eligible"]:
        return {}
    edges = []
    for a in previous["players"]:
        for b in current["players"]:
            if a["team"] != b["team"] or a.get("keeper_team") != b.get("keeper_team"):
                continue
            h, k = a["box"][3], b["box"][3]
            if min(h, k) < 0.8 * max(h, k) or min(h, k) <= 0:
                continue
            d = math.dist(a["foot"], b["foot"]) / min(h, k)
            if d < 0.48:
                edges.append((d, a["id"], b["id"]))
    return {
        b: a
        for d, a, b in edges
        if d < 0.32
        and not any(
            (x == a or y == b) and (x, y) != (a, b) and s < d + 0.13
            for s, x, y in edges
        )
    }


def shift(row, ids, offset):
    for key in ("player_id", "receiver_id", "id", "owner", "nearest", "blocker"):
        if row.get(key) is not None:
            row[key] = ids[row[key]]
    for key in ("frame", "start", "end", "anchor", "until"):
        if row.get(key) is not None:
            row[key] += offset


def build(root, name, out):
    folder = root / name
    parent = json.loads((folder / "ready.json").read_text())
    manifest = json.loads((folder / "sections.json").read_text())
    base = parent["summary"]
    source = parent["source_sha256"]
    if manifest["source"] != source or len(manifest["clips"]) != manifest["total"]:
        raise ValueError("Incomplete match")
    stats = {k: base[k] for k in ("frames", "fps", "filtered_frames", "gameplay")}
    stats.update(unified=True, thresholds={}, spells=[], gaps=[], longest_streak=0)
    actions = {"events": [], "unresolved": 0, "flight_frames": 0, "visual_review": True}
    counts = Counter()
    labels = Counter()
    roster = MatchRoster()
    teams = {key: Counter() for key in ("Team A", "Team B")}
    seen = {}
    carriers = {}
    pages = []
    previous = None
    end = serial = links = 0
    flags = ["-"] * stats["frames"]
    mapped = ["-"] * stats["frames"]
    for c in manifest["clips"]:
        start = c["offset"]
        if (
            start < end
            or c["parent_sha256"] != source
            or c["fps"] != stats["fps"]
            or c["id"] != f"{name}_{start:06d}_hd"
        ):
            raise ValueError("Invalid match section")
        data = json.loads((root / c["id"] / "tracks.json").read_text())
        rows = data["frames"]
        s = data["summary"]
        if data["source_sha256"] != c["sha256"] or len(rows) != c["frames"]:
            raise ValueError("Stale timeline")
        ids = boundary(previous, rows[0]) if start == end else {}
        links += len(ids)
        end = start + len(rows)
        for row in rows:
            for p in row["players"]:
                if p["id"] not in ids:
                    serial += 1
                    ids[p["id"]] = serial
        for i, r in enumerate(rows):
            if r["frame"] != i:
                raise ValueError("Bad frame sequence")
            shift(r, ids, start)
            j = i + start
            for key in ("pitch", "ball_estimate", "control", "on_ball"):
                if r.get(key):
                    shift(r[key], ids, start)
            for p in r.get("player_estimates", []):
                shift(p, ids, start)
            for p in r["players"]:
                shift(p, ids, start)
                pid = p["id"]
                record = seen.setdefault(pid, [j, j, 0])
                record[1] = j
                record[2] += 1
                labels[p["team"]] += 1
                for key in ("source_id", "shirt", "roster_number", "kit_margin"):
                    p.pop(key, None)
            roster.observe(r)
            if r.get("on_ball"):
                carriers[j] = r["on_ball"]
            if r.get("pitch"):
                mapped[j] = "E" if r["pitch"]["source"] == "estimated" else "M"
            if r["eligible"]:
                flags[j] = (
                    "C"
                    if r["owner"] is not None
                    else "O"
                    if r["ball"]
                    else "R"
                    if r.get("ball_recovery")
                    else "I"
                    if r.get("ball_estimate")
                    else "L"
                )
        previous = rows[-1]
        for key in (
            "observed",
            "recovered",
            "estimated",
            "kalman_observed",
            "boxes",
            "possession_frames",
            "player_estimates",
            "reacquired",
            "local_recoveries",
            "reverse_recoveries",
        ):
            counts[key] += s.get(key, 0)
        stats["longest_streak"] = max(stats["longest_streak"], s["longest_streak"])
        for a, b, p in s["spells"]:
            stats["spells"].append([a + start, b + start, ids[p]])
        stats["gaps"].extend([a + start, b + start] for a, b in s["gaps"])
        for e in s["clip_stats"]["events"]:
            shift(e, ids, start)
            actions["events"].append(e)
        for k in ("unresolved", "flight_frames"):
            actions[k] += s["clip_stats"][k]
        for key, t in teams.items():
            for field in ("confirmed_passes", "controlled_seconds"):
                t[field] += s["team_possession"][key][field]
        pages.append([start, end])
        with gzip.open(out / f"{start}.gz", "wt", compresslevel=1) as f:
            json.dump(
                {"source_sha256": source, "frames": rows}, f, separators=(",", ":")
            )
        print(start, links, flush=True)
    if [i for i, k in enumerate(flags) if k == "-"] != base["filtered_frames"]:
        raise ValueError("Gameplay coverage mismatch")
    for t in teams.values():
        for field, key in (
            ("confirmed_passes", "confirmed_pass_share"),
            ("controlled_seconds", "inferred_control_fraction_of_controlled_frames"),
        ):
            total = sum(x[field] for x in teams.values())
            t[key] = t[field] / total if total else None
    stats.update(
        counts,
        labels=labels,
        tracks=len(seen),
        identity_links=links,
        short_tracks=sum(x[2] <= 3 for x in seen.values()),
        coverage=counts["observed"] / stats["gameplay"],
        team_possession=teams,
        clip_stats=actions,
    )
    roster.assign(stats)
    for file, obj in (
        ("ready", {"source_sha256": source, "summary": stats}),
        (
            "index",
            {
                "source_sha256": source,
                "pages": pages,
                "flags": "".join(flags),
                "mapped": "".join(mapped),
                "players": seen,
            },
        ),
        ("sightings", {"source_sha256": source, "players": seen, "carriers": carriers}),
    ):
        (out / f"{file}.json").write_text(json.dumps(obj, allow_nan=False))
    print(counts, links, len(seen), Counter(e["kind"] for e in actions["events"]))


if __name__ == "__main__":
    target = ROOT / NAME / "unified"
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / "unified"
        output.mkdir()
        build(ROOT, NAME, output)
        output.rename(target)
