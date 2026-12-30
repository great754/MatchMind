"""Rebuild ball and transfer evidence without mutating the frozen unified run."""

import argparse
import gzip
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.run_full_cv import OUTPUT
from scripts.t1_match_visual import BASE, CLIP, ROOT, source
from src.vision.t1_evidence import contact_hit
from src.vision.t1_fusion import clean_ball, repair_islands
from src.vision.t1_possession import apply_possession
from src.vision.t1_roster import MatchRoster


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def write(path, data):
    with gzip.open(path, "wb", compresslevel=1) as f:
        f.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode())


@lru_cache(2)
def components(base):
    data = json.loads((ROOT / f"peaks-{base}.json").read_text())
    if data["source"] != CLIP["sha256"]:
        raise ValueError("Mismatched colour scan")
    return data["frames"]


@lru_cache(1)
def predictions():
    lines = (OUTPUT / "frames.jsonl").read_bytes().splitlines()
    if len(lines) != CLIP["frames"]:
        raise ValueError("Incomplete original scan")
    return lines


def process(job):
    out, pages, page, sha, visual, pixels = job
    start, end = pages[page]
    rows = []
    goals = []
    # Use adjacent context at storage boundaries. Each event belongs to
    # the page containing its reception, including cross-page transfers.
    context = round(3.2 * CLIP["fps"])
    for a, b in pages[max(0, page - 1) : page + 2]:
        if b < start or a > end:
            continue
        data = read(BASE / f"{a}.gz")
        if data["source_sha256"] != sha or len(data["frames"]) != b - a:
            raise ValueError("Invalid player page")
        section = slice(max(0, start - context - a), end + context - a)
        rows.extend(data["frames"][section])
        if visual:
            evidence = read(ROOT / f"goal-{a}.gz")
            if evidence["source"] != CLIP["sha256"] or len(evidence["visual"]) != b - a:
                raise ValueError("Invalid goal scan")
            goals.extend(evidence["visual"][section])
    offset = rows[0]["frame"]
    raw = []
    colors = []
    baseline = 0
    for i, r in enumerate(rows):
        j = i + offset
        detection = json.loads(predictions()[j])
        if r["frame"] != j or detection["frame"] != j:
            raise ValueError("Non-contiguous source")
        if start <= j < end and r["eligible"] and detection["state"] == "OBSERVED":
            baseline += 1
        r["frame"] = i
        raw.append(detection["candidates"] if r["eligible"] else [])
        colors.append(components(j // 5000 * 5000)[str(j)] if r["eligible"] else [])
    clip = dict(CLIP, frames=len(rows))
    before = [tuple(p["id"] for p in r["players"]) for r in rows]
    repair_islands(rows, clip["fps"], clip["width"])
    repairs = sum(
        before[j] != tuple(p["id"] for p in rows[j]["players"])
        for j in range(start - offset, end - offset)
    )
    if pixels:
        import cv2

        cv2.setNumThreads(1)
        video = cv2.VideoCapture(str(ROOT / "source.mp4"))
        cursor = None

        def read_frame(i):
            nonlocal cursor
            j = i + offset
            if cursor is None or j - cursor > 180:
                if (
                    not video.set(cv2.CAP_PROP_POS_FRAMES, j)
                    or round(video.get(cv2.CAP_PROP_POS_FRAMES)) != j
                ):
                    raise ValueError("Source seek failed")
                cursor = j
            while cursor < j:
                if not video.grab():
                    raise ValueError("Truncated source")
                cursor += 1
            if cursor != j:
                raise ValueError("Non-monotonic crop request")
            ok, image = video.read()
            if not ok or image.shape[:2] != (clip["height"], clip["width"]):
                raise ValueError("Invalid source frame")
            cursor += 1
            return image

        try:
            color = clean_ball(rows, clip, raw, colors, read_frame)
        finally:
            video.release()
    else:
        color = clean_ball(rows, clip, raw, colors)
    clip["color_support"] = color
    result = {"frames": rows, "summary": {}}
    apply_possession(result, clip, visual=goals if visual else None)
    events = []
    for e in result["summary"]["clip_stats"]["events"]:
        if start <= offset + e["end"] < end and (visual or e["kind"] != "shot"):
            e["start"] += offset
            e["end"] += offset
            events.append(e)
    rows = rows[start - offset : end - offset]
    for r in rows:
        r["frame"] += offset
        if estimate := r.get("ball_estimate"):
            for key in ("anchor", "until"):
                if key in estimate:
                    estimate[key] += offset
    write(out / f"{start}.gz", {"source_sha256": CLIP["sha256"], "frames": rows})
    return start, events, baseline, color, repairs


def aggregate(out, index, ready, results, visual):
    source_hash = CLIP["sha256"]
    s = ready["summary"]
    actions = {
        "events": [],
        "unresolved": 0,
        "flight_frames": 0,
        "visual_review": visual,
    }
    flags = list(index["flags"])
    carriers = {}
    counts = Counter()
    teams = {t: Counter() for t in ("Team A", "Team B")}
    spells = []
    gaps = []
    seen = {}
    roster = MatchRoster(CLIP)
    ownership = {}
    for start, events, baseline, color, repairs in results:
        counts["id_repairs"] += repairs
        counts["color_pages"] += int(color)
        counts["kalman_observed"] += baseline
        for e in events:
            if e["kind"] == "completed":
                teams[e["team"]]["confirmed_passes"] += 1
        actions["events"].extend(events)
        rows = read(out / f"{start}.gz")["frames"]
        for r in rows:
            j = r["frame"]
            roster.observe(r)
            if len({p["id"] for p in r["players"]}) != len(r["players"]):
                raise ValueError(f"Duplicate identity at {j}")
            counts["player_estimates"] += len(r.get("player_estimates", []))
            for p in r["players"]:
                info = seen.setdefault(str(p["id"]), [j, j, 0])
                info[1] = j
                info[2] += 1
            if not r["eligible"]:
                if flags[j] != "-":
                    raise ValueError("Changed gameplay mask")
                continue
            counts["gameplay"] += 1
            if r.get("on_ball"):
                carriers[j] = r["on_ball"]
            if r["control"]["state"] == "in_flight":
                actions["flight_frames"] += 1
            counts["contact_frames"] += int(bool(contact_hit(r)))
            counts["motion_search"] += int(
                r.get("ball_recovery", {}).get("motion_search", False)
            )
            counts["pixel_search"] += int(
                r.get("ball_recovery", {}).get("pixel_search", False)
            )
            if r["ball"]:
                counts["observed"] += 1
            elif r.get("ball_recovery"):
                counts["recovered"] += 1
            elif r.get("ball_estimate"):
                counts["estimated"] += 1
            if r["owner"] is not None:
                ownership[j] = r["owner"]
                counts["possession_frames"] += 1
                teams[r["control"]["team"]]["controlled_seconds"] += 1
                if (
                    spells
                    and spells[-1][1] == j - 1
                    and spells[-1][2] == r["owner"]
                    and not r.get("cut")
                ):
                    spells[-1][1] = j
                else:
                    spells.append([j, j, r["owner"]])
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
            if not r["ball"]:
                if gaps and gaps[-1][1] == j - 1 and not r.get("cut"):
                    gaps[-1][1] = j
                else:
                    gaps.append([j, j])
    if counts["gameplay"] != s["gameplay"]:
        raise ValueError("Missing gameplay")
    for t in teams.values():
        for field, key in (
            ("confirmed_passes", "confirmed_pass_share"),
            ("controlled_seconds", "inferred_control_fraction_of_controlled_frames"),
        ):
            total = sum(x[field] for x in teams.values())
            t[key] = t[field] / total if total else None
            t.setdefault(field, 0)
    for t in teams.values():
        t["controlled_seconds"] /= s["fps"]
    actions["events"].sort(key=lambda e: e["start"])
    for event in actions["events"]:
        if event["kind"] == "shot":
            continue
        if (
            ownership.get(event["start"]) != event["player_id"]
            or ownership.get(event["end"]) != event["receiver_id"]
            or event["player_id"] == event["receiver_id"]
        ):
            raise ValueError(f"Transfer does not match published ownership: {event}")
    s.update(
        {
            k: counts[k]
            for k in (
                "observed",
                "recovered",
                "estimated",
                "possession_frames",
                "reacquired",
                "reverse_recoveries",
                "local_recoveries",
                "kalman_observed",
                "contact_frames",
                "motion_search",
                "pixel_search",
                "color_pages",
            )
        }
    )
    s.update(
        clean_fusion=True,
        spells=spells,
        gaps=gaps,
        team_possession=teams,
        clip_stats=actions,
        coverage=s["observed"] / s["gameplay"],
        longest_streak=max((b - a + 1 for a, b, _ in spells), default=0),
    )
    ready.update(
        player_source_sha256=ready["source_sha256"],
        source_sha256=source_hash,
        bytes=CLIP["bytes"],
    )
    s.update(
        tracks=len(seen),
        short_tracks=sum(v[2] <= 3 for v in seen.values()),
        player_estimates=counts["player_estimates"],
        repaired_frames=counts["id_repairs"],
    )
    roster.assign(s)
    index.update(source_sha256=source_hash, flags="".join(flags), players=seen)
    for key, value in (
        ("index", index),
        (
            "sightings",
            {
                "source_sha256": source_hash,
                "players": index["players"],
                "carriers": carriers,
            },
        ),
        ("ready", ready),
    ):
        (out / f"{key}.json").write_text(json.dumps(value, allow_nan=False))
    print(counts, teams, Counter(e["kind"] for e in actions["events"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Skip shots and write an offline comparison only",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--skip-pixels",
        action="store_true",
        help="Compare without native-resolution gap searches",
    )
    parser.add_argument("--name", default="fusion")
    args = parser.parse_args()
    if not args.name.isidentifier():
        raise ValueError("Invalid experiment name")
    folder = ROOT if args.diagnostic else BASE.parent
    dest = folder / args.name
    if dest.exists():
        raise FileExistsError(dest)
    path = source()
    ready = json.loads((BASE / "ready.json").read_text())
    index = json.loads((BASE / "index.json").read_text())
    if index["source_sha256"] != ready["source_sha256"] or any(
        ready["summary"][k] != CLIP[k] for k in ("fps", "frames")
    ):
        raise ValueError("Source mismatch")
    pages = index["pages"]
    with TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp) / "run"
        out.mkdir()
        jobs = [
            (
                out,
                pages,
                i,
                ready["source_sha256"],
                not args.diagnostic,
                not args.skip_pixels,
            )
            for i in range(len(pages))
        ]
        results = []
        with ProcessPoolExecutor(args.workers) as pool:
            for result in pool.map(process, jobs):
                results.append(result)
                print(len(results), result[0], len(result[1]), flush=True)
        aggregate(out, index, ready, results, not args.diagnostic)
        os.link(path, out / "video.mp4")
        if not args.diagnostic:
            from src.vision.t1_retention import CHECKPOINT, KitEncoder

            if CHECKPOINT.exists():
                from scripts.retain_t1_players import long_match

                linked = Path(tmp) / "linked"
                linked.mkdir()
                long_match(out, linked, CLIP, ready, KitEncoder())
                out = linked
                print(
                    "Reconnected", len(ready["summary"]["returns"]), "player fragments"
                )
            else:
                print("Soccer-ReID checkpoint absent, using within-shot tracks")
        out.rename(dest)


if __name__ == "__main__":
    main()
