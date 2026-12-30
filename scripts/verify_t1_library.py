"""Verify local T1 exports independently of the serving process."""

import argparse
import json
from collections import Counter
from itertools import pairwise
from math import dist, hypot

import cv2

from scripts.prepare_t1_library import BALL_HASH, LIBRARY, MODEL_SHA256, atomic, clips
from scripts.publish_t1_library import check_movie, load_context
from src.vision.t1_evidence import contact_hit
from src.vision.t1_possession import apply_possession


def _read_export(name, clip):
    root = LIBRARY / name
    result = json.loads((root / "tracks.json").read_text())
    ready = json.loads((root / "ready.json").read_text())
    frames, summary = result["frames"], result["summary"]
    if not (
        result["source_sha256"] == ready["source_sha256"] == clip["sha256"]
        and result["ball_sha256"] == BALL_HASH
        and result["person_sha256"] == MODEL_SHA256
        and summary == ready["summary"]
        and len(frames) == summary["frames"] == clip["frames"]
    ):
        raise ValueError("Incorrect provenance or frame count")
    return result


def ball_report(frames, clip):
    """Score the viewer selection on sparse human references, never on estimates."""
    radius = 0.01 * hypot(clip["width"], clip["height"])
    counts = Counter()
    misses = []
    for row in frames:
        if not row["eligible"]:
            continue
        detection = row["ball"] or row.get("ball_recovery") or row.get("carrier_peak")
        selected = contact_hit(row) or row.get("carrier_peak")
        counts.update(
            gameplay=1,
            detected=int(bool(detection)),
            estimates=int(not detection and bool(row.get("ball_estimate"))),
            selected=int(bool(selected)),
        )
        if not (ref := row.get("reference")):
            continue
        counts["reviewed"] += 1
        counts["reviewed_detections"] += int(bool(selected))
        if not ref["box"]:
            continue
        counts["visible"] += 1
        x, y, w, h = ref["box"]
        center = (x + w / 2, y + h / 2)
        if selected and dist(selected["center"], center) <= radius:
            counts["matched"] += 1
            continue
        candidates = (
            c
            for view in ("candidates", "local", "reverse", "rescan", "wide")
            for c in row.get(view, [])
        )
        found = any(dist(c["center"], center) <= radius for c in candidates)
        reason = "selection" if found else "no_candidate"
        counts[reason] += 1
        misses.append((row["frame"], reason))
    return counts, misses


def verify(name, clip):
    root = LIBRARY / name
    result = _read_export(name, clip)
    frames, summary = result["frames"], result["summary"]
    for asset in ("video.mp4", "tracking.mp4"):
        check_movie(root / asset, clip)
        video = cv2.VideoCapture(str(root / asset))
        try:
            n = 0
            while video.grab():
                n += 1
            if n != len(frames):
                raise ValueError(f"{name} {asset} decoded {n} frames")
        finally:
            video.release()
    last = None
    streak = 0
    counts = Counter()
    if "local_recoveries" in summary:
        replay = {**result, "frames": [dict(f) for f in frames]}
        load_context(replay, clip, root)
        for f, original in zip(frames, replay["frames"], strict=True):
            if any(
                f.get(key) != original.get(key) for key in ("local", "reverse", "wide")
            ):
                raise ValueError(f"{name} inconsistent detector cache")
    for i, f in enumerate(frames):
        if (
            f["frame"] != i
            or len({p["id"] for p in f["players"]}) != len(f["players"])
            or (not f["eligible"] and (f["players"] or f["ball"] or f["candidates"]))
        ):
            raise ValueError(f"{name} invalid frame {i}")
        ball = f["ball"]
        seen = {p["id"] for p in f["players"]}
        for p in f.get("player_estimates", []):
            a, b = p["start"], p["end"]
            x, y = p["foot"]
            if (
                p["id"] in seen
                or not (0 <= a < i < b < len(frames))
                or not (0 <= x < clip["width"] and 0 <= y < clip["height"])
                or b - a - 1 > round(0.96 * clip["fps"])
                or any(not v["eligible"] or v.get("cut") for v in frames[a + 1 : b + 1])
                or not all(
                    any(
                        q["id"] == p["id"] and q["team"] == p["team"]
                        for q in frames[k]["players"]
                    )
                    for k in (a, b)
                )
            ):
                raise ValueError(f"{name} unsupported player position at {i}")
            seen.add(p["id"])
            counts["player_estimates"] += 1
        if ball and (
            ball not in f["candidates"] or ball["score"] < result["threshold"]
        ):
            raise ValueError(f"{name} unsupported observation {i}")
        recovery = f.get("ball_recovery")
        if (peak := f.get("carrier_peak")) and (
            ball
            or recovery
            or "contact_ball" in f
            or f.get("ball_estimate")
            or not f["eligible"]
            or peak["player_id"] not in {p["id"] for p in f["players"]}
            or not any(
                all(c[k] == peak[k] for k in ("center", "bbox", "score"))
                for c in f[peak["pool"]]
            )
        ):
            raise ValueError(f"{name} invalid carrier search at {i}")
        if recovery:
            if "view" in recovery:
                if recovery["view"] not in ("local", "reverse", "wide") or recovery[
                    "scale"
                ] != (1920 if recovery["view"] == "wide" else 960):
                    raise ValueError("Invalid recovery source")
                counts[recovery["view"] + "_recoveries"] += 1
            source = (
                f.get(recovery["view"], [])
                if recovery.get("view") in ("local", "reverse", "wide")
                else f["candidates"]
                if recovery["scale"] == 960
                else f.get("rescan", [])
            )
            if (
                not f["eligible"]
                or ball
                or recovery["scale"] not in (960, 1280, 1920)
                or (recovery["scale"] == 1920 and recovery.get("view") != "wide")
                or not any(
                    all(c[k] == recovery[k] for k in ("score", "bbox", "center"))
                    for c in source
                )
                or not 0 <= recovery["center"][0] < clip["width"]
                or not 0 <= recovery["center"][1] < clip["height"]
            ):
                raise ValueError(f"{name} unsupported visual recovery {i}")
            counts["recovered"] += 1
        if f.get("contact_ball") and (
            not f["eligible"]
            or not any(
                f["contact_ball"] in f.get(pool, [])
                for pool in ("candidates", "rescan", "local", "reverse")
            )
        ):
            raise ValueError(f"{name} unsupported contact candidate {i}")
        estimate = f.get("ball_estimate")
        if estimate is not None:
            anchor = estimate["anchor"]
            backwards = estimate["basis"] == "backcast"
            x, y = estimate["center"]
            if (
                ball
                or recovery
                or not f["eligible"]
                or not 0 <= anchor < len(frames)
                or (not backwards and anchor >= i)
                or (backwards and not 0 < anchor - i <= round(0.16 * clip["fps"]))
                or not (frames[anchor]["ball"] or frames[anchor].get("ball_recovery"))
                or not 0 <= x < clip["width"]
                or not 0 <= y < clip["height"]
                or (f["owner"] is not None and not f.get("contact_ball"))
                or (
                    "player_id" in estimate
                    and not any(
                        p["id"] == estimate["player_id"]
                        and p.get("shirt", p["team"]) != "Referee"
                        for p in f["players"]
                    )
                )
                or (
                    "blocker" in estimate
                    and not any(p["id"] == estimate["blocker"] for p in f["players"])
                )
                or any(
                    r["ball"] or r.get("ball_recovery") or not r["eligible"]
                    for r in (
                        frames[i:anchor] if backwards else frames[anchor + 1 : i + 1]
                    )
                )
                or any(
                    r.get("cut")
                    for r in frames[min(i, anchor) + 1 : max(i, anchor) + 1]
                )
            ):
                raise ValueError(f"{name} invalid ball estimate at {i}")
            if estimate["basis"] in ("carrier", "interpolated"):
                end = estimate["until"]
                if not i < end < len(frames) or not (
                    frames[end]["ball"] or frames[end].get("ball_recovery")
                ):
                    raise ValueError("Missing future measurement")
            counts["estimated"] += 1
        counts.update(
            frames=1,
            gameplay=int(f["eligible"]),
            observed=int(bool(ball)),
            boxes=len(f["players"]),
            possession_frames=int(f["owner"] is not None),
        )
        choices = sorted(
            (dist(ball["center"], p["foot"]), p["id"])
            for p in f["players"]
            if ball and p.get("shirt", p["team"]) != "Referee"
        )
        ident = None
        if (
            choices
            and choices[0][0] <= 45
            and (len(choices) == 1 or choices[0][0] < choices[1][0])
        ):
            ident = choices[0][1]
        streak = 0 if ident is None else (streak + 1 if ident == last else 1)
        last = ident
        if (
            f.get("proximity_support", f["owner"]) != (ident if streak >= 40 else None)
            or f["streak"] != streak
        ):
            raise ValueError(f"{name} inconsistent proximity at {i}")
    if (
        counts["recovered"] != summary.get("recovered", 0)
        or counts["estimated"] != summary.get("estimated", 0)
        or any(summary[k] != v for k, v in counts.items())
    ):
        raise ValueError(f"{name} summary mismatch")
    if "team_possession" in summary:
        labels = Counter(p["team"] for f in frames for p in f["players"])
        if dict(labels) != summary["labels"]:
            raise ValueError("Team totals disagree")
        if "identity_links" in summary:
            teams = {}
            sources = set()
            ids = Counter()
            roster = summary["roster"]
            slots = set(roster.values())
            if not slots.issubset(range(1, 23)):
                raise ValueError(f"{name} duplicate or invalid roster number")
            returns = 0
            last_seen = {}
            spans = {}
            for f in frames:
                assigned = set()
                for player in (*f["players"], *f.get("player_estimates", ())):
                    slot = roster.get(str(player["id"]))
                    if slot is None:
                        continue
                    if slot in assigned:
                        raise ValueError(f"{name} duplicate player number")
                    assigned.add(slot)
                    key = (slot, player["id"])
                    spans.setdefault(key, [f["frame"], f["frame"]])[1] = f["frame"]
                for p in f["players"]:
                    number = roster.get(str(p["id"]))
                    if p["roster_number"] != number:
                        raise ValueError(f"{name} player number changed")
                    if "reacquired_after" in p:
                        missed = p["reacquired_after"]
                        if (
                            missed < 1
                            or last_seen.get(p["id"]) != f["frame"] - missed - 1
                        ):
                            raise ValueError(f"{name} return without matching gap")
                        returns += 1
                    last_seen[p["id"]] = f["frame"]
                    sources.add(p["source_id"])
                    ids[p["id"]] += 1
                    if (
                        p["team"] in ("Team A", "Team B")
                        and teams.setdefault(p["id"], p["team"]) != p["team"]
                    ):
                        raise ValueError(f"{name} track changes teams")
                if f["owner"] is not None and (
                    not contact_hit(f)
                    or not f["on_ball"]
                    or f["on_ball"]["player_id"] != f["owner"]
                ):
                    raise ValueError(f"{name} unsupported possession")
            last = {}
            for slot, a, b in sorted((n, a, b) for (n, _), (a, b) in spans.items()):
                if last.get(slot, -1) >= a:
                    raise ValueError(f"{name} number reused inside track lifetime")
                last[slot] = b
            for key, number in roster.items():
                if teams.get(int(key)) != ("Team A" if number <= 11 else "Team B"):
                    raise ValueError(f"{name} roster assigned across kits")
            if (
                returns != summary["predicted_returns"]
                or len(sources) != summary["source_tracks"]
                or len(ids) != summary["tracks"]
                or sum(v <= 3 for v in ids.values()) != summary["short_tracks"]
            ):
                raise ValueError(f"{name} track counts disagree")
            for e in summary["clip_stats"]["events"]:
                if e["kind"] == "shot":
                    continue
                start, end = frames[e["start"]], frames[e["end"]]
                if "observed_frames" in e:
                    observed = [
                        row["frame"]
                        for row in frames[e["start"] : e["end"] + 1]
                        if contact_hit(row)
                    ]
                    if (
                        len(observed) != e["observed_frames"]
                        or max((y - x - 1 for x, y in pairwise(observed)), default=-1)
                        != e["max_gap"]
                    ):
                        raise ValueError(f"{name} inconsistent pass evidence")
                if (
                    e["player_id"] == e["receiver_id"]
                    or start["owner"] != e["player_id"]
                    or not contact_hit(end)
                    or end["owner"] != e["receiver_id"]
                    or not any(p["id"] == e["receiver_id"] for p in end["players"])
                ):
                    raise ValueError(f"{name} invalid transfer endpoints")
            counts.update(
                roster_players=len(slots),
                predicted_returns=returns,
                identity_links=summary["identity_links"],
                interceptions=sum(
                    e["kind"] == "intercepted" for e in summary["clip_stats"]["events"]
                ),
            )
        replay = {
            "frames": [
                dict(f, players=[dict(p) for p in f["players"]]) for f in frames
            ],
            "summary": {},
        }
        preview = (
            root / "video.mp4" if summary["clip_stats"].get("visual_review") else None
        )
        apply_possession(replay, clip, preview=preview)
        if any(
            f.get("on_ball") != other["on_ball"]
            or f.get("shot_view") != other.get("shot_view")
            or f.get("penalty_mark") != other.get("penalty_mark")
            or contact_hit(f) != contact_hit(other)
            or f["players"] != other["players"]
            or f["control"] != other["control"]
            or f["owner"] != other["owner"]
            for f, other in zip(frames, replay["frames"], strict=True)
        ) or any(summary[k] != v for k, v in replay["summary"].items()):
            raise ValueError("Metric possession replay mismatch")
        counts.update(
            shots=sum(e["kind"] == "shot" for e in summary["clip_stats"]["events"]),
            goal_candidates=sum(
                bool(e.get("goal_candidate")) for e in summary["clip_stats"]["events"]
            ),
            penalty_mark_frames=sum(bool(f.get("penalty_mark")) for f in frames),
            retained=sum(f["control"]["attribution"] == "retained" for f in frames),
            completed=sum(
                t["confirmed_passes"] for t in summary["team_possession"].values()
            ),
        )
    counts.update(
        kalman_observed=summary["kalman_observed"],
        tracks=summary["tracks"],
        spells=len(summary["spells"]),
    )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ball-report",
        action="store_true",
        help="Read saved tracks and score ball centers without rewriting or replaying exports",
    )
    args = parser.parse_args()
    results = {}
    totals = Counter()
    for name, group, clip in clips():
        if args.ball_report:
            counts, misses = ball_report(_read_export(name, clip)["frames"], clip)
            print(name, dict(counts), "missed frames", misses)
            totals.update(counts)
            continue
        result = verify(name, clip)
        print(name, dict(result), flush=True)
        results[name] = {"group": group, **result}
        totals.update(result)
    if args.ball_report:
        print("Development totals", dict(totals))
        return
    atomic(LIBRARY / "verified.json", {"totals": totals, "clips": results})
    print("All clips verified", dict(totals))


if __name__ == "__main__":
    main()
