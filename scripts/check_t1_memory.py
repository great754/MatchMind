"""Audit edge number reuse and mask short stretches of original ball observations."""

import json
from collections import Counter, defaultdict
from itertools import pairwise
from math import dist
from statistics import median

from scripts.prepare_t1_library import LIBRARY
from scripts.t1_rebuild_match import CLIP, read
from src.vision.t1_carrier import recover_carrier
from src.vision.t1_roster import MatchRoster


def reuses(roster, slots):
    # Measure when a second ID takes a departed player's slot while the
    # camera still points away. Do not count the original ID returning.
    entries = defaultdict(list)
    for k, n in slots.items():
        entries[n].append((roster.intervals[int(k)][0], int(k)))
    counts = Counter()
    for spans in entries.values():
        for (_, k), (start, _) in pairwise(sorted(spans)):
            end = roster.intervals[k][1]
            if end < start <= roster.holds.get(k, -1):
                counts[
                    "within_3s" if start - end <= 3 * roster.clip["fps"] else "later"
                ] += 1
    return counts


def mask(rows, clip, errors):
    """Use previously observed positions as proxy references, never as input."""
    length = round(0.16 * clip["fps"])
    past = round(0.4 * clip["fps"])
    for i in range(past, len(rows) - length, length):
        window = rows[i : i + length]
        if not all(
            f["ball"] and f["eligible"] and not f.get("cut") and "contact_ball" not in f
            for f in window
        ):
            continue
        anchor = rows[i - 1]
        if not anchor["ball"]:
            continue
        test = [dict(f) for f in rows[i - past : i]]
        for f in test:
            for key in ("local", "candidates", "wide", "reverse", "rescan"):
                f.pop(key, None)
        for f in window:
            test.append(
                {
                    k: f[k]
                    for k in ("players", "eligible", "frame", "pan", "field_pan", "cut")
                    if k in f
                }
                | {"ball": None}
            )
        recover_carrier(test, clip, None)
        x, y = anchor["ball"]["center"]
        for f, trial in zip(window, test[past:], strict=True):
            dx, dy = f.get("field_pan", f["pan"])
            x += dx
            y += dy
            if estimate := trial.get("ball_estimate"):
                truth = f["ball"]["center"]
                errors.append((dist([x, y], truth), dist(estimate["center"], truth)))


def audit(folder, clip, full, errors):
    s = json.loads((folder / "ready.json").read_text())["summary"]
    roster = MatchRoster(clip)
    counts = Counter()
    if full:
        index = json.loads((folder / "index.json").read_text())
        pages = (read(folder / f"{a}.gz")["frames"] for a, _ in index["pages"])
    else:
        pages = [json.loads((folder / "tracks.json").read_text())["frames"]]
    for rows in pages:
        for f in rows:
            roster.observe(f)
            peak = f.get("carrier_peak")
            estimate = f.get("ball_estimate")
            if peak or (estimate and estimate.get("carrier_search")):
                assert not (peak and estimate)
                assert (
                    not f["ball"]
                    and not f.get("ball_recovery")
                    and "contact_ball" not in f
                )
                assert f["eligible"] and f.get("owner") is None
                hit = peak or estimate
                assert hit["player_id"] in {p["id"] for p in f["players"]}
                assert hit["anchor"] < f["frame"]
                if full:
                    assert index["flags"][f["frame"]] == ("R" if peak else "I")
                counts["visual" if peak else "inferred"] += 1
        if errors is not None:
            mask(rows, clip, errors)
    for field in ("visual", "inferred"):
        assert counts[field] == s.get("carrier_search", {}).get(field, 0)
    counts.update(reuses(roster, s["roster"]))
    counts.update(
        tracks=s["tracks"],
        returns=len(s.get("returns", [])),
        instances=s["observed"] + s["recovered"] + s["estimated"] + counts["visual"],
    )
    return counts


def main():
    for full in (False, True):
        errors = []
        for old in (True, False):
            total = Counter()
            for clip in json.loads((LIBRARY / "index.json").read_text()):
                if (clip["group"] == "Full match") != full:
                    continue
                folder = (
                    LIBRARY.parent / "before-edge-retention" if old else LIBRARY
                ) / clip["id"]
                if full and not old:
                    folder /= "fusion"
                total.update(
                    audit(folder, CLIP if full else clip, full, None if old else errors)
                )
            print(
                "match" if full else "shorts",
                "before" if old else "after",
                total,
                flush=True,
            )
        if errors:
            print(
                "Masked original observations",
                len(errors),
                "median error in pixels (pan only, carrier)",
                [round(median(col), 2) for col in zip(*errors, strict=True)],
                flush=True,
            )


if __name__ == "__main__":
    main()
