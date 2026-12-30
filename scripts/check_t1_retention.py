"""Simulate camera absences on existing tracks. IDs are proxies, not human labels."""

import argparse
import json
from collections import Counter

from scripts.t1_rebuild_match import BASE, CLIP, read
from src.vision.t1_retention import KitEncoder, appearance, collect, match


def switches(frames, r):
    """Flag isolated, reciprocal nearest-foot ID changes, independent of the repair code."""
    import numpy as np
    from scipy.spatial.distance import cdist

    prev = None
    last = None
    for f in frames:
        i = f["frame"]
        A = {p["id"]: p for p in f["players"] if p["team"] in ("Team A", "Team B")}
        if prev and i == last + 1 and not f.get("cut") and A:
            pan = np.array(f.get("field_pan", f["pan"]))
            ia = list(prev)
            ib = list(A)
            dist = cdist(
                [prev[k]["foot"] for k in ia], [A[k]["foot"] - pan for k in ib]
            )
            for h, k in enumerate(ia):
                if k in A:
                    continue
                j = dist[h].argmin()
                b = ib[j]
                if b in prev or h != dist[:, j].argmin():
                    continue
                p, q = prev[k], A[b]
                height = p["box"][3]
                if (
                    p["team"] != q["team"]
                    or not 0.75 * height < q["box"][3] < 1.33 * height
                ):
                    continue
                if (
                    dist[h, j] < 0.2 * height
                    and sum(dist[h] < 0.4 * height) == 1
                    and sum(dist[:, j] < 0.4 * height) == 1
                ):
                    yield (i, k, b, r.get(str(k)), r.get(str(b)))
        prev = A
        last = i


def audit():
    from scripts.prepare_t1_library import LIBRARY

    for group in ("before-position-retention", "library"):
        folder = LIBRARY.parent / group
        sums = Counter()
        for clip in json.loads((LIBRARY / "index.json").read_text()):
            long = clip["group"] == "Full match"
            path = folder / clip["id"]
            if long:
                if group == "library":
                    path = path / "fusion"
                pages = json.loads((path / "index.json").read_text())["pages"]
                frames = (f for a, _ in pages for f in read(path / f"{a}.gz")["frames"])
            else:
                frames = json.loads((path / "tracks.json").read_text())["frames"]
            summary = json.loads((path / "ready.json").read_text())["summary"]
            flags = list(switches(frames, summary["roster"]))
            changed = sum(a != b for _, _, _, a, b in flags)
            sums["match" if long else "short"] += len(flags)
            sums["match_display" if long else "short_display"] += changed
            print(group, clip["id"], len(flags), changed, flush=True)
        print(group, sums, flush=True)


def interrupted_paths():
    """Reassign one known run to a fresh ID. Leave surrounding teammates untouched."""
    from scripts.prepare_t1_library import LIBRARY
    from src.vision.t1_persistence import stable_paths
    from src.vision.t1_teams import TEAMS

    folder = LIBRARY.parent / "before-position-retention" / CLIP["recording_id"]
    pages = json.loads((folder / "index.json").read_text())["pages"]
    stats = Counter()
    for page_id, (a, _) in enumerate(pages):
        if page_id % 3 == 0:
            continue
        frames = read(folder / f"{a}.gz")["frames"]
        for start in range(0, len(frames) - 49, 50):
            rows = frames[start : start + 50]
            if any(not f["eligible"] or f.get("cut") for f in rows):
                continue
            eligible = set.intersection(
                *(
                    {
                        p["id"]
                        for p in f["players"]
                        if p["team"] in TEAMS and not p.get("keeper_team")
                    }
                    for f in rows
                )
            )
            if not eligible:
                continue
            # Vary the target, fragment length and dropped boundary boxes
            # deterministically, including players in crowded areas.
            n = stats["windows"]
            target = sorted(eligible)[n % len(eligible)]
            length = (1, 5, 15)[n % 3]
            middle = range(15, 15 + length)
            missing = (14, 15 + length) if n % 2 else ()
            trial = []
            for i, f in enumerate(rows):
                players = [
                    dict(p, id=-1) if p["id"] == target and i in middle else p
                    for p in f["players"]
                    if i not in missing or p["id"] != target
                ]
                trial.append(dict(f, players=players))
            counts = Counter(p["id"] for f in trial for p in f["players"])
            changes = stable_paths(trial, CLIP, counts, set())
            recovered = [changes.get((i, -1)) for i in middle]
            stats["windows"] += 1
            stats["correct"] += all(k == target for k in recovered)
            stats["conflict"] += any(k not in (None, target) for k in recovered)
            if missing:
                stats["with_dropout"] += 1
                stats["recovered_with_dropout"] += all(k == target for k in recovered)
    print(stats)


def benchmark(step, start, comparison=False):
    clip = CLIP
    folder = BASE.parents[2] / "before-retention" / clip["recording_id"]
    if not folder.exists():
        folder = BASE.parent / "fusion"
    if "returns" in json.loads((folder / "ready.json").read_text())["summary"]:
        raise ValueError("This check needs the unlinked reference timeline")
    data = json.loads((folder / "index.json").read_text())

    fps = round(clip["fps"])
    cases = []
    all_tracks = {}
    for page_id, (a, _) in enumerate(data["pages"][start::step], 0):
        if comparison and (start + page_id * step) % 3 == 0:
            continue
        frames = read(folder / f"{a}.gz")["frames"]
        for seconds in (1, 3, 5):
            span = (seconds + 2) * fps
            for offset in range(fps, len(frames) - span, fps):
                rows = frames[offset : offset + span]
                if any(not r["eligible"] or r.get("cut") for r in rows):
                    continue
                left, right = rows[:fps], rows[-fps:]
                shared = set.intersection(
                    *({p["id"] for p in f["players"]} for f in rows)
                )
                if len(shared) < 4:
                    continue
                identifiers = {}
                observed = []
                for k, part in enumerate((left, right)):
                    for f in part:
                        players = []
                        for p in f["players"]:
                            pid = identifiers.setdefault(
                                (k, p["id"]), len(identifiers) + 1
                            )
                            players.append(dict(p, id=pid))
                        observed.append(
                            dict(f, players=players, cut=k == 1 and f is right[0])
                        )
                tracks = collect(observed, clip)
                for t in tracks.values():
                    all_tracks[len(all_tracks) + 1] = t
                cases.append(
                    (seconds, tracks, {v: k for k, v in identifiers.items()}, shared)
                )
                break
    appearance(all_tracks, clip, folder / "video.mp4", KitEncoder())
    for position in (False, True):
        print("Position" if position else "Previous")
        compare(cases, clip, position)


def compare(cases, clip, position):
    stats = {s: Counter() for s in (1, 3, 5)}
    for seconds, tracks, truth, shared in cases:
        aliases, _ = match(tracks, clip, [], position=position)
        stat = stats[seconds]
        stat.update(windows=1, continuous=len(shared))
        for new, old in aliases.items():
            if truth[new][0] == truth[old][0]:
                stat["within_shot"] += 1
                continue
            if truth[new][1] == truth[old][1]:
                stat["agreement"] += 1
                if truth[new][1] in shared:
                    stat["continuous_rejoined"] += 1
            else:
                stat["disagreement"] += 1
                if truth[new][1] in shared or truth[old][1] in shared:
                    stat["continuous_conflict"] += 1
    print(stats)
    print("Total", sum(stats.values(), Counter()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--switches", action="store_true", help="Compare rapid handoffs on disk"
    )
    parser.add_argument(
        "--interruptions",
        action="store_true",
        help="Test injected ID changes on comparison pages",
    )
    parser.add_argument(
        "--comparison-pages", action="store_true", help="Exclude development pages"
    )
    args = parser.parse_args()
    if args.switches:
        audit()
    elif args.interruptions:
        interrupted_paths()
    else:
        benchmark(args.step, args.start, args.comparison_pages)
