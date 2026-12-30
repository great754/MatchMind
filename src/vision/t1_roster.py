"""Bound the full-match display roster without merging unrelated sightings."""

from collections import Counter, defaultdict
from heapq import heappop, heappush

from src.vision.t1_teams import TEAMS


def allocate(intervals, weights, preferred, partners, first):
    """Colour overlapping lifetimes, keeping every linked track on one number.

    Reserve numbers across actual returns. Reusing a free number does not
    establish an identity link.
    """
    neighbours = {k: set(partners.get(k, ())) & weights.keys() for k in weights}
    live = set()
    for k in sorted(weights, key=lambda x: intervals[x][0]):
        start = intervals[k][0]
        live = {other for other in live if intervals[other][1] >= start}
        neighbours[k].update(live)
        for other in live:
            neighbours[other].add(k)
        live.add(k)
    slots = range(first, first + 11)
    result = {}
    used = defaultdict(set)
    queue = []

    def enqueue(k):
        heappush(queue, (-len(used[k]), *weights[k], -len(neighbours[k]), k))

    for k in weights:
        enqueue(k)
    while queue:
        k = heappop(queue)[-1]
        if k in result:
            continue
        choices = [n for n in slots if n not in used[k]]
        if not choices:
            continue
        # Preserve established labels when possible. Leave free colours
        # for neighbours that already had a number in the previous export.
        demand = Counter(
            preferred.get(str(j)) for j in neighbours[k] if j not in result
        )
        choice = min(choices, key=lambda n: (n != preferred.get(str(k)), demand[n], n))
        result[k] = choice
        for j in neighbours[k]:
            if j not in result and choice not in used[j]:
                used[j].add(choice)
                enqueue(j)
    return {str(k): v for k, v in result.items()}


class MatchRoster:
    """Collect a whole match, including gaps inside reconnected tracks."""

    def __init__(self):
        self.intervals = {}
        self.votes = defaultdict(Counter)
        self.keepers = set()

    def observe(self, frame):
        i = frame["frame"]
        for p in frame["players"]:
            pid = p["id"]
            if p.get("keeper_team"):
                self.keepers.add(pid)
            if p["team"] in TEAMS:
                self.votes[pid][p["team"]] += 1
        for p in (*frame["players"], *frame.get("player_estimates", ())):
            span = self.intervals.setdefault(p["id"], [i, i])
            span[1] = i

    def assign(self, summary, preferred=None, participants=()):
        partners = defaultdict(set)
        priority = set(participants)
        for e in summary["clip_stats"]["events"]:
            a, b = e.get("player_id"), e.get("receiver_id")
            priority.update((a, b))
            if a is not None and b is not None:
                partners[a].add(b)
                partners[b].add(a)
        returns = {r["id"] for r in summary.get("returns", ())}
        roster = {}
        numbered = 0
        for side, team in enumerate(TEAMS):
            weights = {
                k: (
                    k not in priority,
                    k not in returns,
                    str(k) not in (preferred or {}),
                    -votes[team],
                )
                for k, votes in self.votes.items()
                if len(votes) == 1 and votes[team] and k not in self.keepers
            }
            assigned = allocate(
                self.intervals, weights, preferred or {}, partners, 1 + 11 * side
            )
            roster.update(assigned)
            numbered += sum(self.votes[int(k)][team] for k in assigned)
        summary["roster"] = roster
        summary["keeper_ids"] = sorted(self.keepers)
        summary["numbering"] = {
            "team_boxes": sum(sum(v.values()) for v in self.votes.values()),
            "numbered_boxes": numbered,
            "slots": len(set(roster.values())),
            "linked_returns_numbered": sum(
                str(r["id"]) in roster for r in summary.get("returns", ())
            ),
        }
