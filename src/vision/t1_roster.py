"""Bound the full-match display roster without merging unrelated sightings."""

from collections import Counter, defaultdict
from heapq import heappop, heappush

from src.vision.t1_teams import TEAMS


def allocate(intervals, weights, preferred, partners, first, holds=None):
    """Colour overlapping lifetimes, keeping every linked track on one number.

    Reserve numbers across actual returns. Reusing a free number does not
    establish an identity link.
    """
    neighbours = {k: set(partners.get(k, ())) & weights.keys() for k in weights}
    avoid = defaultdict(set)
    pending = {}
    live = set()
    for k in sorted(weights, key=lambda x: intervals[x][0]):
        start = intervals[k][0]
        pending = {other: end for other, end in pending.items() if end >= start}
        for other in pending:
            if intervals[other][1] < start:
                avoid[k].add(other)
                avoid[other].add(k)
        if holds and k in holds:
            pending[k] = holds[k]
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
        held = {result[j] for j in avoid[k] if j in result}
        choice = min(
            choices, key=lambda n: (n in held, n != preferred.get(str(k)), demand[n], n)
        )
        result[k] = choice
        for j in neighbours[k]:
            if j not in result and choice not in used[j]:
                used[j].add(choice)
                enqueue(j)
    return {str(k): v for k, v in result.items()}


class MatchRoster:
    """Collect a whole match, including gaps inside reconnected tracks."""

    def __init__(self, clip=None):
        self.clip = clip
        self.edges = {}
        self.holds = {}
        self.previous = None
        self.intervals = {}
        self.votes = defaultdict(Counter)
        self.keepers = set()

    def observe(self, frame):
        i = frame["frame"]
        if self.clip:
            self._remember_edge(frame)
        for p in frame["players"]:
            pid = p["id"]
            if p.get("keeper_team"):
                self.keepers.add(pid)
            if p["team"] in TEAMS:
                self.votes[pid][p["team"]] += 1
        for p in (*frame["players"], *frame.get("player_estimates", ())):
            span = self.intervals.setdefault(p["id"], [i, i])
            span[1] = i

    def _remember_edge(self, frame):
        """Hold a number during an outward pan. No offscreen box is drawn."""
        i = frame["frame"]
        width = self.clip["width"]
        fps = self.clip["fps"]
        dx = frame.get("field_pan", frame.get("pan", [0, 0]))[0]
        if (
            self.previous != i - 1
            or frame.get("cut")
            or not frame.get("eligible", True)
            or abs(dx) > 0.12 * width
        ):
            self.edges.clear()
        self.previous = i
        visible = {p["id"] for p in frame["players"]}
        for k, (start, side, travel, h) in list(self.edges.items()):
            if k in visible or i - start > round(6 * fps):
                del self.edges[k]
                continue
            travel += dx * side
            if travel < -0.35 * h:
                del self.edges[k]
                continue
            self.edges[k] = (start, side, travel, h)
            if travel > 0.12 * h and sum(self.votes[k].values()) >= max(4, 0.2 * fps):
                self.holds[k] = i
        for p in frame["players"]:
            if p["team"] not in TEAMS or not p.get("box"):
                continue
            x, _, w, h = p["box"]
            side = -1 if x < 0.65 * h else 1 if x + w > width - 0.65 * h else 0
            if side:
                self.edges[p["id"]] = (i, side, 0, h)

    def assign(self, summary, preferred=None, participants=()):
        reserved = 0
        intervals = dict(self.intervals)
        for key, end in self.holds.items():
            if end > self.intervals[key][1]:
                start, last = self.intervals[key]
                intervals[key] = (start, min(end, last + round(3 * self.clip["fps"])))
                reserved += 1
        if self.clip:
            summary["edge_reservations"] = reserved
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
                intervals, weights, preferred or {}, partners, 1 + 11 * side, self.holds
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
