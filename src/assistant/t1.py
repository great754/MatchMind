"""Answer Computer Vision questions from the selected T1 export only."""

import json
import re
from typing import Literal

from pydantic import Field, StrictInt, field_validator

from src.assistant.planner import IntentAndQueryPlanner
from src.query.schema import Closed


class T1Question(Closed):
    question: str = Field(min_length=1, max_length=1500)
    player_id: StrictInt | None = Field(default=None, gt=0)
    frame: StrictInt = Field(ge=0)
    source_sha256: str = Field(min_length=1, max_length=64)
    provider: Literal["auto", "local", "gemini", "microsoft"] = "local"

    @field_validator("question")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Enter a question")
        return value.strip()


def _index(folder, item, stats, player, frame):
    if item["group"] == "Full match":
        path = (
            folder / ("fusion" if stats.get("clean_fusion") else "unified")
            if stats.get("unified")
            else folder
        ) / "sightings.json"
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Invalid sightings path")
        data = json.loads(path.read_text())
        if data["source_sha256"] != item["sha256"]:
            raise ValueError("Stale sightings")
        return data["players"].get(str(player)), data.get("carriers", {}).get(
            str(frame)
        )

    data = json.loads((folder / "tracks.json").read_text())
    rows = data["frames"]
    if (
        data["source_sha256"] != item["sha256"]
        or len(rows) != item["frames"]
        or data["summary"] != stats
        or rows[frame]["frame"] != frame
    ):
        raise ValueError("Stale tracks")
    seen = [
        r["frame"]
        for r in rows
        if player is not None and any(p["id"] == player for p in r["players"])
    ]
    return ([seen[0], seen[-1], len(seen)] if seen else None), rows[frame].get(
        "on_ball"
    )


def _count(n, noun):
    return f"{n} {noun}" + ("" if n == 1 else "es" if noun.endswith("s") else "s")


def answer(folder, item, stats, request):
    fps = item["fps"]
    player = request.player_id
    roster = stats.get("roster")
    sightings, current = _index(folder, item, stats, player, request.frame)
    if player is not None and not sightings:
        raise LookupError("Unknown player")

    def label(pid):
        if pid is None:
            return "Unassigned"
        if pid in stats.get("keeper_ids", []):
            return "Goalkeeper"
        number = roster.get(str(pid)) if roster else None
        if type(number) is int and 1 <= number <= 22:
            return f"Player #{number}"
        return "Unnumbered player"

    def reply(text, moments=(), video=False):
        return {
            "text": text,
            "player_id": player,
            "provider": used,
            "moments": list(moments),
            "video": bool(video and moments),
        }

    def moment(name, start, end):
        return {"label": name, "start": start, "end": end}

    used = "local"
    q = request.question.lower()
    # The visible roster number is not the internal track ID.
    numbers = re.findall(r"(?:#|\bplayer\s+)(\d+)\b", q)
    if numbers and any(label(player) != f"Player #{int(n)}" for n in numbers):
        return reply(
            "Select that player in the video or on the pitch to focus the question."
        )
    if re.search(r"\b(jersey|shirt number|real name|who is this player)\b", q):
        return reply(
            "Team A uses 1–11 and Team B uses 12–22. In a full match a number can be reused after a track ends. I follow your selected track. I don’t have verified names or shirt numbers."
        )
    if re.search(r"\b(coverage|ball detection|ball tracking)\b", q):
        seen = stats["observed"] + stats.get("recovered", 0)
        total = stats["gameplay"]
        if not total:
            return reply("There are no qualifying gameplay frames.")
        return reply(
            f"T1 detected the ball in {seen:,} of {total:,} gameplay frames ({100 * seen / total:.2f}%) before contact filtering. This excludes predicted positions."
        )
    events = stats.get("clip_stats")
    if not events:
        if re.search(
            r"\b(pass\w*|shot\w*|score\w*|goal\w*|possess\w*|intercept\w*|control|tackle\w*)\b",
            q,
        ):
            return reply(
                "This recording has player and ball tracks only. Passes, shots and control haven’t been analyzed."
            )
        if sightings:
            first, last, count = sightings
            return reply(
                f"{label(player)} was visible for {count / fps:.2f} seconds on this track. The player may have other tracks in this recording.",
                [
                    moment("First sighting", first, first),
                    moment("Last sighting", last, last),
                ],
            )
        return reply(
            "Select a player to check sightings or ask about ball coverage. Event analysis is unavailable for this recording."
        )
    if re.search(
        r"\b(who (?:has|had|holds|is on|controls)|on the ball|right now|at this (?:frame|moment))\b",
        q,
    ) and re.search(r"\b(ball|control|possession|carrier)\b", q):
        if not current:
            return reply("I can’t identify a player in control at this frame.")
        pid = current["player_id"]
        if player is not None and pid != player:
            return reply(f"I don’t see {label(player)} in control at this frame.")
        state = (
            "has control"
            if current["basis"] == "control"
            else "is the likely carrier, with uncertain control"
        )
        return reply(
            f"{label(pid)} {state} at {request.frame / fps:.2f}s.",
            [moment("Current frame", request.frame, request.frame)],
        )
    ref = f"track:{player}" if player is not None else None
    plan, _, used, _ = IntentAndQueryPlanner().plan(
        request.question,
        players=[ref] if ref else [],
        provider=request.provider,
        roster=[{"player_ref": ref, "label": label(player)}] if ref else [],
        match_context={
            "source": "t1",
            "duration_seconds": item["frames"] / fps,
            "capabilities": [
                "estimated passes, receptions and interceptions",
                "direct control time",
                "shot and goal candidates",
                "track visibility",
                "ball coverage",
                "playback",
            ],
        },
    )
    if plan.operation == "score":
        return reply(
            "I can show possible goals from the footage. A camera view alone can’t establish an official score."
        )
    if (
        plan.operation in {"unsupported", "sprint", "pass_rank", "compare", "explain"}
        or plan.period
        or set(plan.actions) - {"pass", "shot", "goal", "reception", "interception"}
        or plan.metric in {"speed", "distance", "difficulty", "tackles"}
        or re.search(
            r"\b(assists?|xg|offside|tackles?|dribbles?|speed|sprint\w*|distance)\b", q
        )
    ):
        return reply(
            "I don’t have reliable evidence for that in T1. Try passes, receptions, control time or shots."
        )
    team = {"left": "Team A", "right": "Team B"}.get(plan.team)
    if team and player is not None:
        return reply("Clear player focus to ask about a whole team.")
    scope = (
        label(player)
        if player is not None
        else team or ("This match" if stats.get("unified") else "This clip")
    )
    start = (plan.start or 0) * fps
    stop = plan.end * fps if plan.end is not None else item["frames"] - 1
    if start > stop or start >= item["frames"]:
        return reply("That time is outside this clip.")

    def involves(pid, side):
        return (player is None or pid == player) and (team is None or team == side)

    selected = []
    attempts = 0
    for e in events["events"]:
        if not start <= e["start"] <= stop:
            continue
        a, b = e["player_id"], e["receiver_id"]
        sender = involves(a, e["team"])
        if e["kind"] == "shot":
            if sender:
                action = "Possible goal" if e.get("goal_candidate") else "Shot"
                selected.append(("shot", e, action + " · " + label(a)))
            continue
        if sender:
            attempts += 1
        if e["kind"] == "completed":
            if sender:
                selected.append(("pass", e, f"{label(a)} → {label(b)}"))
            if involves(b, e["team"]):
                selected.append(("reception", e, f"Received by {label(b)}"))
        elif e["kind"] == "intercepted" and involves(
            b, {"Team A": "Team B", "Team B": "Team A"}.get(e["team"])
        ):
            selected.append(("interception", e, f"Intercepted by {label(b)}"))
    actions = set(plan.actions)
    if re.search(r"\b(receive[ds]?|received passes|passes (?:to|received))\b", q):
        actions.add("reception")
        if not re.search(r"\b(and|sent|made)\b", q):
            actions.discard("pass")
    if not actions and plan.metric in {"shots", "passes"}:
        actions.add("shot" if plan.metric == "shots" else "pass")
    if re.search(r"\b(pass accuracy|completion rate|completed passes)\b", q):
        actions.add("pass")
    control = bool(
        plan.metric == "possession"
        or re.search(r"\b(possession|control|with the ball|had the ball)\b", q)
    )
    profile = plan.operation in {"player_profile", "recap"} or bool(
        re.search(
            r"\b(stats|summary|overview|statistics|actions|highlights|how did .* play|performance|everything)\b",
            q,
        )
    )
    if not actions and not control and not profile:
        return reply(
            "Ask about passes, control, shots or possible goals. Select a player to focus on their actions."
        )
    if profile and not actions and not control:
        actions = {"pass", "interception", "shot", "goal"}
        if player is not None:
            actions.add("reception")
        control = True
    counts = {
        k: sum(kind == k for kind, _, _ in selected)
        for k in ("pass", "reception", "interception", "shot")
    }
    counts["goal"] = sum(
        bool(e.get("goal_candidate")) for kind, e, _ in selected if kind == "shot"
    )
    parts = []
    if "pass" in actions:
        accuracy = f" ({counts['pass'] / attempts:.0%})" if attempts else ""
        parts.append(
            _count(counts["pass"], "estimated completed pass")
            if stats.get("unified")
            else f"{counts['pass']} of {attempts} detected passes completed{accuracy}"
            if attempts
            else "no detected pass attempts"
        )
    for key, noun in (
        ("reception", "reception"),
        ("interception", "interception"),
        ("shot", "shot candidate"),
        ("goal", "possible goal"),
    ):
        if key in actions:
            parts.append(_count(counts[key], noun))
    moments = {}
    for kind, e, name in selected:
        if kind in actions or ("goal" in actions and e.get("goal_candidate")):
            moments.setdefault(
                (e["start"], e["end"]), moment(name, e["start"], e["end"])
            )
    if control:
        spans = [
            (max(lo, int(start)), min(hi, int(stop)))
            for lo, hi, pid in stats["spells"]
            if lo <= stop and hi >= start and (player is None or pid == player)
        ]
        if team:
            if plan.start is not None or plan.end is not None:
                return reply("Team control time is available for the whole clip only.")
            seconds = stats["team_possession"][team]["controlled_seconds"]
        else:
            seconds = sum(hi - lo + 1 for lo, hi in spans) / fps
            if not actions:
                moments.update(
                    {(lo, hi): moment("Control", lo, hi) for lo, hi in spans}
                )
        parts.append(f"{seconds:.2f}s in direct control")
    if (
        player is not None
        and profile
        and sightings
        and plan.start is None
        and plan.end is None
    ):
        parts.append(f"{sightings[2] / fps:.2f}s visible")
    links = list(moments.values())
    if plan.ordinal:
        if plan.ordinal > len(links):
            return reply(
                "There’s no matching moment at that position in this selection."
            )
        links = [links[plan.ordinal - 1]]
    if not parts:
        return reply("Try asking for stats or an action such as passes or shots.")
    note = ""
    if stats.get("unified") and "pass" in actions:
        note = " Missed and incomplete attempts prevent a reliable completion rate."
    return reply(scope + " · " + ", ".join(parts) + "." + note, links, plan.video)
