"""A teacher that changes over time. Its repo holds every revision the competition has used
and a schedule file (chain.toml [teachers.<family>] schedule) that says which one is in force:

    {"schema": "ingot-teacher-schedule-1",
     "heads": [{"revision": "<commit of the repo>", "active_from": "2026-12-17T12:00:00Z", ...}]}

The head in force at a time is the latest whose active_from has passed; one with a later
active_from is the next, published ahead so that miners can prepare for it. An eval is scored
against the head in force when it is claimed. A teacher without a schedule is its one pinned
revision."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import Teacher

SCHEMA = "ingot-teacher-schedule-1"
# When a new head may come into force: these weekdays (Monday 0) at HOUR UTC, published NOTICE_H
# hours ahead. The mirror keeps to it and the site counts down to it.
WEEKDAYS = (0, 3)
HOUR = 12
NOTICE_H = 24.0


@dataclass(frozen=True)
class Head:
    revision: str
    active_from: datetime
    # what the mirror recorded about where the head came from (round, version id, time)
    source: dict[str, Any]


def parse(text: str | bytes) -> list[Head]:
    """The heads of a schedule file in the order they come into force. A file that is not a
    schedule, or names no head, raises ValueError."""
    doc = json.loads(text)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} file")
    heads = []
    for row in doc.get("heads") or []:
        revision, at = row.get("revision"), row.get("active_from")
        if not isinstance(revision, str) or len(revision) != 40 or not isinstance(at, str):
            raise ValueError("a head needs a 40-character revision and an active_from time")
        when = datetime.fromisoformat(at.replace("Z", "+00:00"))
        if when.tzinfo is None:
            raise ValueError(f"active_from {at} has no time zone")
        rest = {k: v for k, v in row.items() if k not in ("revision", "active_from")}
        heads.append(Head(revision, when.astimezone(UTC), rest))
    if not heads:
        raise ValueError("the schedule names no head")
    return sorted(heads, key=lambda h: h.active_from)


def in_force(heads: list[Head], now: datetime) -> Head:
    """The head whose turn it is at `now`; before the first one's time, ValueError."""
    past = [h for h in heads if h.active_from <= now]
    if not past:
        raise ValueError(f"no head is in force yet (the first from {heads[0].active_from})")
    return past[-1]


def upcoming(heads: list[Head], now: datetime) -> Head | None:
    """The head published for later, if any."""
    later = [h for h in heads if h.active_from > now]
    return later[0] if later else None


def read(teacher: Teacher, *, hub_file: Any = None) -> list[Head]:
    """The schedule of a scheduled teacher, fetched from its repo."""
    if teacher.schedule is None:
        raise ValueError(f"{teacher.repo} has no schedule")
    if hub_file is None:
        from common.models import hub_file
    return parse(Path(hub_file(teacher.repo, teacher.schedule, teacher.revision)).read_bytes())


def resolve(teacher: Teacher, now: datetime | None = None, *, hub_file: Any = None) -> Teacher:
    """The teacher pinned to one revision: itself, or for a scheduled one the head in force."""
    if teacher.schedule is None:
        return teacher
    head = in_force(read(teacher, hub_file=hub_file), now or datetime.now(UTC))
    return replace(teacher, revision=head.revision, schedule=None)


def next_slot(now: datetime, weekdays: tuple[int, ...], hour: int) -> datetime:
    """The next time a head may come into force: `hour` UTC on one of `weekdays` (Monday 0),
    strictly after `now`."""
    from datetime import timedelta

    day = now.astimezone(UTC).replace(hour=hour, minute=0, second=0, microsecond=0)
    for ahead in range(8):
        slot = day + timedelta(days=ahead)
        if slot > now and slot.weekday() in weekdays:
            return slot
    raise ValueError("no weekday to rotate on")


def due(
    heads: list[Head],
    now: datetime,
    source_version: str,
    *,
    weekdays: tuple[int, ...],
    hour: int,
    notice_h: float,
) -> datetime | None:
    """When the source's head `source_version` should come into force, or None when there is
    nothing to publish now. A first head is in force at once. A later one is published within
    `notice_h` hours before the next slot, once a slot, and only if the source has moved on
    from the newest head of the schedule."""
    if not heads:
        return now
    slot = next_slot(now, weekdays, hour)
    newest = heads[-1]
    if (slot - now).total_seconds() > notice_h * 3600:
        return None
    if newest.active_from >= slot or newest.source.get("source_version") == source_version:
        return None
    return slot


def document(heads: list[Head], **about: Any) -> str:
    """The schedule file for `heads`; `about` is written beside them (where they come from)."""
    rows = [
        {
            "revision": h.revision,
            "active_from": h.active_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
            **h.source,
        }
        for h in sorted(heads, key=lambda h: h.active_from)
    ]
    return json.dumps({"schema": SCHEMA, **about, "heads": rows}, indent=2) + "\n"


def describe(heads: list[Head], now: datetime) -> dict[str, Any]:
    """What a page says about a schedule: the head in force, the one published for later (or
    None) and the next time a head may change."""

    def row(h: Head) -> dict[str, Any]:
        return {
            "revision": h.revision,
            "active_from": h.active_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "round": h.source.get("source_round"),
        }

    later = upcoming(heads, now)
    return {
        "in_force": row(in_force(heads, now)),
        "next": row(later) if later else None,
        "next_slot": next_slot(now, WEEKDAYS, HOUR).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notice_hours": NOTICE_H,
    }
