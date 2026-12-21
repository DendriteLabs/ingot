"""Sample demand on the central box. Only the simulated rental changes state."""

import json
from dataclasses import dataclass
from datetime import datetime

from loguru import logger as log

from common import db
from common.config import settings
from common.loop import forever
from eval_shadow import config
from eval_shadow.telemetry import Axiom


@dataclass
class Rental:
    started: datetime | None = None
    idle_since: datetime | None = None

    def decide(self, now: datetime, demand: bool) -> str:
        if demand:
            self.idle_since = None
            if self.started is None:
                self.started = now
                return "rent"
            return "retain"
        if self.started is None:
            return "off"
        self.idle_since = self.idle_since or now
        if (now - self.idle_since).total_seconds() < config.COOLDOWN_S:
            return "cooldown"
        self.started = self.idle_since = None
        return "release"


class Shadow:
    def __init__(self) -> None:
        self.rental = Rental()
        self.previous: datetime | None = None
        self.started: datetime | None = None
        self.seen: set[int] = set()

    def run_once(self, conn: db.Conn) -> list[db.Row]:
        # Demand and transitions must describe the same snapshot, even during a claim.
        with conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return self._sample(conn)

    def _sample(self, conn: db.Conn) -> list[db.Row]:
        sample = db.one(
            conn,
            """
            SELECT now() AS at,
                (SELECT count(*) FROM submissions WHERE state IN
                    ('SUBMITTED','VALIDATING','VALID','DEDUPING','UNIQUE','EVALUATING')) AS work,
                count(*) FILTER (WHERE state IN ('READY','REVOKED')) AS ready,
                count(*) FILTER (WHERE state = 'CREDENTIALED') AS uploading,
                coalesce(sum(upload_bytes) FILTER (WHERE state = 'CREDENTIALED'),0)::bigint
                    AS upload_bytes
            FROM private_registrations
            WHERE state IN ('READY','REVOKED') OR
                (state = 'CREDENTIALED' AND upload_progress_at > now() - make_interval(secs => %s))
            """,
            (config.UPLOAD_IDLE_S,),
        )
        now = sample.pop("at")
        self.started = self.started or now
        # Overlap polls: transactions allocating consecutive event IDs can commit out of order.
        rows = conn.execute(
            """
            SELECT e.id AS event_id, e.created_at, e.state, e.submission_id::text, s.family,
                   extract(epoch FROM e.created_at - s.created_at)::float AS since_submission_s,
                   extract(epoch FROM e.created_at - c.seen_at)::float AS since_ready_s
            FROM events e JOIN submissions s ON s.id = e.submission_id
            LEFT JOIN commits c ON c.hotkey = s.hotkey AND c.block = s.block
                AND c.netuid = %s AND c.kind = 'ready'
            WHERE e.created_at >= %s
              AND e.created_at BETWEEN %s::timestamptz - interval '1 minute' AND %s
            ORDER BY e.id
            """,
            (settings().netuid, self.started, self.previous or now, now),
        ).fetchall()
        elapsed = (now - self.previous).total_seconds() if self.previous else 0.0
        # Don't bill an unobserved database outage to either scenario.
        gap = elapsed > 3 * config.POLL_S or elapsed < 0
        if gap:
            elapsed = 0.0
            self.rental = Rental()
        was_on = self.rental.started is not None
        was_idle = self.rental.idle_since is not None
        demand = bool(sample["work"] or sample["ready"] or sample["uploading"])
        action = self.rental.decide(now, demand)
        baseline = elapsed * config.HOURLY_USD / 3600
        decision = dict(
            sample,
            _time=now.isoformat(),
            event="shadow",
            action=action,
            observed_s=elapsed,
            gap=gap,
            baseline_usd=baseline,
            shadow_usd=baseline if was_on else 0.0,
            cooldown_s=elapsed if was_idle else 0.0,
        )
        events = []
        for row in rows:
            if row["event_id"] in self.seen:
                continue
            at = row.pop("created_at")
            row.update(_time=at.isoformat(), event="pipeline")
            if row["state"] == "SUBMITTED" and row["since_ready_s"] is not None:
                # Only credit time the simulated machine was already rented before ready.
                lead = 0.0
                if self.rental.started:
                    lead = (at - self.rental.started).total_seconds() - row["since_ready_s"]
                row["boot_overlap_s"] = min(float(config.BOOT_S), max(0.0, lead))
            events.append(row)
        self.seen = {row["event_id"] for row in rows}
        self.previous = now
        return [decision, *events]


def main() -> None:
    link = db.Link()
    shadow = Shadow()
    axiom = Axiom(settings())

    def tick() -> bool:
        batch = shadow.run_once(link.conn())
        log.info("{}", json.dumps(batch))
        axiom.submit(batch)
        return False

    forever(tick, idle_s=config.POLL_S, on_stop=link.close)
