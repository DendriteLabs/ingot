"""One read-only demand snapshot for both live and dry-run decisions."""

from dataclasses import dataclass
from datetime import datetime

from common import db
from common.config import settings
from eval_rental import config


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


class Observer:
    def __init__(self) -> None:
        self.rental = Rental()
        self.previous: datetime | None = None
        self.started: datetime | None = None
        self.seen: set[int] = set()
        self.rented_pod: str | None = None
        self.ready_pod: str | None = None

    def run_once(self, conn: db.Conn) -> list[db.Row]:
        # Demand and transitions must describe the same snapshot, even during a claim.
        with conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return self._sample(conn)

    def _sample(self, conn: db.Conn) -> list[db.Row]:
        sample = db.one(
            conn,
            """
            WITH pending AS (
                SELECT family, created_at FROM submissions WHERE state IN
                    ('SUBMITTED','VALIDATING','VALID','DEDUPING','UNIQUE','EVALUATING')
            ), uploads AS (
                SELECT * FROM private_registrations WHERE state IN ('READY','REVOKED') OR
                    (state = 'CREDENTIALED'
                     AND upload_progress_at > now() - make_interval(secs => %s))
            )
            SELECT now() AS at, (SELECT count(*) FROM pending) AS work,
                coalesce((SELECT family FROM pending ORDER BY created_at LIMIT 1),
                         (SELECT family FROM uploads
                          ORDER BY state = 'CREDENTIALED', updated_at LIMIT 1)) AS family,
                (SELECT maintenance FROM eval_control) AS maintenance,
                count(*) FILTER (WHERE state IN ('READY','REVOKED')) AS ready,
                count(*) FILTER (WHERE state = 'CREDENTIALED') AS uploading,
                coalesce(sum(upload_bytes) FILTER (WHERE state = 'CREDENTIALED'),0)::bigint
                    AS upload_bytes
            FROM uploads
            """,
            (config.UPLOAD_IDLE_S,),
        )
        now = sample.pop("at")
        self.started = self.started or now
        # Overlap polls: transactions allocating consecutive event IDs can commit out of order.
        rows = conn.execute(
            """
            SELECT e.id AS event_id, e.created_at, e.state, e.submission_id::text, s.family,
                   (SELECT r.pod FROM eval_rentals r WHERE r.created_at <= e.created_at
                    AND (r.removed_at IS NULL OR r.removed_at >= e.created_at)
                    ORDER BY r.created_at DESC LIMIT 1) AS pod,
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
        decision = dict(sample, _time=now.isoformat(), event="demand", gap=gap)
        events = []
        if settings().rental_live:
            events.extend(self._milestones(conn))
        else:
            if gap:
                self.rental = Rental()
            decision.update(
                event="dry_run", action=self.rental.decide(now, sample["family"] is not None)
            )
        for row in rows:
            if row["event_id"] in self.seen:
                continue
            at = row.pop("created_at")
            row.update(_time=at.isoformat(), event="pipeline")
            events.append(row)
        self.seen = {row["event_id"] for row in rows}
        self.previous = now
        return [decision, *events]

    def _milestones(self, conn: db.Conn) -> list[db.Row]:
        # A provider-confirmed rent can outlive a failed launch. The worker registers after warmup.
        row = conn.execute(
            "SELECT r.pod, r.family, r.price AS hourly_usd, r.created_at, r.provider_created_at,"
            " w.started_at"
            " FROM eval_rentals r LEFT JOIN workers w ON w.name = 'eval_service@' || r.pod"
            " WHERE r.removed_at IS NULL AND r.provider_id IS NOT NULL"
        ).fetchone()
        if not row:
            return []
        created, ready = row.pop("created_at"), row.pop("started_at")
        rented = row.pop("provider_created_at")
        events = []
        if row["pod"] != self.rented_pod:
            self.rented_pod = row["pod"]
            events.append(
                dict(
                    row,
                    event="rental",
                    action="rented",
                    _time=(rented or created).isoformat(),
                    time_source="lium" if rented else "request",
                )
            )
        if ready and row["pod"] != self.ready_pod:
            self.ready_pod = row["pod"]
            events.append(
                dict(
                    row,
                    event="rental",
                    action="ready",
                    _time=ready.isoformat(),
                    ready_s=(ready - created).total_seconds(),
                )
            )
        return events
