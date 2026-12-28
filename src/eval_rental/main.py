"""Reconcile one durable rental with Lium. Dry runs never construct a provider client."""

import json
import subprocess
import time
from datetime import UTC, datetime
from uuid import uuid4

from loguru import logger as log

from common import db
from common.config import Settings, r2_settings, settings
from common.loop import forever
from eval_rental import config
from eval_rental.bank import check_bank
from eval_rental.observe import Observer, Rental
from eval_rental.pod import DEAD, Box, Pod, provider_time
from eval_rental.telemetry import Axiom


def _estimate(row: db.Row, end: datetime) -> db.Row:
    start = row["provider_created_at"] or row["created_at"]
    seconds = max(0.0, (end - start).total_seconds())
    return {
        "estimated_seconds": seconds,
        "estimated_usd": seconds * row["price"] / 3600 if row["price"] else None,
    }


class Controller:
    def __init__(self, s: Settings, box: Box) -> None:
        self.s = s
        self.box = box
        self.tunnel: subprocess.Popen[bytes] | None = None
        self.next_check = 0.0
        self.next_billing = 0.0

    def close(self) -> None:
        if self.tunnel is not None:
            self.tunnel.terminate()
            self.tunnel.wait(timeout=10)
            self.tunnel = None

    def run_once(self, conn: db.Conn, sample: db.Row) -> db.Row:
        result = self._reconcile(conn, sample)
        # Timestamp observations before potentially slow ledger calls or telemetry delivery.
        result.setdefault("_time", datetime.now(UTC).isoformat())
        return result

    def _reconcile(self, conn: db.Conn, sample: db.Row) -> db.Row:
        # A session lock covers provider calls without holding a transaction across the network.
        if not db.one(conn, "SELECT pg_try_advisory_lock(97001) AS held")["held"]:
            return {"action": "standby"}
        try:
            return self._step(conn, sample)
        finally:
            conn.execute("SELECT pg_advisory_unlock(97001)")

    def _step(self, conn: db.Conn, sample: db.Row) -> db.Row:
        row = conn.execute("SELECT * FROM eval_rentals WHERE removed_at IS NULL").fetchone()
        if not row:
            self.close()
            if sample["maintenance"] or not sample["family"]:
                return {"action": "maintenance" if sample["maintenance"] else "off"}
            return self._rent(conn, sample["family"])

        name = row["pod"]
        now = datetime.now(UTC)
        age = (now - row["created_at"]).total_seconds()
        result = {"pod": name, "age_s": age, "action": row["state"].lower()}
        if row["provider_id"]:
            result.update(_estimate(row, row["missing_since"] or now))
        state = row["state"]
        if state in ("RENTING", "RUNNING"):
            rental = Rental(row["created_at"], row["idle_since"])
            action = rental.decide(now, bool(sample["family"]))
            if action == "release" or sample["maintenance"] or age >= config.DRAIN_S:
                # This update waits for any managed claim in progress and fences later claims.
                conn.execute("UPDATE eval_rentals SET state='DRAINING' WHERE pod=%s", (name,))
                state = "DRAINING"
            elif rental.idle_since != row["idle_since"]:
                conn.execute(
                    "UPDATE eval_rentals SET idle_since=%s WHERE pod=%s", (rental.idle_since, name)
                )
            result["action"] = action
        if state == "DRAINING":
            result["action"] = "draining"
            active = conn.execute(
                "SELECT 1 FROM submissions WHERE state IN ('VALIDATING','DEDUPING','EVALUATING')"
                " AND lease_until > now() LIMIT 1"
            ).fetchone()
            if not active:
                self._stop(conn, name)
                state = "REMOVING"
        if time.monotonic() < self.next_check:
            return result
        self.next_check = time.monotonic() + config.RECONCILE_S
        pod = self.box.find(name, row["provider_id"])
        if pod is None:
            missing = row["missing_since"]
            overdue = missing is not None and (now - missing).total_seconds() >= config.GONE_S
            # A missing listing alone must not release a live worker's lease.
            if row["provider_id"] and (state == "REMOVING" or overdue):
                record = self.box.record(row["provider_id"])
                if record and record["removed"]:
                    return self._closed(conn, row, state != "REMOVING", record)
                # Restricted keys lose the record on deletion. Require two successful listings
                # plus either an exact removal receipt or an elapsed provider deadline.
                expired = row["provider_deadline"] and now >= row["provider_deadline"]
                if record is None and overdue and (row["removal_ack_at"] or expired):
                    return self._closed(conn, row, state != "REMOVING")
            elif overdue and not row["provider_id"]:
                return self._closed(conn, row, True)
            if row["missing_since"] is None:
                conn.execute("UPDATE eval_rentals SET missing_since=now() WHERE pod=%s", (name,))
            return {**result, "action": "missing"}
        if pod.name != name or (row["provider_id"] and pod.id != row["provider_id"]):
            raise RuntimeError("rental identity changed")
        self._record_pod(conn, pod)
        if state == "REMOVING":
            if pod.status != "DELETING":
                self.box.remove(pod)
                conn.execute("UPDATE eval_rentals SET removal_ack_at=now() WHERE pod=%s", (name,))
            return {**result, "action": "removing"}
        if pod.status in DEAD or not pod.deadline:
            return self._stop(conn, name, "pod dead or missing provider TTL")
        # Bound failed bootstrap even if SSH or package installation never recovers.
        if (
            age > config.RENT_S
            and not conn.execute(
                "SELECT 1 FROM workers WHERE name=%s", (f"eval_service@{name}",)
            ).fetchone()
        ):
            return self._stop(conn, name, "bootstrap timeout")
        last = db.one(
            conn,
            "SELECT max(created_at) AS at FROM events WHERE worker = ANY(%s)",
            ([f"{service}@{name}" for service in config.SERVICES],),
        )["at"]
        quiet = (now - (last or row["created_at"])).total_seconds()
        if (
            quiet > config.STALL_S
            and not conn.execute(
                "SELECT 1 FROM submissions WHERE state='EVALUATING' AND lease_until > now()"
            ).fetchone()
        ):
            return self._stop(conn, name, "no claims before stall deadline")
        if not pod.ssh:
            return result
        if state == "RENTING":
            return self._launch(conn, pod, row["family"])
        self._forward(pod)
        report = self.box.sh(
            pod,
            f"cat {config.POD_RUN}/status; echo;"
            " nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits",
            timeout=30,
        ).splitlines()
        phase = report[0].split()
        if phase and phase[0] == "done":
            return self._stop(conn, name, "worker or bootstrap exited")
        if phase and phase[0] in ("setup", "compile", "tunnel", "dataset", "teacher", "ready"):
            result["phase"] = phase[0]
            if phase[0] == "ready" and len(phase) == 2:
                result["teacher_start_s"] = float(phase[1])
        usage = [int(x) for x in report[1:] if x.isdigit()]
        if len(usage) == config.GPU_COUNT:
            result["gpu_busy_pct"] = sum(usage) / len(usage)
        return result

    def _rent(self, conn: db.Conn, family: str) -> db.Row:
        if time.monotonic() < self.next_check:
            return {"action": "waiting"}
        self.next_check = time.monotonic() + config.RECONCILE_S
        held = conn.execute(
            "SELECT 1 FROM workers WHERE service = ANY(%s)"
            " AND state <> 'OFFLINE' AND last_heartbeat_at > now() - make_interval(secs => %s)"
            " UNION ALL SELECT 1 FROM submissions WHERE lease_until > now()"
            " AND state IN ('VALIDATING','DEDUPING','EVALUATING') LIMIT 1",
            (config.SERVICES, db.WORKER_STALE_S),
        ).fetchone()
        if held:
            return {"action": "other_workers"}
        counts = db.one(
            conn,
            "SELECT count(*) AS rents, count(error) AS failures FROM eval_rentals"
            " WHERE created_at > now() - interval '1 hour'",
        )
        if (
            counts["rents"] >= config.MAX_RENTS_PER_HOUR
            or counts["failures"] >= config.MAX_FAILURES_PER_HOUR
        ):
            return {"action": "rate_limited"}
        held = self._failure_hold(conn, family)
        if held:
            # the next family with work waiting gets the box; none: wait out the hold
            free = [f for f in self._waiting(conn) if not self._failure_hold(conn, f)]
            if not free:
                return {"action": "failure_hold", **held}
            family = free[0]
        check_bank(self.s)
        node = self.box.offer()
        if not node:
            return {"action": "no_offer"}
        name = f"{config.POD_NAME}-{uuid4().hex[:12]}"
        # Commit the unique name before up: even a timeout can leave a billable pod.
        inserted = conn.execute(
            "INSERT INTO eval_rentals (pod,family,state)"
            " SELECT %s,%s,'RENTING' FROM eval_control WHERE NOT maintenance FOR SHARE",
            (name, family),
        )
        if not inserted.rowcount:
            return {"action": "maintenance"}
        started = time.monotonic()
        pod = self.box.rent(name, node)
        if pod.name != name:
            raise RuntimeError("unexpected pod name")
        self._record_pod(conn, pod)
        result = self._launch(conn, pod, family)
        result["node"] = node
        result["provision_s"] = time.monotonic() - started
        return result

    def _record_pod(self, conn: db.Conn, pod: Pod) -> None:
        conn.execute(
            "UPDATE eval_rentals SET provider_id=%s, price=coalesce(price,%s), missing_since=NULL,"
            " provider_created_at=coalesce(provider_created_at,%s), provider_deadline=%s"
            " WHERE pod=%s",
            (pod.id, pod.price if pod.price > 0 else None, pod.created_at, pod.deadline, pod.name),
        )

    def _failure_hold(self, conn: db.Conn, family: str) -> db.Row | None:
        """The hold on a family whose newest rentals all failed, config.MAX_CONSECUTIVE_FAILURES
        in a row, until config.FAILURE_HOLD_S after the last of them; None when it may rent.
        Rentals from before eval_control.failures_cleared_at do not count."""
        last = db.one(
            conn,
            "WITH newest AS ("
            " SELECT error, coalesce(removed_at, created_at) AS ended FROM eval_rentals"
            " WHERE family = %s AND created_at > coalesce("
            "  (SELECT failures_cleared_at FROM eval_control), '-infinity')"
            " ORDER BY created_at DESC LIMIT %s)"
            " SELECT count(*) AS rentals, count(error) AS failures,"
            " extract(epoch FROM now() - max(ended))::float AS since_s,"
            " (array_agg(error ORDER BY ended DESC))[1] AS error FROM newest",
            (family, config.MAX_CONSECUTIVE_FAILURES),
        )
        if (
            last["rentals"] < config.MAX_CONSECUTIVE_FAILURES
            or last["failures"] < last["rentals"]
            or last["since_s"] >= config.FAILURE_HOLD_S
        ):
            return None
        return {
            "held_family": family,
            "held_s": config.FAILURE_HOLD_S - last["since_s"],
            "held_for": last["error"],
        }

    def _waiting(self, conn: db.Conn) -> list[str]:
        """Families with work waiting, the longest wait first: the observer's demand, per family."""
        rows = conn.execute(
            "SELECT family FROM ("
            " SELECT family, created_at AS at FROM submissions WHERE state IN"
            "  ('SUBMITTED','VALIDATING','VALID','DEDUPING','UNIQUE','EVALUATING')"
            " UNION ALL SELECT family, updated_at FROM private_registrations"
            "  WHERE state IN ('READY','REVOKED') OR (state = 'CREDENTIALED'"
            "   AND upload_progress_at > now() - make_interval(secs => %s))"
            ") work WHERE family IS NOT NULL GROUP BY family ORDER BY min(at)",
            (config.UPLOAD_IDLE_S,),
        ).fetchall()
        return [r["family"] for r in rows]

    def _forward(self, pod: Pod) -> None:
        if self.tunnel is None or self.tunnel.poll() is not None:
            self.tunnel = self.box.forward(pod, (self.s.postgres_port, self.s.opensearch_port))

    def _launch(self, conn: db.Conn, pod: Pod, family: str) -> db.Row:
        if not pod.deadline or not 0 < pod.price <= config.MAX_HOURLY_USD:
            return self._stop(conn, pod.name, "unsafe price or missing provider TTL")
        if db.one(conn, "SELECT maintenance FROM eval_control")["maintenance"]:
            return self._stop(conn, pod.name)
        if not pod.ssh:
            return {"pod": pod.name, "action": "waiting_ssh"}
        models = self.box.gpu_models(pod)
        if len(models) != config.GPU_COUNT:
            return self._stop(conn, pod.name, "unexpected GPU count")
        self._forward(pod)
        self.box.launch(pod, family, self.s, r2_settings())
        conn.execute("UPDATE eval_rentals SET state='RUNNING' WHERE pod=%s", (pod.name,))
        return {
            "action": "launch",
            "pod": pod.name,
            "family": family,
            "hourly_usd": pod.price,
            "gpu_count": len(models),
            "gpu_model": ", ".join(sorted(set(models))),
            "template_id": config.TEMPLATE,
        }

    def _stop(self, conn: db.Conn, name: str, reason: str | None = None) -> db.Row:
        conn.execute(
            "UPDATE eval_rentals SET state='REMOVING', error=%s WHERE pod=%s", (reason, name)
        )
        self.next_check = 0
        return {"action": "removing", "pod": name, "error": reason}

    def _closed(self, conn: db.Conn, row: db.Row, lost: bool, record: dict | None = None) -> db.Row:
        self.close()
        removed = provider_time(record.get("removed_at")) if record else None
        # Don't charge the waiting period for confirming an already absent pod.
        end = removed or row["missing_since"]
        with conn.transaction():
            closed = db.one(
                conn,
                "UPDATE eval_rentals SET state='CLOSED', removed_at=coalesce(%s,now()),"
                " error=coalesce(error,%s) WHERE pod=%s RETURNING removed_at",
                (end, "pod lost" if lost else None, row["pod"]),
            )["removed_at"]
            returned = db.release_box(conn, row["pod"])
        self.next_check = 0
        source = "record" if record else "absence"
        if not record and row["provider_id"]:
            source = "ack" if row["removal_ack_at"] else "deadline"
        return {
            "action": "closed",
            "_time": closed.isoformat(),
            "time_source": "lium" if removed else "observed",
            "removal_source": source,
            "pod": row["pod"],
            "removed": row["provider_id"] is not None,
            "returned": returned,
            "lost": lost,
        }

    def bill(self, conn: db.Conn) -> db.Row | None:
        if time.monotonic() < self.next_billing:
            return None
        self.next_billing = time.monotonic() + config.RECONCILE_S
        row = conn.execute(
            "SELECT * FROM eval_rentals WHERE removed_at IS NOT NULL"
            " AND provider_id IS NOT NULL AND charged_usd IS NULL AND estimated_seconds IS NULL"
            " ORDER BY removed_at LIMIT 1"
        ).fetchone()
        if not row:
            return None
        record = self.box.record(row["provider_id"])
        if record is not None and not record["removed"]:
            return None
        if record is None or record.get("total") is None:
            estimate = _estimate(row, row["removed_at"])
            saved = conn.execute(
                "UPDATE eval_rentals SET estimated_usd=%s,estimated_seconds=%s"
                " WHERE pod=%s AND charged_usd IS NULL AND estimated_seconds IS NULL",
                (estimate["estimated_usd"], estimate["estimated_seconds"], row["pod"]),
            )
            if not saved.rowcount:
                return None
            return {
                "event": "billing",
                "_time": row["removed_at"].isoformat(),
                "time_source": "closed",
                "pod": row["pod"],
                "hourly_usd": row["price"],
                **estimate,
                "billing_source": "estimate",
            }
        charge, seconds = float(record["total"]), int(record["billed_seconds"])
        saved = conn.execute(
            "UPDATE eval_rentals SET charged_usd=%s,billed_seconds=%s"
            " WHERE pod=%s AND charged_usd IS NULL AND estimated_seconds IS NULL",
            (charge, seconds, row["pod"]),
        )
        if saved.rowcount:
            # Lium can bill a pod that never reached SSH or emitted a launch event.
            removed = provider_time(record.get("removed_at"))
            return {
                "event": "billing",
                "billing_source": "ledger",
                "_time": (removed or row["removed_at"]).isoformat(),
                "time_source": "lium" if removed else "closed",
                "pod": row["pod"],
                "charged_usd": charge,
                "billed_seconds": seconds,
                "executor_id": record.get("executor_id"),
                "gpu_model": record.get("gpu_name"),
                "gpu_count": record.get("gpu_count"),
            }
        return None


def main() -> None:
    s = settings()
    link = db.Link()
    observer = Observer()
    axiom = Axiom(s)
    if s.rental_live and not all(
        (
            s.lium_api_key,
            s.rental_postgres_user,
            s.rental_postgres_password,
            s.rental_r2_access_key_id,
            s.rental_r2_secret_access_key,
            r2_settings().private_models_bucket_name,
            r2_settings().artifacts_bucket_name,
            r2_settings().endpoint,
        )
    ):
        raise SystemExit("live rentals require Lium, worker database and R2 configuration")
    controller = Controller(s, Box(s)) if s.rental_live else None

    def tick() -> bool:
        conn = link.conn()
        events = observer.run_once(conn)
        if controller:
            try:
                result = controller.run_once(conn, events[0])
                events.append({"event": "rental", **result})
                if bill := controller.bill(conn):
                    events.append(bill)
            except Exception as exc:
                log.error("rental reconciliation failed: {}", type(exc).__name__)
                events.append(
                    dict(
                        event="rental",
                        action="failure",
                        error=type(exc).__name__,
                        _time=datetime.now(UTC).isoformat(),
                    )
                )
        log.info("{}", json.dumps(events))
        axiom.submit(events)
        return False

    def stop() -> None:
        if controller:
            controller.close()
        link.close()

    forever(tick, idle_s=config.POLL_S, on_stop=stop)
