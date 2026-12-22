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
from eval_rental.pod import DEAD, Box, Pod
from eval_rental.telemetry import Axiom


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
        pod = self.box.find(name)
        if pod is None:
            if (
                state == "REMOVING"
                and row["provider_id"]
                and self.box.record(row["provider_id"])["removed"]
            ):
                return self._closed(conn, row, False)
            if row["missing_since"] is None:
                conn.execute("UPDATE eval_rentals SET missing_since=now() WHERE pod=%s", (name,))
            elif (now - row["missing_since"]).total_seconds() >= config.GONE_S:
                # A missing listing alone must not release a live worker's lease.
                if row["provider_id"] and self.box.record(row["provider_id"])["removed"]:
                    return self._closed(conn, row, state != "REMOVING")
                if not row["provider_id"]:
                    return self._closed(conn, row, True)
            return {**result, "action": "missing"}
        if row["provider_id"] and pod.id != row["provider_id"]:
            raise RuntimeError("rental identity changed")
        conn.execute(
            "UPDATE eval_rentals SET provider_id=%s, price=%s, missing_since=NULL WHERE pod=%s",
            (pod.id, pod.price, name),
        )
        if state == "REMOVING":
            if pod.status != "DELETING":
                self.box.remove(pod)
            return {**result, "action": "removing"}
        if pod.status in DEAD or not pod.scheduled:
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
        conn.execute(
            "UPDATE eval_rentals SET provider_id=%s, price=%s WHERE pod=%s",
            (pod.id, pod.price, name),
        )
        result = self._launch(conn, pod, family)
        result["provision_s"] = time.monotonic() - started
        return result

    def _forward(self, pod: Pod) -> None:
        if self.tunnel is None or self.tunnel.poll() is not None:
            self.tunnel = self.box.forward(pod, (self.s.postgres_port, self.s.opensearch_port))

    def _launch(self, conn: db.Conn, pod: Pod, family: str) -> db.Row:
        if not pod.scheduled or not 0 < pod.price <= config.MAX_HOURLY_USD:
            return self._stop(conn, pod.name, "unsafe price or missing provider TTL")
        if db.one(conn, "SELECT maintenance FROM eval_control")["maintenance"]:
            return self._stop(conn, pod.name)
        if not pod.ssh:
            return {"pod": pod.name, "action": "waiting_ssh"}
        if self.box.gpu_count(pod) != config.GPU_COUNT:
            return self._stop(conn, pod.name, "unexpected GPU count")
        self._forward(pod)
        self.box.launch(pod, family, self.s, r2_settings())
        conn.execute("UPDATE eval_rentals SET state='RUNNING' WHERE pod=%s", (pod.name,))
        return {"action": "launch", "pod": pod.name, "hourly_usd": pod.price}

    def _stop(self, conn: db.Conn, name: str, reason: str | None = None) -> db.Row:
        conn.execute(
            "UPDATE eval_rentals SET state='REMOVING', error=%s WHERE pod=%s", (reason, name)
        )
        self.next_check = 0
        return {"action": "removing", "pod": name, "error": reason}

    def _closed(self, conn: db.Conn, row: db.Row, lost: bool) -> db.Row:
        self.close()
        with conn.transaction():
            conn.execute(
                "UPDATE eval_rentals SET state='CLOSED', removed_at=now(), error=coalesce(error,%s)"
                " WHERE pod=%s",
                ("pod lost" if lost else None, row["pod"]),
            )
            returned = db.release_box(conn, row["pod"])
        self.next_check = 0
        return {"action": "closed", "pod": row["pod"], "returned": returned, "lost": lost}

    def bill(self, conn: db.Conn) -> db.Row | None:
        if time.monotonic() < self.next_billing:
            return None
        self.next_billing = time.monotonic() + config.RECONCILE_S
        row = conn.execute(
            "SELECT pod, provider_id FROM eval_rentals WHERE removed_at IS NOT NULL"
            " AND provider_id IS NOT NULL AND charged_usd IS NULL ORDER BY removed_at LIMIT 1"
        ).fetchone()
        if not row:
            return None
        record = self.box.record(row["provider_id"])
        if not record["removed"] or record.get("total") is None:
            return None
        charge, seconds = float(record["total"]), int(record["billed_seconds"])
        saved = conn.execute(
            "UPDATE eval_rentals SET charged_usd=%s,billed_seconds=%s"
            " WHERE pod=%s AND charged_usd IS NULL",
            (charge, seconds, row["pod"]),
        )
        if saved.rowcount:
            return dict(event="billing", pod=row["pod"], charged_usd=charge, billed_seconds=seconds)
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
                events.append(dict(event="rental", action="failure", error=type(exc).__name__))
        log.info("{}", json.dumps(events))
        axiom.submit(events)
        return False

    def stop() -> None:
        if controller:
            controller.close()
        link.close()

    forever(tick, idle_s=config.POLL_S, on_stop=stop)
