"""Runs on the central box. Each day at config.BATCH_HOUR_UTC it rents the eval box if submissions
wait, has it validate, deduplicate and evaluate until the queue is empty, and removes it: the GPUs
are paid for only while there is work. One step per run_once, each read back from eval_batches
and from Lium, so a restart carries a batch on from where it was."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime, timedelta

from loguru import logger as log

from common import db, states
from common.config import REPO_ROOT, R2Settings, Settings, r2_settings, settings
from common.loop import forever
from eval_batch import config
from eval_batch.pod import DEAD, Box, Pod

RENTING, RUNNING, DONE, FAILED = "RENTING", "RUNNING", "DONE", "FAILED"
# the stages only the eval box moves on
_ON_THE_BOX = [
    states.SUBMITTED,
    states.VALIDATING,
    states.VALID,
    states.DEDUPING,
    states.UNIQUE,
    states.EVALUATING,
]
# What a rent would be wasted on: an evaluator this service did not rent takes the work first
# (one eval runs at a time), and no eval starts while a win waits for the promoter.
_HELD = (
    "SELECT name AS by FROM workers WHERE service = 'eval_service'"
    " AND last_heartbeat_at > now() - make_interval(secs => %s)"
    " UNION ALL SELECT 'an eval lease' FROM submissions"
    " WHERE state = 'EVALUATING' AND lease_until > now()"
    " UNION ALL SELECT 'a coronation' FROM submissions WHERE state IN ('WON', 'CROWNING')"
    " LIMIT 1"
)
_tunnel: subprocess.Popen[bytes] | None = None
# when the open batch's pod was first missing from Lium's list
_unlisted: datetime | None = None


def cutoff(now: datetime) -> datetime:
    """The latest daily start at or before `now`."""
    at = now.astimezone(UTC).replace(hour=config.BATCH_HOUR_UTC, minute=0, second=0, microsecond=0)
    return at if at <= now else at - timedelta(days=1)


def run_once(conn: db.Conn, *, s: Settings, box: Box, now: datetime | None = None) -> bool:
    global _unlisted
    now = now or datetime.now(UTC)
    batch = conn.execute(
        "SELECT * FROM eval_batches WHERE removed_at IS NULL ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if batch is None:
        _unlisted = None
        return _open(conn, now)
    pod = box.find(batch["pod"])
    # a rented pod Lium does not list: one list without it is not a pod that is gone
    missing = _unlisted = (_unlisted or now) if pod is None and batch["rented_at"] else None
    if missing is not None:
        if (now - missing).total_seconds() < config.GONE_S:
            return False
        if batch["state"] in (RENTING, RUNNING):
            return _end(conn, box, s, batch, None, "the pod is gone")
    if batch["state"] in (DONE, FAILED):
        return _remove(conn, box, batch, pod)
    if pod is None:
        return _rent(conn, box, s, batch)
    if pod.status in DEAD:
        return _end(conn, box, s, batch, None, f"the pod is {pod.status}")
    if error := _stalled(conn, batch, now):
        return _end(conn, box, s, batch, pod, error)
    if batch["state"] == RENTING:
        return _start(conn, box, s, batch, pod)
    return _watch(conn, box, s, batch, pod)


def _waiting(conn: db.Conn, cut: datetime) -> int:
    """Submissions that arrived by a daily start and still need the eval box."""
    return db.one(
        conn,
        "SELECT count(*) AS n FROM submissions WHERE state = ANY(%s) AND created_at <= %s",
        (_ON_THE_BOX, cut),
    )["n"]


def _held(conn: db.Conn) -> str | None:
    row = conn.execute(_HELD, (db.WORKER_STALE_S,)).fetchone()
    return row["by"] if row else None


def _open(conn: db.Conn, now: datetime) -> bool:
    """A batch for the latest daily start, when work that arrived before it still waits."""
    cut = cutoff(now)
    waiting = _waiting(conn, cut)
    if not waiting:
        return False
    if held := _held(conn):
        log.info("{} submissions wait for the eval box, and {} holds the queue", waiting, held)
        return False
    tried = db.one(conn, "SELECT count(*) AS n FROM eval_batches WHERE cutoff = %s", (cut,))["n"]
    if tried >= config.MAX_RENTALS:
        log.error(
            "{} submissions wait and the batch of {:%Y-%m-%d} failed {} times: it needs a look,"
            " nothing more is rented for it",
            waiting,
            cut,
            tried,
        )
        return False
    name = f"{config.POD_NAME}-{cut:%Y%m%d}-{tried + 1}"
    conn.execute("INSERT INTO eval_batches (cutoff, pod) VALUES (%s, %s)", (cut, name))
    log.info("batch of {:%Y-%m-%d}: {} submissions wait, renting {}", cut, waiting, name)
    return True


def _rent(conn: db.Conn, box: Box, s: Settings, batch: db.Row) -> bool:
    if not _waiting(conn, batch["cutoff"]) or _held(conn):
        # nothing is rented yet and the work is gone or someone else's: _open decides afresh
        conn.execute("DELETE FROM eval_batches WHERE id = %s", (batch["id"],))
        return False
    node = box.offer()
    if node is None:
        log.warning(
            "no {} {}x{} node on offer at ${}/GPU·h or less; looking again",
            config.TIER,
            config.GPU_COUNT,
            config.GPU,
            config.MAX_PRICE_PER_GPU_HOUR,
        )
        return False
    # stamped before the rent: from here a pod of this name may exist, and a restart waits for it
    conn.execute("UPDATE eval_batches SET rented_at = now() WHERE id = %s", (batch["id"],))
    try:
        pod = box.rent(batch["pod"], node)
    except Exception as exc:
        # counted as one of the day's rents; whatever it left on Lium is removed with the batch
        return _end(conn, box, s, batch, None, f"the rent of {node} failed: {exc}")
    log.info("rented {} on {} at ${:.2f}/h", pod.name, node, pod.price)
    return _start(conn, box, s, batch, pod)


def _start(conn: db.Conn, box: Box, s: Settings, batch: db.Row, pod: Pod) -> bool:
    """Hand the pod this checkout and its .env and start scripts/eval_batch_pod.sh. Any part may
    have happened before a restart: its status file says the script already runs."""
    conn.execute("UPDATE eval_batches SET price = %s WHERE id = %s", (pod.price, batch["id"]))
    if not pod.ssh:
        return False
    repo, run = config.POD_REPO, config.POD_RUN
    if not box.sh(pod, f"cat {run}/status 2>/dev/null || true").strip():
        bundle = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "bundle", "create", "-", "HEAD"],
            check=True,
            capture_output=True,
        ).stdout
        box.sh(pod, f"rm -rf {repo} && mkdir -p {run} && cat > {run}/ingot.bundle", stdin=bundle)
        box.sh(
            pod,
            "command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git);"
            f" git init -q {repo} && git -C {repo} fetch -q {run}/ingot.bundle HEAD"
            f" && git -C {repo} checkout -q FETCH_HEAD",
        )
        box.sh(pod, f"umask 077 && cat > {repo}/.env", stdin=pod_env(s, r2_settings()).encode())
        # the status file first: a second start must find the script launched
        box.sh(
            pod,
            f"echo running > {run}/status && cd {repo} && (nohup setsid bash"
            f" scripts/eval_batch_pod.sh {run}/status {s.postgres_port} {s.opensearch_port}"
            f" > {run}/batch.log 2>&1 < /dev/null &)",
        )
    host = box.sh(pod, "hostname").strip()
    conn.execute(
        "UPDATE eval_batches SET state = %s, host = %s WHERE id = %s", (RUNNING, host, batch["id"])
    )
    log.info("{} ({}) builds its eval environment and drains the queue", pod.name, host)
    return True


def pod_env(s: Settings, r2: R2Settings) -> str:
    """The pod's .env: this box's database and dedup bank at the pod's end of the tunnel, the
    stores its three services read and write, and config.POD_ENV. No wallet, no signing key."""
    values = {
        "INGOT_POSTGRES_USER": s.postgres_user,
        "INGOT_POSTGRES_PASSWORD": s.postgres_password,
        "INGOT_POSTGRES_DB": s.postgres_db,
        "INGOT_POSTGRES_HOST": "127.0.0.1",
        "INGOT_POSTGRES_PORT": s.postgres_port,
        "INGOT_OPENSEARCH_HOST": "127.0.0.1",
        "INGOT_OPENSEARCH_PORT": s.opensearch_port,
        "INGOT_OPENSEARCH_INDEX": s.opensearch_index,
        "INGOT_DEDUP_SECRET": s.dedup_secret,
        "INGOT_KING_HF_NAMESPACE": s.king_hf_namespace,
        "HF_TOKEN": s.hf_token,
        "R2_ACCOUNT_ID": r2.account_id,
        "R2_ACCESS_KEY_ID": r2.access_key_id,
        "R2_SECRET_ACCESS_KEY": r2.secret_access_key,
        "R2_ENDPOINT": r2.endpoint,
        "R2_PRIVATE_MODELS_BUCKET_NAME": r2.private_models_bucket_name,
        "R2_ARTIFACTS_BUCKET_NAME": r2.artifacts_bucket_name,
        **config.POD_ENV,
    }
    # single quotes: dotenv reads the value as it is, whatever a password holds
    quoted = {k: str(v).replace("\\", "\\\\").replace("'", "\\'") for k, v in values.items()}
    return "".join(f"{key}='{value}'\n" for key, value in quoted.items())


def _watch(conn: db.Conn, box: Box, s: Settings, batch: db.Row, pod: Pod) -> bool:
    global _tunnel
    if _tunnel is None or _tunnel.poll() is not None:
        _tunnel = box.forward(pod, (s.postgres_port, s.opensearch_port))
    status = box.sh(pod, f"cat {config.POD_RUN}/status").split()
    if status[:1] != ["done"]:
        return False
    return _end(conn, box, s, batch, pod, None if status[1] == "0" else f"exited {status[1]}")


def _stalled(conn: db.Conn, batch: db.Row, now: datetime) -> str | None:
    """Why a rented pod is given up, if it is: see config.MAX_BATCH_S and STALL_S."""
    rented = batch["rented_at"]
    if rented is None:
        return None
    age = (now - rented).total_seconds()
    if age > config.MAX_BATCH_S:
        return f"still running {age / 3600:.0f}h after the rent"
    claimed = db.one(
        conn,
        "SELECT max(created_at) AS at FROM events WHERE worker = %s",
        (f"eval_service@{batch['host']}",),
    )["at"]
    quiet = (now - max(claimed or rented, rented)).total_seconds()
    if quiet > config.STALL_S:
        return f"its eval service has claimed nothing for {quiet / 60:.0f} min"
    return None


def _end(
    conn: db.Conn, box: Box, s: Settings, batch: db.Row, pod: Pod | None, error: str | None
) -> bool:
    """Record how the batch ended and keep the pod's log; the pod is removed on the next steps."""
    if pod is not None and pod.ssh:
        try:
            text = box.sh(pod, f"tail -c {config.LOG_BYTES} {config.POD_RUN}/batch.log")
            kept = s.artifacts_dir / "batches" / f"{batch['pod']}.log"
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(text)
        except Exception:
            log.exception("the log of {} could not be kept", batch["pod"])
    conn.execute(
        "UPDATE eval_batches SET state = %s, error = %s WHERE id = %s",
        (FAILED if error else DONE, error, batch["id"]),
    )
    if error:
        log.error("batch on {} failed: {}", batch["pod"], error)
    else:
        log.info("batch on {} drained the queue", batch["pod"])
    return True


def _remove(conn: db.Conn, box: Box, batch: db.Row, pod: Pod | None) -> bool:
    """Remove the pod and close the batch once Lium no longer lists it. What its workers still
    held goes back to the queue: the box is gone, the submissions did nothing wrong."""
    if pod is not None:
        if pod.status != "DELETING":
            box.remove(pod.name)
        return False
    _close_tunnel()
    returned = db.release_box(conn, batch["host"]) if batch["host"] else 0
    row = db.one(
        conn,
        "UPDATE eval_batches SET removed_at = now() WHERE id = %s"
        " RETURNING (extract(epoch FROM now() - rented_at) / 3600)::float8 AS hours",
        (batch["id"],),
    )
    hours = row["hours"] or 0.0
    log.info(
        "{} is removed: {} after {:.2f}h, about ${:.0f}; {} claims returned to the queue",
        batch["pod"],
        batch["state"],
        hours,
        hours * (batch["price"] or 0.0),
        returned,
    )
    return True


def _close_tunnel() -> None:
    global _tunnel
    if _tunnel is not None:
        _tunnel.terminate()
        _tunnel = None


def main() -> None:
    s = settings()
    link = db.Link()
    box = Box(s)
    log.info(
        "eval batch started — daily at {}:00 UTC on {}x{}",
        config.BATCH_HOUR_UTC,
        config.GPU_COUNT,
        config.GPU,
    )
    forever(
        lambda: run_once(link.conn(), s=s, box=box), idle_s=config.IDLE_S, on_stop=_close_tunnel
    )


if __name__ == "__main__":
    main()
