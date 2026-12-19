"""Runs on the GPU box against the shared Postgres. One eval at a time, none while a win is
being crowned, so every eval faces the newest king. The next eval is claimed, drawn and partly
answered by the teacher while the current one drains (run.Prefetch): the teacher's servers would
otherwise idle through the current eval's last long answers."""

from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger as log

from common import cache, db, guard, models, states
from common import teachers as teacher_schedule
from common.config import ChainSpec, Settings, chain_spec, settings
from common.loop import forever
from eval_service import config, dataset, run, servers
from eval_service.dataset import Dataset, Sample

Fetch = Callable[[str, Path], Path]
Upload = Callable[[str, bytes], str | None]
Prefetcher = Callable[[Path, list[Sample], str], Any]  # run.Prefetch: result() is a run.Prefetched
_CROWNING = "EXISTS (SELECT 1 FROM submissions WHERE state IN ('WON', 'CROWNING'))"
_ONE_AT_A_TIME = (
    f"{_CROWNING} OR EXISTS"
    " (SELECT 1 FROM submissions WHERE state = 'EVALUATING' AND lease_until > now())"
)


@dataclass(frozen=True)
class Teacher:
    uri: str
    dir: Path
    fits: dataset.Fits | None = None


@dataclass
class _Pending:
    """The next eval, claimed while the current one runs: drawn, and the teacher answering its
    samples as its servers free up."""

    row: db.Row
    drawn: list[Sample]
    prefetch: Any
    # the teacher it was drawn for and answered by: the one in force when it was claimed
    teacher: Teacher | None = None


class Teachers(Mapping[str, Teacher]):
    """family → the teacher an eval claimed now is scored against, its files on disk. A teacher
    with a schedule (common.teachers) is looked up again once SCHEDULE_TTL_S has passed and a
    new head fetched when its turn has come; a lookup that fails keeps the head it had."""

    def __init__(
        self,
        spec: ChainSpec,
        families: list[str],
        *,
        snapshot: Callable[[str, str], Path] = models.snapshot,
        resolve: Callable[..., Any] = teacher_schedule.resolve,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sources = {family: spec.teacher(family) for family in families}
        self._snapshot, self._resolve, self._clock = snapshot, resolve, clock
        self._held: dict[str, tuple[str, Teacher]] = {}
        self._looked: dict[str, float] = {}
        self._lock = threading.Lock()

    def __getitem__(self, family: str) -> Teacher:
        source = self._sources[family]
        with self._lock:
            held = self._held.get(family)
            fresh = self._clock() - self._looked.get(family, float("-inf")) < config.SCHEDULE_TTL_S
            if held is not None and (source.schedule is None or fresh):
                return held[1]
            try:
                pinned = self._resolve(source)
            except Exception:
                if held is None:
                    raise
                log.exception("reading the schedule of {} failed; keeping {}", family, held[0])
                return held[1]
            self._looked[family] = self._clock()
            if held is None or held[0] != pinned.revision:
                teacher_dir = self._snapshot(pinned.repo, pinned.revision)
                # the draw sizes prompts with it
                fits = run.fits(run.load_tokenizer(teacher_dir), family)
                if held is not None:
                    log.info("teacher of {}: {} → {}", family, held[1].uri, pinned.uri)
                held = self._held[family] = (
                    pinned.revision,
                    Teacher(pinned.uri, teacher_dir, fits),
                )
            return held[1]

    def __iter__(self) -> Iterator[str]:
        return iter(self._sources)

    def __len__(self) -> int:
        return len(self._sources)


# one eval at a time: the one claimed ahead waits here for run_once's next call
_pending: _Pending | None = None
_claiming: threading.Thread | None = None


def run_once(
    link: db.Link,
    *,
    worker: str,
    teachers: Mapping[str, Teacher],
    data: Dataset,
    s: Settings,
    spec: ChainSpec,
    fetch: Fetch = models.fetch,
    scorer: run.Scorer = run.duel,
    upload: Upload = models.upload_artifact,
    prefetcher: Prefetcher = run.Prefetch,
) -> bool:
    global _pending, _claiming
    conn = link.conn()
    db.heartbeat(conn, worker, queued=states.UNIQUE)
    cache.sweep(conn, s.model_cache_dir)
    if _claiming is not None:
        _claiming.join()
        _claiming = None
    prefetched: run.Prefetched = {}
    if _pending is None:
        row = db.claim(
            conn,
            worker=worker,
            queued=states.UNIQUE,
            running=states.EVALUATING,
            lease_s=config.LEASE_S,
            unless=_ONE_AT_A_TIME,
        )
        if row is None:
            return False
        started = time.monotonic()
        family = row["family"]
        try:
            teacher = teachers[family]
        except Exception:
            _return_claim(conn, row, "teacher setup failed")
            raise
        drawn = data.draw(_seed(row), data.mix(family), teacher.fits)
        drew = f"drawn in {time.monotonic() - started:.0f}s"
    else:
        pending, _pending = _pending, None
        row, drawn = pending.row, pending.drawn
        teacher = pending.teacher or teachers[row["family"]]
        # the eval before this one may have won: its coronation makes the king this one faces
        _wait_for_crowning(conn)
        if pending.prefetch is not None:
            prefetched = pending.prefetch.result()
        drew = f"drawn ahead, {sum(f.done() for f in prefetched.values())} answered ahead"
    family = row["family"]
    margin = spec.kl_margin(family, row["quant"])
    king = db.current_king(conn, family, row["quant"])
    eval_id = db.one(
        conn,
        "INSERT INTO evals (submission_id, king_id, teacher, dataset_hash, seed, sample_count)"
        " VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
        (row["id"], king["id"], teacher.uri, data.sha256, _seed(row), len(drawn)),
    )["id"]
    log.info("eval {} of {}: {} samples {}", eval_id, row["hotkey"], len(drawn), drew)
    # the progress reports and the budget's alerts share the link from their own threads
    reporting = threading.Lock()
    budget = run.Budget(drawn, time.monotonic())
    watching = threading.Event()
    alert = _over_budget(link, reporting, row["id"], eval_id)
    threading.Thread(target=budget.watch, args=(watching, alert), daemon=True).start()
    # the next eval is claimed now: its teacher answers fill each server this eval leaves
    _claim_ahead(worker, data, teachers, family, teacher.dir, s, prefetcher, fetch)
    try:
        started = time.monotonic()
        challenger_dir = fetch(row["model_uri"], s.model_cache_dir)
        between = time.monotonic()
        king_dir = fetch(king["model_uri"], s.model_cache_dir)
        fetched = time.monotonic()
        log.info(
            "eval {}: challenger fetched in {:.0f}s, king in {:.0f}s",
            eval_id,
            between - started,
            fetched - between,
        )
        duel = scorer(
            teacher.dir,
            challenger_dir,
            king_dir,
            drawn,
            family=family,
            on_progress=_progress(link, reporting, eval_id, worker),
            prefetched=prefetched,
            budget=budget,
        )
        log.info("eval {}: duel took {:.0f}s", eval_id, time.monotonic() - fetched)
    except Exception as exc:
        # answers taken ahead that no sample used (the duel pops the ones it did)
        for future in prefetched.values():
            if future.cancel() or future.exception():
                continue
            servers.discard(future.result()[1])
        # the duel ran for hours: the connection it started with may be gone by now
        conn = link.conn(check=True)
        if isinstance(exc, servers.ServerExited) and exc.gpu in s.gpus("challenger"):
            _does_not_load(conn, upload, row, eval_id, f"the model does not run: {exc.reason}")
            return True
        log.exception("eval {} crashed", eval_id)
        if isinstance(exc, servers.ServerExited) and exc.gpu in s.gpus("king"):
            _king_failed(conn, row, king, eval_id, exc.reason)
            return True
        if isinstance(exc, run.Preempted):
            # the box ran out of KV cache, not this challenger: back in line, no attempt spent
            conn.execute(
                "UPDATE evals SET error = %s, finished_at = now() WHERE id = %s",
                (str(exc), eval_id),
            )
            db.finish(
                conn, row["id"], states.UNIQUE, "the eval box preempted requests; queued again"
            )
            return True
        conn.execute(
            "UPDATE evals SET error = %s, finished_at = now() WHERE id = %s", (str(exc), eval_id)
        )
        _upload_summary(conn, upload, row["hotkey"], eval_id)
        db.fail(
            conn,
            row,
            back_to=states.UNIQUE,
            error=f"eval crashed: {exc}",
            max_attempts=config.MAX_ATTEMPTS,
        )
        return True
    finally:
        watching.set()
        # the teacher stays loaded; the king and challenger free their GPUs until the next eval
        servers.release("king", "challenger")
    scored = time.monotonic()
    won = run.won(duel.challenger, duel.king, margin)
    conn = link.conn(check=True)
    results = s.eval_work_dir / "results" / f"{eval_id}.jsonl"
    results.parent.mkdir(parents=True, exist_ok=True)
    samples = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in duel.samples)
    results.write_text(samples)
    upload(f"evals/{row['hotkey']}/{eval_id}/samples.jsonl", samples.encode())
    with conn.transaction():
        conn.execute(
            "UPDATE evals SET score_challenger = %s, score_king = %s, dist_challenger = %s,"
            " dist_king = %s, noise_kl = %s, noise_dist = %s, won = %s, sample_count = %s,"
            " margin = %s, dist_margin = %s, finished_at = now() WHERE id = %s",
            (
                duel.challenger.kl,
                duel.king.kl,
                None,  # dist_* and noise_* columns: only older evals have them
                None,
                None,
                None,
                won,
                len(duel.samples),  # the ones scored: a failed sample is left out
                # the lead this eval needed, a share of this king's score
                run.needed(duel.king, margin).kl,
                None,
                eval_id,
            ),
        )
        guard.mark_used(conn, row["hotkey"], "eval", {"submission_id": str(row["id"])})
        db.finish(conn, row["id"], states.WON if won else states.LOST)
    _upload_summary(conn, upload, row["hotkey"], eval_id)
    log.info("eval {}: results stored and uploaded in {:.0f}s", eval_id, time.monotonic() - scored)
    log.info(
        "eval {} ({} of {} samples): KL challenger {:.5f} vs king {:.5f} → {}",
        eval_id,
        len(duel.samples),
        len(drawn),
        duel.challenger.kl,
        duel.king.kl,
        "WON" if won else "LOST",
    )
    return True


def _seed(row: db.Row) -> str:
    return row["block_hash"] or str(row["id"])


def _wait_for_crowning(conn: db.Conn) -> None:
    """The claim of an eval not taken ahead waits for a coronation (_ONE_AT_A_TIME); one taken
    ahead waits here, so it too faces the king being crowned."""
    while db.one(conn, f"SELECT {_CROWNING} AS crowning")["crowning"]:
        time.sleep(config.IDLE_S)


def _return_claim(conn: db.Conn, row: db.Row, reason: str) -> None:
    """Undo just this claim if cold setup failed before the duel, preserving earlier retries."""
    with conn.transaction():
        owned = conn.execute(
            "UPDATE submissions SET attempts = attempts - 1"
            " WHERE id = %s AND state = 'EVALUATING' AND lease_until = %s",
            (row["id"], row["lease_until"]),
        )
        if owned.rowcount:
            db.finish(conn, row["id"], states.UNIQUE, reason, retry=True)


def _claim_ahead(
    worker: str,
    data: Dataset,
    teachers: Mapping[str, Teacher],
    running_family: str,
    running_dir: Path,
    s: Settings,
    prefetcher: Prefetcher,
    fetch: Fetch,
) -> None:
    """Claims the next eval, starts its draw and prefetch and downloads its challenger, on a
    thread: a draw takes minutes. What it claimed waits in _pending for run_once."""
    global _claiming

    def work() -> None:
        global _pending
        # its own connection: the duel's progress reports hold the link's
        conn = db.connect(s.database_url)
        row = None
        try:
            # a duel outlasts WORKER_STALE_S: other services' heartbeats mark this worker OFFLINE,
            # and claim takes nothing for a worker that is not ACTIVE
            db.heartbeat(conn, worker, queued=states.UNIQUE)
            row = db.claim(
                conn,
                worker=worker,
                queued=states.UNIQUE,
                running=states.EVALUATING,
                lease_s=config.LEASE_S,
                unless=_CROWNING,
            )
            if row is None:
                log.info("nothing to claim ahead")
                return
            family = row["family"]
            teacher = teachers[family]
            drawn = data.draw(_seed(row), data.mix(family), teacher.fits)
            if family == running_family and teacher.dir == running_dir:
                _pending = _Pending(row, drawn, prefetcher(teacher.dir, drawn, family), teacher)
                log.info(
                    "eval of {} claimed ahead: {} samples drawn, the teacher answers them as its"
                    " servers free up",
                    row["hotkey"],
                    len(drawn),
                )
            else:
                _pending = _Pending(row, drawn, None, teacher)
                log.info(
                    "eval of {} claimed ahead: {} samples drawn, its teacher {} loads when the"
                    " running eval is done",
                    row["hotkey"],
                    len(drawn),
                    teacher.uri,
                )
        except Exception:
            log.exception("claiming the next eval ahead failed")
            if row is not None:
                _return_claim(conn, row, "claimed ahead and dropped; queued again")
        finally:
            conn.close()
        if _pending is not None and _pending.row is row:
            try:
                started = time.monotonic()
                fetch(row["model_uri"], s.model_cache_dir)
                log.info(
                    "challenger of {} fetched ahead in {:.0f}s",
                    row["hotkey"],
                    time.monotonic() - started,
                )
            except Exception:
                log.exception("fetching the challenger of {} ahead failed", row["hotkey"])

    _claiming = threading.Thread(target=work, daemon=True)
    _claiming.start()


def _progress(link: db.Link, lock: threading.Lock, eval_id: int, worker: str) -> run.Progress:
    """Writes samples_done for the dashboard and touches the worker row, which a duel longer than
    WORKER_STALE_S would otherwise leave OFFLINE; the scorer calls it from its worker threads."""

    def report(done: int) -> None:
        with lock:
            conn = link.conn()
            conn.execute("UPDATE evals SET samples_done = %s WHERE id = %s", (done, eval_id))
            db.heartbeat(conn, worker, queued=states.UNIQUE)

    return report


def _over_budget(
    link: db.Link, lock: threading.Lock, submission_id: Any, eval_id: int
) -> Callable[[str], None]:
    """A budget alert (run.Budget) as an error in the log and an event on the submission."""

    def alert(message: str) -> None:
        log.error("eval {} over budget: {}", eval_id, message)
        with lock:
            db.event(link.conn(), submission_id, states.EVALUATING, error=f"over budget: {message}")

    return alert


_KING_FAILED = "the king's server failed"


def _king_failed(conn: db.Conn, row: db.Row, king: db.Row, eval_id: int, reason: str) -> None:
    """The king's model failed, not this challenger: back in line, no attempt spent. A king whose
    server failed KING_FAILURES_ALERT evals in a row is reported as broken from then on: an error
    in the log, and the count on its eval and on the challenger's row."""
    failures = (
        1
        + db.one(
            conn,
            "SELECT count(*) AS n FROM evals"
            " WHERE king_id = %(king)s AND finished_at IS NOT NULL AND error LIKE %(failed)s"
            " AND id > (SELECT coalesce(max(id), 0) FROM evals WHERE king_id = %(king)s"
            "  AND finished_at IS NOT NULL AND (error IS NULL OR error NOT LIKE %(failed)s))",
            {"king": king["id"], "failed": f"{_KING_FAILED}%"},
        )["n"]
    )
    failed = _KING_FAILED
    if failures >= config.KING_FAILURES_ALERT:
        failed = f"{_KING_FAILED} {failures} evals in a row"
        log.error(
            "eval {}: the server of king {} ({}) failed {} evals in a row, the last: {}. The king"
            " needs a look; its challengers keep going back in line",
            eval_id,
            king["id"],
            king["model_uri"],
            failures,
            reason,
        )
    conn.execute(
        "UPDATE evals SET error = %s, finished_at = now() WHERE id = %s",
        (f"{failed}: {reason}", eval_id),
    )
    db.finish(conn, row["id"], states.UNIQUE, f"{failed}; queued again")


def _does_not_load(conn: db.Conn, upload: Upload, row: db.Row, eval_id: int, reason: str) -> None:
    """The challenger's servers exit while loading it: the model's fault, so it is rejected like
    an invalid one (its upload attempt goes back to the miner) instead of retried as a crash."""
    log.warning("eval {}: {}", eval_id, reason)
    conn.execute(
        "UPDATE evals SET error = %s, finished_at = now() WHERE id = %s", (reason, eval_id)
    )
    _upload_summary(conn, upload, row["hotkey"], eval_id)
    db.finish(conn, row["id"], states.INVALID, reason)


def _upload_summary(conn: db.Conn, upload: Upload, hotkey: str, eval_id: int) -> None:
    row = db.one(conn, "SELECT * FROM evals WHERE id = %s", (eval_id,))
    doc = json.dumps(row, indent=2, default=str)
    upload(f"evals/{hotkey}/{eval_id}/summary.json", doc.encode())


def _queue(conn: db.Conn) -> list[db.Row]:
    return conn.execute(
        "SELECT family, quant, state, count(*) AS jobs, min(created_at) AS oldest,"
        " count(*) FILTER (WHERE lease_until > now()) AS leased"
        " FROM submissions WHERE state <> ALL(%s::text[])"
        " GROUP BY family, quant, state ORDER BY oldest, family, quant, state",
        (list(states.TERMINAL),),
    ).fetchall()


def _check_leases(waiting: list[db.Row]) -> None:
    if any(row["state"] == states.EVALUATING and row["leased"] for row in waiting):
        raise RuntimeError("another evaluation lease is outstanding")


def _drain(link: db.Link, worker: str, tick: Callable[[], bool]) -> None:
    """Keep the ordinary claim loop through prefetch, upstream work and the last promotion."""
    while True:
        if tick():
            continue
        conn = link.conn()
        waiting = _queue(conn)
        if not waiting:
            return
        status = db.one(conn, "SELECT state FROM workers WHERE name = %s", (worker,))
        if status["state"] != "ACTIVE":
            raise RuntimeError(f"{worker} is {status['state']} with work outstanding")
        # run_once joins the claim-ahead thread and consumes its pending row before returning idle.
        _check_leases(waiting)
        time.sleep(config.IDLE_S)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--queue", action="store_true", help="print unfinished work and exit")
    mode.add_argument("--drain", action="store_true", help="exit when the pipeline empties")
    args = parser.parse_args()
    s, spec = settings(), chain_spec()
    link = db.Link(db.connect())  # first, so a database that is down fails before the slow setup
    if args.queue or args.drain:
        waiting = _queue(link.conn())
        if args.queue or not waiting:
            print(json.dumps(waiting, default=str))
            link.close()
            return
        _check_leases(waiting)
    families = list(dict.fromkeys(family for family, _ in spec.open_pairs))
    if s.teacher_url and len(families) > 1:
        raise SystemExit(
            f"INGOT_TEACHER_URL serves one teacher and the open pairs need {len(families)}"
        )
    started = time.monotonic()
    data = dataset.fetch(spec, s.dataset_path)  # the whole corpus into memory, once
    log.info("dataset {} read in {:.0f}s", data.sha256[:12], time.monotonic() - started)
    teachers = Teachers(spec, families)
    # A short rental fetches teachers on first claim. The daemon warms every family at startup.
    names = families if args.drain else [teacher.uri for teacher in teachers.values()]
    # The teacher loads with the first eval, not now: the GPUs are this service's only while a
    # submission is in the pipeline, and a restart must not take them from a guest for nothing.
    worker = db.register_worker(link.conn(), "eval_service")
    log.info(
        "eval service started — teacher {} dataset {} ({} samples); {} orphaned state files swept",
        ", ".join(names),
        data.sha256[:12],
        data.row_count,
        servers.sweep(),
    )
    threading.Thread(target=_sweep_abandoned, daemon=True).start()

    def tick() -> bool:
        db.release_closed(link.conn(), spec)
        return run_once(link, worker=worker, teachers=teachers, data=data, s=s, spec=spec)

    if args.drain:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            _drain(link, worker, tick)
        finally:
            servers.stop_all()
            db.offline(link.conn(), worker, keep_draining=True)
            link.close()
        log.info("evaluation queue drained")
    else:
        forever(tick, idle_s=config.IDLE_S, on_stop=lambda: stop(link, worker))


def _sweep_abandoned() -> None:
    # a crashed eval, a sample whose read failed or a write that failed leaves state files behind
    while True:
        time.sleep(600)
        try:
            if swept := servers.sweep(config.STATES_TTL_S):
                log.info("{} abandoned state files swept", swept)
        except Exception:
            log.exception("sweeping abandoned state files failed")


def stop(link: db.Link, worker: str) -> None:
    # the vLLM servers run in their own sessions, so pm2 stopping this process does not stop them
    servers.stop_all()
    db.offline_quietly(link, worker)
