"""One closed window, one incumbent and at most one promotion across two shared draws."""

from __future__ import annotations

import json
import math
import secrets
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger as log

from common import db, guard, states
from common.config import ChainSpec, Settings
from eval_service import config, run, servers
from eval_service.dataset import Dataset

if TYPE_CHECKING:
    from eval_service.main import Fetch, Teacher, Upload


@dataclass
class Result:
    row: db.Row
    eval_id: int
    challenger: run.Score
    king: run.Score
    margin: float
    round_number: int
    rank: int = 0

    def beats_king(self) -> bool:
        return run.won(self.challenger, self.king, self.margin) and (
            not math.isfinite(self.king.kl) or self.challenger.kl < self.king.kl
        )


@dataclass
class Batch:
    link: db.Link
    worker: str
    rows: list[db.Row]
    data: Dataset
    settings: Settings
    fetch: Fetch
    scorer: run.Scorer
    upload: Upload
    fetching: db.Row | None = None

    def renew(self) -> db.Conn:
        conn = self.link.conn(check=True)
        updated = conn.execute(
            "UPDATE submissions SET lease_until = now() + make_interval(secs => %s)"
            " WHERE eval_claim = %s AND state = 'EVALUATING'",
            (config.LEASE_S, self.rows[0]["eval_claim"]),
        )
        if updated.rowcount != len(self.rows):
            raise RuntimeError("batch lease superseded")
        db.heartbeat(conn, self.worker, queued=states.UNIQUE)
        return conn

    def play(
        self, entrants: list[db.Row], teacher: Teacher, king: db.Row, number: int, margin: float
    ) -> list[Result]:
        family = king["family"]
        seed = secrets.token_hex(32)
        drawn = self.data.draw(seed, self.data.mix(family), teacher.fits)
        cache = self.settings.model_cache_dir
        king_dir = self.fetch(king["model_uri"], cache)
        work = self.settings.eval_work_dir
        results = work / "results"
        results.mkdir(parents=True, exist_ok=True)
        scores: list[Result] = []
        with tempfile.TemporaryDirectory(dir=work, prefix="round-") as directory:
            shared = run.Round(Path(directory))
            for index, row in enumerate(entrants):
                shared.retain = index + 1 < len(entrants)
                conn = self.renew()
                conn.execute(
                    "UPDATE workers SET busy_with = %s WHERE name = %s", (row["id"], self.worker)
                )
                eid = db.one(
                    conn,
                    "INSERT INTO evals (submission_id, king_id, teacher, dataset_hash, seed,"
                    " sample_count, batch_start, batch_round)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                    (
                        row["id"],
                        king["id"],
                        teacher.uri,
                        self.data.sha256,
                        seed,
                        len(drawn),
                        row["batch_start"],
                        number,
                    ),
                )["id"]

                def progress(done: int, eval_id: int = eid) -> None:
                    self.renew().execute(
                        "UPDATE evals SET samples_done = %s WHERE id = %s", (done, eval_id)
                    )

                try:
                    self.fetching = row
                    challenger = self.fetch(row["model_uri"], cache)
                    self.fetching = None
                    duel = self.scorer(
                        teacher.dir,
                        challenger,
                        king_dir,
                        drawn,
                        family=family,
                        shared=shared,
                        on_progress=progress,
                    )
                except servers.ServerExited as exc:
                    if exc.gpu not in self.settings.gpus("challenger"):
                        raise
                    row["invalid"] = f"the model does not run: {exc.reason}"
                    self.renew().execute(
                        "UPDATE evals SET error = %s, finished_at = now() WHERE id = %s",
                        (row["invalid"], eid),
                    )
                    continue
                finally:
                    servers.release("king", "challenger")
                samples = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in duel.samples)
                (results / f"{eid}.jsonl").write_text(samples)
                self.upload(f"evals/{row['hotkey']}/{eid}/samples.jsonl", samples.encode())
                scores.append(Result(row, eid, duel.challenger, duel.king, margin, number))

        # Claim order breaks exact ties, including in the final.
        scores.sort(key=lambda r: r.challenger.kl if math.isfinite(r.challenger.kl) else math.inf)
        for rank, score in enumerate(scores, 1):
            score.rank = rank
        return scores

    def finish(self, scores: list[Result], winner: Result | None) -> None:
        conn = self.link.conn(check=True)
        with conn.transaction():
            self.renew()
            for score in scores:
                # A qualifier has no terminal verdict until its final.
                advanced = score.round_number == 1 and score.beats_king()
                conn.execute(
                    "UPDATE evals SET score_challenger = %s, score_king = %s, margin = %s,"
                    " batch_rank = %s, won = %s, finished_at = now() WHERE id = %s",
                    (
                        score.challenger.kl,
                        score.king.kl,
                        run.needed(score.king, score.margin).kl,
                        score.rank,
                        None if advanced else score is winner,
                        score.eval_id,
                    ),
                )
            for row in self.rows:
                if "invalid" in row:
                    db.finish(conn, row["id"], states.INVALID, row["invalid"])
                    continue
                guard.mark_used(conn, row["hotkey"], "eval", {"submission_id": str(row["id"])})
                won = winner is not None and row["id"] == winner.row["id"]
                db.finish(conn, row["id"], states.WON if won else states.LOST)

    def abort(self, error: str) -> None:
        # A partial round is never a leaderboard. Reclaim all members or none.
        conn = self.link.conn(check=True)
        with conn.transaction():
            self.renew()
            conn.execute(
                "UPDATE evals SET error = %s, finished_at = now()"
                " WHERE submission_id = ANY(%s) AND finished_at IS NULL",
                (error, [r["id"] for r in self.rows]),
            )
            for row in self.rows:
                # A missing upload must not block a whole competition indefinitely.
                if row is self.fetching:
                    row = db.one(
                        conn,
                        "UPDATE submissions SET attempts = attempts + 1 WHERE id = %s RETURNING *",
                        (row["id"],),
                    )
                    db.fail(
                        conn,
                        row,
                        back_to=states.UNIQUE,
                        error=error,
                        max_attempts=config.MAX_ATTEMPTS,
                    )
                else:
                    db.finish(conn, row["id"], states.UNIQUE, error, retry=True)


def run_once(
    link: db.Link,
    worker: str,
    teachers: Mapping[str, Teacher],
    data: Dataset,
    s: Settings,
    spec: ChainSpec,
    fetch: Fetch,
    scorer: run.Scorer,
    upload: Upload,
) -> bool:
    rows = db.claim_batch(link.conn(), worker, spec.interval_seconds, config.LEASE_S)
    if not rows:
        return False
    batch = Batch(link, worker, rows, data, s, fetch, scorer, upload)
    family, quant = rows[0]["family"], rows[0]["quant"]
    try:
        king = db.current_king(link.conn(), family, quant)
        teacher = teachers[family]
        margin = spec.kl_margin(family, quant)
        first = batch.play(rows, teacher, king, 1, margin)
        qualified = {r.row["id"] for r in first if r.beats_king()}
        finalists = [row for row in rows if row["id"] in qualified]
        final = []
        if finalists:
            final = batch.play(finalists, teacher, king, 2, margin)
        winner = final[0] if final and final[0].beats_king() else None
        batch.finish(first + final, winner)
    except Exception as exc:
        log.exception("batch for {}.{} failed", family, quant)
        batch.abort(str(exc))
        return False
    for score in first + final:
        summary = db.one(link.conn(), "SELECT * FROM evals WHERE id = %s", (score.eval_id,))
        upload(
            f"evals/{score.row['hotkey']}/{score.eval_id}/summary.json",
            json.dumps(summary, indent=2, default=str).encode(),
        )
    return True
