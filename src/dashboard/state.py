"""Everything the page shows, in one document. Reign and weights come from common.reign, the
same rule the weight setter applies, so the page cannot disagree with the chain."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from common import db, models, reign, states
from common.config import ChainSpec, Settings
from dashboard import config
from model_validation import config as validation_config

ACTIVE = [
    states.SUBMITTED,
    states.VALIDATING,
    states.VALID,
    states.DEDUPING,
    states.UNIQUE,
    states.EVALUATING,
    states.WON,
    states.CROWNING,
]


# a duel's (king, challenger) KL under the current scoring rule, from its per-sample records
Rescore = Callable[[str, int], tuple[float, float] | None]


def build(
    conn: db.Conn,
    *,
    s: Settings,
    spec: ChainSpec,
    now: datetime | None = None,
    rescore: Rescore | None = None,
    schedules: Mapping[str, dict[str, Any]] | None = None,
) -> dict:
    """`schedules`: family -> common.teachers.describe() of a teacher that changes over time."""
    now = now or datetime.now(UTC)
    kings = _kings(conn, spec, rescore)
    names = {k["id"]: k["name"] for k in kings}
    competitions = _competitions(spec, kings, schedules or {})
    first = spec.open_quants[0]
    return {
        "updated_at": now,
        "netuid": s.netuid,
        "teacher": spec.teacher(first.family).repo,
        "genesis": first.genesis_repo,
        "links": {
            "github": config.GITHUB_URL,
            "dataset": f"https://huggingface.co/datasets/{spec.dataset_repo}"
            if spec.dataset_repo
            else None,
            "huggingface": f"https://huggingface.co/{s.king_hf_namespace}"
            if s.king_hf_namespace
            else None,
        },
        # the share of the king's KL the next eval's challenger must be closer by
        "margins": {"kl": first.kl_margin},
        "king": next(
            c["king"] for c in competitions if (c["family"], c["quant"]) == spec.open_pairs[0]
        ),
        "kings": kings,
        "competitions": competitions,
        "stats": _stats(conn),
        "reign": _reign(conn, spec, kings, now),
        "queue": _queue(conn, now),
        "history": _history(conn, names),
        "losers": _losers(conn, names, rescore),
        "fails": _fails(conn),
        "registration": _registration(conn, now),
    }


def _kings(conn: db.Conn, spec: ChainSpec, rescore: Rescore | None = None) -> list[dict[str, Any]]:
    rows = conn.execute(
        f"""
        SELECT k.id, k.submission_id, k.hotkey, k.uid, k.hf_repo, k.hf_file, k.crowned_at,
               k.family, k.quant, s.hotkey AS eval_hotkey,
               CASE WHEN k.submission_id IS NOT NULL THEN {db.ORDINAL} END AS ordinal,
               k.id < (SELECT max(g.id) FROM kings g WHERE g.submission_id IS NULL
                       AND g.family = k.family AND g.quant = k.quant) AS retired,
               COALESCE(w.score_challenger, first.score_king) AS score,
               w.score_challenger AS duel_challenger, w.score_king AS duel_king, w.id AS eval_id
        FROM kings k
        LEFT JOIN submissions s ON s.id = k.submission_id
        LEFT JOIN LATERAL (
            SELECT e.id, e.score_challenger, e.score_king FROM evals e
            WHERE e.submission_id = k.submission_id AND e.won ORDER BY e.id DESC LIMIT 1
        ) w ON TRUE
        LEFT JOIN LATERAL (
            SELECT e.score_king FROM evals e
            WHERE e.king_id = k.id AND e.score_king IS NOT NULL ORDER BY e.id LIMIT 1
        ) first ON TRUE
        ORDER BY k.id
        """
    ).fetchall()
    return [
        _rescored(
            {
                **{k: v for k, v in row.items() if k != "eval_hotkey"},
                # a mirrored king goes by the name it was published under
                "name": models.published_name(
                    row["hf_repo"] if row["ordinal"] else None,
                    reign.name(
                        row["ordinal"],
                        spec.king_name(row["family"], row["quant"]) if row["ordinal"] else "",
                    ),
                ),
            },
            rescore,
            row["eval_hotkey"],
            row["eval_id"],
        )
        for row in rows
    ]


def _competitions(
    spec: ChainSpec, kings: list[dict[str, Any]], schedules: Mapping[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    out = []
    for (family, quant), pair in spec.quants.items():
        own = [k for k in kings if (k["family"], k["quant"]) == (family, quant)]
        teacher = spec.teachers.get(family)
        out.append(
            {
                "id": f"{family}.{quant}",
                "family": family,
                "quant": quant,
                "label": pair.king_name,
                "open": not spec.closed(family, quant),
                "teacher": teacher.repo if teacher else None,
                "genesis": pair.genesis_repo,
                "margin": pair.kl_margin,
                "share": pair.emission_share,
                "slots": pair.slots,
                "king": own[-1] if own else None,
                # a teacher that changes over time: its head in force and when the next may come
                **({"teacher_schedule": schedules[family]} if family in schedules else {}),
            }
        )
    return out


def _rescored(
    row: dict[str, Any], rescore: Rescore | None, hotkey: str | None, eval_id: int | None
) -> dict[str, Any]:
    """The duel's scores under the current rule beside the stored ones, when they are known."""
    if rescore is None or hotkey is None or eval_id is None:
        return row
    scored = rescore(hotkey, eval_id)
    if scored is None:
        return row
    return {**row, "rescored_king": scored[0], "rescored_challenger": scored[1]}


def token_weighted(samples: list[dict[str, Any]]) -> tuple[float, float] | None:
    """(king, challenger) KL over the records both roles scored, as eval_service.run.by_domain
    forms a score: within a domain every answer token weighs the same, the domains weigh by their
    shares of the samples; records without a domain form one stratum. None without a scored
    record."""
    totals: dict[str, list[float]] = {}
    for r in samples:
        runs = r.get("runs") or {}
        king, challenger = _kl(runs.get("king")), _kl(runs.get("challenger"))
        n = r.get("answer_tokens") or 0
        if king is None or challenger is None or n <= 0:
            continue
        t = totals.setdefault(r.get("domain") or "", [0.0, 0.0, 0.0, 0.0])
        t[0] += king * n
        t[1] += challenger * n
        t[2] += n
        t[3] += 1
    if not totals:
        return None
    count = sum(t[3] for t in totals.values())
    return (
        sum(t[3] / count * t[0] / t[2] for t in totals.values()),
        sum(t[3] / count * t[1] / t[2] for t in totals.values()),
    )


def _kl(run: Any) -> float | None:
    """A role's per-token KL mean from its record, None when it did not score."""
    value = (run or {}).get("kl")
    return float(value) if isinstance(value, int | float) and math.isfinite(value) else None


# the files eval_service uploads for every eval, under evals/<hotkey>/<eval id>/, and their types
ARTIFACTS = {"summary.json": "application/json", "samples.jsonl": "application/x-ndjson"}


def eval_detail(conn: db.Conn, eval_id: int, *, s: Settings, spec: ChainSpec) -> dict | None:
    """One eval's page: its row, who ran it against which king, and its per-sample records from
    the local copy of the artifacts bucket. None when there is no such eval."""
    row = conn.execute(
        "SELECT e.*, s.hotkey, s.uid, s.family, s.quant FROM evals e"
        " JOIN submissions s ON s.id = e.submission_id WHERE e.id = %s",
        (eval_id,),
    ).fetchone()
    if row is None:
        return None
    kings = _kings(conn, spec)
    names = {k["id"]: k["name"] for k in kings}
    crowned = next(
        (k["name"] for k in kings if row["won"] and k["submission_id"] == row["submission_id"]),
        None,
    )
    folder = artifact_dir(s, row["hotkey"], eval_id)
    samples = folder / "samples.jsonl"
    records = (
        [json.loads(line) for line in samples.read_text().splitlines() if line]
        if samples.exists()
        else []
    )
    scored = token_weighted(records)
    return {
        "eval": {k: v for k, v in row.items() if k not in ("hotkey", "uid", "family", "quant")},
        "hotkey": row["hotkey"],
        "uid": row["uid"],
        "family": row["family"],
        "quant": row["quant"],
        "competition": spec.king_name(row["family"], row["quant"]),
        "king": names.get(row["king_id"], "?"),
        "crowned_as": crowned,
        "teacher": row["teacher"].partition("@")[0],
        "netuid": s.netuid,
        "links": {"github": config.GITHUB_URL},
        "samples": records,
        # the duel under the current scoring rule, what the kings chart chains
        "rescored": {"king": scored[0], "challenger": scored[1]} if scored else None,
        "artifacts": [name for name in ARTIFACTS if (folder / name).exists()],
    }


def artifact_dir(s: Settings, hotkey: str, eval_id: int) -> Path:
    return s.artifacts_dir / "evals" / hotkey / str(eval_id)


def _stats(conn: db.Conn) -> dict[str, int]:
    return db.one(
        conn,
        """
        SELECT (SELECT count(*) FROM evals WHERE won IS NOT NULL) AS evaluated,
               (SELECT count(*) FROM kings WHERE submission_id IS NOT NULL) AS crowned,
               (SELECT count(*) FROM submissions
                WHERE state IN ('SUBMITTED', 'VALIDATING', 'VALID', 'DEDUPING', 'UNIQUE',
                                'EVALUATING')) AS queued
        """,
    )


def _reign(
    conn: db.Conn, spec: ChainSpec, kings: list[dict[str, Any]], now: datetime
) -> dict[str, Any]:
    hotkeys = {
        r["uid"]: r["hotkey"] for r in conn.execute("SELECT uid, hotkey FROM neurons").fetchall()
    }
    by_id = {k["id"]: k for k in kings}
    reigning = [by_id[r["id"]] for r in db.paid_kings(conn, spec)]
    by_rule = [
        reign.King(
            k["uid"],
            k["hotkey"],
            k["crowned_at"],
            spec.paid_share(k["family"], k["quant"]),
        )
        for k in reigning
    ]
    paid = set(reign.paid(by_rule, now))
    rows = []
    for king, rule in zip(reigning, by_rule, strict=True):
        # a reigning king whose uid now belongs to another hotkey is paid nothing; not listed
        if rule not in paid or hotkeys.get(king["uid"]) != king["hotkey"]:
            continue
        rows.append(
            {
                **{k: king[k] for k in ("name", "uid", "hotkey", "hf_repo", "family", "quant")},
                "crowned_at": king["crowned_at"],
                "ends_at": reign.ends_at(king["crowned_at"]),
                "weight": rule.share,
            }
        )
    weights = reign.weights(by_rule, now, hotkeys)
    return {
        "slots": sum(q.slots for q in spec.open_quants),
        "share": spec.open_quants[0].slot_share,
        "reign_days": reign.REIGN_DAYS,
        "kings": sorted(rows, key=lambda r: r["crowned_at"], reverse=True),
        "burn": {"uid": reign.BURN_UID, "weight": weights.get(reign.BURN_UID, 0.0)},
    }


# eval id -> (samples_done, when the dashboard first saw that count); progress is written to the
# eval row alone, so the queue's updated time is advanced here each time the count moves
_progress_seen: dict[int, tuple[int, datetime]] = {}


def _queue(conn: db.Conn, now: datetime | None = None) -> dict[str, Any]:
    counts = conn.execute(
        "SELECT state, count(*) AS n FROM submissions WHERE state = ANY(%s) GROUP BY state",
        (ACTIVE,),
    ).fetchall()
    rows = conn.execute(
        """
        SELECT s.id, s.hotkey, s.uid, s.family, s.quant, s.state, s.created_at, s.updated_at,
               e.id AS eval_id, e.samples_done, e.sample_count, e.started_at AS eval_started_at
        FROM submissions s
        LEFT JOIN LATERAL (
            SELECT id, samples_done, sample_count, started_at FROM evals
            WHERE submission_id = s.id AND finished_at IS NULL AND s.state = 'EVALUATING'
            ORDER BY id DESC LIMIT 1
        ) e ON true
        WHERE s.state = ANY(%s)
        ORDER BY s.state = 'EVALUATING' DESC, s.created_at
        LIMIT %s
        """,
        (ACTIVE, config.QUEUE_LIMIT),
    ).fetchall()
    now = now or datetime.now(UTC)
    live = {r["eval_id"] for r in rows if r["eval_id"] is not None}
    for stale in _progress_seen.keys() - live:
        del _progress_seen[stale]
    for r in rows:
        if r["eval_id"] is None:
            continue
        seen = _progress_seen.get(r["eval_id"])
        if seen is None or seen[0] != r["samples_done"]:
            seen = (r["samples_done"], now)
            _progress_seen[r["eval_id"]] = seen
        r["updated_at"] = max(r["updated_at"], seen[1])
    counted = {state: 0 for state in ACTIVE} | {r["state"]: r["n"] for r in counts}
    for r in rows:
        if r["state"] == states.EVALUATING and r["eval_id"] is None:
            r["state"] = states.UNIQUE
            counted[states.EVALUATING] -= 1
            counted[states.UNIQUE] += 1
    return {"counts": counted, "rows": rows}


def _history(conn: db.Conn, names: dict[int, str]) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT e.id, e.started_at, e.finished_at, e.king_id, e.sample_count, e.margin,
               e.dist_margin, e.score_challenger, e.score_king, e.dist_challenger, e.dist_king,
               e.won, e.error, e.batch_start, e.batch_round, e.batch_rank,
               s.hotkey, s.uid, s.family, s.quant
        FROM evals e JOIN submissions s ON s.id = e.submission_id
        ORDER BY e.id DESC LIMIT %s
        """,
        (config.HISTORY_LIMIT,),
    ).fetchall()
    return [{**row, "king": names.get(row["king_id"], "?")} for row in rows]


def _losers(
    conn: db.Conn, names: dict[int, str], rescore: Rescore | None = None
) -> list[dict[str, Any]]:
    """Every scored duel the challenger lost, oldest first, for the kings chart."""
    rows = conn.execute(
        """
        SELECT * FROM (
            SELECT e.id, e.finished_at, e.king_id, e.score_challenger, e.score_king, s.uid,
                   s.hotkey, s.family, s.quant
            FROM evals e JOIN submissions s ON s.id = e.submission_id
            WHERE e.won = FALSE AND e.score_challenger IS NOT NULL AND e.score_king IS NOT NULL
            ORDER BY e.id DESC LIMIT %s
        ) l ORDER BY id
        """,
        (config.LOSERS_LIMIT,),
    ).fetchall()
    return [
        _rescored(
            {**row, "king": names.get(row["king_id"], "?")}, rescore, row["hotkey"], row["id"]
        )
        for row in rows
    ]


def _registration(conn: db.Conn, now: datetime) -> list[tuple[float, int, float]]:
    """(unix seconds, block, TAO) for every sample in the chart's window, oldest first."""
    rows = conn.execute(
        "SELECT at, block, burn_rao FROM registration_prices WHERE at > %s ORDER BY at",
        (now - timedelta(hours=config.REGISTRATION_HOURS),),
    ).fetchall()
    return [(r["at"].timestamp(), r["block"], r["burn_rao"] / 1e9) for r in rows]


def _fails(conn: db.Conn) -> list[dict[str, Any]]:
    return conn.execute(
        """
        SELECT f.*,
               GREATEST(%s - (SELECT count(*) FROM submissions s
                              WHERE s.hotkey = f.hotkey AND s.state = 'INVALID'), 0)
                   AS invalid_left,
               u.hotkey IS NOT NULL AS barred,
               u.source AS barred_by,
               u.created_at AS barred_at
        FROM (
            SELECT hotkey, uid, family, quant, state AS stage, error AS reason, updated_at AS at
            FROM submissions WHERE state IN ('INVALID', 'DUPLICATE', 'FAILED')
            UNION ALL
            SELECT hotkey, uid, family, quant, 'UPLOAD' AS stage, fault_message AS reason,
                   updated_at AS at
            FROM private_registrations WHERE state = 'FAILED'
        ) f LEFT JOIN used_hotkeys u ON u.hotkey = f.hotkey
        ORDER BY f.at DESC LIMIT %s
        """,
        (validation_config.MAX_INVALID, config.FAILS_LIMIT),
    ).fetchall()
