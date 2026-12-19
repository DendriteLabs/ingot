"""Manual GPU batches through the service entrypoint with the normal Postgres queue."""

import json
import signal
import sys
import time
from functools import partial
from types import SimpleNamespace

import pytest

from common import db, states
from eval_service import main as service
from promoter import main as promoter
from tests.conftest import state, submit
from tests.test_pipeline import DATA, WORKER, duel, fetch, no_upload


@pytest.fixture
def batch(monkeypatch, s, conn, tmp_path):
    conn.execute("INSERT INTO workers (name, service) VALUES (%s, 'test')", (WORKER,))
    monkeypatch.setattr(db, "settings", lambda: s)
    monkeypatch.setattr(service, "settings", lambda: s)
    monkeypatch.setattr(sys, "argv", ["ingot-eval-service", "--drain"])
    monkeypatch.setattr(service, "_pending", None)
    monkeypatch.setattr(service, "_claiming", None)
    monkeypatch.setattr(service.servers, "HIDDEN_STATES_DIR", tmp_path / "states")
    monkeypatch.setattr(service, "_sweep_abandoned", lambda: None)
    monkeypatch.setattr(service.dataset, "fetch", lambda *_: DATA)
    monkeypatch.setattr(service.config, "SAMPLES_PER_DOMAIN", 4)
    monkeypatch.setattr(service.run, "load_tokenizer", lambda _: None)
    monkeypatch.setattr(service.run, "fits", lambda *_: None)
    original = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, original)


def test_queue_and_empty_drain_never_touch_the_model_store(batch, conn, monkeypatch, capsys):
    monkeypatch.setattr(service.dataset, "fetch", lambda *_: pytest.fail("fetched data"))
    service.main()
    assert json.loads(capsys.readouterr().out) == []
    sid = submit(conn)
    monkeypatch.setattr(sys, "argv", ["ingot-eval-service", "--queue"])
    service.main()
    (row,) = json.loads(capsys.readouterr().out)
    assert (row["state"], row["jobs"], row["leased"]) == (states.SUBMITTED, 1, 0)
    assert state(conn, sid) == states.SUBMITTED
    assert not conn.execute("SELECT * FROM workers WHERE service = 'eval_service'").fetchall()


def test_drain_waits_for_upstream_prefetch_and_last_crown(batch, s, spec, conn, monkeypatch):
    s.king_hf_namespace = ""
    conn.execute(
        "INSERT INTO kings (family, quant, model_uri) VALUES ('qwen38_27b', 'q2', 'org/k@main')"
    )
    first, second = submit(conn), submit(conn, hotkey="hk-2", uid=8)
    conn.execute("UPDATE submissions SET family = 'qwen38_27b', quant = 'q2'")
    fetched, seen = [], []

    def snapshot(repo, _revision):
        fetched.append(repo)
        return s.model_cache_dir / "teacher"

    def score(teacher, challenger, king, samples, **kwargs):
        thread = service._claiming
        assert thread is not None
        thread.join(timeout=3)
        assert not thread.is_alive()
        seen.append((challenger, king))
        return duel(0.1, 0.5)(teacher, challenger, king, samples)

    def advance(_seconds):
        if state(conn, first) == states.SUBMITTED:
            conn.execute("UPDATE submissions SET state = 'UNIQUE'")
        else:
            assert promoter.run_once(conn, worker=WORKER, s=s, spec=spec, fetch=fetch)

    monkeypatch.setattr(service, "time", SimpleNamespace(monotonic=time.monotonic, sleep=advance))
    monkeypatch.setattr(service, "Teachers", partial(service.Teachers, snapshot=snapshot))
    monkeypatch.setattr(
        service,
        "run_once",
        partial(
            service.run_once,
            fetch=fetch,
            scorer=score,
            upload=no_upload,
            prefetcher=lambda *_: SimpleNamespace(result=dict),
        ),
    )
    service.main()
    assert fetched == [spec.teacher("qwen38_27b").repo]
    assert len(seen) == 2 and seen[1][1] == seen[0][0]
    assert [state(conn, sid) for sid in (first, second)] == [states.CROWNED] * 2
    assert db.one(conn, "SELECT state FROM workers WHERE service = 'eval_service'") == {
        "state": "OFFLINE"
    }


def test_drain_cannot_claim_someone_elses_lease_or_undo_an_operator_drain(batch, conn):
    sid = submit(conn)
    conn.execute(
        "UPDATE submissions SET quant = 'q2', state = 'EVALUATING',"
        " lease_until = now() + interval '1 hour'"
    )
    with pytest.raises(RuntimeError, match="lease"):
        service.main()
    assert state(conn, sid) == states.EVALUATING
    conn.execute("UPDATE submissions SET state = 'UNIQUE', lease_until = NULL")
    worker = db.register_worker(conn, "eval_service")
    conn.execute("UPDATE workers SET state = 'DRAINING' WHERE name = %s", (worker,))
    with pytest.raises(RuntimeError, match="DRAINING"):
        service.main()
    assert state(conn, sid) == states.UNIQUE
    saved = db.one(conn, "SELECT state FROM workers WHERE name = %s", (worker,))
    assert saved["state"] == "DRAINING"


@pytest.mark.parametrize("ahead", [False, True])
def test_cold_fetch_failure_leaves_the_job_ready(batch, conn, s, spec, monkeypatch, ahead):
    if ahead:
        conn.execute(
            "INSERT INTO kings (family, quant, model_uri) VALUES ('qwen38_27b', 'q2', 'org/k@main')"
        )
        submit(conn)
        conn.execute("UPDATE submissions SET quant = 'q2', state = 'UNIQUE'")
    sid = submit(conn, hotkey="hk-2", uid=8)
    conn.execute(
        "UPDATE submissions SET family='qwen4_35b', quant='q2', state='UNIQUE', attempts=1"
        " WHERE id = %s",
        (sid,),
    )

    def snapshot(repo, _revision):
        if repo == spec.teacher("qwen38_27b").repo:
            return s.model_cache_dir / "teacher"
        raise OSError("no teacher volume")

    monkeypatch.setattr(service, "Teachers", partial(service.Teachers, snapshot=snapshot))
    monkeypatch.setattr(
        service,
        "run_once",
        partial(service.run_once, fetch=fetch, scorer=duel(0.5, 0.1), upload=no_upload),
    )
    with pytest.raises(OSError, match="no teacher volume"):
        service.main()
    assert state(conn, sid) == states.UNIQUE
    row = db.one(conn, "SELECT attempts, lease_until FROM submissions WHERE id = %s", (sid,))
    assert row == {"attempts": 1, "lease_until": None}
    assert not conn.execute("SELECT * FROM evals WHERE submission_id = %s", (sid,)).fetchall()
