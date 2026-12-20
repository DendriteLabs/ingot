"""The daily batch: the service that rents the eval box and removes it, and the eval service's
drain on that box, both through the normal Postgres queue."""

import io
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from dotenv import dotenv_values

from common import db, states
from eval_batch import main as batches
from eval_batch.pod import Box, Pod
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


def test_empty_drain_never_touches_the_model_store(batch, conn, monkeypatch):
    monkeypatch.setattr(service.dataset, "fetch", lambda *_: pytest.fail("fetched data"))
    service.main()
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


HOST = "pod-host"


class FakeBox(Box):
    """Lium and the pod at the batch service's boundary: the pods Lium lists, the pod's status
    file, and every rent, removal, launch and tunnel."""

    def __init__(self) -> None:
        self.pods: dict[str, Pod] = {}
        self.node: str | None = "node-1"
        self.rent_error = ""
        self.status = ""
        self.env = ""
        self.bundle = b""
        self.calls: list[str] = []
        self.tunnels: list[subprocess.Popen[bytes]] = []

    def find(self, name: str) -> Pod | None:
        return self.pods.get(name)

    def offer(self) -> str | None:
        return self.node

    def rent(self, name: str, node: str) -> Pod:
        self.calls.append("rent")
        if self.rent_error:
            raise RuntimeError(self.rent_error)
        self.pods[name] = Pod(name, "RUNNING", ("ssh", "pod"), 12.0)
        return self.pods[name]

    def remove(self, name: str) -> None:
        self.calls.append("rm")
        del self.pods[name]

    def sh(
        self, pod: Pod, command: str, *, stdin: bytes | None = None, timeout: float = 600
    ) -> str:
        if "eval_batch_pod.sh" in command:
            self.calls.append("launch")
            self.status = "running"
        elif command.startswith("cat "):
            return self.status
        elif command.endswith("ingot.bundle"):
            self.bundle = stdin or b""
        elif command.endswith(".env"):
            self.env = (stdin or b"").decode()
        return {"hostname": HOST}.get(command, "the pod's log" if "tail" in command else "")

    def forward(self, pod: Pod, ports: Sequence[int]) -> subprocess.Popen[bytes]:
        self.calls.append("forward")
        self.tunnels.append(subprocess.Popen(["sleep", "30"]))
        return self.tunnels[-1]


@pytest.fixture
def box(monkeypatch, s, tmp_path):
    monkeypatch.setattr(batches, "_tunnel", None)
    monkeypatch.setattr(batches, "_unlisted", None)
    # the day started two to three hours ago: no test's clock reaches the next start
    started = (datetime.now(UTC) - timedelta(hours=2)).hour
    monkeypatch.setattr(batches.config, "BATCH_HOUR_UTC", started)
    s.artifacts_dir = tmp_path / "artifacts"
    box = FakeBox()
    yield box
    for tunnel in box.tunnels:
        tunnel.kill()


def due(conn, **who) -> uuid.UUID:
    """A submission that arrived before the day's start."""
    sid = submit(conn, **who)
    before = batches.cutoff(datetime.now(UTC)) - timedelta(minutes=1)
    conn.execute("UPDATE submissions SET created_at = %s WHERE id = %s", (before, sid))
    return sid


def tick(conn, s, box, *, after: float = 0) -> bool:
    """One step of the batch service, `after` seconds from now."""
    now = datetime.now(UTC) + timedelta(seconds=after)
    return batches.run_once(conn, s=s, box=box, now=now)


def running(conn, s, box) -> db.Row:
    """A batch whose pod is rented and started."""
    assert tick(conn, s, box) and tick(conn, s, box)
    return db.one(conn, "SELECT * FROM eval_batches ORDER BY id DESC LIMIT 1")


@pytest.mark.parametrize(
    ("hour", "day"), [(9, 20), (10, 21), (23, 21)], ids=["before", "at", "after"]
)
def test_the_day_starts_at_the_batch_hour(hour, day):
    now = datetime(2026, 12, 21, hour, 0, tzinfo=UTC)
    assert batches.cutoff(now) == datetime(2026, 12, day, 10, 0, tzinfo=UTC)


def arrived_late(conn):
    submit(conn)


def another_evaluator(conn):
    due(conn)
    db.register_worker(conn, "eval_service")


def a_live_lease(conn):
    conn.execute(
        "UPDATE submissions SET state = 'EVALUATING', lease_until = now() + interval '1 hour'"
        " WHERE id = %s",
        (due(conn),),
    )


def a_win_uncrowned(conn):
    due(conn)
    conn.execute("UPDATE submissions SET state = 'WON' WHERE id = %s", (due(conn, uid=8),))


@pytest.mark.parametrize(
    "queue", [lambda conn: None, arrived_late, another_evaluator, a_live_lease, a_win_uncrowned]
)
def test_no_box_is_rented_without_work_only_it_can_do(box, conn, s, queue):
    queue(conn)
    assert not tick(conn, s, box)
    assert not conn.execute("SELECT 1 FROM eval_batches").fetchall() and box.calls == []


def test_a_day_rents_one_box_drains_the_queue_and_removes_it(box, conn, s):
    s.postgres_password = "it's #1 \\ $HOME"
    sid = due(conn)
    batch = running(conn, s, box)
    assert (batch["state"], batch["host"], batch["price"]) == ("RUNNING", HOST, 12.0)
    assert box.bundle.startswith(b"# v")
    env = dotenv_values(stream=io.StringIO(box.env))
    assert env["INGOT_POSTGRES_PASSWORD"] == s.postgres_password
    assert (env["INGOT_POSTGRES_HOST"], env["INGOT_TEACHER_GPUS"]) == ("127.0.0.1", "0,1,2,3")
    assert not any("WALLET" in key or "SIGNING" in key for key in env)
    assert not tick(conn, s, box)
    # this service restarts: the batch carries on with the same pod and a new tunnel
    batches._tunnel = None
    assert not tick(conn, s, box)
    assert box.calls == ["rent", "launch", "forward", "forward"]
    conn.execute("UPDATE submissions SET state = 'LOST' WHERE id = %s", (sid,))
    box.status = "done 0"
    assert tick(conn, s, box)
    assert (s.artifacts_dir / "batches" / f"{batch['pod']}.log").read_text() == "the pod's log"
    assert not tick(conn, s, box) and box.pods == {}
    # Lium no longer lists it, which closes the batch only once that has lasted
    assert not tick(conn, s, box, after=10)
    assert db.one(conn, "SELECT removed_at FROM eval_batches")["removed_at"] is None
    assert tick(conn, s, box, after=10 + batches.config.GONE_S)
    closed = db.one(conn, "SELECT state, error, removed_at FROM eval_batches")
    assert (closed["state"], closed["error"]) == ("DONE", None) and closed["removed_at"]
    assert box.tunnels[-1].wait(5) == -signal.SIGTERM
    assert not tick(conn, s, box, after=20 + batches.config.GONE_S)
    assert box.calls.count("rent") == 1


def test_a_start_cut_short_is_not_made_twice(box, conn, s):
    due(conn)
    running(conn, s, box)
    conn.execute("UPDATE eval_batches SET state = 'RENTING', host = NULL")
    assert tick(conn, s, box)
    assert db.one(conn, "SELECT state, host FROM eval_batches") == {
        "state": "RUNNING",
        "host": HOST,
    }
    assert box.calls == ["rent", "launch"]


def test_a_lost_box_gives_its_claims_back_and_the_day_tries_three_rents(box, conn, s):
    held, other = due(conn), due(conn, hotkey="hk-2", uid=8)
    conn.execute("UPDATE submissions SET state = 'UNIQUE', attempts = 1 WHERE id = %s", (held,))
    running(conn, s, box)
    evaluator = f"eval_service@{HOST}"
    conn.execute(
        "INSERT INTO workers (name, service) VALUES (%s, 'eval_service'), ('v@elsewhere', 'v')",
        (evaluator,),
    )
    db.claim(conn, worker=evaluator, queued="UNIQUE", running="EVALUATING", lease_s=3600)
    db.claim(conn, worker="v@elsewhere", queued="SUBMITTED", running="VALIDATING", lease_s=3600)
    box.pods.clear()
    gone = batches.config.GONE_S
    assert not tick(conn, s, box, after=60)
    assert state(conn, held) == states.EVALUATING
    assert tick(conn, s, box, after=60 + gone) and tick(conn, s, box, after=60 + gone)
    row = db.one(
        conn, "SELECT state, attempts, lease_until FROM submissions WHERE id = %s", (held,)
    )
    assert row == {"state": states.UNIQUE, "attempts": 1, "lease_until": None}
    assert state(conn, other) == states.VALIDATING
    assert conn.execute("SELECT name FROM workers").fetchall() == [{"name": "v@elsewhere"}]
    box.rent_error = "no capacity"
    at = 60 + gone
    for _ in range(2):
        assert tick(conn, s, box, after=at) and tick(conn, s, box, after=at)
        # a pod the failed rent may have left gets the time to show up and be removed
        assert not tick(conn, s, box, after=at)
        at += gone
        assert tick(conn, s, box, after=at)
    assert not tick(conn, s, box, after=at)
    rows = conn.execute("SELECT state, error, removed_at FROM eval_batches ORDER BY id").fetchall()
    assert [r["state"] for r in rows] == ["FAILED"] * 3 and all(r["removed_at"] for r in rows)
    assert rows[0]["error"] == "the pod is gone" and "no capacity" in rows[2]["error"]
    assert box.calls.count("rent") == 3


@pytest.mark.parametrize("how", ["BROKEN", "exited 1"])
def test_a_box_that_breaks_or_whose_script_fails_is_removed(box, conn, s, how):
    due(conn)
    name = running(conn, s, box)["pod"]
    if how == "BROKEN":
        box.pods[name] = Pod(name, how, ("ssh", "pod"), 12.0)
    else:
        box.status = "done 1"
    assert tick(conn, s, box)
    assert how in db.one(conn, "SELECT error FROM eval_batches")["error"]
    assert not tick(conn, s, box) and box.calls[-1] == "rm"


def test_a_box_whose_evaluator_stops_claiming_or_runs_too_long_is_given_up(box, conn, s):
    sid = due(conn)
    running(conn, s, box)
    stall, longest = batches.config.STALL_S, batches.config.MAX_BATCH_S

    def claims(after: float) -> None:
        conn.execute(
            "INSERT INTO events (submission_id, state, worker, created_at)"
            " VALUES (%s, 'EVALUATING', %s, now() + make_interval(secs => %s))",
            (sid, f"eval_service@{HOST}", after),
        )

    # a cold box builds and reaches its first eval; later each eval is a claim
    assert not tick(conn, s, box, after=stall - 60)
    claims(stall)
    assert not tick(conn, s, box, after=2 * stall - 60)
    claims(longest)
    assert tick(conn, s, box, after=longest + 60)
    assert "still running" in db.one(conn, "SELECT error FROM eval_batches")["error"]
    conn.execute("UPDATE eval_batches SET state = 'RUNNING', error = NULL")
    conn.execute("DELETE FROM events")
    assert tick(conn, s, box, after=stall + 60)
    assert "claimed nothing" in db.one(conn, "SELECT error FROM eval_batches")["error"]


def test_a_batch_with_no_node_on_offer_is_dropped_when_its_work_is_gone(box, conn, s):
    sid = due(conn)
    box.node = None
    assert tick(conn, s, box) and not tick(conn, s, box)
    assert db.one(conn, "SELECT state, rented_at FROM eval_batches") == {
        "state": "RENTING",
        "rented_at": None,
    }
    conn.execute("UPDATE submissions SET state = 'LOST' WHERE id = %s", (sid,))
    assert not tick(conn, s, box)
    assert not conn.execute("SELECT 1 FROM eval_batches").fetchall() and box.calls == []


LIUM = """#!/bin/sh
echo "$@" >> "$0.calls"
case "$1" in
ps) echo '[{"name": "other", "status": "RUNNING"}, {"name": "ingot-eval-1", "status": "RUNNING",
  "price_per_hour": 11.84, "ssh_command": "ssh -p 2222 -o UserKnownHostsFile=/k root@10.0.0.1"}]' ;;
ls) echo '[{"huid": "small", "price_per_hour": 9.0, "disk_gb": 100},
  {"huid": "dear", "price_per_hour": 14.8, "disk_gb": 9000},
  {"huid": "cheap", "price_per_hour": 11.84, "disk_gb": 2717}]' ;;
up) echo '{"pod": {"name": "ingot-eval-1", "status": "RUNNING", "price_per_hour": 11.84,
  "ssh_command": null}, "termination_time": "2026-12-22T22:00:00"}' ;;
rm) [ "$2" = ingot-eval-1 ] || { echo pod_not_found >&2; exit 4; } ;;
esac
"""


def test_the_box_speaks_the_lium_cli(tmp_path, s):
    lium = tmp_path / "lium"
    lium.write_text(LIUM)
    lium.chmod(0o755)
    s.lium_bin = str(lium)
    box = Box(s)
    ssh = "ssh -o BatchMode=yes -o ConnectTimeout=20 -p 2222 -o UserKnownHostsFile=/k root@10.0.0.1"
    assert box.find("ingot-eval-1") == Pod("ingot-eval-1", "RUNNING", tuple(ssh.split()), 11.84)
    assert box.find("nobody") is None
    assert box.offer() == "cheap"
    assert box.rent("ingot-eval-1", "cheap").ssh == ()
    box.remove("ingot-eval-1")
    with pytest.raises(RuntimeError, match="pod_not_found"):
        box.remove("nobody")
    calls = Path(f"{lium}.calls").read_text().splitlines()
    assert calls[2] == "ls --gpu RTXPRO6000 --count 8 --tier secure --max-price 2.0" + (
        " --min-download 500 --format json"
    )
    # every rent carries Lium's own removal, and checks that all eight GPUs are there
    assert calls[3] == f"up cheap --name ingot-eval-1 --template_id {batches.config.TEMPLATE}" + (
        " --ttl 36h --verify-gpus --strict-gpus --no-backup --yes --json"
    )
    assert calls[4] == "rm ingot-eval-1 --name-only --yes --format json"
