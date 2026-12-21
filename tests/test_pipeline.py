"""The path every submission takes: submit → validate → eval → crown → weights, through the
real database, with the chain, model stores and GPU faked at each service's boundary."""

from __future__ import annotations

import json
import zlib
from collections.abc import Iterator, Sequence
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

import pytest

from chain_reader import signals
from common import chain, db, guard, states
from common.chain import PrivateSignal
from common.config import chain_spec
from dashboard import state as dashboard_state
from eval_service import config as eval_config
from eval_service import main as eval_service
from eval_service import run, servers
from eval_service.dataset import Dataset, Sample
from eval_service.run import Duel, Score, Scorer
from model_dedup import config as dedup_config
from model_dedup import main as model_dedup
from model_dedup.bank import AUDIT, BANK, GENESIS
from model_dedup.main import Deduper, Fingerprint
from model_dedup.verdict import Verdict
from model_validation import config as validation_config
from model_validation import main as model_validation
from private_store.contracts import activation_signal_payload
from promoter import main as promoter
from tests.conftest import (
    crown_genesis,
    fingerprint,
    fp8_spec,
    quantization_error,
    state,
    submit,
)
from tests.test_db_reconnect import drop_others
from weight_setter import main as weight_setter

DATA = Dataset(
    samples=[Sample(f"s{i}", [{"role": "user", "content": f"sample {i}"}]) for i in range(10)],
    sha256="d1",
)
TEACHER = Path("/teacher")
TEACHERS = {"qwen38_27b": eval_service.Teacher("org/teacher@main", TEACHER)}
WORKER = "test"


@pytest.fixture(autouse=True)
def rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_config, "SAMPLES_PER_DOMAIN", 4)
    monkeypatch.setattr(validation_config, "MAX_ATTEMPTS", 2)
    # an eval claimed ahead by one test must not reach the next
    monkeypatch.setattr(eval_service, "_pending", None)
    monkeypatch.setattr(eval_service, "_claiming", None)


@pytest.fixture(autouse=True)
def worker(conn) -> Iterator[None]:
    conn.execute("INSERT INTO workers (name, service) VALUES (%s, %s)", (WORKER, "test"))
    yield
    if eval_service._claiming is not None:
        eval_service._claiming.join()


def fetch(uri: str, _cache: Path) -> Path:
    """The "model directory" is the uri, so a scorer can tell the upload from the king."""
    return Path(uri)


def valid(_model_dir: Path, **_: object) -> str | None:
    return None


def listing(_uri: str) -> list[str]:
    return [*chain_spec().required_files, "model.safetensors"]


def duel(challenger: float, king: float) -> Scorer:
    """A scorer that returns the given KLs."""

    def score(
        _teacher: Path, _challenger: Path, _king: Path, samples: Sequence[Sample], **_: object
    ) -> Duel:
        return Duel(
            Score(challenger),
            Score(king),
            samples=[{"sample_id": sample.id} for sample in samples],
        )

    return score


def no_upload(_key: str, _body: bytes) -> None:
    return None


class FakeArtifacts(dict):
    """The R2 artifacts bucket: key -> uploaded bytes."""

    def __call__(self, key: str, body: bytes) -> str:
        self[key] = body
        return f"s3://artifacts/{key}"


def validate(conn, s, spec, **kwargs) -> bool:
    return model_validation.run_once(
        conn,
        worker=WORKER,
        s=s,
        spec=spec,
        fetch=fetch,
        list_files=listing,
        check=kwargs.get("check", valid),
        upload=kwargs.get("upload", no_upload),
    )


class FakeBank:
    """The OpenSearch bank at the service boundary: the banked fingerprints and every put."""

    def __init__(self, banked: dict[str, dict] | None = None) -> None:
        self.banked = dict(banked or {})
        self.puts: list[tuple[str, str]] = []

    def shortlist(self, fp: dict, *, hotkey: str, coldkey: str | None) -> dict[str, dict]:
        return dict(self.banked)

    def put(
        self,
        bank_id: str,
        fp: dict,
        *,
        status: str,
        model_uri: str,
        hotkey: str | None = None,
        coldkey: str | None = None,
        verdict: Verdict | None = None,
    ) -> None:
        self.puts.append((bank_id, status))
        if status == BANK:
            self.banked[bank_id] = fp


def own_error(model_dir: Path) -> dict:
    """Every upload quantized independently: an error of its own."""
    return fingerprint(quantization_error(zlib.crc32(str(model_dir).encode())))


def dedup(
    conn, s, bank: FakeBank | None = None, fp: Fingerprint = own_error, upload=no_upload
) -> bool:
    deduper = Deduper(bank or FakeBank(), fp)
    return model_dedup.run_once(
        conn,
        worker=WORKER,
        s=s,
        dedupers=lambda _family, _quant: deduper,
        fetch=fetch,
        upload=upload,
    )


def evaluate(conn, s, scorer: Scorer, upload=no_upload, prefetcher=None) -> bool:
    return eval_service.run_once(
        db.Link(conn),
        worker=WORKER,
        teachers=TEACHERS,
        data=DATA,
        s=s,
        spec=fp8_spec(),
        fetch=fetch,
        scorer=scorer,
        upload=upload,
        **({"prefetcher": prefetcher} if prefetcher else {}),
    )


class FakeChain:
    def __init__(self, block: int, hotkeys: dict[int, str]) -> None:
        self.current, self.hotkeys = block, hotkeys
        self.calls: list[tuple[list[int], list[float]]] = []

    def block(self) -> int:
        return self.current

    def hotkey_by_uid(self, netuid: int) -> dict[int, str]:
        return self.hotkeys

    def set_weights(
        self, *, netuid: int, uids: list[int], weights: list[float]
    ) -> tuple[bool, str]:
        self.calls.append((uids, weights))
        return True, ""


def test_challenger_beats_king_and_gets_paid(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn, hotkey="hk-1", uid=7)

    assert validate(conn, s, spec)
    assert state(conn, sid) == states.VALID

    bank = FakeBank()
    assert dedup(conn, s, bank)
    assert state(conn, sid) == states.UNIQUE
    assert bank.puts == [(str(sid), BANK)], "a unique model joins the bank"
    run = db.one(conn, "SELECT duplicate, compared, finished_at FROM dedups")
    assert run["duplicate"] is False and run["compared"] == 0 and run["finished_at"]

    assert evaluate(conn, s, duel(0.1, 0.5))
    assert state(conn, sid) == states.WON
    ev = db.one(conn, "SELECT * FROM evals")
    assert ev["won"] and (ev["score_challenger"], ev["score_king"], ev["sample_count"]) == (
        0.1,
        0.5,
        4,
    )
    assert (ev["teacher"], ev["dataset_hash"]) == ("org/teacher@main", "d1")
    assert (ev["dist_challenger"], ev["dist_king"], ev["noise_kl"]) == (None, None, None)
    assert (s.eval_work_dir / "results" / f"{ev['id']}.jsonl").exists()
    assert guard.is_used(conn, "hk-1"), "an evaluated hotkey is spent, win or lose"

    published: list[str] = []

    def publish(_model_dir: Path, repo: str, _card: str, _pair: object, _extra: object) -> str:
        published.append(repo)
        return "url"

    assert promoter.run_once(conn, worker=WORKER, s=s, spec=spec, fetch=fetch, publish=publish)
    assert state(conn, sid) == states.CROWNED
    king = db.one(conn, "SELECT * FROM kings ORDER BY id DESC LIMIT 1")
    assert king["submission_id"] == sid and king["uid"] == 7
    assert published == [king["hf_repo"]] == ["ingot-test/Ingot-I-27B-FP8"]

    chain = FakeChain(block=1000, hotkeys={7: "hk-1"})
    assert weight_setter.run_once(conn, chain, worker=WORKER, s=s, spec=fp8_spec())
    assert chain.calls == [([0, 7], [0.5, 0.5])]
    ws = db.one(conn, "SELECT ok, kings FROM weight_sets")
    assert ws["ok"] and ws["kings"] == [king["id"]], "crowned kings only, never genesis"
    chain.current = 1050
    assert not weight_setter.run_once(conn, chain, worker=WORKER, s=s, spec=fp8_spec()), (
        "rate limited for SET_RATE_BLOCKS"
    )


def test_losing_challenger_leaves_the_king(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn, hotkey="hk-2", uid=8)
    validate(conn, s, spec)
    dedup(conn, s)

    assert evaluate(conn, s, duel(0.5, 0.1))
    assert state(conn, sid) == states.LOST
    assert db.one(conn, "SELECT count(*) AS n FROM kings")["n"] == 1
    assert not promoter.run_once(
        conn, worker=WORKER, s=s, spec=spec, fetch=fetch, publish=lambda *_: "url"
    )

    chain = FakeChain(block=1000, hotkeys={8: "hk-2"})
    weight_setter.run_once(conn, chain, worker=WORKER, s=s, spec=fp8_spec())
    assert chain.calls == [([0], [1.0])], "genesis has no uid, so everything burns"


def test_within_margin_is_not_a_win(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn)
    validate(conn, s, spec)
    dedup(conn, s)
    evaluate(conn, s, duel(0.48, 0.5))
    assert state(conn, sid) == states.LOST, "4% better than the king is inside the 5% margin"


def test_invalid_model_is_terminal(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn)
    validate(conn, s, spec, check=lambda *_a, **_k: "safetensors total 2 bytes, genesis has 1")
    assert state(conn, sid) == states.INVALID
    assert (
        db.one(conn, "SELECT error FROM submissions")["error"]
        == "safetensors total 2 bytes, genesis has 1"
    )
    assert not evaluate(conn, s, duel(0, 1))


def test_crashing_stage_retries_then_fails(conn, s, spec):
    sid = submit(conn)

    def boom(*_a, **_k):
        raise RuntimeError("R2 is down")

    model_validation.run_once(
        conn,
        worker=WORKER,
        s=s,
        spec=spec,
        fetch=boom,
        list_files=listing,
        check=valid,
    )
    row = db.one(conn, "SELECT state, attempts, error FROM submissions")
    assert (row["state"], row["attempts"]) == (states.SUBMITTED, 1) and "R2 is down" in row["error"]

    model_validation.run_once(
        conn,
        worker=WORKER,
        s=s,
        spec=spec,
        fetch=boom,
        list_files=listing,
        check=valid,
    )
    assert state(conn, sid) == states.FAILED, "MAX_ATTEMPTS=2 is spent"


def test_expired_lease_is_reclaimed(conn, s, spec):
    sid = submit(conn)
    conn.execute(
        "UPDATE submissions SET state = 'VALIDATING', attempts = 1,"
        " lease_until = now() - interval '1 second'"
    )

    validate(conn, s, spec)
    assert state(conn, sid) == states.VALID
    events = conn.execute(
        "SELECT state, worker FROM events WHERE submission_id = %s ORDER BY id", (sid,)
    ).fetchall()
    assert [(e["state"], e["worker"]) for e in events] == [
        (states.VALIDATING, WORKER),
        (states.VALID, None),
    ]


def test_evaluator_waits_for_the_promoter(conn, s):
    crown_genesis(conn)
    won = submit(conn, hotkey="hk-won", uid=1)
    conn.execute("UPDATE submissions SET state = 'WON' WHERE id = %s", (won,))
    waiting = submit(conn, hotkey="hk-next", uid=2)
    conn.execute("UPDATE submissions SET state = 'UNIQUE' WHERE id = %s", (waiting,))

    assert not evaluate(conn, s, duel(0, 1))
    assert state(conn, waiting) == states.UNIQUE


def test_the_next_eval_faces_the_new_king(conn, s, spec):
    """A win in a long queue: the following eval waits for the crown, then meets the new king."""
    crown_genesis(conn)
    first, second = submit(conn, hotkey="hk-1", uid=7), submit(conn, hotkey="hk-2", uid=8)
    validate(conn, s, spec)
    validate(conn, s, spec)
    dedup(conn, s)
    dedup(conn, s)

    def score(
        _teacher: Path, challenger: Path, king: Path, samples: Sequence[Sample], **_: object
    ) -> Duel:
        def of(model: Path) -> Score:
            return Score(0.1 if "hk-1" in str(model) else 0.5)

        records = [{"sample_id": sample.id} for sample in samples]
        return Duel(of(challenger), of(king), samples=records)

    assert evaluate(conn, s, score) and state(conn, first) == states.WON
    assert not evaluate(conn, s, score), "the queue waits while the winner is crowned"
    assert promoter.run_once(
        conn, worker=WORKER, s=s, spec=spec, fetch=fetch, publish=lambda *_: "url"
    )
    new_king = db.one(conn, "SELECT id, submission_id FROM kings ORDER BY id DESC LIMIT 1")
    assert new_king["submission_id"] == first

    assert evaluate(conn, s, score) and state(conn, second) == states.LOST
    faced = db.one(conn, "SELECT king_id FROM evals WHERE submission_id = %s", (second,))
    assert faced["king_id"] == new_king["id"]


def test_the_next_eval_is_claimed_and_answered_ahead(conn, s, spec):
    """While a duel drains its teacher, the next submission is claimed and drawn and the teacher
    starts answering it; that eval then skips those answers' teacher stage, and still faces the
    king the duel before it crowned."""
    crown_genesis(conn)
    first, second = submit(conn, hotkey="hk-1", uid=7), submit(conn, hotkey="hk-2", uid=8)
    for _ in range(2):
        validate(conn, s, spec)
        dedup(conn, s)
    seen: list[dict] = []

    class FakePrefetch:
        def __init__(self, _teacher_dir: Path, drawn: Sequence[Sample], _family: str) -> None:
            self.drawn = drawn

        def result(self) -> dict:
            out = {}
            for i in range(len(self.drawn)):
                future: Future = Future()
                future.set_result(([1, 2], "f"))
                out[i] = future
            return out

    def claimed_ahead() -> None:
        thread = eval_service._claiming
        assert thread is not None
        thread.join()

    def score(
        _teacher: Path,
        challenger: Path,
        king: Path,
        samples: Sequence[Sample],
        *,
        prefetched: dict,
        **_: object,
    ) -> Duel:
        seen.append(dict(prefetched))
        # a real duel runs for minutes; here the claim taken at its start must land before the
        # verdict, which would close the queue for the coronation
        claimed_ahead()

        def of(model: Path) -> Score:
            return Score(0.1 if "hk-1" in str(model) else 0.5)

        records = [{"sample_id": sample.id} for sample in samples]
        return Duel(of(challenger), of(king), samples=records)

    assert evaluate(conn, s, score, prefetcher=FakePrefetch) and state(conn, first) == states.WON
    claimed_ahead()
    assert state(conn, second) == states.EVALUATING, "claimed while the first duel ran"
    assert db.one(conn, "SELECT count(*) AS n FROM evals")["n"] == 1, "its eval starts later"
    assert promoter.run_once(
        conn, worker=WORKER, s=s, spec=spec, fetch=fetch, publish=lambda *_: "url"
    )
    assert evaluate(conn, s, score, prefetcher=FakePrefetch) and state(conn, second) == states.LOST
    new_king = db.one(conn, "SELECT id FROM kings ORDER BY id DESC LIMIT 1")["id"]
    faced = db.one(conn, "SELECT king_id FROM evals WHERE submission_id = %s", (second,))
    assert faced["king_id"] == new_king
    answered = {i: f.result() for i, f in seen[1].items()}
    assert seen[0] == {} and answered == {i: ([1, 2], "f") for i in range(4)}


def test_one_eval_at_a_time(conn, s):
    crown_genesis(conn)
    running = submit(conn, hotkey="hk-busy", uid=1)
    conn.execute(
        "UPDATE submissions SET state = 'EVALUATING', lease_until = now() + interval '1 hour'"
        " WHERE id = %s",
        (running,),
    )
    waiting = submit(conn, hotkey="hk-next", uid=2)
    conn.execute("UPDATE submissions SET state = 'UNIQUE' WHERE id = %s", (waiting,))

    assert not evaluate(conn, s, duel(0, 1))
    assert state(conn, waiting) == states.UNIQUE


@pytest.mark.usefixtures("fp8_open")
def test_used_hotkey_cannot_activate_again(conn):
    payload = activation_signal_payload(bytes(32), family="qwen38_27b", quant="fp8")
    fresh_hotkey, spent_hotkey = "5Fresh" + "A" * 42, "5Spent" + "B" * 42  # SS58-shaped
    fresh = PrivateSignal("activate", 97, 10, 3, fresh_hotkey, payload)
    spent = PrivateSignal("activate", 97, 10, 4, spent_hotkey, payload)
    guard.mark_used(conn, spent_hotkey, "eval")

    assert signals.handle(conn, [fresh, spent]) == 1
    rows = conn.execute("SELECT hotkey, state FROM private_registrations").fetchall()
    assert [(r["hotkey"], r["state"]) for r in rows] == [(fresh_hotkey, "ACTIVATED")]

    assert signals.handle(conn, [fresh, spent]) == 0, "the rescan next tick changes nothing"
    seen = conn.execute("SELECT hotkey, block, kind FROM commits ORDER BY hotkey").fetchall()
    assert [(r["hotkey"], r["block"], r["kind"]) for r in seen] == [
        (fresh_hotkey, 10, "activate"),
        (spent_hotkey, 10, "activate"),
    ], "every signal is recorded once, applied or not"


def test_a_draining_worker_claims_nothing(conn, s, spec):
    sid = submit(conn)
    conn.execute("UPDATE workers SET state = 'DRAINING' WHERE name = %s", (WORKER,))
    assert not validate(conn, s, spec)
    assert state(conn, sid) == states.SUBMITTED
    assert db.one(conn, "SELECT queued FROM workers WHERE name = %s", (WORKER,))["queued"] == 1


def test_the_worker_row_follows_the_claim(conn, s, spec):
    sid, _waiting = submit(conn, hotkey="hk-1", uid=1), submit(conn, hotkey="hk-2", uid=2)
    seen: list[object] = []

    def check(_model_dir: Path, **_: object) -> str | None:
        seen.append(db.one(conn, "SELECT busy_with FROM workers WHERE name = %s", (WORKER,)))
        return None

    validate(conn, s, spec, check=check)
    assert seen == [{"busy_with": sid}], "busy while the check runs"
    row = db.one(conn, "SELECT busy_with, queued FROM workers WHERE name = %s", (WORKER,))
    assert (row["busy_with"], row["queued"]) == (None, 2), "idle again, queue counted at claim"


def test_a_restart_reactivates_offline_but_not_draining(conn):
    name = db.register_worker(conn, "svc")
    for before, after in (("OFFLINE", "ACTIVE"), ("DRAINING", "DRAINING")):
        conn.execute("UPDATE workers SET state = %s WHERE name = %s", (before, name))
        assert db.register_worker(conn, "svc") == name
        assert db.one(conn, "SELECT state FROM workers WHERE name = %s", (name,))["state"] == after


def test_a_silent_worker_goes_offline_and_comes_back_with_its_next_heartbeat(conn):
    alive, gone, drained = (db.register_worker(conn, n) for n in ("alive", "gone", "drained"))
    stale = f"now() - make_interval(secs => {db.WORKER_STALE_S + 60})"
    conn.execute(f"UPDATE workers SET last_heartbeat_at = {stale} WHERE name <> %s", (alive,))
    conn.execute("UPDATE workers SET state = 'DRAINING' WHERE name = %s", (drained,))

    db.heartbeat(conn, alive)
    rows = conn.execute("SELECT name, state FROM workers").fetchall()
    assert {r["name"]: r["state"] for r in rows if r["name"] != WORKER} == {
        alive: "ACTIVE",
        gone: "OFFLINE",
        drained: "DRAINING",
    }

    db.heartbeat(conn, gone)  # it was only busy (a long eval): back as soon as it speaks
    assert db.one(conn, "SELECT state FROM workers WHERE name = %s", (gone,))["state"] == "ACTIVE"


def test_a_draining_worker_stays_draining_through_its_heartbeats(conn):
    name = db.register_worker(conn, "svc")
    conn.execute("UPDATE workers SET state = 'DRAINING' WHERE name = %s", (name,))
    db.heartbeat(conn, name)
    assert db.one(conn, "SELECT state FROM workers WHERE name = %s", (name,))["state"] == "DRAINING"


def test_every_state_change_is_an_event(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn, hotkey="hk-1", uid=7)
    db.event(conn, sid, states.SUBMITTED)
    validate(conn, s, spec)
    dedup(conn, s)
    evaluate(conn, s, duel(0.1, 0.5))
    promoter.run_once(conn, worker=WORKER, s=s, spec=spec, fetch=fetch, publish=lambda *_: "url")

    rows = conn.execute(
        "SELECT state, worker FROM events WHERE submission_id = %s ORDER BY id", (sid,)
    ).fetchall()
    assert [r["state"] for r in rows] == [
        states.SUBMITTED,
        states.VALIDATING,
        states.VALID,
        states.DEDUPING,
        states.UNIQUE,
        states.EVALUATING,
        states.WON,
        states.CROWNING,
        states.CROWNED,
    ]
    assert [r["worker"] for r in rows if r["state"].endswith("ING")] == [WORKER] * 4


def test_events_keep_every_error(conn, s, spec):
    sid = submit(conn)

    def boom(*_a, **_k):
        raise RuntimeError("R2 is down")

    for _ in range(2):
        model_validation.run_once(
            conn,
            worker=WORKER,
            s=s,
            spec=spec,
            fetch=boom,
            list_files=listing,
            check=valid,
        )
    errors = conn.execute(
        "SELECT error FROM events WHERE submission_id = %s AND error IS NOT NULL ORDER BY id",
        (sid,),
    ).fetchall()
    assert [e["error"] for e in errors] == ["validation crashed: R2 is down"] * 2


def test_a_copy_is_rejected_and_spends_the_hotkey(conn, s, spec):
    crown_genesis(conn)
    genesis_error = quantization_error(0)
    bank = FakeBank({GENESIS: fingerprint(genesis_error)})
    sid = submit(conn, hotkey="hk-copy", uid=9)
    validate(conn, s, spec)

    def near_identical_genesis(_model_dir: Path) -> dict:
        return fingerprint(genesis_error + 0.005 * quantization_error(1))

    assert dedup(conn, s, bank, near_identical_genesis)
    assert state(conn, sid) == states.DUPLICATE
    assert db.one(conn, "SELECT error FROM submissions")["error"].startswith("duplicate:")
    run = db.one(conn, "SELECT duplicate, reason, duplicate_of, corr FROM dedups")
    assert (run["duplicate"], run["reason"], run["duplicate_of"]) == (True, "NEAR-COPY", GENESIS)
    assert run["corr"] >= dedup_config.COPY_CORR
    assert bank.puts == [(str(sid), AUDIT)], "kept for review, never compared against"
    assert guard.is_used(conn, "hk-copy"), "a copy costs the hotkey"
    assert not evaluate(conn, s, duel(0, 1)), "a duplicate never reaches the evaluator"


def test_a_model_trained_on_from_a_king_is_not_a_duplicate(conn, s, spec):
    crown_genesis(conn)
    genesis_error = quantization_error(0)
    bank = FakeBank({GENESIS: fingerprint(genesis_error)})
    sid = submit(conn, hotkey="hk-tune", uid=9)
    validate(conn, s, spec)

    def fine_tuned_genesis(_model_dir: Path) -> dict:
        # a few percent of its own error moved: correlation ~0.999, which is the eval's to judge
        return fingerprint(genesis_error + 0.05 * quantization_error(1))

    assert dedup(conn, s, bank, fine_tuned_genesis)
    assert state(conn, sid) == states.UNIQUE
    run = db.one(conn, "SELECT duplicate, corr FROM dedups")
    assert not run["duplicate"] and 0.99 < run["corr"] < dedup_config.COPY_CORR
    assert not guard.is_used(conn, "hk-tune")


def test_a_copy_of_an_earlier_submission_is_caught(conn, s, spec):
    first, second = submit(conn, hotkey="hk-1", uid=1), submit(conn, hotkey="hk-2", uid=2)
    validate(conn, s, spec)
    validate(conn, s, spec)
    error = quantization_error(5)
    bank = FakeBank()

    def same_error(_model_dir: Path) -> dict:
        return fingerprint(error)

    dedup(conn, s, bank, same_error)
    dedup(conn, s, bank, same_error)
    assert (state(conn, first), state(conn, second)) == (states.UNIQUE, states.DUPLICATE)
    assert db.one(conn, "SELECT duplicate_of FROM dedups WHERE duplicate")["duplicate_of"] == str(
        first
    )


def test_a_crashing_dedup_retries_then_fails(conn, s, spec):
    sid = submit(conn)
    validate(conn, s, spec)

    def boom(_model_dir: Path) -> dict:
        raise RuntimeError("OpenSearch is down")

    dedup(conn, s, fp=boom)
    row = db.one(conn, "SELECT state, error FROM submissions")
    assert row["state"] == states.VALID and "OpenSearch is down" in row["error"]
    assert "OpenSearch is down" in db.one(conn, "SELECT error FROM dedups")["error"]
    dedup(conn, s, fp=boom)
    dedup(conn, s, fp=boom)
    assert state(conn, sid) == states.FAILED, "MAX_ATTEMPTS spent"


def test_a_dedup_that_keeps_crashing_uploads_its_fail(conn, s, spec):
    sid = submit(conn)
    validate(conn, s, spec)

    def boom(_model_dir: Path) -> dict:
        raise RuntimeError("OpenSearch is down")

    artifacts = FakeArtifacts()
    for _ in range(3):
        dedup(conn, s, fp=boom, upload=artifacts)
    doc = json.loads(artifacts[f"dedup/hk-1/{sid}/dedup_fail.json"])
    assert (doc["state"], doc["reason"], doc["barred"]) == (
        states.FAILED,
        "dedup crashed: OpenSearch is down",
        False,
    )


def test_each_stage_gets_its_own_attempts(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn)
    validate(conn, s, spec)
    dedup(conn, s)

    def crash(*_a, **_k) -> Duel:
        raise RuntimeError("GPU fell off the bus")

    evaluate(conn, s, crash)
    assert state(conn, sid) == states.UNIQUE, "validation and dedup did not spend eval's attempts"


def test_an_invalid_model_uploads_its_fails(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn)
    artifacts = FakeArtifacts()
    validate(conn, s, spec, check=lambda *_a, **_k: "no fp8", upload=artifacts)
    doc = json.loads(artifacts[f"validation/hk-1/{sid}/fails.json"])
    assert (doc["state"], doc["reason"], doc["hotkey"]) == (states.INVALID, "no fp8", "hk-1")


def test_a_valid_model_uploads_nothing(conn, s, spec):
    crown_genesis(conn)
    submit(conn)
    artifacts = FakeArtifacts()
    validate(conn, s, spec, upload=artifacts)
    assert artifacts == {}


def test_an_eval_uploads_its_samples_and_summary(conn, s, spec):
    crown_genesis(conn)
    submit(conn)
    validate(conn, s, spec)
    dedup(conn, s)
    artifacts = FakeArtifacts()
    evaluate(conn, s, duel(0.1, 0.5), upload=artifacts)
    eval_id = db.one(conn, "SELECT id FROM evals")["id"]
    assert set(artifacts) == {
        f"evals/hk-1/{eval_id}/samples.jsonl",
        f"evals/hk-1/{eval_id}/summary.json",
    }
    assert json.loads(artifacts[f"evals/hk-1/{eval_id}/summary.json"])["won"] is True


def test_a_crashed_eval_uploads_its_summary(conn, s, spec):
    crown_genesis(conn)
    submit(conn)
    validate(conn, s, spec)
    dedup(conn, s)

    def crash(*_a, **_k) -> Duel:
        raise RuntimeError("GPU fell off the bus")

    artifacts = FakeArtifacts()
    evaluate(conn, s, crash, upload=artifacts)
    eval_id = db.one(conn, "SELECT id FROM evals")["id"]
    assert set(artifacts) == {f"evals/hk-1/{eval_id}/summary.json"}
    assert (
        json.loads(artifacts[f"evals/hk-1/{eval_id}/summary.json"])["error"]
        == "GPU fell off the bus"
    )


def test_a_challenger_that_does_not_load_is_invalid_not_retried(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn)
    validate(conn, s, spec)
    dedup(conn, s)
    reason = "ValueError: There is no module or parameter named 'x.weight_scale_inv'"

    def exits_on(gpu: int) -> Scorer:
        def score(*_a, **_k) -> Duel:
            raise servers.ServerExited(gpu, reason, Path("/vllm/gpu.log"))

        return score

    evaluate(conn, s, exits_on(s.gpus("king")[0]))
    assert state(conn, sid) == states.UNIQUE, "the king not starting is a crash, retried"
    evaluate(conn, s, exits_on(s.gpus("challenger")[0]))
    assert state(conn, sid) == states.INVALID
    error = db.one(conn, "SELECT error FROM submissions WHERE id = %s", (sid,))["error"]
    assert error == f"the model does not run: {reason}"


def test_a_preempted_eval_is_queued_again_without_spending_an_attempt(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn)
    validate(conn, s, spec)
    dedup(conn, s)

    def preempted(*_a, **_k) -> Duel:
        raise run.Preempted("vLLM preempted requests: their answer rows came from a prefill pass")

    for _ in range(eval_config.MAX_ATTEMPTS + 1):
        evaluate(conn, s, preempted)
        row = db.one(conn, "SELECT state, attempts, error FROM submissions WHERE id = %s", (sid,))
        assert (row["state"], row["attempts"]) == (states.UNIQUE, 0)
        assert row["error"] == "the eval box preempted requests; queued again"
    errors = [r["error"] for r in conn.execute("SELECT error FROM evals").fetchall()]
    assert errors and all(e.startswith("vLLM preempted requests") for e in errors)


def test_a_hotkey_is_barred_after_max_invalid(conn, s, spec):
    crown_genesis(conn)
    for i in range(validation_config.MAX_INVALID):
        assert not guard.is_used(conn, "hk-1"), f"still free after {i} invalid"
        submit(conn, hotkey="hk-1", block=100 + i)
        validate(conn, s, spec, check=lambda *_a, **_k: "no fp8")
    assert guard.is_used(conn, "hk-1")
    assert db.one(conn, "SELECT source FROM used_hotkeys")["source"] == "invalid"


def test_fails_json_says_when_the_hotkey_is_barred(conn, s, spec):
    crown_genesis(conn)
    barred = []
    for i in range(validation_config.MAX_INVALID):
        sid = submit(conn, hotkey="hk-1", block=100 + i)
        artifacts = FakeArtifacts()
        validate(conn, s, spec, check=lambda *_a, **_k: "no fp8", upload=artifacts)
        barred.append(json.loads(artifacts[f"validation/hk-1/{sid}/fails.json"])["barred"])
    assert barred == [False] * (validation_config.MAX_INVALID - 1) + [True]


def test_a_copy_uploads_who_it_copied_without_details(conn, s, spec):
    first, second = submit(conn, hotkey="hk-1", uid=1), submit(conn, hotkey="hk-2", uid=2)
    validate(conn, s, spec)
    validate(conn, s, spec)
    error, bank, artifacts = quantization_error(5), FakeBank(), FakeArtifacts()

    def same_error(_model_dir: Path) -> dict:
        return fingerprint(error)

    dedup(conn, s, bank, same_error, upload=artifacts)
    dedup(conn, s, bank, same_error, upload=artifacts)
    assert list(artifacts) == [f"dedup/hk-2/{second}/dedup_fail.json"]
    doc = json.loads(artifacts[f"dedup/hk-2/{second}/dedup_fail.json"])
    assert doc["duplicate_of"] == {"submission_id": str(first), "hotkey": "hk-1", "uid": 1}
    assert (doc["reason"], doc["barred"]) == ("NEAR-COPY", True)
    assert set(doc) == {
        "submission_id",
        "hotkey",
        "uid",
        "state",
        "reason",
        "corr",
        "copied_frac",
        "duplicate_of",
        "barred",
    }


def test_invalid_submissions_of_other_hotkeys_do_not_count(conn, s, spec):
    crown_genesis(conn)
    for i in range(validation_config.MAX_INVALID):
        submit(conn, hotkey=f"hk-{i}", uid=i)
        validate(conn, s, spec, check=lambda *_a, **_k: "no fp8")
    assert db.one(conn, "SELECT count(*) AS n FROM used_hotkeys")["n"] == 0


class FakeCommitments:
    """Commitments.CommitmentOf as the chain returns it."""

    def __init__(self, entries: dict[str, tuple[int, str]]) -> None:
        self.entries = entries

    def query_map(self, *, module: str, name: str, params: list) -> list:
        assert (module, name, params) == ("Commitments", "CommitmentOf", [97])
        return [
            (hotkey, {"block": block, "info": {"fields": [{"Raw9": "0x" + text.encode().hex()}]}})
            for hotkey, (block, text) in self.entries.items()
        ]


def test_plain_commitments_are_read():
    subtensor = FakeCommitments({"hk-old": (100, "v4|org/model")})
    assert list(chain.iter_committed(subtensor, 97)) == [("hk-old", 100, "v4|org/model")]


def test_backfill_bars_hotkeys_that_committed_before_the_start(conn):
    commits = [("hk-old", 100, "v4|org/model"), ("hk-new", 300, "r2activate:...")]
    assert guard.record_legacy(conn, commits, start_block=200) == 1
    assert guard.is_used(conn, "hk-old")
    assert not guard.is_used(conn, "hk-new")
    assert db.one(conn, "SELECT source, detail FROM used_hotkeys") == {
        "source": "backfill",
        "detail": {"block": 100},
    }
    assert guard.record_legacy(conn, commits, start_block=200) == 0, "a restart bars no one twice"


def test_the_running_eval_shows_its_progress(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn, hotkey="hk-1", uid=7)
    assert validate(conn, s, spec) and dedup(conn, s)
    seen: list[dict] = []

    def score(
        _t: Path, _c: Path, _k: Path, samples: Sequence[Sample], *, on_progress, **_: object
    ) -> Duel:
        on_progress(3)
        seen.extend(r for r in dashboard_state._queue(conn)["rows"] if r["id"] == sid)
        return duel(0.5, 0.1)(_t, _c, _k, samples)

    assert evaluate(conn, s, score)
    (row,) = seen
    assert row["state"] == states.EVALUATING
    ev = db.one(conn, "SELECT samples_done, sample_count FROM evals")
    assert (row["samples_done"], row["sample_count"]) == (3, ev["sample_count"])
    assert ev["samples_done"] == 3


def test_an_eval_is_stored_after_its_connection_drops_mid_duel(conn, s, spec):
    crown_genesis(conn)
    sid = submit(conn, hotkey="hk-1", uid=7)
    assert validate(conn, s, spec) and dedup(conn, s)

    def score(_t: Path, _c: Path, _k: Path, samples: Sequence[Sample], **_: object) -> Duel:
        drop_others(conn)  # the hours of a real duel, during which Postgres restarts
        return duel(0.1, 0.5)(_t, _c, _k, samples)

    assert eval_service.run_once(
        db.Link(url=s.database_url),
        worker=WORKER,
        teachers=TEACHERS,
        data=DATA,
        s=s,
        spec=fp8_spec(),
        fetch=fetch,
        scorer=score,
        upload=no_upload,
    )
    assert state(conn, sid) == states.WON
    ev = db.one(conn, "SELECT won, finished_at FROM evals")
    assert ev["won"] and ev["finished_at"]


def test_a_queued_submission_of_a_closed_quant_fails_and_gets_its_attempt_back(conn, s, spec):
    sid = submit(conn)  # fp8, closed now that q2 is open
    conn.execute(
        "INSERT INTO private_registrations (netuid, uid, hotkey, registration_id,"
        " activation_block, submission_pubkey, family, quant, state, submission_id)"
        " VALUES (97, 7, 'hk-1', 'rid-1', 1, 'pk', 'qwen38_27b', 'fp8', 'SUBMITTED', %s)",
        (sid,),
    )
    assert db.release_closed(conn, spec) == 1
    row = db.one(conn, "SELECT state, error FROM submissions WHERE id = %s", (sid,))
    assert (row["state"], row["error"]) == (states.FAILED, "closed")
    reg = db.one(conn, "SELECT state, extra_attempts FROM private_registrations")
    assert (reg["state"], reg["extra_attempts"]) == ("FAILED", 1)
    assert not validate(conn, s, spec), "nothing left to claim"
    assert db.release_closed(conn, spec) == 0


def test_a_running_row_of_a_closed_quant_is_released_only_after_its_worker(conn, spec):
    sid = submit(conn)  # fp8, closed
    conn.execute(
        "UPDATE submissions SET state = 'VALIDATING', lease_until = now() + interval '1 hour'"
        " WHERE id = %s",
        (sid,),
    )
    assert db.release_closed(conn, spec) == 0, "its worker still owns it"
    db.finish(conn, sid, states.VALID)  # the worker's finish is not overwritten afterwards
    assert db.release_closed(conn, spec) == 1 and state(conn, sid) == states.FAILED
    assert db.release_closed(conn, spec) == 0, "released once: one attempt back, not two"


def test_the_first_q2_king_is_ingot_i_even_after_fp8_kings(conn, s, spec):
    crown_genesis(conn)
    fp8 = submit(conn, hotkey="hk-1", uid=7)
    conn.execute("UPDATE submissions SET state = 'WON' WHERE id = %s", (fp8,))
    publish = lambda _d, repo, _c, _p, _e: repo  # noqa: E731
    assert promoter.run_once(conn, worker=WORKER, s=s, spec=spec, fetch=fetch, publish=publish)
    q2 = submit(conn, hotkey="hk-2", uid=8)
    conn.execute("UPDATE submissions SET state = 'WON', quant = 'q2' WHERE id = %s", (q2,))
    assert promoter.run_once(conn, worker=WORKER, s=s, spec=spec, fetch=fetch, publish=publish)
    kings = conn.execute("SELECT hf_repo, family, quant FROM kings ORDER BY id").fetchall()
    assert [(k["hf_repo"], k["quant"]) for k in kings] == [
        ("org/genesis", "fp8"),
        ("ingot-test/Ingot-I-27B-FP8", "fp8"),
        ("ingot-test/Ingot-I-27B", "q2"),
    ]
    names = [k["name"] for k in dashboard_state.build(conn, s=s, spec=spec)["kings"]]
    assert names == ["GENESIS", "Ingot-I-27B-FP8", "Ingot-I-27B"]


def test_a_challenger_duels_the_king_of_its_own_quant(conn, s):
    crown_genesis(conn)
    conn.execute(
        "INSERT INTO kings (model_uri, hf_repo, family, quant)"
        " VALUES ('org/q2-genesis@main', 'org/q2-genesis', 'qwen38_27b', 'q2')"
    )
    sid = submit(conn)
    conn.execute("UPDATE submissions SET state = 'UNIQUE' WHERE id = %s", (sid,))
    assert evaluate(conn, s, duel(0.5, 0.1))
    king = db.one(conn, "SELECT k.quant FROM evals e JOIN kings k ON k.id = e.king_id")
    assert king["quant"] == "fp8"
    with pytest.raises(RuntimeError, match="create_genesis.py --family qwen38_27b --quant q3"):
        db.current_king(conn, "qwen38_27b", "q3")


def test_a_mixed_queue_runs_in_order_each_with_its_own_teacher_and_margin(conn, s, spec):
    pairs = [("qwen38_27b", "q2"), ("qwen35_9b", "q2"), ("qwen38_27b", "q2")]
    small = ("qwen35_9b", "q2")
    spec = replace(
        spec,
        open_pairs=(("qwen38_27b", "q2"), small),
        interval_seconds=0,
        quants={**spec.quants, small: replace(spec.pair(*small), kl_margin=0.04)},
    )
    teachers = {
        "qwen38_27b": eval_service.Teacher("org/t27@main", Path("/t27")),
        "qwen35_9b": eval_service.Teacher("org/t9@main", Path("/t9")),
    }
    for family, quant in dict.fromkeys(pairs):
        conn.execute(
            "INSERT INTO kings (model_uri, hf_repo, family, quant) VALUES (%s, %s, %s, %s)",
            (f"org/{family}@main", f"org/{family}", family, quant),
        )
    sids = []
    for i, (family, quant) in enumerate(pairs):
        sid = submit(conn, hotkey=f"hk-{i}", uid=i + 1)
        conn.execute(
            "UPDATE submissions SET state = 'UNIQUE', family = %s, quant = %s WHERE id = %s",
            (family, quant, sid),
        )
        sids.append(sid)
    scored: list[tuple[Path, str]] = []
    answered_ahead: list[str] = []

    class RecordingPrefetch:
        def __init__(self, _teacher_dir: Path, _drawn: Sequence[Sample], family: str) -> None:
            answered_ahead.append(family)

        def result(self) -> dict:
            return {}

    def score(
        teacher: Path, _c: Path, _k: Path, samples: Sequence[Sample], *, family: str, **_: object
    ) -> Duel:
        scored.append((teacher, family))
        thread = eval_service._claiming
        assert thread is not None
        thread.join()
        return duel(0.97, 1.0)(teacher, _c, _k, samples)

    def run() -> bool:
        return eval_service.run_once(
            db.Link(conn),
            worker=WORKER,
            teachers=teachers,
            data=DATA,
            s=s,
            spec=spec,
            fetch=fetch,
            scorer=score,
            upload=no_upload,
            prefetcher=RecordingPrefetch,
        )

    assert run() and state(conn, sids[0]) == states.WON, "3% closer beats the 27B's 1.5% margin"
    assert promoter.run_once(
        conn, worker=WORKER, s=s, spec=spec, fetch=fetch, publish=lambda *_: "url"
    )
    assert run() and state(conn, sids[1]) == states.LOST, "3% closer is inside the 9B's 4% margin"
    assert run() and state(conn, sids[2]) == states.WON
    t27, t9 = (Path("/t27"), "qwen38_27b"), (Path("/t9"), "qwen35_9b")
    assert scored == [t27, t9, t27]
    assert answered_ahead == [], "the next eval's teacher is not the running one's"
    evals = conn.execute(
        "SELECT e.submission_id, e.teacher, e.margin, k.family, k.submission_id AS king_sid"
        " FROM evals e JOIN kings k ON k.id = e.king_id ORDER BY e.id"
    ).fetchall()
    assert [e["submission_id"] for e in evals] == sids, "in the order they were queued"
    assert [e["teacher"] for e in evals] == ["org/t27@main", "org/t9@main", "org/t27@main"]
    assert [e["margin"] for e in evals] == pytest.approx([0.015, 0.04, 0.015])
    assert [e["family"] for e in evals] == ["qwen38_27b", "qwen35_9b", "qwen38_27b"]
    assert [e["king_sid"] for e in evals] == [None, None, sids[0]], "each faces its own king"


def batch_eval(conn, s, scorer, fetcher=fetch):
    return eval_service.run_once(
        db.Link(conn),
        worker=WORKER,
        teachers=TEACHERS,
        data=DATA,
        s=s,
        spec=replace(fp8_spec(), interval_seconds=86_400),
        fetch=fetcher,
        scorer=scorer,
        upload=no_upload,
    )


def test_king_of_the_batch(conn, s):
    crown_genesis(conn)
    ids = [submit(conn, hotkey=f"hk-{i}", uid=i) for i in range(5)]
    conn.execute("UPDATE submissions SET state = 'UNIQUE'")
    assert not batch_eval(conn, s, duel(1, 2))
    conn.execute(
        "UPDATE submissions SET created_at = date_trunc('day', now(), 'UTC')"
        " - interval '12 hours' + uid * interval '1 minute' WHERE uid < 4"
    )
    conn.execute("UPDATE submissions SET state = 'VALIDATING' WHERE uid = 3")
    assert not batch_eval(conn, s, duel(1, 2))
    conn.execute("UPDATE submissions SET state = 'UNIQUE' WHERE uid = 3")
    rounds = []
    scores = iter([8, 9.5, 9.51, 11, 9, 7])

    def score(t, c, k, samples, *, shared, on_progress, **kwargs):
        assert k == Path("org/genesis@main")
        rounds.append((samples, shared))
        assert not db.one(conn, "SELECT count(*) AS n FROM submissions WHERE state='WON'")["n"]
        assert not batch_eval(conn, s, duel(1, 2))
        on_progress(len(samples))
        return duel(next(scores), 10)(t, c, k, samples)

    assert batch_eval(conn, s, score)
    assert len(rounds) == 6
    for group in (rounds[:4], rounds[4:]):
        assert all(draw is group[0][0] and cache is group[0][1] for draw, cache in group)
    assert rounds[0][1] is not rounds[4][1]
    assert [state(conn, sid) for sid in ids] == [
        states.LOST,
        states.WON,
        states.LOST,
        states.LOST,
        states.UNIQUE,
    ]
    rows = conn.execute("SELECT * FROM evals ORDER BY id").fetchall()
    assert len({r["seed"] for r in rows}) == 2
    assert [r["batch_round"] for r in rows] == [1, 1, 1, 1, 2, 2]
    assert [r["margin"] for r in rows] == [0.5] * 6
    assert [r["batch_rank"] for r in rows] == [1, 2, 3, 4, 2, 1]
    assert [r["won"] for r in rows] == [None, None, False, False, False, True]
    assert not batch_eval(conn, s, duel(1, 2))
    assert promoter.run_once(
        conn, worker=WORKER, s=s, spec=fp8_spec(), fetch=fetch, publish=lambda *_: "url"
    )
    assert db.current_king(conn, "qwen38_27b", "fp8")["submission_id"] == ids[1]
    assert not batch_eval(conn, s, duel(1, 2))


@pytest.mark.parametrize(
    ("scores", "outcome"),
    [
        ([10], states.LOST),
        ([11], states.LOST),
        ([float("nan")], states.LOST),
        ([9.51], states.LOST),
        ([9, 9.51], states.LOST),
        ([9, 9.5], states.WON),
        ([9, 11], states.LOST),
    ],
)
def test_batch_margin_applies_in_both_rounds(conn, s, scores, outcome):
    crown_genesis(conn)
    sid = submit(conn)
    conn.execute("UPDATE submissions SET state='UNIQUE', created_at=now()-interval '25 hours'")

    def score(t, c, k, samples, **kwargs):
        return duel(scores.pop(0), 10)(t, c, k, samples)

    assert batch_eval(conn, s, score)
    assert not scores and state(conn, sid) == outcome


def test_missing_upload_does_not_spend_others_attempts(conn, s):
    crown_genesis(conn)
    missing = submit(conn, hotkey="gone")
    other = submit(conn, hotkey="other", uid=8)
    conn.execute("UPDATE submissions SET state='UNIQUE', created_at=now()-interval '25 hours'")

    def fetcher(uri, cache):
        if "gone" in uri:
            raise FileNotFoundError(uri)
        return fetch(uri, cache)

    for _ in range(eval_config.MAX_ATTEMPTS):
        assert not batch_eval(conn, s, duel(1, 2), fetcher)
    assert state(conn, missing) == states.FAILED
    assert state(conn, other) == states.UNIQUE
    assert batch_eval(conn, s, duel(1, 2), fetcher)
    assert state(conn, other) == states.WON


def test_expired_batch_cannot_overwrite_its_replacement(conn, s):
    crown_genesis(conn)
    sid = submit(conn)
    conn.execute("UPDATE submissions SET state='UNIQUE', created_at=now()-interval '25 hours'")

    def stale(t, c, k, samples, **kwargs):
        conn.execute("UPDATE submissions SET lease_until=now()-interval '1 second'")
        assert batch_eval(conn, s, duel(1, 2))
        return duel(3, 2)(t, c, k, samples)

    with pytest.raises(RuntimeError, match="batch lease superseded"):
        batch_eval(conn, s, stale)
    assert state(conn, sid) == states.WON
    assert db.one(conn, "SELECT count(*) AS n FROM evals WHERE won")["n"] == 1


def test_failed_final_cannot_promote_a_partial_result(conn, s):
    crown_genesis(conn)
    ids = [submit(conn, hotkey=f"hk-{i}", uid=i) for i in range(2)]
    conn.execute(
        "UPDATE submissions SET state='UNIQUE', created_at=date_trunc('day', now(), 'UTC')"
        " - interval '12 hours' + uid * interval '1 minute'"
    )
    scores = iter([8, 9, 7])

    def score(t, c, k, samples, **kwargs):
        return duel(next(scores), 10)(t, c, k, samples)

    assert not batch_eval(conn, s, score)
    assert all(state(conn, sid) == states.UNIQUE for sid in ids)
    assert not conn.execute("SELECT 1 FROM evals WHERE won IS NOT NULL OR error IS NULL").fetchone()
    assert batch_eval(conn, s, duel(7, 10))
    assert [state(conn, sid) for sid in ids] == [states.WON, states.LOST]


def test_the_newest_king_of_each_competition_earns_a_third(conn, s, spec):
    for family in ("qwen38_27b", "qwen35_9b", "qwen4_35b"):
        conn.execute(
            "INSERT INTO kings (model_uri, family, quant) VALUES ('g', %s, 'q2')", (family,)
        )
    crowned = []
    for i, family in enumerate(
        ["qwen38_27b", "qwen38_27b", "qwen38_27b", "qwen35_9b", "qwen35_9b", "qwen4_35b"]
    ):
        sid = submit(conn, hotkey=f"hk-{i}", uid=i + 1)
        conn.execute(
            "UPDATE submissions SET family = %s, quant = 'q2' WHERE id = %s", (family, sid)
        )
        conn.execute(
            "INSERT INTO kings (submission_id, hotkey, uid, model_uri, family, quant)"
            " VALUES (%s, %s, %s, 'm', %s, 'q2')",
            (sid, f"hk-{i}", i + 1, family),
        )
        crowned.append(i + 1)
    chain = FakeChain(block=1000, hotkeys={uid: f"hk-{uid - 1}" for uid in crowned})
    assert weight_setter.run_once(conn, chain, worker=WORKER, s=s, spec=spec)
    third = 0.3333333333
    assert chain.calls == [([3, 5, 6], [third, third, third])], "nothing burns"
    paid = [(r["family"], r["uid"]) for r in db.paid_kings(conn, spec)]
    assert sorted(paid) == [("qwen35_9b", 5), ("qwen38_27b", 3), ("qwen4_35b", 6)]


def test_a_closed_pairs_king_is_paid_until_its_successor_crowns(conn, s, spec):
    """qwen4_35b.q2 stands in for a new competition here; qwen35_9b.q2 is the pair it replaces."""
    old, new = ("qwen35_9b", "q2"), ("qwen4_35b", "q2")
    replaced = replace(
        spec,
        open_pairs=tuple(p for p in spec.open_pairs if p != old),
        quants={**spec.quants, new: replace(spec.pair(*new), succeeds=old)},
    )

    def crown(family: str, uid: int) -> None:
        sid = submit(conn, hotkey=f"hk-{uid}", uid=uid)
        conn.execute(
            "UPDATE submissions SET family = %s, quant = 'q2' WHERE id = %s", (family, sid)
        )
        conn.execute(
            "INSERT INTO kings (submission_id, hotkey, uid, model_uri, family, quant)"
            " VALUES (%s, %s, %s, 'm', %s, 'q2')",
            (sid, f"hk-{uid}", uid, family),
        )

    for family in ("qwen38_27b", "qwen35_9b", "qwen4_35b"):
        conn.execute(
            "INSERT INTO kings (model_uri, family, quant) VALUES ('g', %s, 'q2')", (family,)
        )
    crown("qwen38_27b", 1)
    crown("qwen35_9b", 2)
    crown("qwen35_9b", 3)
    paid = lambda: sorted((r["family"], r["uid"]) for r in db.paid_kings(conn, replaced))  # noqa: E731
    assert paid() == [("qwen35_9b", 3), ("qwen38_27b", 1)], "the old pair's newest king stays paid"
    third = 0.3333333333
    chain = FakeChain(block=1000, hotkeys={1: "hk-1", 3: "hk-3"})
    assert weight_setter.run_once(conn, chain, worker=WORKER, s=s, spec=replaced)
    assert chain.calls == [([0, 1, 3], [pytest.approx(third, abs=1e-9)] * 3)]
    crown("qwen4_35b", 4)
    assert paid() == [("qwen38_27b", 1), ("qwen4_35b", 4)], "its first king takes the slot"
