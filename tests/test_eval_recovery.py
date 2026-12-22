"""A failed sample is left out and the eval goes on, within the cap; a preemption ends it when it
happens; the draw sizes prompts without
rendering short ones; orphaned state files are swept; GPUs lent out between evals are taken back
from strangers only."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_service import config, run, servers
from eval_service.dataset import Sample
from eval_service.run import Result, _Evaluation

SAMPLES = [Sample(f"s{i}", []) for i in range(5)]
OK: Result = ({}, {"sample_id": "ok"})


class Scripted(_Evaluation):
    """An _Evaluation without servers: its _sample returns, or raises, outcomes[i]."""

    def __init__(self, outcomes: Sequence[Result | Exception]) -> None:
        self.outcomes = outcomes
        self.compare_on, self.preemptions_at_start = {}, 0.0
        self.prefetched = {}

    def _preemptions(self) -> float:
        return 0.0

    def _sample(self, i: int, sample: Sample) -> Result:
        outcome = self.outcomes[i]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_failed_samples_are_left_out_up_to_the_cap(monkeypatch):
    monkeypatch.setattr(config, "MAX_FAILED_SHARE", 0.2)  # one of the five
    no_room = ValueError("a 58416-token prompt leaves no room")
    assert Scripted([OK, no_room, OK, OK, OK]).run(SAMPLES) == [OK] * 4

    with pytest.raises(RuntimeError, match="2 samples failed"):
        Scripted([OK, no_room, RuntimeError("500 from vLLM"), OK, OK]).run(SAMPLES)

    monkeypatch.setattr(config, "MAX_FAILED_SHARE", 1.0)
    with pytest.raises(RuntimeError, match="no sample was scored"):
        Scripted([no_room] * 5).run(SAMPLES)


class Preempting(Scripted):
    """Its first sample moves the servers' counter, then hangs until the eval has looked at it."""

    def __init__(self) -> None:
        super().__init__([OK] * len(SAMPLES))
        self.count, self.seen = 0.0, threading.Event()

    def _preemptions(self) -> float:
        if self.count:
            self.seen.set()
        return self.count

    def _sample(self, i: int, sample: Sample) -> Result:
        if i == 0:
            self.count = 1.0
            self.seen.wait(10)
        return OK


def test_a_preemption_ends_the_eval_when_it_happens(monkeypatch):
    monkeypatch.setattr(config, "PREEMPTION_POLL_S", 0.05)
    started = time.monotonic()
    with pytest.raises(run.Preempted, match="vLLM preempted requests"):
        Preempting().run(SAMPLES)
    assert time.monotonic() - started < 5, "seen while the sample ran, not after its ten seconds"


def test_a_preemption_seen_only_at_the_end_still_ends_the_eval():
    class Late(Scripted):
        def _preemptions(self) -> float:
            return 1.0

    with pytest.raises(run.Preempted):
        Late([OK] * len(SAMPLES)).run(SAMPLES)


class Words:
    """A tokenizer whose tokens are words, with a two-token frame around the messages."""

    def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt):
        return "<u> " + " ".join(m["content"] for m in messages) + " </u>"

    def encode(self, text, add_special_tokens):
        return text.split()


def test_round_reuses_exact_teacher_states_and_king_scores(tmp_path, monkeypatch):
    calls = []

    class Reader:
        def __init__(self, role):
            self.role = role

        def complete(self, prompt, budget, seed, force=None, **kwargs):
            calls.append(self.role)
            path = tmp_path / self.role
            path.write_bytes(b"trace")
            return [42] if force is None else force[len(prompt) :], str(path)

    def compare(prompt, answer, paths):
        assert answer == [42] and Path(paths["teacher"]).read_bytes() == b"trace"
        return {role: SimpleNamespace(kl=0.1, summary=lambda: {}) for role in paths}

    shared = run.Round(tmp_path)
    sample = Sample("one", [{"role": "user", "content": "question"}])
    kings = []
    for _ in range(3):
        ev = _Evaluation.__new__(_Evaluation)
        ev.shared, ev.prefetched, ev.tokenizer = shared, {}, Words()
        ev.family, ev.state_bytes, ev.eos = "qwen38_27b", 1, set()
        groups = {role: Reader(role) for role in ("teacher", "king", "challenger")}
        monkeypatch.setattr(ev, "groups", groups, raising=False)
        monkeypatch.setattr(ev, "_compare", compare)
        monkeypatch.setattr(ev, "_count", lambda: None)
        sums, _ = ev._sample(0, sample)
        kings.append(sums["king"])
    assert kings[0] is kings[1] is kings[2]
    assert calls.count("teacher") == calls.count("king") == 1
    assert calls.count("challenger") == 3


def test_fits_keeps_the_whole_answer_budget(monkeypatch):
    monkeypatch.setattr(config, "MAX_MODEL_LEN", 10)
    monkeypatch.setattr(config, "MAX_TOKENS", 4)  # 6 prompt tokens, 2 of them the frame
    check = run.fits(Words())
    assert check(Sample("rendered", [{"role": "user", "content": "a b c"}])), "5 tokens"
    assert not check(Sample("long", [{"role": "user", "content": "a b c d e"}])), "7 tokens"
    assert check(Sample("short in bytes", [{"role": "user", "content": "abcd"}]))
    monkeypatch.setattr(config, "MAX_BYTES_PER_TOKEN", 1)
    assert not check(Sample("long in bytes", [{"role": "user", "content": "abcdefg"}])), (
        "more bytes than the budget allows is passed over without rendering"
    )


def test_sweep_removes_abandoned_state_files_only(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(servers, "HIDDEN_STATES_DIR", tmp_path)
    old, fresh = tmp_path / "gpu0" / "old.safetensors", tmp_path / "remote" / "fresh.safetensors"
    lone_lock = tmp_path / "gpu1" / "lone.safetensors.lock"
    for path in (old, Path(f"{old}.lock"), fresh, Path(f"{fresh}.lock"), lone_lock):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    stale = time.time() - 2 * config.STATES_TTL_S
    for path in (old, Path(f"{old}.lock"), lone_lock):
        os.utime(path, (stale, stale))

    assert servers.sweep(config.STATES_TTL_S) == 2
    assert fresh.exists() and Path(f"{fresh}.lock").exists(), "a live request's file stays"
    assert not old.exists() and not Path(f"{old}.lock").exists() and not lone_lock.exists()
    assert servers.sweep() == 1 and not fresh.exists(), "at a start nothing is live"


def _running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _orphan(*argv: str) -> int:
    """A process this test is no ancestor of, as a guest on the box is none of the eval's."""
    script = '"$@" >/dev/null 2>&1 & echo $!'
    pid = int(subprocess.run(["sh", "-c", script, "sh", *argv], capture_output=True).stdout)
    # until it is the program asked for, /proc still shows the shell that forked it
    while Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[0] != argv[0].encode():
        time.sleep(0.01)
    return pid


def test_gpus_are_cleared_of_strangers_only(tmp_path, monkeypatch):
    """What holds a GPU before its servers start is killed, unless this service or another Ingot
    service (the dedup shares a GPU with the challenger) started it."""
    service = tmp_path / "ingot-model-dedup"
    service.write_text("import time; time.sleep(60)")
    own = subprocess.Popen(["sleep", "60"])
    guest, dedup = _orphan("sleep", "60"), _orphan(sys.executable, str(service))
    pids = (own.pid, guest, dedup)
    monkeypatch.setattr(servers, "_gpu_pids", lambda gpus: {p for p in pids if _running(p)})
    monkeypatch.setattr(config, "GPUS_CLEAR_S", 0)
    try:
        servers.clear([0])
        assert [_running(p) for p in pids] == [True, False, True]
    finally:
        for pid in pids:
            if _running(pid):
                os.kill(pid, signal.SIGKILL)
        own.wait()
