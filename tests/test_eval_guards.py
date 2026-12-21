"""What keeps one eval from stalling the box or overrunning unseen: the page cache dropped when the
box is short of memory, a vLLM server restarted once whose KV cache came up short, llama-states
processes per GPU sized to the file, the time budget's projection and alerts, and a king whose
server keeps failing reported as broken."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from common import db, states
from common.gguf.reader import Value
from common.gguf.writer import header
from eval_service import config, run, servers
from eval_service import main as eval_service
from eval_service.dataset import Dataset, Sample
from eval_service.run import Budget, Duel, projected_s
from tests.conftest import crown_genesis, fp8_spec, state, submit

GIB = 1 << 30
MIB = 1 << 20
PRESSURE = "some avg10=0.00 avg60=0.00 avg300=0.00 total=1\nfull avg10={} avg60=0.00 avg300=0.00\n"
MEMINFO = "MemTotal:       1584740052 kB\nMemFree:        {} kB\nMemAvailable:   1381095460 kB\n"


@pytest.mark.parametrize(
    ("full", "free_kb", "short"),
    [
        ("63.00", 19311440, True),  # the box stalls
        ("0.00", 19311440, False),  # 1.2% free, as a box full of page cache runs
        ("0.00", 5000000, True),  # under half a percent free
        ("9.99", 19311440, False),
    ],
)
def test_the_page_cache_goes_when_the_box_stalls_or_has_little_free(full, free_kb, short):
    reason = servers.memory_short(PRESSURE.format(full), MEMINFO.format(free_kb))
    assert (reason is not None) == short, reason


def test_a_box_without_the_proc_files_keeps_its_page_cache():
    assert servers.memory_short("", "") is None


# A reader GPU of a 96 GB card, and the heads of the three families (vocab x hidden).
CARD = 97887 * MIB
HEAD_27B, HEAD_9B, HEAD_35B = (248320 * hidden * 10 for hidden in (5120, 4096, 2048))


@pytest.mark.parametrize(
    ("most", "weights", "process", "heads", "fit"),
    [
        (5, 7_195_047_936 - 337_715_200, 7 * GIB, HEAD_27B, 5),  # 27B genesis
        (5, 9_943_975_936 - 486_707_200, 7 * GIB, HEAD_27B, 5),  # a 9.95 GB 27B file
        (5, 10_000_000_000 - 250_000_000, 7 * GIB, HEAD_27B, 4),  # a 10 GB file, small token_embd
        (8, 6_000_000_000 - 200_000_000, 4 * GIB, HEAD_9B, 8),  # a 6 GB 9B file
        (5, 12_000_000_000 - 135_086_080, 6 * GIB, HEAD_35B, 5),  # a 12 GB 35B file
        (5, 90 * GIB, 7 * GIB, HEAD_27B, 1),  # never none
    ],
)
def test_llama_states_per_gpu_fit_beside_the_comparison(most, weights, process, heads, fit):
    assert servers.llama_fit(most, weights, process, heads, CARD) == fit


def test_embedding_tables_stay_off_the_gpu(tmp_path: Path):
    """llama.cpp keeps token_embd (and the 35B's per-layer table) in host memory."""
    f32 = 0
    tensors = [
        ("token_embd.weight", (8, 4), f32, 0),
        ("per_layer_token_embd.weight", (16, 4), f32, 128),
        ("blk.0.ffn_up.weight", (8, 8), f32, 384),
        ("output.weight", (8, 4), f32, 640),
    ]
    path = tmp_path / "model.gguf"
    path.write_bytes(header({"general.alignment": Value(4, 32)}, tensors, 32) + bytes(768))
    assert servers.gguf_gpu_bytes(path) == (256 + 128, 32 * (2 + 4 + 4))


class FakeServer:
    """A started server whose KV cache is the next of `starts` at each (re)start."""

    def __init__(self, gpu: int, starts: Sequence[int]) -> None:
        self.gpu, self.starts, self.restarts = gpu, list(starts), 0
        self.capacity = self.starts.pop(0)

    def restart(self) -> None:
        self.restarts += 1

    def wait_ready(self, deadline: float) -> None:
        self.capacity = self.starts.pop(0)


def started(tmp_path: Path, monkeypatch, *starts: int) -> FakeServer:
    monkeypatch.setattr(servers, "_kv_seen_file", lambda: tmp_path / "seen.json")
    group = object.__new__(servers.Group)
    group.model_dir, group.model_len, group.role = Path("/teacher"), 65536, "teacher"
    server = FakeServer(1, starts)
    group._check_cache(server, deadline=0.0)  # ty: ignore[invalid-argument-type]
    return server


def test_a_server_whose_kv_cache_came_up_short_is_restarted_once(tmp_path, monkeypatch):
    assert started(tmp_path, monkeypatch, 5182).restarts == 0, "nothing to hold the first to"
    assert started(tmp_path, monkeypatch, 5000).restarts == 0, "within KV_MIN_SHARE"
    server = started(tmp_path, monkeypatch, 3000, 5182)
    assert (server.restarts, server.capacity) == (1, 5182)
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen == {"/teacher:65536:gpu1": 5182}


def test_a_server_short_twice_runs_and_sets_the_new_mark(tmp_path, monkeypatch):
    started(tmp_path, monkeypatch, 5182)
    server = started(tmp_path, monkeypatch, 3000, 3100)
    assert (server.restarts, server.capacity) == (1, 3100)
    assert started(tmp_path, monkeypatch, 3050).restarts == 0, "held to the new mark"


SAMPLES = [
    Sample(f"s{i}", [{"role": "user", "content": "x" * 320}], domain="swe") for i in range(100)
]


def test_the_projection_scales_scoring_by_the_work_done():
    assert projected_s(SAMPLES, 4, 120, 60) is None, "too few done to tell"
    # equal samples: half of them in 10 minutes of scoring, after 2 of setup
    assert projected_s(SAMPLES, 50, 120, 600) == pytest.approx(120 + 1200)
    # the duel runs the longest answer budgets first: their share of the work is larger
    mixed = SAMPLES[:50] + [Sample(f"m{i}", [], domain="science_hard") for i in range(50)]
    projected = projected_s(mixed, 50, 0, 600)
    assert projected is not None and projected < 1200


def test_the_budget_alerts_once_when_projected_past_and_once_when_past():
    budget = Budget(SAMPLES, began=0.0, limit_s=45 * 60)
    assert budget.check(5 * 60) is None, "nothing to project before scoring starts"
    budget.scoring, budget.done = 2 * 60, 20
    projected = budget.check(22 * 60)  # 20% in 20 minutes: 102 projected
    assert projected and projected.startswith("projected to take 102 min")
    budget.done = 30
    assert budget.check(30 * 60) is None, "one projection alert"
    past = budget.check(46 * 60)
    assert past and past.startswith("has run 46 min")
    assert budget.check(50 * 60) is None


def test_a_setup_that_never_ends_is_past_the_budget():
    budget = Budget(SAMPLES, began=0.0, limit_s=45 * 60)
    past = budget.check(46 * 60)
    assert past and "0 of 100 samples done" in past


def test_an_eval_on_pace_raises_nothing():
    budget = Budget(SAMPLES, began=0.0, limit_s=45 * 60)
    budget.scoring, budget.done = 60, 50
    assert budget.check(20 * 60) is None


DATA = Dataset(
    samples=[Sample(f"s{i}", [{"role": "user", "content": f"sample {i}"}]) for i in range(10)],
    sha256="d1",
)
TEACHERS = {"qwen38_27b": eval_service.Teacher("org/teacher@main", Path("/teacher"))}


@pytest.fixture
def box(conn, monkeypatch):
    monkeypatch.setattr(config, "SAMPLES_PER_DOMAIN", 4)
    monkeypatch.setattr(eval_service, "_pending", None)
    monkeypatch.setattr(eval_service, "_claiming", None)
    conn.execute("INSERT INTO workers (name, service) VALUES ('test', 'test')")
    crown_genesis(conn)


def evaluate(conn, s, scorer: run.Scorer) -> bool:
    return eval_service.run_once(
        db.Link(conn),
        worker="test",
        teachers=TEACHERS,
        data=DATA,
        s=s,
        spec=fp8_spec(),
        fetch=lambda uri, _cache: Path(uri),
        scorer=scorer,
        upload=lambda _key, _body: None,
    )


def claimed_ahead() -> None:
    """The claim taken ahead at the duel's start, done: it finds nothing while the row runs."""
    thread = eval_service._claiming
    assert thread is not None
    thread.join()


def king_fails(gpu: int) -> run.Scorer:
    def score(*_a, **_k) -> Duel:
        claimed_ahead()
        raise servers.ServerExited(gpu, "CUDA error: out of memory", Path("/llama/gpu4.log"))

    return score


def scores(*_a, **_k) -> Duel:
    claimed_ahead()
    return Duel(run.Score(0.5), run.Score(0.1))


def test_a_king_whose_server_keeps_failing_is_reported_and_its_challenger_kept(box, conn, s):
    sid = submit(conn)
    conn.execute("UPDATE submissions SET state = 'UNIQUE'")
    for _ in range(config.KING_FAILURES_ALERT):
        assert evaluate(conn, s, king_fails(s.gpus("king")[0]))
        row = db.one(conn, "SELECT state, attempts, error FROM submissions WHERE id = %s", (sid,))
        assert (row["state"], row["attempts"]) == (states.UNIQUE, 0)
    errors = [r["error"] for r in conn.execute("SELECT error FROM evals ORDER BY id").fetchall()]
    n = config.KING_FAILURES_ALERT
    assert errors == ["the king's server failed: CUDA error: out of memory"] * (n - 1) + [
        f"the king's server failed {n} evals in a row: CUDA error: out of memory"
    ]
    assert row["error"] == f"the king's server failed {n} evals in a row; queued again"

    # an eval the king's server came through ends the run
    assert evaluate(conn, s, scores) and state(conn, sid) == states.LOST
    submit(conn, hotkey="hk-2", uid=8)
    conn.execute("UPDATE submissions SET state = 'UNIQUE' WHERE state = 'SUBMITTED'")
    assert evaluate(conn, s, king_fails(s.gpus("king")[0]))
    last = db.one(conn, "SELECT error FROM evals ORDER BY id DESC LIMIT 1")["error"]
    assert last == "the king's server failed: CUDA error: out of memory"


def test_a_large_teachers_kv_cache_is_pinned_and_others_are_not(tmp_path):
    from eval_service import servers

    teacher = tmp_path / "models--Qwen--Qwen3.8-27B" / "snapshots" / "abc"
    other = tmp_path / "models--dendriteholdings--Affine-9B-head" / "snapshots" / "def"
    assert servers._kv_cache_flags(teacher) == ["--kv-cache-memory", str(24 * (1 << 30))]
    assert servers._kv_cache_flags(other) == []
