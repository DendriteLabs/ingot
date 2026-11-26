"""The teacher served by another box: answers over HTTP, hidden states downloaded once, the serving
box's copy deleted; no GPU, a fake teacher behind the real endpoint."""

from __future__ import annotations

import json
import struct
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from common import models
from common.config import Settings, settings
from eval_service import servers, teacher_server

HIDDEN = 3  # floats per row: one layer of three


def states_file(path: Path, tokens: list[int]) -> None:
    """A vLLM states file: hidden_states [rows, 1, HIDDEN] F32, row r filled with r, then
    token_ids I64, every row of the request."""
    rows = len(tokens)
    header = {
        "hidden_states": {
            "dtype": "F32",
            "shape": [rows, 1, HIDDEN],
            "data_offsets": [0, rows * HIDDEN * 4],
        },
        "token_ids": {
            "dtype": "I64",
            "shape": [rows],
            "data_offsets": [rows * HIDDEN * 4, rows * (HIDDEN * 4 + 8)],
        },
    }
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    body = b"".join(struct.pack("<f", r) * HIDDEN for r in range(rows))
    body += b"".join(struct.pack("<q", t) for t in tokens)
    path.write_bytes(struct.pack("<Q", len(head)) + head + body)
    Path(str(path) + ".lock").touch()


class FakeTeacher:
    """Writes each request's states into the serving box's states dir, as vLLM does."""

    def __init__(self, states_dir: Path) -> None:
        self.states_dir, self.n = states_dir, 0

    def complete(self, prompt, max_tokens, seed, force=None, book=None, prefetch=False):
        self.n += 1
        path = self.states_dir / "gpu0" / f"req{self.n}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        answer = force[len(prompt) :] if force else [7] * max_tokens
        states_file(path, prompt + answer[:-1])
        return answer, str(path)

    def preemptions(self) -> float:
        return 0.0


@pytest.fixture
def remote(tmp_path, monkeypatch):
    serving, local = tmp_path / "serving", tmp_path / "local"
    serving.mkdir()
    monkeypatch.setattr(servers, "HIDDEN_STATES_DIR", local)
    handler = type(
        "H", (teacher_server.Handler,), {"teacher": FakeTeacher(serving), "states_dir": serving}
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", serving, local
    server.shutdown()


def test_an_answer_and_its_states_come_over_once(remote, tmp_path):
    url, serving, local = remote
    group = servers.RemoteGroup(url, tmp_path)
    assert group.alive() and group.preemptions() == 0.0

    tokens, path = group.complete([1, 2, 3], 4, seed=0)
    assert tokens == [7, 7, 7, 7]
    assert Path(path).parent == local / "remote"
    # only the rows from the last prompt token come over, in llama-states' layout
    header = models.safetensors_header(Path(path))
    assert header["hidden_states"]["shape"] == [4, 1, HIDDEN]
    assert header["token_ids"]["shape"] == [6]
    raw = Path(path).read_bytes()
    data = raw[8 + struct.unpack("<Q", raw[:8])[0] :]
    first = struct.unpack("<q", data[slice(*header["first_row"]["data_offsets"])])[0]
    assert first == 2
    rows = struct.unpack("<12f", data[slice(*header["hidden_states"]["data_offsets"])])
    assert rows == (2.0,) * 3 + (3.0,) * 3 + (4.0,) * 3 + (5.0,) * 3
    assert struct.unpack("<6q", data[slice(*header["token_ids"]["data_offsets"])]) == (
        1,
        2,
        3,
        7,
        7,
        7,
    )
    # the serving box deletes its copy after sending the last byte, so a moment after the download
    deadline = time.monotonic() + 5
    while list(serving.rglob("*.safetensors*")) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not list(serving.rglob("*.safetensors*")), "the serving box keeps no copy"

    forced, _ = group.complete([1, 2], 3, seed=1, force=[1, 2, 5, 6, 7])
    assert forced == [5, 6, 7]

    servers.discard(path)
    assert not Path(path).exists() and not Path(path + ".lock").exists()


def test_only_state_files_inside_the_states_dir_are_served(remote):
    url, _, _ = remote
    for name in ("../../etc/passwd", "gpu0/req1.lock", "missing.safetensors"):
        assert httpx.get(f"{url}/states/{name}").status_code == 404


def test_a_teacher_url_takes_the_teacher_off_this_box(remote, tmp_path, monkeypatch):
    url, _, _ = remote
    monkeypatch.setenv("INGOT_TEACHER_URL", url)
    monkeypatch.setenv("INGOT_TEACHER_GPUS", "")
    settings.cache_clear()
    try:
        groups = servers.serve({"teacher": tmp_path}, (64,))
        assert isinstance(groups["teacher"], servers.RemoteGroup)
    finally:
        servers._groups.clear()
        settings.cache_clear()


def test_gpus_come_from_env(monkeypatch):
    monkeypatch.setenv("INGOT_KING_GPUS", "0,1,2,3")
    monkeypatch.setenv("INGOT_CHALLENGER_GPUS", "4, 5,6,7")
    monkeypatch.setenv("INGOT_TEACHER_GPUS", "")
    s = Settings()
    assert (s.gpus("king"), s.gpus("challenger"), s.gpus("teacher")) == (
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (),
    )


def test_gpus_default_to_four_two_two_on_one_box(monkeypatch):
    for name in ("INGOT_TEACHER_GPUS", "INGOT_KING_GPUS", "INGOT_CHALLENGER_GPUS"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)
    assert (s.gpus("teacher"), s.gpus("king"), s.gpus("challenger")) == (
        (0, 1, 2, 3),
        (4, 5),
        (6, 7),
    )


def test_a_local_teacher_needs_gpus(tmp_path, monkeypatch):
    for name in ("INGOT_TEACHER_GPUS", "INGOT_TEACHER_URL"):
        monkeypatch.setenv(name, "")
    settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="INGOT_TEACHER_GPUS or INGOT_TEACHER_URL"):
            servers.serve({"teacher": tmp_path}, (64,))
    finally:
        servers._groups.clear()
        settings.cache_clear()


def test_requests_take_the_tunnels_in_turn(remote, tmp_path):
    url, serving, _ = remote
    # a second "tunnel": another endpoint whose server writes into the same states dir
    other = FakeTeacher(serving)
    other.n = 100  # its state files must not collide with the first one's
    handler = type("H2", (teacher_server.Handler,), {"teacher": other, "states_dir": serving})
    second = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=second.serve_forever, daemon=True).start()
    try:
        url2 = f"http://127.0.0.1:{second.server_port}"
        group = servers.RemoteGroup(f"{url}, {url2}/", tmp_path)
        assert group.urls == [url, url2] and group.alive()
        for n in range(4):
            tokens, path = group.complete([n + 1], 2, seed=n)
            assert tokens == [7, 7] and models.safetensors_header(Path(path))["first_row"]
            servers.discard(path)
        assert other.n == 102, "every other request went to the second tunnel"
    finally:
        second.shutdown()


def test_a_dead_tunnel_makes_the_teacher_unhealthy(remote, tmp_path):
    url, _, _ = remote
    assert not servers.RemoteGroup(f"{url},http://127.0.0.1:9", tmp_path).alive()
