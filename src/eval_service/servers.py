"""The eval's vLLM servers: one per GPU, each extracting hidden states and accepting forced tokens.
The teacher keeps its servers until it is handed another model; the king's and challenger's are
released after each eval. The GPUs are the eval's only while it runs: between evals a guest may
take them, the teacher's too, and serve() takes them back."""

from __future__ import annotations

import contextlib
import fcntl
import heapq
import itertools
import json
import math
import os
import re
import signal
import subprocess
import sys
import sysconfig
import threading
import time
import uuid
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import httpx
from loguru import logger as log

from common.config import REPO_ROOT, settings
from common.gguf import read_header
from common.gguf.layout import tensor_bytes
from eval_service import config, timing

# a vllm executable whose vLLM loads Prism ggufs: set, gguf models are read by it, not llama-states
GGUF_VLLM = os.environ.get("INGOT_GGUF_VLLM")

HIDDEN_STATES_DIR = settings().hidden_states_dir
_CACHE_RE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
_LAYOUT_RE = re.compile(r"Ingot KV layout: (\{.*\})")
_ERROR_RE = re.compile(r"\b(\w+(?:Error|Exception): .+)")


class KvLayout(NamedTuple):
    num_blocks: int
    lookahead: int
    groups: tuple[tuple[int, int, int], ...]

    def blocks(self, tokens: int) -> int:
        return sum(
            min(math.ceil((tokens + self.lookahead + extra) / size), most)
            for size, extra, most in self.groups
        )


def kv_layout(text: str) -> KvLayout | None:
    found = _LAYOUT_RE.findall(text)
    if not found:
        return None
    raw = json.loads(found[-1])
    groups = tuple((g[0], g[1], g[2] if len(g) > 2 else sys.maxsize) for g in raw["groups"])
    layout = KvLayout(raw["num_blocks"], raw["lookahead"], groups)
    longest = raw["max_model_len"] - raw["lookahead"]
    if layout.blocks(longest) != raw["per_request"]:
        raise ValueError(
            f"vLLM's KV layout books {raw['per_request']} blocks for a {raw['max_model_len']}-token"
            f" request, Ingot's count is {layout.blocks(longest)}: {found[-1]}"
        )
    return layout


class ServerExited(RuntimeError):
    """A vLLM server that exited three times while starting; `reason` is the first error line of
    its last start, the root cause (vLLM ends on a generic "Engine core initialization failed")."""

    def __init__(self, gpu: int, reason: str, log_path: Path) -> None:
        self.gpu, self.reason = gpu, reason
        super().__init__(f"vLLM on GPU {gpu} exited three times: {reason}; see {log_path}")


class Server:
    """One `vllm serve` on one GPU, in its own process group so stopping it stops its workers."""

    def __init__(
        self,
        model_dir: Path,
        gpu: int,
        share: float,
        layers: tuple[int, ...],
        model_len: int = config.MAX_MODEL_LEN,
    ) -> None:
        self.gpu, self.url = gpu, f"http://127.0.0.1:{config.BASE_PORT + gpu}"
        self.log = settings().eval_work_dir / "vllm" / f"gpu{gpu}.log"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        states_dir = HIDDEN_STATES_DIR / f"gpu{gpu}"
        states_dir.mkdir(parents=True, exist_ok=True)
        self.command = _command(model_dir, gpu, share, states_dir, layers, model_len)
        self.cache_tokens = 0
        self.layout: KvLayout | None = None
        # the last run's log stays beside the new one: a server that died is often looked at only
        # after the next eval started its own
        if self.log.exists():
            self.log.replace(self.log.with_suffix(".prev.log"))
        self.log.write_text("")
        self._launch()

    @property
    def capacity(self) -> int:
        """Its KV cache: blocks with vLLM's layout line, tokens without."""
        return self.layout.num_blocks if self.layout else self.cache_tokens

    def restart(self) -> None:
        self.stop()
        self._launch()

    def _launch(self) -> None:
        self.launched_at = self.log.stat().st_size
        with open(self.log, "a") as out:
            self.process = subprocess.Popen(
                self.command,
                env=_env(self.gpu, self.command[0]),
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def wait_ready(self, deadline: float) -> None:
        # Servers cold-compiling the same graph race on the shared compile cache and the losers
        # die; restarted, they find the cache warm. Separate caches per server would instead
        # repeat the whole compile on every GPU.
        for restarts in range(3):
            while time.monotonic() < deadline and self.process.poll() is None:
                with contextlib.suppress(httpx.HTTPError):
                    if httpx.get(f"{self.url}/health", timeout=5).status_code == 200:
                        text = self.log.read_text()
                        found = _CACHE_RE.findall(text)
                        self.cache_tokens = int(found[-1].replace(",", ""))
                        self.layout = kv_layout(text)
                        return
                time.sleep(10)
            if self.process.poll() is None:
                raise TimeoutError(f"vLLM on GPU {self.gpu} not healthy in time; see {self.log}")
            if restarts < 2:
                log.warning("vLLM on GPU {} exited while starting; restarting it", self.gpu)
                self.restart()
        raise ServerExited(self.gpu, self._first_error(), self.log)

    def _first_error(self) -> str:
        with open(self.log, "rb") as f:
            f.seek(self.launched_at)
            text = f.read().decode(errors="replace")
        found = _ERROR_RE.search(text)
        return found.group(1).strip()[:300] if found else "no error line in its log"

    def alive(self) -> bool:
        return self.process.poll() is None

    def preemptions(self) -> float:
        return self._metric("vllm:num_preemptions_total")

    def kv_usage(self) -> float:
        """The share of the KV cache in use right now, 0 to 1."""
        return self._metric("vllm:kv_cache_usage_perc")

    def _metric(self, name: str) -> float:
        text = httpx.get(f"{self.url}/metrics", timeout=30).text
        return sum(float(line.split()[-1]) for line in text.splitlines() if line.startswith(name))

    def stop(self) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(timeout=60)
        # the engine workers outlive the API server for a moment; their memory must be free
        # before the next server starts on this GPU
        for _ in range(60):
            try:
                os.killpg(self.process.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(1)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)


class Waiter:
    """One request in an Admission: its place in line, and once admitted its server and booking,
    which grows by `grow` once `due` has passed (the answer may have outrun its booking)."""

    def __init__(self, seq: int, prefetch: bool) -> None:
        self.seq, self.prefetch, self.server, self.need = seq, prefetch, -1, 0
        self.grow, self.due = 0, float("inf")

    def __lt__(self, other: Waiter) -> bool:
        return self.seq < other.seq


class Admission:
    """Admits requests to a group's servers in line order: the first in line goes to the server
    with the most free budget once it fits there, and the rest wait behind it. Letting whatever
    fits go first starved the long prompts until the end of an eval; forced reads (`first`) go
    ahead of new answers, so a sample whose answer is done is not held behind them. A prefetch
    request (the next eval's) waits in its own line and takes a server only while none of the
    running eval's requests generates there; `promote` makes the prefetch the running eval."""

    def __init__(self, n_servers: int) -> None:
        self.used = [0] * n_servers
        self.usage = [0.0] * n_servers  # each server's live KV usage, set by its group's poll
        self.running = [0] * n_servers  # the running eval's requests on each server
        self.ahead = [0] * n_servers  # prefetch requests on each server
        self.cv = threading.Condition()
        self.line: list[tuple[int, Waiter]] = []  # (tier, waiter): forced reads first
        self.prefetch_line: list[Waiter] = []
        self.admitted: set[Waiter] = set()
        self.tickets = itertools.count()

    def enter(
        self,
        need: int,
        caps: Sequence[int],
        first: bool,
        prefetch: bool,
        grow: int = 0,
        grow_after_s: float = 0.0,
    ) -> Waiter:
        """Wait for this request's turn and room, then book `need` tokens, and `grow` more once
        it has held them for `grow_after_s`. A server has room when its bookings leave `need`
        and its live usage is under KV_USAGE_ADMIT; for a prefetch request also when no
        running-eval request is on it."""

        def room(w: Waiter) -> list[int]:
            return [
                k
                for k, (u, c) in enumerate(zip(self.used, caps, strict=True))
                if u + need <= c
                and self.usage[k] <= config.KV_USAGE_ADMIT
                and (not w.prefetch or self.running[k] == 0)
            ]

        def head(w: Waiter) -> bool:
            if w.prefetch:
                return bool(self.prefetch_line) and self.prefetch_line[0] is w
            return bool(self.line) and self.line[0][1] is w

        with self.cv:
            w = Waiter(next(self.tickets), prefetch)
            self._push(w, first)
            try:
                self.cv.wait_for(lambda: head(w) and bool(room(w)))
            except BaseException:
                self._drop(w)
                self.cv.notify_all()
                raise
            self._drop(w)
            i = max(room(w), key=lambda k: caps[k] - self.used[k])
            w.server, w.need = i, need
            if grow:
                w.grow, w.due = grow, time.monotonic() + grow_after_s
            self.used[i] += need
            (self.ahead if w.prefetch else self.running)[i] += 1
            self.admitted.add(w)
            # the next in line may fit as well
            self.cv.notify_all()
            return w

    def leave(self, w: Waiter) -> None:
        with self.cv:
            self.used[w.server] -= w.need
            (self.ahead if w.prefetch else self.running)[w.server] -= 1
            self.admitted.discard(w)
            self.cv.notify_all()

    def promote(self) -> None:
        """The prefetch becomes the running eval: its requests, waiting or admitted, count as the
        eval's own from here, and the next prefetch starts from nothing."""
        with self.cv:
            for w in self.prefetch_line:
                w.prefetch = False
                heapq.heappush(self.line, (1, w))
            self.prefetch_line.clear()
            for w in self.admitted:
                w.prefetch = False
            for k in range(len(self.running)):
                self.running[k] += self.ahead[k]
                self.ahead[k] = 0
            self.cv.notify_all()

    def _push(self, w: Waiter, first: bool) -> None:
        if w.prefetch:
            heapq.heappush(self.prefetch_line, w)
        else:
            heapq.heappush(self.line, (0 if first else 1, w))

    def _drop(self, w: Waiter) -> None:
        if w.prefetch:
            self.prefetch_line.remove(w)
            heapq.heapify(self.prefetch_line)
        else:
            self.line = [t for t in self.line if t[1] is not w]
            heapq.heapify(self.line)

    def update_usage(self, usage: Sequence[float]) -> None:
        with self.cv:
            self.usage[:] = usage
            self.rebook()
            self.cv.notify_all()

    def rebook(self, now: float | None = None) -> None:
        """Books the whole budget of every admitted request that is due for it."""
        now = time.monotonic() if now is None else now
        for w in self.admitted:
            if w.grow and now >= w.due:
                self.used[w.server] += w.grow
                w.need += w.grow
                w.grow = 0


class Group:
    """One model on several GPUs. A request goes to the server with the most free budget and is
    admitted only while every admitted request fits that server's cache at full length: vLLM
    recomputes a preempted request in one prefill pass, silently turning decode rows into
    prefill rows."""

    def __init__(
        self,
        model_dir: Path,
        gpus: Sequence[int],
        share: float,
        layers: tuple[int, ...],
        role: str = "model",
        model_len: int = config.MAX_MODEL_LEN,
    ) -> None:
        self.model_dir, self.role, self.model_len = model_dir, role, model_len
        self.servers = [Server(model_dir, gpu, share, layers, model_len) for gpu in gpus]
        self.admission = Admission(len(self.servers))

    def wait_ready(self, deadline: float) -> None:
        for server in self.servers:
            server.wait_ready(deadline)
            self._check_cache(server, deadline)
        log.info("the {}'s KV caches: {}", self.role, [s.capacity for s in self.servers])
        threading.Thread(target=self._poll_usage, daemon=True).start()

    def _check_cache(self, server: Server, deadline: float) -> None:
        """Restarts, once, a server whose KV cache came up short of the most this model and
        length got on its GPU before: its cache bounds how many requests run at once. A second
        short start is kept, logged as an error, and is what the next start is held to."""
        key = f"{self.model_dir}:{self.model_len}:gpu{server.gpu}"
        seen = _kv_seen()
        best = seen.get(key, 0)
        short = server.capacity < config.KV_MIN_SHARE * best
        if short:
            log.warning(
                "vLLM on GPU {} came up with a KV cache of {}, short of the {} it had; restarting",
                server.gpu,
                server.capacity,
                best,
            )
            server.restart()
            server.wait_ready(deadline)
            short = server.capacity < config.KV_MIN_SHARE * best
            if short:
                log.error(
                    "vLLM on GPU {} came up short twice: a KV cache of {} of the {} it had;"
                    " the {} runs with fewer requests at once",
                    server.gpu,
                    server.capacity,
                    best,
                    self.role,
                )
        seen[key] = server.capacity if short else max(best, server.capacity)
        with contextlib.suppress(OSError):
            _kv_seen_file().write_text(json.dumps(seen, indent=1))

    def _poll_usage(self) -> None:
        """Feeds each server's live KV usage to the admission while the servers run; a metrics
        read that fails leaves the last value."""
        usage = list(self.admission.usage)
        while self.alive():
            for k, server in enumerate(self.servers):
                with contextlib.suppress(httpx.HTTPError, ValueError):
                    usage[k] = server.kv_usage()
            self.admission.update_usage(usage)
            time.sleep(config.KV_USAGE_POLL_S)

    def alive(self) -> bool:
        return all(server.alive() for server in self.servers)

    def preemptions(self) -> float:
        return sum(server.preemptions() for server in self.servers)

    def promote(self) -> None:
        self.admission.promote()

    def stop(self) -> None:
        for server in self.servers:
            server.stop()

    def complete(
        self,
        prompt: list[int],
        max_tokens: int,
        seed: int,
        force: list[int] | None = None,
        book: int | None = None,
        prefetch: bool = False,
    ) -> tuple[list[int], str]:
        """Answer token ids and the hidden-state file of one request; `book` tokens are booked in
        the server's cache instead of the prompt plus max_tokens; a `prefetch` request is the
        next eval's and waits for a server the running eval has left."""
        if GGUF_VLLM and force is not None and self.role in ("king", "challenger"):
            return self._prefill_read(prompt, force)
        body = {
            "model": "candidate",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "seed": seed,
            **config.SAMPLING,
            "return_token_ids": True,
            "kv_transfer_params": {"include_output_tokens": True},
        }
        if force is not None:
            # max_tokens ends a forced read; stopping at the server's EOS instead would depend
            # on the tokenizer the submission ships (none: an empty one whose EOS is id 0, "!")
            body["vllm_xargs"] = {"force_token_ids": force}
            body["ignore_eos"] = True
        with (
            self._hold(
                book or len(prompt) + max_tokens,
                first=force is not None,
                prefetch=prefetch,
                grow_to=len(prompt) + max_tokens,
                booked_answer=(book or len(prompt) + max_tokens) - len(prompt),
            ) as server,
            timing.stages.timed(f"{self.role} request"),
        ):
            resp = httpx.post(f"{server.url}/v1/completions", json=body, timeout=None)
        resp.raise_for_status()
        out = resp.json()
        path = out["kv_transfer_params"]["hidden_states_path"]
        if GGUF_VLLM and self.role in ("king", "challenger", "teacher"):
            from eval_service.teacher_server import keep_answer_rows

            keep_answer_rows(Path(path), len(prompt) - 1)
        return out["choices"][0]["token_ids"], path

    def _prefill_read(self, prompt: list[int], force: list[int]) -> tuple[list[int], str]:
        """A forced read as one prefill pass over the prompt and the answer but its last token: a
        row for every token a forced decode would feed."""
        body = {
            "model": "candidate",
            "prompt": force[:-1],
            "max_tokens": 1,
            "temperature": 0.0,
            "ignore_eos": True,
            "kv_transfer_params": {"include_output_tokens": False},
        }
        with (
            self._hold(len(force), first=True) as server,
            timing.stages.timed(f"{self.role} request"),
        ):
            resp = httpx.post(f"{server.url}/v1/completions", json=body, timeout=None)
        resp.raise_for_status()
        path = resp.json()["kv_transfer_params"]["hidden_states_path"]
        from eval_service.teacher_server import keep_answer_rows

        keep_answer_rows(Path(path), len(prompt) - 1)
        return force[len(prompt) :], path

    @contextlib.contextmanager
    def _hold(
        self,
        n_tokens: int,
        *,
        first: bool,
        prefetch: bool = False,
        grow_to: int = 0,
        booked_answer: int = 0,
    ) -> Generator[Server]:
        layout = self.servers[0].layout
        if layout is None:
            # whole 800-token attention blocks, plus one block for the request's GDN state
            need = (math.ceil(n_tokens / 800) + 1) * 800
            full = (math.ceil(grow_to / 800) + 1) * 800
            caps = [int(config.ADMISSION_SHARE * server.cache_tokens) for server in self.servers]
        else:
            need, full = layout.blocks(n_tokens), layout.blocks(grow_to)
            caps = [
                int(config.ADMISSION_SHARE * (server.layout or layout).num_blocks)
                for server in self.servers
            ]
        if need > max(caps):
            raise ValueError(f"a request of {n_tokens} tokens can never fit {max(caps)}")
        # a request booked below its whole size books the rest once its booked answer
        # tokens may all have been generated
        grow = max(0, full - need)
        grow_after_s = booked_answer * config.REBOOK_STEP_S
        with timing.stages.timed(f"{self.role} wait"):
            waiter = self.admission.enter(need, caps, first, prefetch, grow, grow_after_s)
        try:
            yield self.servers[waiter.server]
        finally:
            self.admission.leave(waiter)


def _kv_seen_file() -> Path:
    return settings().eval_work_dir / "vllm" / "kv-cache-seen.json"


def _kv_seen() -> dict[str, int]:
    """model:length:gpu → the KV cache a start is held to (Group._check_cache)."""
    try:
        return json.loads(_kv_seen_file().read_text())
    except (OSError, ValueError):
        return {}


class LlamaServer:
    """One llama-states process on one GPU: the gguf model reads forced tokens and writes the
    hidden states of LAYERS as a vLLM server's states file. It takes one request at a time."""

    def __init__(
        self,
        model_dir: Path,
        gpu: int,
        layers: tuple[int, ...],
        index: int = 0,
        model_len: int = config.MAX_MODEL_LEN,
    ) -> None:
        (self.model,) = model_dir.glob("*.gguf")
        self.gpu, self.lock = gpu, threading.Lock()
        self.dir = HIDDEN_STATES_DIR / f"gpu{gpu}"
        self.dir.mkdir(parents=True, exist_ok=True)
        name = f"gpu{gpu}.log" if index == 0 else f"gpu{gpu}-{index}.log"
        self.log = settings().eval_work_dir / "llama" / name
        self.log.parent.mkdir(parents=True, exist_ok=True)
        if self.log.exists():
            self.log.replace(self.log.with_suffix(".prev.log"))
        blocks = ",".join(str(layer - 1) for layer in layers)  # block il is layer il + 1
        self.process = subprocess.Popen(
            [
                str(REPO_ROOT / config.LLAMA_STATES),
                "-m",
                str(self.model),
                "--layers",
                blocks,
                "-c",
                str(model_len),
                "-b",
                str(settings().llama_batch or config.LLAMA_BATCH),
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=open(self.log, "w"),  # noqa: SIM115 - the child keeps it
            text=True,
            start_new_session=True,
        )

    def wait_ready(self, deadline: float) -> None:
        """The model is loaded when the process says so. Its first line is read on a thread, so
        a file that hangs the fork while loading fails at the deadline (the process is killed)
        instead of wedging the eval."""
        line = self._readline(deadline, "not loaded before the deadline")
        try:
            ready = bool(line) and json.loads(line).get("ready") is True
        except json.JSONDecodeError:
            ready = False
        if not ready:
            raise ServerExited(self.gpu, self._first_error(), self.log)

    def _first_error(self) -> str:
        text = self.log.read_text(errors="replace")
        found = re.search(r"(?im)^.*\b(error|failed|cannot)\b.*$", text)
        return found.group(0).strip()[:300] if found else "no error line in its log"

    def alive(self) -> bool:
        return self.process.poll() is None

    def _readline(self, deadline: float, late: str) -> str:
        """The process's next stdout line, read on a thread so a hung process cannot block past
        `deadline`: then it is stopped and ServerExited names its GPU ("" when it exited)."""
        out = self.process.stdout
        assert out
        got: list[str] = []
        reader = threading.Thread(target=lambda: got.append(out.readline()), daemon=True)
        reader.start()
        reader.join(max(0.0, deadline - time.monotonic()))
        if reader.is_alive():
            self.stop()
            raise ServerExited(self.gpu, late, self.log)
        return got[0] if got else ""

    def read(self, tokens: list[int], first: int) -> str:
        """One forced read. A process that dies or hangs raises ServerExited for its GPU, so the
        eval knows whose model failed (a challenger's: it does not run; a king's: not the
        challenger's fault)."""
        path = str(self.dir / f"{uuid.uuid4().hex}.safetensors")
        request = {"tokens": tokens, "first": first, "out": path}
        assert self.process.stdin
        # generous for a 32k-token read at a few thousand tokens per second
        budget = config.LLAMA_READ_S + len(tokens) / 1000 * config.LLAMA_S_PER_1K
        with self.lock:
            deadline = time.monotonic() + budget
            try:
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
            except (BrokenPipeError, OSError):
                raise ServerExited(self.gpu, self._first_error(), self.log) from None
            line = self._readline(deadline, f"a read of {len(tokens)} tokens did not finish")
        if not line:
            raise ServerExited(self.gpu, self._first_error(), self.log)
        reply = json.loads(line)
        if not reply["ok"]:
            discard(path)
            raise RuntimeError(f"llama-states on GPU {self.gpu}: {reply['error']}")
        return path

    def stop(self) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(timeout=60)
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)


def llama_fit(most: int, weights: int, process: int, heads: int, gpu: int) -> int:
    """How many llama-states processes share a reader GPU of `gpu` bytes: at most `most`, each
    its `weights` on the GPU plus `process` bytes, beside the comparison's `heads` and working
    memory, with LLAMA_GPU_MARGIN_BYTES left free. At least one."""
    room = gpu - heads - config.COMPARE_WORK_BYTES - config.LLAMA_GPU_MARGIN_BYTES
    return max(1, min(most, room // (weights + process)))


def gguf_gpu_bytes(model: Path) -> tuple[int, int]:
    """A gguf's bytes on a reader GPU: its tensors but the embedding tables, which llama.cpp
    keeps in host memory; and its head's three copies there (metrics.heads): the teacher's in
    bf16, the king's and the challenger's in float32."""
    g = read_header(model)
    weights = sum(
        tensor_bytes(t.shape, t.ggml_type) or 0
        for name, t in g.tensors.items()
        if not name.endswith("token_embd.weight")
    )
    return weights, math.prod(g.tensors["output.weight"].shape) * (2 + 4 + 4)


def llama_per_gpu(family: str) -> int:
    return config.LLAMA_PER_GPU_BY_FAMILY.get(family, config.LLAMA_PER_GPU)


def llama_processes(family: str, model: Path, gpus: Sequence[int]) -> int:
    """llama_per_gpu (or the box's INGOT_LLAMA_PER_GPU), fewer where `model`'s would not fit."""
    most = settings().llama_per_gpu or llama_per_gpu(family)
    weights, heads = gguf_gpu_bytes(model)
    process = config.LLAMA_PROCESS_BYTES.get(family, config.LLAMA_PROCESS_DEFAULT_BYTES)
    fit = min(llama_fit(most, weights, process, heads, _gpu_bytes(gpu)) for gpu in gpus)
    if fit < most:
        log.warning(
            "{}: {} llama-states per GPU, not {}: {:.2f} GB of weights on the GPU leave no room",
            model.name,
            fit,
            most,
            weights / 1e9,
        )
    return fit


class LlamaGroup:
    """A gguf model on several GPUs, llama_processes llama-states each. It only reads: the answer
    is always the teacher's, so a request is a forced read and returns exactly the forced answer."""

    def __init__(
        self,
        model_dir: Path,
        gpus: Sequence[int],
        layers: tuple[int, ...],
        role: str = "model",
        model_len: int = config.MAX_MODEL_LEN,
        family: str = "",
    ) -> None:
        self.model_dir, self.role, self.model_len = model_dir, role, model_len
        (model,) = model_dir.glob("*.gguf")
        per_gpu = llama_processes(family, model, gpus)
        self.servers = [
            LlamaServer(model_dir, gpu, layers, k, model_len)
            for gpu in gpus
            for k in range(per_gpu)
        ]
        self.waiting = [0] * len(self.servers)
        self.cv = threading.Condition()

    def wait_ready(self, deadline: float) -> None:
        for server in self.servers:
            server.wait_ready(deadline)

    def alive(self) -> bool:
        return all(server.alive() for server in self.servers)

    def preemptions(self) -> float:
        return 0.0  # a read is one pass over its own context; nothing is ever recomputed

    def promote(self) -> None:
        pass

    def stop(self) -> None:
        for server in self.servers:
            server.stop()

    def complete(
        self,
        prompt: list[int],
        max_tokens: int,
        seed: int,
        force: list[int] | None = None,
        book: int | None = None,
        prefetch: bool = False,
    ) -> tuple[list[int], str]:
        if force is None or len(force) != len(prompt) + max_tokens:
            raise ValueError(f"the {self.role} runs in llama.cpp and only reads a forced answer")
        with self.cv:
            i = min(range(len(self.servers)), key=self.waiting.__getitem__)
            self.waiting[i] += 1
        try:
            with timing.stages.timed(f"{self.role} request"):
                # the last answer token is never read back in: rows are prompt + answer[:-1]
                path = self.servers[i].read(force[:-1], len(prompt) - 1)
        finally:
            with self.cv:
                self.waiting[i] -= 1
        return force[len(prompt) :], path


def _post_retrying(url: str, body: Mapping[str, object], tries: int = 3) -> httpx.Response:
    """A POST whose connection failures (a tunnel or server refusing a burst) are retried; an
    answer that arrived is never retried."""
    for attempt in range(tries):
        try:
            return httpx.post(url, json=body, timeout=None)
        except httpx.TransportError as exc:
            if attempt == tries - 1:
                raise
            log.warning("teacher request to {} failed ({}); retrying", url, exc)
            time.sleep(2 + 3 * attempt)
    raise AssertionError("unreachable")


class RemoteGroup:
    """The teacher served by another box (ingot-teacher-server, through a tunnel): its answers come
    over HTTP and each request's hidden states are downloaded into the local states dir, where the
    comparison reads them as it reads a local server's. `url` may list several comma-separated
    tunnels to the same server; each request and its download take the next one in turn."""

    def __init__(self, url: str, model_dir: Path) -> None:
        self.urls = [u.strip().rstrip("/") for u in url.split(",") if u.strip()]
        self.url, self.model_dir = self.urls[0], model_dir
        self._turn = itertools.cycle(self.urls)
        self._lock = threading.Lock()
        self.dir = HIDDEN_STATES_DIR / "remote"
        self.dir.mkdir(parents=True, exist_ok=True)

    def wait_ready(self, deadline: float) -> None:
        while time.monotonic() < deadline:
            if self.alive():
                return
            time.sleep(10)
        raise TimeoutError(f"the remote teacher at {self.url} is not healthy")

    def alive(self) -> bool:
        """Every tunnel answers: a dead one would fail every request sent its way."""
        with contextlib.suppress(httpx.HTTPError):
            return all(httpx.get(f"{u}/health", timeout=5).status_code == 200 for u in self.urls)
        return False

    def preemptions(self) -> float:
        return float(httpx.get(f"{self.url}/preemptions", timeout=30).json()["preemptions"])

    def stop(self) -> None:
        pass

    def promote(self) -> None:
        httpx.post(f"{self.url}/promote", timeout=30).raise_for_status()

    def complete(
        self,
        prompt: list[int],
        max_tokens: int,
        seed: int,
        force: list[int] | None = None,
        book: int | None = None,
        prefetch: bool = False,
    ) -> tuple[list[int], str]:
        body = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "seed": seed,
            "force": force,
            "book": book,
            "prefetch": prefetch,
        }
        with self._lock:
            url = next(self._turn)
        with timing.stages.timed("teacher request"):
            resp = _post_retrying(f"{url}/complete", body)
        resp.raise_for_status()
        out = resp.json()
        path = str(self.dir / f"{uuid.uuid4().hex}.safetensors")
        Path(path + ".lock").touch()
        size = 0
        try:
            with (
                timing.stages.timed("teacher download"),
                httpx.stream("GET", f"{url}/states/{out['states']}", timeout=None) as r,
            ):
                r.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                        size += len(chunk)
        except BaseException:
            discard(path)
            raise
        timing.stages.add("teacher states MB", size / 1e6)
        return out["token_ids"], path


# the state files a sample of this process still needs: the sweep leaves them however old, as an
# answer taken ahead waits for its duel and a sample can wait long for room in /dev/shm
_held: set[str] = set()
_held_lock = threading.Lock()


def hold(path: str) -> str:
    """Keeps `path` from the sweep until it is discarded."""
    with _held_lock:
        _held.add(path)
    return path


def discard(path: str) -> None:
    """Delete a request's state file, after the server finished writing it: deleting earlier
    leaves an orphan the server writes afterwards, which fills /dev/shm."""
    with contextlib.suppress(FileNotFoundError), open(path + ".lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
    for name in (path + ".lock", path):
        with contextlib.suppress(FileNotFoundError):
            os.remove(name)
    with _held_lock:
        _held.discard(path)


def sweep(older_than_s: float = 0.0) -> int:
    """Delete the state files (and lone locks) under HIDDEN_STATES_DIR untouched for `older_than_s`
    seconds: what a killed process, or an eval that never fetched them, left behind. The held ones
    stay however old. The count."""
    cutoff = time.time() - older_than_s
    paths = {
        p.with_suffix("") if p.suffix == ".lock" else p
        for p in HIDDEN_STATES_DIR.rglob("*.safetensors*")
    }
    with _held_lock:
        held = set(_held)
    swept = 0
    for path in paths:
        if str(path) in held:
            continue
        with contextlib.suppress(FileNotFoundError):
            times = [p.stat().st_mtime for p in (path, Path(f"{path}.lock")) if p.exists()]
            if times and max(times) < cutoff:
                discard(str(path))
                swept += 1
    return swept


class SplitTeacher:
    """The teacher on this box's INGOT_TEACHER_GPUS and on another box (INGOT_TEACHER_URL) at once:
    each request goes to the side with fewer requests in flight per GPU, so both stay busy."""

    def __init__(self, local: Group, remote: RemoteGroup, remote_gpus: int) -> None:
        self.local, self.remote, self.model_dir = local, remote, local.model_dir
        self.model_len = local.model_len
        self.weights = {"local": len(local.servers), "remote": remote_gpus}
        self.inflight = {"local": 0, "remote": 0}
        self.lock = threading.Lock()

    def wait_ready(self, deadline: float) -> None:
        self.local.wait_ready(deadline)
        self.remote.wait_ready(deadline)

    def alive(self) -> bool:
        return self.local.alive() and self.remote.alive()

    def preemptions(self) -> float:
        return self.local.preemptions() + self.remote.preemptions()

    def stop(self) -> None:
        self.local.stop()

    def promote(self) -> None:
        self.local.promote()
        self.remote.promote()

    def complete(
        self,
        prompt: list[int],
        max_tokens: int,
        seed: int,
        force: list[int] | None = None,
        book: int | None = None,
        prefetch: bool = False,
    ) -> tuple[list[int], str]:
        with self.lock:
            side = min(self.inflight, key=lambda k: self.inflight[k] / self.weights[k])
            self.inflight[side] += 1
        try:
            group = self.local if side == "local" else self.remote
            return group.complete(prompt, max_tokens, seed, force, book, prefetch)
        finally:
            with self.lock:
                self.inflight[side] -= 1


Groups = Group | LlamaGroup | RemoteGroup | SplitTeacher
_groups: dict[str, Groups] = {}
_serving = threading.Lock()


def final_layers(teacher_dir: Path) -> tuple[int, ...]:
    cfg = json.loads((teacher_dir / "config.json").read_text())
    return (cfg.get("text_config", cfg)["num_hidden_layers"],)


def serve(
    models: dict[str, Path],
    layers: tuple[int, ...],
    model_len: int = config.MAX_MODEL_LEN,
    family: str = "",
) -> dict[str, Groups]:
    """Groups serving `models` (role → model dir) for requests up to `model_len` tokens, healthy.
    A role whose model or length changed or whose server died is restarted; the others keep
    running. With INGOT_TEACHER_URL set the teacher is another box's and takes no GPU here: its
    length is that box's (teacher_server)."""
    remote_teacher = settings().teacher_url
    started = time.monotonic()
    relieved = False
    with _serving:
        for role, model_dir in models.items():
            group = _groups.get(role)
            # a remote teacher's length is its own box's
            length = getattr(group, "model_len", model_len)
            if group and group.model_dir == model_dir and length == model_len and group.alive():
                log.info("the {} keeps its servers: {}", role, model_dir)
                continue
            if group:
                group.stop()
            if not relieved:
                relieve_memory()
                relieved = True
            if role == "teacher" and remote_teacher and settings().gpus("teacher"):
                gpus = settings().gpus("teacher")
                clear(gpus)
                log.info("teacher split: GPUs {} here and {}: {}", gpus, remote_teacher, model_dir)
                local = Group(model_dir, gpus, config.MEMORY_SHARE[role], layers, role, model_len)
                _groups[role] = SplitTeacher(
                    local, RemoteGroup(remote_teacher, model_dir), settings().remote_teacher_gpus
                )
                continue
            if role == "teacher" and remote_teacher:
                log.info("using the teacher at {}: {}", remote_teacher, model_dir)
                _groups[role] = RemoteGroup(remote_teacher, model_dir)
                continue
            gpus = settings().gpus(role)
            if not gpus:
                raise RuntimeError(
                    f"no GPUs for the {role}: set INGOT_{role.upper()}_GPUS"
                    + (" or INGOT_TEACHER_URL" if role == "teacher" else "")
                )
            clear(gpus)
            log.info("starting the {} on GPUs {}: {}", role, gpus, model_dir)
            if any(model_dir.glob("*.gguf")) and not GGUF_VLLM:
                _groups[role] = LlamaGroup(model_dir, gpus, layers, role, model_len, family)
            else:
                share = config.MEMORY_SHARE[role]
                _groups[role] = Group(model_dir, gpus, share, layers, role, model_len)
        deadline = time.monotonic() + config.SERVER_START_S
        # waited in turn: a role's time is when it was found ready, at most later than it became so
        for role in models:
            _groups[role].wait_ready(deadline)
            log.info("the {} is ready, {:.0f}s into serve", role, time.monotonic() - started)
        return {role: _groups[role] for role in models}


def clear(gpus: Sequence[int]) -> None:
    """Kills every process holding memory on `gpus` that no Ingot service started, until the GPUs
    stay clear: a guest that took them between evals, or the servers a killed eval left behind."""
    killed_at = None
    while True:
        strangers = [pid for pid in _gpu_pids(gpus) if not _ingot(pid)]
        for pid in strangers:
            log.warning("GPUs {}: killing pid {}, not an Ingot process", list(gpus), pid)
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        if strangers:
            killed_at = time.monotonic()
        elif killed_at is None or time.monotonic() - killed_at >= config.GPUS_CLEAR_S:
            return
        time.sleep(1)


def memory_short(pressure: str, meminfo: str) -> str | None:
    """Why the page cache should go before servers start (/proc/pressure/memory and /proc/meminfo
    as read), or None: the box stalls on memory, or has little of it free."""
    full = re.search(r"^full avg10=([\d.]+)", pressure, re.M)
    if full and float(full.group(1)) >= config.MEMORY_STALL_PCT:
        return f"the box stalls on memory ({full.group(1)}% full avg10)"
    kb = {key: int(n) for key, n in re.findall(r"^(\w+):\s+(\d+) kB", meminfo, re.M)}
    total, free = kb.get("MemTotal"), kb.get("MemFree")
    if total and free is not None and free < config.FREE_MEMORY_SHARE * total:
        return f"{free / 2**20:.1f} GiB of {total / 2**20:.0f} GiB free"
    return None


def relieve_memory() -> None:
    """Drops the page cache when memory_short says so. Best effort: a box that does not allow it
    (not Linux, not root, a read-only /proc/sys) starts its servers as it is."""
    reason = memory_short(_read("/proc/pressure/memory"), _read("/proc/meminfo"))
    if reason is None:
        return
    log.warning("{}: dropping the page cache before the servers start", reason)
    try:
        os.sync()
        Path("/proc/sys/vm/drop_caches").write_text("1\n")
    except OSError as exc:
        log.warning("dropping the page cache failed: {}", exc)
        return
    after = memory_short(_read("/proc/pressure/memory"), _read("/proc/meminfo"))
    log.info("page cache dropped{}", f"; still {after}" if after else "")


def _read(path: str) -> str:
    with contextlib.suppress(OSError):
        return Path(path).read_text()
    return ""


def _smi(query: str) -> list[list[str]]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [[field.strip() for field in line.split(",")] for line in out.splitlines() if line]


def _gpu_bytes(gpu: int) -> int:
    return next(
        int(mib) << 20 for index, mib in _smi("gpu=index,memory.total") if int(index) == gpu
    )


def _gpu_pids(gpus: Sequence[int]) -> set[int]:
    """The processes holding memory on `gpus`."""
    uuids = {uuid for index, uuid in _smi("gpu=index,uuid") if int(index) in gpus}
    return {int(pid) for uuid, pid in _smi("compute-apps=gpu_uuid,pid") if uuid in uuids}


def _ingot(pid: int) -> bool:
    """Whether `pid` is this service, another Ingot service (the dedup shares a GPU) or a process
    one of them started. A process that is gone counts: there is nothing left to kill."""
    while pid > 1:
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            parent = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except OSError:
            return True
        service = len(argv) > 1 and Path(os.fsdecode(argv[1])).name.startswith("ingot-")
        if service or pid == os.getpid():
            return True
        pid = parent
    return False


def release(*roles: str) -> None:
    """Stops these roles' servers, so their GPUs are free between evals."""
    for role in roles:
        if group := _groups.pop(role, None):
            group.stop()


def stop_all() -> None:
    for group in _groups.values():
        group.stop()
    _groups.clear()


def _command(
    model_dir: Path,
    gpu: int,
    share: float,
    states_dir: Path,
    layers: tuple[int, ...],
    model_len: int,
) -> list[str]:
    extract = {
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": layers}},
    }
    connector = {
        "kv_connector": "ExampleHiddenStatesConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"shared_storage_path": str(states_dir)},
    }
    gguf = next(model_dir.glob("*.gguf"), None) if GGUF_VLLM else None
    cfg = model_dir / "config.json"
    arch = json.loads(cfg.read_text())["architectures"][0] if cfg.exists() else None
    return [
        GGUF_VLLM if gguf and GGUF_VLLM else str(Path(sys.executable).with_name("vllm")),
        "serve",
        str(gguf or model_dir),
        "--served-model-name",
        "candidate",
        "--host",
        "127.0.0.1",
        "--port",
        str(config.BASE_PORT + gpu),
        "--gpu-memory-utilization",
        str(share),
        "--generation-config",
        "vllm",
        "--language-model-only",
        "--max-model-len",
        str(model_len),
        # the extractor's supported setup: a whole prompt is one prefill pass, and every row is
        # computed for its own request (prefix-cache reuse is not bit-exact)
        "--max-num-batched-tokens",
        str(2 * model_len if gguf else model_len),
        "--no-enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--max-num-seqs",
        "256",
        "--mamba-ssm-cache-dtype",
        "float32",
        # sm_120's FlashInfer GDN prefill kernel is about 1% off the reference
        "--gdn-prefill-backend",
        "triton",
        "--logits-processors",
        "eval_service.forcer:TrajectoryForcer",
        "--speculative-config",
        json.dumps(extract),
        "--kv-transfer-config",
        json.dumps(connector),
        *config.VLLM_FLAGS_BY_ARCH.get(arch, []),
        *_kv_cache_flags(model_dir),
    ]


def _kv_cache_flags(model_dir: Path) -> list[str]:
    """The teacher's pinned KV cache (config.TEACHER_KV_CACHE_BYTES), when its model names one."""
    path = str(model_dir)
    pinned = [b for name, b in config.TEACHER_KV_CACHE_BYTES.items() if name in path]
    return ["--kv-cache-memory", str(pinned[0])] if pinned else []


def _env(gpu: int, exe: str | None = None) -> dict[str, str]:
    # The CUDA toolkit comes from the pip wheels inside the venv; FlashInfer's and Triton's JIT
    # (nvcc, ninja, the linker) must be pointed at it.
    purelib = Path(sysconfig.get_paths()["purelib"])
    if exe and exe == GGUF_VLLM:
        purelib = next((Path(exe).parent.parent / "lib").glob("python3*/site-packages"))
    cu = purelib / "nvidia" / "cu13"
    libs = f"{cu}/lib:{cu}/lib64"
    cache = settings().eval_work_dir / "compile-cache"
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "CUDA_HOME": str(cu),
        "CUDA_PATH": str(cu),
        "PATH": f"{cu}/bin:{Path(exe or sys.executable).parent}:{os.environ.get('PATH', '')}",
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "LD_LIBRARY_PATH": f"{libs}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        "LIBRARY_PATH": f"{libs}:{os.environ.get('LIBRARY_PATH', '')}",
        "NVCC_APPEND_FLAGS": "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
        # kept across restarts: a cold compile adds about ten minutes to a server start
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "VLLM_ENGINE_READY_TIMEOUT_S": str(config.SERVER_START_S),
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
