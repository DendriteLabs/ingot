"""One evaluation: the teacher answers every drawn prompt, the king and the challenger read the same
tokens, and both are measured against the teacher's next-token distribution on the answer tokens;
then the win rule."""

from __future__ import annotations

import contextlib
import json
import math
import queue
import shutil
import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger as log

from common.config import settings
from eval_service import config, servers, timing
from eval_service.dataset import Sample, listed

if TYPE_CHECKING:
    from eval_service.metrics import Sums


@dataclass(frozen=True)
class Score:
    """How far a model is from the teacher: the mean KL(teacher ‖ model) of the next-token
    distributions over the answer tokens of each domain, the domains weighed by their shares of
    the samples (by_domain)."""

    kl: float


@dataclass(frozen=True)
class Duel:
    challenger: Score
    king: Score
    samples: list[dict[str, Any]] = field(default_factory=list)


def needed(king: Score, margin: float) -> Score:
    """How much closer on KL a challenger must be than this king."""
    return Score(kl=margin * king.kl)


def won(challenger: Score, king: Score, margin: float) -> bool:
    """The challenger must be closer to the teacher on KL by the margin. A model whose score is not
    finite diverged (inf, NaN, or it left the teacher's answer): a diverged challenger loses, and a
    diverged king loses to any challenger that did not. NaN compares False, so without this a king
    that diverges on some inputs could never be beaten."""
    if not _finite(challenger):
        return False
    if not _finite(king):
        return True
    return king.kl - challenger.kl >= needed(king, margin).kl


def _finite(s: Score) -> bool:
    return math.isfinite(s.kl)


DIVERGED = Score(kl=math.inf)


class Preempted(RuntimeError):
    """A model server ran out of KV cache and preempted a request. It is the box's failure, not
    the submission's: main.py queues the eval again without spending an attempt."""


class LeftAnswer(ValueError):
    """A model read the teacher's answer and did not reproduce it: the model's own doing."""

    def __init__(self, role: str, message: str) -> None:
        self.role = role
        super().__init__(message)


Scorer = Callable[..., Duel]  # (teacher, challenger, king, samples, *, on_progress=None, ...)
Progress = Callable[[int], None]
Result = tuple[dict[str, "Sums"], dict[str, Any]]
# sample index -> the teacher's (answer, states file), answered ahead by a Prefetch
Prefetched = dict[int, Future[tuple[list[int], str]]]


class Budget:
    """An eval's time limit, counted from `began` (time.monotonic()). Told when its scoring
    started and how many samples are done, `check` returns, once each, the alert that the eval is
    projected to run past the limit and the one that it has; `watch` raises them as they come."""

    def __init__(
        self, samples: Sequence[Sample], began: float, limit_s: float = config.EVAL_BUDGET_S
    ) -> None:
        self.samples, self.began, self.limit_s = samples, began, limit_s
        self.scoring: float | None = None
        self.done = 0
        self.alerted: set[str] = set()

    def projected(self, now: float) -> float | None:
        if self.scoring is None:
            return None
        return projected_s(self.samples, self.done, self.scoring - self.began, now - self.scoring)

    def check(self, now: float) -> str | None:
        elapsed, projected = now - self.began, self.projected(now)
        done = f"{self.done} of {len(self.samples)} samples done"
        limit = f"its {self.limit_s / 60:.0f}-min budget"
        if elapsed > self.limit_s and "past" not in self.alerted:
            self.alerted.add("past")
            return f"has run {elapsed / 60:.0f} min, past {limit} ({done})"
        if projected is not None and projected > self.limit_s and not self.alerted:
            self.alerted.add("projected")
            return (
                f"projected to take {projected / 60:.0f} min, past {limit}"
                f" ({done} after {elapsed / 60:.0f} min)"
            )
        return None

    def watch(self, stop: threading.Event, alert: Callable[[str], None]) -> None:
        """Checks every TIMING_REPORT_S until `stop`."""
        while not stop.wait(config.TIMING_REPORT_S):
            try:
                if message := self.check(time.monotonic()):
                    alert(message)
            except Exception:
                log.exception("checking the eval's time budget failed")


def projected_s(
    samples: Sequence[Sample], done: int, setup_s: float, scoring_s: float
) -> float | None:
    """An eval's whole time if its other samples go at the pace of its `done` ones: the done
    ones taken as the first in the duel's order, each weighing what it costs the teacher. None
    until BUDGET_MIN_DONE_SHARE of them are done."""
    if done < max(1, config.BUDGET_MIN_DONE_SHARE * len(samples)):
        return None
    work = [_work(sample) for sample in sorted(samples, key=_order)]
    return setup_s + scoring_s * sum(work) / sum(work[:done])


def _work(sample: Sample) -> float:
    """What a sample costs the teacher in answer tokens: its answer budget, and its prompt at an
    eighth of an answer token per prompt token of about four characters."""
    return answer_budget(sample) + _size(sample) / 32


@dataclass
class Round:
    """Keep one teacher trace and one king measurement per prompt, outside /dev/shm."""

    directory: Path
    retain: bool = True
    traces: dict[int, tuple[list[int], str, Sums]] = field(default_factory=dict)

    def save(self, i: int, answer: list[int], path: str, king: Sums) -> None:
        # Called after load_states has waited for the server's writer lock.
        target = self.directory / str(i)
        shutil.copyfile(path, target)
        target.with_suffix(".lock").touch()
        self.traces[i] = answer, str(target), king


def duel(
    teacher_dir: Path,
    challenger_dir: Path,
    king_dir: Path,
    samples: Sequence[Sample],
    *,
    family: str,
    on_progress: Progress | None = None,
    prefetched: Prefetched | None = None,
    budget: Budget | None = None,
    shared: Round | None = None,
) -> Duel:
    """`prefetched` answers (a Prefetch's) are taken instead of asking the teacher; `budget` is
    told the duel's progress."""
    models = {"teacher": teacher_dir, "king": king_dir, "challenger": challenger_dir}
    evaluation = _Evaluation(models, len(samples), family, on_progress, prefetched, budget)
    evaluation.shared = shared
    try:
        results = evaluation.run(samples)
    finally:
        evaluation.release()
    log.info(
        "eval timing, {} samples scored in {:.0f}s: {}",
        len(results),
        timing.stages.elapsed(),
        timing.stages.line(),
    )
    log.info("eval slowest samples: {}", timing.stages.slowest(5))
    return Duel(
        challenger=evaluation.score(results, "challenger"),
        king=evaluation.score(results, "king"),
        samples=[record for _, record in results],
    )


class _Evaluation:
    """The servers, tokenizer and comparison GPUs of one duel, and the steps each sample goes
    through: the teacher's answer, the forced reads of it, and the comparison."""

    # metrics needs torch, which only the GPU box installs, so it is imported where it is used

    budget: Budget | None = None

    shared: Round | None = None

    def __init__(
        self,
        models: dict[str, Path],
        total: int,
        family: str,
        on_progress: Progress | None = None,
        prefetched: Prefetched | None = None,
        budget: Budget | None = None,
    ) -> None:
        from eval_service import metrics

        started = time.monotonic()
        self.family, self.budget = family, budget
        layers = servers.final_layers(models["teacher"])
        self.groups = servers.serve(models, layers, longest(family), family)
        serving = time.monotonic()
        self.tokenizer = load_tokenizer(models["teacher"])
        self.eos = _eos(models["teacher"], self.tokenizer)
        self.state_bytes = state_bytes_per_token(models["teacher"])
        # both readers' GPUs: a gguf reader leaves most of its GPU free
        readers = (*settings().gpus("king"), *settings().gpus("challenger"))
        devices = [f"cuda:{gpu}" for gpu in readers]
        self.heads = metrics.heads(models, devices)
        log.info(
            "eval setup: servers ready in {:.0f}s, tokenizer and final heads loaded in {:.0f}s",
            serving - started,
            time.monotonic() - serving,
        )
        self.free_devices: queue.Queue[str] = queue.Queue()
        for dev in devices:
            self.free_devices.put(dev)
        # Each thread that touches a GPU gets its own cuBLAS handle and workspace there; one
        # thread per GPU keeps that to one.
        self.compare_on = {dev: ThreadPoolExecutor(1) for dev in devices}
        self.preemptions_at_start = self._preemptions()
        self.total, self.done, self.lock = total, 0, threading.Lock()
        self.on_progress = on_progress
        self.prefetched = prefetched if prefetched is not None else {}
        self.diverged: set[str] = set()

    def release(self) -> None:
        """Frees the comparison GPUs: between evals the box's GPUs hold nothing of this process
        but its CUDA contexts."""
        from eval_service import metrics

        self.heads = {}
        metrics.release()

    def run(self, samples: Sequence[Sample]) -> list[Result]:
        """The results of the samples that went through. A sample that fails is logged and left
        out; more than MAX_FAILED_SHARE of them, or none scored at all, ends the eval. A king
        or challenger that left the teacher's answer is marked diverged (self.diverged): the
        sample is left out for every role, so a model could otherwise shed the prompts it does
        worst on, and the king's with them."""
        timing.stages.reset()
        if self.budget:
            self.budget.scoring = time.monotonic()
        if self.prefetched:
            # the prefetch was this eval's: its requests are the running eval's from here
            self.groups["teacher"].promote()
        pool = ThreadPoolExecutor(config.WORKERS)
        results: list[Result] = []
        failed = 0
        stop = threading.Event()
        try:
            report = (stop, len(samples), self.budget)
            threading.Thread(target=_report, args=report, daemon=True).start()
            # longest answer budgets first, longest prompts within: a long answer admitted late
            # runs alone at the end; each keeps its index (its seed), and results stay in order
            by_size = sorted(range(len(samples)), key=lambda i: _order(samples[i]))
            started = {i: pool.submit(self._sample, i, samples[i]) for i in by_size}
            futures = [started[i] for i in range(len(samples))]
            for sample, future in zip(samples, futures, strict=True):
                try:
                    results.append(self._await(future))
                except Preempted:
                    raise  # the answers cannot be trusted from here: the eval ends now
                except servers.ServerExited:
                    raise  # a dead model server ends the eval; main.py blames its GPU's model
                except Exception as exc:
                    if self.shared is not None:
                        # Never rank challengers on different subsets of a round.
                        raise
                    failed += 1
                    if isinstance(exc, LeftAnswer) and exc.role in ("king", "challenger"):
                        self.diverged.add(exc.role)
                    log.warning("sample {} failed ({} so far): {}", sample.id, failed, exc)
                    if failed > config.MAX_FAILED_SHARE * len(samples):
                        raise RuntimeError(f"{failed} samples failed, the last: {exc}") from exc
        finally:
            stop.set()
            pool.shutdown(cancel_futures=True)
            for executor in self.compare_on.values():
                executor.shutdown()
        self._check_preemptions()
        if not results:
            raise RuntimeError("no sample was scored")
        return results

    def score(self, results: list[Result], role: str) -> Score:
        """The role's score over the samples it read; DIVERGED for a role that left the teacher's
        answer on any sample."""
        if role in self.diverged:
            return DIVERGED
        return by_domain(
            [(record["domain"], by_role[role]) for by_role, record in results if role in by_role]
        )

    def _teacher_room(self, prompt: list[int], sample: Sample) -> int:
        """Booked before the teacher answers: its answer rows at the full budget, and the readers'
        prompt rows, which their files hold until they are cut to the answer rows."""
        teacher = state_bytes(prompt, sample, self.state_bytes, self.family, answer_only=True)
        return teacher + 2 * len(prompt) * self.state_bytes

    def _reader_room(self, answer: list[int]) -> int:
        """The readers' answer rows, booked once the answer is known."""
        return 2 * len(answer) * self.state_bytes

    def _sample(self, i: int, sample: Sample) -> Result:
        paths: dict[str, str] = {}  # role -> the hidden-state file its server wrote
        trace = self.shared.traces.get(i) if self.shared else None
        stack = contextlib.ExitStack()  # the sample's room in /dev/shm, given back last
        started = time.monotonic()
        try:
            prompt = _render(self.tokenizer, sample.messages, sample.tools)
            ahead = self.prefetched.pop(i, None)
            if ahead is not None:
                try:
                    with timing.stages.timed("prefetched"):
                        answer, paths["teacher"] = ahead.result()
                except Exception as exc:
                    log.warning("the answer taken ahead for {} failed: {}", sample.id, exc)
                    ahead = None
            if trace is not None:
                answer, paths["teacher"], _ = trace
                stack.enter_context(ROOM.reserve(len(prompt) * self.state_bytes))
            elif ahead is None:
                with timing.stages.timed("shm wait"):
                    stack.enter_context(ROOM.reserve(self._teacher_room(prompt, sample)))
                with timing.stages.timed("teacher"):
                    answer, paths["teacher"] = generate(
                        self.groups["teacher"],
                        prompt,
                        i,
                        sample.id,
                        answer_budget(sample),
                        booked_answer(sample, self.family),
                        model_len(sample, self.family),
                    )
            stack.enter_context(ROOM.reserve(self._reader_room(answer), wait=False))
            with timing.stages.timed("read"):
                self._read_along(i, sample, prompt, answer, paths)
            with timing.stages.timed("compare"):
                sums = self._compare(prompt, answer, paths)
            if trace is not None:
                sums["king"] = trace[2]
            if self.shared is not None:
                # A reader that diverges loses without discarding the other models' sample.
                for role in ("king", "challenger"):
                    if role not in sums:
                        from eval_service.metrics import Sums

                        sums[role] = Sums(len(answer), kl=math.inf)
                if trace is None and self.shared.retain:
                    self.shared.save(i, answer, paths["teacher"], sums["king"])
            timing.stages.sample(sample.id, time.monotonic() - started, len(prompt), len(answer))
            return sums, self._record(sample, prompt, answer, sums)
        finally:
            self._count()  # a failed sample counts too, so progress reaches the total
            if trace is not None:
                paths.pop("teacher", None)
            for path in paths.values():
                servers.discard(path)
            stack.close()

    def _read_along(
        self, i: int, sample: Sample, prompt: list[int], answer: list[int], paths: dict[str, str]
    ) -> None:
        """The king and the challenger read the answer, forced; each must reproduce it token for
        token."""
        readers = {"king": self.groups["king"], "challenger": self.groups["challenger"]}
        if self.shared and i in self.shared.traces:
            del readers["king"]
        with ThreadPoolExecutor(len(readers)) as pool:
            futures = {
                role: pool.submit(group.complete, prompt, len(answer), i, prompt + answer)
                for role, group in readers.items()
            }
        reads, errors = {}, []
        # every finished request's file must be discarded, even when another one failed
        for role, future in futures.items():
            try:
                reads[role], path = future.result()
                paths[role] = servers.hold(path)
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
        for role, read in reads.items():
            if read != answer:
                if self.shared:
                    servers.discard(paths.pop(role))
                    continue
                raise LeftAnswer(role, f"{sample.id}: the {role} left the teacher's answer")

    def _compare(
        self, prompt: list[int], answer: list[int], paths: dict[str, str]
    ) -> dict[str, Sums]:
        from eval_service import metrics

        with timing.stages.timed("compare wait"):
            dev = self.free_devices.get()
        try:
            # the last answer token is never fed back in, so no server wrote a row for it
            with timing.stages.timed("compare load"):
                states = {
                    role: metrics.load_states(p, prompt + answer[:-1], len(prompt) - 1)
                    for role, p in paths.items()
                }
            with timing.stages.timed("compare math"):
                return (
                    self.compare_on[dev]
                    .submit(metrics.compare, states, self.heads[dev], answer, dev)
                    .result()
                )
        finally:
            self.free_devices.put(dev)

    def _record(
        self, sample: Sample, prompt: list[int], answer: list[int], sums: dict[str, Sums]
    ) -> dict[str, Any]:
        return {
            "sample_id": sample.id,
            "domain": sample.domain,
            "prompt_tokens": len(prompt),
            "answer_tokens": len(answer),
            "ended_with_eos": answer[-1] in self.eos,
            "runs": {role: s.summary() for role, s in sums.items()},
        }

    def _count(self) -> None:
        with self.lock:
            self.done += 1
            done = self.done
            if self.budget:
                self.budget.done = done
            if done % 100 == 0:
                log.info("eval progress: {} of {} samples", done, self.total)
        chunks = config.PROGRESS_CHUNKS
        if self.on_progress and done * chunks // self.total > (done - 1) * chunks // self.total:
            try:
                self.on_progress(done)
            except Exception:
                log.exception("eval progress report failed")

    def _preemptions(self) -> float:
        return sum(group.preemptions() for group in self.groups.values())

    def _check_preemptions(self) -> None:
        """Ends the eval once a server has preempted a request: vLLM recomputes it in one prefill
        pass, so its answer rows are no longer decode rows."""
        if self._preemptions() != self.preemptions_at_start:
            raise Preempted("vLLM preempted requests: their answer rows came from a prefill pass")

    def _await(self, future: Future[Result]) -> Result:
        """A sample's result, looking for preemptions while it is awaited: a preempted eval ends
        when it happens, not after its last sample."""
        while True:
            try:
                return future.result(timeout=config.PREEMPTION_POLL_S)
            except FutureTimeout:
                if future.done():
                    return future.result()  # the sample itself timed out: its own failure
                self._check_preemptions()


def by_domain(sums: Sequence[tuple[str, Any]]) -> Score:
    """Within a domain every answer token weighs the same: the domain's KL is its total KL over
    its total answer tokens, so a long answer counts for its length and its well-predicted tail
    does not dilute the tokens that are hard. The domains then weigh by their shares of the
    samples."""
    totals: dict[str, list[float]] = {}
    for domain, s in sums:
        t = totals.setdefault(domain, [0.0, 0.0, 0.0])
        t[0] += s.kl
        t[1] += s.predictions
        t[2] += 1
    n = sum(t[2] for t in totals.values())
    return Score(kl=sum(t[2] / n * t[0] / max(t[1], 1) for t in totals.values()))


def answer_budget(sample: Sample) -> int:
    return config.DOMAIN_MAX_TOKENS.get(sample.domain, config.MAX_TOKENS)


def model_len(sample: Sample, family: str) -> int:
    """Prompt and answer together: MAX_MODEL_LEN, or the family's long length for a sample of
    one of its long strata."""
    if listed(config.LONG_STRATA.get(family, {}), sample.domain, sample.language):
        return config.LONG_MODEL_LEN[family]
    return config.MAX_MODEL_LEN


def longest(family: str) -> int:
    """The longest request the family's servers take."""
    return config.LONG_MODEL_LEN[family] if config.LONG_STRATA.get(family) else config.MAX_MODEL_LEN


def booked_answer(sample: Sample, family: str) -> int:
    """The answer tokens a teacher request books in its server's cache."""
    expected = config.EXPECTED_ANSWER_TOKENS.get(family, {}).get(sample.domain)
    if expected is None:
        return answer_budget(sample)
    return min(answer_budget(sample), math.ceil(expected * config.BOOKED_MARGIN))


def generate(
    teacher: servers.Groups,
    prompt: list[int],
    seed: int,
    label: str,
    budget: int,
    booked: int,
    limit: int = config.MAX_MODEL_LEN,
    prefetch: bool = False,
) -> tuple[list[int], str]:
    """The teacher's answer to `prompt`, at most `budget` tokens and `limit` with the prompt, and
    the states file it wrote; `booked` answer tokens are booked in the server's cache."""
    room = limit - len(prompt)
    if room < 1:
        raise ValueError(f"{label}: a {len(prompt)}-token prompt leaves no room")
    answer, path = teacher.complete(
        prompt, min(budget, room), seed, book=len(prompt) + min(booked, room), prefetch=prefetch
    )
    return answer, servers.hold(path)


class Prefetch:
    """The teacher's answers to the samples of an eval that has not started, in the duel's order,
    each generated once a teacher server has nothing of the running eval left to generate.
    `result` is the `prefetched` of that eval's duel: the answers as futures, the duel waits for
    each as it needs it."""

    def __init__(self, teacher_dir: Path, samples: Sequence[Sample], family: str) -> None:
        layers = servers.final_layers(teacher_dir)
        # the running one
        self.teacher = servers.serve({"teacher": teacher_dir}, layers, longest(family))["teacher"]
        self.tokenizer, self.samples, self.family = load_tokenizer(teacher_dir), samples, family
        self.state_bytes = state_bytes_per_token(teacher_dir)
        self.pool = ThreadPoolExecutor(config.WORKERS)
        ahead = sorted(range(len(samples)), key=lambda i: _order(samples[i]))
        self.futures = {i: self.pool.submit(self._one, i) for i in ahead}

    def _one(self, i: int) -> tuple[list[int], str]:
        sample = self.samples[i]
        prompt = _render(self.tokenizer, sample.messages, sample.tools)
        remote = isinstance(self.teacher, servers.RemoteGroup)
        size = state_bytes(prompt, sample, self.state_bytes, self.family, answer_only=remote)
        # held until the file is written; from then on /dev/shm's usage counts it
        with ROOM.reserve(size):
            return generate(
                self.teacher,
                prompt,
                i,
                sample.id,
                answer_budget(sample),
                booked_answer(sample, self.family),
                model_len(sample, self.family),
                prefetch=True,
            )

    def result(self) -> Prefetched:
        self.pool.shutdown(wait=False)
        return dict(self.futures)


def load_tokenizer(model_dir: Path) -> Any:
    from transformers import AutoTokenizer  # the GPU box's, like torch

    compat = model_dir / "tokenizer-compat"
    return AutoTokenizer.from_pretrained(compat if compat.is_dir() else model_dir)


def _render(
    tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
) -> list[int]:
    """Prompt token ids with the teacher's chat template and its default thinking mode."""
    text = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(text, add_special_tokens=False)


def fits(tokenizer: Any, family: str = "") -> Callable[[Sample], bool]:
    """Whether a sample's rendered prompt leaves its domain's whole answer budget in the family's
    length for it, for the draw. A byte-level token covers at least one UTF-8 byte, so a prompt
    that short in bytes fits without rendering."""
    frame = len(_render(tokenizer, [{"role": "user", "content": ""}]))

    def check(sample: Sample) -> bool:
        limit = model_len(sample, family) - answer_budget(sample)
        size = sum(len(_text(m).encode()) for m in sample.messages)
        if size > limit * config.MAX_BYTES_PER_TOKEN:
            return False
        # tool schemas and tool calls render outside the contents, so an agent sample is rendered
        plain = not sample.tools and not any(m.get("tool_calls") for m in sample.messages)
        return (plain and size + frame * len(sample.messages) <= limit) or (
            len(_render(tokenizer, sample.messages, sample.tools)) <= limit
        )

    return check


def _text(message: dict[str, Any]) -> str:
    """The message's content; an assistant turn that only calls tools may have none."""
    return message.get("content") or ""


def _eos(model_dir: Path, tokenizer: Any) -> set[int]:
    generation = model_dir / "generation_config.json"
    if not generation.exists():
        return {tokenizer.eos_token_id}
    eos = json.loads(generation.read_text())["eos_token_id"]
    return set(eos if isinstance(eos, list) else [eos])


def _size(sample: Sample) -> int:
    return sum(len(_text(m)) for m in sample.messages)


def _order(sample: Sample) -> tuple[int, int]:
    return (-answer_budget(sample), -_size(sample))


def _report(stop: threading.Event, total: int, budget: Budget | None = None) -> None:
    """Every TIMING_REPORT_S until `stop`: the running eval's per-stage timings, and the time its
    budget projects."""
    while not stop.wait(config.TIMING_REPORT_S):
        try:
            projected = budget.projected(time.monotonic()) if budget else None
            log.info(
                "eval timing, {} of {} samples done{}: {}",
                timing.stages.done(),
                total,
                f", {projected / 60:.0f} min projected" if projected is not None else "",
                timing.stages.line(),
            )
        except Exception:
            log.exception("eval timing report failed")


def state_bytes(
    prompt: list[int], sample: Sample, per_token: int, family: str, *, answer_only: bool = False
) -> int:
    """The size of a states file for `prompt` at its domain's full answer budget; every row of the
    request, or from the last prompt row only (llama-states, and a remote teacher)."""
    rows = min(len(prompt) + answer_budget(sample), model_len(sample, family))
    if answer_only:
        rows -= len(prompt) - 1
    return rows * per_token


def state_bytes_per_token(model_dir: Path) -> int:
    """The size of one token's row in a states file: LAYERS hidden states in bf16."""
    cfg = json.loads((model_dir / "config.json").read_text())
    return cfg.get("text_config", cfg)["hidden_size"] * 2


class _Room:
    """/dev/shm space promised to the state files of requests in flight. A request starts only
    when what is already written plus every promise, its own included, fits under SHM_SHARE: the
    files are written only when a request ends, so the usage alone lets too many start and the
    servers' writes then fail with ENOSPC. A promise is kept until its files are discarded, so a
    written file counts twice for a while: the room errs on the safe side."""

    def __init__(self) -> None:
        self.cond, self.promised = threading.Condition(), 0

    @contextlib.contextmanager
    def reserve(self, nbytes: int, wait: bool = True) -> Generator[None]:
        with self.cond:
            # with nothing promised no request of ours is in flight to free room by waiting
            while wait and self.promised and not self._fits(nbytes):
                self.cond.wait(5)
            self.promised += nbytes
        try:
            yield
        finally:
            with self.cond:
                self.promised -= nbytes
                self.cond.notify_all()

    def _fits(self, nbytes: int) -> bool:
        shm = shutil.disk_usage("/dev/shm")
        return shm.used + self.promised + nbytes <= config.SHM_SHARE * shm.total


ROOM = _Room()  # one for the running duel and the next eval's prefetch both
