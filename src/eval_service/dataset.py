"""Load evaluation prompts and draw the same domain-balanced sample on every validator."""

from __future__ import annotations

import bisect
import fnmatch
import functools
import hashlib
import heapq
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from loguru import logger as log

from common import models
from common.config import ChainSpec
from eval_service import config

_PARQUET_COLUMNS = (
    "dataset",
    "split",
    "entry_name",
    "domain",
    "language",
    "user_prompt",
)
_ID_COLUMNS = ("dataset", "split", "entry_name", "domain", "language")
Fits = Callable[["Sample"], bool]
# candidates kept per stratum, as a multiple of the draw, for the ones `fits` passes over
OVERDRAW = 4
# a stratum's weights by key, or config.BY_ROWS
Weights = Mapping[str, float] | str


@dataclass(frozen=True)
class Sample:
    id: str
    messages: list[dict[str, Any]]
    domain: str = ""
    source: str = ""
    language: str = ""  # the row's stratum within its domain: a language, a kind of task
    tools: list[dict[str, Any]] | None = None  # an agent conversation's tool schemas
    # tool name -> index of the first message that may see it: a tool the conversation adds later
    tools_from: dict[str, int] | None = None


@dataclass(frozen=True)
class Mix:
    """What a draw takes: samples per domain, the domains' stratum weights (config.STRATUM_WEIGHTS)
    and the `line` whose rows it may take beside everyone's."""

    quotas: Mapping[str, int] = field(default_factory=dict)
    weights: Mapping[str, Weights] = field(default_factory=dict)
    line: str = ""
    every: int = 0  # of a domain `quotas` does not name

    def quota(self, domain: str) -> int:
        return self.quotas.get(domain, self.every)


def mix(family: str) -> Mix:
    """The family's mix: its shares (config.DOMAIN_SHARES) of its draw size."""
    size = config.DRAW_SIZE[family]
    quotas = {d: round(size * share / 100) for d, share in config.DOMAIN_SHARES[family].items()}
    return Mix(quotas, config.STRATUM_WEIGHTS.get(family, {}), config.LINE.get(family, ""))


def listed(table: Mapping[str, Collection[str] | str], domain: str, stratum: str) -> bool:
    """Whether a table of strata per domain (config.LATE_CUT, LONG_STRATA) names this one."""
    strata = table.get(domain, ())
    return strata == config.ALL or stratum in strata


@dataclass(frozen=True)
class _Candidate:
    """A sample the draw may take, read from the corpus only once it is looked at."""

    id: str
    load: Callable[[], Sample]


@dataclass(frozen=True)
class ParquetIndex:
    # (domain, stratum) -> each row's id, serial, source and line
    rows: dict[tuple[str, str], tuple[list[str], list[int], list[str], list[str]]]
    starts: list[int]  # the serial of each file's first row
    texts: list[Any]  # each file's user_prompt and conversation columns, a pyarrow Table

    def chat(self, serial: int) -> dict[str, Any]:
        """The row's Sample messages, and tools: its conversation where it has one."""
        f = bisect.bisect_right(self.starts, serial) - 1
        row = self.texts[f].slice(serial - self.starts[f], 1).to_pylist()[0]
        if row.get("conversation"):
            chat = json.loads(row["conversation"])
            _object_arguments(chat["messages"])
            return chat
        return {"messages": [{"role": "user", "content": row["user_prompt"]}]}


@dataclass(frozen=True)
class Dataset:
    samples: list[Sample]
    sha256: str
    parquet_files: tuple[Path, ...] = ()
    parquet_rows: int = 0
    index: ParquetIndex | None = None

    @property
    def row_count(self) -> int:
        return self.parquet_rows or len(self.samples)

    def mix(self, family: str) -> Mix:
        """The family's mix of the corpus; the development JSONL has other domains and gives
        SAMPLES_PER_DOMAIN of each."""
        return mix(family) if self.parquet_files else Mix(every=config.SAMPLES_PER_DOMAIN)

    def draw(self, seed: str, mix: Mix, fits: Fits | None = None) -> list[Sample]:
        if self.index:
            return _draw_index(self.index, seed, mix, fits)
        if self.parquet_files:
            return _draw_parquet(self.parquet_files, seed, mix, fits)
        return draw(self.samples, seed, mix, fits)


def load(path: Path) -> Dataset:
    """Load local JSONL used for development and smoke tests."""
    raw = path.read_bytes()
    # split on "\n" only: str.splitlines() also breaks at Unicode separators left in prompts
    rows = [json.loads(line) for line in raw.decode().split("\n") if line.strip()]
    samples = [
        Sample(
            id=row["id"],
            messages=_object_arguments(row["messages"]),
            domain=row.get("domain", ""),
            source=row.get("source", ""),
            language=row.get("language", ""),
            tools=row.get("tools"),
        )
        for row in rows
    ]
    if not samples:
        raise ValueError(f"no samples in {path}")
    return Dataset(samples=samples, sha256=hashlib.sha256(raw).hexdigest())


def fetch(spec: ChainSpec, local: Path) -> Dataset:
    """Download the configured Parquet split, plus the extra source's rows built here, or load
    local JSONL when no repo is configured."""
    if not spec.dataset_repo:
        return load(local)
    pattern = f"data/{spec.dataset_split}-*.parquet"
    root = models.snapshot(
        spec.dataset_repo,
        spec.dataset_revision,
        repo_type="dataset",
        allow_patterns=pattern,
    )
    files = tuple(sorted(root.glob(pattern)))
    if not files:
        raise ValueError(f"{spec.dataset_repo}@{spec.dataset_revision} has no {pattern}")
    identity = f"{spec.dataset_repo}@{root.name}:{spec.dataset_split}"
    if spec.dataset_extra_repo:
        extra, extra_identity = _extra(spec)
        files += (extra,)
        identity += f"+{extra_identity}"
    rows = _parquet_row_count(files)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    return Dataset(
        samples=[], sha256=digest, parquet_files=files, parquet_rows=rows, index=load_index(files)
    )


def _extra(spec: ChainSpec) -> tuple[Path, str]:
    """The extra source (chain.toml [dataset.extra]: runs that may be used but not redistributed)
    as one Parquet file of corpus rows, built once per revision in the HF cache, and its
    repo@revision for the dataset's identity."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from common.agent_traces import COLUMNS, FORMAT, terminal_bench_science
    from common.config import settings

    root = models.snapshot(
        spec.dataset_extra_repo,
        spec.dataset_extra_revision,
        repo_type="dataset",
        allow_patterns=[f"trajectories/models/{m}/*/*.jsonl.gz" for m in spec.dataset_extra_models],
    )
    out = (
        settings().eval_work_dir
        / "corpus-extra"
        / root.name
        / f"{spec.dataset_split}-extra-f{FORMAT}.parquet"
    )
    if not out.exists():
        rows = list(terminal_bench_science(root, spec.dataset_extra_models))
        out.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([(c, pa.large_string()) for c in COLUMNS])
        partial = out.with_suffix(".tmp")
        pq.write_table(
            pa.Table.from_pylist(rows, schema), partial, compression="zstd", row_group_size=500
        )
        partial.replace(out)  # a crash mid-write must not leave a file that passes the exists check
    return out, f"{spec.dataset_extra_repo}@{root.name}#f{FORMAT}"


def draw(samples: Sequence[Sample], seed: str, mix: Mix, fits: Fits | None = None) -> list[Sample]:
    """Draw each domain's count and spread it over its strata."""
    tree: dict[str, dict[str, list[Sample]]] = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        tree[sample.domain][sample.language].append(sample)
    return _choose(tree, seed, mix, fits)


def _draw_parquet(
    files: tuple[Path, ...], seed: str, mix: Mix, fits: Fits | None = None
) -> list[Sample]:
    return _draw_index(load_index(files), seed, mix, fits)


def load_index(files: tuple[Path, ...]) -> ParquetIndex:
    """Reads the id columns and the prompts and conversations of every file into a ParquetIndex."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    rows: dict[tuple[str, str], tuple[list[str], list[int], list[str], list[str]]] = defaultdict(
        lambda: ([], [], [], [])
    )
    starts = []
    texts = []
    serial = 0
    for path in files:
        parquet = pq.ParquetFile(path)
        names = parquet.schema_arrow.names
        missing = set(_PARQUET_COLUMNS) - set(names)
        if missing:
            raise ValueError(f"{path} is missing Parquet columns: {sorted(missing)}")
        starts.append(serial)
        # an agent row's conversation: JSON {"messages", "tools"}, a whole trajectory the draw cuts
        texts.append([c for c in ("user_prompt", "conversation") if c in names])
        # `line`: the one family that draws the row; files without the column are everyone's
        tagged = "line" in names
        columns = [*_ID_COLUMNS, "line"] if tagged else _ID_COLUMNS
        for batch in parquet.iter_batches(columns=columns, batch_size=16_384):
            # one string type for the join: shards hold string or large_string
            parts = [
                batch[c].cast(pa.large_string())
                for c in ("dataset", "split", "entry_name", "language")
            ]
            if any(part.null_count for part in parts):
                raise ValueError(f"{path} has a row without dataset, split, entry_name or language")
            sep = pa.scalar("/", pa.large_string())
            ids = pc.binary_join_element_wise(*parts, sep).to_pylist()  # ty: ignore[unresolved-attribute]
            lines = batch["line"].to_pylist() if tagged else [None] * len(ids)
            for sample_id, source, domain, language, line in zip(
                ids,
                batch["dataset"].to_pylist(),
                batch["domain"].to_pylist(),
                batch["language"].to_pylist(),
                lines,
                strict=True,
            ):
                key_ids, key_serials, key_sources, key_lines = rows[domain, language]
                key_ids.append(sample_id)
                key_serials.append(serial)
                key_sources.append(source)
                key_lines.append((line or "").strip().lower())
                serial += 1
    # the prompt columns: tens of GB, read in parallel (pyarrow lets the threads run)
    with ThreadPoolExecutor(config.DRAW_THREADS) as pool:
        tables = list(pool.map(lambda p, c: pq.read_table(p, columns=c), files, texts))
    return ParquetIndex(dict(rows), starts, tables)


def _draw_index(index: ParquetIndex, seed: str, mix: Mix, fits: Fits | None) -> list[Sample]:
    # Keeping the lowest seeded hashes makes the result independent of shard and row order.
    # Each key's rows are ranked in file order, as reading the files ranked them.
    by_domain: dict[str, dict[str, list[_Candidate]]] = defaultdict(dict)
    rows: dict[str, dict[str, int]] = defaultdict(dict)
    others = frozenset(config.LINE.values()) - {mix.line}
    for (domain, language), (ids, serials, sources, lines) in index.rows.items():
        strata = by_domain[domain]  # named even when not drawn: _choose reports it
        keep = mix.quota(domain) * (OVERDRAW if fits else 1)
        if not keep:
            continue
        reservoir: list[tuple[int, str, int, str]] = []
        count = 0
        for sample_id, serial, source, line in zip(ids, serials, sources, lines, strict=True):
            if line in others:
                continue
            count += 1
            rank = _rank(seed, sample_id)
            if len(reservoir) < keep:
                heapq.heappush(reservoir, (-rank, sample_id, serial, source))
            elif rank < -reservoir[0][0]:
                heapq.heapreplace(reservoir, (-rank, sample_id, serial, source))
        if not count:
            continue
        rows[domain][language] = count
        strata[language] = [
            _Candidate(
                sample_id,
                functools.partial(_from_index, index, sample_id, serial, domain, source, language),
            )
            for _, sample_id, serial, source in reservoir
        ]
    return _choose(by_domain, seed, mix, fits, rows)


def _from_index(
    index: ParquetIndex, sample_id: str, serial: int, domain: str, source: str, language: str
) -> Sample:
    return Sample(
        id=sample_id, domain=domain, source=source, language=language, **index.chat(serial)
    )


def _choose(
    tree: Mapping[str, Mapping[str, list[_Candidate]]] | Mapping[str, Mapping[str, list[Sample]]],
    seed: str,
    mix: Mix,
    fits: Fits | None,
    rows: Mapping[str, Mapping[str, int]] | None = None,
) -> list[Sample]:
    """Each domain's count of the mix, spread over its strata evenly or by the mix's weights
    (`rows`: the strata's sizes, where they are more than the candidates given), each stratum's
    samples in seeded rank order and cut (_cut); what `fits` rejects is passed over, within
    OVERDRAW times the draw. A domain the mix gives nothing is not drawn.

    Candidates are read and cut in rank order only as far as a stratum's share needs. A stratum
    not yet run out counts as all its candidates fitting; one that runs out short of its share
    counts as what it has, and the shares are split again. The shares come out as if every
    candidate had been cut: a stratum's cap only matters where its share would exceed it."""
    chosen: list[Sample] = []
    # fits renders the long candidates through the tokenizer, which lets other threads run
    pool = ThreadPoolExecutor(config.DRAW_THREADS)
    for domain, strata in tree.items():
        quota = mix.quota(domain)
        if not quota:
            if domain not in mix.quotas:
                log.warning("domain {} is not in the mix: none of it is drawn", domain)
            continue
        keep = quota * OVERDRAW
        ordered = {
            stratum: sorted(items, key=lambda c: (_rank(seed, c.id), c.id))[:keep]
            for stratum, items in strata.items()
        }
        held = rows.get(domain, {}) if rows is not None else {s: len(c) for s, c in strata.items()}
        weights = _weights(mix.weights.get(domain), held)
        fitting: dict[str, list[Sample]] = {stratum: [] for stratum in ordered}
        tried = dict.fromkeys(ordered, 0)
        while True:
            sizes = {
                stratum: len(fitting[stratum]) if tried[stratum] == len(items) else len(items)
                for stratum, items in ordered.items()
            }
            counts = _shares(sizes, quota, f"{seed}/{domain}", weights)
            while batches := {
                stratum: ordered[stratum][tried[stratum] : tried[stratum] + missing]
                for stratum, count in counts.items()
                if (missing := count - len(fitting[stratum])) > 0
                and tried[stratum] < len(ordered[stratum])
            }:
                for stratum, batch in batches.items():
                    tried[stratum] += len(batch)
                cuts = {
                    stratum: pool.map(lambda c: _take(c, seed, fits), batch)
                    for stratum, batch in batches.items()
                }
                for stratum, done in cuts.items():
                    fitting[stratum] += [sample for sample in done if sample is not None]
            if all(len(fitting[stratum]) >= count for stratum, count in counts.items()):
                break
        for stratum, count in counts.items():
            chosen.extend(fitting[stratum][:count])
        if (drawn := sum(counts.values())) < quota:
            log.warning("domain {}: {} of {} samples drawn", domain, drawn, quota)
    pool.shutdown()
    if absent := [d for d, quota in mix.quotas.items() if quota and d not in tree]:
        log.warning("the corpus has no rows of {}", ", ".join(absent))
    return sorted(chosen, key=lambda sample: sample.id)


def _take(item: _Candidate | Sample, seed: str, fits: Fits | None) -> Sample | None:
    """The candidate read and cut; a row that cannot be read as a conversation is passed over."""
    try:
        sample = item.load() if isinstance(item, _Candidate) else item
    except (ValueError, KeyError, TypeError) as exc:
        log.warning("sample {} passed over: {}", item.id, exc)
        return None
    return _cut(sample, seed, fits)


def _object_arguments(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages with every tool call's arguments as an object, which the chat templates
    render; a corpus may store them as JSON text."""
    for message in messages:
        for call in message.get("tool_calls") or ():
            function = call.get("function", call)
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments) if arguments.strip() else {}
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise ValueError("tool-call arguments that are not a JSON object")
            function["arguments"] = arguments
    return messages


def _cut(sample: Sample, seed: str, fits: Fits | None) -> Sample | None:
    """The prompt a sample is answered from. A conversation without an assistant turn, or one
    that ends on a user turn, is answered as it is. Any other is cut before a seeded random
    assistant turn, the first included, uniform over those whose prompt fits: a recorded answer
    is never part of the prompt it answers. A whole conversation that does not fit is cut the
    same way. A run of a LATE_CUT stratum is always cut, at the later of two picks: its last
    user turn may be the harness's, not a request."""
    messages = sample.messages
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    late = listed(config.LATE_CUT, sample.domain, sample.language)
    whole = not turns or (messages[-1]["role"] == "user" and not late)
    if whole:
        kept = _visible(sample, len(messages))
        if fits is None or fits(kept):
            return kept
    rng = random.Random(f"{seed}/{sample.id}")
    while turns:
        # the prompt only grows turn by turn, so a turn that does not fit rules out every later
        # one; picking again among the earlier ones keeps the pick uniform over the ones that fit
        turn = max(rng.choice(turns), rng.choice(turns)) if late else rng.choice(turns)
        cut = _visible(replace(sample, messages=messages[:turn]), turn)
        if fits is None or fits(cut):
            return cut
        turns = turns[: turns.index(turn)]
    return None


def _visible(sample: Sample, end: int) -> Sample:
    """The sample with the tools its first `end` messages may see: one that `tools_from` adds at
    a later message is left out of the prompt."""
    if not sample.tools_from or not sample.tools:
        return replace(sample, tools_from=None) if sample.tools_from else sample
    later = {name for name, start in sample.tools_from.items() if start >= end}
    tools = [t for t in sample.tools if (t.get("function") or t).get("name") not in later]
    return replace(sample, tools=tools, tools_from=None)


def _weights(table: Weights | None, rows: Mapping[str, int]) -> dict[str, float] | None:
    """Each stratum's weight from its domain's table (config.STRATUM_WEIGHTS); None, an even
    split, without a table or when it matches none of the strata."""
    if not table:
        return None
    if isinstance(table, str):  # config.BY_ROWS
        return {stratum: float(n) for stratum, n in rows.items()}
    globs = [key for key in table if key != config.REST]
    keys = {
        stratum: next(
            (key for key in globs if fnmatch.fnmatchcase(stratum, key)),
            config.REST if config.REST in table else None,
        )
        for stratum in rows
    }
    members = Counter(keys.values())
    weight = {s: table[key] / members[key] for s, key in keys.items() if key is not None}
    if not any(key in globs for key in keys.values()):
        return None
    mean = sum(weight.values()) / len(weight)
    return {stratum: weight.get(stratum, mean) for stratum in rows}


def _shares(
    sizes: dict[str, int], n: int, seed: str, weights: Mapping[str, float] | None
) -> dict[str, int]:
    """Split n over the strata by weight; a stratum that runs out gives its share to the others."""
    if not weights:
        return _equal_shares(sizes, n, seed)
    mean = sum(weights.values()) / len(weights)
    weight = {name: float(weights.get(name, mean)) for name in sizes}
    counts = dict.fromkeys(sizes, 0)
    left = min(n, sum(sizes.values()))
    while left:
        open_ = [name for name in sizes if counts[name] < sizes[name] and weight[name] > 0]
        if not open_:
            break
        total = sum(weight[name] for name in open_)
        ideal = {name: left * weight[name] / total for name in open_}
        given = 0
        for name in open_:
            take = min(int(ideal[name]), sizes[name] - counts[name])
            counts[name] += take
            given += take
        # under one whole sample each: the largest fractions get the rest
        if not given:
            order = sorted(open_, key=lambda name: (-ideal[name], _rank(seed, name)))
            for name in order[:left]:
                counts[name] += 1
                given += 1
        left -= given
    return counts


def _equal_shares(sizes: dict[str, int], n: int, seed: str) -> dict[str, int]:
    """Split n evenly, using the seed for remainders and redistributing exhausted strata."""
    counts = dict.fromkeys(sizes, 0)
    order = sorted(
        (name for name, size in sizes.items() if size), key=lambda name: _rank(seed, name)
    )
    left = min(n, sum(sizes.values()))
    while left:
        for name in order:
            if left and counts[name] < sizes[name]:
                counts[name] += 1
                left -= 1
    return counts


def _parquet_row_count(files: tuple[Path, ...]) -> int:
    import pyarrow.parquet as pq

    return sum(pq.ParquetFile(path).metadata.num_rows for path in files)


def _rank(seed: str, name: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}\x00{name}".encode()).digest(), "big")
