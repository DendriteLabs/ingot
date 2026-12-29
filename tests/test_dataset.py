"""The eval draw is deterministic, equal per domain and broad across available languages."""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path

import pytest

from common.config import chain_spec
from eval_service import config, dataset, run
from eval_service.dataset import Dataset, Mix, Sample, _cut, draw, load


def write(path: Path, n: int) -> None:
    messages = [{"role": "user", "content": "text"}]
    lines = [json.dumps({"id": f"s{i:03d}", "messages": messages}) for i in range(n)]
    path.write_text("\n".join(lines) + "\n")


def test_same_seed_same_samples_different_seed_different(tmp_path: Path):
    write(tmp_path / "eval.jsonl", 100)
    data = load(tmp_path / "eval.jsonl")
    a, b = data.draw("0xabc", Mix(every=8)), data.draw("0xabc", Mix(every=8))
    assert (
        a == b and len(a) == 8 and [sample.id for sample in a] == sorted(sample.id for sample in a)
    )
    assert data.draw("0xdef", Mix(every=8)) != a
    assert len(data.draw("0xabc", Mix(every=1000))) == 100, "never more than the dataset holds"


def test_dataset_hash_tracks_the_file(tmp_path: Path):
    write(tmp_path / "a.jsonl", 3)
    write(tmp_path / "b.jsonl", 4)
    assert load(tmp_path / "a.jsonl").sha256 != load(tmp_path / "b.jsonl").sha256
    assert load(tmp_path / "a.jsonl").sha256 == load(tmp_path / "a.jsonl").sha256


def test_prompts_with_unicode_line_separators_load_whole(tmp_path: Path):
    texts = ["a b", "c\u0085d", "e\x0cf", "g h"]
    lines = [
        json.dumps(
            {"id": f"s{i}", "messages": [{"role": "user", "content": text}]},
            ensure_ascii=False,
        )
        for i, text in enumerate(texts)
    ]
    (tmp_path / "eval.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded = load(tmp_path / "eval.jsonl").samples
    assert [sample.messages[0]["content"] for sample in loaded] == texts


def corpus(domains: int, languages: int, rows: int) -> list[Sample]:
    return [
        Sample(
            id=f"d{domain}/l{language}/s{i}",
            messages=[{"role": "user", "content": f"prompt {i}"}],
            domain=f"d{domain}",
            language=f"l{language}",
        )
        for domain in range(domains)
        for language in range(languages)
        for i in range(rows)
    ]


def test_draws_the_same_count_per_domain_and_language():
    chosen = draw(corpus(domains=3, languages=4, rows=100), "0xabc", Mix(every=60))
    assert collections.Counter(sample.domain for sample in chosen) == {
        "d0": 60,
        "d1": 60,
        "d2": 60,
    }
    per_language = collections.Counter((sample.domain, sample.language) for sample in chosen)
    assert set(per_language.values()) == {15}


def test_seed_randomizes_languages_when_there_are_more_than_the_quota():
    samples = corpus(domains=1, languages=100, rows=2)
    a, b = draw(samples, "0xabc", Mix(every=60)), draw(samples, "0xdef", Mix(every=60))
    languages_a = {sample.language for sample in a}
    languages_b = {sample.language for sample in b}
    assert len(languages_a) == len(languages_b) == 60
    assert languages_a != languages_b


def test_small_languages_are_exhausted_and_their_slots_redistributed():
    samples = [Sample(f"small/{i}", [], domain="d", language="small") for i in range(2)] + [
        Sample(f"big/{i}", [], domain="d", language="big") for i in range(100)
    ]
    chosen = draw(samples, "seed", Mix(every=10))
    assert collections.Counter(sample.language for sample in chosen) == {"small": 2, "big": 8}


def test_prompts_the_filter_rejects_are_passed_over():
    samples = corpus(domains=2, languages=2, rows=100)
    long = {sample.id for sample in samples if int(sample.id.rsplit("s", 1)[1]) % 3 == 0}
    chosen = draw(samples, "0xabc", Mix(every=20), fits=lambda sample: sample.id not in long)
    assert collections.Counter(sample.domain for sample in chosen) == {"d0": 20, "d1": 20}
    assert not long & {sample.id for sample in chosen}
    mix = Mix(every=20)
    assert draw(samples, "0xabc", mix, fits=lambda _sample: True) == draw(samples, "0xabc", mix)


def test_draw_does_not_depend_on_input_order():
    samples = corpus(domains=3, languages=5, rows=20)
    shuffled = samples[:]
    random.Random(1).shuffle(shuffled)
    assert draw(samples, "0xabc", Mix(every=40)) == draw(shuffled, "0xabc", Mix(every=40))


def test_parquet_shards_are_sampled_and_mapped_to_chat_prompts(tmp_path: Path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rows = [
        {
            "dataset": "source",
            "split": "train",
            "entry_name": f"task-{i}",
            "domain": domain,
            "language": language,
            "user_prompt": f"prompt {i}",
        }
        for i, (domain, language) in enumerate(
            [("code", "en"), ("code", "pl"), ("math", "en"), ("math", "pl")] * 5
        )
    ]
    first, second = tmp_path / "chungus-0.parquet", tmp_path / "chungus-1.parquet"
    pq.write_table(pa.Table.from_pylist(rows[:10]), first)
    pq.write_table(pa.Table.from_pylist(rows[10:]), second)
    data = Dataset([], "hash", (first, second), len(rows))

    chosen = data.draw("block-hash", Mix(every=4))
    reversed_shards = Dataset([], "hash", (second, first), len(rows))

    assert collections.Counter(sample.domain for sample in chosen) == {"code": 4, "math": 4}
    assert reversed_shards.draw("block-hash", Mix(every=4)) == chosen
    assert all(sample.source == "source" for sample in chosen)
    assert all(sample.messages[0]["role"] == "user" for sample in chosen)
    assert all(sample.messages[0]["content"].startswith("prompt ") for sample in chosen)

    fits = lambda sample: "task-1" not in sample.id  # noqa: E731
    filtered = data.draw("block-hash", Mix(every=4), fits)
    assert collections.Counter(sample.domain for sample in filtered) == {"code": 4, "math": 4}
    assert all("task-1" not in sample.id for sample in filtered), "rejected rows are replaced"


def test_agent_rows_draw_their_own_count_as_conversations(tmp_path: Path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    call = {"type": "function", "function": {"name": "bash", "arguments": {"command": "ls"}}}
    turn = {
        "messages": [
            {"role": "user", "content": "fix the bug"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": "src tests"},
            {"role": "assistant", "content": "done"},
        ],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}],
    }
    rows = [
        {
            "dataset": "source",
            "split": "train",
            "entry_name": f"task-{i}",
            "domain": domain,
            "language": "en",
            "user_prompt": f"prompt {i}",
            "conversation": json.dumps(turn) if domain == "swe" else None,
        }
        for i, domain in enumerate(["swe", "math"] * 10)
    ]
    path = tmp_path / "chungus-0.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)

    chosen = Dataset([], "hash", (path,), len(rows)).draw("block-hash", Mix({"swe": 6}, every=2))

    assert collections.Counter(sample.domain for sample in chosen) == {"swe": 6, "math": 2}
    swe = [sample for sample in chosen if sample.domain == "swe"]
    assert all(s.tools == turn["tools"] for s in swe)
    assert {len(s.messages) for s in swe} == {1, 3}, "cut before either assistant turn"
    assert all(s.messages == turn["messages"][: len(s.messages)] for s in swe)
    math = [sample for sample in chosen if sample.domain == "math"]
    assert all(s.tools is None and s.messages[0]["content"].startswith("prompt ") for s in math)


def short(sample: Sample) -> bool:
    return len(sample.messages) <= 9


def test_trajectories_are_cut_before_a_seeded_turn_that_fits():
    turns = [
        m
        for i in range(10)
        for m in ({"role": "assistant", "content": f"a{i}"}, {"role": "tool", "content": f"o{i}"})
    ]
    trajectory = Sample("t", [{"role": "user", "content": "task"}, *turns])
    cuts = {seed: _cut(trajectory, seed, short) for seed in map(str, range(40))}
    assert all(c is not None and c.messages[-1]["role"] != "assistant" for c in cuts.values())
    assert {len(c.messages) for c in cuts.values() if c} == {1, 3, 5, 7, 9}, (
        "every fitting turn, the first included, no other"
    )
    assert _cut(trajectory, "7", short) == cuts["7"]
    prompt = Sample("p", [{"role": "user", "content": "q"}])
    assert _cut(prompt, "7", short) == prompt and _cut(prompt, "7", lambda s: False) is None


def test_long_agent_runs_are_cut_later(monkeypatch):
    monkeypatch.setattr(config, "LATE_CUT", {"swe": config.ALL, "terminal": frozenset({"fix"})})
    turns = [
        m
        for i in range(30)
        for m in ({"role": "assistant", "content": f"a{i}"}, {"role": "tool", "content": f"o{i}"})
    ]
    messages = [{"role": "user", "content": "task"}, *turns]
    uniform = Sample("t", messages, domain="terminal", language="help")
    late = Sample("t", messages, domain="swe", language="go")
    by_stratum = Sample("t", messages, domain="terminal", language="fix")
    fits = lambda s: len(s.messages) <= 41  # noqa: E731

    def depth(sample: Sample, seed: str) -> int:
        cut = _cut(sample, seed, fits)
        assert cut is not None
        return len(cut.messages)

    seeds = [str(i) for i in range(300)]
    mean = {
        kind: sum(depth(s, seed) for seed in seeds) / 300
        for kind, s in (("uniform", uniform), ("late", late), ("by stratum", by_stratum))
    }
    assert mean["late"] > mean["uniform"] + 5 and mean["by stratum"] == mean["late"]
    assert all(depth(late, seed) <= 41 for seed in seeds)


def test_weighted_shares_follow_the_weights_and_give_back_what_a_stratum_lacks():
    from eval_service.dataset import _shares

    sizes = {"rollout": 628, "long": 574, "science": 981, "help": 4661}
    weights = {"rollout": 35, "long": 25, "science": 25, "help": 15}
    counts = _shares(sizes, 330, "seed", weights)
    assert sum(counts.values()) == 330
    assert abs(counts["rollout"] - 115.5) <= 1 and abs(counts["help"] - 49.5) <= 1
    assert abs(counts["long"] - 82.5) <= 1 and abs(counts["science"] - 82.5) <= 1
    short = _shares({"rollout": 10, "long": 574, "help": 4661}, 330, "seed", weights)
    assert short["rollout"] == 10 and sum(short.values()) == 330
    assert short["long"] > short["help"]
    assert _shares({"a": 5, "b": 5}, 4, "seed", None) == {"a": 2, "b": 2}
    assert sum(_shares({"x": 3, "y": 2}, 330, "seed", {"x": 1, "y": 1}).values()) == 5


def chat(*roles: str) -> list[dict]:
    return [{"role": role, "content": f"{role} {i}"} for i, role in enumerate(roles)]


def cut_lengths(sample: Sample, seeds: list[str], fits=None) -> set[int]:
    cuts = [_cut(sample, seed, fits) for seed in seeds]
    return {len(cut.messages) for cut in cuts if cut is not None}


def test_a_recorded_answer_is_never_in_the_prompt_and_a_final_request_is_answered():
    seeds = [str(i) for i in range(40)]
    single = Sample("single", chat("system", "user", "assistant"))
    assert cut_lengths(single, seeds) == {2}

    ends_on_user = Sample("final", chat("user", "assistant", "user", "assistant", "user"))
    assert all(_cut(ends_on_user, seed, None) == ends_on_user for seed in seeds)
    short = lambda s: len(s.messages) <= 3  # noqa: E731
    assert cut_lengths(ends_on_user, seeds, short) == {1, 3}, (
        "a whole conversation that does not fit is cut before an assistant turn that does"
    )
    # an agent run's last user turn may be the harness's: the run is cut like any other
    run_ = Sample("run", chat("user", "assistant", "tool", "user"), domain="swe", language="go")
    assert cut_lengths(run_, seeds) == {1}


def test_tool_call_arguments_are_objects_however_the_corpus_stores_them(tmp_path: Path):
    def row(name: str, arguments: object) -> dict:
        call = {"type": "function", "function": {"name": "bash", "arguments": arguments}}
        messages = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "content": "ok"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "content": "ok"},
            {"role": "user", "content": "and now?"},
        ]
        return {"id": name, "messages": messages, "domain": "function_calling"}

    rows = [row("text", '{"command": "ls"}'), row("object", {"command": "ls"}), row("none", None)]
    (tmp_path / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    samples = {s.id: s for s in load(tmp_path / "eval.jsonl").samples}
    arguments = {
        name: [m["tool_calls"][0]["function"]["arguments"] for m in s.messages[1::2][:2]]
        for name, s in samples.items()
    }
    assert arguments == {
        "text": [{"command": "ls"}] * 2,
        "object": [{"command": "ls"}] * 2,
        "none": [{}] * 2,
    }


class Words:
    """A tokenizer whose tokens are words; a tool call renders as its arguments' items, as the
    teachers' templates read them."""

    def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt, current_date):
        words = []
        for m in messages:
            words += (m["content"] or "").split()
            for call in m.get("tool_calls") or ():
                words += [f"{k}={v}" for k, v in call["function"]["arguments"].items()]
        return " ".join(words)

    def encode(self, text, add_special_tokens):
        return text.split()


def v8_rows() -> list[dict]:
    """A small corpus in the v8 layout: `line` tags, text arguments, null contents."""
    call = {"type": "function", "function": {"name": "f", "arguments": '{"x": 1, "y": "two"}'}}
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    single = [
        {"role": "user", "content": "call f"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
    ]
    session = [*single, {"role": "tool", "content": "1"}, {"role": "assistant", "content": "done"}]
    rows = []

    def add(domain: str, stratum: str, n: int, messages=None, line=None, words: int = 3) -> None:
        for i in range(n):
            rows.append({
                "dataset": "source",
                "split": "chungus",
                "entry_name": f"{domain}-{stratum}-{line}-{i}",
                "domain": domain,
                "language": stratum,
                "user_prompt": " ".join(["word"] * words),
                "conversation": json.dumps({"messages": messages, "tools": tools})
                if messages
                else None,
                "line": line,
            })  # fmt: skip

    add("function_calling", "single", 30, single)
    add("function_calling", "multi_turn", 30, session)
    add("function_calling", "multi_turn", 30, session, line="9b")
    add("function_calling", "multi_turn", 30, session, line="27B")
    add("instruction_following", "c1", 30, chat("user", "assistant", "user"))
    add("competitive_coding", "cpp", 30)
    add("long_context", "doc_qa", 30)
    add("long_context", "many_shot", 30, words=40)
    add("swe", "go", 90, session)
    add("swe", "php", 10, session)
    add("legacy", "en", 30)
    return rows


MIX = {
    "big": Mix(
        {"function_calling": 20, "instruction_following": 4, "competitive_coding": 0,
         "long_context": 10, "swe": 20, "math": 5},
        {"function_calling": {"multi_turn": 60, "single": 40}, "swe": config.BY_ROWS},
        line="27b",
    ),
    "small": Mix(
        {"function_calling": 20, "competitive_coding": 6, "long_context": 10}, line="9b"
    ),
}  # fmt: skip


def test_a_v8_corpus_is_drawn_by_each_line_s_mix(tmp_path: Path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    monkeypatch.setattr(config, "LINE", {"big": "27b", "small": "9b"})
    monkeypatch.setattr(config, "MAX_MODEL_LEN", 20)
    monkeypatch.setattr(config, "MAX_TOKENS", 4)
    monkeypatch.setattr(config, "DOMAIN_MAX_TOKENS", {})
    monkeypatch.setattr(config, "LONG_MODEL_LEN", {"big": 60})
    monkeypatch.setattr(config, "LONG_STRATA", {"big": {"long_context": frozenset({"many_shot"})}})
    rows = v8_rows()
    tagged, untagged = tmp_path / "chungus-0.parquet", tmp_path / "chungus-extra.parquet"
    pq.write_table(pa.Table.from_pylist(rows), tagged)
    # a file without the `line` column, as the extra source's: everyone's rows
    extra = [{k: v for k, v in r.items() if k != "line"} | {"dataset": "extra"} for r in rows[:30]]
    pq.write_table(pa.Table.from_pylist(extra), untagged)
    files = (tagged, untagged)
    data = Dataset([], "hash", files, len(rows), dataset.load_index(files))

    drawn = {
        family: data.draw("block-hash", MIX[family], run.fits(Words(), family)) for family in MIX
    }
    big, small = drawn["big"], drawn["small"]

    counts = collections.Counter(s.domain for s in big)
    assert counts == {
        "function_calling": 20,
        "instruction_following": 4,
        "long_context": 10,
        "swe": 20,
    }, "its counts; none of a domain at 0, of one the corpus lacks, or of one the mix does not name"
    assert collections.Counter(s.domain for s in small) == {
        "function_calling": 20,
        "competitive_coding": 6,
        "long_context": 10,
    }
    strata = collections.Counter((s.domain, s.language) for s in big)
    assert strata["function_calling", "multi_turn"] == 12, "the weights"
    assert strata["swe", "go"] == 18 and strata["swe", "php"] == 2, "by row count"
    assert strata["long_context", "many_shot"] == 5, "a long stratum's prompts fit its line only"
    assert all(s.language == "doc_qa" for s in small if s.domain == "long_context"), (
        "and its share goes to the strata that fit the other line"
    )

    assert any("-27B-" in s.id for s in big) and not any("-9b-" in s.id for s in big)
    assert any("-9b-" in s.id for s in small) and not any("-27B-" in s.id for s in small)
    assert any(s.source == "extra" for s in big) and any(s.source == "extra" for s in small)

    for s in big:
        assert s.messages[-1]["role"] != "assistant", "the answer is the teacher's to give"
        for m in s.messages:
            for call in m.get("tool_calls") or ():
                assert call["function"]["arguments"] == {"x": 1, "y": "two"}
    calls = [s for s in big if s.language == "single"]
    assert calls and all(len(s.messages) == 1 for s in calls), "a single call is cut before it"
    final = [s for s in big if s.domain == "instruction_following"]
    assert all(len(s.messages) == 3 for s in final), "the final request is the one answered"
    assert {len(s.messages) for s in big if s.language == "multi_turn"} == {1, 3}
    run._order(max(big, key=lambda s: len(s.messages)))  # sized with null contents
    # the line with a long stratum is served at the long length, the other as before
    assert (run.longest("big"), run.longest("small")) == (60, 20)
    many = next(s for s in big if s.language == "many_shot")
    assert (run.model_len(many, "big"), run.model_len(many, "small")) == (60, 20)


def test_fetch_reads_the_split_s_files_only(tmp_path: Path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import dataclasses

    import pyarrow.parquet as pq

    (tmp_path / "data").mkdir()
    rows = [r for r in v8_rows() if r["domain"] == "competitive_coding"]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data" / "chungus-00000.parquet")
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data" / "download_only-00000.parquet")
    monkeypatch.setattr(dataset.models, "snapshot", lambda *_, **__: tmp_path)
    spec = dataclasses.replace(
        chain_spec(), dataset_repo="org/corpus", dataset_split="chungus", dataset_extra_repo=""
    )
    data = dataset.fetch(spec, tmp_path / "unused.jsonl")
    assert [f.name for f in data.parquet_files] == ["chungus-00000.parquet"]
    assert data.row_count == len(rows) == len(data.draw("seed", Mix(every=1000)))
    assert data.mix("qwen35_9b") == dataset.mix("qwen35_9b")


def test_the_configured_mixes_are_whole():
    assert set(config.DOMAIN_SHARES) == set(config.DRAW_SIZE) == set(config.LINE)
    for family, shares in config.DOMAIN_SHARES.items():
        mix = dataset.mix(family)
        assert sum(shares.values()) == 100
        assert sum(mix.quotas.values()) == config.DRAW_SIZE[family]
        assert all(
            size * 100 == shares[d] * config.DRAW_SIZE[family] for d, size in mix.quotas.items()
        )
        assert set(shares) <= set(config.DOMAIN_MAX_TOKENS), "every domain's answer cap is stated"
        assert set(mix.weights) <= set(shares)
        named = any(config.LONG_STRATA.get(family, {}).values())
        length = config.LONG_MODEL_LEN[family] if named else config.MAX_MODEL_LEN
        assert run.longest(family) == length, "the long length only where a long stratum is named"
    assert dataset.mix("qwen38_27b").quotas["competitive_coding"] == 0
    assert {family for family, _ in chain_spec().open_pairs} <= set(config.DOMAIN_SHARES)


def test_a_family_like_another_is_drawn_sized_and_served_like_it():
    from eval_service import servers

    assert config.LIKE["affine_35b"] == "qwen4_35b" and config.LIKE["muse_30b"] == "qwen38_27b"
    for family, like in config.LIKE.items():
        assert dataset.mix(family) == dataset.mix(like)
        assert run.longest(family) == run.longest(like)
        assert servers.llama_per_gpu(family) == servers.llama_per_gpu(like)
        for table in (
            config.LLAMA_PROCESS_BYTES,
            config.EXPECTED_ANSWER_TOKENS,
            config.LONG_STRATA,
        ):
            assert table.get(family) == table.get(like)
    assert servers._kv_cache_flags(Path("/hf/models--meta-models--Muse-Glimmer-1.5-30B/x")) == [
        "--kv-cache-memory",
        str(22 * config.GIB),
    ]


def test_weight_tables_name_strata_or_globs_and_split_the_rest():
    from eval_service.dataset import _weights

    rows = {"bio_mc4": 10, "chem_mc4": 10, "open": 10, "mc10": 10}
    assert _weights({"*_mc4": 60, config.REST: 40}, rows) == {
        "bio_mc4": 30, "chem_mc4": 30, "open": 20, "mc10": 20
    }  # fmt: skip
    assert _weights({"open": 10, "mc10": 30}, rows) == {
        "bio_mc4": 20, "chem_mc4": 20, "open": 10, "mc10": 30
    }, "a stratum no key matches weighs the mean"  # fmt: skip
    assert _weights({"workflow": 10, "product": 7.5}, rows) is None, "no stratum named: even"
    assert _weights(config.BY_ROWS, {"go": 90, "php": 10}) == {"go": 90, "php": 10}
    assert _weights(None, rows) is None


def test_a_tool_added_later_is_hidden_from_earlier_cuts() -> None:
    tool = lambda name: {"type": "function", "function": {"name": name, "parameters": {}}}  # noqa: E731
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "the function is missing"},
        {"role": "user", "content": "it is back"},
        {"role": "assistant", "content": "b"},
    ]
    sample = dataset.Sample(
        id="s", messages=messages, tools=[tool("keep"), tool("late")], tools_from={"late": 2}
    )
    seen = {}
    for n in range(40):
        cut = dataset._cut(sample, f"seed{n}", None)
        assert cut is not None and cut.tools is not None and cut.tools_from is None
        seen[len(cut.messages)] = [t["function"]["name"] for t in cut.tools]
    assert seen == {0 + 1: ["keep"], 3: ["keep", "late"]}


def test_an_anonymous_tool_message_is_named_after_the_call_it_answers():
    call = lambda name, **more: {"type": "function", "function": {"name": name}, **more}  # noqa: E731
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [call("ls"), call("cat")]},
        {"role": "tool", "content": "a"},
        {"role": "tool", "content": "b"},
        {"role": "assistant", "content": "", "tool_calls": [call("ls", id="c1"), call("rm")]},
        {"role": "tool", "content": "c", "tool_call_id": "c1"},
        {"role": "tool", "content": "d"},
        {"role": "tool", "content": "more results than calls"},
    ]
    named = run._named(messages)
    assert [m.get("name") for m in named] == [None, None, "ls", "cat", None, None, "rm", None]
    assert [{k: v for k, v in m.items() if k != "name"} for m in named] == messages
    assert "name" not in messages[2], "the sample's own messages are left as they are"
