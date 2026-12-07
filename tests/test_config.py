"""chain.toml: the quants, the open one, and what each format's submission may hold."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from common.config import REPO_ROOT, chain_spec

RAW = (REPO_ROOT / "chain.toml").read_text()


def load(tmp_path: Path, change) -> None:
    raw = tomllib.loads(RAW)
    change(raw)
    path = tmp_path / "chain.toml"
    path.write_text(_dumps(raw))
    chain_spec.__wrapped__(path)


def _dumps(raw: dict, prefix: str = "") -> str:
    """Just enough TOML for chain.toml: tables of strings, ints and string lists."""
    scalars = {k: v for k, v in raw.items() if not isinstance(v, dict)}
    out = f"[{prefix}]\n" if prefix and scalars else ""
    for key, value in scalars.items():
        if isinstance(value, list):
            out += f"{key} = [{', '.join(repr_(v) for v in value)}]\n"
        else:
            out += f"{key} = {repr_(value)}\n"
    for key, value in raw.items():
        if isinstance(value, dict):
            out += _dumps(value, f"{prefix}.{key}" if prefix else key)
    return out


def repr_(value: object) -> str:
    return f'"{value}"' if isinstance(value, str) else str(value)


def test_the_real_chain_toml_opens_q2():
    spec = chain_spec()
    assert spec.open_pairs == (("qwen38_27b", "q2"), ("qwen35_9b", "q2"), ("qwen4_35b", "q2"))
    big, small, q4 = spec.open_quants
    assert big == spec.pair("qwen38_27b", "q2") and small == spec.pair("qwen35_9b", "q2")
    assert q4 == spec.pair("qwen4_35b", "q2")
    assert big.format == "gguf" and big.weight_limit == 7_206_168_928
    assert (small.format, small.weight_limit, small.upload_limit) == (
        "gguf",
        2_416_851_840,
        2_700_000_000,
    )
    assert (q4.format, q4.weight_limit, q4.upload_limit, q4.genesis_file) == (
        "gguf",
        18_062_764_608,
        20_100_000_000,
        "Ingot-genesis-35B-Q2.gguf",
    )
    assert q4.upstream is None and q4.publish_files == ("LICENSE",)
    assert (big.kl_margin, small.kl_margin, q4.kl_margin) == (0.015, 0.03, 0.06)
    shares = [p.emission_share for p in (big, small, q4)]
    assert shares == [0.3333333333] * 3 and sum(shares) <= 1
    assert [(p.slots, p.slot_share) for p in (big, small, q4)] == [(1, 0.3333333333)] * 3
    assert spec.teacher("qwen38_27b").repo == "Qwen/Qwen3.8-27B"
    assert spec.teacher("qwen35_9b").uri == (
        "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    )
    assert spec.teacher("qwen4_35b").uri == (
        "Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb"
    )
    assert spec.king_name("qwen35_9b", "q2") == "9B-Q2"
    assert spec.king_name("qwen4_35b", "q2") == "35B-Q2"
    fp8 = spec.pair("qwen38_27b", "fp8")
    assert (fp8.format, fp8.weight_limit, fp8.genesis_file) == ("safetensors", None, None)
    assert spec.closed("qwen38_27b", "fp8") and not spec.closed("qwen38_27b", "q2")
    assert spec.upload_limit("qwen38_27b", "fp8") == 35_000_000_000
    assert (spec.king_name("qwen38_27b", "fp8"), spec.king_name("qwen38_27b", "q2")) == (
        "27B-FP8",
        "27B-Q2",
    )


def test_an_unlisted_pair_raises():
    with pytest.raises(ValueError, match="qwen38_27b.gptq is not an allowed pair"):
        chain_spec().pair("qwen38_27b", "gptq")


def test_a_copy_of_the_real_chain_toml_loads(tmp_path: Path):
    load(tmp_path, lambda raw: None)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(king_name="27B-FP8"), "unique"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].pop("genesis_file"), "genesis_file"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(vision_repo="org/repo"), "repo@revision"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(format="exl2"), "format"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(upload_limit=0), "upload_limit"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(king_name="27B/Q2"), "king_name"),
        (lambda r: r["competition"].update(open=["qwen38_27b.q3"]), "does not list"),
        (lambda r: r["competition"].update(open=[]), "lists no pair"),
        (lambda r: r["competition"].update(open=["qwen38_27b.fp8"]), "needs a kl_margin"),
        (lambda r: r["teachers"].pop("qwen35_9b"), "without \\[teachers.qwen35_9b\\]"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(kl_margin=1.5), "kl_margin"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(emission_share=0.6), "exceeds 1"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(slots=0), "slots"),
    ],
)
def test_a_bad_quant_entry_raises(tmp_path: Path, change, error: str):
    with pytest.raises(ValueError, match=error):
        load(tmp_path, change)


def test_allows_file_per_format():
    spec = chain_spec()
    assert spec.allows_file("model.gguf", "gguf")
    for bad in ("a/model.gguf", "config.json", "model.safetensors"):
        assert not spec.allows_file(bad, "gguf")
    assert spec.allows_file("config.json", "safetensors")
    assert not spec.allows_file("model.gguf", "safetensors")
