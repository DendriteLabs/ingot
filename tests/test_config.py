"""chain.toml: the quants, the open one, and what each format's submission may hold."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from common.config import REPO_ROOT, ChainSpec, Teacher, chain_spec

RAW = (REPO_ROOT / "chain.toml").read_text()


def load(tmp_path: Path, change) -> ChainSpec:
    raw = tomllib.loads(RAW)
    change(raw)
    path = tmp_path / "chain.toml"
    path.write_text(_dumps(raw))
    return chain_spec.__wrapped__(path)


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


def test_the_real_chain_toml_opens_muse_and_the_affine_35b():
    spec = chain_spec()
    assert spec.open_pairs == (("muse_30b", "11gb"), ("affine_35b", "10gb"))
    muse, affine = spec.open_quants
    small, q4 = spec.pair("affine_9b", "6gb"), spec.pair("qwen4_35b", "q2")
    big, old = spec.pair("qwen38_27b", "q2"), spec.pair("qwen35_9b", "q2")
    assert (affine.succeeds, muse.succeeds) == (("affine_9b", "6gb"), ("qwen4_35b", "q2"))
    assert all(spec.closed(q.family, q.name) and q.succeeds is None for q in (small, q4, big, old))
    assert [(p.slots, p.slot_share) for p in (muse, affine)] == [(1, 0.5)] * 2
    assert spec.paid_share("affine_9b", "6gb") == spec.paid_share("qwen4_35b", "q2") == 0.5
    limits = [(p.memory_limit, p.upload_limit, p.kl_margin) for p in (muse, affine, small, q4)]
    assert limits == [
        (10_800_000_000, 10_900_000_000, 0.02),
        (9_800_000_000, 21_500_000_000, 0.04),
        (4_050_000_000, 4_150_000_000, 0.03),
        (9_800_000_000, 21_500_000_000, 0.06),
    ]
    assert (old.memory_limit, old.upload_limit) == (2_410_000_000, 2_700_000_000)
    assert muse.genesis_file == "Ingot-genesis-Muse-30B-11GB.gguf" and muse.disk_tensors == ()
    same = ("genesis_repo", "genesis_revision", "genesis_file", "disk_tensors", "king_packing")
    same += ("publish_files", "vision_repo", "vision_files", "upstream", "dedup", "format")
    assert all(getattr(affine, k) == getattr(q4, k) for k in same), "the 35B's genesis and rules"
    assert affine.disk_tensors == ("per_layer_token_embd.weight",)
    assert affine.genesis_file == "Ingot-genesis-35B-10GB.gguf"
    assert small.genesis_file == "Ingot-genesis-Affine-9B-4GB.gguf" and small.king_packing is None
    for family, size in (("affine_9b", "9B"), ("affine_35b", "35B")):
        assert spec.teacher(family) == Teacher(
            f"dendriteholdings/Affine-{size}-head", "main", "schedule.json"
        )
    assert spec.teacher("muse_30b").repo == "meta-models/Muse-Glimmer-1.5-30B"
    assert spec.teacher("muse_30b").schedule is None
    assert big.format == "gguf" and big.memory_limit == 7_200_000_000
    assert big.weight_limit is None and big.disk_tensors == ()
    assert (big.kl_margin, small.kl_margin) == (0.015, 0.03)
    assert spec.teacher("qwen38_27b").repo == "Qwen/Qwen3.8-27B"
    assert spec.teacher("qwen35_9b").uri == (
        "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    )
    assert spec.teacher("qwen4_35b").uri == (
        "Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb"
    )
    names = {"qwen35_9b.q2": "9B-Q2", "qwen4_35b.q2": "35B", "affine_9b.6gb": "Affine-9B"}
    names |= {"affine_35b.10gb": "Affine-35B", "muse_30b.11gb": "Muse-30B"}
    assert all(spec.king_name(*pair.split(".")) == name for pair, name in names.items())
    fp8 = spec.pair("qwen38_27b", "fp8")
    assert (fp8.format, fp8.weight_limit, fp8.genesis_file) == ("safetensors", None, None)
    assert spec.closed("qwen38_27b", "fp8")
    assert spec.upload_limit("qwen38_27b", "fp8") == 35_000_000_000
    assert (spec.king_name("qwen38_27b", "fp8"), spec.king_name("qwen38_27b", "q2")) == (
        "27B-FP8",
        "27B",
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
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(succeeds="muse_30b.11gb"), "closed pair"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(succeeds="qwen38_27b.q9"), "not list"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(weight_limit=1), "memory_limit"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(disk_tensors="x"), "disk_tensors"),
        (lambda r: r["competition"].update(open=[]), "lists no pair"),
        (lambda r: r["competition"].update(open=["qwen38_27b.fp8"]), "needs a kl_margin"),
        (lambda r: r["teachers"].pop("muse_30b"), "without \\[teachers.muse_30b\\]"),
        (lambda r: r["quants"]["qwen38_27b"]["q2"].update(kl_margin=1.5), "kl_margin"),
        (lambda r: r["quants"]["muse_30b"]["11gb"].update(emission_share=0.6), "exceeds 1"),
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


def test_a_pair_may_succeed_a_closed_one_and_a_teacher_may_have_a_schedule(tmp_path: Path):
    def change(raw):
        raw["quants"]["muse_30b"]["11gb"].update(succeeds="qwen38_27b.fp8")
        raw["teachers"]["qwen38_27b"].update(schedule="schedule.json")

    spec = load(tmp_path, change)
    muse = spec.pair("muse_30b", "11gb")
    assert muse.succeeds == ("qwen38_27b", "fp8")
    assert spec.paid_share("qwen38_27b", "fp8") == muse.slot_share
    assert spec.paid_share("qwen4_35b", "q2") == spec.pair("qwen4_35b", "q2").slot_share
    assert spec.teacher("qwen38_27b").schedule == "schedule.json"
    assert spec.teacher("qwen35_9b").schedule is None
