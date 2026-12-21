"""A gguf submission has genesis's metadata, tensor names and shapes. A quant with a weight
limit keeps genesis's storage types (`run`); one with a memory limit lets the miner choose
them within the bytes (`run_free`)."""

from __future__ import annotations

import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from common.gguf import read_header
from common.gguf.reader import STRING, U32
from common.gguf.types import BF16, F16, F32, PQ2_0, PT3_0, Q8_0, STOCK
from model_validation import gguf_checks
from tests.test_gguf import _kv, write_gguf


@pytest.fixture
def genesis(tmp_path, monkeypatch):
    (tmp_path / "genesis").mkdir()
    g = write_gguf(tmp_path / "genesis" / "g.gguf")
    pin = gguf_checks.pinned(read_header(g))
    monkeypatch.setattr(gguf_checks, "genesis", lambda family, quant: pin)
    return pin


def submission(tmp_path: Path, **kw) -> Path:
    (tmp_path / "m").mkdir(exist_ok=True)
    write_gguf(tmp_path / "m" / "model.gguf", **kw)
    return tmp_path / "m"


def run(model_dir: Path, spec, limit: int | None = None) -> str | None:
    pair = replace(spec.pair("qwen38_27b", "q2"), memory_limit=None, weight_limit=limit)
    return gguf_checks.validate_gguf(model_dir, pair, "qwen38_27b")


def run_free(model_dir: Path, spec, limit: int = 1 << 20, disk: tuple[str, ...] = ()) -> str | None:
    pair = replace(
        spec.pair("qwen38_27b", "q2"), weight_limit=None, memory_limit=limit, disk_tensors=disk
    )
    return gguf_checks.validate_gguf(model_dir, pair, "qwen38_27b")


def test_genesis_itself_passes(tmp_path, genesis, spec):
    assert run(submission(tmp_path), spec) is None


@pytest.mark.parametrize(
    ("kv", "reason"),
    [
        ([_kv("general.alignment", U32, 32), _kv("general.name", STRING, "mine")], "differs"),
        ([_kv("general.alignment", U32, 32)], "missing"),
        (
            [
                _kv("general.alignment", U32, 32),
                _kv("general.name", STRING, "tiny"),
                _kv("x.extra", U32, 1),
            ],
            "does not have",
        ),
    ],
)
def test_metadata_is_genesis(tmp_path, genesis, spec, kv, reason):
    assert reason in str(run(submission(tmp_path, kv=kv), spec))


def test_over_the_size_of_genesis(tmp_path, genesis, spec):
    model = submission(tmp_path)
    size = (model / "model.gguf").stat().st_size
    assert "genesis has" in str(run(model, spec, limit=size - 1))
    assert run(model, spec, limit=size) is None


def test_tensors(genesis):
    want = {"a.weight": [F32, [4, 2]], "b.weight": [PQ2_0, [128, 2]]}
    check = gguf_checks.check_tensors
    assert check(want, want) is None
    assert "keeps it F32" in str(check({**want, "a.weight": [BF16, [4, 2]]}, want))
    assert "shape" in str(check({**want, "b.weight": [PQ2_0, [256, 1]]}, want))
    assert "missing" in str(check({"a.weight": want["a.weight"]}, want))
    assert "does not have" in str(check({**want, "c.weight": [F32, [1]]}, want))
    wider = check({**want, "b.weight": [Q8_0, [128, 2]]}, want)
    assert wider == "b.weight: stored as Q8_0, genesis keeps it PQ2_0"
    assert "keeps it PQ2_0" in str(check({**want, "b.weight": [PT3_0, [128, 2]]}, want))
    table = {"t.weight": [PT3_0, [128, 4]]}
    assert check(table, table) is None
    lower = check({"t.weight": [PQ2_0, [128, 4]]}, table)
    assert lower == "t.weight: stored as PQ2_0, genesis keeps it PT3_0"
    higher = check({"t.weight": [Q8_0, [128, 4]]}, table)
    assert higher == "t.weight: stored as Q8_0, genesis keeps it PT3_0"


@pytest.mark.parametrize(
    ("scale", "reason"),
    [
        (2000.0, None),
        (3000.0, "t.weight: a weight of 11006.8 in size, at most 10000"),
        (float("inf"), "t.weight: a scale is NaN or infinite"),
    ],
)
def test_pt3_0_scales_are_bounded_by_its_largest_code(tmp_path, scale, reason):
    block = np.float16(scale).tobytes() + bytes(48)
    path = write_gguf(
        tmp_path / "t.gguf",
        tensors=[("t.weight", PT3_0, (128, 1), 0)],
        data=block + b"\0" * (-len(block) % 32),
    )
    assert gguf_checks.check_values(path, read_header(path)) == reason


BIG = "a weight of {} in size, at most 10000"


def _patch(model: Path, tensor: str, at: int, raw: bytes) -> None:
    path = model / "model.gguf"
    g = read_header(path)
    data = bytearray(path.read_bytes())
    start = g.data_start + g.tensors[tensor].offset + at
    data[start : start + len(raw)] = raw
    path.write_bytes(bytes(data))


@pytest.mark.parametrize(
    ("tensor", "at", "raw", "reason"),
    [
        ("a.weight", 4, struct.pack("<f", float("nan")), "a.weight: a value is NaN or infinite"),
        ("a.weight", 0, struct.pack("<f", float("inf")), "a.weight: a value is NaN or infinite"),
        ("b.weight", 34, struct.pack("<e", float("inf")), "b.weight: a scale is NaN or infinite"),
        ("b.weight", 0, struct.pack("<e", 20000.0), "b.weight: " + BIG.format(20000)),
        ("a.weight", 4, struct.pack("<f", -1e5), "a.weight: " + BIG.format(100000)),
    ],
)
def test_values_are_finite_and_scales_bounded(tmp_path, genesis, spec, tensor, at, raw, reason):
    model = submission(tmp_path)
    _patch(model, tensor, at, raw)
    assert run(model, spec) == reason


CODE_3 = "b.weight: a weight uses code 3 (+2); q2 weights are -1, 0 or +1"


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        # one byte holds 4 codes, weight k at bits 2k: 0b10 is +1, 0b11 (+2) only in the top field
        (bytes([0b10_10_10_10]), None),
        (bytes([0b11_00_00_00]), CODE_3),
        (bytes([0b00_00_00_11]), CODE_3),
    ],
)
def test_q2_stays_ternary(tmp_path, genesis, spec, raw, reason):
    model = submission(tmp_path)
    _patch(model, "b.weight", 34 + 2 + 31, raw)  # the last code byte of the second block
    assert run(model, spec) == reason


def test_large_values_within_the_cap_pass(tmp_path, genesis, spec):
    model = submission(tmp_path)
    _patch(model, "b.weight", 0, struct.pack("<e", 9000.0))
    _patch(model, "a.weight", 0, struct.pack("<f", -9999.0))
    assert run(model, spec) is None


def test_the_file_itself_may_be_given(tmp_path, genesis, spec):
    model = submission(tmp_path)
    pair = replace(spec.pair("qwen38_27b", "q2"), memory_limit=1 << 20)
    assert gguf_checks.validate_gguf(model / "model.gguf", pair, "qwen38_27b") is None


# --- a quant with a memory limit: the miner chooses the storage types

Q4_K, Q2_K = 12, 10
# genesis's two tensors with b.weight ([256, 2] here, a row of whole Q*_K blocks) in another type
WIDE = ("a.weight", F32, (4, 2), 0)


def _typed(tmp_path: Path, ggml_type: int, block: bytes, *, kv=None) -> Path:
    """A submission whose b.weight is two rows of one block each of `ggml_type`."""
    (tmp_path / "m").mkdir(exist_ok=True)
    kind = STOCK.get(ggml_type) or gguf_checks.TYPES[ggml_type]
    blocks = 2 * 256 // kind.block_elems
    assert len(block) == kind.block_bytes
    body = b"\x11" * 32 + block * blocks
    write_gguf(
        tmp_path / "m" / "model.gguf",
        kv=kv,
        tensors=[WIDE, ("b.weight", ggml_type, (256, 2), 32)],
        data=body + b"\0" * (-len(body) % 32),
    )
    return tmp_path / "m"


@pytest.fixture
def genesis256(tmp_path, monkeypatch):
    (tmp_path / "genesis").mkdir()
    g = write_gguf(
        tmp_path / "genesis" / "g.gguf",
        tensors=[WIDE, ("b.weight", PQ2_0, (256, 2), 32)],
        data=b"\x11" * 32 + b"\x11" * 136 + b"\0" * 24,
    )
    pin = gguf_checks.pinned(read_header(g))
    monkeypatch.setattr(gguf_checks, "genesis", lambda family, quant: pin)
    return pin


def _q4_k(d: float = 0.01) -> bytes:
    return np.float16(d).tobytes() + np.float16(0.0).tobytes() + b"\x01" * 12 + b"\x55" * 128


def test_a_quantized_tensor_takes_any_type_the_runtime_multiplies(tmp_path, genesis256, spec):
    assert run_free(_typed(tmp_path, Q4_K, _q4_k()), spec) is None
    assert run_free(_typed(tmp_path, Q8_0, np.float16(0.01).tobytes() + b"\x01" * 32), spec) is None
    assert run_free(_typed(tmp_path, F16, np.float16(0.5).tobytes()), spec) is None
    # the same file where every tensor keeps genesis's type
    kept = run(_typed(tmp_path, Q4_K, _q4_k()), spec)
    assert kept == "b.weight: stored as Q4_K, genesis keeps it PQ2_0"


def test_what_the_runtime_does_not_multiply_is_no_choice(tmp_path, genesis256, spec):
    model = _typed(tmp_path, PT3_0, np.float16(0.01).tobytes() + bytes(48))
    assert run_free(model, spec) == "b.weight: stored as PT3_0, which the runtime does not multiply"


def test_a_wide_tensor_and_a_disk_tensor_keep_their_type(tmp_path, genesis, spec):
    check = gguf_checks.check_tensors
    want = {"a.weight": [F32, [4, 2]], "b.weight": [PQ2_0, [128, 2]]}
    narrower = {**want, "a.weight": [BF16, [4, 2]]}
    assert check(narrower, want, True) == "a.weight: stored as BF16, genesis keeps it F32"
    other = {**want, "b.weight": [Q8_0, [128, 2]]}
    assert check(other, want, True) is None
    assert "keeps it PQ2_0" in str(check(other, want, True, ("b.weight",)))


def test_the_memory_limit_counts_tensor_bytes_without_the_disk_tensors(tmp_path, genesis, spec):
    model = submission(tmp_path)  # a.weight 32 bytes, b.weight 68
    assert gguf_checks.memory_bytes(read_header(model / "model.gguf")) == 100
    assert run_free(model, spec, limit=100) is None
    over = run_free(model, spec, limit=99)
    assert over == "the weights take 100 bytes in memory, the limit is 99"
    assert run_free(model, spec, limit=32, disk=("b.weight",)) is None


def test_the_fourth_code_is_the_miners_under_a_memory_limit(tmp_path, genesis, spec):
    model = submission(tmp_path)
    _patch(model, "b.weight", 34 + 2 + 31, bytes([0b11_00_00_00]))
    assert run_free(model, spec) is None
    # and a scale is bounded by +2, the largest it now decodes to
    _patch(model, "b.weight", 0, struct.pack("<e", 6000.0))
    assert run_free(model, spec) == "b.weight: " + BIG.format(12000)


def test_the_file_type_label_is_free_under_a_memory_limit(tmp_path, genesis, spec, monkeypatch):
    kv = [_kv("general.alignment", U32, 32), _kv("general.name", STRING, "tiny")]
    pin = gguf_checks.pinned(
        read_header(write_gguf(tmp_path / "g2.gguf", kv=[*kv, _kv("general.file_type", U32, 141)]))
    )
    monkeypatch.setattr(gguf_checks, "genesis", lambda family, quant: pin)
    kv2 = _kv("general.file_type", U32, 15)
    model = submission(tmp_path, kv=[*kv, kv2])
    assert run_free(model, spec) is None
    assert "differs from genesis: general.file_type" in str(run(model, spec))
    named = submission(tmp_path, kv=[kv[0], _kv("general.name", STRING, "mine"), kv2])
    assert run_free(named, spec) == "metadata differs from genesis: general.name"


def test_a_llama_block_type_is_checked_by_its_scales(tmp_path, genesis256, spec):
    assert run_free(_typed(tmp_path, Q4_K, _q4_k(0.01)), spec) is None
    nan = run_free(_typed(tmp_path, Q4_K, _q4_k(float("inf"))), spec)
    assert nan == "b.weight: a scale is NaN or infinite"
    big = run_free(_typed(tmp_path, Q4_K, _q4_k(30000.0)), spec)
    assert big is not None and big.startswith("b.weight: a weight of ") and "at most 10000" in big


def test_every_llama_block_type_decodes_at_its_size():
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

    from common.gguf.dequant import stock

    for ggml_type, kind in STOCK.items():
        assert GGML_QUANT_SIZES[GGMLQuantizationType(ggml_type)] == (
            kind.block_elems,
            kind.block_bytes,
        )
        assert GGMLQuantizationType(ggml_type).name == kind.name
        out = stock(np.zeros(3 * kind.block_bytes, np.uint8), ggml_type)
        assert out.shape == (3 * kind.block_elems,) and out.dtype == np.float32


def test_the_rotation_may_be_left_out_whole_under_a_memory_limit():
    check = gguf_checks.check_metadata
    want = {
        "general.name": [8, "g"],
        "general.file_type": [4, 141],
        "prism.hadamard.block_size": [4, 1024],
        "prism.hadamard.version": [4, 1],
    }
    plain = {k: v for k, v in want.items() if not k.startswith("prism.")}
    free = gguf_checks.FREE_KEYS
    assert check(want, want, free) is None and check(plain, want, free) is None
    assert check(plain, want) == (
        "metadata keys missing: prism.hadamard.block_size, prism.hadamard.version"
    )
    half = {**plain, "prism.hadamard.version": [4, 1]}
    assert check(half, want, free) == "metadata keys missing: prism.hadamard.block_size"
    other = {**want, "prism.hadamard.block_size": [4, 512]}
    assert check(other, want, free) == "metadata differs from genesis: prism.hadamard.block_size"


def test_conform_writes_any_gguf_under_genesis_header(tmp_path, spec, monkeypatch):
    conform_gguf = _conform_tool()
    base = [_kv("general.alignment", U32, 32), _kv("general.name", STRING, "tiny")]
    rot = _kv("prism.hadamard.version", U32, 1)
    tensors: list[tuple[str, int, tuple[int, ...], int]] = [WIDE, ("b.weight", PQ2_0, (256, 2), 32)]
    data = b"\x11" * 32 + b"\x11" * 136 + b"\0" * 24
    g = write_gguf(
        tmp_path / "g.gguf",
        kv=[*base, _kv("general.file_type", U32, 141), rot],
        tensors=tensors,
        data=data,
    )
    pin = gguf_checks.pinned(read_header(g))
    monkeypatch.setattr(gguf_checks, "genesis", lambda family, quant: pin)
    # a miner's file: its own name and extra key, another tensor order, a.weight in BF16,
    # b.weight in Q4_K, one tensor genesis lacks
    bf16 = (np.full(8, 0.5, np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
    body = _q4_k() * 2 + bf16 + b"\x11" * 4
    mine = write_gguf(
        tmp_path / "mine.gguf",
        kv=[
            _kv("general.alignment", U32, 32),
            _kv("general.name", STRING, "mine"),
            _kv("general.file_type", U32, 15),
            _kv("quantize.imatrix.file", STRING, "x.dat"),
        ],
        tensors=[
            ("b.weight", Q4_K, (256, 2), 0),
            ("a.weight", BF16, (4, 2), 288),
            ("z.extra", F32, (1,), 320),
        ],
        data=body + b"\0" * (-len(body) % 32),
    )
    (tmp_path / "s").mkdir()
    notes = conform_gguf.conform(mine, g, tmp_path / "s" / "sub.gguf")
    assert [n.split(":")[0] for n in notes] == [
        "dropped 1 tensors genesis does not have",
        "genesis is stored rotated and your file has no rotation keys",
        "cast 1 unquantized tensors to genesis's type",
    ]
    assert run_free(tmp_path / "s", spec) is None
    out = read_header(tmp_path / "s" / "sub.gguf")
    assert out.kv["general.file_type"].value == 15 and out.kv["general.name"].value == "tiny"
    assert [(t.name, t.ggml_type) for t in out.tensors.values()] == [
        ("a.weight", F32),
        ("b.weight", Q4_K),
    ]
    from common.gguf.dequant import tensor

    np.testing.assert_array_equal(tensor(tmp_path / "s" / "sub.gguf", out, "a.weight"), 0.5)
    np.testing.assert_array_equal(
        tensor(tmp_path / "s" / "sub.gguf", out, "b.weight"),
        tensor(mine, read_header(mine), "b.weight"),
    )
    conform_gguf.conform(mine, g, tmp_path / "s" / "sub.gguf", plain=True)
    assert "prism.hadamard.version" not in read_header(tmp_path / "s" / "sub.gguf").kv
    assert run_free(tmp_path / "s", spec) is None


def _conform_tool():
    import importlib.util

    path = Path(__file__).parents[1] / "scripts" / "conform_gguf.py"
    module = importlib.util.spec_from_file_location("conform_gguf", path)
    assert module is not None and module.loader is not None
    tool = importlib.util.module_from_spec(module)
    module.loader.exec_module(tool)
    return tool


def test_conform_takes_a_file_in_llama_cpps_own_layout(tmp_path, spec, monkeypatch):
    conform_gguf = _conform_tool()
    base = [_kv("general.alignment", U32, 32), _kv("general.file_type", U32, 141)]
    pq2 = b"\x11" * 68
    # genesis: the weight as two tensors, a gate of shape [4, 1], a table read from disk
    g = write_gguf(
        tmp_path / "g.gguf",
        kv=base,
        tensors=[
            ("blk.0.attn_qkv.weight", PQ2_0, (256, 2), 0),
            ("blk.0.attn_gate.weight", PQ2_0, (256, 1), 160),
            ("blk.0.shexp.weight", F32, (4, 1), 256),
            ("table.weight", PQ2_0, (256, 1), 288),
        ],
        data=pq2 * 2 + b"\0" * 24 + pq2 + b"\0" * 28 + b"\0" * 16 + b"\0" * 16 + pq2 + b"\0" * 28,
    )
    pin = gguf_checks.pinned(read_header(g))
    monkeypatch.setattr(gguf_checks, "genesis", lambda family, quant: pin)
    # theirs: one merged weight of three rows, the gate as [4], a drafting block, no table
    rows = [_q4_k(0.01), _q4_k(0.02), _q4_k(0.03)]
    gate = np.arange(4, dtype=np.float32).tobytes()
    mine = write_gguf(
        tmp_path / "mine.gguf",
        kv=[*base[:1], _kv("general.file_type", U32, 15)],
        tensors=[
            ("blk.0.attn_qkv_gate.weight", Q4_K, (256, 3), 0),
            ("blk.0.shexp.weight", F32, (4,), 432),
            ("blk.1.attn_qkv_gate.weight", Q4_K, (256, 3), 448),
        ],
        data=b"".join(rows) + gate + b"".join(rows) + b"\0" * 16,
    )
    (tmp_path / "s").mkdir()
    sub = tmp_path / "s" / "sub.gguf"
    with pytest.raises(SystemExit, match="pass --genesis"):
        conform_gguf.conform(mine, g, sub, disk=("table.weight",), whole_genesis=False)
    notes = conform_gguf.conform(mine, g, sub, disk=("table.weight",))
    assert [n.split(":")[0] for n in notes] == [
        "dropped 1 tensors genesis does not have",
        "split 1 merged weights into genesis's two",
        "took from genesis, which the runtime reads from disk",
    ]
    assert run_free(tmp_path / "s", spec, disk=("table.weight",)) is None
    out = read_header(sub)
    raw = sub.read_bytes()[out.data_start :]

    def data(name: str, size: int) -> bytes:
        at = out.tensors[name].offset
        return raw[at : at + size]

    assert data("blk.0.attn_qkv.weight", 288) == rows[0] + rows[1]
    assert data("blk.0.attn_gate.weight", 144) == rows[2]
    assert data("blk.0.shexp.weight", 16) == gate and out.tensors["blk.0.shexp.weight"].shape == (
        4,
        1,
    )
    assert data("table.weight", 68) == pq2 and out.tensors["table.weight"].ggml_type == PQ2_0


def test_conform_keeps_a_rotated_files_keys_under_a_plain_genesis(tmp_path):
    conform_gguf = _conform_tool()
    base = [_kv("general.alignment", U32, 32), _kv("general.file_type", U32, 141)]
    tensors: list[tuple[str, int, tuple[int, ...], int]] = [WIDE]
    g = write_gguf(tmp_path / "g.gguf", kv=base, tensors=tensors, data=b"\x11" * 32)
    rot = _kv("prism.hadamard.version", U32, 1)
    mine = write_gguf(tmp_path / "m.gguf", kv=[*base, rot], tensors=tensors, data=b"\x11" * 32)
    notes = conform_gguf.conform(mine, g, tmp_path / "sub.gguf")
    assert notes == ["kept your 1 rotation keys: genesis has none"]
    assert read_header(tmp_path / "sub.gguf").kv["prism.hadamard.version"].value == 1
    conform_gguf.conform(mine, g, tmp_path / "sub.gguf", plain=True)
    assert "prism.hadamard.version" not in read_header(tmp_path / "sub.gguf").kv


@pytest.mark.parametrize("ggml_type", sorted(STOCK))
def test_the_scale_bound_holds_for_every_decoded_weight(ggml_type):
    """Random blocks of each llama.cpp type, decoded by gguf-py: no weight is larger than the bound
    the check reads from the block's fp16 scale and minimum, and blocks with extreme codes reach
    most of it (a bound far above every weight would be no check)."""
    from common.gguf.dequant import stock

    kind = STOCK[ggml_type]
    rng = np.random.default_rng(ggml_type)
    n = 4096
    blocks = rng.integers(0, 256, (n, kind.block_bytes), dtype=np.uint8)
    # every byte value repeated across a block: the extreme codes of every field
    blocks[:256] = np.arange(256, dtype=np.uint8)[:, None]

    def put(at: int, values: np.ndarray) -> None:
        blocks[:, at : at + 2] = values.astype("<f2").view(np.uint8).reshape(n, 2)

    scale = rng.uniform(-2, 2, n)
    at = gguf_checks.SCALE_AT[ggml_type]
    if at is None:  # IQ1_M: d in the top nibbles of four uint16 sub-block scales
        bits = scale.astype("<f2").view("<u2").astype(np.uint16)
        s = blocks[:, gguf_checks.IQ1M_SCALES : gguf_checks.IQ1M_SCALES + 8].copy().view("<u2")
        s &= 0x0FFF
        s[:, 0] |= (bits & 0x000F) << 12
        s[:, 1] |= (bits & 0x00F0) << 8
        s[:, 2] |= (bits & 0x0F00) << 4
        s[:, 3] |= bits & 0xF000
        blocks[:, gguf_checks.IQ1M_SCALES : gguf_checks.IQ1M_SCALES + 8] = s.view(np.uint8)
    else:
        put(at, scale)
    if ggml_type in gguf_checks.MIN_AT:
        put(gguf_checks.MIN_AT[ggml_type], rng.uniform(-2, 2, n))
    decoded = np.abs(stock(blocks.reshape(-1), ggml_type).reshape(n, -1)).max(axis=1)
    bound = np.abs(gguf_checks._scale(blocks, ggml_type)) * gguf_checks.MAX_CODE[ggml_type]
    if ggml_type in gguf_checks.MIN_AT:
        bound += (
            np.abs(gguf_checks._half(blocks, gguf_checks.MIN_AT[ggml_type]))
            * gguf_checks.MAX_MIN[ggml_type]
        )
    assert np.isfinite(decoded).all()
    assert (decoded <= bound * (1 + 1e-6) + 1e-6).all(), float(
        (decoded / np.maximum(bound, 1e-9)).max()
    )
    assert (decoded / np.maximum(bound, 1e-9)).max() > 0.5, "the bound is far above every weight"
