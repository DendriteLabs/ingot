"""The checks for a gguf submission: one file with genesis's metadata, tensor names and shapes.
Genesis's facts are pinned in the family package as genesis_<quant>.json (scripts/pin_gguf.py),
as `pinned()` gives any header.

Metadata: every key, its type and value equal genesis's, no key added. That keeps the
architecture, the tokenizer and chat template, and the prism.hadamard rotation (which names the
weights stored rotated; the fork rotates activations by tensor name, not by type) out of the
miner's hands. Tensors: genesis's names and shapes. Values: every one finite and at most
VALUE_CAP in size (check_values).

What a weight is stored as depends on the quant (chain.toml). With a memory_limit the miner
chooses: a tensor genesis stores in blocks (its weight matrices and embeddings) may use any
type in common.gguf.types.MATMUL, a PQ2_0 weight any of its four codes, and general.file_type
says what it likes, and the prism.hadamard.* keys may be left out, all together, for weights
that are not stored rotated; the bytes the tensors take in memory, the quant's disk_tensors
left out, stay within the limit. A tensor genesis keeps wide (norms and the like, which the runtime
does not read through a block kernel) and a disk tensor keep genesis's type. Without a
memory_limit every tensor keeps genesis's type, a PQ2_0 weight is ternary and the file is no
larger than weight_limit."""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np

from common.config import Quant
from common.gguf import TYPES, Gguf, GgufError, check_container, read_header
from common.gguf.dequant import ROTATION_PREFIX
from common.gguf.layout import tensor_bytes
from common.gguf.types import (
    BF16,
    F16,
    F32,
    IQ1M_SCALES,
    MATMUL,
    MAX_CODE,
    MAX_MIN,
    MIN_AT,
    PQ2_0,
    SCALE_AT,
)

# The largest |value| any weight may hold once dequantized: a block type's |d| × its largest
# code, a wide type's value itself. Above fp16's 65504 the fork's fp16 paths (KV cache, cuBLAS
# casts) overflow to inf and NaN, which a model could arm on rare inputs. Generous on purpose:
# genesis peaks at 0.44 (a PQ2_0 scale) and 139 (ssm_a), and an honest model gains nothing from
# orders of magnitude more, RMSNorm undoing a scale anyway.
VALUE_CAP = 1e4
# PQ2_0 stores each weight as a 2-bit code c, decoded (c - 1) * d: 0, 1, 2 are -1, 0, +1, and the
# fork decodes c = 3 as +2. Where every tensor keeps genesis's type the round is ternary: a
# fourth level would give a miner a 4-level model at the same bytes, so a PQ2_0 weight may not
# use code 3 (genesis never does). Under a memory limit the bytes are the rule and code 3 is
# the miner's to use.
TERNARY = {PQ2_0}
CODE_3 = 2
CHUNK = 64 << 20
# what the miner's choice of types changes in the metadata: llama_ftype, a label
FREE_KEYS = ("general.file_type",)


def pinned(g: Gguf) -> dict[str, Any]:
    """A header as plain JSON: scalars by value, arrays by element type, length and sha256."""
    kv: dict[str, Any] = {}
    for key, v in sorted(g.kv.items()):
        if v.elem_type is None:
            kv[key] = [v.type, v.value]
        else:
            raw = json.dumps(v.value, separators=(",", ":"), ensure_ascii=False).encode()
            kv[key] = [v.type, v.elem_type, len(v.value), hashlib.sha256(raw).hexdigest()]
    tensors = {t.name: [t.ggml_type, list(t.shape)] for t in g.tensors.values()}
    return {"kv": kv, "tensors": dict(sorted(tensors.items())), "file_size": g.file_size}


def pin_file(quant: str) -> str:
    return f"genesis_{quant}.json"


@lru_cache
def genesis(family: str, quant: str) -> dict[str, Any]:
    root = files(f"model_validation.families.{family}")
    return json.loads(root.joinpath(pin_file(quant)).read_text())


def validate_gguf(model_dir: Path, pair: Quant, family: str) -> str | None:
    """None for a legal gguf submission, else the reason. check_files has already passed.
    `model_dir` may be the .gguf file itself."""
    return next((reason for _, reason in report(model_dir, pair, family) if reason), None)


def report(model_dir: Path, pair: Quant, family: str) -> list[tuple[str, str | None]]:
    """Each check by name with its reason (None: passed), in order; a header that does not
    parse ends the list, the later checks need it."""
    path = model_dir if model_dir.is_file() else next(model_dir.glob("*.gguf"))
    try:
        g = read_header(path)
    except GgufError as e:
        return [("header", str(e))]
    want, got = genesis(family, pair.name), pinned(g)
    free = pair.memory_limit is not None
    container = check_container(g, path)
    size = None
    if pair.weight_limit is not None and g.file_size > pair.weight_limit:
        size = f"the file is {g.file_size} bytes, genesis has {pair.weight_limit}"
    # a tensor's bytes are known once the container has them whole
    if (
        free
        and container is None
        and (used := memory_bytes(g, pair.disk_tensors)) > (pair.memory_limit or 0)
    ):
        size = f"the weights take {used} bytes in memory, the limit is {pair.memory_limit}"
    out: list[tuple[str, str | None]] = [
        ("header", None),
        ("container", container),
        ("size", size),
        ("metadata", check_metadata(got["kv"], want["kv"], FREE_KEYS if free else ())),
        ("tensors", check_tensors(got["tensors"], want["tensors"], free, pair.disk_tensors)),
    ]
    # values read the tensors where the container says they are
    values = check_values(path, g, ternary=not free) if container is None else "not checked"
    out.append(("values", values))
    return out


def memory_bytes(g: Gguf, disk_tensors: tuple[str, ...] = ()) -> int:
    """The bytes a file's tensors take once loaded: every tensor's data but the disk tensors',
    which the runtime reads from the file row by row. The container check has passed."""
    return sum(
        tensor_bytes(t.shape, t.ggml_type) or 0
        for t in g.tensors.values()
        if t.name not in disk_tensors
    )


def check_metadata(
    got: dict[str, Any], want: dict[str, Any], free: tuple[str, ...] = ()
) -> str | None:
    """`free`: keys whose value is the miner's; their type stays genesis's. With any free key
    the rotation (genesis's prism.hadamard.* keys) may also be left out, all of it: the file's
    weights are then read as stored."""
    if extra := sorted(got.keys() - want.keys()):
        return f"metadata keys genesis does not have: {', '.join(extra[:5])}"
    missing = sorted(want.keys() - got.keys())
    rotation = sorted(k for k in want if k.startswith(ROTATION_PREFIX))
    if free and missing == rotation:
        want = {k: v for k, v in want.items() if k not in rotation}
    elif missing:
        return f"metadata keys missing: {', '.join(missing[:5])}"
    # a pinned scalar is [type, value]: a free key compares all but the value
    differ = [
        k
        for k in want
        if (got[k][:-1] if k in free else got[k]) != (want[k][:-1] if k in free else want[k])
    ]
    if differ:
        return f"metadata differs from genesis: {', '.join(differ[:5])}"
    return None


def check_tensors(
    got: dict[str, Any], want: dict[str, Any], free: bool = False, keep: tuple[str, ...] = ()
) -> str | None:
    """`free`: a tensor genesis stores in blocks may use any MATMUL type, unless named in
    `keep`. Every other tensor has genesis's type."""
    if extra := sorted(got.keys() - want.keys()):
        return f"tensors genesis does not have: {', '.join(extra[:5])}"
    if missing := sorted(want.keys() - got.keys()):
        return f"tensors missing: {', '.join(missing[:5])}"
    for name, (want_type, want_shape) in want.items():
        got_type, got_shape = got[name]
        if got_shape != want_shape:
            return f"{name}: shape {got_shape}, genesis has {want_shape}"
        if got_type == want_type:
            continue
        if not free or name in keep or TYPES[want_type].block_elems == 1:
            return f"{name}: stored as {_type(got_type)}, genesis keeps it {_type(want_type)}"
        if got_type not in MATMUL:
            return f"{name}: stored as {_type(got_type)}, which the runtime does not multiply"
    return None


def _type(ggml_type: int) -> str:
    return TYPES[ggml_type].name if ggml_type in TYPES else str(ggml_type)


def check_values(path: Path, g: Gguf, *, ternary: bool = True) -> str | None:
    """Every value finite and at most VALUE_CAP in size once dequantized, and with `ternary` no
    PQ2_0 code 3: a wide tensor read whole; a block type by its fp16 scale and minimum, the bound
    of common.gguf.types (PQ2_0's +2 without `ternary`), and for TERNARY types its codes. No
    weight is decoded. Read in chunks of CHUNK bytes, so the embedding's millions of blocks cost
    no more memory than a small tensor."""
    for t in g.tensors.values():
        kind = TYPES[t.ggml_type]
        size = math.prod(t.shape) // kind.block_elems * kind.block_bytes
        raw = np.memmap(path, np.uint8, "r", g.data_start + t.offset, (size,))
        step = CHUNK // kind.block_bytes * kind.block_bytes
        for at in range(0, size, step):
            chunk = raw[at : at + step]
            if t.ggml_type in SCALE_AT:
                blocks = chunk.reshape(-1, kind.block_bytes)
                top = MAX_CODE[t.ggml_type]
                if t.ggml_type in TERNARY and not ternary:
                    top = CODE_3
                values, what = np.abs(_scale(blocks, t.ggml_type)) * top, "scale"
                if t.ggml_type in MIN_AT:
                    values += np.abs(_half(blocks, MIN_AT[t.ggml_type])) * MAX_MIN[t.ggml_type]
                # a 2-bit field is 3 when both its bits are set: bit 2k and bit 2k + 1
                codes = blocks[:, 2:]
                if t.ggml_type in TERNARY and ternary and (codes & (codes >> 1) & 0x55).any():
                    return f"{t.name}: a weight uses code 3 (+2); q2 weights are -1, 0 or +1"
            else:
                values, what = np.abs(_wide(chunk, t.ggml_type)), "value"
            if not np.isfinite(values).all():
                return f"{t.name}: a {what} is NaN or infinite"
            if (big := float(values.max(initial=0.0))) > VALUE_CAP:
                return f"{t.name}: a weight of {big:g} in size, at most {VALUE_CAP:g}"
    return None


def _half(blocks: np.ndarray, at: int) -> np.ndarray:
    """The fp16 at byte `at` of every block, as float32."""
    return blocks[:, at : at + 2].copy().view("<f2").astype(np.float32).reshape(-1)


def _scale(blocks: np.ndarray, ggml_type: int) -> np.ndarray:
    """Each block's fp16 scale d, as float32. IQ1_M spreads its d over the top nibbles of four
    uint16 sub-block scales, lowest first."""
    at = SCALE_AT[ggml_type]
    if at is not None:
        return _half(blocks, at)
    scales = blocks[:, IQ1M_SCALES : IQ1M_SCALES + 8].copy().view("<u2")
    bits = (
        (scales[:, 0] >> 12)
        | ((scales[:, 1] >> 8) & 0xF0)
        | ((scales[:, 2] >> 4) & 0xF00)
        | (scales[:, 3] & 0xF000)
    )
    return bits.astype("<u2").view("<f2").astype(np.float32)


def _wide(chunk: np.ndarray, ggml_type: int) -> np.ndarray:
    if ggml_type == F32:
        return chunk.view("<f4")
    if ggml_type == F16:
        return chunk.view("<f2").astype(np.float32)
    if ggml_type == BF16:
        return (chunk.view("<u2").astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"no reader for {TYPES[ggml_type].name}")
