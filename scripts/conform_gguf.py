"""Make a submission out of any GGUF of your competition's model: one you quantized with
llama.cpp's own tools (convert_hf_to_gguf.py, llama-quantize with or without an importance
matrix, any version that names the tensors as genesis does) or wrote yourself.

A submission carries genesis's metadata, key for key. Your quantizer writes its own (a name,
its version, quantize.imatrix.* keys, a tokenizer in another key order), so this tool writes
your tensors under genesis's header: every tensor of genesis by name with your bytes and your
storage type, genesis's metadata, your general.file_type. A tensor genesis keeps unquantized
(F32/BF16) is cast to genesis's type if yours differs. Tensors genesis does not have are
dropped and reported (a drafting block, say).

A file written by llama.cpp's own converter for the 35B (unsloth's, bartowski's) differs from
genesis in layout and is taken as it is: its merged attn_qkv_gate weights are split into
genesis's attn_qkv and attn_gate, block for block, and the n-gram table, which the runtime
reads from disk and which keeps genesis's type, is copied from the genesis file you pass
with --genesis (a split file's first part is enough then).

    python scripts/conform_gguf.py --family affine_35b --quant 10gb --src mine.gguf --out sub.gguf
    python scripts/validate_model.py --family affine_35b --quant 10gb --path sub.gguf

--genesis takes a local genesis file; without it only genesis's header is fetched.
--plain is for a competition whose genesis is stored rotated (prism.hadamard.* metadata: the
27B and the 35B): say it when your weights are the teacher's own, not rotated, as llama.cpp's
converter writes them. The rotation keys are then left out and the runtime rotates nothing.
Without it your weights must be stored rotated like genesis's.
"""

from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

import numpy as np

from common.config import chain_spec, settings
from common.gguf import TYPES, read_header
from common.gguf.dequant import ROTATION_PREFIX, tensor
from common.gguf.layout import tensor_bytes
from common.gguf.reader import Gguf, TensorInfo, Value
from common.gguf.types import BF16, F16, F32
from common.gguf.writer import header

FILE_TYPE = "general.file_type"
CHUNK = 64 << 20


def genesis_header(family: str, quant: str, tmp: Path) -> Path:
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from pin_gguf import fetch_header  # beside this script

    pair = chain_spec().pair(family, quant)
    assert pair.genesis_file
    url = hf_hub_url(pair.genesis_repo, pair.genesis_file, revision=pair.genesis_revision)
    token = settings().hf_token or None
    size = get_hf_file_metadata(url, token=token).size
    assert size is not None
    path = tmp / pair.genesis_file
    fetch_header(url, size, path, token)
    return path


def wide(values: np.ndarray, ggml_type: int) -> bytes:
    values = np.ascontiguousarray(values, np.float32)
    if ggml_type == F32:
        return values.tobytes()
    if ggml_type == F16:
        return values.astype("<f2").tobytes()
    if ggml_type == BF16:
        # round to nearest even on the 16 bits dropped, as llama.cpp's converter does
        u = values.view(np.uint32).astype(np.uint64)
        return (((u + (0x7FFF + ((u >> 16) & 1))) >> 16) & 0xFFFF).astype("<u2").tobytes()
    raise ValueError(f"no writer for {TYPES[ggml_type].name}")


# A weight the fork's converter writes as two tensors where llama.cpp's own writes one, [a | b]
# row after row (its two matmuls read the same input): the merged name and its halves.
MERGED = {"attn_qkv_gate": ("attn_qkv", "attn_gate")}


def _rows(shape: tuple[int, ...]) -> tuple[int, ...]:
    """A shape without its trailing 1s: [2048, 1] and [2048] hold the same bytes."""
    dims = list(shape)
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return tuple(dims)


def _half(name: str, want: TensorInfo, s: Gguf) -> tuple[TensorInfo, int] | None:
    """The merged tensor of `s` that holds genesis's `name`, and the element it starts at."""
    for merged, halves in MERGED.items():
        for i, half in enumerate(halves):
            stem = f".{half}.weight"
            whole = s.tensors.get(name.removesuffix(stem) + f".{merged}.weight")
            if not name.endswith(stem) or whole is None:
                continue
            if len(whole.shape) != 2 or len(want.shape) != 2 or whole.shape[0] != want.shape[0]:
                continue
            width, rows = whole.shape
            if rows <= want.shape[1]:
                continue
            block = TYPES[whole.ggml_type].block_elems
            if width % block:
                raise SystemExit(f"{whole.name}: rows of {width} do not end on a block of {block}")
            # the first half's rows come first, the second half's fill the rest
            return whole, 0 if i == 0 else (rows - want.shape[1]) * width
    return None


def conform(
    src: Path,
    genesis: Path,
    out: Path,
    *,
    plain: bool = False,
    disk: tuple[str, ...] = (),
    whole_genesis: bool = True,
) -> list[str]:
    """Writes `out`; returns what it changed or left out, a line each. `disk`: the quant's disk
    tensors, which keep genesis's type: one the source stores otherwise, or lacks, is copied
    from `genesis`, which then has to be the whole file (`whole_genesis`)."""
    g, s = read_header(genesis), read_header(src)
    notes: list[str] = []
    kv: dict[str, Value] = dict(g.kv)
    if FILE_TYPE in kv and FILE_TYPE in s.kv:
        kv[FILE_TYPE] = Value(kv[FILE_TYPE].type, s.kv[FILE_TYPE].value)
    rotated = [k for k in kv if k.startswith(ROTATION_PREFIX)]
    mine = {k: v for k, v in s.kv.items() if k.startswith(ROTATION_PREFIX)}
    rotation = None
    if plain:
        for k in rotated:
            del kv[k]
        rotation = f"left out {len(rotated)} rotation keys: the weights are read as stored"
    elif mine and not rotated:
        # genesis is stored plain and these weights rotated: their own keys say how
        kv.update(mine)
        rotation = f"kept your {len(mine)} rotation keys: genesis has none"
    elif rotated and not mine:
        rotation = (
            "genesis is stored rotated and your file has no rotation keys: if its weights are"
            " not rotated, run again with --plain"
        )
    # each of genesis's tensors: the file and tensor its bytes come from, and the element
    # they start at
    plan, at, cast, split, borrowed, used = [], 0, 0, 0, [], set()
    for name, want in g.tensors.items():
        have, start, path, origin = s.tensors.get(name), 0, src, s
        if name in disk and (have is None or have.ggml_type != want.ggml_type):
            if not whole_genesis:
                raise SystemExit(
                    f"{name} is read from disk and keeps genesis's type: pass --genesis with"
                    " the whole genesis file to take it from there"
                )
            have, path, origin = want, genesis, g
            borrowed.append(name)
        elif have is None and (found := _half(name, want, s)):
            (have, start), split = found, split + 1
        if have is None:
            raise SystemExit(f"your file lacks genesis's tensor {name}")
        if origin is s:
            used.add(have.name)
        if start == 0 and have.name == name and _rows(have.shape) != _rows(want.shape):
            raise SystemExit(f"{name}: shape {have.shape}, genesis has {want.shape}")
        kind = have.ggml_type
        recast = TYPES[want.ggml_type].block_elems == 1 and kind != want.ggml_type
        if recast:
            kind, cast = want.ggml_type, cast + 1
        size = tensor_bytes(want.shape, kind)
        assert size is not None
        plan.append((name, want.shape, kind, at, size, path, origin, have, start, recast))
        at = -(-(at + size) // g.alignment) * g.alignment
    if extra := [n for n in s.tensors if n not in used]:
        notes.append(f"dropped {len(extra)} tensors genesis does not have: {extra[:5]}")
    if rotation:
        notes.append(rotation)
    if split:
        notes.append(f"split {split // 2} merged weights into genesis's two")
    if borrowed:
        notes.append(f"took from genesis, which the runtime reads from disk: {', '.join(borrowed)}")
    if cast:
        notes.append(f"cast {cast} unquantized tensors to genesis's type")
    head = header(kv, [(n, shape, kind, off) for n, shape, kind, off, *_ in plan], g.alignment)
    with open(out, "wb") as fout:
        fout.write(head)
        for _name, shape, kind, off, size, path, origin, have, start, recast in plan:
            fout.seek(len(head) + off)
            if recast:
                values = tensor(path, origin, have.name).reshape(-1)
                n = math.prod(shape)
                fout.write(wide(values[start : start + n], kind))
                continue
            block = TYPES[have.ggml_type]
            skip = start // block.block_elems * block.block_bytes
            with open(path, "rb") as fin:
                fin.seek(origin.data_start + have.offset + skip)
                left = size
                while left:
                    chunk = fin.read(min(left, CHUNK))
                    if not chunk:
                        raise SystemExit(f"{path} ends inside {have.name}")
                    fout.write(chunk)
                    left -= len(chunk)
        fout.truncate(len(head) + at)
    return notes


def _same_layout(a: Gguf, b: Gguf) -> bool:
    return {n: t.shape for n, t in a.tensors.items()} == {n: t.shape for n, t in b.tensors.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--family", required=True)
    p.add_argument("--quant", required=True)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--genesis", type=Path)
    p.add_argument("--plain", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        genesis = a.genesis or genesis_header(a.family, a.quant, Path(tmp))
        disk = chain_spec().pair(a.family, a.quant).disk_tensors
        notes = conform(
            a.src, genesis, a.out, plain=a.plain, disk=disk, whole_genesis=a.genesis is not None
        )
        for note in notes:
            print(note)
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
