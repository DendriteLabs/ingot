"""Make a submission out of any GGUF of your competition's model: one you quantized with
llama.cpp's own tools (convert_hf_to_gguf.py, llama-quantize with or without an importance
matrix, any version that names the tensors as genesis does) or wrote yourself.

A submission carries genesis's metadata, key for key. Your quantizer writes its own (a name,
its version, quantize.imatrix.* keys, a tokenizer in another key order), so this tool writes
your tensors under genesis's header: every tensor of genesis by name with your bytes and your
storage type, genesis's metadata, your general.file_type. A tensor genesis keeps unquantized
(F32/BF16) is cast to genesis's type if yours differs. Tensors genesis does not have are
dropped and reported.

    python scripts/conform_gguf.py --family affine_9b --quant 6gb --src mine.gguf --out sub.gguf
    python scripts/validate_model.py --family affine_9b --quant 6gb --path sub.gguf

--genesis takes a local genesis file; without it only genesis's header is fetched.
--plain is for a competition whose genesis is stored rotated (prism.hadamard.* metadata: the
27B and the 35B): say it when your weights are the teacher's own, not rotated, as llama.cpp's
converter writes them. The rotation keys are then left out and the runtime rotates nothing.
Without it your weights must be stored rotated like genesis's.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from common.config import chain_spec, settings
from common.gguf import TYPES, read_header
from common.gguf.dequant import ROTATION_PREFIX, tensor
from common.gguf.layout import tensor_bytes
from common.gguf.reader import Gguf, Value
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


def conform(src: Path, genesis: Path, out: Path, *, plain: bool = False) -> list[str]:
    """Writes `out`; returns what it changed or left out, a line each."""
    g, s = read_header(genesis), read_header(src)
    notes: list[str] = []
    missing = [n for n in g.tensors if n not in s.tensors]
    if missing:
        raise SystemExit(f"your file lacks {len(missing)} of genesis's tensors: {missing[:5]}")
    if extra := [n for n in s.tensors if n not in g.tensors]:
        notes.append(f"dropped {len(extra)} tensors genesis does not have: {extra[:5]}")
    kv: dict[str, Value] = dict(g.kv)
    if FILE_TYPE in kv and FILE_TYPE in s.kv:
        kv[FILE_TYPE] = Value(kv[FILE_TYPE].type, s.kv[FILE_TYPE].value)
    rotated = [k for k in kv if k.startswith(ROTATION_PREFIX)]
    if plain:
        for k in rotated:
            del kv[k]
        notes.append(f"left out {len(rotated)} rotation keys: the weights are read as stored")
    elif rotated and not any(k.startswith(ROTATION_PREFIX) for k in s.kv):
        notes.append(
            "genesis is stored rotated and your file has no rotation keys: if its weights are"
            " not rotated, run again with --plain"
        )
    plan, at, cast = [], 0, 0
    for name, want in g.tensors.items():
        have = s.tensors[name]
        if have.shape != want.shape:
            raise SystemExit(f"{name}: shape {have.shape}, genesis has {want.shape}")
        kind = have.ggml_type
        if TYPES[want.ggml_type].block_elems == 1 and kind != want.ggml_type:
            kind, cast = want.ggml_type, cast + 1
        size = tensor_bytes(want.shape, kind)
        assert size is not None
        plan.append((name, want.shape, kind, at, size))
        at = -(-(at + size) // g.alignment) * g.alignment
    if cast:
        notes.append(f"cast {cast} unquantized tensors to genesis's type")
    head = header(kv, [(n, shape, kind, off) for n, shape, kind, off, _ in plan], g.alignment)
    with open(src, "rb") as fin, open(out, "wb") as fout:
        fout.write(head)
        for name, _, kind, off, size in plan:
            fout.seek(len(head) + off)
            have = s.tensors[name]
            if kind != have.ggml_type:
                fout.write(wide(tensor(src, s, name), kind))
                continue
            fin.seek(s.data_start + have.offset)
            left = size
            while left:
                chunk = fin.read(min(left, CHUNK))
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
        for note in conform(a.src, genesis, a.out, plain=a.plain):
            print(note)
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
