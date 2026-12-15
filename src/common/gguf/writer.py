"""Writes a GGUF v3 header: the metadata of a parsed header (reader.Value) and tensor infos,
as llama.cpp lays a file out. For tools that rewrite a file's header around its tensor data."""

from __future__ import annotations

import struct
from collections.abc import Iterable
from typing import Any

from common.gguf.reader import _SCALARS, ARRAY, BOOL, MAGIC, STRING, VERSION, Value


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _scalar(vtype: int, value: Any) -> bytes:
    if vtype == STRING:
        return _string(str(value))
    return struct.pack(_SCALARS[vtype], int(value) if vtype == BOOL else value)


def value(v: Value) -> bytes:
    if v.type != ARRAY:
        return _scalar(v.type, v.value)
    assert v.elem_type is not None
    items = b"".join(_scalar(v.elem_type, item) for item in v.value)
    return struct.pack("<IQ", v.elem_type, len(v.value)) + items


def header(
    kv: dict[str, Value], tensors: Iterable[tuple[str, tuple[int, ...], int, int]], alignment: int
) -> bytes:
    """The bytes up to the tensor data: `tensors` are (name, shape, ggml type, offset) with
    offsets relative to the data, which starts at the returned length."""
    tensors = list(tensors)
    out = bytearray(MAGIC + struct.pack("<IQQ", VERSION, len(tensors), len(kv)))
    for key, v in kv.items():
        out += _string(key) + struct.pack("<I", v.type) + value(v)
    for name, shape, ggml_type, offset in tensors:
        out += _string(name) + struct.pack("<I", len(shape))
        out += struct.pack(f"<{len(shape)}QIQ", *shape, ggml_type, offset)
    out += bytes(-len(out) % alignment)
    return bytes(out)
