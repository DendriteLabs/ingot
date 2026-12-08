from __future__ import annotations

import json

import pytest

from eval_service.servers import Admission, Group, KvLayout, Server, kv_layout

GROUPS = [[832, 0, 79]] * 16 + [[65536, 65536, 2]] * 48 + [[64, 0, 1024]]
QWEN4 = {
    "num_blocks": 638,
    "max_model_len": 36864,
    "lookahead": 1,
    "per_request": 77,
    "groups": [[36864, 36864, 2]] * 4 + [[8, 0, 1]] + [[1088, 0, 34]] * 2,
}


def line(per_request: int) -> str:
    raw = {
        "num_blocks": 8589,
        "max_model_len": 65536,
        "lookahead": 1,
        "per_request": per_request,
        "groups": GROUPS,
    }
    return f"(EngineCore pid=1) INFO [kv_cache_utils.py:1227] Ingot KV layout: {json.dumps(raw)}\n"


def test_a_request_books_the_blocks_vllm_gives_it():
    layout = kv_layout("GPU KV cache size: 142,452 tokens\n" + line(16 * 79 + 48 * 2 + 1024))
    assert layout is not None
    assert layout.num_blocks == 8589
    assert layout.blocks(65535) == 16 * 79 + 48 * 2 + 1024
    assert layout.blocks(1000) == 16 * 2 + 48 * 2 + 16


def test_a_ring_group_holds_one_block_at_any_length():
    layout = kv_layout(f"Ingot KV layout: {json.dumps(QWEN4)}\n")
    assert layout is not None
    assert layout.blocks(36863) == 77
    assert layout.blocks(1000) == 4 * 2 + 1 + 2 * 1


def test_a_layout_ingot_cannot_count_stops_the_server():
    with pytest.raises(ValueError, match="books 2000 blocks"):
        kv_layout(line(2000))


def test_no_layout_line_is_none():
    assert kv_layout("GPU KV cache size: 142,452 tokens\n") is None


def booked(layout: KvLayout | None, tokens: int) -> int:
    server = object.__new__(Server)
    server.layout, server.cache_tokens = layout, 142_452
    group = object.__new__(Group)
    group.role = "teacher"
    group.servers = [server]
    group.admission = Admission(1)
    with group._hold(tokens, first=False):
        return group.admission.used[0]


def test_admission_books_blocks_with_a_layout_and_800_token_blocks_without():
    layout = kv_layout(line(16 * 79 + 48 * 2 + 1024))
    assert booked(layout, 1000) == 16 * 2 + 48 * 2 + 16
    assert booked(None, 1000) == 2400
