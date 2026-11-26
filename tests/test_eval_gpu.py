"""The eval on real models: needs the 8-GPU box (scripts/setup_eval_box.sh) and the teacher and
genesis from the hub. `uv run` would sync vLLM away, so:

    .venv/bin/python -m pytest -m gpu tests/test_eval_gpu.py"""

from __future__ import annotations

import pytest

from common import models
from common.config import chain_spec
from eval_service import run, servers
from eval_service.dataset import Sample

SAMPLES = [
    Sample("s1", [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]),
    Sample("s2", [{"role": "user", "content": "Write a Python function that adds two numbers."}]),
    Sample("s3", [{"role": "user", "content": "What is 17 * 23? Show your steps."}]),
]


@pytest.mark.gpu
@pytest.mark.network
def test_genesis_is_close_and_cannot_beat_itself():
    spec = chain_spec()
    fp8 = spec.pair("qwen38_27b", "fp8")  # vLLM serves the safetensors genesis
    source = spec.teacher("qwen38_27b")
    teacher = models.snapshot(source.repo, source.revision)
    genesis = models.snapshot(fp8.genesis_repo, fp8.genesis_revision)
    try:
        duel = run.duel(teacher, genesis, genesis, SAMPLES, family="qwen38_27b")
    finally:
        servers.stop_all()
    assert 0 < duel.challenger.kl < 0.05, duel
    margin = spec.kl_margin("qwen38_27b", "q2")
    assert not run.won(duel.challenger, duel.king, margin), "a model cannot beat itself"
