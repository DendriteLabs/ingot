"""The final head keeps its logits in float32: two logits 0.0625 apart stay apart, where bf16
output (a 0.125 step between 16 and 32) rounded them onto the same value.

    .venv/bin/python -m pytest -m gpu tests/test_metrics.py"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.test_validate import shard

torch = pytest.importorskip("torch")


@pytest.mark.gpu
def test_logits_are_not_rounded_to_bf16(tmp_path: Path):
    from eval_service.metrics import FinalHead

    # after the norm the state is [1, 1]: a logit is its head row's sum, 25 and 25.0625
    head = torch.tensor([[12.5, 12.5], [12.5, 12.5625]], dtype=torch.bfloat16)
    norm = torch.zeros(2, dtype=torch.bfloat16)
    raw = lambda t: t.view(torch.int16).numpy().tobytes()  # noqa: E731
    tensors = {
        "lm_head.weight": ("BF16", [2, 2], raw(head)),
        "model.norm.weight": ("BF16", [2], raw(norm)),
    }
    shard(tmp_path / "a.safetensors", tensors)
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"rms_norm_eps": 1e-6}}))
    weight_map = {"lm_head.weight": "a.safetensors", "model.norm.weight": "a.safetensors"}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    h = torch.tensor([[3.0, 3.0]], dtype=torch.bfloat16, device="cuda")

    lp = FinalHead(tmp_path, "cuda").logprobs(h)
    assert lp.dtype == torch.float32
    assert abs((lp[0, 1] - lp[0, 0]).item() - 0.0625) < 1e-4
    rounded = (h @ head.cuda().T).float()  # in bf16 both logits would read 25.0
    assert rounded[0, 1] == rounded[0, 0]


def _checkpoint(path: Path, text_config: dict, norm: bool, weight: float = 0.0) -> Path:
    path.mkdir()
    head = torch.tensor([[1.0, 2.0], [0.5, -1.0], [3.0, 0.25]], dtype=torch.bfloat16)
    raw = lambda t: t.view(torch.int16).numpy().tobytes()  # noqa: E731
    tensors = {"lm_head.weight": ("BF16", [3, 2], raw(head))}
    if norm:
        stored = torch.full((2,), weight, dtype=torch.bfloat16)
        tensors["model.norm.weight"] = ("BF16", [2], raw(stored))
    shard(path / "a.safetensors", tensors)
    (path / "config.json").write_text(json.dumps({"text_config": text_config}))
    weight_map = {name: "a.safetensors" for name in tensors}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return path


def test_a_hyper_connection_teacher_has_no_final_norm(tmp_path: Path):
    from eval_service.metrics import FinalHead

    mixer = FinalHead(_checkpoint(tmp_path / "q4", {"hc_count": 4}, norm=False), "cpu")
    plain = FinalHead(_checkpoint(tmp_path / "q35", {"rms_norm_eps": 1e-6}, norm=True), "cpu")
    assert mixer.norm is None and plain.norm is not None
    assert mixer.same(mixer) and not mixer.same(plain) and not plain.same(mixer)


@pytest.mark.gpu
def test_a_hyper_connection_teacher_applies_the_head_alone(tmp_path: Path):
    from eval_service.metrics import FinalHead

    path = _checkpoint(tmp_path / "q4", {"hc_count": 4}, norm=False)
    h = torch.tensor([[2.0, -1.0]], dtype=torch.bfloat16, device="cuda")
    head = torch.tensor([[1.0, 2.0], [0.5, -1.0], [3.0, 0.25]], device="cuda")
    want = torch.log_softmax(h.float() @ head.T, -1)
    got = FinalHead(path, "cuda").logprobs(h)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)


@pytest.mark.gpu
def test_a_plain_gain_teacher_scales_and_caps_its_logits(tmp_path: Path):
    from eval_service.metrics import FinalHead

    text = {
        "model_type": "muse_glimmer_text",
        "rms_norm_eps": 1e-6,
        "output_multiplier": 0.5,
        "final_logit_softcapping": 2.0,
    }
    path = _checkpoint(tmp_path / "muse", text, norm=True, weight=2.0)
    h = torch.tensor([[2.0, -1.0]], dtype=torch.bfloat16, device="cuda")
    head = torch.tensor([[1.0, 2.0], [0.5, -1.0], [3.0, 0.25]], device="cuda")
    x = h.float() * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-6) * 2.0
    want = torch.log_softmax(
        2.0 * torch.tanh(x.to(torch.bfloat16).float() @ head.T * 0.5 / 2.0), -1
    )
    got = FinalHead(path, "cuda").logprobs(h)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
