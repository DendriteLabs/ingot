#!/usr/bin/env bash
# Build .venv on the GPU box: pinned vLLM (CUDA 13 wheels) with PR #56822, ingot with the eval
# extra, and the links FlashInfer's kernel compiler needs. Use it instead of `uv sync` there: a
# sync drops vLLM, which is not in the lock file. Idempotent.
#   bash scripts/setup_eval_box.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in curl patch c++; do
  command -v "$tool" >/dev/null || { echo "missing $tool (apt-get install -y curl patch build-essential)"; exit 1; }
done
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d .venv ] || uv venv --python 3.12 .venv
PY=.venv/bin/python
VLLM_COMMIT=937ab3837e9b19af5e79681c800e3c2edd3920e5
VLLM_VERSION=0.35.0rc1.dev267+g937ab3837
# Every package at the version the lock names, torch in the lock's CUDA build rather than the
# newest this box's driver takes: evals are compared across boxes and days.
LOCK=scripts/eval_box_constraints.txt
BACKEND=$(sed -n 's/^torch==.*+//p' $LOCK)
# --link-mode=copy: the patch below edits vLLM in place, which must not reach uv's cache or other venvs
uv pip install --python $PY --link-mode=copy -c $LOCK "vllm==$VLLM_VERSION" --torch-backend="$BACKEND" \
  --extra-index-url "https://wheels.vllm.ai/$VLLM_COMMIT" flash-linear-attention ninja
uv pip install --python $PY --link-mode=copy -c $LOCK -e ".[eval]"

SP=$($PY -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
# PR #56822 bills hidden-state extraction at its own width: 0.72 instead of 12.6 MiB per token
# at 64 layers, without which only a few requests fit a GPU
grep -q _split_kv_cache_groups_to_single_layer "$SP/vllm/v1/core/kv_cache_planning.py" \
  || patch --no-backup-if-mismatch -p1 -d "$SP" < scripts/vllm_pr56822.diff
grep -q "class Qwen4ExpModel(nn.Module, EagleModelMixin)" "$SP/vllm/models/qwen4_exp/nvidia/model.py" \
  || patch --no-backup-if-mismatch -p1 -d "$SP" < scripts/vllm_qwen4_extract.diff
grep -q "Ingot KV layout" "$SP/vllm/v1/core/kv_cache_utils.py" \
  || patch --no-backup-if-mismatch -p1 -d "$SP" < scripts/vllm_kv_layout.diff
grep -q "max_allocated_blocks_per_request(vllm_config)," "$SP/vllm/v1/core/kv_cache_utils.py" \
  || patch --no-backup-if-mismatch -p1 -d "$SP" < scripts/vllm_kv_layout_max.diff
# a sliding window may start inside a block: its layers book one block more (Muse)
grep -q '"sliding_window")' "$SP/vllm/v1/core/kv_cache_utils.py" \
  || patch --no-backup-if-mismatch -p1 -d "$SP" < scripts/vllm_kv_layout_window.diff

# The pip CUDA wheels ship libfoo.so.13 without the libfoo.so that FlashInfer's `-lfoo` links against.
CU=$SP/nvidia/cu13
[ -e "$CU/lib64" ] || ln -s lib "$CU/lib64"
(
  cd "$CU/lib"
  for lib in libcudart libnvrtc libcublas libcublasLt; do ln -sfn "$lib.so.13" "$lib.so"; done
  ln -sfn "$(ls libnvrtc-builtins.so.13.* | head -1)" libnvrtc-builtins.so
)
probe=$(mktemp -d)
echo 'int main(){return 0;}' > "$probe/t.c"
c++ "$probe/t.c" -L"$CU/lib" -lcudart -lnvrtc -lcublas -lcublasLt -o "$probe/t"
rm -rf "$probe"

$PY -c "
import torch, vllm
from vllm.v1.core import kv_cache_planning
from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func
import eval_service.forcer
x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
assert (x @ x).abs().sum() > 0 and hasattr(kv_cache_planning, '_split_kv_cache_groups_to_single_layer')
# A successful matmul does not exercise the PTX JIT used by the teacher.
q = torch.ones((16, 2, 128), device='cuda', dtype=torch.bfloat16)
cu = torch.tensor([0, 16], device='cuda', dtype=torch.int32)
y = flash_attn_varlen_func(q, q, q, 16, cu, 16, cu, causal=True, fa_version=2)
torch.testing.assert_close(y, q)
print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.device_count(), 'GPUs')"
echo "EVAL BOX OK"
