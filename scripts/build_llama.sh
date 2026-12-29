#!/usr/bin/env bash
# Build the pinned Dendrite llama.cpp fork (llama-prism) with CUDA: the only runtime for
# q2 (PQ2_0) models; stock llama.cpp rejects or garbles them. Binaries land in its build/bin/,
# and the eval's llama-states (src/eval_service/llama_states) in build/llama_states/.
#   bash scripts/build_llama.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in cmake c++ nvcc; do
  command -v "$tool" >/dev/null || { echo "missing $tool"; exit 1; }
done
want=$(uv run --no-sync python -c "from eval_service.config import LLAMA_CPP_COMMIT; print(LLAMA_CPP_COMMIT)")
if [ -e .git ]; then
  git submodule update --init llama-prism
else
  # A rental receives git archive, without history or submodules.
  git init -q llama-prism
  git -C llama-prism fetch --depth 1 "$(git config -f .gitmodules submodule.llama-prism.url)" "$want"
  git -C llama-prism checkout -q FETCH_HEAD
fi
got=$(git -C llama-prism rev-parse HEAD)
[ "$got" = "$want" ] || { echo "llama-prism is at $got, eval_service.config pins $want"; exit 1; }
# the pinned fork's Muse graph has no hidden-state tap, which llama-states reads
grep -q h_capture llama-prism/src/models/muse-glimmer.cpp \
  || patch --no-backup-if-mismatch -p1 -d llama-prism < scripts/llama_muse_capture.diff
# no embedded web UI: its files are fetched from upstream's latest, which the pinned fork rejects
cmake -S llama-prism -B llama-prism/build \
  -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build llama-prism/build -j "$(nproc)"
cmake -S src/eval_service/llama_states -B build/llama_states \
  -DLLAMA_DIR="$PWD/llama-prism" -DCMAKE_BUILD_TYPE=Release
cmake --build build/llama_states
echo "LLAMA OK $(llama-prism/build/bin/llama-cli --version 2>&1 | head -1)"
