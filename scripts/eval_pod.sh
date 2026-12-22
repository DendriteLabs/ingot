#!/usr/bin/env bash
# A single dedicated rental. The controller owns idle shutdown, not the workers.
set -uo pipefail
cd "$(dirname "$0")/.."
status=$1
(
  set -e
  export PATH=$HOME/.local/bin:$PATH DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
  for tool in git curl patch c++ cmake; do
    command -v "$tool" >/dev/null && continue
    apt-get update -qq && apt-get install -y -qq git curl patch build-essential cmake
    break
  done
  bash scripts/setup_eval_box.sh
  echo compile > "$status"
  bash scripts/build_llama.sh
  uv pip install --python .venv/bin/python -c scripts/eval_box_constraints.txt -e ".[dedup]"
  echo tunnel > "$status"
  for port in "$2" "$3"; do
    for _ in $(seq 60); do
      (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null && continue 2
      sleep 5
    done
    echo "nothing answers on 127.0.0.1:$port" >&2
    exit 1
  done
  source /run/ingot-workers
  rm /run/ingot-workers
  export INGOT_BOOT_STATUS="$status"
  echo dataset > "$status"
  .venv/bin/ingot-model-validation &
  .venv/bin/ingot-model-dedup &
  .venv/bin/ingot-eval-service &
  wait -n || true
  kill $(jobs -p) 2>/dev/null || true
  wait || true
  exit 1
)
echo "done $?" > "$status"
