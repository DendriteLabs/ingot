#!/usr/bin/env bash
# On the pod ingot-eval-batch rented, started by it: build the eval environment, then run
# validation, dedup and one drain of the eval queue against the central Postgres and dedup bank,
# which the batch service forwards to these ports of this box's localhost. How it ended is left
# in the status file as "done <exit code>"; the batch service removes the pod on that.
#   bash scripts/eval_batch_pod.sh STATUS_FILE POSTGRES_PORT OPENSEARCH_PORT
set -uo pipefail
cd "$(dirname "$0")/.."
status=$1
(
  set -e
  export PATH=$HOME/.local/bin:$PATH DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
  for tool in curl patch c++ cmake; do
    command -v "$tool" >/dev/null && continue
    apt-get update -qq && apt-get install -y -qq curl patch build-essential cmake
    break
  done
  bash scripts/setup_eval_box.sh
  bash scripts/build_llama.sh
  uv pip install --python .venv/bin/python -c scripts/eval_box_constraints.txt -e ".[dedup]"
  for port in "$2" "$3"; do
    for _ in $(seq 60); do
      (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null && continue 2
      sleep 5
    done
    echo "nothing answers on 127.0.0.1:$port" >&2
    exit 1
  done
  .venv/bin/ingot-model-validation &
  .venv/bin/ingot-model-dedup &
  .venv/bin/ingot-eval-service --drain &
  drain=$!
  # the drain ends when the queue is empty; the other two end only by failing
  code=0 ended=
  wait -n -p ended || code=$?
  if [ "$ended" != "$drain" ]; then
    echo "validation or dedup stopped with work outstanding" >&2
    code=1
  fi
  kill $(jobs -p) 2>/dev/null || true
  wait || true
  exit "$code"
)
echo "done $?" > "$status"
