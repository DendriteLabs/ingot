# Ingot

A Bittensor subnet where miners quantize a fixed teacher model and the validator crowns the
copy that stays closest to it. Kings are published. Two competitions are open and split Ingot's
portion of the emission equally: the newest king of each earns half of it.

- `llms.txt` — how the network works and how to mine.
- `AGENTS.md` — how the code is organised and how we work on it.
- `chain.toml` — what miners and the validator agree on: the competitions (a model family and a
  quantization each), the open ones (`[competition] open`), their teacher, genesis, limits, win
  margin and share of the emission.

## Develop

```bash
git submodule update --init   # llama-prism: the Dendrite llama.cpp fork (PrismML's plus our changes) that runs q2 models
uv run pre-commit install     # ruff and ty on the python, prettier on web/, every commit
```

## Database

`schema.sql` is idempotent: apply it on every deploy (`psql -f schema.sql`). Kings carry their
quantization; a model digest is unique only among submissions that have not failed.

## On-demand evaluation (central box)

Apply `schema.sql` before updating the chain reader. Its existing R2 quota scan records the
high-water byte count and last increase per upload attempt, without extending the deadline.
Run `uv run ingot-eval-rental` or `pm2 start pm2/ecosystem.eval-rental.config.js` (one
instance). The default is a read-only dry run: no Lium calls. The controller sends the pod
`git archive HEAD`, so deploy a clean, committed release, not a working-tree diff.

Increasing bytes count as demand for two minutes. Ready uploads, queued work and running
validation, dedup and evaluation count independently. Five minutes without demand releases
the box after outstanding claims finish. A fresh pod builds the pinned runtime and starts
validation, dedup and evaluation over reverse tunnels to central Postgres and OpenSearch.
It warms the teacher for the oldest pending submission, otherwise the ready or uploading
family. A warmup never claims a submission. There is no batch cutoff.

### Cutover and rollback

1. Apply `schema.sql`, update the chain reader and install the new console entry point.
   `eval_control.maintenance` starts true. Reapplying the schema preserves its value.
   Put the central hash bank on persistent storage (`scripts/setup_opensearch.sh` on a
   **new** host only; it replaces its container). Keep both listeners on localhost.
2. Drain the existing validation, dedup and eval workers by exact worker name. Check all
   `VALIDATING`, `DEDUPING` and `EVALUATING` rows, including prefetched evaluations.
   Stop those three workers and the fixed eval DB tunnel. Leave the old bank intact.
3. Forward the old bank to a separate local port, e.g. `ssh -N -L 127.0.0.1:19270:127.0.0.1:9270 HOST`.
   With writes stopped, run `uv run python scripts/copy_dedup.py --source-port 19270 --apply`,
   then repeat without `--apply` to verify. This copies all hash indices including aliases,
   refuses divergent documents or truncated reads and checks each open genesis. Do not seed
   over an existing bank. Stop on any mismatch. Full fingerprint banks are unsupported.
4. Configure Lium CLI (0.41.10 command format, direct SSH, `INGOT_LIUM_BIN` if needed),
   `LIUM_API_KEY` with rent, remove and record access, and the worker-only settings in
   `.env.example`. The dedicated worker role needs normal validation/dedup/eval rights,
   plus SELECT on `eval_control` and `eval_rentals` and row-lock privileges for `FOR SHARE`
   (e.g. UPDATE on just `singleton` and `idle_since`, respectively). Use R2 credentials
   scoped to private model reads and artifact writes and a read-only HF token. These workers
   can access private models, the bank and the database; use only trusted dedicated nodes.
5. After an isolated live canary, set `INGOT_RENTAL_LIVE=true` and start the controller.
   Clear maintenance with `UPDATE eval_control SET maintenance=false` only when ready.
   Inspect `eval_rentals` and worker heartbeats. The controller refuses competing workers,
   caps attempts per hour, requests provider termination at 36h and begins draining at 32h.
   See `src/eval_rental/config.py` for limits.

For maintenance set `UPDATE eval_control SET maintenance=true` and **keep the controller
running**. This fences new managed claims including prefetch. Wait for no open rental
(`removed_at IS NULL`) and verify removal in Lium before stopping the controller. An
interrupted controller must restart in live mode to reconcile its existing rental. A lost
pod's claims return in their original order after confirmed removal. For rollback, reconnect
the fixed box to the **current central bank**, not its stale local copy, restore its DB
tunnel and start its workers. Do not run both arrangements together.

The local log contains JSON batches. To also send them to an Axiom **events** dataset, set
`INGOT_AXIOM_DATASET` and `INGOT_AXIOM_TOKEN` (ingest only) in the central environment.
Delivery is best effort; check coverage before comparing costs. Pipeline events start at
controller startup. They omit miner identities, storage paths, payloads and raw errors.

### Axiom dashboard queries

Replace `ingot-shadow` with the dataset name. Billing is attributed to the time Lium's
removed-pod record is collected, not split across billing days. A missing charge is unknown,
not zero: reconcile against `eval_rentals` and the ledger. GPU busy samples are the mean
across eight devices. Teacher startup includes fetching the snapshot and loading the model.

```apl
['ingot-shadow'] | where event == "billing"
| summarize usd=sum(charged_usd), seconds=sum(billed_seconds) by bin_auto(_time)
```

```apl
['ingot-shadow'] | where event == "rental"
| summarize gpu_busy=avg(gpu_busy_pct), failures=countif(action == "failure") by bin_auto(_time)
```

```apl
['ingot-shadow'] | where event == "rental" and isnotnull(pod)
| summarize provision=max(provision_s), teacher=max(teacher_start_s), last_seen=max(_time) by pod
| top 50 by last_seen desc
```

```apl
['ingot-shadow'] | where event == "pipeline" and state in ("WON", "LOST")
| summarize ready_to_verdict_seconds=percentiles_array(since_ready_s, 50, 95) by family
```

```apl
['ingot-shadow'] | where event in ("demand", "dry_run", "rental")
| project _time, action, phase, uploading, upload_bytes, ready, work, maintenance, error
| top 100 by _time desc
```

## Eval box (8 GPUs)

```bash
bash scripts/setup_eval_box.sh                # .venv with vLLM main at VLLM_COMMIT (Qwen4); never `uv sync` here
bash scripts/build_llama.sh                   # llama-prism with CUDA, and llama-states (q2 reads)
.venv/bin/python scripts/eval_smoke.py --family qwen35_9b --quant q2   # teacher vs genesis
.venv/bin/python scripts/eval_smoke.py --family qwen35_9b --quant q2 --king DIR --challenger DIR
pm2 start pm2/ecosystem.eval-service.config.js
```

Each family has its own teacher, on vLLM for every quantization. The queue is one for all
competitions, oldest first; when the next submission is of another family, the eval service
stops the teacher and loads that family's. A gguf king and challenger each run `llama-states` on
the GPUs of their role (`INGOT_KING_GPUS`, `INGOT_CHALLENGER_GPUS`).

The validator's dedup bank, one OpenSearch index per competition
(`ingot_dedup-<family>-<quant>`, `-hash` for a hash dedup): `scripts/setup_opensearch.sh` starts
OpenSearch and waits until it is healthy; `--seed` then banks the genesis of every open
competition in its index (its file hash for a hash dedup; its fingerprint, on the GPU box, for a
full one), generating `INGOT_DEDUP_SECRET` in `.env` if it is empty. One competition:
`uv run --extra dedup scripts/seed_dedup_bank.py --family <family> --quant <quant>`.

## Opening a competition

Add its `[quants.<family>.<quant>]` block to `chain.toml` (genesis, limits, `kl_margin`,
`emission_share`), a `[teachers.<family>]` block for a new family, and its
`src/model_validation/families/<family>/` package. Then:

```bash
uv run scripts/pin_gguf.py qwen35_9b q2           # a gguf genesis: pin its header (once)
uv run scripts/pin_family.py qwen38_27b fp8       # a safetensors genesis: config and layout
uv run scripts/create_genesis.py --family qwen35_9b --quant q2    # its genesis king row
uv run --extra dedup scripts/seed_dedup_bank.py --family qwen35_9b --quant q2
```

`create_genesis.py` and `seed_dedup_bank.py` without flags do every open competition. Then list
the pair in `[competition] open` and restart every service together: each reads `chain.toml` once
at start. Waiting submissions of a pair that is no longer open end FAILED "closed" with their
attempt handed back.

## Website

```bash
uv run scripts/push_site.py                     # web/ to the site bucket (R2_SITE_BUCKET_NAME)
pm2 start pm2/ecosystem.dashboard.config.js     # keeps the bucket's api/ current: state.json, eval pages
uv run ingot-dashboard-preview                  # local preview on http://127.0.0.1:8000
```

## Mine

```bash
uv sync && cp .env.example_miners .env
uv run ingot register
uv run ingot check-model --family qwen35_9b --quant q2 --path ./model.gguf
uv run ingot submit-private --family qwen35_9b --quant q2 --path ./model.gguf
```

To work with a q2 model in PyTorch (load, train, pack, measure), see [`miner/ternary`](miner/ternary/README.md).
