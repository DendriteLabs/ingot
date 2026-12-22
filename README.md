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

### Daily batch

The central box rents the eval box for one day's work and removes it again:

```bash
pm2 start pm2/ecosystem.eval-batch.config.js   # central box: the lium CLI, LIUM_API_KEY in .env
```

At `BATCH_HOUR_UTC` (10:00), if a submission that arrived before then waits, `ingot-eval-batch`
rents the cheapest secure 8-GPU node Lium offers, hands it this checkout's `HEAD` and a `.env`,
and starts `scripts/eval_batch_pod.sh` there: the two setup scripts above, then validation, dedup
and `ingot-eval-service --drain`, the eval service that exits once nothing in the pipeline is
unfinished. Postgres and the dedup bank stay on the central box and reach the pod through an SSH
tunnel the service keeps up; validation and dedup run on the pod because a queued model stays
on the disk of the box that validated it. When the script ends the pod is removed and its log
kept in `INGOT_ARTIFACTS_DIR/batches/`. `eval_batches` has a row per rent: `state`, `error`,
`price`, `rented_at`, `removed_at`. The node, the limits and the watchdogs are
`src/eval_batch/config.py`.

Nothing is rented while another evaluator touches the queue (an `eval_service` worker with a
recent heartbeat, a live eval lease) or a win waits for the promoter, so the service can be
started beside an always-on eval box and takes over when that box's services stop. A pod is
given up when Lium reports it dead or stops listing it, when its script fails, when its eval
service has claimed nothing for `STALL_S`, or at `MAX_BATCH_S`. What its workers held goes back
to the queue with the attempt handed back, and the day tries again, `MAX_RENTALS` rents at most.
Lium itself removes every pod `POD_TTL_H` after its rent, whatever becomes of this service.

Every eval box installs the packages `scripts/eval_box_constraints.txt` pins, so two days'
boxes run the same code. After a deliberate upgrade on a box whose evals you trust, write the
file again: `uv pip freeze --python .venv/bin/python --exclude-editable`.

The validator's dedup bank, one OpenSearch index per competition
(`ingot_dedup-<family>-<quant>`, `-hash` for a hash dedup), runs on the central box, where it
outlives the rented eval box: `scripts/setup_opensearch.sh` starts OpenSearch and waits until it
is healthy; `--seed` then banks the genesis of every open competition in its index (its file hash
for a hash dedup; its fingerprint, on the GPU box, for a full one), generating
`INGOT_DEDUP_SECRET` in `.env` if it is empty. One competition:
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
