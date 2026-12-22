"""The daily batch: when it starts, the box it rents and how long that box may live."""

# The hour (UTC) a day's batch starts. It evaluates what arrived before it and whatever arrives
# while it runs; the rest waits for the next day's.
BATCH_HOUR_UTC = 10
# The box the evals are fitted to (eval_service.config's memory tables): this GPU, this many.
GPU = "RTXPRO6000"
GPU_COUNT = 8
# Lium's PyTorch 2.12, CUDA 13.0.2 devel image (`lium templates`): nvcc for scripts/build_llama.sh.
TEMPLATE = "8685d8c3-b4ca-450a-8b95-7ad1f56c9d52"
# A node that is not reclaimed mid-batch, fetches a teacher in minutes and holds all three.
TIER = "secure"
MAX_PRICE_PER_GPU_HOUR = 2.0
MIN_DOWNLOAD_MBPS = 500
MIN_DISK_GB = 600
# how long `lium up` may take to hand over a pod that answers ssh
RENT_S = 1800
# Lium removes the pod this long after the rent whatever becomes of this service.
POD_TTL_H = 36
# This service gives a batch up before that, so its claims go back to the queue: at this age,
MAX_BATCH_S = 34 * 3600
# or when the pod's eval service has claimed nothing for this long, which is more than its
# slowest eval and more than a cold box takes to build and reach its first.
STALL_S = 3 * 3600
# A rented pod missing from Lium's list is gone only once it has been missing this long.
GONE_S = 300
# Rents a day's batch may try, failed ones included. More would be a loop.
MAX_RENTALS = 3
IDLE_S = 30.0
# of the pod's log, kept on this box once the pod is gone
LOG_BYTES = 4_000_000

POD_NAME = "ingot-eval"
POD_REPO = "/root/ingot"
POD_RUN = "/root/ingot-batch"
# The pod's .env beside the secrets this box hands it (main.pod_env): where its data lives and
# which GPUs each role takes.
POD_ENV = {
    "INGOT_MODEL_CACHE_DIR": "/root/ingot-data/models",
    "INGOT_EVAL_WORK_DIR": "/root/ingot-data/eval",
    "INGOT_ARTIFACTS_DIR": "/root/ingot-data/artifacts",
    "INGOT_HF_CACHE_DIR": "/root/ingot-data/hf",
    "INGOT_HIDDEN_STATES_DIR": "/dev/shm/ingot-hidden-states",
    "INGOT_TEACHER_GPUS": "0,1,2,3",
    "INGOT_KING_GPUS": "4,5",
    "INGOT_CHALLENGER_GPUS": "6,7",
    "INGOT_DEDUP_DEVICE": "cuda:7",
}
