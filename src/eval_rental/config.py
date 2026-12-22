"""Demand, safety limits and layout of an eight-GPU rental."""

POLL_S = 5
UPLOAD_IDLE_S = 120
COOLDOWN_S = 300
# The box the evals are fitted to (eval_service.config's memory tables): this GPU, this many.
GPU = "RTXPRO6000"
GPU_COUNT = 8
# Lium's PyTorch 2.12, CUDA 13.0.2 devel image (`lium templates`): nvcc for scripts/build_llama.sh.
TEMPLATE = "8685d8c3-b4ca-450a-8b95-7ad1f56c9d52"
# Keep the three teachers on the same node.
TIER = "secure"
MAX_PRICE_PER_GPU_HOUR = 2.0
MAX_HOURLY_USD = MAX_PRICE_PER_GPU_HOUR * GPU_COUNT
SERVICES = ["model_validation", "model_dedup", "eval_service"]
MIN_DOWNLOAD_MBPS = 500
MIN_DISK_GB = 600
# how long `lium up` may take to hand over a pod that answers ssh
RENT_S = 1800
# Lium removes the pod this long after the rent whatever becomes of this service.
POD_TTL_H = 36
# Leave time to drain ahead of provider termination.
DRAIN_S = 32 * 3600
STALL_S = 3 * 3600
# A rented pod missing from Lium's list is gone only once it has been missing this long.
GONE_S = 300
MAX_FAILURES_PER_HOUR = 3
MAX_RENTS_PER_HOUR = 6
RECONCILE_S = 30

POD_NAME = "ingot-eval"
POD_REPO = "/root/ingot"
POD_RUN = "/root/ingot-run"
# The pod's local storage and GPU assignments.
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
