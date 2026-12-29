# The commit of the Dendrite llama.cpp fork (DendriteLabs/llama.cpp, PrismML's fork plus our
# changes) that runs q2 (gguf) models: llama-prism is checked out here, so a bump moves both
# together.
LLAMA_CPP_COMMIT = "40e2018879d328e41cb0695ecaa862755172612c"
# A gguf model reads the teacher's answer in llama-states (scripts/build_llama.sh builds both),
# LLAMA_PER_GPU processes per GPU, each one request at a time, in passes of LLAMA_BATCH tokens.
LLAMA_STATES = "build/llama_states/llama-states"
LLAMA_BATCH = 2048
# llama-states processes per GPU per role: a read mostly writes its states file, so several
# share a GPU
LLAMA_PER_GPU = 6
LLAMA_PER_GPU_BY_FAMILY = {"qwen38_27b": 5, "qwen4_35b": 5, "qwen35_9b": 8}
# Fewer start when a file's processes would not fit their GPU beside the comparison
# (servers.llama_fit), counting for each what it holds there besides its weights: the family's
# longest context's cache, compute buffers and its CUDA context.
GIB = 1 << 30
LLAMA_PROCESS_BYTES = {"qwen38_27b": 7 * GIB, "qwen4_35b": 6 * GIB, "qwen35_9b": 4 * GIB}
LLAMA_PROCESS_DEFAULT_BYTES = 8 * GIB
# Beside the comparison's three heads on each reader GPU (metrics.heads): its CUDA context and
# working memory.
COMPARE_WORK_BYTES = 2 * GIB
# Left free on a reader GPU once its llama-states processes and the comparison are counted.
LLAMA_GPU_MARGIN_BYTES = 2 * GIB
# KV cache a teacher's vLLM server holds, by a name in its model's path, pinned instead of what
# --gpu-memory-utilization leaves: an eval of a large teacher is bound by how many of its answers
# fit in the cache at once. The rest of the GPU must still hold the server's peak activations.
TEACHER_KV_CACHE_BYTES = {"Qwen3.8-27B": 24 * GIB, "Muse-Glimmer-1.5-30B": 22 * GIB}
VLLM_FLAGS_BY_ARCH = {
    "Qwen4MoeForConditionalGeneration": ["--engram-config", '{"disk_offload": true}'],
}
# A read that takes longer than LLAMA_READ_S plus LLAMA_S_PER_1K per thousand tokens is a hung
# process: it is stopped and blamed on its GPU's model.
LLAMA_READ_S = 120
LLAMA_S_PER_1K = 10

LEASE_S = 4 * 3600
MAX_ATTEMPTS = 3
IDLE_S = 5.0
# A king whose server failed this many evals in a row is reported as broken; its challengers
# still go back in line without spending an attempt.
KING_FAILURES_ALERT = 3
# An eval's time from its start to its scores. Projected or found past it, the eval logs an error
# and records an event on its submission, and runs on.
EVAL_BUDGET_S = 45 * 60
# A projection needs this share of the samples done.
BUDGET_MIN_DONE_SHARE = 0.05

# The development JSONL's draw per domain (no Parquet corpus configured).
SAMPLES_PER_DOMAIN = 40
# An eval's samples per family, and each domain's share of them in percent. A domain at 0 is not
# drawn; one the corpus holds and the family's table does not name is not drawn either.
DRAW_SIZE = {"qwen38_27b": 800, "qwen35_9b": 1760, "qwen4_35b": 800}
DOMAIN_SHARES = {
    "qwen38_27b": {
        "function_calling": 17.5,
        "policy_tool_use": 17.5,
        "instruction_following": 5,
        "long_context": 5,
        "date_time": 2.5,
        "math": 2.5,
        "knowledge": 2.5,
        "science_hard": 10,
        "competitive_coding": 0,
        "reasoning": 7.5,
        "terminal": 20,
        "swe": 10,
    },
    "qwen35_9b": {
        "function_calling": 12.5,
        "policy_tool_use": 10,
        "instruction_following": 10,
        "long_context": 10,
        "date_time": 10,
        "math": 8.75,
        "knowledge": 8.75,
        "science_hard": 10,
        "competitive_coding": 2.5,
        "reasoning": 7.5,
        "terminal": 5,
        "swe": 5,
    },
    "qwen4_35b": {
        "function_calling": 15,
        "policy_tool_use": 17.5,
        "instruction_following": 7.5,
        "long_context": 15,
        "date_time": 2.5,
        "math": 2.5,
        "knowledge": 2.5,
        "science_hard": 15,
        "competitive_coding": 0,
        "reasoning": 10,
        "terminal": 7.5,
        "swe": 5,
    },
}
# The corpus's `line` value of rows only this family draws; a row of another family's line is
# left out, any other row (no value, no column) is everyone's.
LINE = {"qwen38_27b": "27b", "qwen35_9b": "9b", "qwen4_35b": "35b"}
# In a table of strata: every stratum of the domain (LATE_CUT, LONG_STRATA); in a weight table,
# the strata no other key matches.
ALL = REST = "*"
# A domain's whole weight table: each stratum weighs its row count.
BY_ROWS = "rows"
# Shares of a domain's draw per stratum (the row's `language`), relative within the table. A key
# is a stratum or a glob of strata, the first match in table order counts, and the strata a key
# matches share its weight evenly. A stratum no key matches weighs the mean of the matched ones.
# A domain without a table splits evenly.
_TERMINAL = {"rollout": 30, "long": 20, "science": 20, "fix": 20, "help": 10}
_FUNCTION_CALLING = {
    "multi_turn": 60,
    "irrelevance": 15,
    "single": 10,
    "parallel": 10,
    "multilingual": 5,
}
_INSTRUCTION_FOLLOWING = {"c1": 40, "c2_3": 40, REST: 20}
# the four-option strata, the benchmark's form, before the rest
_SCIENCE_HARD = {"*_mc4": 60, REST: 40}
STRATUM_WEIGHTS = {
    "qwen38_27b": {
        "function_calling": _FUNCTION_CALLING,
        "policy_tool_use": {
            "kb_agent": 2.02,
            "policy_chat": 16.71,
            "workflow": 8.56,
            "workflow_long": 0.22,
        },
        "instruction_following": _INSTRUCTION_FOLLOWING,
        "long_context": {
            "chat_history": 7.63,
            "doc_qa": 7.63,
            "inbox_digest": 7.63,
            "mc_code_repo": 5.73,
            "mc_code_repo_long": 7.34,
            "mc_dialogue": 5.73,
            "mc_financial": 5.73,
            "mc_financial_long": 6.92,
            "mc_many_shot": 5.73,
            "mc_many_shot_long": 4.29,
            "mc_multi_doc": 5.73,
            "mc_single_doc": 5.73,
            "mc_table": 5.73,
            "mc_user_guide": 5.73,
            "mc_user_guide_long": 5.12,
            "summarise_extract": 7.63,
        },
        "date_time": {"chain_*": 75, REST: 25},
        "science_hard": {
            "bio_mc4": 12.81,
            "bio_open": 8.72,
            "chem_longctx": 8.72,
            "chem_mc4": 21.8,
            "chem_open": 8.72,
            "grad_mc10": 8.72,
            "phys_mc4": 21.8,
            "phys_open": 8.72,
        },
        "terminal": {
            "fix": 28.06,
            "help": 14.03,
            "long": 17.79,
            "rollout": 20.12,
            "science": 20,
        },
        "swe": BY_ROWS,
    },
    "qwen35_9b": {
        "function_calling": {
            "irrelevance": 15.22,
            "multi_turn": 60.88,
            "multilingual": 3.6,
            "parallel": 10.15,
            "single": 10.15,
        },
        "policy_tool_use": {"kb_agent": 1.48, "policy_chat": 19.75, "workflow": 6.27},
        "instruction_following": {"c1": 35.07, "c2_3": 42.88, "c4_5": 11.02, "multi_turn": 11.02},
        "long_context": BY_ROWS,
        "date_time": {
            "business_recurring": 5.3,
            "chain_business": 12.92,
            "chain_calendar": 12.92,
            "chain_duration": 12.92,
            "chain_recurring": 12.92,
            "chain_timezone": 12.92,
            "chain_weekday": 12.92,
            "date_arithmetic": 5.3,
            "durations": 5.19,
            "scheduling": 2.22,
            "timezones_dst": 4.5,
        },
        "math": {
            "ar": 15.81,
            "de": 9.34,
            "en": 15.81,
            "ja": 15.81,
            "other": 15.81,
            "ru": 11.59,
            "zh": 15.81,
        },
        "science_hard": {
            "bio_mc4": 6.41,
            "bio_open": 11.12,
            "chem_longctx": 7.21,
            "chem_mc4": 19.79,
            "chem_open": 11.12,
            "grad_mc10": 11.12,
            "phys_mc4": 22.11,
            "phys_open": 11.12,
        },
        "competitive_coding": {
            "atcoder_style": 12.14,
            "func_leetcode": 14.64,
            "func_other": 14.64,
            "stdin_easy": 14.64,
            "stdin_hard": 14.64,
            "stdin_medium": 14.64,
            "stdin_synthetic": 14.64,
        },
        "terminal": {
            "fix": 39.29,
            "help": 19.65,
            "long": 9.89,
            "rollout": 11.18,
            "science": 20,
        },
        "swe": BY_ROWS,
    },
}
STRATUM_WEIGHTS["qwen4_35b"] = STRATUM_WEIGHTS["qwen38_27b"]
# Long agent runs, by domain and strata: cut later in the run (dataset._cut).
LATE_CUT = {"swe": ALL, "terminal": ALL}
# Threads a draw renders its long candidates with, and the corpus is read with at startup.
DRAW_THREADS = 32
# A win needs the challenger closer to the teacher on KL by this share of the king's own KL in
# that eval.

# One vLLM server per GPU. The comparison math runs on the king's and the challenger's GPUs, whose
# servers leave room for it (an lm_head copy and a few GiB of work space). The teacher's share
# leaves room for vLLM's start-up peak above it and the eval service's own CUDA context on GPU 0.
MEMORY_SHARE = {"teacher": 0.92, "king": 0.65, "challenger": 0.65}
# How long a scheduled teacher's head is taken as read before its schedule is fetched again.
SCHEDULE_TTL_S = 600.0
# Of a server's KV cache that admitted requests may book, and the share its live usage (vLLM's
# kv_cache_usage_perc, polled every KV_USAGE_POLL_S) may reach before the next request waits:
# answers run past their booking, and a cache that fills preempts, which ends the eval (run.py).
ADMISSION_SHARE = 0.90
KV_USAGE_ADMIT = 0.80
KV_USAGE_POLL_S = 3.0
BASE_PORT = 9100
SERVER_START_S = 3600
# A vLLM server that comes up with fewer KV cache blocks than this share of the most the same
# model and length got on its GPU before is restarted once; a second short start is logged as an
# error and kept.
KV_MIN_SHARE = 0.9
# Before servers start, the page cache is dropped when the box stalls on memory (the share of
# time every task waited on it, /proc/pressure/memory full avg10, in percent) or has less than
# FREE_MEMORY_SHARE of it free: loading weights would wait on reclaim and compaction.
MEMORY_STALL_PCT = 10.0
FREE_MEMORY_SHARE = 0.005
# Between evals the box's GPUs may be lent out (benchmarks). Before a role's servers start, whatever
# else holds memory on its GPUs is killed, until they stay clear this long after the last kill: a
# guest's supervisor may start it again.
GPUS_CLEAR_S = 60
# The hidden states the servers write per token: the last block's, which gives the next-token
# log-probs.

MAX_TOKENS = 4096
# every domain of DOMAIN_SHARES is named, so none takes the default unseen
DOMAIN_MAX_TOKENS = {
    "function_calling": 4096,
    "policy_tool_use": 4096,
    "instruction_following": 12288,
    "long_context": 4096,
    "date_time": 8192,
    "math": 8192,
    "knowledge": 8192,
    "science_hard": 12288,
    "competitive_coding": 8192,
    "reasoning": 12288,
    "terminal": 4096,
    "swe": 4096,
}
# What a teacher request books in its server's KV cache: the prompt plus this many answer tokens
# for its domain, times BOOKED_MARGIN, instead of the whole budget the answer may still run to.
# Answers that together outgrow the cache are preempted by vLLM, which ends the eval (run.py).
# The teacher's measured mean answer per domain; a domain not measured books its whole budget.
EXPECTED_ANSWER_TOKENS = {
    "qwen38_27b": {
        "function_calling": 460,
        "policy_tool_use": 630,
        "instruction_following": 2760,
        "long_context": 2110,
        "math": 3260,
        "science_hard": 5880,
        "reasoning": 2260,
        "terminal": 1300,
        "swe": 930,
    },
    "qwen35_9b": {
        "function_calling": 320,
        "policy_tool_use": 370,
        "instruction_following": 6730,
        "long_context": 2970,
        "math": 4600,
        "science_hard": 9780,
        "reasoning": 7960,
        "terminal": 500,
        "swe": 290,
    },
}
BOOKED_MARGIN = 1.5
# how often a running eval looks at its servers' preemption counters
PREEMPTION_POLL_S = 15.0
# A request that has generated for longer than its booked answer tokens take at the fastest
# decode step may have outrun its booking: from then on it books its whole budget.
REBOOK_STEP_S = 0.046
# prompt and answer together; the draw passes over prompts that leave less than the answer budget
MAX_MODEL_LEN = 36864
# A family's long strata (domain -> strata, or ALL) may run to its LONG_MODEL_LEN instead. Naming
# a stratum here also starts that family's servers at the long length.
LONG_MODEL_LEN = {"qwen38_27b": 65536}
LONG_STRATA: dict[str, dict[str, frozenset[str] | str]] = {
    "qwen38_27b": {
        "long_context": frozenset(
            {"mc_code_repo_long", "mc_financial_long", "mc_many_shot_long", "mc_user_guide_long"}
        ),
        "policy_tool_use": frozenset({"workflow_long"}),
    },
}
MAX_BYTES_PER_TOKEN = 8
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
# Samples in flight. Each server's share is bounded by its cache (_hold) and --max-num-seqs.
WORKERS = 800
# The next eval's samples are answered ahead (run.Prefetch) on a teacher server only while
# nothing of the running eval generates there, so a prefetch never slows the eval down. The
# answers' state files wait in /dev/shm.
# A sample that fails is left out and the eval goes on. More than this share of the draw is a
# broken eval, or a model failing on purpose to shed hard prompts, and ends the eval.
MAX_FAILED_SHARE = 0.0125
PROGRESS_CHUNKS = 20  # how often a running eval writes samples_done for the dashboard
# A state file no eval fetched in this long was abandoned (its eval died); the teacher server
# and the eval service sweep such files, /dev/shm being RAM.
STATES_TTL_S = 3600
# of /dev/shm that written state files and the promises of requests in flight may fill
SHM_SHARE = 0.9
# how often the teacher server touches its workers row
TEACHER_HEARTBEAT_S = 30
# how often a running eval logs its per-stage timings (eval_service.timing)
TIMING_REPORT_S = 60.0

# A family drawn, sized and served like another: a further-trained model of its architecture, or
# a model of its size.
LIKE = {"affine_9b": "qwen35_9b", "affine_35b": "qwen4_35b", "muse_30b": "qwen38_27b"}
_BY_FAMILY: list[dict] = [
    LLAMA_PER_GPU_BY_FAMILY,
    LLAMA_PROCESS_BYTES,
    DRAW_SIZE,
    DOMAIN_SHARES,
    LINE,
    STRATUM_WEIGHTS,
    EXPECTED_ANSWER_TOKENS,
    LONG_MODEL_LEN,
    LONG_STRATA,
]
for _table in _BY_FAMILY:
    for _family, _like in LIKE.items():
        if _like in _table:
            _table[_family] = _table[_like]
