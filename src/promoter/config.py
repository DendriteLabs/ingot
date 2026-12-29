LEASE_S = 3600
MAX_ATTEMPTS = 3
IDLE_S = 5.0
KEEP_KINGS = 1  # downloaded kings kept on disk per pair, newest first
# mlx_error of a king stored otherwise than genesis: the MLX template does not hold it
NO_MLX_PACK = "not ternary like genesis: no MLX pack"
# DFlash 2 drafter per family, linked from gguf king cards: (repo, recommended file)
DRAFTERS = {"qwen38_27b": ("dendriteholdings/Ingot-27B-DFlash2", "Ingot-27B-DFlash2-Q8_0.gguf")}
MLX_DRAFTERS = {"qwen38_27b": "dendriteholdings/Ingot-27B-DFlash2-MLX"}
SERVE_FLAGS = dict.fromkeys(("qwen4_35b", "affine_35b"), "--spec-type ngram-mod")
