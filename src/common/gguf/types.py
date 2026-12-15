"""The ggml tensor types we accept, id -> (name, block_elems, block_bytes). PQ2_0 is the
PrismML fork's group-128 2-bit type: one fp16 scale and 32 bytes of 2-bit codes per 128
weights (ggml/src/ggml-common.h block_pq2_0, branch `prism`). STOCK are llama.cpp's own block
types, read through gguf-py (common.gguf.dequant.stock). MATMUL are the types a weight matrix
may be stored as where the miner chooses: the ones the fork's CUDA kernels multiply
(ggml-cuda.cu, GGML_OP_MUL_MAT), so not PT3_0, which only a table read by rows uses."""

from __future__ import annotations

from typing import NamedTuple


class GgmlType(NamedTuple):
    name: str
    block_elems: int
    block_bytes: int


F32 = 0
F16 = 1
Q8_0 = 8
BF16 = 30
PQ2_0 = 142
PT3_0 = 146

# llama.cpp's block types by ggml id (ggml.h, gguf-py GGML_QUANT_SIZES)
STOCK: dict[int, GgmlType] = {
    2: GgmlType("Q4_0", 32, 18),
    3: GgmlType("Q4_1", 32, 20),
    6: GgmlType("Q5_0", 32, 22),
    7: GgmlType("Q5_1", 32, 24),
    10: GgmlType("Q2_K", 256, 84),
    11: GgmlType("Q3_K", 256, 110),
    12: GgmlType("Q4_K", 256, 144),
    13: GgmlType("Q5_K", 256, 176),
    14: GgmlType("Q6_K", 256, 210),
    16: GgmlType("IQ2_XXS", 256, 66),
    17: GgmlType("IQ2_XS", 256, 74),
    18: GgmlType("IQ3_XXS", 256, 98),
    19: GgmlType("IQ1_S", 256, 50),
    20: GgmlType("IQ4_NL", 32, 18),
    21: GgmlType("IQ3_S", 256, 110),
    22: GgmlType("IQ2_S", 256, 82),
    23: GgmlType("IQ4_XS", 256, 136),
    29: GgmlType("IQ1_M", 256, 56),
}

TYPES: dict[int, GgmlType] = {
    F32: GgmlType("F32", 1, 4),
    F16: GgmlType("F16", 1, 2),
    Q8_0: GgmlType("Q8_0", 32, 34),
    BF16: GgmlType("BF16", 1, 2),
    PQ2_0: GgmlType("PQ2_0", 128, 34),
    PT3_0: GgmlType("PT3_0", 128, 50),
    **STOCK,
}

# Block types: byte offset of the block's fp16 scale d (block_q8_0 and block_pq2_0 both start
# with it), and the largest |code| a weight is d times: Q8_0's int8 reaches -128, PQ2_0's ternary
# codes ±1 (its code 3, +2, is ternary no more: validation counts it where it allows it), PT3_0's
# the largest entry of the fork's
# trellis table. A new block type adds both here, and its dequantizer in dequant.py where its
# values are read (PT3_0's are not: only the n-gram table uses it).
SCALE_AT = {Q8_0: 0, PQ2_0: 0, PT3_0: 0}
MAX_CODE = {Q8_0: 128, PQ2_0: 1, PT3_0: 3.6689174175262451}

MATMUL = frozenset({F32, F16, BF16, Q8_0, PQ2_0, *STOCK})
