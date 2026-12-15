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

# Block types, how large a weight can get: at most MAX_CODE x |d| + MAX_MIN x |dmin|, d the block's
# fp16 scale at byte SCALE_AT and dmin its fp16 minimum at byte MIN_AT (the types that have one).
# Every other field of a block is an integer code of a bounded range, so these two fp16 values alone
# tell whether every weight is finite and how large it can be, without decoding any. IQ1_M keeps its
# d in the top nibbles of its four uint16 sub-block scales (SCALE_AT None; IQ1M_SCALES is where).
# The bounds, from the decoders (ggml-quants.c, gguf-py): Q8_0 int8 to -128; PQ2_0 ternary +-1 (its
# code 3, +2, counts where validation allows it); PT3_0 the largest entry of the fork's trellis
# table; Q4_0/Q5_0 codes -8..7 / -16..15; Q4_1/Q5_1 0..15 / 0..31 plus the minimum; Q2_K 4-bit
# sub-scales x 2-bit codes, 4-bit sub-minimums; Q3_K 6-bit signed sub-scales x codes -4..3;
# Q4_K/Q5_K 6-bit sub-scales x 4/5-bit codes, 6-bit sub-minimums; Q6_K int8 sub-scales x codes
# -32..31; IQ2_*
# (0.5 + 15) / 4 x the grid's 43; IQ3_XXS (0.5 + 15) / 2 x 62; IQ3_S (1 + 2 x 15) x 15; IQ1_S/IQ1_M
# (2 x 7 + 1) x (1 + 1/8); IQ4_NL the table's 127; IQ4_XS 6-bit signed sub-scales (-32) x 127.
# A new block type adds its entries here; tests/test_gguf_checks.py decodes random blocks of every
# type and holds the decoded values to these bounds.
SCALE_AT: dict[int, int | None] = {
    Q8_0: 0,
    PQ2_0: 0,
    PT3_0: 0,
    2: 0,  # Q4_0
    3: 0,  # Q4_1
    6: 0,  # Q5_0
    7: 0,  # Q5_1
    10: 80,  # Q2_K
    11: 108,  # Q3_K
    12: 0,  # Q4_K
    13: 0,  # Q5_K
    14: 208,  # Q6_K
    16: 0,  # IQ2_XXS
    17: 0,  # IQ2_XS
    18: 0,  # IQ3_XXS
    19: 0,  # IQ1_S
    20: 0,  # IQ4_NL
    21: 0,  # IQ3_S
    22: 0,  # IQ2_S
    23: 0,  # IQ4_XS
    29: None,  # IQ1_M
}
MAX_CODE: dict[int, float] = {
    Q8_0: 128,
    PQ2_0: 1,
    PT3_0: 3.6689174175262451,
    2: 8,
    3: 15,
    6: 16,
    7: 31,
    10: 45,
    11: 128,
    12: 945,
    13: 1953,
    14: 4096,
    16: 166.625,
    17: 166.625,
    18: 480.5,
    19: 16.875,
    20: 127,
    21: 465,
    22: 166.625,
    23: 4064,
    29: 16.875,
}
MIN_AT = {3: 2, 7: 2, 10: 82, 12: 2, 13: 2}
MAX_MIN = {3: 1, 7: 1, 10: 15, 12: 63, 13: 63}
IQ1M_SCALES = 48

MATMUL = frozenset({F32, F16, BF16, Q8_0, PQ2_0, *STOCK})
