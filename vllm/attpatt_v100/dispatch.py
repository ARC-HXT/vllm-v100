# SPDX-License-Identifier: Apache-2.0
"""Which kernel runs each part of a TRITON_ATTN batch on V100 (vllm/v1/attention/backends/triton_attn.py).  Pure
functions of the layer geometry and the batch, no CUDA, so the rules are unit-tested on the CPU job.

Two independent decisions (plan 2026-11-16 round 1 item 4; before, the prefill branch sat inside the decode condition
and so required G4, D128 and no window):
- decode_ok: the CUDA split / one-block decode kernel can serve the one-token rows (split kernel: 1 to 8 query heads
  per KV head, softcap allowed; one-block kernel: G = 4, no softcap; a compiled head dim, causal sliding window only
  with the split kernel, no alibi / sinks; plan 2026-11-16 round 2 items 7 and 9);
- prefill_ok: torch's cutlass memory-efficient attention (vllm/attpatt_v100/prefill_attention.py) can serve the prefill
  rows: causal, head dim in PREFILL_CUTLASS_HEAD_DIMS, full or causal sliding window, no softcap / alibi / sinks (it has
  no softcap: a softcap layer would be computed wrongly, silently).  The 1Cat flash-attention-v100 path keeps its old
  scope (decode_ok, D128, no window).
Layers with chunked attention (chunk_lookback != -1, e.g. rnj1: the stock kernel's chunk mask, not a sliding window)
are served by neither kernel.  Per-call conditions (fp16 KV, no fused output quantization, no multimodal prefix
ranges, no R-SWA) apply to both and are checked by the caller with call_ok.
- prefill_kernel: cutlass or Triton for the prefill rows of one batch, from the head dim, the window and the batch's
  longest query chunk (constants below; a batch is decided as a whole by its longest chunk); 'splitd' for full-attention
  D256 layers when 1Cat-vLLM's Split-D extension is built (vllm/attpatt_v100/prefill_attention.py then runs Split-D for
  the requests with at least SPLITD_MIN_QUERY query tokens and cutlass for the others)."""

# Rule constants.  Source: tools/v100_triton/prefill_attn_options.py <out> round1 (AttPatt repository), V100 GPU 6,
# 2026-11-16, output /home/arc/build/triton/impl-r1/work/logs/prefill_round1.json: one request of M query tokens at the
# end of L tokens (M = L = 8192, or M = 2048 ... 16 with L = 16384), ms per call, Triton / cutlass (cutlass includes
# the page gather); both errors equal the fp16 rounding of the fp32 reference in every case.
# - Short windows: D256 w512 Triton faster at every M (M = 8192: 2.27 / 2.61; M = 16: 0.21 / 0.37), D256 w1024 too
#   (3.92 / 4.15 ... 0.27 / 0.44); D128 w1024 (gemma-3-27b TP4, 8 q / 4 kv) cutlass from M = 2 x window on
#   (M = 8192: 2.25 / 1.59; M = 2048: 0.72 / 0.70; M = 1024: 0.47 / 0.52; M = 16: 0.20 / 0.37).  Longer windows
#   follow the full-attention rule (Mistral D128 w4096: cutlass from M = 128 on, 0.64 / 0.59; D256 w4096 about even
#   from M = 512 on).
# - Small chunks over a long history: cutlass pays the gather of the whole history, about 0.37 ms at D128.  Full
#   attention D128 (32 q / 8 kv and G7 28 q / 4 kv): M = 128 cutlass faster (2.09 / 1.56, 2.16 / 1.48), M = 64 Triton
#   (1.14 / 1.36, 1.13 / 1.34); D256 (16 q / 4 kv): M = 256 cutlass (4.24 / 3.40), M = 128 Triton (2.17 / 2.27);
#   D512 (8 q / 2 kv): cutlass at every M down to 16 (4.12 / 3.94).
# - Small head dims (same tool, argument small_d, V100 GPU 0, 2026-11-16, logs/prefill_small_d.json; cutlass error <=
#   Triton's everywhere): D96 (Phi-3-mini, 32 q / 32 kv) and D80 (Phi-2, 32 / 32) M = 128 cutlass (2.20 / 1.85,
#   2.16 / 1.79), M = 64 Triton (1.21 / 1.75, 1.23 / 1.62); D64 (Qwen2-0.5B, 14 q / 2 kv) M = 512 cutlass
#   (2.32 / 1.70), M = 256 Triton (1.54 / 1.62); M = L = 8192: 1.96x / 1.63x / 1.61x faster on cutlass.
# - Split-D (1Cat-vLLM's sm70 D256 kernel, vllm._attpatt_sm70_fa_C; AttPatt onecat/pp1/kernel-onecat-all.json, V100
#   GPU 7, 2026-11-16, Qwen3.5-9B heads 16 q / 4 kv, L = 16384, ms Split-D / Triton / cutlass): M = 8192 (= L) 12.01 (dense)
#   / 28.80 / 28.56, M = 2048 12.33 / 27.23 / 24.99, M = 256 1.99 / 4.24 / 3.40, M = 128 2.00 / 2.17 / 2.27, M = 64
#   2.01 / 1.72 / 2.29 (Triton faster); errors = fp16 rounding.  No sliding window (the kernel is full causal only).
SPLITD_MIN_QUERY = 128
PREFILL_SHORT_WINDOW = 1024  # windows up to this many tokens: Triton for D >= 256, and for M < 2 x window

# head dims with numeric tests (test_prefill_attention.py GEOMETRIES) and measured thresholds; other multiples of 8 stay
# on Triton until measured
PREFILL_CUTLASS_HEAD_DIMS = (64, 80, 96, 128, 256, 512)
_MIN_CUTLASS_QUERY = {64: 512, 80: 128, 96: 128, 128: 128, 256: 256, 512: 1}
# Bidirectional encoder attention (e.g. LLaDA / Dream DLM) has zero KV-page gather overhead, so CUTLASS tensor cores
# beat stock Triton FFMA (~2.5-3 TFLOP/s on sm70) starting at shorter query lengths.
_MIN_ENCODER_CUTLASS_QUERY = {64: 128, 80: 64, 96: 64, 128: 64, 256: 64, 512: 1}


def _min_cutlass_query(head_dim):
    """chunks with fewer query tokens than this run on Triton"""
    return _MIN_CUTLASS_QUERY[head_dim]


def _min_encoder_cutlass_query(head_dim):
    """bidirectional encoder batches with max_query_len below this stay on Triton"""
    return _MIN_ENCODER_CUTLASS_QUERY[head_dim]


def window_tokens(sliding_window):
    """vLLM (left, right) sliding window -> tokens attended including the query itself (0 = full attention);
    None when the window is not a causal sliding window (left, 0)"""
    left, right = sliding_window
    if (left, right) == (-1, -1):
        return 0
    if right != 0 or left < 0:
        return None
    return left + 1


def decode_ok(*, num_q_heads, num_kv_heads, head_dim, sliding_window, softcap, alibi, sinks, decode_dims,
              split_kernel, chunk_lookback=-1, decode_groups=(4,), decode_softcap=False):
    """decode_groups: query heads per KV head the kernel serves (split kernel 1-8, padded to a G template; one-block
    kernel and the QK-group-1 rollback 4); decode_softcap: whether it applies a logit softcap (split kernel)"""
    w = window_tokens(sliding_window)
    return (w is not None and (w == 0 or split_kernel) and (not softcap or decode_softcap) and not alibi
            and not sinks and chunk_lookback == -1 and head_dim in decode_dims and num_kv_heads > 0
            and num_q_heads % num_kv_heads == 0 and num_q_heads // num_kv_heads in decode_groups)


def prefill_ok(*, kind, head_dim, sliding_window, softcap, alibi, sinks, decode, chunk_lookback=-1):
    """kind: 'cutlass' (ATTPATT_V100_PREFILL=2) or 'flash' (=1); decode: decode_ok of the layer"""
    w = window_tokens(sliding_window)
    if chunk_lookback != -1:
        return False
    if kind == "flash":
        return decode and head_dim == 128 and w == 0
    return (w is not None and head_dim in PREFILL_CUTLASS_HEAD_DIMS and not softcap and not alibi
            and not sinks)


def call_ok(*, kv_fp16, output_scale, mm_prefix, rswa, chunk_lookback=-1, kv_bf16=False):
    return ((kv_fp16 or kv_bf16) and output_scale is None and mm_prefix is None and rswa is None
            and chunk_lookback == -1)


def prefill_kernel(*, kind, head_dim, sliding_window, max_query_len, splitd=False):
    """'cutlass', 'splitd' or 'triton' for the prefill rows of a batch whose layer is prefill_ok; the window / chunk rules
    were measured for the cutlass path and apply to it only (kind 'flash' keeps its own scope, prefill_ok); splitd:
    whether the Split-D extension is available"""
    if kind != "cutlass":
        return kind
    w = window_tokens(sliding_window)
    if splitd and head_dim == 256 and not w and max_query_len >= SPLITD_MIN_QUERY:
        return "splitd"
    if w and w <= PREFILL_SHORT_WINDOW and (head_dim >= 256 or max_query_len < 2 * w):
        return "triton"
    if max_query_len < _min_cutlass_query(head_dim):
        return "triton"
    return "cutlass"


def encoder_prefill_ok(*, num_q_heads, num_kv_heads, head_dim, sliding_window, softcap, alibi, sinks,
                       chunk_lookback=-1):
    """Whether full bidirectional encoder attention (no KV cache, e.g. LLaDA / Dream DLM) can run on torch's sm70
    cutlass memory-efficient attention (custom_mask_type=0)."""
    return (tuple(sliding_window) == (-1, -1) and head_dim in PREFILL_CUTLASS_HEAD_DIMS and not softcap
            and not alibi and not sinks and chunk_lookback == -1 and num_kv_heads > 0
            and num_q_heads % num_kv_heads == 0)


def encoder_prefill_kernel(*, head_dim, max_query_len):
    """'cutlass' or 'triton' for bidirectional encoder attention on an eligible layer."""
    if max_query_len < _min_encoder_cutlass_query(head_dim):
        return "triton"
    return "cutlass"


BF16_PREFILL_HEAD_DIMS = (128, 256, 512)
BF16_BIDIR_HEAD_DIMS = (128,)


def bf16_prefill_ok(
    *,
    num_q_heads,
    num_kv_heads,
    head_dim,
    sliding_window,
    softcap,
    alibi,
    sinks,
    causal=True,
    max_query_len=2,
    chunk_lookback=-1,
):
    """Whether SM70 native BF16 sw_prefill_bf16 can serve causal prefill rows.

    Args:
        num_q_heads: Query head count.
        num_kv_heads: KV head count.
        head_dim: Head dimension (supports 128, 256, 512).
        sliding_window: vLLM (left, right) sliding window tuple.
        softcap: Logit softcap (0/None or positive float; supported natively).
        alibi: Whether ALiBi slopes are active.
        sinks: Whether attention sinks are active.
        causal: Whether attention mask is causal.
        max_query_len: Longest query sequence length in the batch.
        chunk_lookback: Chunked attention lookback (-1 when disabled).

    Returns:
        True iff sw_prefill_bf16 supports the layer and batch geometry.

    """
    _ = softcap  # Softcap (0 or > 0) is supported natively in sw_prefill_bf16.
    w = window_tokens(sliding_window)
    return (
        causal is True
        and max_query_len >= 2
        and w is not None
        and head_dim in BF16_PREFILL_HEAD_DIMS
        and not alibi
        and not sinks
        and chunk_lookback == -1
        and num_kv_heads > 0
        and num_q_heads > 0
        and num_q_heads % num_kv_heads == 0
    )


def bf16_bidir_ok(
    *,
    num_q_heads,
    num_kv_heads,
    head_dim,
    sliding_window,
    softcap,
    alibi,
    sinks,
    chunk_lookback=-1,
):
    """Whether SM70 native BF16 bidir_attn_d128_bf16 can serve encoder attention.

    Args:
        num_q_heads: Query head count.
        num_kv_heads: KV head count.
        head_dim: Head dimension (supports 128).
        sliding_window: vLLM (left, right) sliding window tuple.
        softcap: Logit softcap (must be 0/None).
        alibi: Whether ALiBi slopes are active.
        sinks: Whether attention sinks are active.
        chunk_lookback: Chunked attention lookback (-1 when disabled).

    Returns:
        True iff bidir_attn_d128_bf16 supports the encoder layer geometry.

    """
    return (
        tuple(sliding_window) == (-1, -1)
        and head_dim in BF16_BIDIR_HEAD_DIMS
        and not softcap
        and not alibi
        and not sinks
        and chunk_lookback == -1
        and num_kv_heads > 0
        and num_q_heads > 0
        and num_q_heads % num_kv_heads == 0
    )
