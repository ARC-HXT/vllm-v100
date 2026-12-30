# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-pass pure-FP32 argmax + online softmax confidence for DLM policies.

Dispatches to:
  1. SM70 native CUDA `dlm_argmax_conf` / `dlm_masked_lm_head_argmax_conf`
     (zero-spill, zero-JIT, zero-host-sync) on V100.
  2. Pure-FP32 Triton kernels on other CUDA GPUs (e.g. RTX 3090 / SM80+).
  3. Exact PyTorch fallback on CPU or when Triton is unavailable.
"""

import os

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

_TRITON_LM_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

if HAS_TRITON:
    _NEG_INF = tl.constexpr(float("-inf"))

    @triton.jit(do_not_specialize=["row_stride"])
    def _dlm_argmax_conf_triton_kernel(
        logits_ptr,
        argmax_ptr,
        conf_ptr,
        row_stride,
        vocab_size,
        MODE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base_ptr = logits_ptr + row * row_stride.to(tl.int64)

        m1 = tl.full((), _NEG_INF, dtype=tl.float32)
        m2 = tl.full((), _NEG_INF, dtype=tl.float32)
        i1 = tl.full((), 0, dtype=tl.int32)
        acc = tl.full((), 0.0, dtype=tl.float32)

        for start in range(0, vocab_size, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            in_bounds = offs < vocab_size
            raw = tl.load(base_ptr + offs, mask=in_bounds, other=_NEG_INF)
            x = raw.to(tl.float32)
            valid = in_bounds & (x > _NEG_INF)
            x_safe = tl.where(valid, x, _NEG_INF)

            c_max = tl.max(x_safe, axis=0)
            c_rel = tl.argmax(x_safe, axis=0)
            c_idx = start + c_rel.to(tl.int32)
            has_valid = c_max > _NEG_INF

            if MODE == 1:
                not_cidx = valid & (offs != c_idx)
                c_max2 = tl.max(tl.where(not_cidx, x, _NEG_INF), axis=0)
            else:
                c_max2 = _NEG_INF

            take_new = has_valid & ((c_max > m1) | ((c_max == m1) & (c_idx < i1)))
            if MODE == 1:
                m2_cand = tl.where(
                    take_new,
                    tl.maximum(m1, c_max2),
                    tl.maximum(m2, c_max),
                )
                m2 = tl.where(has_valid, m2_cand, m2)

            new_m1 = tl.where(has_valid & (c_max > m1), c_max, m1)
            need_rescale = has_valid & (c_max > m1) & (m1 > _NEG_INF)
            scale = tl.where(
                need_rescale,
                tl.exp(tl.where(need_rescale, m1 - new_m1, 0.0)),
                tl.where(has_valid & (c_max > m1), 0.0, 1.0),
            )
            acc = acc * scale
            m1 = new_m1
            i1 = tl.where(take_new, c_idx, i1)
            diff = tl.where(valid & (x_safe != m1), x_safe - m1, 0.0)
            acc = acc + tl.sum(tl.where(valid, tl.exp(diff), 0.0), axis=0)

        is_valid_row = (m1 > _NEG_INF) & (acc > 0.0)
        final_idx = tl.where(is_valid_row, i1, 0).to(tl.int64)
        if MODE == 0:
            conf = tl.where(is_valid_row, 1.0 / acc, 0.0)
        else:
            has_m2 = is_valid_row & (m2 > _NEG_INF)
            p2_rel = tl.where(
                has_m2,
                tl.exp(tl.where(has_m2 & (m2 != m1), m2 - m1, 0.0)),
                0.0,
            )
            conf = tl.where(is_valid_row, (1.0 - p2_rel) / acc, 0.0)

        tl.store(argmax_ptr + row, final_idx)
        tl.store(conf_ptr + row, conf)

    @triton.jit(do_not_specialize=["h_stride"])
    def _dlm_compact_gather_triton_kernel(
        hidden_ptr,
        hidden_rows_ptr,
        flat_idx_ptr,
        mask_i32_ptr,
        out_pos_ptr,
        compact_hidden_ptr,
        compact_flat_ptr,
        h_stride,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        idx = tl.program_id(0).to(tl.int64)
        if tl.load(mask_i32_ptr + idx) == 0:
            return
        dst = tl.load(out_pos_ptr + idx).to(tl.int64)
        src_row = tl.load(hidden_rows_ptr + idx).to(tl.int64)
        flat = tl.load(flat_idx_ptr + idx).to(tl.int64)
        tl.store(compact_flat_ptr + dst, flat)
        src_base = hidden_ptr + src_row * h_stride.to(tl.int64)
        dst_base = compact_hidden_ptr + dst * K
        for start in range(0, K, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            in_b = offs < K
            vals = tl.load(src_base + offs, mask=in_b, other=0.0)
            tl.store(dst_base + offs, vals, mask=in_b)

    @triton.jit
    def _dlm_lm_head_f32_triton_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        d_num_ptr,
        V_org,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        M = tl.load(d_num_ptr)
        if M <= 0:
            return
        m_tiles = (M + BLOCK_M - 1) // BLOCK_M
        n_tiles = (V_org + BLOCK_N - 1) // BLOCK_N
        pid = tl.program_id(0)
        if pid >= m_tiles * n_tiles:
            return
        GROUP_N: tl.constexpr = 8
        grp = GROUP_N * m_tiles
        g_id = pid // grp
        rem = pid % grp
        n0 = g_id * GROUP_N
        cur_w = tl.minimum(GROUP_N, n_tiles - n0)
        tn = n0 + (rem % cur_w)
        tm = rem // cur_w

        offs_m = tm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_mask = offs_m < M
        n_mask = offs_n < V_org

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        x_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
        w_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None]
        for k in range(0, K, BLOCK_K):
            k_mask = (k + offs_k) < K
            a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(w_ptrs, mask=n_mask[None, :] & k_mask[:, None], other=0.0)
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

        y_ptrs = (
            y_ptr
            + offs_m[:, None].to(tl.int64) * V_org.to(tl.int64)
            + offs_n[None, :]
        )
        tl.store(y_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _dlm_argmax_conf_masked_triton_kernel(
        logits_ptr,
        compact_flat_ptr,
        d_num_ptr,
        x0_flat_ptr,
        conf_flat_ptr,
        vocab_size,
        MODE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= tl.load(d_num_ptr):
            return
        row_i64 = row.to(tl.int64)
        base_ptr = logits_ptr + row_i64 * vocab_size.to(tl.int64)

        m1 = tl.full((), _NEG_INF, dtype=tl.float32)
        m2 = tl.full((), _NEG_INF, dtype=tl.float32)
        i1 = tl.full((), 0, dtype=tl.int32)
        acc = tl.full((), 0.0, dtype=tl.float32)

        for start in range(0, vocab_size, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            in_bounds = offs < vocab_size
            x = tl.load(base_ptr + offs, mask=in_bounds, other=_NEG_INF).to(
                tl.float32
            )
            valid = in_bounds & (x > _NEG_INF)
            x_safe = tl.where(valid, x, _NEG_INF)

            c_max = tl.max(x_safe, axis=0)
            c_rel = tl.argmax(x_safe, axis=0)
            c_idx = start + c_rel.to(tl.int32)
            has_valid = c_max > _NEG_INF

            if MODE == 1:
                not_cidx = valid & (offs != c_idx)
                c_max2 = tl.max(tl.where(not_cidx, x, _NEG_INF), axis=0)
            else:
                c_max2 = _NEG_INF

            take_new = has_valid & ((c_max > m1) | ((c_max == m1) & (c_idx < i1)))
            if MODE == 1:
                m2_cand = tl.where(
                    take_new,
                    tl.maximum(m1, c_max2),
                    tl.maximum(m2, c_max),
                )
                m2 = tl.where(has_valid, m2_cand, m2)

            new_m1 = tl.where(has_valid & (c_max > m1), c_max, m1)
            need_rescale = has_valid & (c_max > m1) & (m1 > _NEG_INF)
            scale = tl.where(
                need_rescale,
                tl.exp(tl.where(need_rescale, m1 - new_m1, 0.0)),
                tl.where(has_valid & (c_max > m1), 0.0, 1.0),
            )
            acc = acc * scale
            m1 = new_m1
            i1 = tl.where(take_new, c_idx, i1)
            diff = tl.where(valid & (x_safe != m1), x_safe - m1, 0.0)
            acc = acc + tl.sum(tl.where(valid, tl.exp(diff), 0.0), axis=0)

        is_valid_row = (m1 > _NEG_INF) & (acc > 0.0)
        final_idx = tl.where(is_valid_row, i1, 0).to(tl.int64)
        if MODE == 0:
            conf = tl.where(is_valid_row, 1.0 / acc, 0.0)
        else:
            has_m2 = is_valid_row & (m2 > _NEG_INF)
            p2_rel = tl.where(
                has_m2,
                tl.exp(tl.where(has_m2 & (m2 != m1), m2 - m1, 0.0)),
                0.0,
            )
            conf = tl.where(is_valid_row, (1.0 - p2_rel) / acc, 0.0)

        dst = tl.load(compact_flat_ptr + row_i64).to(tl.int64)
        tl.store(x0_flat_ptr + dst, final_idx)
        tl.store(conf_flat_ptr + dst, conf)


def _argmax_conf_torch(
    logits: torch.Tensor, mode: int
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_f32 = logits if logits.dtype == torch.float32 else logits.float()
    if mode == 0:
        max_logit, x0 = logits_f32.max(dim=-1)
        lse = torch.logsumexp(logits_f32, dim=-1)
        confidence = torch.exp(max_logit - lse)
        return x0, confidence
    top2_vals, top2_idx = torch.topk(logits_f32, 2, dim=-1)
    lse = torch.logsumexp(logits_f32, dim=-1)
    x0 = top2_idx[:, 0]
    confidence = torch.exp(top2_vals[:, 0] - lse) - torch.exp(top2_vals[:, 1] - lse)
    return x0, confidence


def dlm_argmax_conf(
    logits: torch.Tensor, mode: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass pure-FP32 lowest-index argmax + softmax confidence.

    Args:
        logits: [N, V] float32, float16, or bfloat16 logits (not mutated).
        mode: 0 for p1 (LLaDA low_confidence / Dream maskgit_plus & origin),
              1 for p1 - p2 (Dream topk_margin).

    """
    if (
        logits.is_cuda
        and logits.ndim == 2
        and logits.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        from vllm.attpatt_v100 import ops as _v100_ops

        if _v100_ops.dlm_argmax_conf_enabled(logits.device):
            return _v100_ops.dlm_argmax_conf(logits, mode)

        if HAS_TRITON and logits.shape[0] > 0 and logits.shape[1] >= 256:
            if logits.stride(1) != 1:
                logits = logits.contiguous()
            n, v = logits.shape
            argmax_out = torch.empty(n, dtype=torch.int64, device=logits.device)
            conf_out = torch.empty(n, dtype=torch.float32, device=logits.device)
            _dlm_argmax_conf_triton_kernel[(n,)](
                logits,
                argmax_out,
                conf_out,
                logits.stride(0),
                v,
                MODE=mode,
                BLOCK=4096,
                num_warps=8,
            )
            return argmax_out, conf_out

    return _argmax_conf_torch(logits, mode)


def _get_triton_lm_scratch(
    device: torch.device, dtype: torch.dtype, n: int, k: int, v_org: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(idx).cuda_stream)
    key = (idx, stream_id)
    need_h = n * k
    need_l = n * v_org

    def _fits(e: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None) -> bool:
        return (
            e is not None
            and e[0].dtype == dtype
            and e[0].numel() >= need_h
            and e[1].numel() >= n
            and e[2].numel() >= need_l
        )

    entry = _TRITON_LM_SCRATCH.get(key)
    if _fits(entry):
        return entry
    if torch.cuda.is_current_stream_capturing():
        fb = _TRITON_LM_SCRATCH.get((idx, 0))
        return fb if _fits(fb) else None
    h_buf = torch.empty(need_h, dtype=dtype, device=device)
    flat_buf = torch.empty(n, dtype=torch.int64, device=device)
    l_buf = torch.empty(need_l, dtype=torch.float32, device=device)
    entry = (h_buf, flat_buf, l_buf)
    _TRITON_LM_SCRATCH[key] = entry
    if not _fits(_TRITON_LM_SCRATCH.get((idx, 0))):
        _TRITON_LM_SCRATCH[(idx, 0)] = entry
    return entry


def dlm_masked_lm_head_argmax_conf(
    hidden_states: torch.Tensor,
    hidden_rows: torch.Tensor,
    flat_idx: torch.Tensor,
    is_masked_flat: torch.Tensor,
    lm_head_weight: torch.Tensor,
    x0_flat: torch.Tensor,
    conf_flat: torch.Tensor,
    org_vocab_size: int,
    mode: int = 0,
) -> bool:
    """Zero-host-sync masked-only lm_head (FP32 accum) + pure-FP32 argmax_conf.

    Computes logits and argmax+confidence exclusively for rows where
    ``is_masked_flat[flat_idx]`` is True, scattering results directly into
    ``x0_flat`` and ``conf_flat`` without any host synchronization.

    Returns True if executed on a fast path (SM70 native CUDA or SM80+ Triton),
    or False if the caller should fall back to standard ``compute_logits``.
    """
    if not hidden_states.is_cuda or hidden_rows.numel() == 0:
        return False
    if os.environ.get("VLLM_DLM_MASKED_LM_HEAD", "1") == "0":
        return False
    if getattr(lm_head_weight, "_volta_bf16_packed", False):
        return False

    v, k = lm_head_weight.shape
    if org_vocab_size <= 0 or org_vocab_size > v or hidden_states.shape[1] != k:
        return False

    from vllm.attpatt_v100 import ops as _v100_ops

    if _v100_ops.is_sm70(hidden_states.device):
        if (
            _v100_ops.dlm_masked_lm_head_enabled(hidden_states.device)
            and hidden_states.dtype == torch.float16
            and lm_head_weight.dtype == torch.float16
            and v % 256 == 0
            and k % 64 == 0
            and hidden_states.stride(0) % 8 == 0
            and _v100_ops.is_16b_aligned(hidden_states)
            and _v100_ops.is_16b_aligned(lm_head_weight)
        ):
            _v100_ops.dlm_masked_lm_head_argmax_conf(
                hidden_states,
                hidden_rows,
                flat_idx,
                is_masked_flat,
                lm_head_weight,
                x0_flat,
                conf_flat,
                org_vocab_size,
                mode,
            )
            return True
        return False

    if (
        not HAS_TRITON
        or hidden_states.dtype not in (torch.float16, torch.bfloat16)
        or lm_head_weight.dtype != hidden_states.dtype
        or (k & 15) != 0
        or org_vocab_size < 256
    ):
        return False

    n = int(hidden_rows.numel())
    if not hidden_rows.is_contiguous():
        hidden_rows = hidden_rows.contiguous()
    if not flat_idx.is_contiguous():
        flat_idx = flat_idx.contiguous()
    if not is_masked_flat.is_contiguous():
        is_masked_flat = is_masked_flat.contiguous()

    mask_i32 = is_masked_flat.index_select(0, flat_idx).to(torch.int32)
    out_pos = torch.cumsum(mask_i32, dim=0) - 1
    d_num = mask_i32.sum(dtype=torch.int32).view(1)

    scratch = _get_triton_lm_scratch(
        hidden_states.device, hidden_states.dtype, n, k, org_vocab_size
    )
    if scratch is None:
        return False
    h_buf, flat_buf, l_buf = scratch
    _dlm_compact_gather_triton_kernel[(n,)](
        hidden_states,
        hidden_rows,
        flat_idx,
        mask_i32,
        out_pos,
        h_buf,
        flat_buf,
        hidden_states.stride(0),
        K=k,
        BLOCK_K=1024,
        num_warps=4,
    )
    if n <= 256:
        block_m, block_n, num_warps = 64, 128, 4
    else:
        block_m, block_n, num_warps = 128, 128, 8
    max_grid = triton.cdiv(n, block_m) * triton.cdiv(org_vocab_size, block_n)
    _dlm_lm_head_f32_triton_kernel[(max_grid,)](
        h_buf,
        lm_head_weight,
        l_buf,
        d_num,
        org_vocab_size,
        K=k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=32,
        num_stages=3,
        num_warps=num_warps,
    )
    _dlm_argmax_conf_masked_triton_kernel[(n,)](
        l_buf,
        flat_buf,
        d_num,
        x0_flat,
        conf_flat,
        org_vocab_size,
        MODE=mode,
        BLOCK=4096,
        num_warps=8,
    )
    return True
