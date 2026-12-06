# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch

from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS, SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBackedTensor

# Upper bound on the topk kernel's per-iteration gather width.
_MAX_TOPK_BLOCK = 1024
_SPLIT_V_MIN_VOCAB = 16384


def _choose_logprob_splits(batch_size: int, vocab_size: int) -> int:
    """Choose a power-of-two vocab split factor to saturate GPU SMs."""
    if vocab_size < _SPLIT_V_MIN_VOCAB or batch_size <= 0:
        return 1
    target_ctas = 160
    splits = 1
    while splits < 64 and batch_size * splits < target_ctas and vocab_size // (splits * 2) >= 2048:
        splits *= 2
    return splits


@triton.jit
def _split_v_lse_rank_kernel(
    part_m_ptr,
    part_l_ptr,
    part_rank_ptr,
    logits_ptr,
    logits_stride,
    sampled_token_ids_ptr,
    vocab_size,
    chunk_size,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_LSE: tl.constexpr,
    COMPUTE_RANK: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1)
    row_ptr = logits_ptr + req_idx * logits_stride

    start = split_idx * chunk_size
    end = tl.minimum(start + chunk_size, vocab_size)

    x_sampled = 0.0
    if COMPUTE_RANK:
        tok_id = tl.load(sampled_token_ids_ptr + req_idx)
        x_sampled = tl.load(row_ptr + tok_id).to(tl.float32)

    m = float("-inf")
    l_sum = 0.0
    rank_cnt = 0

    offs_base = tl.arange(0, BLOCK_SIZE)
    for off in range(start, end, BLOCK_SIZE):
        idx = off + offs_base
        mask = idx < end
        vals = tl.load(row_ptr + idx, mask=mask, other=float("-inf")).to(tl.float32)
        if COMPUTE_LSE:
            blk_max = tl.max(vals, axis=0)
            m_new = tl.maximum(m, blk_max)
            safe_m = tl.where(m_new > float("-inf"), m_new, 0.0)
            scale_old = tl.where(m > float("-inf"), tl.exp(m - safe_m), 0.0)
            e = tl.where(mask & (vals > float("-inf")), tl.exp(vals - safe_m), 0.0)
            l_sum = l_sum * scale_old + tl.sum(e, axis=0)
            m = m_new
        if COMPUTE_RANK:
            rank_cnt += tl.sum((mask & (vals >= x_sampled)).to(tl.int32), axis=0)

    out_idx = req_idx * NUM_SPLITS + split_idx
    if COMPUTE_LSE:
        tl.store(part_m_ptr + out_idx, m)
        tl.store(part_l_ptr + out_idx, l_sum)
    if COMPUTE_RANK:
        tl.store(part_rank_ptr + out_idx, rank_cnt)


@triton.jit
def _combine_lse_rank_gather_kernel(
    output_ptr,
    ranks_ptr,
    part_m_ptr,
    part_l_ptr,
    part_rank_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk_ids_stride,
    topk,
    NUM_SPLITS: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
    COMPUTE_LSE: tl.constexpr,
    COMPUTE_RANK: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    s_offs = tl.arange(0, NUM_SPLITS)
    base = req_idx * NUM_SPLITS + s_offs

    if COMPUTE_RANK:
        r_total = tl.sum(tl.load(part_rank_ptr + base), axis=0).to(tl.int64)
        tl.store(ranks_ptr + req_idx, r_total)

    if COMPUTE_LSE:
        pm = tl.load(part_m_ptr + base)
        pl = tl.load(part_l_ptr + base)
        m_g = tl.max(pm, axis=0)
        safe_mg = tl.where(m_g > float("-inf"), m_g, 0.0)
        l_g = tl.sum(pl * tl.where(pm > float("-inf"), tl.exp(pm - safe_mg), 0.0), axis=0)
        lse = m_g + tl.log(l_g)

        row_ptr = logits_ptr + req_idx * logits_stride
        for j in range(0, topk, TOPK_BLOCK_SIZE):
            k_offset = j + tl.arange(0, TOPK_BLOCK_SIZE)
            k_mask = k_offset < topk
            topk_ids = tl.load(
                topk_ids_ptr + req_idx * topk_ids_stride + k_offset, mask=k_mask, other=0
            )
            vals = tl.load(row_ptr + topk_ids, mask=k_mask).to(tl.float32)
            tl.store(output_ptr + req_idx * topk + k_offset, vals - lse, mask=k_mask)


@triton.jit
def _topk_log_softmax_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk_ids_stride,
    topk,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + req_idx * logits_stride

    max_val = float("-inf")
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        max_val = tl.max(tl.maximum(logits, max_val))
    max_val = max_val.to(tl.float32)  # type: ignore

    se = 0.0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=0.0)
        # NOTE(woosuk): Make sure that logits and all following operations use FP32.
        logits = logits.to(tl.float32)
        e = tl.exp(logits - max_val)
        e = tl.where(block < vocab_size, e, 0.0)
        se += tl.sum(e)
    lse = tl.log(se)

    for j in range(0, topk, TOPK_BLOCK_SIZE):
        k_offset = j + tl.arange(0, TOPK_BLOCK_SIZE)
        k_mask = k_offset < topk
        topk_ids = tl.load(
            topk_ids_ptr + req_idx * topk_ids_stride + k_offset, mask=k_mask, other=0
        )
        logits = tl.load(row_ptr + topk_ids, mask=k_mask)
        logits = logits.to(tl.float32)
        o = logits - max_val - lse
        tl.store(output_ptr + req_idx * topk + k_offset, o, mask=k_mask)


@triton.jit
def _ranks_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    token_ids_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + req_idx * logits_stride

    token_id = tl.load(token_ids_ptr + req_idx)
    x = tl.load(row_ptr + token_id)

    n = 0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        n += tl.sum((logits >= x).to(tl.int32))
    tl.store(output_ptr + req_idx, n)


def _compute_logprobs_and_ranks_split(
    logits: torch.Tensor,
    token_ids: torch.Tensor | None,
    sampled_token_ids: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Single-pass Split-V online softmax logprobs and/or sampled token ranks."""
    batch_size, vocab_size = logits.shape
    compute_lse = token_ids is not None
    compute_rank = sampled_token_ids is not None
    num_splits = _choose_logprob_splits(batch_size, vocab_size)

    if num_splits == 1:
        logprobs = None
        if compute_lse:
            assert token_ids is not None
            token_ids_i64 = token_ids.to(torch.int64)
            num_logprobs = token_ids_i64.shape[1]
            logprobs = logits.new_empty((batch_size, num_logprobs), dtype=torch.float32)
            topk_block_size = min(triton.next_power_of_2(num_logprobs), _MAX_TOPK_BLOCK)
            _topk_log_softmax_kernel[(batch_size,)](
                logprobs,
                logits,
                logits.stride(0),
                token_ids_i64,
                token_ids_i64.stride(0),
                num_logprobs,
                vocab_size,
                BLOCK_SIZE=1024,  # type: ignore
                TOPK_BLOCK_SIZE=topk_block_size,
            )
        ranks = None
        if compute_rank:
            assert sampled_token_ids is not None
            ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
            _ranks_kernel[(batch_size,)](
                ranks,
                logits,
                logits.stride(0),
                sampled_token_ids,
                vocab_size,
                BLOCK_SIZE=8192,  # type: ignore
            )
        return logprobs, ranks

    chunk_size = triton.cdiv(vocab_size, num_splits)
    part_m = (
        logits.new_empty((batch_size, num_splits), dtype=torch.float32)
        if compute_lse
        else logits.new_empty((1,), dtype=torch.float32)
    )
    part_l = (
        logits.new_empty((batch_size, num_splits), dtype=torch.float32)
        if compute_lse
        else part_m
    )
    part_rank = (
        torch.empty((batch_size, num_splits), dtype=torch.int32, device=logits.device)
        if compute_rank
        else torch.empty((1,), dtype=torch.int32, device=logits.device)
    )
    sampled_ptr = sampled_token_ids if sampled_token_ids is not None else part_rank
    _split_v_lse_rank_kernel[(batch_size, num_splits)](
        part_m,
        part_l,
        part_rank,
        logits,
        logits.stride(0),
        sampled_ptr,
        vocab_size,
        chunk_size,
        NUM_SPLITS=num_splits,
        BLOCK_SIZE=2048,
        COMPUTE_LSE=compute_lse,
        COMPUTE_RANK=compute_rank,
        num_warps=8,
        num_stages=1,
    )

    if compute_lse:
        assert token_ids is not None
        token_ids_i64 = token_ids.to(torch.int64)
        num_logprobs = token_ids_i64.shape[1]
        logprobs = logits.new_empty((batch_size, num_logprobs), dtype=torch.float32)
        topk_block_size = min(triton.next_power_of_2(num_logprobs), _MAX_TOPK_BLOCK)
    else:
        token_ids_i64 = part_rank
        num_logprobs = 0
        logprobs = part_m
        topk_block_size = 1

    ranks = (
        torch.empty(batch_size, dtype=torch.int64, device=logits.device)
        if compute_rank
        else torch.empty((1,), dtype=torch.int64, device=logits.device)
    )
    _combine_lse_rank_gather_kernel[(batch_size,)](
        logprobs,
        ranks,
        part_m,
        part_l,
        part_rank,
        logits,
        logits.stride(0),
        token_ids_i64,
        token_ids_i64.stride(0) if compute_lse else 0,
        num_logprobs,
        NUM_SPLITS=num_splits,
        TOPK_BLOCK_SIZE=topk_block_size,
        COMPUTE_LSE=compute_lse,
        COMPUTE_RANK=compute_rank,
        num_warps=4,
    )
    return (logprobs if compute_lse else None), (ranks if compute_rank else None)


def compute_token_logprobs(
    logits: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    # NOTE(woosuk): To save GPU memory, we do not materialize the full
    # [batch_size, vocab_size] logprobs tensor. The kernel computes
    # max + logsumexp per row and only emits logprobs at `token_ids`.
    logprobs, _ = _compute_logprobs_and_ranks_split(logits, token_ids, None)
    assert logprobs is not None
    return logprobs


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state: "LogprobTokenIdsState | None" = None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> LogprobsTensors:
    assert num_logprobs >= 0
    batch_size, vocab_size = logits.shape

    if max_per_req_token_ids == 0:
        # Fast path: no request asked for custom logprob_token_ids.
        logprob_token_ids = sampled_token_ids.unsqueeze(-1)
        if num_logprobs > 0:
            topk_indices = torch.topk(logits, num_logprobs, dim=-1).indices
            logprob_token_ids = torch.cat((logprob_token_ids, topk_indices), dim=1)
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
            _, token_ranks = _compute_logprobs_and_ranks_split(
                logits, None, sampled_token_ids
            )
        else:
            scores, token_ranks = _compute_logprobs_and_ranks_split(
                logits, logprob_token_ids, sampled_token_ids
            )
    else:
        # Some requests specified logprob_token_ids. Build the [batch_size,
        # 1 + max_cols] token_ids matrix and validity mask on the GPU via a
        # single triton kernel, overriding the topk columns with per-request
        # tokens where applicable.
        assert logprob_token_ids_state is not None
        assert expanded_idx_mapping is not None

        if num_logprobs > 0:
            topk_token_ids = torch.topk(logits, num_logprobs, dim=-1).indices
            topk_token_ids = topk_token_ids.to(torch.int32)
        else:
            # This tensor just used as an int32 pointer, data not accessed.
            topk_token_ids = logprob_token_ids_state.token_ids.gpu

        num_cols = max(num_logprobs, max_per_req_token_ids)
        logprob_token_ids = sampled_token_ids.new_zeros((batch_size, 1 + num_cols))
        valid_mask = torch.zeros_like(logprob_token_ids, dtype=torch.bool)
        _fill_logprob_token_ids_kernel[(batch_size,)](
            logprob_token_ids,
            logprob_token_ids.stride(0),
            valid_mask,
            valid_mask.stride(0),
            sampled_token_ids,
            topk_token_ids,
            topk_token_ids.stride(0),
            expanded_idx_mapping,
            logprob_token_ids_state.num_token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu.stride(0),
            NUM_TOPK=num_logprobs,
            PADDED_COLS=triton.next_power_of_2(num_cols),
        )
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
            _, token_ranks = _compute_logprobs_and_ranks_split(
                logits, None, sampled_token_ids
            )
        else:
            scores, token_ranks = _compute_logprobs_and_ranks_split(
                logits, logprob_token_ids, sampled_token_ids
            )
        assert scores is not None
        scores = scores.masked_fill(~valid_mask, float("-inf"))

    assert scores is not None
    assert token_ranks is not None
    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=token_ranks,
        cu_num_generated_tokens=None if is_tensor else cu_num_logits,
        cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
    )


def concat_logprob_stashes(
    parts: list[LogprobsTensors], cu_num_generated_tokens: list[int]
) -> LogprobsTensors:
    """Join the logprobs stashed per request for the requests committing
    this step (DiffusionGemma, full-sequence diffusion).

    Stashes can differ in width (DiffusionGemma: the widest logprobs request
    in the batch at the step a request converged; full-sequence diffusion:
    the request's own logprobs). Pad the narrow ones the way
    compute_topk_scores pads a mixed batch: token id 0 at -inf, which the
    output processor never reports.
    """
    width = max(p.logprob_token_ids.shape[1] for p in parts)

    def pad(t: torch.Tensor, value: float) -> torch.Tensor:
        return torch.nn.functional.pad(t, (0, width - t.shape[1]), value=value)

    return LogprobsTensors(
        logprob_token_ids=torch.cat([pad(p.logprob_token_ids, 0) for p in parts]),
        logprobs=torch.cat([pad(p.logprobs, float("-inf")) for p in parts]),
        selected_token_ranks=torch.cat([p.selected_token_ranks for p in parts]),
        cu_num_generated_tokens=cu_num_generated_tokens,
    )


@triton.jit
def _fill_logprob_token_ids_kernel(
    # [batch_size, 1 + num_cols]
    out_token_ids_ptr,
    out_token_ids_stride,
    # [batch_size, 1 + num_cols]
    out_valid_mask_ptr,
    out_valid_mask_stride,
    sampled_token_ids_ptr,  # [batch_size]
    topk_indices_ptr,  # [batch_size, NUM_TOPK] (unused when NUM_TOPK == 0)
    topk_indices_stride,
    expanded_idx_mapping_ptr,  # [batch_size] -> req_state_idx
    num_per_req_token_ids_ptr,  # [max_num_reqs]
    per_req_token_ids_ptr,  # [max_num_reqs, MAX_LOGPROB_TOKEN_IDS]
    per_req_token_ids_stride,
    NUM_TOPK: tl.constexpr,
    PADDED_COLS: tl.constexpr,
):
    batch_idx = tl.program_id(0)

    # Column 0: always the sampled token, always valid.
    sampled = tl.load(sampled_token_ids_ptr + batch_idx)
    tl.store(out_token_ids_ptr + batch_idx * out_token_ids_stride, sampled)
    tl.store(out_valid_mask_ptr + batch_idx * out_valid_mask_stride, 1)

    req_state_idx = tl.load(expanded_idx_mapping_ptr + batch_idx)
    num_custom = tl.load(num_per_req_token_ids_ptr + req_state_idx)

    col = tl.arange(0, PADDED_COLS)
    tid_base = out_token_ids_ptr + batch_idx * out_token_ids_stride + 1
    mask_base = out_valid_mask_ptr + batch_idx * out_valid_mask_stride + 1

    if num_custom > 0:
        # Override topk with per-request custom tokens.
        src = per_req_token_ids_ptr + req_state_idx * per_req_token_ids_stride
        valid = col < num_custom
    else:
        # Fill with topk indices (no-op when NUM_TOPK == 0).
        src = topk_indices_ptr + batch_idx * topk_indices_stride
        valid = col < NUM_TOPK

    tokens = tl.load(src + col, mask=valid, other=0).to(tl.int64)
    tl.store(tid_base + col, tokens, mask=valid)
    tl.store(mask_base + col, tl.full([PADDED_COLS], 1, tl.int1), mask=valid)


class LogprobTokenIdsState:
    """Per-request override of which token ids' logprobs to return.

    See `SamplingParams.logprob_token_ids`.
    """

    def __init__(self, max_num_reqs: int, device: torch.device):
        self.max_num_reqs = max_num_reqs
        self.num_token_ids = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self.token_ids = StagedWriteTensor(
            (max_num_reqs, MAX_LOGPROB_TOKEN_IDS),
            dtype=torch.int32,
            device=device,
        )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        token_ids = sampling_params.logprob_token_ids
        if not token_ids:
            self.num_token_ids.np[req_idx] = 0
            return
        n = len(token_ids)
        if n > MAX_LOGPROB_TOKEN_IDS:
            raise ValueError(
                f"Too many logprob_token_ids: {n}. The max is {MAX_LOGPROB_TOKEN_IDS}."
            )
        self.num_token_ids.np[req_idx] = n
        self.token_ids.stage_write(req_idx, 0, token_ids)

    def apply_staged_writes(self) -> None:
        self.num_token_ids.copy_to_uva()
        self.token_ids.apply_write()

    def max_num_token_ids(self, idx_mapping_np: np.ndarray) -> int:
        return int(self.num_token_ids.np[idx_mapping_np].max(initial=0))
