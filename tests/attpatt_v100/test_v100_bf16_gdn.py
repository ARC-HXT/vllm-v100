# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physical V100 (sm_70) CUDA tests for native BF16 GDN prefill, decode & MLP."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from vllm.attpatt_v100 import bf16 as v100_bf16
from vllm.attpatt_v100 import ops as v100_ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 0)
    or not v100_bf16.bf16_ops_available(),
    reason="Requires physical V100 (sm_70) with built BF16 _attpatt_v100_ops",
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    denom = af.norm() * bf.norm()
    if float(denom) == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    denom = float(bf.norm())
    if denom == 0.0:
        return float((af - bf).abs().max())
    return float((af - bf).norm() / denom)


def _ref_conv1d_post_conv_prefill(
    mixed_qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    conv_state: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
):
    """Exact FP32 reference for causal conv1d (W=4, SiLU) + post_conv_prep."""
    L = mixed_qkv.shape[0]
    H = num_k_heads
    HV = A_log.shape[0]
    dev = mixed_qkv.device
    x = mixed_qkv.float()
    w = conv_w.float()
    cb = conv_b.float() if conv_b is not None else None
    cs = conv_state.clone()
    y = torch.empty_like(x)

    qsl = query_start_loc.tolist()
    for s in range(len(qsl) - 1):
        bos, eos = qsl[s], qsl[s + 1]
        seqlen = eos - bos
        if seqlen == 0:
            continue
        cidx = int(cache_indices[s].item()) if cache_indices is not None else -1
        valid_cache = cidx > 0
        hinit = (
            bool(has_initial_state[s].item())
            if (has_initial_state is not None and valid_cache)
            else False
        )
        if hinit:
            prefix = cs[cidx].float().transpose(0, 1)  # [3, C]
        else:
            prefix = torch.zeros(3, x.shape[1], device=dev, dtype=torch.float32)
        seq_x = torch.cat([prefix, x[bos:eos]], dim=0)  # [seqlen+3, C]
        for t in range(seqlen):
            acc = (
                seq_x[t] * w[:, 0]
                + seq_x[t + 1] * w[:, 1]
                + seq_x[t + 2] * w[:, 2]
                + seq_x[t + 3] * w[:, 3]
            )
            if cb is not None:
                acc = acc + cb
            y[bos + t] = F.silu(acc)
        if valid_cache:
            # Update conv_state with last 3 raw tokens of sequence.
            raw_seq = torch.cat(
                [
                    cs[cidx].transpose(0, 1)
                    if hinit
                    else torch.zeros(
                        3, x.shape[1], device=dev, dtype=mixed_qkv.dtype
                    ),
                    mixed_qkv[bos:eos],
                ],
                dim=0,
            )
            cs[cidx].copy_(raw_seq[-3:].transpose(0, 1))

    q_raw = y[:, : H * 128].view(L, H, 128)
    k_raw = y[:, H * 128 : 2 * H * 128].view(L, H, 128)
    v_out = y[:, 2 * H * 128 :].view(L, HV, 128)
    q_out = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6)
    k_out = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
    sp = F.softplus(a.float() + dt_bias.float().unsqueeze(0))
    g_out = -torch.exp(A_log.float()).unsqueeze(0) * sp
    beta_out = torch.sigmoid(b.float())
    return q_out, k_out, v_out, g_out, beta_out, cs


def _ref_gdn_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_step: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
):
    """Exact FP32 sequential Gated DeltaNet reference (g_step = per-step log-decay)."""
    dev = q.device
    B, T, Hg, K = q.shape
    H = v.shape[2]
    V = v.shape[3]
    G = H // Hg
    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g_step.float()
    bf = beta.float()

    if cu_seqlens is not None:
        assert B == 1
        starts = cu_seqlens.tolist()
        N = len(starts) - 1
    else:
        N = B
        starts = [i * T for i in range(N + 1)]

    qf_flat = qf.reshape(B * T, Hg, K)
    kf_flat = kf.reshape(B * T, Hg, K)
    vf_flat = vf.reshape(B * T, H, V)
    gf_flat = gf.reshape(B * T, H)
    bf_flat = bf.reshape(B * T, H)

    out_flat = torch.empty(B * T, H, V, device=dev, dtype=torch.float32)
    ht = torch.empty(N, H, V, K, device=dev, dtype=torch.float32)

    for s in range(N):
        bos, eos = starts[s], starts[s + 1]
        if initial_state is not None:
            h = initial_state[s].float().clone()  # [H, V, K]
        else:
            h = torch.zeros(H, V, K, device=dev, dtype=torch.float32)
        for t in range(bos, eos):
            decay = torch.exp(gf_flat[t])[:, None, None]  # [H, 1, 1]
            h = h * decay
            kt = kf_flat[t].repeat_interleave(G, dim=0)  # [H, K]
            qt = qf_flat[t].repeat_interleave(G, dim=0)  # [H, K]
            vt = vf_flat[t]  # [H, V]
            bt = bf_flat[t][:, None]  # [H, 1]
            kv = torch.einsum("hvk,hk->hv", h, kt)
            delta = (vt - kv) * bt
            h = h + torch.einsum("hv,hk->hvk", delta, kt)
            out_flat[t] = torch.einsum("hvk,hk->hv", h, qt) * scale
        ht[s] = h

    return out_flat.view(B, T, H, V), ht


def _ref_gdn_gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_before_gate: bool = True,
    is_silu: bool = True,
) -> torch.Tensor:
    xf = x.float()
    zf = z.float()
    wf = weight.float()
    gate = F.silu(zf) if is_silu else torch.sigmoid(zf)
    if norm_before_gate:
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * rstd * wf) * gate
    xz = xf * gate
    rstd = torch.rsqrt(xz.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xz * rstd * wf


def _chunk_cumsum_f32(
    g_step: torch.Tensor, cu_seqlens: torch.Tensor | None = None, chunk_size: int = 64
) -> torch.Tensor:
    """Exact FP32 chunk-local cumsum over 64-token chunks."""
    B, T, H = g_step.shape
    out = torch.empty_like(g_step, dtype=torch.float32)
    gf = g_step.float()
    if cu_seqlens is None:
        for b in range(B):
            for t0 in range(0, T, chunk_size):
                t1 = min(T, t0 + chunk_size)
                out[b, t0:t1] = torch.cumsum(gf[b, t0:t1], dim=0)
    else:
        qsl = cu_seqlens.tolist()
        for s in range(len(qsl) - 1):
            bos, eos = qsl[s], qsl[s + 1]
            for t0 in range(bos, eos, chunk_size):
                t1 = min(eos, t0 + chunk_size)
                out[0, t0:t1] = torch.cumsum(gf[0, t0:t1], dim=0)
    return out


# ---------------------------------------------------------------------------
# 1. GDN Fused Decode BF16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B,H,HV", [(1, 4, 8), (4, 16, 32), (16, 16, 32), (32, 8, 8)])
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("dt_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("nw_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_silu", [True, False])
def test_gdn_decode_fused_bf16_matrix(
    B: int,
    H: int,
    HV: int,
    ssm_dtype: torch.dtype,
    use_bias: bool,
    dt_dtype: torch.dtype,
    nw_dtype: torch.dtype,
    is_silu: bool,
) -> None:
    dev = torch.device("cuda")
    seed = (
        1000
        + B * 13
        + H * 7
        + HV
        + int(ssm_dtype == torch.bfloat16) * 3
        + int(use_bias) * 5
        + int(dt_dtype == torch.bfloat16) * 11
        + int(nw_dtype == torch.bfloat16) * 17
        + int(is_silu) * 19
    )
    gen = torch.Generator(device=dev).manual_seed(seed)
    cdim = (2 * H + HV) * 128
    num_slots = B + 4

    # Strided [qkv, z] layout mirroring real Qwen3.5/3.6 in_proj_qkvz output.
    mixed_qkvz = (
        torch.randn(B, cdim + HV * 128, generator=gen, device=dev, dtype=torch.bfloat16)
        * 0.3
    )
    mixed_qkv = mixed_qkvz[:, :cdim]
    z = mixed_qkvz[:, cdim:].as_strided((B, HV, 128), (mixed_qkvz.stride(0), 128, 1))
    ba = torch.randn(B, 2 * HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.3
    b, a = ba.chunk(2, dim=-1)
    conv_w = torch.randn(cdim, 4, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    conv_b = (
        torch.randn(cdim, generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
        if use_bias
        else None
    )
    conv_state = (
        torch.randn(num_slots, cdim, 3, generator=gen, device=dev, dtype=torch.bfloat16)
        * 0.2
    )
    ssm_state = (
        torch.randn(num_slots, HV, 128, 128, generator=gen, device=dev, dtype=ssm_dtype)
        * 0.1
    )
    A_log = torch.randn(HV, generator=gen, device=dev, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(HV, generator=gen, device=dev, dtype=dt_dtype) * 0.2
    norm_w = torch.randn(128, generator=gen, device=dev, dtype=nw_dtype) * 0.5 + 1.0

    # Include slot 0 (padding) on last row when B >= 4 to verify zero-output guard.
    slots_list = list(range(1, B + 1))
    if B >= 4:
        slots_list[-1] = 0
    state_indices = torch.tensor(slots_list, dtype=torch.int32, device=dev)

    cs_ref = conv_state.clone()
    ss_ref = ssm_state.clone()
    out = torch.empty(B, HV, 128, dtype=torch.bfloat16, device=dev)
    scale = 128.0**-0.5
    eps = 1e-6

    v100_ops.gdn_decode_fused(
        mixed_qkv,
        z,
        b,
        a,
        conv_w,
        conv_b,
        conv_state,
        ssm_state,
        A_log,
        dt_bias,
        norm_w,
        state_indices,
        out,
        H,
        scale,
        eps,
        is_silu,
    )

    assert torch.isfinite(out).all()
    assert torch.isfinite(ssm_state).all()

    # Exact FP32 reference per active batch item.
    ref_out = torch.zeros(B, HV, 128, dtype=torch.float32, device=dev)
    for bi, slot in enumerate(slots_list):
        if slot <= 0:
            continue
        qsl1 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        has_init1 = torch.tensor([True], dtype=torch.bool, device=dev)
        slot1 = torch.tensor([slot], dtype=torch.int32, device=dev)
        qr, kr, vr, gr, br, cs_upd = _ref_conv1d_post_conv_prefill(
            mixed_qkv[bi : bi + 1],
            conv_w,
            conv_b,
            cs_ref,
            has_init1,
            slot1,
            qsl1,
            a[bi : bi + 1],
            b[bi : bi + 1],
            A_log,
            dt_bias,
            H,
        )
        cs_ref = cs_upd
        o1, ht1 = _ref_gdn_recurrence(
            qr.unsqueeze(0),
            kr.unsqueeze(0),
            vr.unsqueeze(0),
            gr.unsqueeze(0),
            br.unsqueeze(0),
            scale,
            initial_state=ss_ref[slot : slot + 1],
        )
        ss_ref[slot] = ht1[0].to(ssm_dtype)
        ref_out[bi] = _ref_gdn_gated_rmsnorm(
            o1[0, 0], z[bi], norm_w, eps, norm_before_gate=True, is_silu=is_silu
        )

    assert torch.equal(conv_state.view(torch.uint16), cs_ref.view(torch.uint16))
    if B >= 4:
        assert torch.equal(out[-1], torch.zeros_like(out[-1]))
    assert _cos_sim(out, ref_out) > 0.999
    assert _rel_l2(out, ref_out) < 1.5e-2
    assert _rel_l2(ssm_state, ss_ref) < (2e-2 if ssm_dtype == torch.bfloat16 else 1e-3)


# ---------------------------------------------------------------------------
# 2. Fused Conv1d + Post-Conv Prefill BF16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_lens", [[1], [17], [64], [129], [1, 17, 64, 129]])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("dt_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cs_dim_contig", [False, True])
def test_fused_conv1d_post_conv_prefill_bf16(
    seq_lens: list[int],
    use_bias: bool,
    dt_dtype: torch.dtype,
    cs_dim_contig: bool,
) -> None:
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(
        2000 + sum(seq_lens) + int(use_bias) * 7 + int(cs_dim_contig) * 13
    )
    H, HV = 4, 8
    cdim = (2 * H + HV) * 128
    L = sum(seq_lens)
    N = len(seq_lens)
    qsl = torch.tensor(
        [0] + [sum(seq_lens[: i + 1]) for i in range(N)], dtype=torch.int32, device=dev
    )
    mixed_qkv = (
        torch.randn(L, cdim, generator=gen, device=dev, dtype=torch.bfloat16) * 0.3
    )
    conv_w = torch.randn(cdim, 4, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    conv_b = (
        torch.randn(cdim, generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
        if use_bias
        else None
    )
    if cs_dim_contig:
        # Layout [slots, 3, cdim] transposed -> stride(1) == 1
        cs_raw = (
            torch.randn(N + 3, 3, cdim, generator=gen, device=dev, dtype=torch.bfloat16)
            * 0.2
        )
        conv_state = cs_raw.transpose(-1, -2)
    else:
        conv_state = (
            torch.randn(N + 3, cdim, 3, generator=gen, device=dev, dtype=torch.bfloat16)
            * 0.2
        )
    a = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.3
    b = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.3
    A_log = torch.randn(HV, generator=gen, device=dev, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(HV, generator=gen, device=dev, dtype=dt_dtype) * 0.2
    has_init = torch.tensor(
        [(i % 2) == 1 for i in range(N)], dtype=torch.bool, device=dev
    )
    cache_idx = torch.tensor(
        [i + 1 for i in range(N)], dtype=torch.int32, device=dev
    )

    cs_ref = conv_state.clone()
    q, k, v, g, beta = v100_ops.fused_conv1d_post_conv_prefill(
        mixed_qkv,
        conv_w,
        conv_b,
        conv_state,
        has_init,
        cache_idx,
        qsl,
        None,
        a,
        b,
        A_log,
        dt_bias,
        H,
    )
    qr, kr, vr, gr, br, cs_ref_out = _ref_conv1d_post_conv_prefill(
        mixed_qkv,
        conv_w,
        conv_b,
        cs_ref,
        has_init,
        cache_idx,
        qsl,
        a,
        b,
        A_log,
        dt_bias,
        H,
    )
    assert q.dtype == torch.bfloat16
    assert k.dtype == torch.bfloat16
    assert v.dtype == torch.bfloat16
    assert torch.equal(
        conv_state.contiguous().view(torch.uint16),
        cs_ref_out.contiguous().view(torch.uint16),
    )
    assert _rel_l2(q, qr) < 1e-2
    assert _rel_l2(k, kr) < 1e-2
    assert _rel_l2(v, vr) < 1e-2
    assert (g - gr).abs().max().item() < 1e-5
    assert (beta - br).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 3. Standalone GDN Chunk Prefill BF16 (v8 & v9_bv32, GVA2 & H==Hg)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seq_lens,H,HV,varlen",
    [
        ([1], 4, 8, False),
        ([17], 4, 8, False),
        ([64], 4, 8, False),
        ([129], 4, 8, False),
        ([512], 4, 8, False),
        ([2048], 2, 4, False),  # hits v9_bv32 (N*HV=4 <= 64, T=2048 > 512)
        ([64], 4, 4, False),  # hits v8 kkt_qkt_inv (H == Hg)
        ([1, 17, 64, 129, 513], 4, 8, True),  # varlen multi-seq
        ([600], 4, 8, True),  # varlen v9_bv32
    ],
)
@pytest.mark.parametrize("has_init", [False, True])
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
def test_gdn_chunk_prefill_bf16_matrix(
    seq_lens: list[int],
    H: int,
    HV: int,
    varlen: bool,
    has_init: bool,
    ssm_dtype: torch.dtype,
) -> None:
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(
        3000 + sum(seq_lens) + H * 5 + HV * 3 + int(has_init) * 11
    )
    N = len(seq_lens)
    L = sum(seq_lens)
    B = 1
    cu = (
        torch.tensor(
            [0] + [sum(seq_lens[: i + 1]) for i in range(N)],
            dtype=torch.int32,
            device=dev,
        )
        if varlen
        else None
    )
    q = F.normalize(
        torch.randn(B, L, H, 128, generator=gen, device=dev, dtype=torch.float32),
        p=2,
        dim=-1,
    ).to(torch.bfloat16)
    k = F.normalize(
        torch.randn(B, L, H, 128, generator=gen, device=dev, dtype=torch.float32),
        p=2,
        dim=-1,
    ).to(torch.bfloat16)
    v = (
        torch.randn(B, L, HV, 128, generator=gen, device=dev, dtype=torch.bfloat16)
        * 0.5
    )
    g_step = -F.softplus(
        torch.randn(B, L, HV, generator=gen, device=dev, dtype=torch.float32) - 1.5
    )
    beta = torch.sigmoid(
        torch.randn(B, L, HV, generator=gen, device=dev, dtype=torch.float32)
    )
    g_cs = _chunk_cumsum_f32(g_step, cu)
    h0 = (
        torch.randn(N, HV, 128, 128, generator=gen, device=dev, dtype=ssm_dtype) * 0.2
        if has_init
        else None
    )
    scale = 128.0**-0.5

    o, ht = v100_ops.gdn_chunk_prefill(
        q,
        k,
        v,
        g_cs,
        beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu,
    )
    o_ref, ht_ref = _ref_gdn_recurrence(
        q, k, v, g_step, beta, scale, initial_state=h0, cu_seqlens=cu
    )
    assert o.dtype == torch.bfloat16 and torch.isfinite(o).all()
    assert ht is not None and torch.isfinite(ht).all()
    assert _cos_sim(o, o_ref) > 0.999
    assert _rel_l2(o, o_ref) < 1.5e-2
    assert _rel_l2(ht, ht_ref) < 1.5e-2

    # Also test direct C++ final_state in BF16 when ssm_dtype == BF16.
    if ssm_dtype == torch.bfloat16 and L <= 129:
        out_bf = torch.empty_like(v)
        ht_bf = torch.empty(N, HV, 128, 128, dtype=torch.bfloat16, device=dev)
        ci = None
        if cu is not None:
            from vllm.third_party.flash_linear_attention.ops.index import (
                prepare_chunk_indices,
            )

            ci = prepare_chunk_indices(cu, 64).to(torch.int32).contiguous()
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
            q, k, v, g_cs, beta, h0, cu, ci, None, out_bf, ht_bf, None, scale
        )
        assert ht_bf.dtype == torch.bfloat16 and torch.isfinite(ht_bf).all()
        assert _rel_l2(ht_bf, ht_ref) < 2e-2


# ---------------------------------------------------------------------------
# 4. Full End-to-End GDN Prefill & Full+Norm BF16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seq_lens,H,HV",
    [
        ([1], 4, 8),
        ([17], 4, 8),
        ([64], 4, 8),
        ([129], 4, 8),
        ([512], 4, 8),
        ([2048], 2, 4),  # v9_bv32 (N*HV=4 <= 64, L=2048 > 512)
        ([65, 130], 4, 4),  # H == Hg (v8 kkt + v8 rec)
        ([1, 17, 64, 129], 16, 32),  # N*HV=128 > 64 -> v8 rec
    ],
)
@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_silu", [True, False])
def test_gdn_prefill_full_and_norm_bf16(
    seq_lens: list[int], H: int, HV: int, ssm_dtype: torch.dtype, is_silu: bool
) -> None:
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(
        4000
        + sum(seq_lens)
        + H * 7
        + HV * 3
        + int(ssm_dtype == torch.bfloat16) * 5
        + int(is_silu) * 11
    )
    N = len(seq_lens)
    L = sum(seq_lens)
    cdim = (2 * H + HV) * 128
    qsl = torch.tensor(
        [0] + [sum(seq_lens[: i + 1]) for i in range(N)], dtype=torch.int32, device=dev
    )
    mixed_qkvz = (
        torch.randn(L, cdim + HV * 128, generator=gen, device=dev, dtype=torch.bfloat16)
        * 0.25
    )
    mixed_qkv = mixed_qkvz[:, :cdim]
    z_flat = mixed_qkvz[:, cdim:]
    ba = torch.randn(L, 2 * HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.25
    b, a = ba.chunk(2, dim=-1)
    conv_w = torch.randn(cdim, 4, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    conv_b = (
        torch.randn(cdim, generator=gen, device=dev, dtype=torch.bfloat16) * 0.05
        if is_silu
        else None
    )
    num_slots = N + 4
    conv_state = (
        torch.randn(num_slots, cdim, 3, generator=gen, device=dev, dtype=torch.bfloat16)
        * 0.2
    )
    ssm_state = (
        torch.randn(num_slots, HV, 128, 128, generator=gen, device=dev, dtype=ssm_dtype)
        * 0.1
    )
    A_log = torch.randn(HV, generator=gen, device=dev, dtype=torch.float32) * 0.1
    dt_bias = (
        torch.randn(
            HV,
            generator=gen,
            device=dev,
            dtype=torch.bfloat16 if is_silu else torch.float32,
        )
        * 0.1
    )
    norm_w = (
        torch.randn(
            128,
            generator=gen,
            device=dev,
            dtype=torch.bfloat16 if is_silu else torch.float32,
        )
        * 0.5
        + 1.0
    )
    slots = torch.tensor([i + 1 for i in range(N)], dtype=torch.int32, device=dev)
    has_init = torch.tensor(
        [(i % 2) == 1 for i in range(N)], dtype=torch.bool, device=dev
    )
    scale = 128.0**-0.5
    eps = 1e-6

    cs_full = conv_state.clone()
    ss_full = ssm_state.clone()
    out_full = torch.empty(L, HV, 128, dtype=torch.bfloat16, device=dev)
    v100_ops.gdn_prefill_full(
        mixed_qkv,
        conv_w,
        conv_b,
        cs_full,
        ss_full,
        has_init,
        slots,
        slots,
        has_init,
        qsl,
        None,
        a,
        b,
        A_log,
        dt_bias,
        out_full,
        H,
        scale,
    )

    cs_norm = conv_state.clone()
    ss_norm = ssm_state.clone()
    out_norm = torch.empty(L, HV, 128, dtype=torch.bfloat16, device=dev)
    v100_ops.gdn_prefill_full_norm(
        mixed_qkv,
        conv_w,
        conv_b,
        cs_norm,
        ss_norm,
        has_init,
        slots,
        slots,
        has_init,
        qsl,
        None,
        a,
        b,
        A_log,
        dt_bias,
        z_flat,
        norm_w,
        out_norm,
        H,
        scale,
        eps,
        True,
        is_silu,
    )

    # Exact FP32 reference.
    cs_ref = conv_state.clone()
    qr, kr, vr, gr, br, cs_ref = _ref_conv1d_post_conv_prefill(
        mixed_qkv,
        conv_w,
        conv_b,
        cs_ref,
        has_init,
        slots,
        qsl,
        a,
        b,
        A_log,
        dt_bias,
        H,
    )
    h0_ref = torch.stack(
        [
            ssm_state[slots[i]].float()
            if has_init[i]
            else torch.zeros(HV, 128, 128, device=dev, dtype=torch.float32)
            for i in range(N)
        ],
        dim=0,
    )
    o_ref, ht_ref = _ref_gdn_recurrence(
        qr.unsqueeze(0),
        kr.unsqueeze(0),
        vr.unsqueeze(0),
        gr.unsqueeze(0),
        br.unsqueeze(0),
        scale,
        initial_state=h0_ref,
        cu_seqlens=qsl,
    )
    o_ref = o_ref.squeeze(0)
    on_ref = _ref_gdn_gated_rmsnorm(
        o_ref, z_flat.reshape(L, HV, 128), norm_w, eps, True, is_silu
    )

    assert torch.equal(cs_full.view(torch.uint16), cs_ref.view(torch.uint16))
    assert torch.equal(cs_norm.view(torch.uint16), cs_ref.view(torch.uint16))
    ss_f_cmp = ss_full.view(torch.uint16) if ssm_dtype == torch.bfloat16 else ss_full
    ss_n_cmp = ss_norm.view(torch.uint16) if ssm_dtype == torch.bfloat16 else ss_norm
    assert torch.equal(ss_f_cmp, ss_n_cmp)
    assert _cos_sim(out_full, o_ref) > 0.999
    assert _rel_l2(out_full, o_ref) < 1.5e-2
    assert _cos_sim(out_norm, on_ref) > 0.999
    assert _rel_l2(out_norm, on_ref) < 1.5e-2
    for i in range(N):
        sl = int(slots[i].item())
        assert _rel_l2(ss_full[sl], ht_ref[i]) < (
            2e-2 if ssm_dtype == torch.bfloat16 else 1e-2
        )


# ---------------------------------------------------------------------------
# 5. Extreme BF16 Dynamic Range (1e20, 1e-20, cross-scale, exact 0.0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "v_scale,h_scale,q_scale",
    [
        (1e20, 0.0, 1.0),
        (0.0, 1e20, 1.0),
        (1e20, 1e20, 1.0),
        (1e-20, 1e-20, 1.0),
        (1e20, 1e-20, 1.0),
        (1e-20, 1e20, 1.0),
        (0.0, 0.0, 1.0),
        (1.0, 1.0, 1e20),  # arbitrary unnormalized q=1e20 in gdn_chunk_prefill
        (1e15, 1e15, 1e15),  # joint large q, v, H (product 1e30 < FP32 max)
    ],
)
@pytest.mark.parametrize("seq_len", [129, 600])  # hits BOTH v8 & v9_bv32
def test_gdn_bf16_extreme_dynamic_range(
    v_scale: float, h_scale: float, q_scale: float, seq_len: int
) -> None:
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(5000 + seq_len)
    H, HV = 2, 4
    q = (
        F.normalize(
            torch.randn(1, seq_len, H, 128, generator=gen, device=dev), p=2, dim=-1
        )
        * q_scale
    ).to(torch.bfloat16)
    k = F.normalize(
        torch.randn(1, seq_len, H, 128, generator=gen, device=dev), p=2, dim=-1
    ).to(torch.bfloat16)
    v = (
        torch.randn(1, seq_len, HV, 128, generator=gen, device=dev) * v_scale
    ).to(torch.bfloat16)
    g_step = -F.softplus(
        torch.randn(1, seq_len, HV, generator=gen, device=dev) - 1.5
    )
    beta = torch.sigmoid(torch.randn(1, seq_len, HV, generator=gen, device=dev))
    g_cs = _chunk_cumsum_f32(g_step)
    h0 = (
        torch.randn(1, HV, 128, 128, generator=gen, device=dev) * h_scale
    ).to(torch.bfloat16)
    scale = 128.0**-0.5

    o, ht = v100_ops.gdn_chunk_prefill(
        q, k, v, g_cs, beta, scale=scale, initial_state=h0, output_final_state=True
    )
    o_ref, ht_ref = _ref_gdn_recurrence(q, k, v, g_step, beta, scale, initial_state=h0)
    assert torch.isfinite(o).all(), f"NaN/Inf in o for {(v_scale, h_scale, q_scale)}"
    assert ht is not None and torch.isfinite(ht).all()
    if v_scale == 0.0 and h_scale == 0.0:
        assert torch.equal(o, torch.zeros_like(o))
        assert torch.equal(ht, torch.zeros_like(ht))
    else:
        assert _cos_sim(o, o_ref) > 0.998
        assert _rel_l2(o, o_ref) < 3e-2
        assert _rel_l2(ht, ht_ref) < 3e-2


def test_gdn_prefill_full_and_decode_extreme_v_h_bf16() -> None:
    """Verify gdn_prefill_full and gdn_decode_fused handle v=1e20, H=1e20, 0.0."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(5555)
    H, HV = 2, 4
    L = 130
    cdim = (2 * H + HV) * 128
    qsl = torch.tensor([0, L], dtype=torch.int32, device=dev)
    mixed_qkv = torch.randn(L, cdim, generator=gen, device=dev, dtype=torch.bfloat16)
    mixed_qkv[:, : 2 * H * 128] *= 0.2
    mixed_qkv[:, 2 * H * 128 :] *= 1e20  # extreme V!
    conv_w = torch.randn(cdim, 4, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    a = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    b = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    A_log = torch.randn(HV, generator=gen, device=dev, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
    cs = torch.zeros(3, cdim, 3, dtype=torch.bfloat16, device=dev)
    ss = (
        torch.randn(3, HV, 128, 128, generator=gen, device=dev, dtype=torch.bfloat16)
        * 1e20
    )
    slots = torch.tensor([1], dtype=torch.int32, device=dev)
    has_init = torch.tensor([True], dtype=torch.bool, device=dev)
    out = torch.empty(L, HV, 128, dtype=torch.bfloat16, device=dev)
    scale = 128.0**-0.5

    cs_ref = cs.clone()
    h0_ref = ss[1:2].float().clone()
    v100_ops.gdn_prefill_full(
        mixed_qkv, conv_w, None, cs, ss, has_init, slots, slots, has_init,
        qsl, None, a, b, A_log, dt_bias, out, H, scale,
    )
    assert torch.isfinite(out).all() and torch.isfinite(ss).all()
    qr, kr, vr, gr, br, _ = _ref_conv1d_post_conv_prefill(
        mixed_qkv, conv_w, None, cs_ref, has_init, slots, qsl, a, b, A_log, dt_bias, H
    )
    o_ref, ht_ref = _ref_gdn_recurrence(
        qr.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0),
        gr.unsqueeze(0), br.unsqueeze(0), scale, initial_state=h0_ref, cu_seqlens=qsl,
    )
    assert _cos_sim(out, o_ref.squeeze(0)) > 0.998
    assert _rel_l2(ss[1], ht_ref[0]) < 3e-2

    # Follow with 1-step BF16 decode on the 1e20 state!
    z1 = torch.randn(1, HV, 128, generator=gen, device=dev, dtype=torch.bfloat16)
    nw = torch.ones(128, dtype=torch.bfloat16, device=dev)
    out1 = torch.empty(1, HV, 128, dtype=torch.bfloat16, device=dev)
    v100_ops.gdn_decode_fused(
        mixed_qkv[:1], z1, b[:1], a[:1], conv_w, None, cs, ss, A_log, dt_bias,
        nw, slots, out1, H, scale, 1e-6, True,
    )
    assert torch.isfinite(out1).all() and torch.isfinite(ss).all()


# ---------------------------------------------------------------------------
# 6. Misaligned Fallback, Rollback, CUDA Graph Capture & opcheck
# ---------------------------------------------------------------------------


def test_gdn_bf16_misaligned_and_rollback(monkeypatch) -> None:
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        chunk_gated_delta_rule,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(6000)
    H, HV, L = 2, 4, 64

    # Misaligned buffer: offset by 1 BF16 element (2 bytes, not 16B aligned).
    raw = torch.randn(
        1 * L * HV * 128 + 1, generator=gen, device=dev, dtype=torch.bfloat16
    )
    v_mis = raw[1:].view(1, L, HV, 128)
    assert not v100_ops.is_16b_aligned(v_mis)
    q = F.normalize(
        torch.randn(1, L, H, 128, generator=gen, device=dev), p=2, dim=-1
    ).to(torch.bfloat16)
    k = F.normalize(
        torch.randn(1, L, H, 128, generator=gen, device=dev), p=2, dim=-1
    ).to(torch.bfloat16)
    g_step = -F.softplus(torch.randn(1, L, HV, generator=gen, device=dev) - 1.5)
    beta = torch.sigmoid(torch.randn(1, L, HV, generator=gen, device=dev))

    # Direct C++ op rejects misaligned tensor cleanly.
    out = torch.empty(1, L, HV, 128, dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError):
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
            q, k, v_mis, _chunk_cumsum_f32(g_step), beta,
            None, None, None, None, out, None, None, 128.0**-0.5,
        )

    # Python chunk_gated_delta_rule safely falls back to Triton on misaligned input.
    o_fb, _ = chunk_gated_delta_rule(q, k, v_mis, g_step, beta)
    assert o_fb.dtype == torch.bfloat16 and torch.isfinite(o_fb).all()

    # ATTPATT_V100_BF16=0 rollback disables BF16 GDN cleanly.
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.bfloat16) is False
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.float16) is True
    o_rb, _ = chunk_gated_delta_rule(q, k, v_mis.contiguous(), g_step, beta)
    assert o_rb.dtype == torch.bfloat16 and torch.isfinite(o_rb).all()


@pytest.mark.parametrize("B", [1, 32])
def test_gdn_bf16_cuda_graph_capture_and_replay(B: int) -> None:
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(7000 + B)
    H, HV = 4, 8
    cdim = (2 * H + HV) * 128
    v100_ops.ensure_prewarmed(dev)
    v100_ops.reserve_gdn_decode_workspace(
        dev, max_batch=64, num_k_heads=H, num_v_heads=HV
    )

    mixed_qkv = (
        torch.randn(B, cdim, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    )
    z = torch.randn(B, HV, 128, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    b = torch.randn(B, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    a = torch.randn(B, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    conv_w = torch.randn(cdim, 4, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    cs0 = (
        torch.randn(B + 2, cdim, 3, generator=gen, device=dev, dtype=torch.bfloat16)
        * 0.2
    )
    ss0 = (
        torch.randn(
            B + 2, HV, 128, 128, generator=gen, device=dev, dtype=torch.float32
        )
        * 0.1
    )
    A_log = torch.randn(HV, generator=gen, device=dev, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
    norm_w = torch.ones(128, dtype=torch.bfloat16, device=dev)
    slots = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
    scale = 128.0**-0.5

    # Eager reference.
    cs_eager, ss_eager = cs0.clone(), ss0.clone()
    out_eager = torch.empty(B, HV, 128, dtype=torch.bfloat16, device=dev)
    v100_ops.gdn_decode_fused(
        mixed_qkv, z, b, a, conv_w, None, cs_eager, ss_eager,
        A_log, dt_bias, norm_w, slots, out_eager, H, scale, 1e-6, True,
    )

    # Capture & replay inside CUDA Graph on a side stream.
    cs_cg, ss_cg = cs0.clone(), ss0.clone()
    out_cg = torch.empty_like(out_eager)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        v100_ops.gdn_decode_fused(
            mixed_qkv, z, b, a, conv_w, None, cs_cg, ss_cg,
            A_log, dt_bias, norm_w, slots, out_cg, H, scale, 1e-6, True,
        )
    torch.cuda.current_stream().wait_stream(s)

    cs_cg.copy_(cs0)
    ss_cg.copy_(ss0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        v100_ops.gdn_decode_fused(
            mixed_qkv, z, b, a, conv_w, None, cs_cg, ss_cg,
            A_log, dt_bias, norm_w, slots, out_cg, H, scale, 1e-6, True,
        )
    cs_cg.copy_(cs0)
    ss_cg.copy_(ss0)
    out_cg.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg.view(torch.uint16), out_eager.view(torch.uint16))
    assert torch.equal(ss_cg, ss_eager)
    assert torch.equal(cs_cg.view(torch.uint16), cs_eager.view(torch.uint16))


def test_gdn_bf16_opcheck() -> None:
    """Verify schema & Meta registration for all 5 GDN custom ops in BF16."""
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(8000)
    H, HV, L = 2, 4, 64
    cdim = (2 * H + HV) * 128
    qsl = torch.tensor([0, L], dtype=torch.int32, device=dev)
    ci = prepare_chunk_indices(qsl, 64).to(torch.int32).contiguous()
    mixed_qkv = (
        torch.randn(L, cdim, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    )
    z_flat = (
        torch.randn(L, HV * 128, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    )
    b = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    a = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    conv_w = torch.randn(cdim, 4, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
    cs = torch.zeros(3, cdim, 3, dtype=torch.bfloat16, device=dev)
    ss = torch.zeros(3, HV, 128, 128, dtype=torch.float32, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros(HV, dtype=torch.bfloat16, device=dev)
    nw = torch.ones(128, dtype=torch.bfloat16, device=dev)
    slots = torch.tensor([1], dtype=torch.int32, device=dev)
    has_init = torch.tensor([False], dtype=torch.bool, device=dev)
    scale = 128.0**-0.5

    ws_f32_dec = torch.empty(256 * 1024, dtype=torch.float32, device=dev)
    done_cnt = torch.zeros(1024, dtype=torch.int32, device=dev)
    out_dec = torch.empty(1, HV, 128, dtype=torch.bfloat16, device=dev)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.gdn_decode_fused_fp16,
        (
            mixed_qkv[:1], z_flat[:1], b[:1], a[:1], conv_w, None, cs.clone(),
            ss.clone(), A_log, dt_bias, nw, slots, out_dec, ws_f32_dec, done_cnt,
            H, scale, 1e-6, True,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )

    q_out = torch.empty(L, H, 128, dtype=torch.bfloat16, device=dev)
    k_out = torch.empty(L, H, 128, dtype=torch.bfloat16, device=dev)
    v_out = torch.empty(L, HV, 128, dtype=torch.bfloat16, device=dev)
    g_out = torch.empty(L, HV, dtype=torch.float32, device=dev)
    b_out = torch.empty(L, HV, dtype=torch.float32, device=dev)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.fused_conv1d_post_conv_prefill_fp16,
        (
            mixed_qkv, conv_w, None, cs.clone(), has_init, slots, qsl, ci,
            a, b, A_log, dt_bias, q_out, k_out, v_out, g_out, b_out,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )

    ws_chunk = torch.empty(L * (HV * 128 + H), dtype=torch.float16, device=dev)
    out_chunk = torch.empty(1, L, HV, 128, dtype=torch.bfloat16, device=dev)
    ht_chunk = torch.empty(1, HV, 128, 128, dtype=torch.float32, device=dev)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16,
        (
            q_out.unsqueeze(0), k_out.unsqueeze(0), v_out.unsqueeze(0),
            g_out.unsqueeze(0), b_out.unsqueeze(0), None, qsl, ci, None,
            out_chunk, ht_chunk, ws_chunk, scale,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )

    ws_f16 = torch.empty(L * (2 * H + 2 * HV) * 128, dtype=torch.float16, device=dev)
    ws_f32 = torch.empty(2 * ((L * HV + 63) & ~63), dtype=torch.float32, device=dev)
    out_full = torch.empty(L, HV, 128, dtype=torch.bfloat16, device=dev)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.gdn_prefill_full_fp16,
        (
            mixed_qkv, conv_w, None, cs.clone(), ss.clone(), has_init, slots,
            slots, has_init, qsl, ci, a, b, A_log, dt_bias, out_full,
            ws_f16, ws_f32, H, scale,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )

    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.gdn_prefill_full_norm_fp16,
        (
            mixed_qkv, conv_w, None, cs.clone(), ss.clone(), has_init, slots,
            slots, has_init, qsl, ci, a, b, A_log, dt_bias, z_flat, nw,
            out_full, ws_f16, ws_f32, H, scale, 1e-6, True, True,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )


# ---------------------------------------------------------------------------
# 7. Qwen2MoeMLP Fused BF16 Path (dense & shared expert with expert_gate)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_gate", [False, True])
def test_qwen2_moe_mlp_bf16_fused(with_gate: bool, monkeypatch) -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.models import qwen2_moe as q2m_mod

    dev = torch.device("cuda")
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    gen = torch.Generator(device=dev).manual_seed(9000 + int(with_gate))
    hidden, inter = 512, 256
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(VllmConfig()):
            eg = (
                lin_mod.ReplicatedLinear(
                    hidden, 1, bias=False, params_dtype=torch.bfloat16
                )
                if with_gate
                else None
            )
            mlp = q2m_mod.Qwen2MoeMLP(
                hidden_size=hidden,
                intermediate_size=inter,
                hidden_act="silu",
                expert_gate=eg,
                disable_tp=True,
            ).to(dev)
    finally:
        torch.set_default_dtype(prev_dtype)

    w_gu = (
        torch.randn(
            2 * inter, hidden, generator=gen, device=dev, dtype=torch.bfloat16
        )
        / math.sqrt(hidden)
    )
    w_dn = (
        torch.randn(hidden, inter, generator=gen, device=dev, dtype=torch.bfloat16)
        / math.sqrt(inter)
    )
    mlp.gate_up_proj.weight.data.copy_(w_gu)
    mlp.down_proj.weight.data.copy_(w_dn)
    w_eg = None
    if eg is not None:
        w_eg = (
            torch.randn(1, hidden, generator=gen, device=dev, dtype=torch.bfloat16)
            * 0.2
        )
        eg.weight.data.copy_(w_eg)

    mlp.gate_up_proj.quant_method.process_weights_after_loading(mlp.gate_up_proj)
    mlp.down_proj.quant_method.process_weights_after_loading(mlp.down_proj)
    if eg is not None:
        eg.quant_method.process_weights_after_loading(eg)

    fused_hits = []
    orig_fused = v100_bf16.apply_bf16_fused_mlp

    def _spy_fused(*args, **kwargs):
        res = orig_fused(*args, **kwargs)
        fused_hits.append(res is not None)
        return res

    monkeypatch.setattr(v100_bf16, "apply_bf16_fused_mlp", _spy_fused)

    x = torch.randn(16, hidden, generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    out = mlp(x)
    assert fused_hits == [True]

    gu_ref = x.float() @ w_gu.float().T
    ref = (F.silu(gu_ref[:, :inter]) * gu_ref[:, inter:]) @ w_dn.float().T
    if w_eg is not None:
        ref = torch.sigmoid(x.float() @ w_eg.float().T) * ref

    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    assert _cos_sim(out, ref) > 0.999
    assert _rel_l2(out, ref) < 2e-2


# ---------------------------------------------------------------------------
# 8. R5 Review Regression Tests (P0-2, P0-3, P1-1, P1-2, P1-3, P2-1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_fused_mlp", [False, True])
def test_qwen3_next_layer0_residual_none_no_mutation_cuda(
    use_fused_mlp: bool, monkeypatch
) -> None:
    """P0-2: Real V100 layer-0 Qwen3NextDecoderLayer never mutates inputs_embeds."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.model_executor.models import qwen3_next as q3n_mod

    dev = torch.device("cuda")
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    gen = torch.Generator(device=dev).manual_seed(9100 + int(use_fused_mlp))
    hidden, inter = 256, 128
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(VllmConfig()):
            layer = q3n_mod.Qwen3NextDecoderLayer.__new__(
                q3n_mod.Qwen3NextDecoderLayer
            )
            torch.nn.Module.__init__(layer)
            layer.layer_type = "full_attention"
            layer.use_attn_reduce_scatter_for_moe = False
            layer.layer_scale = False
            layer.input_layernorm = GemmaRMSNorm(hidden, eps=1e-6).to(dev)
            layer.post_attention_layernorm = GemmaRMSNorm(hidden, eps=1e-6).to(dev)
            layer.input_layernorm.weight.data.uniform_(-0.2, 0.2, generator=gen)
            layer.post_attention_layernorm.weight.data.uniform_(
                -0.2, 0.2, generator=gen
            )
            layer.self_attn = lambda hidden_states, positions: hidden_states * 0.5
            if use_fused_mlp:
                mlp = q3n_mod.Qwen3NextMLP(
                    hidden_size=hidden,
                    intermediate_size=inter,
                    hidden_act="silu",
                    disable_tp=True,
                ).to(dev)
                mlp.gate_up_proj.weight.data.normal_(0.0, 0.05, generator=gen)
                mlp.down_proj.weight.data.normal_(0.0, 0.05, generator=gen)
                mlp.gate_up_proj.quant_method.process_weights_after_loading(
                    mlp.gate_up_proj
                )
                mlp.down_proj.quant_method.process_weights_after_loading(
                    mlp.down_proj
                )
                layer.mlp = mlp
            else:
                layer.mlp = lambda x: x * 0.5
    finally:
        torch.set_default_dtype(prev_dtype)

    inputs_embeds = torch.randn(
        8, hidden, generator=gen, device=dev, dtype=torch.bfloat16
    )
    aux0 = inputs_embeds
    orig_bits = inputs_embeds.view(torch.uint16).clone()
    positions = torch.arange(8, device=dev, dtype=torch.int64)

    out_h, out_r = layer(
        hidden_states=inputs_embeds, residual=None, positions=positions
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_h).all() and torch.isfinite(out_r).all()
    assert out_r.data_ptr() != inputs_embeds.data_ptr()
    assert torch.equal(inputs_embeds.view(torch.uint16), orig_bits)
    assert torch.equal(aux0.view(torch.uint16), orig_bits)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdn_bf16_misaligned_state_guards_and_fallback(
    state_dtype: torch.dtype,
) -> None:
    """P0-3: C++ rejects misaligned/wrong-numel state cleanly; chunk.py falls back."""
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        chunk_gated_delta_rule,
    )
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(
        9200 + (1 if state_dtype == torch.bfloat16 else 0)
    )
    H, HV, L = 2, 4, 64
    q = F.normalize(
        torch.randn(1, L, H, 128, generator=gen, device=dev), p=2, dim=-1
    ).to(torch.bfloat16)
    k = F.normalize(
        torch.randn(1, L, H, 128, generator=gen, device=dev), p=2, dim=-1
    ).to(torch.bfloat16)
    v = torch.randn(1, L, HV, 128, generator=gen, device=dev, dtype=torch.bfloat16)
    g_step = -F.softplus(torch.randn(1, L, HV, generator=gen, device=dev) - 1.5)
    g_cs = _chunk_cumsum_f32(g_step)
    beta = torch.sigmoid(torch.randn(1, L, HV, generator=gen, device=dev))
    out = torch.empty_like(v)
    scale = 128.0**-0.5

    # Offset by 1 element: 4B (not 8B aligned) for FP32, 2B (not 4B aligned) for BF16.
    raw_st = (
        torch.randn(1 * HV * 128 * 128 + 1, generator=gen, device=dev).to(state_dtype)
        * 0.1
    )
    h0_mis = raw_st[1:].view(1, HV, 128, 128)
    ht_mis = torch.empty(
        1 * HV * 128 * 128 + 1, dtype=state_dtype, device=dev
    )[1:].view(1, HV, 128, 128)
    assert not v100_ops.is_16b_aligned(h0_mis)

    # 1. Direct C++ gdn_chunk_prefill_fp16 rejects misaligned h0, ht, and bad numel.
    with pytest.raises(RuntimeError, match="initial_state"):
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
            q, k, v, g_cs, beta, h0_mis, None, None, None, out, None, None, scale
        )
    with pytest.raises(RuntimeError, match="final_state"):
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
            q, k, v, g_cs, beta, None, None, None, None, out, ht_mis, None, scale
        )
    h0_bad_sz = torch.zeros(1, HV, 64, 128, dtype=state_dtype, device=dev)
    with pytest.raises(RuntimeError, match="initial_state"):
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
            q, k, v, g_cs, beta, h0_bad_sz, None, None, None, out, None, None, scale
        )
    with pytest.raises(RuntimeError, match="final_state"):
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
            q, k, v, g_cs, beta, None, None, None, None, out, h0_bad_sz, None, scale
        )

    # 2. Direct C++ gdn_prefill_full_fp16 rejects misaligned ssm_state via TORCH_CHECK.
    cdim = (2 * H + HV) * 128
    qsl = torch.tensor([0, L], dtype=torch.int32, device=dev)
    ci = prepare_chunk_indices(qsl, 64).to(torch.int32).contiguous()
    mixed_qkv = torch.randn(L, cdim, generator=gen, device=dev, dtype=torch.bfloat16)
    conv_w = torch.randn(cdim, 4, generator=gen, device=dev, dtype=torch.bfloat16)
    cs = torch.zeros(3, cdim, 3, dtype=torch.bfloat16, device=dev)
    ss_raw = torch.zeros(3 * HV * 128 * 128 + 1, dtype=state_dtype, device=dev)
    ss_mis = ss_raw[1:].view(3, HV, 128, 128)
    slots = torch.tensor([1], dtype=torch.int32, device=dev)
    has_init = torch.tensor([True], dtype=torch.bool, device=dev)
    a_t = torch.zeros(L, HV, dtype=torch.bfloat16, device=dev)
    b_t = torch.zeros(L, HV, dtype=torch.bfloat16, device=dev)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_b = torch.zeros(HV, dtype=torch.bfloat16, device=dev)
    out_full = torch.empty(L, HV, 128, dtype=torch.bfloat16, device=dev)
    ws16 = torch.empty(L * (2 * H + 2 * HV) * 128, dtype=torch.float16, device=dev)
    ws32 = torch.empty(2 * ((L * HV + 63) & ~63), dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match="ssm_state"):
        torch.ops._attpatt_v100_ops.gdn_prefill_full_fp16(
            mixed_qkv, conv_w, None, cs, ss_mis, has_init, slots, slots, has_init,
            qsl, ci, a_t, b_t, A_log, dt_b, out_full, ws16, ws32, H, scale,
        )

    # 3. Python chunk_gated_delta_rule cleanly falls back to Triton on misaligned h0!
    o_fb, ht_fb = chunk_gated_delta_rule(
        q, k, v, g_step, beta, initial_state=h0_mis, output_final_state=True
    )
    o_ref, ht_ref = _ref_gdn_recurrence(
        q, k, v, g_step, beta, scale, initial_state=h0_mis
    )
    torch.cuda.synchronize()
    assert o_fb.dtype == torch.bfloat16 and torch.isfinite(o_fb).all()
    assert ht_fb is not None and torch.isfinite(ht_fb).all()
    assert _cos_sim(o_fb, o_ref) > 0.999
    assert _rel_l2(ht_fb, ht_ref) < 2e-2


@pytest.mark.parametrize("seq_len", [128, 576])  # hits BOTH v8 and v9_bv32
@pytest.mark.parametrize("case", ["tiny_beta", "tiny_edec", "tiny_v_normal_h"])
def test_gdn_prefill_full_bf16_fast_chunk_underflow_guards(
    seq_len: int, case: str
) -> None:
    """P1-1: fast_chunk must fall back on tiny beta, tiny edec, or tiny v + normal H."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(9300 + seq_len)
    H, HV = 2, 4
    L = seq_len
    t_start = L - 64
    cdim = (2 * H + HV) * 128
    qsl = torch.tensor([0, L], dtype=torch.int32, device=dev)

    # Identity depthwise conv on last tap (w[..., 3] = 1) so conv(x) = silu(x).
    conv_w = torch.zeros(cdim, 4, dtype=torch.bfloat16, device=dev)
    conv_w[:, 3] = 1.0
    mixed_qkv = torch.zeros(L, cdim, dtype=torch.bfloat16, device=dev)
    # Positive Q/K so silu(x) > 0 and L2-norm produces well-conditioned unit vectors.
    mixed_qkv[:, : 2 * H * 128] = (
        torch.rand(L, 2 * H * 128, generator=gen, device=dev, dtype=torch.bfloat16)
        + 0.5
    )
    a = torch.full((L, HV), -4.0, dtype=torch.bfloat16, device=dev)
    b = torch.zeros((L, HV), dtype=torch.bfloat16, device=dev)
    A_log = torch.full((HV,), -4.0, dtype=torch.float32, device=dev)
    dt_bias = torch.zeros((HV,), dtype=torch.bfloat16, device=dev)
    cs = torch.zeros(3, cdim, 3, dtype=torch.bfloat16, device=dev)
    ss = torch.zeros(3, HV, 128, 128, dtype=torch.float32, device=dev)
    has_init = torch.tensor([False], dtype=torch.bool, device=dev)

    if case == "tiny_beta":
        # Isolates min_beta < 1e-2: v ~ 1.0, edec ~ 1.0, beta = sigmoid(-18) ~ 1.5e-8.
        mixed_qkv[:, 2 * H * 128 :] = (
            torch.rand(L, HV * 128, generator=gen, device=dev, dtype=torch.bfloat16)
            + 0.5
        )
        b.fill_(-18.0)
    elif case == "tiny_edec":
        # Isolates min_edec < 1e-2: v ~ 1.0 at chunk start, beta = 0.5, k = 0 on rest
        # (so Ai == I with no FP16 Ai underflow), edec = exp(g_last - g[t0]) ~ 2.8e-10.
        mixed_qkv[t_start, 2 * H * 128 :] = (
            torch.rand(HV * 128, generator=gen, device=dev, dtype=torch.bfloat16) + 0.5
        )
        mixed_qkv[t_start + 1 : L, H * 128 : 2 * H * 128] = 0.0
        A_log.fill_(0.0)
        a.fill_(-10.0)
        a[t_start + 1 : L, :] = -0.85
    else:
        # Isolates 0 < bmax_v < 1e-2 with normal H: H=1.0 on k-dims [0..63], Q/K
        # nonzero ONLY on k-dims [64..127], beta=0.5, edec~0.98, v~2e-8 on last chunk!
        q_view = mixed_qkv[:, : H * 128].view(L, H, 128)
        k_view = mixed_qkv[:, H * 128 : 2 * H * 128].view(L, H, 128)
        q_view[:, :, :64] = 0.0
        k_view[:, :, :64] = 0.0
        mixed_qkv[t_start:L, 2 * H * 128 :] = (
            torch.rand(64, HV * 128, generator=gen, device=dev, dtype=torch.bfloat16)
            + 0.5
        ) * 2e-8
        ss[1, :, :, :64] = 1.0
        has_init = torch.tensor([True], dtype=torch.bool, device=dev)

    slots = torch.tensor([1], dtype=torch.int32, device=dev)
    scale = 128.0**-0.5
    out = torch.empty(L, HV, 128, dtype=torch.bfloat16, device=dev)
    cs_ref = cs.clone()
    h0_ref = ss[1:2].float().clone() if bool(has_init[0]) else None

    v100_ops.gdn_prefill_full(
        mixed_qkv, conv_w, None, cs, ss, has_init, slots, slots, has_init,
        qsl, None, a, b, A_log, dt_bias, out, H, scale,
    )
    qr, kr, vr, gr, br, _ = _ref_conv1d_post_conv_prefill(
        mixed_qkv, conv_w, None, cs_ref, has_init, slots, qsl, a, b, A_log, dt_bias, H
    )
    o_ref, ht_ref = _ref_gdn_recurrence(
        qr.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0),
        gr.unsqueeze(0), br.unsqueeze(0), scale, initial_state=h0_ref, cu_seqlens=qsl,
    )
    o_ref = o_ref.squeeze(0)
    assert torch.isfinite(out).all() and torch.isfinite(ss[1]).all()
    if case == "tiny_edec":
        assert float(ht_ref[0].abs().max()) > 1e-12
        assert _cos_sim(ss[1], ht_ref[0]) > 0.998
        assert _rel_l2(ss[1], ht_ref[0]) < 3e-2
    elif case == "tiny_v_normal_h":
        assert float(o_ref[t_start:L].abs().max()) > 1e-12
        assert _cos_sim(out[t_start:L], o_ref[t_start:L]) > 0.998
        assert _rel_l2(out[t_start:L], o_ref[t_start:L]) < 3e-2
        assert float(ht_ref[0, :, :, 64:].abs().max()) > 1e-12
        assert _cos_sim(ss[1, :, :, 64:], ht_ref[0, :, :, 64:]) > 0.998
        assert _rel_l2(ss[1, :, :, 64:], ht_ref[0, :, :, 64:]) < 3e-2
    else:
        assert float(o_ref.abs().max()) > 1e-12
        assert _cos_sim(out, o_ref) > 0.998
        assert _rel_l2(out, o_ref) < 3e-2


@pytest.mark.parametrize("seq_len", [129, 600])  # hits BOTH v8 and v9_bv32
@pytest.mark.parametrize("api", ["chunk_prefill", "prefill_full"])
def test_gdn_bf16_inf_row_does_not_poison_finite_1e20_rows(
    seq_len: int, api: str
) -> None:
    """P1-2: +-Inf in H rows [0, 1] must never poison independent finite 1e20 rows."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(9400 + seq_len)
    H, HV = 2, 4
    L = seq_len
    scale = 128.0**-0.5

    if api == "chunk_prefill":
        q = F.normalize(
            torch.randn(1, L, H, 128, generator=gen, device=dev), p=2, dim=-1
        ).to(torch.bfloat16)
        k = F.normalize(
            torch.randn(1, L, H, 128, generator=gen, device=dev), p=2, dim=-1
        ).to(torch.bfloat16)
        v = (
            torch.randn(1, L, HV, 128, generator=gen, device=dev) * 1e20
        ).to(torch.bfloat16)
        v[..., :2] = 0.0
        g_step = -F.softplus(
            torch.randn(1, L, HV, generator=gen, device=dev) - 1.5
        )
        beta = torch.sigmoid(torch.randn(1, L, HV, generator=gen, device=dev))
        g_cs = _chunk_cumsum_f32(g_step)

        h0_clean = (
            torch.randn(1, HV, 128, 128, generator=gen, device=dev) * 1e20
        ).to(torch.float32)
        h0_clean[:, :, :2, :] = 0.0
        h0_inf = h0_clean.clone()
        h0_inf[:, :, 0, :] = float("inf")
        h0_inf[:, :, 1, :] = float("-inf")

        o, ht = v100_ops.gdn_chunk_prefill(
            q, k, v, g_cs, beta, scale=scale, initial_state=h0_inf,
            output_final_state=True,
        )
        o_ref, ht_ref = _ref_gdn_recurrence(
            q, k, v, g_step, beta, scale, initial_state=h0_clean
        )
        o_fin, ht_fin = o[..., 2:], ht[:, :, 2:, :]
        or_fin, htr_fin = o_ref[..., 2:], ht_ref[:, :, 2:, :]
    else:
        cdim = (2 * H + HV) * 128
        qsl = torch.tensor([0, L], dtype=torch.int32, device=dev)
        conv_w = torch.zeros(cdim, 4, dtype=torch.bfloat16, device=dev)
        conv_w[:, 3] = 1.0
        mixed_qkv = torch.randn(
            L, cdim, generator=gen, device=dev, dtype=torch.bfloat16
        )
        mixed_qkv[:, : 2 * H * 128] *= 0.25
        v_part = mixed_qkv[:, 2 * H * 128 :].view(L, HV, 128)
        v_part.mul_(1e20)
        v_part[:, :, :2] = 0.0
        a = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
        b = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
        A_log = torch.randn(HV, generator=gen, device=dev, dtype=torch.float32) * 0.1
        dt_b = torch.randn(HV, generator=gen, device=dev, dtype=torch.bfloat16) * 0.1
        cs = torch.zeros(3, cdim, 3, dtype=torch.bfloat16, device=dev)
        ss_clean = torch.zeros(3, HV, 128, 128, dtype=torch.float32, device=dev)
        ss_clean[1] = (
            torch.randn(HV, 128, 128, generator=gen, device=dev) * 1e20
        )
        ss_clean[1, :, :2, :] = 0.0
        ss_inf = ss_clean.clone()
        ss_inf[1, :, 0, :] = float("inf")
        ss_inf[1, :, 1, :] = float("-inf")
        slots = torch.tensor([1], dtype=torch.int32, device=dev)
        has_init = torch.tensor([True], dtype=torch.bool, device=dev)
        out = torch.empty(L, HV, 128, dtype=torch.bfloat16, device=dev)
        cs_ref = cs.clone()

        v100_ops.gdn_prefill_full(
            mixed_qkv, conv_w, None, cs, ss_inf, has_init, slots, slots, has_init,
            qsl, None, a, b, A_log, dt_b, out, H, scale,
        )
        qr, kr, vr, gr, br, _ = _ref_conv1d_post_conv_prefill(
            mixed_qkv, conv_w, None, cs_ref, has_init, slots, qsl, a, b, A_log, dt_b, H
        )
        o_ref, ht_ref = _ref_gdn_recurrence(
            qr.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0),
            gr.unsqueeze(0), br.unsqueeze(0), scale,
            initial_state=ss_clean[1:2], cu_seqlens=qsl,
        )
        o_fin, ht_fin = out[..., 2:], ss_inf[1, :, 2:, :]
        or_fin, htr_fin = o_ref.squeeze(0)[..., 2:], ht_ref[0, :, 2:, :]

    assert torch.isfinite(o_fin).all(), (
        f"Inf row poisoned finite 1e20 output rows ({api}, L={seq_len})"
    )
    assert torch.isfinite(ht_fin).all(), (
        f"Inf row poisoned finite 1e20 state rows ({api}, L={seq_len})"
    )
    assert _cos_sim(o_fin, or_fin) > 0.998
    assert _rel_l2(o_fin, or_fin) < 3e-2
    assert _rel_l2(ht_fin, htr_fin) < 3e-2


@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("init_mode", ["none", "bf16", "fp32"])
def test_gdn_chunk_prefill_zero_len_final_state(
    varlen: bool, init_mode: str
) -> None:
    """P1-3: T=0 with output_final_state=True must return h0.float().clone() or 0s."""
    dev = torch.device("cuda")
    N, H, HV = 2, 2, 4
    B = 1 if varlen else N
    cu = torch.zeros(N + 1, dtype=torch.int32, device=dev) if varlen else None

    # Seed CUDA caching allocator with NaNs of exact final_state size so uninit
    # torch.empty() reuses poisoned memory!
    poison = torch.full(
        (N, HV, 128, 128), float("nan"), dtype=torch.float32, device=dev
    )
    del poison

    q = torch.empty(B, 0, H, 128, dtype=torch.bfloat16, device=dev)
    k = torch.empty(B, 0, H, 128, dtype=torch.bfloat16, device=dev)
    v = torch.empty(B, 0, HV, 128, dtype=torch.bfloat16, device=dev)
    g = torch.empty(B, 0, HV, dtype=torch.float32, device=dev)
    beta = torch.empty(B, 0, HV, dtype=torch.float32, device=dev)
    h0 = None
    if init_mode == "bf16":
        h0 = torch.full((N, HV, 128, 128), 1.25, dtype=torch.bfloat16, device=dev)
    elif init_mode == "fp32":
        h0 = torch.full((N, HV, 128, 128), 1.25, dtype=torch.float32, device=dev)

    o, ht = v100_ops.gdn_chunk_prefill(
        q, k, v, g, beta, scale=128.0**-0.5, initial_state=h0,
        output_final_state=True, cu_seqlens=cu,
    )
    assert o.shape == (B, 0, HV, 128)
    assert (
        ht is not None
        and ht.dtype == torch.float32
        and ht.shape == (N, HV, 128, 128)
    )
    assert torch.isfinite(ht).all()
    if h0 is None:
        assert torch.equal(ht, torch.zeros_like(ht))
    else:
        assert ht.data_ptr() != h0.data_ptr()
        assert torch.equal(ht, h0.to(torch.float32))


def test_gdn_prefill_full_norm_oversized_out_preserves_state() -> None:
    """P1-3: Oversized out in gdn_prefill_full_norm must fail BEFORE mutating state."""
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(9500)
    H, HV, L = 2, 4, 64
    cdim = (2 * H + HV) * 128
    qsl = torch.tensor([0, L], dtype=torch.int32, device=dev)
    ci = prepare_chunk_indices(qsl, 64).to(torch.int32).contiguous()
    mixed_qkv = torch.randn(L, cdim, generator=gen, device=dev, dtype=torch.bfloat16)
    z_flat = torch.randn(L, HV * 128, generator=gen, device=dev, dtype=torch.bfloat16)
    conv_w = torch.randn(cdim, 4, generator=gen, device=dev, dtype=torch.bfloat16)
    cs = torch.randn(3, cdim, 3, generator=gen, device=dev, dtype=torch.bfloat16)
    ss = torch.randn(3, HV, 128, 128, generator=gen, device=dev, dtype=torch.float32)
    cs_orig = cs.view(torch.uint16).clone()
    ss_orig = ss.clone()
    slots = torch.tensor([1], dtype=torch.int32, device=dev)
    has_init = torch.tensor([True], dtype=torch.bool, device=dev)
    a = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16)
    b = torch.randn(L, HV, generator=gen, device=dev, dtype=torch.bfloat16)
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_b = torch.zeros(HV, dtype=torch.bfloat16, device=dev)
    nw = torch.ones(128, dtype=torch.bfloat16, device=dev)
    ws16 = torch.empty(L * (2 * H + 2 * HV) * 128, dtype=torch.float16, device=dev)
    ws32 = torch.empty(2 * ((L * HV + 63) & ~63), dtype=torch.float32, device=dev)
    out_oversized = torch.empty(L * HV * 128 + 128, dtype=torch.bfloat16, device=dev)

    with pytest.raises(RuntimeError):
        torch.ops._attpatt_v100_ops.gdn_prefill_full_norm_fp16(
            mixed_qkv, conv_w, None, cs, ss, has_init, slots, slots, has_init,
            qsl, ci, a, b, A_log, dt_b, z_flat, nw, out_oversized, ws16, ws32,
            H, 128.0**-0.5, 1e-6, True, True,
        )
    torch.cuda.synchronize()
    assert torch.equal(cs.view(torch.uint16), cs_orig)
    assert torch.equal(ss, ss_orig)


@pytest.mark.parametrize("H,HV", [(4, 4), (4, 8)])  # v8 and v10_gva2
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gdn_chunk_prefill_large_g_span_no_uninit_smem(
    H: int, HV: int, dtype: torch.dtype
) -> None:
    """P2-1: span > 140 takes slow exp path without reading uninitialized s_eg."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(9600 + H + HV)
    L = 64
    q = F.normalize(
        torch.randn(1, L, H, 128, generator=gen, device=dev), p=2, dim=-1
    ).to(dtype)
    k = F.normalize(
        torch.randn(1, L, H, 128, generator=gen, device=dev), p=2, dim=-1
    ).to(dtype)
    v = (torch.randn(1, L, HV, 128, generator=gen, device=dev) * 0.5).to(dtype)
    g_step = torch.full((1, L, HV), -3.0, dtype=torch.float32, device=dev)
    g_cs = _chunk_cumsum_f32(g_step)  # span = 63 * 3.0 = 189 > 140!
    beta = torch.full((1, L, HV), 0.5, dtype=torch.float32, device=dev)
    scale = 128.0**-0.5

    o, ht = v100_ops.gdn_chunk_prefill(
        q, k, v, g_cs, beta, scale=scale, output_final_state=True
    )
    o_ref, ht_ref = _ref_gdn_recurrence(q, k, v, g_step, beta, scale)
    assert torch.isfinite(o).all() and ht is not None and torch.isfinite(ht).all()
    assert _cos_sim(o, o_ref) > 0.999
    assert _rel_l2(o, o_ref) < 2e-2
    assert _rel_l2(ht, ht_ref) < 2e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_norm", [False, True])
def test_r65_gdn_prefill_full_null_block_id_slot0_not_mutated(
    dtype: torch.dtype, use_norm: bool
) -> None:
    """A-05: NULL_BLOCK_ID=0 must leave both conv_state[0] and ssm_state[0] intact."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(6505 + int(use_norm))
    H, HV, L = 2, 4, 32
    cdim = (2 * H + HV) * 128
    mixed_qkv = torch.randn(L, cdim, generator=gen, device=dev, dtype=dtype) * 0.2
    conv_w = torch.randn(cdim, 4, generator=gen, device=dev, dtype=dtype) * 0.1
    cs = torch.randn(3, cdim, 3, generator=gen, device=dev, dtype=dtype)
    ss = torch.randn(3, HV, 128, 128, generator=gen, device=dev, dtype=torch.float32)
    cs0_orig = cs[0].clone()
    ss0_orig = ss[0].clone()

    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    has_init = torch.tensor([True], dtype=torch.bool, device=dev)
    qsl = torch.tensor([0, L], dtype=torch.int32, device=dev)
    a = torch.randn(L, HV, generator=gen, device=dev, dtype=dtype) * 0.1
    b = torch.randn(L, HV, generator=gen, device=dev, dtype=dtype) * 0.1
    A_log = torch.zeros(HV, dtype=torch.float32, device=dev)
    dt_b = torch.zeros(HV, dtype=dtype, device=dev)
    out = torch.empty((L, HV, 128), dtype=dtype, device=dev)

    if use_norm:
        z_flat = torch.randn(L, HV * 128, generator=gen, device=dev, dtype=dtype)
        nw = torch.ones(128, dtype=dtype, device=dev)
        v100_ops.gdn_prefill_full_norm(
            mixed_qkv, conv_w, None, cs, ss, has_init, slots, slots, has_init,
            qsl, None, a, b, A_log, dt_b, z_flat, nw, out, H, 128.0**-0.5, 1e-6,
        )
    else:
        v100_ops.gdn_prefill_full(
            mixed_qkv, conv_w, None, cs, ss, has_init, slots, slots, has_init,
            qsl, None, a, b, A_log, dt_b, out, H, 128.0**-0.5,
        )
    torch.cuda.synchronize()
    assert torch.equal(cs[0].view(torch.uint16), cs0_orig.view(torch.uint16))
    assert torch.equal(ss[0], ss0_orig)


def test_r65_gdn_chunk_prefill_missing_chunk_indices_and_bad_shapes_checked() -> None:
    """A-17: cu_seqlens!=None with chunk_indices=None raises TORCH_CHECK, not UB."""
    dev = torch.device("cuda")
    q = torch.randn(1, 32, 2, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 32, 2, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, 32, 4, 128, device=dev, dtype=torch.bfloat16)
    g = torch.zeros(1, 32, 4, device=dev, dtype=torch.float32)
    beta = torch.zeros(1, 32, 4, device=dev, dtype=torch.float32)
    out = torch.empty_like(v)
    cu = torch.tensor([0, 32], dtype=torch.int32, device=dev)

    with pytest.raises(RuntimeError, match="chunk_indices"):
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
            q, k, v, g, beta, None, cu, None, None, out, None, None, 128.0**-0.5
        )
    with pytest.raises(RuntimeError, match="g must have shape"):
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
            q, k, v, g[:, :, :2].contiguous(), beta, None, None, None, None,
            out, None, None, 128.0**-0.5,
        )
    with pytest.raises(RuntimeError, match="beta must have shape"):
        torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
            q, k, v, g, beta[:, :, :2].contiguous(), None, None, None, None,
            out, None, None, 128.0**-0.5,
        )
