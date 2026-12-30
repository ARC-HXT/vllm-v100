# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physical V100 CUDA tests for native BF16 prefill & bidirectional attention."""

from __future__ import annotations

import math

import pytest
import torch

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
    return float((af - bf).norm() / bf.norm().clamp_min(1e-300))


def _make_paged_kv(
    k_seqs: list[torch.Tensor],
    v_seqs: list[torch.Tensor],
    page: int,
    *,
    strided_vllm: bool = True,
    seed: int = 0,
):
    """Pack per-request [L_i, Hkv, D] tensors into paged KV + block_table."""
    dev = k_seqs[0].device
    dtype = k_seqs[0].dtype
    hkv, d = k_seqs[0].shape[1], k_seqs[0].shape[2]
    num_reqs = len(k_seqs)
    blocks_per_req = [(ks.shape[0] + page - 1) // page for ks in k_seqs]
    max_blks = max(blocks_per_req)
    total_blks = sum(blocks_per_req) + 2

    g = torch.Generator(device="cpu").manual_seed(seed + 13)
    perm = torch.randperm(total_blks, generator=g).tolist()

    if strided_vllm:
        raw = torch.zeros(total_blks, hkv, page, 2 * d, dtype=dtype, device=dev)
        k_cache = raw[..., :d].permute(0, 2, 1, 3)
        v_cache = raw[..., d:].permute(0, 2, 1, 3)
    else:
        k_cache = torch.zeros(total_blks, page, hkv, d, dtype=dtype, device=dev)
        v_cache = torch.zeros(total_blks, page, hkv, d, dtype=dtype, device=dev)

    bt = torch.zeros(num_reqs, max_blks, dtype=torch.int32, device=dev)
    cursor = 0
    for r, (ks, vs) in enumerate(zip(k_seqs, v_seqs)):
        seq_l = ks.shape[0]
        nb = (seq_l + page - 1) // page
        for p in range(nb):
            blk = perm[cursor]
            cursor += 1
            bt[r, p] = blk
            s0 = p * page
            s1 = min(seq_l, s0 + page)
            k_cache[blk, : s1 - s0] = ks[s0:s1]
            v_cache[blk, : s1 - s0] = vs[s0:s1]
    return k_cache, v_cache, bt


def _ref_causal_prefill(
    q: torch.Tensor,
    k_seqs: list[torch.Tensor],
    v_seqs: list[torch.Tensor],
    q_lens: list[int],
    scale: float,
    window: int = 0,
    softcap: float = 0.0,
) -> torch.Tensor:
    """Exact FP32 reference for varlen causal / sliding-window / softcap prefill."""
    hq = q.shape[1]
    hkv = k_seqs[0].shape[1]
    gq = hq // hkv
    out = torch.empty_like(q, dtype=torch.float32)
    off = 0
    for m, ks, vs in zip(q_lens, k_seqs, v_seqs):
        seq_l = ks.shape[0]
        qb = q[off : off + m].float()
        kf = ks.float()
        vf = vs.float()
        q_pos = torch.arange(seq_l - m, seq_l, device=q.device)[:, None]
        k_pos = torch.arange(seq_l, device=q.device)[None, :]
        valid = k_pos <= q_pos
        if window > 0:
            valid = valid & (k_pos >= (q_pos - window + 1))
        for h in range(hq):
            kvh = h // gq
            scores = (qb[:, h, :] @ kf[:, kvh, :].t()) * scale
            if softcap > 0.0:
                scores = softcap * torch.tanh(scores / softcap)
            scores = scores.masked_fill(~valid, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[off : off + m, h, :] = probs @ vf[:, kvh, :]
        off += m
    return out


def _ref_bidir_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_lens: list[int],
    scale: float,
) -> torch.Tensor:
    """Exact FP32 reference for varlen bidirectional MHA/GQA attention."""
    hq = q.shape[1]
    hkv = k.shape[1]
    gq = hq // hkv
    out = torch.empty_like(q, dtype=torch.float32)
    off = 0
    for seq_l in seq_lens:
        qb = q[off : off + seq_l].float()
        kb = k[off : off + seq_l].float()
        vb = v[off : off + seq_l].float()
        for h in range(hq):
            kvh = h // gq
            scores = (qb[:, h, :] @ kb[:, kvh, :].t()) * scale
            probs = torch.softmax(scores, dim=-1)
            out[off : off + seq_l, h, :] = probs @ vb[:, kvh, :]
        off += seq_l
    return out


@pytest.mark.parametrize("head_dim", [128, 256, 512])
@pytest.mark.parametrize("group_size", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "window,softcap",
    [(0, 0.0), (128, 0.0), (512, 30.0), (0, 50.0)],
)
def test_sw_prefill_bf16_geometry_matrix(
    head_dim: int, group_size: int, window: int, softcap: float
) -> None:
    """sw_prefill_bf16 matches FP32 ref across D={128,256,512}, G={1,2,4,8}, SW/cap."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(
        3000 + head_dim + group_size * 17 + window + int(softcap)
    )
    hkv = 1 if (head_dim == 512 and group_size == 8) else 2
    hq = hkv * group_size
    m, seq_l, page = 73, 197, 16
    q = torch.randn(m, hq, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(
        seq_l, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    vs = torch.randn(
        seq_l, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    k_cache, v_cache, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=m)
    cu_q = torch.tensor([0, m], dtype=torch.int32, device=dev)
    seqused_k = torch.tensor([seq_l], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(head_dim)

    v100_ops.sw_prefill_bf16(
        q, k_cache, v_cache, out, bt, cu_q, seqused_k, m, scale,
        window=window, softcap=softcap,
    )
    ref = _ref_causal_prefill(q, [ks], [vs], [m], scale, window=window, softcap=softcap)

    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) > 0.9997
    assert _rel_l2(out, ref) < 1.5e-2


@pytest.mark.parametrize("page", [12, 16, 24, 32])
@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_sw_prefill_bf16_pages_and_mixed_varlen(page: int, head_dim: int) -> None:
    """Pow2 & non-pow2 pages, mixed M=[1, 65, 193], chunked L > M, strided KV."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(4000 + page * 31 + head_dim)
    hkv, gq = 2, 4
    hq = hkv * gq
    q_lens = [1, 65, 193]
    k_lens = [37, 200, 311]
    q = torch.randn(
        sum(q_lens), hq, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    k_seqs = [
        torch.randn(kl, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
        for kl in k_lens
    ]
    v_seqs = [
        torch.randn(kl, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
        for kl in k_lens
    ]
    k_cache, v_cache, bt = _make_paged_kv(
        k_seqs, v_seqs, page, strided_vllm=True, seed=page + head_dim
    )
    cu_q = torch.tensor([0, 1, 66, 259], dtype=torch.int32, device=dev)
    seqused_k = torch.tensor(k_lens, dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(head_dim)

    v100_ops.sw_prefill_bf16(
        q, k_cache, v_cache, out, bt, cu_q, seqused_k, max(q_lens), scale,
        window=1024 if page == 24 else 0, softcap=0.0,
    )
    ref = _ref_causal_prefill(
        q, k_seqs, v_seqs, q_lens, scale,
        window=1024 if page == 24 else 0, softcap=0.0,
    )
    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) > 0.9997
    assert _rel_l2(out, ref) < 1.5e-2


@pytest.mark.parametrize("seq_len", [1, 7, 63, 129, 257, 2048])
def test_sw_prefill_bf16_unaligned_and_long_2m_d128(seq_len: int) -> None:
    """Exercise MTILES=1, MTILES=2 (L=2048), GQA-4 fast paths, and unaligned lengths."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(5000 + seq_len)
    hq, hkv, d, page = 32, 8, 128, 16
    q = torch.randn(seq_len, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(seq_len, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    vs = torch.randn(seq_len, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    k_cache, v_cache, bt = _make_paged_kv(
        [ks], [vs], page, strided_vllm=True, seed=seq_len
    )
    cu_q = torch.tensor([0, seq_len], dtype=torch.int32, device=dev)
    seqused_k = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(d)

    v100_ops.sw_prefill_bf16(
        q, k_cache, v_cache, out, bt, cu_q, seqused_k, seq_len, scale,
        window=0, softcap=0.0,
    )
    # Verify exact FP32 ref on sampled heads for L=2048 (all heads for L<=257).
    check_heads = list(range(hq)) if seq_len <= 257 else [0, 7, 15, 31]
    kf = ks.float()
    vf = vs.float()
    qf = q.float()
    mask = torch.triu(
        torch.ones(seq_len, seq_len, device=dev, dtype=torch.bool), diagonal=1
    )
    assert torch.isfinite(out).all()
    for h in check_heads:
        kvh = h // 4
        scores = (qf[:, h, :] @ kf[:, kvh, :].t()) * scale
        scores = scores.masked_fill(mask, float("-inf"))
        ref_h = torch.softmax(scores, dim=-1) @ vf[:, kvh, :]
        assert _cos_sim(out[:, h, :], ref_h) > 0.9997
        assert _rel_l2(out[:, h, :], ref_h) < 1.5e-2


@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_sw_prefill_bf16_adversarial_outliers_zero_v_and_nan(head_dim: int) -> None:
    """Intra-tile 1e10+1.0 V outliers, 1e30/1e-30 Q/K/V, zero-V/masked tiles, NaN."""
    dev = torch.device("cuda")
    hq, hkv, page = 4, 2, 16
    scale = 1.0 / math.sqrt(head_dim)

    # 1. Intra-tile 1e10 + 1.0 V outliers in the SAME KV tile (k=0..31).
    seq_l = 48
    g = torch.Generator(device=dev).manual_seed(6000 + head_dim)
    q = torch.randn(seq_l, hq, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(
        seq_l, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    vs = torch.randn(
        seq_l, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    # Row 0 has 1e10, row 1 has 1.0, rows 2..15 are ALL ZERO (zero-V tile test!).
    vs[0] = 1e10
    vs[1] = 1.0
    vs[2:16] = 0.0
    # Make query 1 strongly prefer key 1 (avoiding 1e10), query 2 prefer key 0 (1e10).
    ks[0] = -2.0
    ks[1] = 2.0
    q[1] = 2.0
    q[2] = -2.0
    k_cache, v_cache, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=1)
    cu_q = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    seqused_k = torch.tensor([seq_l], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(
        q, k_cache, v_cache, out, bt, cu_q, seqused_k, seq_l, scale, 0, 0.0
    )
    ref = _ref_causal_prefill(q, [ks], [vs], [seq_l], scale, 0, 0.0)
    assert torch.isfinite(out).all()
    for row in (0, 1, 2, 15, 31, 47):
        assert _rel_l2(out[row], ref[row]) < 2.5e-2

    # 2. Extreme dynamic range: Q=1e30, K=1e-30 (dot=D ~ O(100)), V=1e30 & V=1e-30.
    for v_mag in (1e30, 1e-30, 2.0**-133):
        q_ext = torch.full((16, hq, head_dim), 1e30, dtype=torch.bfloat16, device=dev)
        k_ext = torch.full((16, hkv, head_dim), 1e-30, dtype=torch.bfloat16, device=dev)
        v_ext = torch.full((16, hkv, head_dim), v_mag, dtype=torch.bfloat16, device=dev)
        kc, vc, bt_e = _make_paged_kv([k_ext], [v_ext], page, strided_vllm=True, seed=2)
        cu_e = torch.tensor([0, 16], dtype=torch.int32, device=dev)
        sk_e = torch.tensor([16], dtype=torch.int32, device=dev)
        o_ext = torch.empty_like(q_ext)
        v100_ops.sw_prefill_bf16(
            q_ext, kc, vc, o_ext, bt_e, cu_e, sk_e, 16, scale, 0, 0.0
        )
        assert torch.isfinite(o_ext).all()
        ref_ext = torch.full_like(o_ext, v_mag, dtype=torch.float32)
        assert _rel_l2(o_ext, ref_ext) < 2e-2

    # 2b. Cross-tile huge V_0=1e30 + tiny V_1=1e-30 with S_1 - S_0 = 150*ln2
    # (exercises m_diff_log2 <= -126 absorption into running e_o without flushing V_0!).
    q_ct = torch.ones((48, hq, head_dim), dtype=torch.bfloat16, device=dev)
    k_ct = torch.zeros((48, hkv, head_dim), dtype=torch.bfloat16, device=dev)
    k_ct[32:] = (150.0 * math.log(2.0)) / math.sqrt(head_dim)
    v_ct = torch.full((48, hkv, head_dim), 1e-30, dtype=torch.bfloat16, device=dev)
    v_ct[:32] = 1e30
    kc_ct, vc_ct, bt_ct = _make_paged_kv(
        [k_ct], [v_ct], page, strided_vllm=True, seed=7
    )
    o_ct = torch.empty_like(q_ct)
    v100_ops.sw_prefill_bf16(
        q_ct, kc_ct, vc_ct, o_ct, bt_ct,
        torch.tensor([0, 48], dtype=torch.int32, device=dev),
        torch.tensor([48], dtype=torch.int32, device=dev),
        48, scale, 0, 0.0,
    )
    assert torch.isfinite(o_ct).all()
    q_ct_f = q_ct.double()
    k_ct_f = k_ct.double()
    v_ct_f = v_ct.double()
    s_ct = (q_ct_f[-1, 0] @ k_ct_f[:, 0].t()) * scale
    p_ct = torch.softmax(s_ct, dim=-1)
    ref_ct_last = p_ct @ v_ct_f[:, 0]
    assert _rel_l2(o_ct[-1, 0], ref_ct_last) < 5e-2

    # 3. All-zero V across ALL tiles + sliding window masking early tiles.
    q_z = torch.randn(48, hq, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    k_z = torch.randn(96, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    v_z = torch.zeros(96, hkv, head_dim, device=dev, dtype=torch.bfloat16)
    kc_z, vc_z, bt_z = _make_paged_kv([k_z], [v_z], page, strided_vllm=True, seed=3)
    o_z = torch.full_like(q_z, 123.0)
    v100_ops.sw_prefill_bf16(
        q_z, kc_z, vc_z, o_z, bt_z,
        torch.tensor([0, 48], dtype=torch.int32, device=dev),
        torch.tensor([96], dtype=torch.int32, device=dev),
        48, scale, window=16, softcap=0.0,
    )
    assert torch.equal(o_z, torch.zeros_like(o_z))

    # 4. First two tiles all-zero V, third tile nonzero V, with sliding window.
    v_late = torch.zeros(96, hkv, head_dim, device=dev, dtype=torch.bfloat16)
    v_late[64:] = torch.randn(
        32, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    kc_l, vc_l, bt_l = _make_paged_kv([k_z], [v_late], page, strided_vllm=True, seed=4)
    o_l = torch.empty_like(q_z)
    v100_ops.sw_prefill_bf16(
        q_z, kc_l, vc_l, o_l, bt_l,
        torch.tensor([0, 48], dtype=torch.int32, device=dev),
        torch.tensor([96], dtype=torch.int32, device=dev),
        48, scale, window=48, softcap=0.0,
    )
    ref_l = _ref_causal_prefill(
        q_z, [k_z], [v_late], [48], scale, window=48, softcap=0.0
    )
    assert torch.isfinite(o_l).all()
    assert _rel_l2(o_l, ref_l) < 1.5e-2

    # 5. NaN propagation (Q NaN, K NaN, V NaN) without corrupting unrelated heads.
    q_n = torch.randn(16, hq, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    k_n = torch.randn(16, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    v_n = torch.randn(16, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    q_n[3, 0, 5] = float("nan")
    k_n[2, 1, 7] = float("nan")
    v_n[0, 0, 11] = float("nan")
    kc_n, vc_n, bt_n = _make_paged_kv([k_n], [v_n], page, strided_vllm=True, seed=5)
    o_n = torch.empty_like(q_n)
    v100_ops.sw_prefill_bf16(
        q_n, kc_n, vc_n, o_n, bt_n,
        torch.tensor([0, 16], dtype=torch.int32, device=dev),
        torch.tensor([16], dtype=torch.int32, device=dev),
        16, scale, 0, 0.0,
    )
    # Q NaN at (row 3, head 0) -> all dims of out[3, 0] are NaN.
    assert torch.isnan(o_n[3, 0]).all()
    # K NaN at (key 2, kvh 1) -> query rows >= 2 on heads 2,3 are NaN; rows 0,1 finite!
    assert torch.isnan(o_n[2:, 2]).all()
    assert torch.isfinite(o_n[:2, 2]).all()
    # V NaN at (key 0, kvh 0, dim 11) -> dim 11 of head 1 is NaN for all rows.
    assert torch.isnan(o_n[:, 1, 11]).all()
    assert torch.isfinite(o_n[0, 1, :11]).all()

    # 6. Softcap=30.0 with mixed uniform + outlier + zero-V tiles (D=256/512/128).
    o_sc = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(
        q, k_cache, v_cache, o_sc, bt, cu_q, seqused_k, seq_l, scale, 0, 30.0
    )
    ref_sc = _ref_causal_prefill(q, [ks], [vs], [seq_l], scale, 0, 30.0)
    assert torch.isfinite(o_sc).all()
    for row in (0, 1, 2, 15, 31, 47):
        assert _rel_l2(o_sc[row], ref_sc[row]) < 2.5e-2


def test_sw_prefill_bf16_gqa4_2m_uniform_and_outlier_fallback() -> None:
    """Specifically exercises sw_gqa4_d128_2m_bn32_kernel<true> (M>=512, GQA=4)."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(6512)
    seq_l, hq, hkv, d, page = 512, 8, 2, 128, 16
    scale = 1.0 / math.sqrt(d)
    q = torch.randn(seq_l, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(seq_l, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    vs = torch.randn(seq_l, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    # Mix uniform tiles with an intra-tile 1e10+1.0 outlier tile and an all-zero V tile.
    vs[32] = 1e10
    vs[33] = 1.0
    vs[64:96] = 0.0
    ks[32] = -2.0
    ks[33] = 2.0
    q[34] = 2.0
    q[35] = -2.0
    kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=17)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, seq_l, scale, 0, 0.0)
    ref = _ref_causal_prefill(q, [ks], [vs], [seq_l], scale, 0, 0.0)
    assert torch.isfinite(out).all()
    for row in (0, 31, 34, 35, 95, 255, 511):
        assert _rel_l2(out[row], ref[row]) < 2.5e-2


def test_sw_prefill_bf16_empty_graph_opcheck_and_fp16_no_regression() -> None:
    """Empty batch, CUDA Graph replay, opcheck, and FP16 sw_prefill parity."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(7001)
    hq, hkv, d, m, page = 8, 2, 128, 32, 16
    scale = 1.0 / math.sqrt(d)

    # Empty batch early return
    q_empty = torch.empty(0, hq, d, dtype=torch.bfloat16, device=dev)
    o_empty = torch.empty_like(q_empty)
    kc_e = torch.zeros(1, page, hkv, d, dtype=torch.bfloat16, device=dev)
    vc_e = torch.zeros(1, page, hkv, d, dtype=torch.bfloat16, device=dev)
    bt_e = torch.zeros(0, 1, dtype=torch.int32, device=dev)
    cu_e = torch.zeros(1, dtype=torch.int32, device=dev)
    sk_e = torch.zeros(0, dtype=torch.int32, device=dev)
    v100_ops.sw_prefill_bf16(
        q_empty, kc_e, vc_e, o_empty, bt_e, cu_e, sk_e, 0, scale, 0, 0.0
    )

    # CUDA Graph capture & replay + opcheck
    q = torch.randn(m, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    vs = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=9)
    cu_q = torch.tensor([0, m], dtype=torch.int32, device=dev)
    sk = torch.tensor([m], dtype=torch.int32, device=dev)
    o_eager = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(q, kc, vc, o_eager, bt, cu_q, sk, m, scale, 0, 0.0)
    torch.cuda.synchronize()

    o_graph = torch.empty_like(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        v100_ops.sw_prefill_bf16(q, kc, vc, o_graph, bt, cu_q, sk, m, scale, 0, 0.0)
    o_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(o_graph.view(torch.uint16), o_eager.view(torch.uint16))

    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.sw_prefill_bf16,
        (q, kc, vc, o_eager, bt, cu_q, sk, m, scale, 0, 0.0),
        test_utils=("test_schema", "test_faketensor"),
    )

    # Zero FP16 regression across D=128/256/512
    for hd in (128, 256, 512):
        q16 = torch.randn(64, 8, hd, generator=g, device=dev, dtype=torch.float16)
        k16 = torch.randn(64, 2, hd, generator=g, device=dev, dtype=torch.float16)
        v16 = torch.randn(64, 2, hd, generator=g, device=dev, dtype=torch.float16)
        kc16, vc16, bt16 = _make_paged_kv([k16], [v16], 16, strided_vllm=True, seed=hd)
        cu16 = torch.tensor([0, 64], dtype=torch.int32, device=dev)
        sk16 = torch.tensor([64], dtype=torch.int32, device=dev)
        o16 = torch.empty_like(q16)
        sc16 = 1.0 / math.sqrt(hd)
        v100_ops.sw_prefill(q16, kc16, vc16, o16, bt16, cu16, sk16, 64, sc16, 0, 0.0)
        ref16 = _ref_causal_prefill(q16, [k16], [v16], [64], sc16, 0, 0.0)
        assert _cos_sim(o16, ref16) > 0.9999
        assert _rel_l2(o16, ref16) < 5e-3


@pytest.mark.parametrize("seq_len", [1, 17, 64, 257, 568, 1024])
@pytest.mark.parametrize("group_size", [1, 4, 7, 8])
def test_bidir_attn_d128_bf16_single_and_gqa(seq_len: int, group_size: int) -> None:
    """bidir_attn_d128_bf16 matches FP32 ref across L={1..1024} and G={1,4,7,8}."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(8000 + seq_len * 13 + group_size)
    hkv = 4 if group_size != 8 else 2
    hq = hkv * group_size
    d = 128
    # Exercise non-contiguous packed QKV view strides as in real DLM attention.
    qkv = torch.randn(
        seq_len, hq + 2 * hkv, d, generator=g, device=dev, dtype=torch.bfloat16
    )
    q = qkv[:, :hq, :]
    k = qkv[:, hq : hq + hkv, :]
    v = qkv[:, hq + hkv :, :]
    out = torch.empty(seq_len, hq, d, dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, seq_len], dtype=torch.int32, device=dev)
    scale = 1.0 / math.sqrt(d)

    v100_ops.bidir_attn_d128_bf16(q, k, v, out, cu, seq_len, scale)
    ref = _ref_bidir_varlen(q, k, v, [seq_len], scale)
    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) > 0.9997
    assert _rel_l2(out, ref) < 1.5e-2


def test_bidir_attn_d128_bf16_varlen_outliers_nan_graph_opcheck() -> None:
    """Varlen multi-seq, 1e10+1.0/1e30/1e-30/zero-V/NaN, CUDA Graph, opcheck, FP16."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(9001)
    hq, hkv, d = 28, 4, 128
    scale = 1.0 / math.sqrt(d)

    # 1. Varlen multi-sequence batch
    seq_lens = [17, 64, 257, 568]
    total = sum(seq_lens)
    q = torch.randn(total, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    k = torch.randn(total, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    v = torch.randn(total, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    cu = torch.tensor(
        [0] + torch.tensor(seq_lens).cumsum(0).tolist(), dtype=torch.int32, device=dev
    )
    v100_ops.bidir_attn_d128_bf16(q, k, v, out, cu, max(seq_lens), scale)
    ref = _ref_bidir_varlen(q, k, v, seq_lens, scale)
    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) > 0.9997
    assert _rel_l2(out, ref) < 1.5e-2

    # 2. Adversarial intra-tile 1e10+1.0 V outliers, 1e30/1e-30, all-zero V tile
    seq_a = 48
    qa = torch.randn(seq_a, 8, d, generator=g, device=dev, dtype=torch.bfloat16)
    ka = torch.randn(seq_a, 2, d, generator=g, device=dev, dtype=torch.bfloat16)
    va = torch.randn(seq_a, 2, d, generator=g, device=dev, dtype=torch.bfloat16)
    va[0] = 1e10
    va[1] = 1.0
    va[2:32] = 0.0
    ka[0] = -2.0
    ka[1] = 2.0
    qa[1] = 2.0
    qa[2] = -2.0
    oa = torch.empty_like(qa)
    cu_a = torch.tensor([0, seq_a], dtype=torch.int32, device=dev)
    v100_ops.bidir_attn_d128_bf16(qa, ka, va, oa, cu_a, seq_a, scale)
    ref_a = _ref_bidir_varlen(qa, ka, va, [seq_a], scale)
    assert torch.isfinite(oa).all()
    for row in (0, 1, 2, 15, 32, 47):
        assert _rel_l2(oa[row], ref_a[row]) < 2.5e-2

    for v_mag in (1e30, 1e-30):
        qe = torch.full((32, 8, d), 1e30, dtype=torch.bfloat16, device=dev)
        ke = torch.full((32, 2, d), 1e-30, dtype=torch.bfloat16, device=dev)
        ve = torch.full((32, 2, d), v_mag, dtype=torch.bfloat16, device=dev)
        oe = torch.empty_like(qe)
        cu_e = torch.tensor([0, 32], dtype=torch.int32, device=dev)
        v100_ops.bidir_attn_d128_bf16(qe, ke, ve, oe, cu_e, 32, scale)
        assert torch.isfinite(oe).all()
        assert _rel_l2(oe, torch.full_like(oe, v_mag, dtype=torch.float32)) < 2e-2

    # 3. NaN propagation (Q, K, V)
    qn = torch.randn(16, 4, d, generator=g, device=dev, dtype=torch.bfloat16)
    kn = torch.randn(16, 2, d, generator=g, device=dev, dtype=torch.bfloat16)
    vn = torch.randn(16, 2, d, generator=g, device=dev, dtype=torch.bfloat16)
    qn[1, 0, 3] = float("nan")
    kn[5, 1, 9] = float("nan")
    vn[0, 0, 17] = float("nan")
    on = torch.empty_like(qn)
    cu_n = torch.tensor([0, 16], dtype=torch.int32, device=dev)
    v100_ops.bidir_attn_d128_bf16(qn, kn, vn, on, cu_n, 16, scale)
    assert torch.isnan(on[1, 0]).all()
    assert torch.isnan(on[:, 2]).all()
    assert torch.isnan(on[:, 1, 17]).all()
    assert torch.isfinite(on[0, 1, :17]).all()

    # 4. CUDA Graph capture & replay + opcheck
    qg = torch.randn(64, 8, d, generator=g, device=dev, dtype=torch.bfloat16)
    kg = torch.randn(64, 2, d, generator=g, device=dev, dtype=torch.bfloat16)
    vg = torch.randn(64, 2, d, generator=g, device=dev, dtype=torch.bfloat16)
    cu_g = torch.tensor([0, 64], dtype=torch.int32, device=dev)
    og_eager = torch.empty_like(qg)
    v100_ops.bidir_attn_d128_bf16(qg, kg, vg, og_eager, cu_g, 64, scale)
    torch.cuda.synchronize()
    og_graph = torch.empty_like(qg)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        v100_ops.bidir_attn_d128_bf16(qg, kg, vg, og_graph, cu_g, 64, scale)
    og_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(og_graph.view(torch.uint16), og_eager.view(torch.uint16))

    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.bidir_attn_d128_bf16,
        (qg, kg, vg, og_eager, cu_g, 64, scale),
        test_utils=("test_schema", "test_faketensor"),
    )

    # 5. Zero FP16 bidir regression check
    q16 = torch.randn(128, 28, d, generator=g, device=dev, dtype=torch.float16)
    k16 = torch.randn(128, 4, d, generator=g, device=dev, dtype=torch.float16)
    v16 = torch.randn(128, 4, d, generator=g, device=dev, dtype=torch.float16)
    o16 = torch.empty_like(q16)
    cu16 = torch.tensor([0, 128], dtype=torch.int32, device=dev)
    v100_ops.bidir_attn_d128(q16, k16, v16, o16, cu16, 128, scale)
    ref16 = _ref_bidir_varlen(q16, k16, v16, [128], scale)
    assert _cos_sim(o16, ref16) > 0.9999
    assert _rel_l2(o16, ref16) < 5e-3


def test_bidir_attn_d128_bf16_2m_uniform_and_outlier_fallback() -> None:
    """Specifically exercises bidir_attn_d128_varlen_v3_kernel<2, 32, 2, true>."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(9512)
    # L=512, hq=32, hkv=8 -> M_eff=2048, tiles_128=16, ctas_128=128 <= 160, ctas_64=256.
    seq_l, hq, hkv, d = 512, 32, 8, 128
    scale = 1.0 / math.sqrt(d)
    q = torch.randn(seq_l, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    k = torch.randn(seq_l, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    v = torch.randn(seq_l, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    v[32] = 1e10
    v[33] = 1.0
    v[64:96] = 0.0
    k[32] = -2.0
    k[33] = 2.0
    q[34] = 2.0
    q[35] = -2.0
    out = torch.empty_like(q)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    v100_ops.bidir_attn_d128_bf16(q, k, v, out, cu, seq_l, scale)
    ref = _ref_bidir_varlen(q, k, v, [seq_l], scale)
    assert torch.isfinite(out).all()
    for row in (0, 31, 34, 35, 95, 255, 511):
        assert _rel_l2(out[row], ref[row]) < 2.5e-2


@pytest.mark.parametrize("mag", [1e3, 1e4, 1e5, 1e6])
def test_bf16_attn_large_finite_dot_products_no_fma_cancellation(mag: float) -> None:
    """P0-1: All 5 BF16 attention kernels remain exact & finite at Q=K=1e3..1e6."""
    dev = torch.device("cuda")
    page = 16

    def _build_large_qkv(seq_l: int, hq: int, hkv: int, d: int):
        # Uniform large finite magnitudes with a clear argmax key (key 0 slightly
        # larger) so Q*K ~ d * mag^2 hits >= 1e8..1e14 while finite in FP32.
        q = torch.full((seq_l, hq, d), mag, dtype=torch.bfloat16, device=dev)
        k = torch.full((seq_l, hkv, d), mag * 0.99, dtype=torch.bfloat16, device=dev)
        k[0] = mag
        v = torch.linspace(
            0.5, 1.5, d, dtype=torch.float32, device=dev
        ).view(1, 1, d).expand(seq_l, hkv, d).to(torch.bfloat16).contiguous()
        v[0] = 2.0
        return q, k, v

    # 1. sw_prefill_d128 (1M), sw_prefill_d256, sw_prefill_d512
    for d in (128, 256, 512):
        seq_l, hq, hkv = 64, 4, 2
        q, ks, vs = _build_large_qkv(seq_l, hq, hkv, d)
        kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=d)
        cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
        sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)
        out = torch.empty_like(q)
        scale = 1.0 / math.sqrt(d)
        v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, seq_l, scale, 0, 0.0)
        assert torch.isfinite(out).all(), f"Non-finite output for D={d} mag={mag}"
        # Key 0 dominates completely -> output must equal v[0] = 2.0 (NOT 0.0 or NaN!).
        assert _rel_l2(out, torch.full_like(out, 2.0, dtype=torch.float32)) < 2e-2

    # 2. sw_gqa4_d128_2m_bn32_kernel<true> (D=128, G=4, L=512)
    q, ks, vs = _build_large_qkv(512, 8, 2, 128)
    kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=512)
    cu = torch.tensor([0, 512], dtype=torch.int32, device=dev)
    sk = torch.tensor([512], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(
        q, kc, vc, out, bt, cu, sk, 512, 1.0 / math.sqrt(128), 0, 0.0
    )
    assert torch.isfinite(out).all(), f"Non-finite sw_gqa4_2m at mag={mag}"
    assert _rel_l2(out, torch.full_like(out, 2.0, dtype=torch.float32)) < 2e-2

    # 3. sw_prefill_d128_kernel<2, false, true, true> (D=128, G=2, L=2048 -> 2M)
    q2, k2, v2 = _build_large_qkv(2048, 32, 16, 128)
    kc2, vc2, bt2 = _make_paged_kv([k2], [v2], page, strided_vllm=True, seed=2048)
    cu2 = torch.tensor([0, 2048], dtype=torch.int32, device=dev)
    sk2 = torch.tensor([2048], dtype=torch.int32, device=dev)
    out2 = torch.empty_like(q2)
    v100_ops.sw_prefill_bf16(
        q2, kc2, vc2, out2, bt2, cu2, sk2, 2048, 1.0 / math.sqrt(128), 0, 0.0
    )
    assert torch.isfinite(out2).all(), f"Non-finite sw_d128_2m at mag={mag}"
    assert _rel_l2(out2, torch.full_like(out2, 2.0, dtype=torch.float32)) < 2e-2

    # 4. bidir_attn_d128_varlen_v3_kernel<1, 32, 3, true> (1M) & <2, 32, 2, true> (2M)
    for seq_l, hq, hkv in ((64, 8, 2), (512, 32, 8)):
        qb, kb, vb = _build_large_qkv(seq_l, hq, hkv, 128)
        ob = torch.empty_like(qb)
        cub = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
        v100_ops.bidir_attn_d128_bf16(
            qb, kb, vb, ob, cub, seq_l, 1.0 / math.sqrt(128)
        )
        assert torch.isfinite(ob).all(), f"Non-finite bidir L={seq_l} mag={mag}"
        assert _rel_l2(ob, torch.full_like(ob, 2.0, dtype=torch.float32)) < 2e-2


@pytest.mark.parametrize("hq,hkv", [(32, 16), (28, 4)])
def test_sw_prefill_bf16_d128_2m_non_gqa4_long_seq(hq: int, hkv: int) -> None:
    """Explicitly tests sw_prefill_d128_kernel<2, ..., true> (G=2 and G=7, L=2048)."""
    dev = torch.device("cuda")
    seq_l, d, page = 2048, 128, 16
    g = torch.Generator(device=dev).manual_seed(7700 + hq * 7 + hkv)
    q = torch.randn(seq_l, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(seq_l, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    vs = torch.randn(seq_l, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=hq)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(d)

    v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, seq_l, scale, 0, 0.0)
    assert torch.isfinite(out).all()
    gq = hq // hkv
    mask = torch.triu(
        torch.ones(seq_l, seq_l, device=dev, dtype=torch.bool), diagonal=1
    )
    kf, vf, qf = ks.float(), vs.float(), q.float()
    for h in (0, hq // 2, hq - 1):
        kvh = h // gq
        scores = (qf[:, h, :] @ kf[:, kvh, :].t()) * scale
        scores = scores.masked_fill(mask, float("-inf"))
        ref_h = torch.softmax(scores, dim=-1) @ vf[:, kvh, :]
        assert _cos_sim(out[:, h, :], ref_h) > 0.9997
        assert _rel_l2(out[:, h, :], ref_h) < 1.5e-2


def test_sw_prefill_l0_zero_write_and_bidir_all_neginf_consistency() -> None:
    """P2-2: L==0 && M>0 zeroes valid out rows; bidir all -inf matches L<32 & L>=32."""
    dev = torch.device("cuda")
    page = 16

    # 1. L == 0 && M > 0 across D=128 (1M & GQA4-2M), D=256, D=512
    for d, m, hq, hkv in (
        (128, 32, 8, 2),
        (128, 512, 8, 2),
        (256, 32, 8, 2),
        (512, 32, 8, 2),
    ):
        q = torch.randn(m, hq, d, device=dev, dtype=torch.bfloat16)
        kc = torch.zeros(1, page, hkv, d, device=dev, dtype=torch.bfloat16)
        vc = torch.zeros(1, page, hkv, d, device=dev, dtype=torch.bfloat16)
        bt = torch.zeros(1, 1, dtype=torch.int32, device=dev)
        cu = torch.tensor([0, m], dtype=torch.int32, device=dev)
        sk = torch.tensor([0], dtype=torch.int32, device=dev)
        out = torch.full_like(q, 123.0)
        v100_ops.sw_prefill_bf16(
            q, kc, vc, out, bt, cu, sk, m, 1.0 / math.sqrt(d), 0, 0.0
        )
        assert torch.equal(out, torch.zeros_like(out)), (
            f"L==0 left dirty out for D={d} M={m}"
        )

    # 2. bidir_attn_d128_bf16 all -INFINITY scores (Q=+1e25, K=-1e25 -> dot=-Inf)
    #    must behave identically for L < 32 (16), L >= 32 (64), and 2M (512).
    for seq_l, hq, hkv in ((16, 8, 2), (64, 8, 2), (512, 32, 8)):
        q = torch.full((seq_l, hq, 128), 1e25, dtype=torch.bfloat16, device=dev)
        k = torch.full((seq_l, hkv, 128), -1e25, dtype=torch.bfloat16, device=dev)
        v = torch.ones((seq_l, hkv, 128), dtype=torch.bfloat16, device=dev)
        out = torch.full_like(q, 7.0)
        cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
        v100_ops.bidir_attn_d128_bf16(q, k, v, out, cu, seq_l, 1.0 / math.sqrt(128))
        assert torch.equal(out, torch.zeros_like(out)), (
            f"bidir all -inf inconsistency at L={seq_l}"
        )


def test_bf16_attn_int64_metadata_and_alignment_checks() -> None:
    """P1-3: sw_prefill_bf16 normalizes int64 metadata; decode/kv reject unaligned."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(9911)
    m, hq, hkv, d, page = 32, 8, 2, 128, 16
    scale = 1.0 / math.sqrt(d)
    q = torch.randn(m, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    vs = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    kc, vc, bt32 = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=11)
    cu32 = torch.tensor([0, m], dtype=torch.int32, device=dev)
    sk32 = torch.tensor([m], dtype=torch.int32, device=dev)
    o32 = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(q, kc, vc, o32, bt32, cu32, sk32, m, scale, 0, 0.0)

    o64 = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(
        q, kc, vc, o64, bt32.to(torch.int64), cu32.to(torch.int64),
        sk32.to(torch.int64), m, scale, 0, 0.0,
    )
    assert torch.equal(o64.view(torch.uint16), o32.view(torch.uint16))

    # Misaligned 2-byte offset must trigger clean TORCH_CHECK in decode & kv-cache.
    raw_q = torch.zeros(1, hq, d + 1, dtype=torch.bfloat16, device=dev)
    q_bad = raw_q[:, :, 1:]  # 2-byte misaligned pointer
    o_dec = torch.empty(1, hq, d, dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError):
        v100_ops.decode_attention_bf16(
            q_bad, kc, vc, o_dec, bt32, sk32, scale
        )

    raw_k = torch.zeros(1, hkv, d + 1, dtype=torch.bfloat16, device=dev)
    k_bad = raw_k[:, :, 1:]
    v_ok = torch.zeros(1, hkv, d, dtype=torch.bfloat16, device=dev)
    kv_raw = torch.zeros(2, hkv, page, 2 * d, dtype=torch.bfloat16, device=dev)
    slots = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError):
        torch.ops._attpatt_v100_ops.reshape_and_cache_bf16(k_bad, v_ok, kv_raw, slots)


def test_bf16_attn_first_call_inside_cuda_graph_without_prior_eager() -> None:
    """P1-4: First call directly inside CUDA Graph capture (zero eager warmup)."""
    import os
    import subprocess
    import sys

    script = (
        "import math, torch\n"
        "from vllm.attpatt_v100 import ops as v100_ops\n"
        "dev = torch.device('cuda')\n"
        "assert v100_ops.available()\n"
        "v100_ops.prewarm_attn_carveouts(dev)\n"
        "for d in (128, 256, 512):\n"
        "    m, hq, hkv, page = 32, 8, 2, 16\n"
        "    q = torch.randn(m, hq, d, device=dev, dtype=torch.bfloat16)\n"
        "    raw = torch.randn(4, hkv, page, 2 * d, device=dev, dtype=torch.bfloat16)\n"
        "    kc = raw[..., :d].permute(0, 2, 1, 3)\n"
        "    vc = raw[..., d:].permute(0, 2, 1, 3)\n"
        "    bt = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)\n"
        "    cu = torch.tensor([0, m], dtype=torch.int32, device=dev)\n"
        "    sk = torch.tensor([m], dtype=torch.int32, device=dev)\n"
        "    out = torch.empty_like(q)\n"
        "    g = torch.cuda.CUDAGraph()\n"
        "    with torch.cuda.graph(g):\n"
        "        v100_ops.sw_prefill_bf16(\n"
        "            q, kc, vc, out, bt, cu, sk, m, d**-0.5, 0, 0.0\n"
        "        )\n"
        "    out.zero_()\n"
        "    g.replay()\n"
        "    torch.cuda.synchronize()\n"
        "    assert torch.isfinite(out).all() and out.abs().sum().item() > 0\n"
        "for seq_l, hq, hkv in ((64, 8, 2), (512, 32, 8)):\n"
        "    qb = torch.randn(seq_l, hq, 128, device=dev, dtype=torch.bfloat16)\n"
        "    kb = torch.randn(seq_l, hkv, 128, device=dev, dtype=torch.bfloat16)\n"
        "    vb = torch.randn(seq_l, hkv, 128, device=dev, dtype=torch.bfloat16)\n"
        "    ob = torch.empty_like(qb)\n"
        "    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)\n"
        "    gb = torch.cuda.CUDAGraph()\n"
        "    with torch.cuda.graph(gb):\n"
        "        v100_ops.bidir_attn_d128_bf16(qb, kb, vb, ob, cu, seq_l, 128**-0.5)\n"
        "    ob.zero_()\n"
        "    gb.replay()\n"
        "    torch.cuda.synchronize()\n"
        "    assert torch.isfinite(ob).all() and ob.abs().sum().item() > 0\n"
        "print('FRESH_GRAPH_CAPTURE_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert "FRESH_GRAPH_CAPTURE_OK" in res.stdout


def test_bf16_attn_negative_dot_overflow_zero_and_two_tile_recovery():
    """P1-B: ku_uni negative-overflow (Q=+2e18, K=-2e18) must never yield NaN."""
    dev = torch.device("cuda")
    page = 16
    pos_mag = 2.0e18
    neg_mag = -2.0e18

    # 1. All keys negatively overflow Q*K -> -inf: consistent exact 0.0, zero NaN.
    for d, m, hq, hkv in (
        (128, 32, 8, 2),
        (128, 128, 16, 4),  # sw_gqa4_d128_2m_bn32_kernel (USE_UNIFORM_TILE)
        (256, 32, 8, 2),  # sw_prefill_d256_zeross_kernel (USE_UNIFORM_TILE)
        (512, 32, 8, 2),  # sw_prefill_d512_wd2_kernel (USE_UNIFORM_TILE)
    ):
        q = torch.full((m, hq, d), pos_mag, dtype=torch.bfloat16, device=dev)
        k = torch.full((m, hkv, d), neg_mag, dtype=torch.bfloat16, device=dev)
        v = torch.ones((m, hkv, d), dtype=torch.bfloat16, device=dev)
        kc, vc, bt = _make_paged_kv([k], [v], page, strided_vllm=True, seed=d)
        cu = torch.tensor([0, m], dtype=torch.int32, device=dev)
        sk = torch.tensor([m], dtype=torch.int32, device=dev)
        out = torch.full_like(q, 5.0)
        v100_ops.sw_prefill_bf16(
            q, kc, vc, out, bt, cu, sk, m, d**-0.5, window=0, softcap=0.0
        )
        assert torch.isfinite(out).all(), f"Non-finite for D={d} m={m}"
        assert torch.equal(out, torch.zeros_like(out)), (
            f"Expected exact zeros for D={d} m={m}, got max={out.abs().max().item()}"
        )

    for seq_l, hq, hkv in ((32, 8, 2), (256, 16, 4)):
        qb = torch.full((seq_l, hq, 128), pos_mag, dtype=torch.bfloat16, device=dev)
        kb = torch.full((seq_l, hkv, 128), neg_mag, dtype=torch.bfloat16, device=dev)
        vb = torch.ones((seq_l, hkv, 128), dtype=torch.bfloat16, device=dev)
        ob = torch.full_like(qb, 5.0)
        cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
        v100_ops.bidir_attn_d128_bf16(qb, kb, vb, ob, cu, seq_l, 128**-0.5)
        assert torch.isfinite(ob).all(), f"Non-finite bidir seq_l={seq_l}"
        assert torch.equal(ob, torch.zeros_like(ob))

    # 2. Two-tile finite recovery across ALL 4 USE_UNIFORM_TILE kernels:
    #    Tile 0 keys have K=-2e18, V=1.0 (dot -> -inf);
    #    Tile 1 keys have K=+1e10, V=3.0 (finite positive dot -> exact 3.0!).
    for d, m, hq, hkv, tile_bn in (
        (256, 48, 8, 2, 16),  # D=256 BN=16: Tile 0 [0..15], Tile 1 [16..31]
        (512, 64, 8, 2, 32),  # D=512 BN=32: Tile 0 [0..31], Tile 1 [32..63]
        (128, 128, 16, 4, 32),  # GQA4-2M BN=32: Tile 0 [0..31], Tile 1 [32..63]
    ):
        q = torch.full((m, hq, d), pos_mag, dtype=torch.bfloat16, device=dev)
        k = torch.full((m, hkv, d), 1.0e10, dtype=torch.bfloat16, device=dev)
        v = torch.full((m, hkv, d), 3.0, dtype=torch.bfloat16, device=dev)
        k[:tile_bn] = neg_mag
        v[:tile_bn] = 1.0
        kc, vc, bt = _make_paged_kv([k], [v], page, strided_vllm=True, seed=d + 9)
        cu = torch.tensor([0, m], dtype=torch.int32, device=dev)
        sk = torch.tensor([m], dtype=torch.int32, device=dev)
        out = torch.empty_like(q)
        v100_ops.sw_prefill_bf16(
            q, kc, vc, out, bt, cu, sk, m, d**-0.5, window=0, softcap=0.0
        )
        # Rows < tile_bn only see Tile 0 (-inf -> 0.0); rows >= tile_bn see Tile 1 (3.0)
        assert torch.isfinite(out).all(), f"NaN/Inf in two-tile recovery D={d} m={m}"
        assert torch.equal(out[:tile_bn], torch.zeros_like(out[:tile_bn]))
        ref = torch.full_like(out[tile_bn:], 3.0, dtype=torch.float32)
        assert _rel_l2(out[tile_bn:], ref) < 2e-2, (
            f"Two-tile recovery mismatch D={d} m={m}: "
            f"got min={out[tile_bn:].min().item()} max={out[tile_bn:].max().item()}"
        )

    # Bidirectional 2M (USE_UNIFORM_TILE, BN=32): all rows see both Tile 0 and Tile 1.
    seq_l = 256
    qb = torch.full((seq_l, 16, 128), pos_mag, dtype=torch.bfloat16, device=dev)
    kb = torch.full((seq_l, 4, 128), 1.0e10, dtype=torch.bfloat16, device=dev)
    vb = torch.full((seq_l, 4, 128), 3.0, dtype=torch.bfloat16, device=dev)
    kb[:32] = neg_mag
    vb[:32] = 1.0
    ob = torch.empty_like(qb)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    v100_ops.bidir_attn_d128_bf16(qb, kb, vb, ob, cu, seq_l, 128**-0.5)
    assert torch.isfinite(ob).all(), "NaN/Inf in bidir 2M two-tile recovery"
    assert _rel_l2(ob, torch.full_like(ob, 3.0, dtype=torch.float32)) < 2e-2
