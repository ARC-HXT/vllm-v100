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

    # P2-2: bidir_attn_d128_bf16 accepts 4B-aligned (non-16B) out ptr & even stride.
    raw_o = torch.empty(m, hq, d + 2, dtype=torch.bfloat16, device=dev)
    o_4b = raw_o[:, :, 2:]  # 4-byte aligned, NOT 16-byte aligned, stride(1)=d+2 even
    qb = torch.randn(m, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    kb = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    vb = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    v100_ops.bidir_attn_d128_bf16(qb, kb, vb, o_4b, cu32, m, scale)
    ref_4b = _ref_bidir_varlen(qb, kb, vb, [m], scale)
    assert torch.isfinite(o_4b).all()
    assert _rel_l2(o_4b, ref_4b) < 1.5e-2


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
        (128, 512, 16, 4),  # sw_gqa4_d128_2m_bn32_kernel (max_seqlen_q >= 512)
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

    for seq_l, hq, hkv in ((32, 8, 2), (512, 32, 8)):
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
        (128, 512, 16, 4, 32),  # GQA4-2M BN=32 (max_seqlen_q >= 512)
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

    # Bidirectional 2M (USE_UNIFORM_TILE, BN=32; ctas_64=256 > 160 -> MTILES=2).
    seq_l = 512
    qb = torch.full((seq_l, 32, 128), pos_mag, dtype=torch.bfloat16, device=dev)
    kb = torch.full((seq_l, 8, 128), 1.0e10, dtype=torch.bfloat16, device=dev)
    vb = torch.full((seq_l, 8, 128), 3.0, dtype=torch.bfloat16, device=dev)
    kb[:32] = neg_mag
    vb[:32] = 1.0
    ob = torch.empty_like(qb)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    v100_ops.bidir_attn_d128_bf16(qb, kb, vb, ob, cu, seq_l, 128**-0.5)
    assert torch.isfinite(ob).all(), "NaN/Inf in bidir 2M two-tile recovery"
    assert _rel_l2(ob, torch.full_like(ob, 3.0, dtype=torch.float32)) < 2e-2


def _ref_causal_f64(
    q: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    scale: float,
    window: int = 0,
) -> torch.Tensor:
    """Exact FP64 single-request causal reference (immune to FP32 dot rounding)."""
    m, hq, _ = q.shape
    seq_l, hkv, _ = ks.shape
    gq = hq // hkv
    qb, kf, vf = q.double(), ks.double(), vs.double()
    q_pos = torch.arange(seq_l - m, seq_l, device=q.device)[:, None]
    k_pos = torch.arange(seq_l, device=q.device)[None, :]
    valid = k_pos <= q_pos
    if window > 0:
        valid = valid & (k_pos >= (q_pos - window + 1))
    out = torch.empty_like(q, dtype=torch.float64)
    for h in range(hq):
        kvh = h // gq
        scores = (qb[:, h, :] @ kf[:, kvh, :].t()) * scale
        scores = scores.masked_fill(~valid, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[:, h, :] = probs @ vf[:, kvh, :]
    return out


def _ref_bidir_f64(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    """Exact FP64 single-request bidirectional reference."""
    hq, hkv = q.shape[1], k.shape[1]
    gq = hq // hkv
    qf, kf, vf = q.double(), k.double(), v.double()
    out = torch.empty_like(q, dtype=torch.float64)
    for h in range(hq):
        kvh = h // gq
        scores = (qf[:, h, :] @ kf[:, kvh, :].t()) * scale
        probs = torch.softmax(scores, dim=-1)
        out[:, h, :] = probs @ vf[:, kvh, :]
    return out


def test_cold_path_keeps_small_key_next_to_1e15_key_like_decode() -> None:
    """Row 1 attends equally to V0=[1e15,0..] and V1=[0,1,0..]; ref O[1][1]=0.5."""
    dev = torch.device("cuda")
    d, page, seq_l = 128, 16, 2
    scale = 1.0 / math.sqrt(d)
    q = torch.full((seq_l, 1, d), 0.1, dtype=torch.bfloat16, device=dev)
    ks = torch.full((seq_l, 1, d), 0.1, dtype=torch.bfloat16, device=dev)
    vs = torch.zeros(seq_l, 1, d, dtype=torch.bfloat16, device=dev)
    vs[0, 0, 0] = 1e15
    vs[1, 0, 1] = 1.0
    kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=7)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, seq_l, scale, 0, 0.0)
    dec = torch.empty_like(q[1:2])
    v100_ops.decode_attention_bf16(q[1:2], kc, vc, dec, bt, sk, scale)
    assert float(dec[0, 0, 1]) == 0.5
    assert float(out[1, 0, 1]) == 0.5


@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_r6_p0_1_cold_per_row_no_cross_row_zeroing(head_dim: int) -> None:
    """P0-1: 1e15 + 1.0 intra-tile outliers must not zero neighbor rows on cold path."""
    dev = torch.device("cuda")
    hq, hkv, seq_l, page = 4, 2, 32, 16
    scale = 1.0 / math.sqrt(head_dim)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)

    # 1a. Causal future V[1] = 1e15 (invisible to row 0), V[0] = 1.0
    q = torch.ones(seq_l, hq, head_dim, dtype=torch.bfloat16, device=dev)
    ks = torch.ones(seq_l, hkv, head_dim, dtype=torch.bfloat16, device=dev)
    vs = torch.ones(seq_l, hkv, head_dim, dtype=torch.bfloat16, device=dev)
    vs[1] = 1e15
    kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=101)
    out = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, seq_l, scale, 0, 0.0)
    assert torch.isfinite(out).all()
    assert _rel_l2(out[0], torch.ones_like(out[0], dtype=torch.float64)) < 2e-2

    # 1b. Same Q-tile Q[0] = 1e15 alongside Q[1] = 2.0 (K[0]=-2, K[1]=+2)
    q2 = torch.full((seq_l, hq, head_dim), 2.0, dtype=torch.bfloat16, device=dev)
    q2[0] = 1e15
    k2 = torch.full((seq_l, hkv, head_dim), -2.0, dtype=torch.bfloat16, device=dev)
    k2[1] = 2.0
    v2 = torch.ones(seq_l, hkv, head_dim, dtype=torch.bfloat16, device=dev)
    v2[1] = 10.0
    kc2, vc2, bt2 = _make_paged_kv([k2], [v2], page, strided_vllm=True, seed=102)
    out2 = torch.empty_like(q2)
    v100_ops.sw_prefill_bf16(q2, kc2, vc2, out2, bt2, cu, sk, seq_l, scale, 0, 0.0)
    ref2 = _ref_causal_f64(q2, k2, v2, scale)
    assert torch.isfinite(out2).all()
    assert _rel_l2(out2[1], ref2[1]) < 2e-2

    # 1c. Causal future K[15] = 1e15 (invisible to row 1), K[0]=-2, K[1]=+2
    q3 = torch.full((seq_l, hq, head_dim), 2.0, dtype=torch.bfloat16, device=dev)
    k3 = torch.full((seq_l, hkv, head_dim), -2.0, dtype=torch.bfloat16, device=dev)
    k3[1] = 2.0
    k3[15] = 1e15
    v3 = torch.ones(seq_l, hkv, head_dim, dtype=torch.bfloat16, device=dev)
    v3[1] = 10.0
    kc3, vc3, bt3 = _make_paged_kv([k3], [v3], page, strided_vllm=True, seed=103)
    out3 = torch.empty_like(q3)
    v100_ops.sw_prefill_bf16(q3, kc3, vc3, out3, bt3, cu, sk, seq_l, scale, 0, 0.0)
    ref3 = _ref_causal_f64(q3, k3, v3, scale)
    assert torch.isfinite(out3).all()
    assert _rel_l2(out3[1], ref3[1]) < 2e-2


@pytest.mark.parametrize("hq,hkv", [(4, 4), (8, 2)])
def test_r6_p0_1_bidir_cold_per_row_1e15_and_1(hq: int, hkv: int) -> None:
    """P0-1: bidir (8w_inline gq=1 and v3 gq=4) V[0]=1e15, V[1]=1.0 per-row exact."""
    dev = torch.device("cuda")
    seq_l, d = 64, 128
    scale = 1.0 / math.sqrt(d)
    q = torch.full((seq_l, hq, d), 2.0, dtype=torch.bfloat16, device=dev)
    q[0] = -2.0
    k = torch.full((seq_l, hkv, d), 2.0, dtype=torch.bfloat16, device=dev)
    k[0] = -2.0
    v = torch.ones(seq_l, hkv, d, dtype=torch.bfloat16, device=dev)
    v[0] = 1e15
    out = torch.empty_like(q)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    v100_ops.bidir_attn_d128_bf16(q, k, v, out, cu, seq_l, scale)
    ref = _ref_bidir_f64(q, k, v, scale)
    assert torch.isfinite(out).all()
    assert _rel_l2(out[0], ref[0]) < 2e-2
    assert _rel_l2(out[1], ref[1]) < 2e-2


@pytest.mark.parametrize("mag", [314.0, 510.0])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("v_pair", [(1.0, 100.0), (1.0, 3.0)])
def test_r6_p0_2_hot_path_no_fma_rounding_mismatch(
    mag: float, sign: float, v_pair: tuple[float, float]
) -> None:
    """P0-2: Hot path (mag<512) has zero cross-tile FMA rounding drift or +Inf."""
    dev = torch.device("cuda")
    seq_l, page = 64, 16
    v0, v1 = v_pair
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)

    for head_dim in (128, 256, 512):
        hq, hkv = 4, 2
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.full((seq_l, hq, head_dim), mag, dtype=torch.bfloat16, device=dev)
        q[:, :, 0] = 4.0
        k = torch.full(
            (seq_l, hkv, head_dim), sign * mag, dtype=torch.bfloat16, device=dev
        )
        k[:32, :, 0] = 0.0
        k[32:, :, 0] = 4.0
        v = torch.full((seq_l, hkv, head_dim), v0, dtype=torch.bfloat16, device=dev)
        v[32:] = v1
        kc, vc, bt = _make_paged_kv([k], [v], page, strided_vllm=True, seed=head_dim)
        out = torch.empty_like(q)
        v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, seq_l, scale, 0, 0.0)
        ref = _ref_causal_f64(q, k, v, scale)
        assert torch.isfinite(out).all(), f"Non-finite D={head_dim} mag={mag}"
        assert _rel_l2(out[32:], ref[32:]) < 1e-2, (
            f"FMA mismatch D={head_dim} mag={mag} sign={sign} v={v_pair}: "
            f"rel_l2={_rel_l2(out[32:], ref[32:]):.4e}"
        )

    # Bidirectional 8w_inline (gq=1) and v3 (gq=4)
    for hq, hkv in ((4, 4), (8, 2)):
        scale = 1.0 / math.sqrt(128)
        qb = torch.full((seq_l, hq, 128), mag, dtype=torch.bfloat16, device=dev)
        qb[:, :, 0] = 4.0
        kb = torch.full((seq_l, hkv, 128), sign * mag, dtype=torch.bfloat16, device=dev)
        kb[:32, :, 0] = 0.0
        kb[32:, :, 0] = 4.0
        vb = torch.full((seq_l, hkv, 128), v0, dtype=torch.bfloat16, device=dev)
        vb[32:] = v1
        ob = torch.empty_like(qb)
        v100_ops.bidir_attn_d128_bf16(qb, kb, vb, ob, cu, seq_l, scale)
        refb = _ref_bidir_f64(qb, kb, vb, scale)
        assert torch.isfinite(ob).all()
        assert _rel_l2(ob, refb) < 1e-2, (
            f"bidir FMA mismatch hq={hq} hkv={hkv} mag={mag} sign={sign}: "
            f"rel_l2={_rel_l2(ob, refb):.4e}"
        )


@pytest.mark.parametrize("mag", [506.0, 508.0, 510.0])
def test_r6_p0_2_custom_large_scale_no_inf(mag: float) -> None:
    """P0-2: Custom scale=4.0, D=512, mag in [506..510] must produce zero +Inf/NaN."""
    dev = torch.device("cuda")
    seq_l, hq, hkv, d, page = 64, 4, 2, 512, 16
    q = torch.full((seq_l, hq, d), mag, dtype=torch.bfloat16, device=dev)
    k = torch.full((seq_l, hkv, d), mag, dtype=torch.bfloat16, device=dev)
    v = torch.ones(seq_l, hkv, d, dtype=torch.bfloat16, device=dev)
    kc, vc, bt = _make_paged_kv([k], [v], page, strided_vllm=True, seed=202)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, seq_l, 4.0, 0, 0.0)
    assert torch.isfinite(out).all(), f"Custom scale=4.0 mag={mag} produced Inf/NaN"
    assert _rel_l2(out, torch.ones_like(out, dtype=torch.float64)) < 1e-2


@pytest.mark.parametrize("head_dim", [128, 256, 512])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_r6_p0_3_cold_masked_nonfinite_v_isolation(
    head_dim: int, bad_val: float
) -> None:
    """P0-3: Masked future / out-of-window V=NaN/+Inf must not poison visible rows."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(3030 + head_dim)
    hq, hkv, page = 4, 2, 16
    scale = 1.0 / math.sqrt(head_dim)

    # 3a. Causal future V[15] = NaN / +Inf -> rows 0..14 stay finite & exact
    seq_l = 32
    q = torch.randn(seq_l, hq, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(
        seq_l, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    vs = torch.randn(
        seq_l, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    vs_clean = vs.clone()
    vs[15] = bad_val
    kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=303)
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, seq_l, scale, 0, 0.0)
    ref_pre = _ref_causal_f64(q[:15], ks[:15], vs_clean[:15], scale)
    assert torch.isfinite(out[:15]).all(), (
        f"Causal future V[15]={bad_val} poisoned rows 0..14 for D={head_dim}"
    )
    assert _rel_l2(out[:15], ref_pre) < 2e-2

    # 3b. Sliding window=16, out-of-window V[0] = NaN / +Inf -> rows 16..63 finite
    seq_w = 64
    qw = torch.randn(seq_w, hq, head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    kw = torch.randn(
        seq_w, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    vw = torch.randn(
        seq_w, hkv, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    vw_clean = vw.clone()
    vw_clean[0] = 0.0
    vw[0] = bad_val
    kcw, vcw, btw = _make_paged_kv([kw], [vw], page, strided_vllm=True, seed=304)
    cuw = torch.tensor([0, seq_w], dtype=torch.int32, device=dev)
    skw = torch.tensor([seq_w], dtype=torch.int32, device=dev)
    outw = torch.empty_like(qw)
    v100_ops.sw_prefill_bf16(qw, kcw, vcw, outw, btw, cuw, skw, seq_w, scale, 16, 0.0)
    refw = _ref_causal_f64(qw, kw, vw_clean, scale, window=16)
    assert torch.isfinite(outw[16:]).all(), (
        f"Out-of-window V[0]={bad_val} poisoned rows 16..63 for D={head_dim}"
    )
    assert _rel_l2(outw[16:], refw[16:]) < 2e-2


@pytest.mark.parametrize("inf_val", [float("inf"), float("-inf")])
def test_r6_p0_3_all_inf_v_preserves_signed_inf_not_nan(inf_val: float) -> None:
    """P0-3: Full-tensor V=+Inf/-Inf must output +Inf/-Inf, never NaN."""
    dev = torch.device("cuda")
    seq_l, page = 32, 16
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)

    for head_dim in (128, 256, 512):
        q = torch.ones(seq_l, 4, head_dim, dtype=torch.bfloat16, device=dev)
        k = torch.ones(seq_l, 2, head_dim, dtype=torch.bfloat16, device=dev)
        v = torch.full((seq_l, 2, head_dim), inf_val, dtype=torch.bfloat16, device=dev)
        kc, vc, bt = _make_paged_kv([k], [v], page, strided_vllm=True, seed=305)
        out = torch.empty_like(q)
        v100_ops.sw_prefill_bf16(
            q, kc, vc, out, bt, cu, sk, seq_l, 1.0 / math.sqrt(head_dim), 0, 0.0
        )
        assert (out == inf_val).all(), f"sw_prefill D={head_dim} V={inf_val} gave NaN"

    for hq, hkv in ((4, 4), (8, 2)):
        qb = torch.ones(seq_l, hq, 128, dtype=torch.bfloat16, device=dev)
        kb = torch.ones(seq_l, hkv, 128, dtype=torch.bfloat16, device=dev)
        vb = torch.full((seq_l, hkv, 128), inf_val, dtype=torch.bfloat16, device=dev)
        ob = torch.empty_like(qb)
        v100_ops.bidir_attn_d128_bf16(qb, kb, vb, ob, cu, seq_l, 1.0 / math.sqrt(128))
        assert (ob == inf_val).all(), f"bidir hq={hq} hkv={hkv} V={inf_val} gave NaN"


def test_r6_p0_4_blindspot_a_bidir_8w_tiny_qk() -> None:
    """P0-4 Blindspot A: bidir 8w_inline tiny Q or K (2^-25) must route cold."""
    dev = torch.device("cuda")
    seq_a = 64
    cu_a = torch.tensor([0, seq_a], dtype=torch.int32, device=dev)
    qa = torch.full((seq_a, 4, 128), 2.0**-25, dtype=torch.bfloat16, device=dev)
    ka = torch.full((seq_a, 4, 128), -500.0, dtype=torch.bfloat16, device=dev)
    ka[:32] = 500.0
    va = torch.full((seq_a, 4, 128), 5.0, dtype=torch.bfloat16, device=dev)
    va[:32] = 1.0
    oa = torch.empty_like(qa)
    v100_ops.bidir_attn_d128_bf16(qa, ka, va, oa, cu_a, seq_a, 1e4)
    ref_a = _ref_bidir_f64(qa, ka, va, 1e4)
    assert torch.isfinite(oa).all()
    assert _rel_l2(oa, ref_a) < 2e-2, f"Blindspot A (tiny Q): {_rel_l2(oa, ref_a):.4e}"

    qa2 = torch.full((seq_a, 4, 128), 500.0, dtype=torch.bfloat16, device=dev)
    ka2 = torch.full((seq_a, 4, 128), -(2.0**-25), dtype=torch.bfloat16, device=dev)
    ka2[:32] = 2.0**-25
    oa2 = torch.empty_like(qa2)
    v100_ops.bidir_attn_d128_bf16(qa2, ka2, va, oa2, cu_a, seq_a, 1e4)
    ref_a2 = _ref_bidir_f64(qa2, ka2, va, 1e4)
    assert torch.isfinite(oa2).all()
    assert _rel_l2(oa2, ref_a2) < 2e-2, (
        f"Blindspot A2 (tiny K): {_rel_l2(oa2, ref_a2):.4e}"
    )


@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_r6_p0_4_blindspot_b_sw_same_cta_tiny_q(head_dim: int) -> None:
    """P0-4 Blindspot B: sw_prefill same CTA tile Q[0]=1.0, Q[1]=2^-25."""
    dev = torch.device("cuda")
    seq_b, page = 16, 16
    cu_b = torch.tensor([0, seq_b], dtype=torch.int32, device=dev)
    sk_b = torch.tensor([seq_b], dtype=torch.int32, device=dev)

    qb = torch.ones(seq_b, 4, head_dim, dtype=torch.bfloat16, device=dev)
    qb[1] = 2.0**-25
    kb = torch.full((seq_b, 2, head_dim), -500.0, dtype=torch.bfloat16, device=dev)
    kb[1] = 500.0
    vb = torch.ones(seq_b, 2, head_dim, dtype=torch.bfloat16, device=dev)
    vb[1] = 5.0
    kc, vc, bt = _make_paged_kv([kb], [vb], page, strided_vllm=True, seed=head_dim)
    ob = torch.empty_like(qb)
    v100_ops.sw_prefill_bf16(qb, kc, vc, ob, bt, cu_b, sk_b, seq_b, 1e4, 0, 0.0)
    ref_b = _ref_causal_f64(qb, kb, vb, 1e4)
    assert torch.isfinite(ob).all()
    assert _rel_l2(ob[1], ref_b[1]) < 2e-2, (
        f"Blindspot B D={head_dim}: {_rel_l2(ob[1], ref_b[1]):.4e}"
    )


@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_r6_p0_4_blindspot_c_mixed_row_sw(head_dim: int) -> None:
    """P0-4 Blindspot C: intra-row mixed Q/V magnitudes in sw_prefill."""
    dev = torch.device("cuda")
    seq_b, page = 16, 16
    cu_b = torch.tensor([0, seq_b], dtype=torch.int32, device=dev)
    sk_b = torch.tensor([seq_b], dtype=torch.int32, device=dev)

    # C1: intra-row mixed Q=[500, 1e-8], K=[0, +-500], scale=1e4
    qc = torch.full((seq_b, 4, head_dim), 1e-8, dtype=torch.bfloat16, device=dev)
    qc[:, :, 0] = 500.0
    kc_raw = torch.full(
        (seq_b, 2, head_dim), -500.0, dtype=torch.bfloat16, device=dev
    )
    kc_raw[1] = 500.0
    kc_raw[:, :, 0] = 0.0
    vc_raw = torch.ones(seq_b, 2, head_dim, dtype=torch.bfloat16, device=dev)
    vc_raw[1] = 5.0
    kcc, vcc, btc = _make_paged_kv(
        [kc_raw], [vc_raw], page, strided_vllm=True, seed=head_dim + 1
    )
    oc = torch.empty_like(qc)
    v100_ops.sw_prefill_bf16(qc, kcc, vcc, oc, btc, cu_b, sk_b, seq_b, 1e4, 0, 0.0)
    ref_c = _ref_causal_f64(qc, kc_raw, vc_raw, 1e4)
    assert torch.isfinite(oc).all()
    assert _rel_l2(oc[1], ref_c[1]) < 5e-2, (
        f"Blindspot C1 (mixed Q) D={head_dim}: {_rel_l2(oc[1], ref_c[1]):.4e}"
    )

    # C1b: sparse 2-element intra-row mixed Q=[500, 1e-8, 0..0], K=[0, +-500, 0..0]
    qcs = torch.zeros((seq_b, 4, head_dim), dtype=torch.bfloat16, device=dev)
    qcs[:, :, 0] = 500.0
    qcs[:, :, 1] = 1e-8
    kcs = torch.zeros((seq_b, 2, head_dim), dtype=torch.bfloat16, device=dev)
    kcs[:, :, 1] = -500.0
    kcs[1, :, 1] = 500.0
    kccs, vccs, btcs = _make_paged_kv(
        [kcs], [vc_raw], page, strided_vllm=True, seed=head_dim + 9
    )
    ocs = torch.empty_like(qcs)
    v100_ops.sw_prefill_bf16(qcs, kccs, vccs, ocs, btcs, cu_b, sk_b, seq_b, 1e4, 0, 0.0)
    ref_cs = _ref_causal_f64(qcs, kcs, vc_raw, 1e4)
    assert torch.isfinite(ocs).all()
    assert _rel_l2(ocs[1], ref_cs[1]) < 5e-2, (
        f"Blindspot C1b (sparse Q) D={head_dim}: {_rel_l2(ocs[1], ref_cs[1]):.4e}"
    )

    # C2 & C3: intra-row mixed V (2^-14 & 2^-25; 100 & 1e-8)
    g = torch.Generator(device=dev).manual_seed(4040 + head_dim)
    qm = torch.randn(
        seq_b, 4, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    km = torch.randn(
        seq_b, 2, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    for v_hi, v_lo, tol in ((2.0**-14, 2.0**-25, 2e-2), (100.0, 1e-8, 5e-2)):
        vm = torch.full((seq_b, 2, head_dim), v_lo, dtype=torch.bfloat16, device=dev)
        vm[:, :, 0] = v_hi
        kcm, vcm, btm = _make_paged_kv(
            [km], [vm], page, strided_vllm=True, seed=head_dim + 2
        )
        om = torch.empty_like(qm)
        v100_ops.sw_prefill_bf16(
            qm, kcm, vcm, om, btm, cu_b, sk_b, seq_b,
            1.0 / math.sqrt(head_dim), 0, 0.0,
        )
        ref_m = _ref_causal_f64(qm, km, vm, 1.0 / math.sqrt(head_dim))
        assert torch.isfinite(om).all()
        assert _rel_l2(om[:, :, 1:], ref_m[:, :, 1:]) < tol, (
            f"Blindspot C (mixed V {v_hi}/{v_lo}) D={head_dim}: "
            f"{_rel_l2(om[:, :, 1:], ref_m[:, :, 1:]):.4e}"
        )


@pytest.mark.parametrize("hq,hkv", [(4, 4), (8, 2)])
def test_r6_p0_4_blindspot_c_mixed_row_bidir(hq: int, hkv: int) -> None:
    """P0-4 Blindspot C: intra-row mixed Q/V magnitudes in bidir (8w & v3)."""
    dev = torch.device("cuda")
    seq_c = 64
    cu_c = torch.tensor([0, seq_c], dtype=torch.int32, device=dev)
    qc = torch.full((seq_c, hq, 128), 1e-8, dtype=torch.bfloat16, device=dev)
    qc[:, :, 0] = 500.0
    kc = torch.full((seq_c, hkv, 128), -500.0, dtype=torch.bfloat16, device=dev)
    kc[:32] = 500.0
    kc[:, :, 0] = 0.0
    vc = torch.full((seq_c, hkv, 128), 5.0, dtype=torch.bfloat16, device=dev)
    vc[:32] = 1.0
    oc = torch.empty_like(qc)
    v100_ops.bidir_attn_d128_bf16(qc, kc, vc, oc, cu_c, seq_c, 1e4)
    ref_c = _ref_bidir_f64(qc, kc, vc, 1e4)
    assert torch.isfinite(oc).all()
    assert _rel_l2(oc, ref_c) < 5e-2, (
        f"Blindspot C bidir (mixed Q) hq={hq} hkv={hkv}: {_rel_l2(oc, ref_c):.4e}"
    )

    g = torch.Generator(device=dev).manual_seed(4100 + hq)
    qm = torch.randn(seq_c, hq, 128, generator=g, device=dev, dtype=torch.bfloat16)
    km = torch.randn(seq_c, hkv, 128, generator=g, device=dev, dtype=torch.bfloat16)
    for v_hi, v_lo, tol in ((2.0**-14, 2.0**-25, 2e-2), (100.0, 1e-8, 5e-2)):
        vm = torch.full((seq_c, hkv, 128), v_lo, dtype=torch.bfloat16, device=dev)
        vm[:, :, 0] = v_hi
        om = torch.empty_like(qm)
        v100_ops.bidir_attn_d128_bf16(
            qm, km, vm, om, cu_c, seq_c, 1.0 / math.sqrt(128)
        )
        ref_m = _ref_bidir_f64(qm, km, vm, 1.0 / math.sqrt(128))
        assert torch.isfinite(om).all()
        assert _rel_l2(om[:, :, 1:], ref_m[:, :, 1:]) < tol, (
            f"Blindspot C bidir (mixed V {v_hi}/{v_lo}) hq={hq}: "
            f"{_rel_l2(om[:, :, 1:], ref_m[:, :, 1:]):.4e}"
        )


def test_r6_p1_1_prefix_cache_shared_blocks_direct_false() -> None:
    """P1-1: Shared physical blocks in DIRECT=false must not overflow to cold kernel."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(5111)
    d, hkv, hq, b, max_blocks, page = 256, 8, 16, 32, 64, 16
    shared_blks = 16
    seq_k = shared_blks * page  # 256 tokens/req -> 512 logical active blks <= cap 1024
    q_len = 256
    scale = 1.0 / math.sqrt(d)

    # Physical pool has only 64 blocks (< 512 logical blocks); direct_blks=2048 > 1024
    raw_bf16 = torch.randn(
        64, hkv, page, 2 * d, generator=g, device=dev, dtype=torch.bfloat16
    )
    kc_bf16 = raw_bf16[..., :d].permute(0, 2, 1, 3)
    vc_bf16 = raw_bf16[..., d:].permute(0, 2, 1, 3)
    raw_fp16 = raw_bf16.to(torch.float16)
    kc_fp16 = raw_fp16[..., :d].permute(0, 2, 1, 3)
    vc_fp16 = raw_fp16[..., d:].permute(0, 2, 1, 3)

    bt = torch.zeros(b, max_blocks, dtype=torch.int32, device=dev)
    bt[:, :shared_blks] = torch.arange(shared_blks, dtype=torch.int32, device=dev)
    cu = torch.arange(0, (b + 1) * q_len, q_len, dtype=torch.int32, device=dev)
    sk = torch.full((b,), seq_k, dtype=torch.int32, device=dev)

    q_bf16 = torch.randn(
        b * q_len, hq, d, generator=g, device=dev, dtype=torch.bfloat16
    )
    q_fp16 = q_bf16.to(torch.float16)
    o_bf16 = torch.empty_like(q_bf16)
    o_fp16 = torch.empty_like(q_fp16)

    # Accuracy check vs FP16 reference on request 0 and last request
    v100_ops.sw_prefill_bf16(
        q_bf16, kc_bf16, vc_bf16, o_bf16, bt, cu, sk, q_len, scale, 0, 0.0
    )
    v100_ops.sw_prefill(
        q_fp16, kc_fp16, vc_fp16, o_fp16, bt, cu, sk, q_len, scale, 0, 0.0
    )
    assert torch.isfinite(o_bf16).all()
    assert _rel_l2(o_bf16, o_fp16) < 1.5e-2

    # Performance regression check: must stay on hot path (< 1.5x FP16, not ~3.4x cold)
    def _bench(fn) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(15):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        times.sort()
        return times[len(times) // 2]

    t_bf16 = _bench(
        lambda: v100_ops.sw_prefill_bf16(
            q_bf16, kc_bf16, vc_bf16, o_bf16, bt, cu, sk, q_len, scale, 0, 0.0
        )
    )
    t_fp16 = _bench(
        lambda: v100_ops.sw_prefill(
            q_fp16, kc_fp16, vc_fp16, o_fp16, bt, cu, sk, q_len, scale, 0, 0.0
        )
    )
    ratio = t_bf16 / max(t_fp16, 1e-6)
    assert ratio < 1.50, (
        f"Shared physical blocks DIRECT=false overflowed to cold kernel: "
        f"t_bf16={t_bf16:.3f}ms t_fp16={t_fp16:.3f}ms ratio={ratio:.2f}x"
    )


@pytest.mark.parametrize("head_dim", [128, 256, 512])
def test_a04_p1_11_pure_fp32_cold_small_key_and_1e37_no_overflow(
    head_dim: int,
) -> None:
    """A-04 / Opus P1-11: Pure-FP32 cold preserves small key next to 1e15 & V=1e37."""
    dev = torch.device("cuda")
    page = 16
    scale = 1.0 / math.sqrt(head_dim)

    # 1. V0=[1e15, 0..], V1=[0, 1.0, 0..] -> O[1][0]=5e14, O[1][1]=0.5 (all D + bidir)
    q = torch.full((2, 2, head_dim), 0.1, dtype=torch.bfloat16, device=dev)
    ks = torch.full((2, 1, head_dim), 0.1, dtype=torch.bfloat16, device=dev)
    vs = torch.zeros(2, 1, head_dim, dtype=torch.bfloat16, device=dev)
    vs[0, 0, 0] = 1e15
    vs[1, 0, 1] = 1.0
    kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=71)
    cu = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    sk = torch.tensor([2], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, 2, scale, 0, 0.0)
    assert float(out[1, 0, 1]) == 0.5
    ref_big = torch.tensor([5e14], dtype=torch.float64, device=dev)
    assert _rel_l2(out[1, 0, :1], ref_big) < 2e-2

    if head_dim == 128:
        ob = torch.empty_like(q)
        v100_ops.bidir_attn_d128_bf16(q, ks, vs, ob, cu, 2, scale)
        assert float(ob[1, 0, 1]) == 0.5
        assert _rel_l2(ob[1, 0, :1], ref_big) < 2e-2

    # 2. V = 1e37 with L = 1000 must stay finite (normalized online update, no overflow)
    seq_l = 1000
    ql = torch.ones(16, 2, head_dim, dtype=torch.bfloat16, device=dev)
    kl = torch.ones(seq_l, 1, head_dim, dtype=torch.bfloat16, device=dev)
    vl = torch.full((seq_l, 1, head_dim), 1e37, dtype=torch.bfloat16, device=dev)
    kcl, vcl, btl = _make_paged_kv([kl], [vl], page, strided_vllm=True, seed=72)
    cul = torch.tensor([0, 16], dtype=torch.int32, device=dev)
    skl = torch.tensor([seq_l], dtype=torch.int32, device=dev)
    ol = torch.empty_like(ql)
    v100_ops.sw_prefill_bf16(ql, kcl, vcl, ol, btl, cul, skl, 16, scale, 0, 0.0)
    assert torch.isfinite(ol).all(), f"V=1e37 L=1000 overflowed for D={head_dim}"
    assert _rel_l2(ol, torch.full_like(ol, 1e37, dtype=torch.float64)) < 2e-2


def test_a04_neon_p0_1_bidir_8w_interleaved_tiny_v_and_scale_1e10_k() -> None:
    """A-04 / Neon P0-1 (cases 1 & 2): bidir_8w 1.0+1e-10 V and scale=1e10 mixed K."""
    dev = torch.device("cuda")
    seq_l, hq, hkv, d = 64, 4, 4, 128  # gq=1 -> routes to bidir_attn_d128_bf16_8w
    cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
    g = torch.Generator(device=dev).manual_seed(6101)

    # Case 1: 1.0 at every 0 mod 8 channel + 1e-10 at other 7/8 channels (112/128 ch).
    q = torch.randn(seq_l, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    k = torch.randn(seq_l, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    v = torch.full((seq_l, hkv, d), 1e-10, dtype=torch.bfloat16, device=dev)
    v[:, :, 0::8] = 1.0
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(d)
    v100_ops.bidir_attn_d128_bf16(q, k, v, out, cu, seq_l, scale)
    ref = _ref_bidir_f64(q, k, v, scale)
    tiny_mask = torch.ones(d, dtype=torch.bool, device=dev)
    tiny_mask[0::8] = False
    assert torch.isfinite(out).all()
    assert (out[:, :, tiny_mask].abs() > 0).all(), (
        "bidir_8w flushed interleaved tiny V!"
    )
    assert _rel_l2(out[:, :, tiny_mask], ref[:, :, tiny_mask]) < 2e-2

    # Case 2: bidir_8w scale=1e10 with mixed K (1.0 in col 0, +-1e-10 in col 1).
    q2 = torch.zeros(seq_l, hq, d, dtype=torch.bfloat16, device=dev)
    q2[:, :, 1] = 1.0
    k2 = torch.zeros(seq_l, hkv, d, dtype=torch.bfloat16, device=dev)
    k2[:, :, 0] = 1.0
    k2[:32, :, 1] = 1e-10
    k2[32:, :, 1] = -1e-10
    v2 = torch.full((seq_l, hkv, d), 5.0, dtype=torch.bfloat16, device=dev)
    v2[:32] = 1.0
    out2 = torch.empty_like(q2)
    v100_ops.bidir_attn_d128_bf16(q2, k2, v2, out2, cu, seq_l, 1e10)
    ref2 = _ref_bidir_f64(q2, k2, v2, 1e10)
    assert torch.isfinite(out2).all()
    assert _rel_l2(out2, ref2) < 2e-2


@pytest.mark.parametrize("n_tiny_ch", [1, 8, 16, 24])
def test_a04_neon_p0_1_v_n_tiny_1_to_3_sw_and_bidir_v3(n_tiny_ch: int) -> None:
    """A-04 / Neon P0-1 (case 3): 1/8/16/24 tiny V channels must never flush to 0."""
    dev = torch.device("cuda")
    page = 16
    g = torch.Generator(device=dev).manual_seed(6200 + n_tiny_ch)

    # sw_prefill_bf16 across D={128, 256, 512}
    for d in (128, 256, 512):
        seq_l, hq, hkv = 32, 4, 2
        scale = 1.0 / math.sqrt(d)
        q = torch.randn(seq_l, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
        ks = torch.randn(seq_l, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
        vs = torch.full((seq_l, hkv, d), 1.0, dtype=torch.bfloat16, device=dev)
        vs[:, :, :n_tiny_ch] = 1e-10
        kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=d)
        cu = torch.tensor([0, seq_l], dtype=torch.int32, device=dev)
        sk = torch.tensor([seq_l], dtype=torch.int32, device=dev)
        out = torch.empty_like(q)
        v100_ops.sw_prefill_bf16(q, kc, vc, out, bt, cu, sk, seq_l, scale, 0, 0.0)
        ref = _ref_causal_f64(q, ks, vs, scale)
        assert torch.isfinite(out).all()
        assert (out[:, :, :n_tiny_ch].abs() > 0).all(), (
            f"sw_prefill D={d} flushed n_tiny_ch={n_tiny_ch} V channels!"
        )
        assert _rel_l2(out[:, :, :n_tiny_ch], ref[:, :, :n_tiny_ch]) < 2e-2

    # bidir_attn_d128_bf16 v3 (hq=28, hkv=4 -> gq=7, L=64 -> ctas_128=16 < 96 -> v3)
    seq_b, hq_b, hkv_b, d_b = 64, 28, 4, 128
    scale_b = 1.0 / math.sqrt(d_b)
    qb = torch.randn(seq_b, hq_b, d_b, generator=g, device=dev, dtype=torch.bfloat16)
    kb = torch.randn(seq_b, hkv_b, d_b, generator=g, device=dev, dtype=torch.bfloat16)
    vb = torch.full((seq_b, hkv_b, d_b), 1.0, dtype=torch.bfloat16, device=dev)
    vb[:, :, :n_tiny_ch] = 1e-10
    ob = torch.empty_like(qb)
    cub = torch.tensor([0, seq_b], dtype=torch.int32, device=dev)
    v100_ops.bidir_attn_d128_bf16(qb, kb, vb, ob, cub, seq_b, scale_b)
    refb = _ref_bidir_f64(qb, kb, vb, scale_b)
    assert torch.isfinite(ob).all()
    assert (ob[:, :, :n_tiny_ch].abs() > 0).all(), (
        f"bidir_v3 flushed n_tiny_ch={n_tiny_ch} V channels!"
    )
    assert _rel_l2(ob[:, :, :n_tiny_ch], refb[:, :, :n_tiny_ch]) < 2e-2


def test_a04_opus_p1_6_long_context_no_128mib_cliff_and_bitwise_match() -> None:
    """A-04 / Opus P1-6: 2x20k has <=1.15x per-req time vs 1x20k and max|diff|==0."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(6301)
    d, hq, hkv, page = 128, 32, 8, 16
    q_len, kv_len = 512, 20000
    scale = 1.0 / math.sqrt(d)

    q0 = torch.randn(q_len, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    q1 = torch.randn(q_len, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
    k0 = torch.randn(kv_len, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    v0 = torch.randn(kv_len, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    k1 = torch.randn(kv_len, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
    v1 = torch.randn(kv_len, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)

    kc2, vc2, bt2 = _make_paged_kv(
        [k0, k1], [v0, v1], page, strided_vllm=True, seed=6301
    )
    bt1 = bt2[:1].contiguous()
    cu1 = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
    sk1 = torch.tensor([kv_len], dtype=torch.int32, device=dev)
    o1 = torch.empty_like(q0)

    q_bat = torch.cat([q0, q1], dim=0).contiguous()
    cu2 = torch.tensor([0, q_len, 2 * q_len], dtype=torch.int32, device=dev)
    sk2 = torch.tensor([kv_len, kv_len], dtype=torch.int32, device=dev)
    o2 = torch.empty_like(q_bat)

    v100_ops.sw_prefill_bf16(q0, kc2, vc2, o1, bt1, cu1, sk1, q_len, scale, 0, 0.0)
    v100_ops.sw_prefill_bf16(q_bat, kc2, vc2, o2, bt2, cu2, sk2, q_len, scale, 0, 0.0)
    torch.cuda.synchronize()

    assert torch.isfinite(o1).all() and torch.isfinite(o2).all()
    assert torch.equal(o2[:q_len].view(torch.uint16), o1.view(torch.uint16)), (
        f"2x20k req0 diverged from 1x20k solo: "
        f"max|diff|={(o2[:q_len].float() - o1.float()).abs().max().item():.6e}"
    )

    # Verify numerical accuracy against FP32 reference on sampled rows & heads.
    q_pos = torch.arange(kv_len - q_len, kv_len, device=dev)[:, None]
    k_pos = torch.arange(kv_len, device=dev)[None, :]
    for req_i, (qr, kr, vr, out_r) in enumerate(
        ((q0, k0, v0, o2[:q_len]), (q1, k1, v1, o2[q_len:]))
    ):
        for h in (0, 15, 31):
            kvh = h // 4
            sample_rows = [0, 255, q_len - 1]
            qf = qr[sample_rows, h, :].float()
            kf = kr[:, kvh, :].float()
            vf = vr[:, kvh, :].float()
            scores = (qf @ kf.t()) * scale
            mask = k_pos > q_pos[sample_rows]
            scores = scores.masked_fill(mask, float("-inf"))
            ref = torch.softmax(scores, dim=-1) @ vf
            assert _rel_l2(out_r[sample_rows, h, :], ref) < 1.5e-2, (
                f"2x20k req{req_i} head {h} rel_l2 failed"
            )

    def _bench(fn) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(9):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        times.sort()
        return times[len(times) // 2]

    t1 = _bench(
        lambda: v100_ops.sw_prefill_bf16(
            q0, kc2, vc2, o1, bt1, cu1, sk1, q_len, scale, 0, 0.0
        )
    )
    t2 = _bench(
        lambda: v100_ops.sw_prefill_bf16(
            q_bat, kc2, vc2, o2, bt2, cu2, sk2, q_len, scale, 0, 0.0
        )
    )
    per_req_ratio = (t2 / 2.0) / max(t1, 1e-6)
    assert per_req_ratio <= 1.15, (
        f"128 MiB cliff detected: t1={t1:.3f}ms t2={t2:.3f}ms "
        f"per_req_ratio={per_req_ratio:.3f}x > 1.15x"
    )

    # Also verify single-request > 128 MiB (INLINE_KV hot path + local cold isolation):
    # D=256, Hq=16, Hkv=8, page=16 -> 128 KiB/blk_pair -> cap_blks=1024;
    # kv_len=18000 -> 1125 blocks > 1024 -> exercises INLINE_KV directly.
    d_inl, hq_inl, hkv_inl, q_inl, kv_inl = 256, 16, 8, 64, 18000
    sc_inl = 1.0 / math.sqrt(d_inl)
    qi = torch.randn(
        q_inl, hq_inl, d_inl, generator=g, device=dev, dtype=torch.bfloat16
    )
    ki = torch.randn(
        kv_inl, hkv_inl, d_inl, generator=g, device=dev, dtype=torch.bfloat16
    )
    vi = torch.randn(
        kv_inl, hkv_inl, d_inl, generator=g, device=dev, dtype=torch.bfloat16
    )
    kci, vci, bti = _make_paged_kv([ki], [vi], page, strided_vllm=True, seed=6302)
    oi = torch.empty_like(qi)
    v100_ops.sw_prefill_bf16(
        qi, kci, vci, oi, bti,
        torch.tensor([0, q_inl], dtype=torch.int32, device=dev),
        torch.tensor([kv_inl], dtype=torch.int32, device=dev),
        q_inl, sc_inl, 0, 0.0,
    )
    assert torch.isfinite(oi).all()
    q_pos_i = torch.arange(kv_inl - q_inl, kv_inl, device=dev)[:, None]
    k_pos_i = torch.arange(kv_inl, device=dev)[None, :]
    scores_i = (qi[[0, 63], 0].float() @ ki[:, 0].float().t()) * sc_inl
    scores_i = scores_i.masked_fill(k_pos_i > q_pos_i[[0, 63]], float("-inf"))
    ref_i = torch.softmax(scores_i, dim=-1) @ vi[:, 0].float()
    assert _rel_l2(oi[[0, 63], 0], ref_i) < 1.5e-2


@pytest.mark.parametrize("bad_kind", ["v_1e30", "q_nan", "k_nan", "v_nan"])
def test_a04_opus_p1_6_cross_request_outlier_isolation_bitwise(
    bad_kind: str,
) -> None:
    """A-04 / Opus P1-6: req0 outlier/NaN never perturbs req1 (max|diff| == 0)."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(6400 + hash(bad_kind) % 97)
    page = 16

    for d in (128, 256, 512):
        hq, hkv, m = 8, 2, 64
        scale = 1.0 / math.sqrt(d)
        q0 = torch.randn(m, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
        q1 = torch.randn(m, hq, d, generator=g, device=dev, dtype=torch.bfloat16)
        k0 = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
        v0 = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
        k1 = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)
        v1 = torch.randn(m, hkv, d, generator=g, device=dev, dtype=torch.bfloat16)

        if bad_kind == "v_1e30":
            v0[0, 0, 0] = 1e30
        elif bad_kind == "q_nan":
            q0[0, 0, 0] = float("nan")
        elif bad_kind == "k_nan":
            k0[0, 0, 0] = float("nan")
        else:
            v0[0, 0, 0] = float("nan")

        kc, vc, bt = _make_paged_kv(
            [k0, k1], [v0, v1], page, strided_vllm=True, seed=d + 33
        )
        o1_solo = torch.empty_like(q1)
        v100_ops.sw_prefill_bf16(
            q1, kc, vc, o1_solo, bt[1:2].contiguous(),
            torch.tensor([0, m], dtype=torch.int32, device=dev),
            torch.tensor([m], dtype=torch.int32, device=dev),
            m, scale, 0, 0.0,
        )
        o_bat = torch.empty(2 * m, hq, d, dtype=torch.bfloat16, device=dev)
        v100_ops.sw_prefill_bf16(
            torch.cat([q0, q1], dim=0).contiguous(), kc, vc, o_bat, bt,
            torch.tensor([0, m, 2 * m], dtype=torch.int32, device=dev),
            torch.tensor([m, m], dtype=torch.int32, device=dev),
            m, scale, 0, 0.0,
        )
        assert torch.equal(
            o_bat[m:].view(torch.uint16), o1_solo.view(torch.uint16)
        ), f"sw_prefill D={d} {bad_kind} perturbed req1!"
        if bad_kind == "v_1e30":
            ref0 = _ref_causal_f64(q0, k0, v0, scale)
            assert torch.isfinite(o_bat[:m]).all()
            assert _rel_l2(o_bat[:m], ref0) < 2e-2

    # bidir_attn_d128_bf16: both 8w (gq=1) and v3 (gq=7)
    for hq_b, hkv_b in ((4, 4), (28, 4)):
        seq_b, d_b = 64, 128
        scale_b = 1.0 / math.sqrt(d_b)
        q0 = torch.randn(
            seq_b, hq_b, d_b, generator=g, device=dev, dtype=torch.bfloat16
        )
        q1 = torch.randn(
            seq_b, hq_b, d_b, generator=g, device=dev, dtype=torch.bfloat16
        )
        k0 = torch.randn(
            seq_b, hkv_b, d_b, generator=g, device=dev, dtype=torch.bfloat16
        )
        v0 = torch.randn(
            seq_b, hkv_b, d_b, generator=g, device=dev, dtype=torch.bfloat16
        )
        k1 = torch.randn(
            seq_b, hkv_b, d_b, generator=g, device=dev, dtype=torch.bfloat16
        )
        v1 = torch.randn(
            seq_b, hkv_b, d_b, generator=g, device=dev, dtype=torch.bfloat16
        )
        if bad_kind == "v_1e30":
            v0[0, 0, 0] = 1e30
        elif bad_kind == "q_nan":
            q0[0, 0, 0] = float("nan")
        elif bad_kind == "k_nan":
            k0[0, 0, 0] = float("nan")
        else:
            v0[0, 0, 0] = float("nan")

        o1_solo = torch.empty_like(q1)
        v100_ops.bidir_attn_d128_bf16(
            q1, k1, v1, o1_solo,
            torch.tensor([0, seq_b], dtype=torch.int32, device=dev),
            seq_b, scale_b,
        )
        o_bat = torch.empty(2 * seq_b, hq_b, d_b, dtype=torch.bfloat16, device=dev)
        v100_ops.bidir_attn_d128_bf16(
            torch.cat([q0, q1], dim=0).contiguous(),
            torch.cat([k0, k1], dim=0).contiguous(),
            torch.cat([v0, v1], dim=0).contiguous(),
            o_bat,
            torch.tensor([0, seq_b, 2 * seq_b], dtype=torch.int32, device=dev),
            seq_b, scale_b,
        )
        assert torch.equal(
            o_bat[seq_b:].view(torch.uint16), o1_solo.view(torch.uint16)
        ), f"bidir hq={hq_b} hkv={hkv_b} {bad_kind} perturbed seq1!"
        if bad_kind == "v_1e30":
            ref0 = _ref_bidir_f64(q0, k0, v0, scale_b)
            assert torch.isfinite(o_bat[:seq_b]).all()
            assert _rel_l2(o_bat[:seq_b], ref0) < 2e-2


def test_a04_opus_p2_12_reject_out_aliasing_qkv() -> None:
    """A-04 / Opus P2-12: sw_prefill_bf16 & bidir_attn_d128_bf16 reject out aliasing."""
    dev = torch.device("cuda")
    m, hq, hkv, d, page = 32, 4, 4, 128, 16
    scale = 1.0 / math.sqrt(d)

    q = torch.randn(m, hq, d, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(m, hkv, d, device=dev, dtype=torch.bfloat16)
    vs = torch.randn(m, hkv, d, device=dev, dtype=torch.bfloat16)
    kc, vc, bt = _make_paged_kv([ks], [vs], page, strided_vllm=True, seed=6501)
    cu = torch.tensor([0, m], dtype=torch.int32, device=dev)
    sk = torch.tensor([m], dtype=torch.int32, device=dev)

    # sw_prefill_bf16: out aliases q, k_cache, v_cache
    with pytest.raises(RuntimeError):
        v100_ops.sw_prefill_bf16(q, kc, vc, q, bt, cu, sk, m, scale, 0, 0.0)
    kc_contig = torch.randn(4, page, hkv, d, device=dev, dtype=torch.bfloat16)
    vc_contig = torch.randn(4, page, hkv, d, device=dev, dtype=torch.bfloat16)
    out_alias_k = kc_contig.view(-1, hkv, d)[:m]
    out_alias_v = vc_contig.view(-1, hkv, d)[:m]
    with pytest.raises(RuntimeError):
        v100_ops.sw_prefill_bf16(
            q, kc_contig, vc_contig, out_alias_k, bt, cu, sk, m, scale, 0, 0.0
        )
    with pytest.raises(RuntimeError):
        v100_ops.sw_prefill_bf16(
            q, kc_contig, vc_contig, out_alias_v, bt, cu, sk, m, scale, 0, 0.0
        )

    # bidir_attn_d128_bf16: out aliases q, k, v, or packed qkv slice
    with pytest.raises(RuntimeError):
        v100_ops.bidir_attn_d128_bf16(q, ks, vs, q, cu, m, scale)
    with pytest.raises(RuntimeError):
        v100_ops.bidir_attn_d128_bf16(q, ks, vs, ks, cu, m, scale)
    with pytest.raises(RuntimeError):
        v100_ops.bidir_attn_d128_bf16(q, ks, vs, vs, cu, m, scale)
    qkv = torch.randn(m, hq + 2 * hkv, d, device=dev, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        v100_ops.bidir_attn_d128_bf16(
            qkv[:, :hq], qkv[:, hq : hq + hkv], qkv[:, hq + hkv :],
            qkv[:, :hq], cu, m, scale,
        )
