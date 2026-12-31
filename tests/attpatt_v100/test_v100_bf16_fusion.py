# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physical V100 CUDA tests for R3B BF16 fused norm/RoPE/act, norm+pack, and MLP."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.attpatt_v100.test_v100_bf16_ops import CoverageAuditor, _cos_sim, _rel_l2
from vllm.attpatt_v100 import bf16 as v100_bf16
from vllm.attpatt_v100 import ops as v100_ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 0)
    or not v100_bf16.bf16_fusion_ops_available(),
    reason="Requires physical V100 (sm_70) with built R3B BF16 _attpatt_v100_ops",
)


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, unit_offset: bool):
    xf = x.float()
    wf = (w.float() + 1.0) if unit_offset else w.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * wf).to(x.dtype)


def _ref_rope_neox(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    d = cos.shape[-1]
    x1, x2 = x[..., :d], x[..., d : 2 * d]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    if 2 * d < x.shape[-1]:
        return torch.cat([o1, o2, x[..., 2 * d :]], dim=-1)
    return torch.cat([o1, o2], dim=-1)


def _ref_rope_gptj(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rot = cos.shape[-1] * 2
    xr = x[..., :rot]
    x1, x2 = xr[..., 0::2], xr[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    out = torch.stack([o1, o2], dim=-1).flatten(-2)
    if rot < x.shape[-1]:
        return torch.cat([out, x[..., rot:]], dim=-1)
    return out


def _pack_w(w_bf16: torch.Tensor, dev: torch.device):
    ws = torch.zeros(1, dtype=torch.int32, device=dev)
    w_buf = w_bf16.clone().contiguous()
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_buf, ws, 1, w_bf16.shape[0], 15
    )
    assert loss == 0
    return w_buf.view(torch.float16), ew, bool(is_row)


# ---------------------------------------------------------------------------
# 1. All 10 v100_fused_norm_rope.cu BF16 ops + qkv_rope_inplace BF16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h", [128, 2560, 5120])
@pytest.mark.parametrize("unit_offset", [False, True])
def test_bf16_rmsnorm_and_fused_add_rmsnorm(h: int, unit_offset: bool) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(101 + h + int(unit_offset))
    x = torch.randn(32, h, generator=g, device=dev, dtype=torch.bfloat16)
    res = torch.randn(32, h, generator=g, device=dev, dtype=torch.bfloat16)
    w = torch.randn(h, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    eps = 1e-6

    out = torch.ops._attpatt_v100_ops.rmsnorm_fp16(x, w, eps, unit_offset)
    ref = _ref_rmsnorm(x, w, eps, unit_offset)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    assert _rel_l2(out, ref) < 1e-2

    x_in, r_in = x.clone(), res.clone()
    torch.ops._attpatt_v100_ops.fused_add_rmsnorm_fp16(x_in, r_in, w, eps, unit_offset)
    ref_r = (x.float() + res.float()).to(torch.bfloat16)
    ref_x = _ref_rmsnorm(ref_r, w, eps, unit_offset)
    assert torch.equal(r_in.view(torch.uint16), ref_r.view(torch.uint16))
    assert _rel_l2(x_in, ref_x) < 1e-2

    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.rmsnorm_fp16,
        (x, w, eps, unit_offset),
        test_utils=("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.fused_add_rmsnorm_fp16,
        (x.clone(), res.clone(), w, eps, unit_offset),
        test_utils=("test_schema", "test_faketensor"),
    )


@pytest.mark.parametrize("h", [2560, 5120])
@pytest.mark.parametrize("unit_offset", [False, True])
@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16, torch.float32])
def test_bf16_gemma4_post_add_pre_scale_rmsnorm(
    h: int, unit_offset: bool, scale_dtype: torch.dtype | None
) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(202 + h + int(unit_offset))
    x = torch.randn(16, h, generator=g, device=dev, dtype=torch.bfloat16)
    res = torch.randn(16, h, generator=g, device=dev, dtype=torch.bfloat16)
    w_post = torch.randn(h, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w_pre = torch.randn(h, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    eps = 1e-6

    out, new_r = torch.ops._attpatt_v100_ops.fused_post_add_pre_rmsnorm_fp16(
        x, res, w_post, w_pre, eps, unit_offset
    )
    post = _ref_rmsnorm(x, w_post, eps, unit_offset)
    ref_nr = (res.float() + post.float()).to(torch.bfloat16)
    ref_out = _ref_rmsnorm(ref_nr, w_pre, eps, unit_offset)
    assert _rel_l2(new_r, ref_nr) < 1e-2 and _rel_l2(out, ref_out) < 1e-2

    sc = (
        torch.tensor([0.75], dtype=scale_dtype, device=dev)
        if scale_dtype is not None
        else None
    )
    out_s = torch.ops._attpatt_v100_ops.fused_post_add_scale_rmsnorm_fp16(
        x, res, w_post, sc, eps, unit_offset
    )
    ref_s = ref_nr.float() * (float(sc.item()) if sc is not None else 1.0)
    assert _rel_l2(out_s, ref_s) < 1e-2

    if sc is not None:
        out_sp, nr_sp = (
            torch.ops._attpatt_v100_ops.fused_post_add_scale_pre_rmsnorm_fp16(
                x, res, w_post, w_pre, sc, eps, unit_offset
            )
        )
        ref_nr_sp = ref_s.to(torch.bfloat16)
        ref_out_sp = _ref_rmsnorm(ref_nr_sp, w_pre, eps, unit_offset)
        assert _rel_l2(nr_sp, ref_nr_sp) < 1e-2 and _rel_l2(out_sp, ref_out_sp) < 1e-2


@pytest.mark.parametrize(
    "head_dim,rotary_dim",
    [(64, 64), (128, 128), (128, 64), (256, 256), (512, 512), (512, 128)],
)
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_v_norm", [False, True])
def test_bf16_fused_qkv_norm_rope(
    head_dim: int,
    rotary_dim: int,
    is_neox: bool,
    cs_dtype: torch.dtype,
    has_v_norm: bool,
) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(
        303 + head_dim + rotary_dim + int(is_neox)
    )
    t, hq, hk = 17, 4, 2
    q_size, kv_size = hq * head_dim, hk * head_dim
    qkv = torch.randn(
        t, q_size + 2 * kv_size, generator=g, device=dev, dtype=torch.bfloat16
    )
    q_w = torch.randn(head_dim, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    k_w = torch.randn(head_dim, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    positions = torch.arange(t, device=dev, dtype=torch.int64) * 3
    max_pos = int(positions.max().item()) + 4
    freqs = torch.randn(
        max_pos, rotary_dim // 2, generator=g, device=dev, dtype=torch.float32
    )
    cs = (
        torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)
        .to(cs_dtype)
        .contiguous()
    )
    eps = 1e-6

    qkv_out = qkv.clone()
    torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
        qkv_out,
        q_w,
        k_w,
        positions,
        cs,
        q_size,
        kv_size,
        head_dim,
        rotary_dim,
        eps,
        False,
        is_neox,
        has_v_norm,
    )

    q_ref, k_ref, v_ref = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q_ref = _ref_rmsnorm(q_ref.view(t, hq, head_dim), q_w, eps, False).float()
    k_ref = _ref_rmsnorm(k_ref.view(t, hk, head_dim), k_w, eps, False).float()
    cos = cs[positions, : rotary_dim // 2].float().unsqueeze(1)
    sin = cs[positions, rotary_dim // 2 :].float().unsqueeze(1)
    rope_fn = _ref_rope_neox if is_neox else _ref_rope_gptj
    q_ref = rope_fn(q_ref, cos, sin).reshape(t, q_size)
    k_ref = rope_fn(k_ref, cos, sin).reshape(t, kv_size)
    if has_v_norm:
        vf = v_ref.view(t, hk, head_dim).float()
        v_ref = (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + eps)).reshape(
            t, kv_size
        )
    else:
        v_ref = v_ref.float()

    q_got, k_got, v_got = qkv_out.split([q_size, kv_size, kv_size], dim=-1)
    assert _rel_l2(q_got, q_ref) < 1.5e-2
    assert _rel_l2(k_got, k_ref) < 1.5e-2
    assert _rel_l2(v_got, v_ref) < 1.5e-2


@pytest.mark.parametrize("rotary_dim", [64, 128])
@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
def test_bf16_qkv_rope_inplace(rotary_dim: int, cs_dtype: torch.dtype) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(404 + rotary_dim)
    t, hq, hk, d = 33, 8, 2, 128
    q_size, kv_size = hq * d, hk * d
    qkv = torch.randn(
        t, q_size + 2 * kv_size, generator=g, device=dev, dtype=torch.bfloat16
    )
    pos = torch.arange(t, device=dev, dtype=torch.int64) + 5
    freqs = torch.randn(
        t + 10, rotary_dim // 2, generator=g, device=dev, dtype=torch.float32
    )
    cs = (
        torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)
        .to(cs_dtype)
        .contiguous()
    )

    qkv_out = qkv.clone()
    torch.ops._attpatt_v100_ops.qkv_rope_inplace_fp16(
        qkv_out, pos, cs, q_size, kv_size, d, rotary_dim, True
    )
    q_ref, k_ref, v_ref = qkv.split([q_size, kv_size, kv_size], dim=-1)
    cos = cs[pos, : rotary_dim // 2].float().unsqueeze(1)
    sin = cs[pos, rotary_dim // 2 :].float().unsqueeze(1)
    q_ref = _ref_rope_neox(q_ref.view(t, hq, d).float(), cos, sin).reshape(t, q_size)
    k_ref = _ref_rope_neox(k_ref.view(t, hk, d).float(), cos, sin).reshape(t, kv_size)
    q_got, k_got, v_got = qkv_out.split([q_size, kv_size, kv_size], dim=-1)
    assert _rel_l2(q_got, q_ref) < 1e-2
    assert _rel_l2(k_got, k_ref) < 1e-2
    assert torch.equal(v_got.view(torch.uint16), v_ref.view(torch.uint16))


@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("is_silu", [True, False])
def test_bf16_gdn_gated_rmsnorm(
    w_dtype: torch.dtype, norm_before_gate: bool, is_silu: bool
) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(
        505 + int(norm_before_gate) + 2 * int(is_silu)
    )
    m, hv, d = 24, 8, 128
    x = torch.randn(m, hv * d, generator=g, device=dev, dtype=torch.bfloat16)
    z = torch.randn(m, hv * d, generator=g, device=dev, dtype=torch.bfloat16)
    w = torch.randn(d, generator=g, device=dev, dtype=w_dtype)
    out = x.clone()  # test in-place out == x
    eps = 1e-6
    torch.ops._attpatt_v100_ops.fused_gdn_gated_rmsnorm_fp16(
        out, z, w, out, eps, hv, d, norm_before_gate, is_silu
    )
    xf, zf, wf = x.view(m, hv, d).float(), z.view(m, hv, d).float(), w.float()
    gate = F.silu(zf) if is_silu else torch.sigmoid(zf)
    if not norm_before_gate:
        xf = xf * gate
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * wf
    if norm_before_gate:
        y = y * gate
    assert _rel_l2(out.view(m, hv, d), y) < 1e-2


@pytest.mark.parametrize("act_type", [0, 1, 2])
def test_bf16_fused_act_and_mul_and_sigmoid_gate_mul(act_type: int) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(606 + act_type)
    x = torch.randn(32, 4096, generator=g, device=dev, dtype=torch.bfloat16)
    out = torch.ops._attpatt_v100_ops.fused_act_and_mul_fp16(x, act_type)
    gf, uf = x[:, :2048].float(), x[:, 2048:].float()
    if act_type == 0:
        ref = F.silu(gf) * uf
    elif act_type == 1:
        ref = F.gelu(gf, approximate="tanh") * uf
    else:
        ref = F.gelu(gf, approximate="none") * uf
    assert out.dtype == torch.bfloat16 and _rel_l2(out, ref) < 1e-2

    if act_type == 0:
        xg = torch.randn(32, 2048, generator=g, device=dev, dtype=torch.bfloat16)
        gate = torch.randn(32, 2048, generator=g, device=dev, dtype=torch.bfloat16)
        sgm = torch.ops._attpatt_v100_ops.fused_sigmoid_gate_mul_fp16(xg, gate)
        ref_sgm = xg.float() * torch.sigmoid(gate.float())
        assert sgm.dtype == torch.bfloat16 and _rel_l2(sgm, ref_sgm) < 1e-2


@pytest.mark.parametrize("head_dim,rotary_dim", [(128, 64), (256, 128)])
@pytest.mark.parametrize("has_mrope", [False, True])
@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
def test_bf16_fused_qk_rmsnorm_rope_gate(
    head_dim: int, rotary_dim: int, has_mrope: bool, cs_dtype: torch.dtype
) -> None:
    from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(707 + head_dim + int(has_mrope))
    m, hq, hkv = 13, 4, 2
    q_gate = torch.randn(
        m, hq * 2 * head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    k = torch.randn(m, hkv * head_dim, generator=g, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(head_dim, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    kw = torch.randn(head_dim, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    pos = (
        torch.randint(0, 64, (3, m), generator=g, device=dev, dtype=torch.int64)
        if has_mrope
        else torch.arange(m, device=dev, dtype=torch.int32)
    )
    freqs = torch.randn(
        64, rotary_dim // 2, generator=g, device=dev, dtype=torch.float32
    )
    cs = (
        torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)
        .to(cs_dtype)
        .contiguous()
    )
    mh = rotary_dim // 6 if has_mrope else 0
    mw = rotary_dim // 6 if has_mrope else 0
    mrope_sec = [rotary_dim // 2 - mh - mw, mh, mw] if has_mrope else None

    q_o, k_o, g_o = fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        qw,
        kw,
        cs,
        pos,
        1e-6,
        hq,
        hkv,
        head_dim,
        rotary_dim,
        mrope_section=mrope_sec,
        norm_beta=1.0,
    )
    # Reference check for gate copy & Q/K norm+rope.
    qg_v = q_gate.view(m, hq, 2, head_dim)
    assert torch.equal(
        g_o.view(torch.uint16), qg_v[:, :, 1, :].reshape(m, -1).view(torch.uint16)
    )
    assert q_o.dtype == torch.bfloat16 and k_o.dtype == torch.bfloat16
    assert torch.isfinite(q_o).all() and torch.isfinite(k_o).all()
    if not has_mrope:
        q_n = _ref_rmsnorm(qg_v[:, :, 0, :], qw, 1e-6, True).float()
        k_n = _ref_rmsnorm(k.view(m, hkv, head_dim), kw, 1e-6, True).float()
        cos = cs[pos.long(), : rotary_dim // 2].float().unsqueeze(1)
        sin = cs[pos.long(), rotary_dim // 2 :].float().unsqueeze(1)
        assert _rel_l2(q_o, _ref_rope_neox(q_n, cos, sin).reshape(m, -1)) < 1.5e-2
        assert _rel_l2(k_o, _ref_rope_neox(k_n, cos, sin).reshape(m, -1)) < 1.5e-2


# ---------------------------------------------------------------------------
# 2. bf16_rmsnorm_pack, bf16_add_rmsnorm_pack, prepacked linear & fused MLP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h", [128, 2560, 5120, 100])
@pytest.mark.parametrize("unit_offset", [False, True])
def test_bf16_rmsnorm_pack_and_add_rmsnorm_pack(h: int, unit_offset: bool) -> None:
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(808 + h + int(unit_offset))
    m = 32
    x = torch.randn(m, h, generator=g, device=dev, dtype=torch.bfloat16)
    res = torch.randn(m, h, generator=g, device=dev, dtype=torch.bfloat16)
    w = torch.randn(h, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    eps = 1e-6

    y16, ex = torch.ops._attpatt_v100_ops.bf16_rmsnorm_pack(x, w, eps, unit_offset)
    recon = torch.ldexp(y16.float(), ex.to(torch.int32).unsqueeze(1))
    ref = _ref_rmsnorm(x, w, eps, unit_offset)
    assert y16.dtype == torch.float16 and ex.dtype == torch.int16
    assert _rel_l2(recon, ref) < 1e-2

    r_in = res.clone()
    y16_a, ex_a = torch.ops._attpatt_v100_ops.bf16_add_rmsnorm_pack(
        x, r_in, w, eps, unit_offset
    )
    ref_r = (x.float() + res.float()).to(torch.bfloat16)
    ref_a = _ref_rmsnorm(ref_r, w, eps, unit_offset)
    assert torch.equal(r_in.view(torch.uint16), ref_r.view(torch.uint16))
    recon_a = torch.ldexp(y16_a.float(), ex_a.to(torch.int32).unsqueeze(1))
    assert _rel_l2(recon_a, ref_a) < 1e-2

    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.bf16_rmsnorm_pack,
        (x, w, eps, unit_offset),
        test_utils=("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.bf16_add_rmsnorm_pack,
        (x, res.clone(), w, eps, unit_offset),
        test_utils=("test_schema", "test_faketensor"),
    )


@pytest.mark.parametrize("m", [0, 1, 4, 32, 128, 256, 2048])
@pytest.mark.parametrize("act_type", [0, 1])
@pytest.mark.parametrize("per_row", [False, True])
@pytest.mark.parametrize("use_prepacked_in", [False, True])
def test_bf16_gate_up_act_pack_and_prepacked_down_proj(
    m: int, act_type: int, per_row: bool, use_prepacked_in: bool
) -> None:
    """Full fused MLP pipeline across M=0..2048, SiLU/GeLU-tanh, per-tensor/row."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(
        909 + m + 7 * act_type + 13 * int(per_row)
    )
    k, d = (2560, 1024) if m == 2048 else (512, 1024)
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w_gu_ref = torch.randn(
        2 * d, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    w_dn_ref = torch.randn(
        k, d, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(d)
    if per_row:
        w_gu_ref[0] = w_gu_ref[0] * 1e10
        w_gu_ref[1] = w_gu_ref[1] * 1e-4
        w_dn_ref[0] = w_dn_ref[0] * 1e10
        w_dn_ref[1] = w_dn_ref[1] * 1e-4
        x = x * 1e-3

    w_gu16, ew_gu, is_row_gu = _pack_w(w_gu_ref, dev)
    w_dn16, ew_dn, is_row_dn = _pack_w(w_dn_ref, dev)
    if per_row:
        assert is_row_gu and is_row_dn

    if use_prepacked_in:
        w_norm = torch.ones(k, device=dev, dtype=torch.bfloat16)
        x16, ex = torch.ops._attpatt_v100_ops.bf16_rmsnorm_pack(x, w_norm, 1e-6, False)
        x_eff = _ref_rmsnorm(x, w_norm, 1e-6, False)
        mid16, e_mid = torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack(
            None, x16, ex, w_gu16, ew_gu, 0, act_type, 256
        )
    else:
        x_eff = x
        mid16, e_mid = torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack(
            x, None, None, w_gu16, ew_gu, 0, act_type, 256
        )

    out = torch.ops._attpatt_v100_ops.bf16_linear_prepacked(
        mid16, e_mid, w_dn16, ew_dn, 0, None, 256
    )
    assert out.shape == (m, k) and out.dtype == torch.bfloat16
    if m == 0:
        return

    gu_ref = x_eff.float() @ w_gu_ref.float().t()
    gf, uf = gu_ref[:, :d], gu_ref[:, d:]
    mid_ref = (F.silu(gf) if act_type == 0 else F.gelu(gf, approximate="tanh")) * uf
    out_ref = mid_ref @ w_dn_ref.float().t()

    assert torch.isfinite(out).all()
    if per_row:
        assert _rel_l2(out[:, 2:], out_ref[:, 2:]) < 2e-2
    else:
        assert _cos_sim(out, out_ref) > 0.9995
        assert _rel_l2(out, out_ref) < 2e-2


def test_r3b_new_ops_opcheck_and_cuda_graph() -> None:
    """Verify torch.library.opcheck and CUDA Graph capture on all R3B new ops."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1111)
    m, k, d = 32, 512, 1024
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16)
    nw = torch.randn(k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w_gu16, ew_gu, _ = _pack_w(
        torch.randn(2 * d, k, generator=g, device=dev, dtype=torch.bfloat16)
        / math.sqrt(k),
        dev,
    )
    w_dn16, ew_dn, _ = _pack_w(
        torch.randn(k, d, generator=g, device=dev, dtype=torch.bfloat16) / math.sqrt(d),
        dev,
    )
    bias = torch.randn(k, generator=g, device=dev, dtype=torch.bfloat16) * 0.1
    ws = v100_ops.reserve_gemm_workspace(dev)

    x16, ex = torch.ops._attpatt_v100_ops.bf16_rmsnorm_pack(x, nw, 1e-6, False)
    mid16, e_mid = torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack(
        None, x16, ex, w_gu16, ew_gu, 0, 0, 256
    )
    y_skinny = torch.empty(m, k, device=dev, dtype=torch.bfloat16)

    for op, args in (
        (
            torch.ops._attpatt_v100_ops.skinny_gemm_bf16_prepacked,
            (mid16, e_mid, w_dn16, ew_dn, 0, bias, ws, y_skinny),
        ),
        (
            torch.ops._attpatt_v100_ops.bf16_linear_prepacked,
            (mid16, e_mid, w_dn16, ew_dn, 0, bias, 256),
        ),
        (
            torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack,
            (x, None, None, w_gu16, ew_gu, 0, 0, 256),
        ),
        (
            torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack,
            (None, x16, ex, w_gu16, ew_gu, 0, 1, 256),
        ),
    ):
        torch.library.opcheck(op, args, test_utils=("test_schema", "test_faketensor"))

    # CUDA Graph capture & replay on non-default stream (decode M=32 & prefill M=256).
    for mg in (1, 32, 256):
        xg = torch.randn(mg, k, generator=g, device=dev, dtype=torch.bfloat16)
        rg_base = torch.randn(mg, k, generator=g, device=dev, dtype=torch.bfloat16)
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            rg_eager = rg_base.clone()
            x16_e, ex_e = torch.ops._attpatt_v100_ops.bf16_add_rmsnorm_pack(
                xg, rg_eager, nw, 1e-6, False
            )
            m16_e, em_e = torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack(
                None, x16_e, ex_e, w_gu16, ew_gu, 0, 0, 256
            )
            y_eager = torch.ops._attpatt_v100_ops.bf16_linear_prepacked(
                m16_e, em_e, w_dn16, ew_dn, 0, bias, 256
            )
        rg_graph = rg_base.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            x16_g, ex_g = torch.ops._attpatt_v100_ops.bf16_add_rmsnorm_pack(
                xg, rg_graph, nw, 1e-6, False
            )
            m16_g, em_g = torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack(
                None, x16_g, ex_g, w_gu16, ew_gu, 0, 0, 256
            )
            y_graph = torch.ops._attpatt_v100_ops.bf16_linear_prepacked(
                m16_g, em_g, w_dn16, ew_dn, 0, bias, 256
            )
        torch.cuda.current_stream(dev).wait_stream(s)
        rg_graph.copy_(rg_base)
        y_graph.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(rg_graph.view(torch.uint16), rg_eager.view(torch.uint16))
        assert torch.equal(y_graph.view(torch.uint16), y_eager.view(torch.uint16))


def test_bf16_fused_mlp_python_wiring_and_coverage_auditor(monkeypatch) -> None:
    """End-to-end Python apply_bf16_norm_pack_mlp + layer hooks + 0 BF16 aten::mm."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers.activation import GeluAndMul, SiluAndMul
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
    from vllm.models.qwen3_5.nvidia.ops.fused_gdn_gated_norm import (
        fused_gdn_gated_rms_norm,
    )

    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1212)
    h, inter = 512, 1024
    with set_current_vllm_config(VllmConfig()), torch.device(dev):
        ln = RMSNorm(h, eps=1e-6, dtype=torch.bfloat16)
        gln = GemmaRMSNorm(h, eps=1e-6).to(dtype=torch.bfloat16)
        silu_m = SiluAndMul()
        gelu_m = GeluAndMul(approximate="tanh")
        gu = lin_mod.MergedColumnParallelLinear(
            h, [inter, inter], bias=False, params_dtype=torch.bfloat16
        )
        dn = lin_mod.RowParallelLinear(
            inter, h, bias=False, params_dtype=torch.bfloat16
        )
    w_gu = torch.randn(
        2 * inter, h, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(h)
    w_dn = torch.randn(
        h, inter, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(inter)
    ln.weight.data.copy_(
        torch.randn(h, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    )
    gln.weight.data.copy_(
        torch.randn(h, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    )
    gu.weight.data.copy_(w_gu)
    dn.weight.data.copy_(w_dn)
    gu.quant_method.process_weights_after_loading(gu)
    dn.quant_method.process_weights_after_loading(dn)

    # Verify Python layer hooks work in BF16.
    with torch.no_grad():
        x_h = torch.randn(16, h, generator=g, device=dev, dtype=torch.bfloat16)
        assert _rel_l2(ln(x_h), _ref_rmsnorm(x_h, ln.weight, 1e-6, False)) < 1e-2
        assert _rel_l2(gln(x_h), _ref_rmsnorm(x_h, gln.weight, 1e-6, True)) < 1e-2
        x_2h = torch.randn(16, 2 * h, generator=g, device=dev, dtype=torch.bfloat16)
        assert (
            _rel_l2(silu_m(x_2h), F.silu(x_2h[:, :h].float()) * x_2h[:, h:].float())
            < 1e-2
        )
        assert (
            _rel_l2(
                gelu_m(x_2h),
                F.gelu(x_2h[:, :h].float(), approximate="tanh") * x_2h[:, h:].float(),
            )
            < 1e-2
        )
        g_h = torch.randn(16, h, generator=g, device=dev, dtype=torch.bfloat16)
        assert (
            _rel_l2(
                fused_sigmoid_gate_mul(x_h, g_h),
                x_h.float() * torch.sigmoid(g_h.float()),
            )
            < 1e-2
        )
        gdn_o = torch.empty_like(x_h)
        gdn_w = torch.ones(128, device=dev, dtype=torch.bfloat16)
        fused_gdn_gated_rms_norm(
            x_h, g_h, gdn_w, gdn_o, 1e-6, h // 128, 128, True, "silu"
        )
        assert torch.isfinite(gdn_o).all()

        mlp = nn.Module()
        mlp.gate_up_proj = gu
        mlp.down_proj = dn

        for m in (1, 32, 256):
            x = torch.randn(m, h, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            res = torch.randn(m, h, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
            r_in = res.clone()
            with CoverageAuditor() as aud:
                out = v100_bf16.apply_bf16_norm_pack_mlp(ln, mlp, x, r_in, act_type=0)
            assert out is not None and aud.bf16_mm_calls == []
            ref_r = (x.float() + res.float()).to(torch.bfloat16)
            ref_n = _ref_rmsnorm(ref_r, ln.weight, 1e-6, False).float()
            ref_gu = ref_n @ w_gu.float().t()
            ref_out = (F.silu(ref_gu[:, :inter]) * ref_gu[:, inter:]) @ w_dn.float().t()
            assert torch.equal(r_in.view(torch.uint16), ref_r.view(torch.uint16))
            assert _cos_sim(out, ref_out) > 0.9995 and _rel_l2(out, ref_out) < 2e-2

    # Multi-chunk M-split fallback (unaligned D=2052 skips HMMA -> cuBLASLt chunking).
    x_mc = torch.randn(2048, 256, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w_mc = torch.randn(4104, 256, generator=g, device=dev, dtype=torch.bfloat16) / 16.0
    w_mc16, ew_mc, _ = _pack_w(w_mc, dev)
    m16, em = torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack(
        x_mc, None, None, w_mc16, ew_mc, 0, 0, 16
    )
    gu_mc = x_mc.float() @ w_mc.float().t()
    ref_mc = F.silu(gu_mc[:, :2052]) * gu_mc[:, 2052:]
    recon_mc = torch.ldexp(m16.float(), em.to(torch.int32).unsqueeze(1))
    assert _cos_sim(recon_mc, ref_mc) > 0.9995 and _rel_l2(recon_mc, ref_mc) < 2e-2


@pytest.mark.parametrize(
    "m,d,k,act_type,per_row",
    [
        (1, 9728, 256, 0, False),  # wide 1-pass fused_act_mul_pack CACHE_VECS=2
        (16, 18944, 128, 1, True),  # wide 1-pass fused_act_mul_pack CACHE_VECS=3
        (193, 1024, 256, 0, False),  # HMMA 64x256x32_k56 non-multiple M
        (512, 448, 256, 1, True),  # HMMA 128x128x32_k6 odd-128 D per-row
        (512, 9728, 256, 0, False),  # HMMA 128x256x32_k5 + wide quantize CACHE_VECS=2
        (512, 9728, 256, 1, True),  # HMMA 128x256x32_k5 + wide quantize per-row
        (400, 18944, 128, 0, False),  # HMMA 128x128x32_k6 + wide quantize CACHE_VECS=3
    ],
)
def test_bf16_gate_up_act_pack_wide_hmma_regimes_and_cold_exponents(
    m: int, d: int, k: int, act_type: int, per_row: bool
) -> None:
    """Exercise all 3 HMMA BF16 regimes, 1-pass wide pack, and cold exponent paths."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1313 + m + d + act_type + int(per_row))
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w = torch.randn(
        2 * d, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    if per_row:
        w[0] = w[0] * 1e10
        w[1] = w[1] * 1e-4
        x = x * 1e-3
    elif m == 512 and d == 9728:
        # Exercise cold exponent path (|ea + eb| > 126 via subnormal/tiny row)
        x[0] = x[0] * 1e-30
        x[1].zero_()
    w16, ew, is_row = _pack_w(w, dev)
    if per_row:
        assert is_row

    m16, em = torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack(
        x, None, None, w16, ew, 0, act_type, 256
    )
    recon = torch.ldexp(m16.float(), em.to(torch.int32).unsqueeze(1))
    gu = x.float() @ w.float().t()
    gf, uf = gu[:, :d], gu[:, d:]
    ref = (F.silu(gf) if act_type == 0 else F.gelu(gf, approximate="tanh")) * uf
    assert torch.isfinite(recon).all()
    if per_row:
        assert _rel_l2(recon[:, 2:], ref[:, 2:]) < 2e-2
    else:
        if m == 512 and d == 9728:
            assert torch.all(recon[1] == 0.0)
            assert _rel_l2(recon[2:], ref[2:]) < 2e-2
        else:
            assert _cos_sim(recon, ref) > 0.9995
            assert _rel_l2(recon, ref) < 2e-2


# ---------------------------------------------------------------------------
# 3. R3 Active-Testing Review Regression Tests (P0-2, P1-1..P1-3, P2-2..P2-3)
# ---------------------------------------------------------------------------


def test_r3_p0_2_rope_alignment_checks_and_python_fallback() -> None:
    """Misaligned q_w/k_w/cos_sin_cache raise RuntimeError & Python falls back."""
    from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate

    dev = torch.device("cuda")
    t, hq, hk, d = 8, 4, 2, 128
    q_size, kv_size = hq * d, hk * d
    qkv = torch.randn(t, q_size + 2 * kv_size, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(t, device=dev, dtype=torch.int64)
    qw_ok = torch.randn(d, device=dev, dtype=torch.bfloat16)
    kw_ok = torch.randn(d, device=dev, dtype=torch.bfloat16)
    cs_ok = torch.randn(16, d, device=dev, dtype=torch.bfloat16)

    # 1a/1b. fused_qkv_norm_rope_fp16: misaligned q_w and k_w.
    qw_bad = torch.randn(d + 8, device=dev, dtype=torch.bfloat16)[1 : 1 + d]
    kw_bad = torch.randn(d + 8, device=dev, dtype=torch.bfloat16)[1 : 1 + d]
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
            qkv.clone(), qw_bad, kw_ok, pos, cs_ok, q_size, kv_size, d, d,
            1e-6, False, True, False,
        )
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
            qkv.clone(), qw_ok, kw_bad, pos, cs_ok, q_size, kv_size, d, d,
            1e-6, False, True, False,
        )

    # 2. fused_qkv_norm_rope_fp16: misaligned cos_sin_cache.
    cs_bad = torch.randn(16 * d + 8, device=dev, dtype=torch.bfloat16)[
        1 : 1 + 16 * d
    ].view(16, d)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
            qkv.clone(), qw_ok, kw_ok, pos, cs_bad, q_size, kv_size, d, d,
            1e-6, False, True, False,
        )

    # 3. fused_qk_rmsnorm_rope_gate_fp16: misaligned cos_sin_cache & bad stride(0).
    rot = 64
    q_gate = torch.randn(t, hq * 2 * d, device=dev, dtype=torch.bfloat16)
    k_in = torch.randn(t, hk * d, device=dev, dtype=torch.bfloat16)
    cs_g_bad = torch.randn(16 * rot + 8, device=dev, dtype=torch.bfloat16)[
        1 : 1 + 16 * rot
    ].view(16, rot)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops._attpatt_v100_ops.fused_qk_rmsnorm_rope_gate_fp16(
            q_gate, k_in, qw_ok, kw_ok, cs_g_bad, pos, 1e-6, hq, hk, d, rot, 1.0, 0, 0
        )
    cs_stride_bad = torch.randn(16, rot + 6, device=dev, dtype=torch.bfloat16)[:, :rot]
    assert (cs_stride_bad.data_ptr() & 15) == 0 and cs_stride_bad.stride(0) % 8 != 0
    with pytest.raises(RuntimeError, match="stride"):
        torch.ops._attpatt_v100_ops.fused_qk_rmsnorm_rope_gate_fp16(
            q_gate, k_in, qw_ok, kw_ok, cs_stride_bad, pos, 1e-6, hq, hk, d, rot,
            1.0, 0, 0,
        )

    # 4. qkv_rope_inplace_fp16: misaligned cos_sin_cache.
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops._attpatt_v100_ops.qkv_rope_inplace_fp16(
            qkv.clone(), pos, cs_bad, q_size, kv_size, d, d, True
        )

    # Python wrapper falls back cleanly on misaligned / bad-stride cos_sin_cache.
    q_ref, k_ref, g_ref = fused_qk_rmsnorm_rope_gate(
        q_gate, k_in, qw_ok, kw_ok, cs_g_bad.contiguous(), pos, 1e-6, hq, hk, d, rot,
        norm_beta=1.0,
    )
    q_fb1, k_fb1, g_fb1 = fused_qk_rmsnorm_rope_gate(
        q_gate, k_in, qw_ok, kw_ok, cs_g_bad, pos, 1e-6, hq, hk, d, rot, norm_beta=1.0
    )
    assert _rel_l2(q_fb1, q_ref) < 1e-2 and _rel_l2(k_fb1, k_ref) < 1e-2
    assert torch.equal(g_fb1.view(torch.uint16), g_ref.view(torch.uint16))

    q_ref2, k_ref2, _ = fused_qk_rmsnorm_rope_gate(
        q_gate, k_in, qw_ok, kw_ok, cs_stride_bad.contiguous(), pos, 1e-6, hq, hk, d,
        rot, norm_beta=1.0,
    )
    q_fb2, k_fb2, _ = fused_qk_rmsnorm_rope_gate(
        q_gate, k_in, qw_ok, kw_ok, cs_stride_bad, pos, 1e-6, hq, hk, d, rot,
        norm_beta=1.0,
    )
    assert _rel_l2(q_fb2, q_ref2) < 1e-2 and _rel_l2(k_fb2, k_ref2) < 1e-2
    torch.cuda.synchronize()


def test_r3_p1_1_norm_pack_exact_class_and_hooks() -> None:
    """rmsnorm_pack_bf16 & add_rmsnorm_pack_bf16 enforce exact class and no hooks."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm

    dev = torch.device("cuda")

    class _SubRMSNorm(RMSNorm):
        pass

    with set_current_vllm_config(VllmConfig()), torch.device(dev):
        ln = RMSNorm(256, eps=1e-6, dtype=torch.bfloat16)
        gln = GemmaRMSNorm(256, eps=1e-6).to(dtype=torch.bfloat16)
        sub_ln = _SubRMSNorm(256, eps=1e-6, dtype=torch.bfloat16)
    x = torch.randn(8, 256, device=dev, dtype=torch.bfloat16)
    res = torch.randn_like(x)

    # Wrong class or subclass must return None (never silently apply wrong formula).
    assert v100_bf16.rmsnorm_pack_bf16(gln, x, unit_offset=False) is None
    assert (
        v100_bf16.add_rmsnorm_pack_bf16(gln, x, res.clone(), unit_offset=False) is None
    )
    assert v100_bf16.rmsnorm_pack_bf16(ln, x, unit_offset=True) is None
    assert v100_bf16.add_rmsnorm_pack_bf16(ln, x, res.clone(), unit_offset=True) is None
    assert v100_bf16.rmsnorm_pack_bf16(sub_ln, x, unit_offset=False) is None

    # Forward hooks and forward pre-hooks must disable fast path.
    h_post = ln.register_forward_hook(lambda m, inp, out: out)
    try:
        assert v100_bf16.rmsnorm_pack_bf16(ln, x, unit_offset=False) is None
        assert (
            v100_bf16.add_rmsnorm_pack_bf16(ln, x, res.clone(), unit_offset=False)
            is None
        )
    finally:
        h_post.remove()

    h_pre = ln.register_forward_pre_hook(lambda m, inp: inp)
    try:
        assert v100_bf16.rmsnorm_pack_bf16(ln, x, unit_offset=False) is None
        assert (
            v100_bf16.add_rmsnorm_pack_bf16(ln, x, res.clone(), unit_offset=False)
            is None
        )
    finally:
        h_pre.remove()

    # After hooks removed, exact class succeeds.
    assert v100_bf16.rmsnorm_pack_bf16(ln, x, unit_offset=False) is not None
    assert v100_bf16.rmsnorm_pack_bf16(gln, x, unit_offset=True) is not None


def test_r3_p1_2_gemma4_mixed_norm_dtype_fallback() -> None:
    """Gemma4DecoderLayer falls back on mixed FP32 norm weight or eps mismatch."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.gemma4 import Gemma4DecoderLayer

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1414)
    h = 256
    x = torch.randn(8, h, generator=g, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(8, device=dev, dtype=torch.int64)

    def _make_layer(
        post_attn_dtype: torch.dtype, pre_ff_eps: float
    ) -> Gemma4DecoderLayer:
        layer = Gemma4DecoderLayer.__new__(Gemma4DecoderLayer)
        nn.Module.__init__(layer)
        layer.hidden_size = h
        layer.enable_moe_block = False
        layer._use_sm70_fused_norm = True
        layer._use_sm70_fused_ple = False
        layer.per_layer_input_gate = None
        layer.per_layer_projection = None
        layer.post_per_layer_input_norm = None
        with set_current_vllm_config(VllmConfig()), torch.device(dev):
            layer.input_layernorm = RMSNorm(h, eps=1e-6, dtype=torch.bfloat16)
            layer.post_attention_layernorm = RMSNorm(
                h, eps=1e-6, dtype=post_attn_dtype
            )
            layer.pre_feedforward_layernorm = RMSNorm(
                h, eps=pre_ff_eps, dtype=torch.bfloat16
            )
            layer.post_feedforward_layernorm = RMSNorm(
                h, eps=1e-6, dtype=torch.bfloat16
            )
        layer.register_buffer(
            "layer_scalar", torch.tensor([0.5], device=dev, dtype=torch.float32)
        )
        layer.self_attn = lambda positions, hidden_states, **kw: hidden_states * 0.5
        layer.mlp = lambda hs: hs * 0.25
        return layer

    # Case 1: mixed FP32 post_attention_layernorm must fall back instead of crashing.
    layer_mixed = _make_layer(torch.float32, 1e-6)
    with torch.no_grad():
        out_mixed, pre_next = layer_mixed(pos, x, None)
    assert pre_next is None and torch.isfinite(out_mixed).all()

    # Case 2: mismatched eps between post_attention & pre_feedforward must fall back.
    layer_eps = _make_layer(torch.bfloat16, 1.0)
    with torch.no_grad():
        out_eps, _ = layer_eps(pos, x, None)
        # Sequential reference with eps=1.0 on pre_feedforward_layernorm.
        h1 = _ref_rmsnorm(x, layer_eps.input_layernorm.weight, 1e-6, False) * 0.5
        r1 = (
            _ref_rmsnorm(h1, layer_eps.post_attention_layernorm.weight, 1e-6, False) + x
        )
        h2 = (
            _ref_rmsnorm(r1, layer_eps.pre_feedforward_layernorm.weight, 1.0, False)
            * 0.25
        )
        ref_eps = (
            _ref_rmsnorm(h2, layer_eps.post_feedforward_layernorm.weight, 1e-6, False)
            + r1
        ) * 0.5
    assert _rel_l2(out_eps, ref_eps) < 1.5e-2


def test_r3_p1_3_maybe_bf16_norm_pack_for_qkv_clones_residual(monkeypatch) -> None:
    """Layer-0 residual=None clones x so inputs_embeds stay intact."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers.layernorm import RMSNorm

    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    dev = torch.device("cuda")
    h = 256
    with set_current_vllm_config(VllmConfig()), torch.device(dev):
        ln = RMSNorm(h, eps=1e-6, dtype=torch.bfloat16)
        qkv_proj = lin_mod.QKVParallelLinear(
            h, 64, 4, 2, bias=False, params_dtype=torch.bfloat16
        )
    qkv_proj.weight.data.normal_(0.0, 0.02)
    qkv_proj.quant_method.process_weights_after_loading(qkv_proj)

    inputs_embeds = torch.randn(8, h, device=dev, dtype=torch.bfloat16)
    orig = inputs_embeds.clone()
    res_pack = v100_bf16.maybe_bf16_norm_pack_for_qkv(ln, qkv_proj, inputs_embeds, None)
    assert res_pack is not None
    _, residual = res_pack
    assert residual.data_ptr() != inputs_embeds.data_ptr()

    # Subsequent in-place add_rmsnorm_pack on residual must not mutate inputs_embeds.
    _ = v100_bf16.add_rmsnorm_pack_bf16(ln, torch.ones_like(inputs_embeds), residual)
    assert torch.equal(inputs_embeds.view(torch.uint16), orig.view(torch.uint16))


@pytest.mark.parametrize("unit_offset", [False, True])
def test_r3_p2_2_fused_add_rmsnorm_bf16_1pass_2pass_exact_parity(
    unit_offset: bool,
) -> None:
    """fused_add_rmsnorm_fp16 (BF16) 1-pass (H=2560) matches 2-pass (H=5120) & pack."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1515 + int(unit_offset))
    # 1.0 + 0.005 rounds to 1.0078125 in BF16 (differs from FP32 1.005).
    x_2560 = torch.full((4, 2560), 1.0, device=dev, dtype=torch.bfloat16)
    r_2560 = torch.full((4, 2560), 0.005, device=dev, dtype=torch.bfloat16)
    w_2560 = (
        torch.randn(2560, generator=g, device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
    )

    x1, r1 = x_2560.clone(), r_2560.clone()
    torch.ops._attpatt_v100_ops.fused_add_rmsnorm_fp16(
        x1, r1, w_2560, 1e-6, unit_offset
    )

    x2, r2 = x_2560.repeat(1, 2), r_2560.repeat(1, 2)
    w2 = w_2560.repeat(2)
    torch.ops._attpatt_v100_ops.fused_add_rmsnorm_fp16(x2, r2, w2, 1e-6, unit_offset)
    assert torch.equal(x1.view(torch.uint16), x2[:, :2560].view(torch.uint16))

    # Bit-for-bit match vs volta_bf16::core::fused_add_rmsnorm_pack (H=2560 & 5120).
    for h in (2560, 5120):
        xr = torch.randn(8, h, generator=g, device=dev, dtype=torch.bfloat16)
        rr = torch.randn(8, h, generator=g, device=dev, dtype=torch.bfloat16)
        wr = torch.randn(h, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
        xa, ra = xr.clone(), rr.clone()
        torch.ops._attpatt_v100_ops.fused_add_rmsnorm_fp16(
            xa, ra, wr, 1e-6, unit_offset
        )
        rb = rr.clone()
        y16, ex = torch.ops._attpatt_v100_ops.bf16_add_rmsnorm_pack(
            xr, rb, wr, 1e-6, unit_offset
        )
        xb = torch.ldexp(y16.float(), ex.to(torch.int32).unsqueeze(1)).to(
            torch.bfloat16
        )
        assert torch.equal(ra.view(torch.uint16), rb.view(torch.uint16))
        assert torch.equal(xa.view(torch.uint16), xb.view(torch.uint16))


def test_r3_p2_3_ew_rows_scalar_conflict_and_mlp_guard_order(monkeypatch) -> None:
    """ew_rows + ew_scalar!=0 raises; ineligible MLP leaves residual untouched."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers.layernorm import RMSNorm

    dev = torch.device("cuda")
    x = torch.randn(8, 64, device=dev, dtype=torch.bfloat16)
    x_big = torch.randn(192, 64, device=dev, dtype=torch.bfloat16)
    w_dn16, ew_dn, _ = _pack_w(
        torch.randn(64, 64, device=dev, dtype=torch.bfloat16), dev
    )
    w_gu16, ew_gu, _ = _pack_w(
        torch.randn(128, 64, device=dev, dtype=torch.bfloat16), dev
    )
    nw = torch.ones(64, device=dev, dtype=torch.bfloat16)
    x16, ex = torch.ops._attpatt_v100_ops.bf16_rmsnorm_pack(x, nw, 1e-6, False)
    x16_big, ex_big = torch.ops._attpatt_v100_ops.bf16_rmsnorm_pack(
        x_big, nw, 1e-6, False
    )
    ws = v100_ops.reserve_gemm_workspace(dev)
    y = torch.empty(8, 64, device=dev, dtype=torch.bfloat16)

    for fn in (
        lambda: torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
            x, w_dn16, ew_dn, 1, None, 256
        ),
        lambda: torch.ops._attpatt_v100_ops.bf16_linear_rowcol_f32(
            x, w_dn16, ew_dn, 1, None, 256
        ),
        lambda: torch.ops._attpatt_v100_ops.bf16_linear_prepacked(
            x16, ex, w_dn16, ew_dn, 1, None, 256
        ),
        lambda: torch.ops._attpatt_v100_ops.bf16_linear_prepacked(
            x16_big, ex_big, w_dn16, ew_dn, 1, None, 256
        ),
        lambda: torch.ops._attpatt_v100_ops.bf16_gate_up_act_pack(
            x, None, None, w_gu16, ew_gu, 1, 0, 256
        ),
        lambda: torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed(
            x, w_dn16, ew_dn, 1, None, ws, y
        ),
        lambda: torch.ops._attpatt_v100_ops.skinny_gemm_bf16_prepacked(
            x16, ex, w_dn16, ew_dn, 1, None, ws, y
        ),
    ):
        with pytest.raises(RuntimeError, match="ew_"):
            fn()

    # Ineligible MLP (forward hook on gate_up_proj) must leave residual untouched.
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    with set_current_vllm_config(VllmConfig()), torch.device(dev):
        ln = RMSNorm(64, eps=1e-6, dtype=torch.bfloat16)
        gu = lin_mod.MergedColumnParallelLinear(
            64, [64, 64], bias=False, params_dtype=torch.bfloat16
        )
        dn = lin_mod.RowParallelLinear(64, 64, bias=False, params_dtype=torch.bfloat16)
    gu.weight.data.normal_(0.0, 0.02)
    dn.weight.data.normal_(0.0, 0.02)
    gu.quant_method.process_weights_after_loading(gu)
    dn.quant_method.process_weights_after_loading(dn)
    mlp = nn.Module()
    mlp.gate_up_proj = gu
    mlp.down_proj = dn
    res = torch.randn(8, 64, device=dev, dtype=torch.bfloat16)
    res_orig = res.clone()
    h_hook = gu.register_forward_hook(lambda m, inp, out: out)
    try:
        out_none = v100_bf16.apply_bf16_norm_pack_mlp(ln, mlp, x, res, act_type=0)
        assert out_none is None
        assert torch.equal(res.view(torch.uint16), res_orig.view(torch.uint16))
    finally:
        h_hook.remove()
