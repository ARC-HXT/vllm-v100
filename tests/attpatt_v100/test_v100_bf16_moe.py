# SPDX-License-Identifier: Apache-2.0
"""Physical V100 (sm_70) CUDA tests for native BF16 Fused MoE & GateLinear."""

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
    return float((af - bf).norm() / bf.norm().clamp_min(1e-300))


def _ref_moe_fp32(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_map: torch.Tensor | None = None,
    activation: str = "silu",
) -> torch.Tensor:
    """Exact FP32 reference for gated MoE (TP & EP, silu & gelu_tanh)."""
    m, k = x.shape
    e_local = w1.shape[0]
    n_inter = w2.shape[2]
    topk = topk_ids.shape[1]
    xf = x.float()
    w1f = w1.float()
    w2f = w2.float()
    out = torch.zeros((m, k), dtype=torch.float32, device=x.device)

    for tok in range(m):
        for s in range(topk):
            gid = int(topk_ids[tok, s].item())
            if expert_map is not None:
                if gid < 0 or gid >= expert_map.numel():
                    continue
                le = int(expert_map[gid].item())
            else:
                le = gid
            if le < 0 or le >= e_local:
                continue
            gu = xf[tok] @ w1f[le].t()
            g = gu[:n_inter]
            u = gu[n_inter:]
            if activation == "silu":
                inter = F.silu(g) * u
            elif activation in ("gelu_tanh", "gelu_pytorch_tanh"):
                inter = F.gelu(g, approximate="tanh") * u
            else:
                raise ValueError(f"Unsupported activation {activation}")
            # Round intermediate to BF16 to match fused kernel's BF16 inter boundary?
            # Compare against pure unrounded FP32 ref (strictest check!).
            y_e = inter @ w2f[le].t()
            out[tok] += float(topk_weights[tok, s].item()) * y_e
    return out


def _pack_moe_pair(w1_ref: torch.Tensor, w2_ref: torch.Tensor):
    """Pack 3D BF16 (w1, w2) in-place using bf16_pack_groups_inplace_auto."""
    dev = w1_ref.device
    e1, r1, _ = w1_ref.shape
    e2, r2, _ = w2_ref.shape
    ws = torch.zeros(max(e1, e2, 1), dtype=torch.int32, device=dev)
    w1_buf = w1_ref.clone()
    w2_buf = w2_ref.clone()
    ew1, is_r1, _, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w1_buf, ws, e1, e1 * r1, 15
    )
    ew2, is_r2, _, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w2_buf, ws, e2, e2 * r2, 15
    )
    ew1_kw = {"ew1_rows": ew1.view(e1, r1)} if is_r1 else {"ew1_exp": ew1}
    ew2_kw = {"ew2_rows": ew2.view(e2, r2)} if is_r2 else {"ew2_exp": ew2}
    return w1_buf.view(torch.float16), w2_buf.view(torch.float16), {**ew1_kw, **ew2_kw}


def test_bf16_pack_moe_weight_inplace_auto_modes_and_nan_rollback() -> None:
    """Audit per-expert, smart per-row upgrade, intra-row subnormal, NaN rollback."""
    dev = torch.device("cuda")
    ws = torch.zeros(16, dtype=torch.int32, device=dev)
    g = torch.Generator(device=dev).manual_seed(101)

    # 1. Per-expert lossless (normal weights, different scales per expert).
    w_exp = torch.randn(8, 32, 64, generator=g, device=dev, dtype=torch.bfloat16)
    w_exp[0] *= 1e12
    w_exp[1] *= 1e-12
    w_exp_ref = w_exp.clone()
    ptr0 = w_exp.data_ptr()
    ew, is_row, loss, err = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_exp, ws, 8, 8 * 32, 15
    )
    assert w_exp.data_ptr() == ptr0 and is_row == 0 and loss == 0 and err == 0.0
    assert ew.shape == (8,)
    rec = v100_bf16._dequantize_weight(w_exp.view(torch.float16), ew)
    assert torch.equal(rec.view(torch.uint16), w_exp_ref.view(torch.uint16))

    # 2. Synthetic per-row outlier: auto-upgrades to per-row with loss == 0.
    w_row = torch.randn(4, 16, 64, generator=g, device=dev, dtype=torch.bfloat16)
    w_row[2, 0, :] = torch.tensor(1e20, dtype=torch.bfloat16, device=dev)
    w_row[2, 1, :] = torch.tensor(1.0, dtype=torch.bfloat16, device=dev)
    w_row[2, 2, :] = torch.tensor(2.0**-133, dtype=torch.bfloat16, device=dev)
    w_row_ref = w_row.clone()
    ptr1 = w_row.data_ptr()
    ew_r, is_row_r, loss_r, err_r = (
        torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
            w_row, ws, 4, 4 * 16, 15
        )
    )
    assert w_row.data_ptr() == ptr1 and is_row_r == 1 and loss_r == 0 and err_r == 0.0
    assert ew_r.shape == (4 * 16,)
    rec_r = v100_bf16._dequantize_weight(w_row.view(torch.float16), ew_r.view(4, 16))
    assert torch.equal(rec_r.view(torch.uint16), w_row_ref.view(torch.uint16))

    # 3. Intra-row subnormal (Qwen3.6-35B-A3B down_proj pattern): stays per-expert!
    w_sub = torch.randn(4, 16, 64, generator=g, device=dev, dtype=torch.bfloat16)
    tiny = torch.tensor(7.8e-38, dtype=torch.bfloat16, device=dev)
    assert float(tiny.item()) > 0.0
    w_sub[1, 3, 0] = torch.tensor(1.0, dtype=torch.bfloat16, device=dev)
    w_sub[1, 3, 1] = tiny
    ew_s, is_row_s, loss_s, err_s = (
        torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
            w_sub, ws, 4, 4 * 16, 15
        )
    )
    assert is_row_s == 0 and ew_s.shape == (4,)
    assert loss_s >= 1 and 0.0 < err_s < 1e-35

    # 4. Read-only NaN / +Inf / -Inf guard: raises and leaves storage untouched!
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        w_bad = torch.randn(4, 16, 32, generator=g, device=dev, dtype=torch.bfloat16)
        w_bad[3, 7, 19] = bad_val
        orig_bits = w_bad.view(torch.uint16).clone()
        with pytest.raises(RuntimeError, match="non-finite"):
            torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
                w_bad, ws, 4, 4 * 16, 15
            )
        assert torch.equal(w_bad.view(torch.uint16), orig_bits)


@pytest.mark.parametrize(
    "m,e_local,k,n_inter,topk,skew",
    [
        # Regime 1 (M=1, 2, 4)
        (1, 32, 256, 136, 4, False),
        (2, 32, 512, 256, 8, False),
        (4, 64, 768, 512, 8, False),
        # Regime 2 (M=5, 8, 16, 32) uniform + extreme skew (hits both FMA & HMMA-32)
        (5, 32, 512, 256, 4, False),
        (8, 32, 512, 256, 4, True),
        (16, 32, 768, 512, 8, False),
        (32, 32, 512, 256, 8, True),
        # Regime 3 (M=64, 128, 256, 512, 2048): big 128x128/256 + small 32x64/128
        # + total_pairs > 4096 multi-CTA hist/scan/scatter!
        (64, 16, 512, 256, 4, False),
        (128, 16, 512, 256, 4, True),
        (256, 16, 512, 256, 4, False),
        (512, 32, 512, 256, 4, False),
        (2048, 32, 256, 128, 4, False),
    ],
)
@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
def test_moe_decode_bf16_all_regimes_and_activations(
    m: int,
    e_local: int,
    k: int,
    n_inter: int,
    topk: int,
    skew: bool,
    activation: str,
) -> None:
    """All 3 regimes, skew (FMA+HMMA-32, big+small), multi-CTA, silu/gelu_tanh."""
    dev = torch.device("cuda")
    seed = (
        2000
        + m * 7
        + e_local * 3
        + k
        + n_inter
        + (1 if activation == "gelu_tanh" else 0)
    )
    g = torch.Generator(device=dev).manual_seed(seed)

    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(n_inter)
    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)

    if skew:
        # Route >80% pairs onto expert 0 (HMMA/big) and a few to experts 1..3.
        topk_ids = torch.zeros((m, topk), dtype=torch.int32, device=dev)
        for s in range(topk):
            topk_ids[:, s] = s % min(2, e_local)
        if m >= 4 and e_local >= 4:
            topk_ids[0, 0] = 2
            topk_ids[1, 0] = 3
    else:
        logits = torch.randn(m, e_local, generator=g, device=dev, dtype=torch.float32)
        topk_ids = torch.topk(logits, topk, dim=-1).indices.to(torch.int32)
    topk_weights = torch.softmax(
        torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
    )

    out = v100_ops.moe_decode_bf16(
        x, w1, w2, topk_weights, topk_ids, activation=activation, **ew_kw
    )
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    # Check full FP32 ref (sample rows when M >= 512 to keep test fast).
    rows = list(range(m)) if m <= 256 else [0, 1, 17, 127, 255, 511, m - 1]
    ref = _ref_moe_fp32(
        x[rows],
        w1_ref,
        w2_ref,
        topk_weights[rows],
        topk_ids[rows],
        activation=activation,
    )
    assert _cos_sim(out[rows], ref) > 0.999
    assert _rel_l2(out[rows], ref) < 3e-2


@pytest.mark.parametrize("m", [1, 16, 128])
@pytest.mark.parametrize(
    "w1_per_row,w2_per_row",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_moe_decode_bf16_scale_modes_and_ep_remote(
    m: int, w1_per_row: bool, w2_per_row: bool
) -> None:
    """All 4 (ew1, ew2) combinations + EP remote (-1) & all-remote tokens -> exact 0."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(
        3000 + m * 11 + int(w1_per_row) * 2 + int(w2_per_row)
    )
    e_global, e_local, k, n_inter, topk = 64, 32, 512, 256, 4

    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(n_inter)
    if w1_per_row:
        # Trigger per-row upgrade cleanly with a single outlier row.
        w1_ref[0, 0] *= 1e14
        w1_ref[0, 1] *= 1e-2
    if w2_per_row:
        w2_ref[0, 0] *= 1e14
        w2_ref[0, 1] *= 1e-2

    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)
    assert ("ew1_rows" in ew_kw) == w1_per_row
    assert ("ew2_rows" in ew_kw) == w2_per_row

    # EP map: experts [0..31] local (mapped to 0..31), [32..63] remote (-1).
    emap = torch.full((e_global,), -1, dtype=torch.int32, device=dev)
    emap[:e_local] = torch.arange(e_local, dtype=torch.int32, device=dev)

    # Exercise expert 0 explicitly alongside random experts.
    topk_ids = torch.randint(
        1, e_global, (m, topk), generator=g, device=dev, dtype=torch.int32
    )
    # Token 0 (if m > 1): force ALL-REMOTE experts -> output MUST be exact 0.0!
    if m > 1:
        topk_ids[0, :] = e_local + 5
        topk_ids[1, 0] = 0  # Ensure expert 0 (with per-row outlier) is exercised too!
    else:
        # For M=1 test both all-remote and mixed local/remote.
        topk_ids[0, :] = torch.tensor(
            [0, e_local + 1, 2, e_local + 7], dtype=torch.int32, device=dev
        )

    topk_weights = torch.softmax(
        torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
    )

    out = v100_ops.moe_decode_bf16(
        x, w1, w2, topk_weights, topk_ids, expert_map=emap, activation="silu", **ew_kw
    )
    assert torch.isfinite(out).all()
    if m > 1:
        assert torch.equal(out[0], torch.zeros_like(out[0]))

    ref = _ref_moe_fp32(x, w1_ref, w2_ref, topk_weights, topk_ids, expert_map=emap)
    # Compare row-wise when per-row outlier makes a single coordinate 1e14 larger.
    if w1_per_row or w2_per_row:
        for r in range(m):
            if float(ref[r].abs().max()) == 0.0:
                assert float(out[r].float().abs().max()) == 0.0
            else:
                assert _cos_sim(out[r], ref[r]) > 0.998
    else:
        assert _cos_sim(out, ref) > 0.999
        assert _rel_l2(out, ref) < 3e-2

    # All-remote entire batch (total_local_pairs == 0) -> exact 0.0 everywhere!
    all_remote_ids = torch.full((m, topk), e_local + 3, dtype=torch.int32, device=dev)
    out_zero = v100_ops.moe_decode_bf16(
        x, w1, w2, topk_weights, all_remote_ids, expert_map=emap, **ew_kw
    )
    assert torch.equal(out_zero, torch.zeros_like(out_zero))


@pytest.mark.parametrize("m", [1, 16, 128])
def test_moe_decode_bf16_adversarial_scales_zero_rows_and_large_n(m: int) -> None:
    """Adversarial scales (1e25 * 1e-25, w2=1e20), zero rows, unaligned dims, N>4096."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(4000 + m)
    e_local, k, n_inter, topk = 32, 768, 136, 4

    # 1. Extreme scales: x ~ 1e25, w1 ~ 1e-25 (product O(1)), w2 ~ 1e20 (out ~ 1e20).
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 1e25
    if m > 1:
        x[0].zero_()  # Zero row in x
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) * (1e-25 / math.sqrt(k))
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) * (1e20 / math.sqrt(n_inter))
    w1_ref[1].zero_()  # Zero expert
    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)

    topk_ids = torch.randint(
        0, e_local, (m, topk), generator=g, device=dev, dtype=torch.int32
    )
    topk_weights = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device=dev)

    out = v100_ops.moe_decode_bf16(
        x, w1, w2, topk_weights, topk_ids, activation="silu", **ew_kw
    )
    assert torch.isfinite(out).all()
    if m > 1:
        assert torch.equal(out[0], torch.zeros_like(out[0]))
    ref = _ref_moe_fp32(x, w1_ref, w2_ref, topk_weights, topk_ids, activation="silu")
    assert _cos_sim(out, ref) > 0.998
    assert _rel_l2(out, ref) < 3e-2

    # 2. Large N > 4096 (exercises Stage 1.5 2-pass in-place inter quantization).
    if m in (16, 128):
        n_big = 4608
        k_s = 128
        e_s = 4
        x_b = torch.randn(m, k_s, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
        w1_b_ref = torch.randn(
            e_s, 2 * n_big, k_s, generator=g, device=dev, dtype=torch.bfloat16
        ) / math.sqrt(k_s)
        w2_b_ref = torch.randn(
            e_s, k_s, n_big, generator=g, device=dev, dtype=torch.bfloat16
        ) / math.sqrt(n_big)
        w1_b, w2_b, ew_b_kw = _pack_moe_pair(w1_b_ref, w2_b_ref)
        ids_b = torch.randint(
            0, e_s, (m, 2), generator=g, device=dev, dtype=torch.int32
        )
        tw_b = torch.full((m, 2), 0.5, dtype=torch.float32, device=dev)
        out_b = v100_ops.moe_decode_bf16(x_b, w1_b, w2_b, tw_b, ids_b, **ew_b_kw)
        ref_b = _ref_moe_fp32(x_b[:8], w1_b_ref, w2_b_ref, tw_b[:8], ids_b[:8])
        assert torch.isfinite(out_b).all()
        assert _cos_sim(out_b[:8], ref_b) > 0.999
        assert _rel_l2(out_b[:8], ref_b) < 3e-2


@pytest.mark.parametrize("m", [1, 4, 16, 128])
def test_moe_decode_bf16_workspace13_aliases_output(m: int) -> None:
    """workspace13 aliasing output (vLLM TritonExperts pattern) must be race-free."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(5000 + m)
    e_local, k, n_inter, topk = 32, 512, 256, 4
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(n_inter)
    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)
    topk_ids = torch.randint(
        0, e_local, (m, topk), generator=g, device=dev, dtype=torch.int32
    )
    topk_weights = torch.softmax(
        torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
    )

    # Emulate FusedMoEModularKernel._allocate_buffers: output aliases workspace13!
    common = torch.empty(m * topk * max(n_inter, k), dtype=torch.bfloat16, device=dev)
    ws13 = common[: m * topk * max(n_inter, k)].view(m, topk, max(n_inter, k))
    ws2 = torch.empty(m, topk, max(2 * n_inter, k), dtype=torch.bfloat16, device=dev)
    out_alias = common[: m * k].view(m, k)
    assert out_alias.untyped_storage().data_ptr() == ws13.untyped_storage().data_ptr()

    out_ref = v100_ops.moe_decode_bf16(x, w1, w2, topk_weights, topk_ids, **ew_kw)
    out_got = v100_ops.moe_decode_bf16(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        out=out_alias,
        inter=ws13,
        cache3=ws2,
        **ew_kw,
    )
    assert out_got.data_ptr() == out_alias.data_ptr()
    assert torch.equal(out_got.view(torch.uint16), out_ref.view(torch.uint16))


@pytest.mark.parametrize("m", [1, 16, 128])
def test_moe_decode_bf16_cuda_graph_and_dual_stream_serial_capture(m: int) -> None:
    """CUDA Graph capture + replay across all 3 regimes (dual-stream serial)."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(6000 + m)
    e_local, k, n_inter, topk = 32, 512, 256, 4
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(n_inter)
    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)
    topk_ids = torch.randint(
        0, e_local, (m, topk), generator=g, device=dev, dtype=torch.int32
    )
    topk_weights = torch.softmax(
        torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
    )

    # Pre-reserve workspaces & prewarm carveouts outside capture.
    v100_ops.reserve_moe_bf16_workspace(
        dev, max_m=max(m, 128), k=k, topk=topk, e_local=e_local
    )
    inter = torch.empty(m * topk, n_inter, dtype=torch.bfloat16, device=dev)
    cache3 = torch.empty(m * topk, k, dtype=torch.bfloat16, device=dev)
    out_eager = torch.empty(m, k, dtype=torch.bfloat16, device=dev)
    v100_ops.moe_decode_bf16(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        out=out_eager,
        inter=inter,
        cache3=cache3,
        **ew_kw,
    )
    torch.cuda.synchronize()

    # Dual-stream serial CUDA graph capture (e.g. profile stream -> capture stream).
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    out_g1 = torch.empty_like(out_eager)
    out_g2 = torch.empty_like(out_eager)

    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s1), torch.cuda.graph(g1, stream=s1):
        v100_ops.moe_decode_bf16(
            x,
            w1,
            w2,
            topk_weights,
            topk_ids,
            out=out_g1,
            inter=inter,
            cache3=cache3,
            **ew_kw,
        )
    s1.synchronize()

    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s2), torch.cuda.graph(g2, stream=s2):
        v100_ops.moe_decode_bf16(
            x,
            w1,
            w2,
            topk_weights,
            topk_ids,
            out=out_g2,
            inter=inter,
            cache3=cache3,
            **ew_kw,
        )
    s2.synchronize()

    g1.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g1.view(torch.uint16), out_eager.view(torch.uint16))

    g2.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g2.view(torch.uint16), out_eager.view(torch.uint16))


def test_moe_decode_bf16_opcheck_and_gate_linear_gpu(monkeypatch) -> None:
    """torch.library.opcheck on moe_decode_bf16_packed + GateLinear GPU parity."""
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod

    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(7001)
    m, e_local, k, n_inter, topk = 16, 16, 128, 64, 4
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16)
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    )
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    )
    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)
    topk_ids = torch.randint(
        0, e_local, (m, topk), generator=g, device=dev, dtype=torch.int32
    )
    topk_weights = torch.softmax(
        torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
    )
    inter = torch.empty(m * topk, n_inter, dtype=torch.bfloat16, device=dev)
    cache3 = torch.empty(m * topk, k, dtype=torch.bfloat16, device=dev)
    scratch, x16_ws, ex_ws, ei_ws = v100_ops.reserve_moe_bf16_workspace(
        dev, max_m=m, k=k, topk=topk, e_local=e_local
    )
    out = torch.empty(m, k, dtype=torch.bfloat16, device=dev)

    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.moe_decode_bf16_packed,
        (
            x,
            w1,
            w2,
            ew_kw.get("ew1_exp"),
            ew_kw.get("ew1_rows"),
            ew_kw.get("ew2_exp"),
            ew_kw.get("ew2_rows"),
            topk_weights,
            topk_ids,
            None,
            inter,
            cache3,
            scratch,
            x16_ws,
            ex_ws,
            ei_ws,
            out,
            0,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )

    # GateLinear GPU E2E with VoltaBF16LinearMethod (0 patches in gate_linear.py).
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    for od in (torch.float32, torch.bfloat16, None):
        gate = GateLinear(
            input_size=256,
            output_size=64,
            bias=False,
            out_dtype=od,
            params_dtype=torch.bfloat16,
            return_bias=False,
        ).to(dev)
        gate.weight.data.copy_(
            torch.randn(64, 256, generator=g, device=dev, dtype=torch.bfloat16)
        )
        w_orig = gate.weight.data.clone()
        gate.quant_method.process_weights_after_loading(gate)
        assert not hasattr(gate, "weight") and hasattr(gate, "weight_packed")
        assert gate.is_unquantized is False and gate.allow_cublas_router_gemm is False
        xg = torch.randn(16, 256, generator=g, device=dev, dtype=torch.bfloat16)
        yg = gate(xg)
        expected_dtype = torch.float32 if od == torch.float32 else torch.bfloat16
        assert yg.dtype == expected_dtype
        ref_g = xg.float() @ w_orig.float().t()
        assert _cos_sim(yg, ref_g) > 0.9999
        assert _rel_l2(yg, ref_g) < 1e-2


def test_moe_decode_fp16_unchanged_regression() -> None:
    """Existing FP16 moe_decode_fp16 remains bit-clean across Regimes 1, 2, 3."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(8001)
    for m in (1, 16, 128):
        e_local, k, n_inter, topk = 32, 256, 128, 4
        x = torch.randn(m, k, generator=g, device=dev, dtype=torch.float16) * 0.25
        w1 = torch.randn(
            e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.float16
        ) / math.sqrt(k)
        w2 = torch.randn(
            e_local, k, n_inter, generator=g, device=dev, dtype=torch.float16
        ) / math.sqrt(n_inter)
        topk_ids = torch.randint(
            0, e_local, (m, topk), generator=g, device=dev, dtype=torch.int32
        )
        topk_weights = torch.softmax(
            torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
        )
        out = v100_ops.moe_decode(x, w1, w2, topk_weights, topk_ids)
        ref = _ref_moe_fp32(x, w1, w2, topk_weights, topk_ids)
        assert out.dtype == torch.float16
        assert _cos_sim(out, ref) > 0.9995
        assert _rel_l2(out, ref) < 1e-2


def test_moe_decode_bf16_chunked_workspace13_aliases_output(monkeypatch) -> None:
    """Chunked moe_decode_bf16 must not let chunk i+1 clobber chunk i via ws13."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(8101)
    monkeypatch.setattr(v100_ops, "MOE_MAX_M", 16)
    # 35 tokens -> chunks [0:16] (R2), [16:32] (R2), [32:35] (R1).
    m, e_local, k, n_inter, topk = 35, 32, 256, 128, 4
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(n_inter)
    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)
    topk_ids = torch.randint(
        0, e_local, (m, topk), generator=g, device=dev, dtype=torch.int32
    )
    topk_weights = torch.softmax(
        torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
    )

    common = torch.empty(m * topk * max(n_inter, k), dtype=torch.bfloat16, device=dev)
    ws13 = common.view(m, topk, max(n_inter, k))
    ws2 = torch.empty(m, topk, max(2 * n_inter, k), dtype=torch.bfloat16, device=dev)
    out_alias = common[: m * k].view(m, k)
    assert out_alias.untyped_storage().data_ptr() == ws13.untyped_storage().data_ptr()

    out_ref = v100_ops.moe_decode_bf16(x, w1, w2, topk_weights, topk_ids, **ew_kw)
    out_got = v100_ops.moe_decode_bf16(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        out=out_alias,
        inter=ws13,
        cache3=ws2,
        **ew_kw,
    )
    assert out_got.data_ptr() == out_alias.data_ptr()
    assert torch.equal(out_got.view(torch.uint16), out_ref.view(torch.uint16))
    ref = _ref_moe_fp32(x, w1_ref, w2_ref, topk_weights, topk_ids)
    for sl in (slice(0, 16), slice(16, 32), slice(32, 35)):
        assert _cos_sim(out_got[sl], ref[sl]) > 0.999
        assert _rel_l2(out_got[sl], ref[sl]) < 3e-2


def test_layerwise_weight_hot_reload_moe() -> None:
    """Layerwise reload updates MoE weight_packed + weight_exp (4x + mode flips)."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.v1.worker.workspace import init_workspace_manager

    dev = torch.device("cuda")
    init_workspace_manager(dev)
    g = torch.Generator(device=dev).manual_seed(8201)
    e_local, k, n_inter, topk, m = 8, 128, 64, 2, 16

    moe_cfg = FusedMoEConfig(
        num_experts=e_local,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n_inter,
        num_local_experts=e_local,
        num_logical_experts=e_local,
        activation=MoEActivation.SILU,
        device=dev,
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig(
            tp_size=1,
            pcp_size=1,
            dp_size=1,
            ep_size=1,
            tp_rank=0,
            pcp_rank=0,
            dp_rank=0,
            ep_rank=0,
            sp_size=1,
            use_ep=False,
            all2all_backend="naive",
            enable_eplb=False,
        ),
        in_dtype=torch.bfloat16,
    )
    method = v100_bf16.VoltaBF16FusedMoEMethod(moe_cfg)
    with torch.device(dev):
        layer = torch.nn.Module()
        layer.quant_method = method
        layer.activation = MoEActivation.SILU
        layer.apply_router_weight_on_input = False
        layer.global_num_experts = e_local
        layer.expert_map = None
        layer.top_k = topk
        method.create_weights(
            layer,
            num_experts=e_local,
            hidden_size=k,
            intermediate_size_per_partition=n_inter,
            params_dtype=torch.bfloat16,
            weight_loader=default_weight_loader,
        )
        model = torch.nn.Module()
        model.moe = layer
        record_metadata_for_reloading(model)

    w13_0 = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    w2_0 = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(n_inter)
    layer.w13_weight.weight_loader(layer.w13_weight, w13_0)
    layer.w2_weight.weight_loader(layer.w2_weight, w2_0)
    method.process_weights_after_loading(layer)

    p13_ptr = layer.w13_weight_packed.data_ptr()
    e13_ptr = layer.w13_weight_exp.data_ptr()
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    topk_ids = torch.randint(
        0, e_local, (m, topk), generator=g, device=dev, dtype=torch.int32
    )
    topk_weights = torch.softmax(
        torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
    )

    def _reload_and_check(w13_new: torch.Tensor, w2_new: torch.Tensor) -> None:
        initialize_layerwise_reload(model)
        layer.w13_weight.weight_loader(layer.w13_weight, w13_new)
        layer.w2_weight.weight_loader(layer.w2_weight, w2_new)
        finalize_layerwise_reload(model, None)
        _, dq13, dq2 = next(method.dequantize_weight(layer))
        assert torch.equal(dq13.view(torch.uint16), w13_new.view(torch.uint16))
        assert torch.equal(dq2.view(torch.uint16), w2_new.view(torch.uint16))
        out = method.apply(layer, x, topk_weights, topk_ids, None, None)
        ref = _ref_moe_fp32(x, w13_new, w2_new, topk_weights, topk_ids)
        assert _cos_sim(out, ref) > 0.999
        assert _rel_l2(out, ref) < 3e-2

    # 1. Scale 4x (same per-expert mode: preserves packed + exp storage pointers).
    _reload_and_check(w13_0 * 4.0, w2_0 * 4.0)
    assert layer.w13_weight_packed.data_ptr() == p13_ptr
    assert layer.w13_weight_exp.data_ptr() == e13_ptr

    # 2. Coarse -> Fine transition (per-row outlier in expert 0), then Fine -> Coarse.
    w13_row = w13_0.clone()
    w13_row[0, 0] *= 1e14
    w13_row[0, 1] *= 1e-2
    initialize_layerwise_reload(model)
    layer.w13_weight.weight_loader(layer.w13_weight, w13_row)
    layer.w2_weight.weight_loader(layer.w2_weight, w2_0 * 2.0)
    finalize_layerwise_reload(model, None)
    _, dq13_r, dq2_r = next(method.dequantize_weight(layer))
    assert torch.equal(dq13_r.view(torch.uint16), w13_row.view(torch.uint16))
    assert torch.equal(dq2_r.view(torch.uint16), (w2_0 * 2.0).view(torch.uint16))
    fine_e13_ptr = layer.w13_weight_exp.data_ptr()

    # 3. Fine -> Coarse transition preserves fine exp buffer address + exact output.
    _reload_and_check(w13_0 * 2.0, w2_0 * 2.0)
    assert layer.w13_weight_exp.data_ptr() == fine_e13_ptr


@pytest.mark.parametrize("n_inter", [64, 128, 136, 256, 512, 768, 1024, 1536])
@pytest.mark.parametrize("ep_odd_active", [False, True])
def test_moe_decode_bf16_subwarp_stage15_all_widths_and_odd_ep(
    n_inter: int, ep_odd_active: bool
) -> None:
    """Exercise all Stage 1.5 subwarp/warp width tiers + odd active_rows under EP."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(9100 + n_inter + int(ep_odd_active))
    e_global, e_local, k, m, topk = 16, 8, 256, 96, 4
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(n_inter)
    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)

    emap = None
    if ep_odd_active:
        emap = torch.full((e_global,), -1, dtype=torch.int32, device=dev)
        emap[:e_local] = torch.arange(e_local, dtype=torch.int32, device=dev)
        # Force an odd number of active local pairs (e.g. 151) to stress half-warp mask.
        topk_ids = torch.full((m, topk), e_local + 1, dtype=torch.int32, device=dev)
        flat = topk_ids.view(-1)
        flat[:151] = torch.arange(151, dtype=torch.int32, device=dev) % e_local
    else:
        topk_ids = torch.randint(
            0, e_local, (m, topk), generator=g, device=dev, dtype=torch.int32
        )
    topk_weights = torch.softmax(
        torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
    )

    out = v100_ops.moe_decode_bf16(
        x, w1, w2, topk_weights, topk_ids, expert_map=emap, **ew_kw
    )
    assert torch.isfinite(out).all()
    rows = [0, 1, 17, 37, 38, 63, 95]
    ref = _ref_moe_fp32(
        x[rows], w1_ref, w2_ref, topk_weights[rows], topk_ids[rows], expert_map=emap
    )
    assert _cos_sim(out[rows], ref) > 0.999
    assert _rel_l2(out[rows], ref) < 3e-2


@pytest.mark.parametrize(
    "scale_case,seed_off",
    [
        ("per_expert_fast", 0),
        ("per_row_fast", 1),
        ("extreme_fallback", 2),
        ("zero_and_tiny_tw", 3),
    ],
)
@pytest.mark.parametrize("k", [256, 3072])
def test_moe_decode_bf16_big_tile_fast_and_fallback_epilogues(
    scale_case: str, seed_off: int, k: int
) -> None:
    """Exercise big-tile fast_mode (2/1/0) and 1-pass x quant (K<=2048 & K<=4096)."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(9500 + seed_off * 17 + k)
    e_local, n_inter, m, topk = 4, 128, 160, 4

    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(n_inter)

    topk_ids = torch.randint(
        0, e_local, (m, topk), generator=g, device=dev, dtype=torch.int32
    )
    topk_weights = torch.softmax(
        torch.randn(m, topk, generator=g, device=dev, dtype=torch.float32), dim=-1
    )

    if scale_case == "per_row_fast":
        # Moderate per-row range -> per-row packing with |ew| <= 60 (fast_mode == 1).
        w1_ref[0, 0] *= 1e9
        w1_ref[0, 1] *= 1e-2
        w2_ref[0, 0] *= 1e9
        w2_ref[0, 1] *= 1e-2
    elif scale_case == "extreme_fallback":
        # Extreme exponents (|e| > 60) -> forces fast_mode == 0 fallback cleanly.
        x = x * 1e25
        w1_ref = w1_ref * 1e-25
        w2_ref = w2_ref * 1e22
    elif scale_case == "zero_and_tiny_tw":
        # Zero topk_weights + subnormal-inducing tiny topk_weights (1e-35).
        topk_weights[0, :] = 0.0
        topk_weights[1, :] = 1e-35

    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)
    if scale_case == "per_row_fast":
        assert "ew1_rows" in ew_kw and "ew2_rows" in ew_kw

    out = v100_ops.moe_decode_bf16(x, w1, w2, topk_weights, topk_ids, **ew_kw)
    assert torch.isfinite(out).all()
    if scale_case == "zero_and_tiny_tw":
        assert torch.equal(out[0], torch.zeros_like(out[0]))
    rows = [0, 1, 2, 15, 64, 127, 159]
    ref = _ref_moe_fp32(x[rows], w1_ref, w2_ref, topk_weights[rows], topk_ids[rows])
    for idx in range(len(rows)):
        if float(ref[idx].abs().max()) == 0.0:
            assert float(out[rows[idx]].float().abs().max()) < 1e-30
        else:
            assert _cos_sim(out[rows[idx]], ref[idx]) > 0.998


def _make_exact_tw_inputs(
    dev: torch.device,
    *,
    m: int,
    e_local: int,
    k: int,
    n_inter: int,
    topk: int,
    ew2_val: int,
    tw_row0: float,
    per_row_w2: bool = False,
    force_mode0_sibling: bool = False,
    x_row0_scale: float = 1.0,
):
    """Build deterministic constant-dot inputs with exact target (exp, tw) on row 0."""
    # w1_fp16 = 1.0, ew1 = -7 -> g = u = K * 1.0 * 2^-7 = 1.0 when K=128, x=1.0
    # -> inter = silu(1.0) * 1.0 = 0.73046875 (bf16), ei = -15 in R2/R3.
    # w2_fp16 = 1.0, ew2 = ew2_val -> exact dot * 2^ew2 = (N * inter) * 2^ew2_val.
    x = torch.ones((m, k), dtype=torch.bfloat16, device=dev)
    x[0].fill_(x_row0_scale)
    w1 = torch.ones((e_local, 2 * n_inter, k), dtype=torch.float16, device=dev)
    w2 = torch.ones((e_local, k, n_inter), dtype=torch.float16, device=dev)
    ew1_exp = torch.full((e_local,), -7, dtype=torch.int16, device=dev)
    if per_row_w2:
        ew_kw = {
            "ew1_exp": ew1_exp,
            "ew2_rows": torch.full(
                (e_local, k), ew2_val, dtype=torch.int16, device=dev
            ),
        }
    else:
        ew_kw = {
            "ew1_exp": ew1_exp,
            "ew2_exp": torch.full((e_local,), ew2_val, dtype=torch.int16, device=dev),
        }
    topk_ids = torch.zeros((m, topk), dtype=torch.int32, device=dev)
    topk_weights = torch.full((m, topk), 0.5, dtype=torch.float32, device=dev)
    topk_weights[0, :] = 0.0
    topk_weights[0, 0] = tw_row0
    if force_mode0_sibling and m >= 2:
        # Force warp_bad=1 via an unrelated sibling row (never affects row 0 math!).
        topk_weights[m - 1, 0] = 2.0**-125
        x[m - 1].fill_(2.0**-30)
    return x, w1, w2, topk_weights, topk_ids, ew_kw


@pytest.mark.parametrize(
    "case_name,tw_val,ew2_val",
    [
        ("tw_zero_overflow_exp", 0.0, 130),
        ("tw_1e35_high_exp", 1e-35, 125),
        ("tw_1e35_subnorm_tws", 1e-35, -5),
        ("tw_2m115_high_exp", 2.0**-115, 125),
        ("tw_2m115_subnorm_tws", 2.0**-115, -5),
        ("tw_2p120_exp_m180", 2.0**120, -165),
    ],
)
def test_moe_decode_bf16_batch_invariance_and_exact_tw_scaling(
    case_name: str, tw_val: float, ew2_val: int
) -> None:
    """P1-1: R1, R2 (FMA+small), R3 (fast_mode 2/1/0) must agree on exact tw scaling."""
    dev = torch.device("cuda")
    k, n_inter, topk = 128, 64, 1
    inter_bf16 = float(
        (F.silu(torch.tensor(1.0)) * 1.0).to(torch.bfloat16).item()
    )
    # Exact FP64 -> BF16 product (avoids intermediate FP32 over/underflow).
    exact_val = (
        0.0
        if tw_val == 0.0
        else math.ldexp(float(n_inter) * inter_bf16 * tw_val, ew2_val)
    )
    expected_bf16 = torch.tensor(exact_val, dtype=torch.bfloat16, device=dev)

    # 1. Regime 1 (M=1, E=32)
    r1_args = _make_exact_tw_inputs(
        dev, m=1, e_local=32, k=k, n_inter=n_inter, topk=topk,
        ew2_val=ew2_val, tw_row0=tw_val,
    )
    out_r1 = v100_ops.moe_decode_bf16(*r1_args[:5], **r1_args[5])

    # 2. Regime 2 cold FMA (M=8, E=32; expert 0 has tc=1 <= 4)
    r2_fma_args = _make_exact_tw_inputs(
        dev, m=8, e_local=32, k=k, n_inter=n_inter, topk=topk,
        ew2_val=ew2_val, tw_row0=tw_val,
    )
    r2_fma_args[4][1:, 0] = 1
    out_r2_fma = v100_ops.moe_decode_bf16(*r2_fma_args[:5], **r2_fma_args[5])

    # 3. Regime 2 hot HMMA small-tile (M=16, E=32; all 16 on expert 0 -> tc=16 > 4)
    r2_sm_args = _make_exact_tw_inputs(
        dev, m=16, e_local=32, k=k, n_inter=n_inter, topk=topk,
        ew2_val=ew2_val, tw_row0=tw_val,
    )
    out_r2_sm = v100_ops.moe_decode_bf16(*r2_sm_args[:5], **r2_sm_args[5])

    # 4. Regime 3 big-tile per-expert (fast_mode=2 when eligible) vs forced fast_mode=0
    r3_m2_args = _make_exact_tw_inputs(
        dev, m=128, e_local=4, k=k, n_inter=n_inter, topk=topk,
        ew2_val=ew2_val, tw_row0=tw_val, per_row_w2=False, force_mode0_sibling=False,
    )
    out_r3_m2 = v100_ops.moe_decode_bf16(*r3_m2_args[:5], **r3_m2_args[5])

    r3_m0_args = _make_exact_tw_inputs(
        dev, m=128, e_local=4, k=k, n_inter=n_inter, topk=topk,
        ew2_val=ew2_val, tw_row0=tw_val, per_row_w2=False, force_mode0_sibling=True,
    )
    out_r3_m0 = v100_ops.moe_decode_bf16(*r3_m0_args[:5], **r3_m0_args[5])

    # 5. Regime 3 big-tile per-row (fast_mode=1 when eligible, else fast_mode=0)
    r3_pr_args = _make_exact_tw_inputs(
        dev, m=128, e_local=4, k=k, n_inter=n_inter, topk=topk,
        ew2_val=ew2_val, tw_row0=tw_val, per_row_w2=True, force_mode0_sibling=False,
    )
    out_r3_pr = v100_ops.moe_decode_bf16(*r3_pr_args[:5], **r3_pr_args[5])

    r3_pr0_args = _make_exact_tw_inputs(
        dev, m=128, e_local=4, k=k, n_inter=n_inter, topk=topk,
        ew2_val=ew2_val, tw_row0=tw_val, per_row_w2=True, force_mode0_sibling=True,
    )
    out_r3_pr0 = v100_ops.moe_decode_bf16(*r3_pr0_args[:5], **r3_pr0_args[5])

    outputs = {
        "r1": out_r1[0],
        "r2_fma": out_r2_fma[0],
        "r2_small": out_r2_sm[0],
        "r3_m2": out_r3_m2[0],
        "r3_m0": out_r3_m0[0],
        "r3_pr": out_r3_pr[0],
        "r3_pr0": out_r3_pr0[0],
    }
    for name, row in outputs.items():
        assert torch.isfinite(row).all(), f"{case_name}/{name} non-finite: {row[:4]}"
        if exact_val == 0.0:
            assert torch.equal(row, torch.zeros_like(row)), (
                f"{case_name}/{name} expected 0.0, got {row[:4]}"
            )
        else:
            rel = float((row.double() - exact_val).abs().max() / abs(exact_val))
            assert rel < 2e-2, (
                f"{case_name}/{name} got {float(row[0])}, "
                f"expected {float(expected_bf16)}"
            )

    # Strict bitwise batch invariance across R2/R3 and fast_mode 2/1/0!
    ref_bits = out_r3_m2[0].view(torch.uint16)
    for name in ("r2_fma", "r2_small", "r3_m0", "r3_pr", "r3_pr0"):
        assert torch.equal(outputs[name].view(torch.uint16), ref_bits), (
            f"{case_name} batch-invariance mismatch: {name}="
            f"{outputs[name][0].item()} vs r3_m2={out_r3_m2[0, 0].item()}"
        )

    # Also verify per-row fast_mode=1 tw==0.0 alignment with extreme ei_v (< -60).
    if case_name == "tw_zero_overflow_exp":
        pr_zero_args = _make_exact_tw_inputs(
            dev, m=128, e_local=4, k=k, n_inter=n_inter, topk=topk,
            ew2_val=0, tw_row0=0.0, per_row_w2=True, x_row0_scale=2.0**-30,
        )
        out_pr_zero = v100_ops.moe_decode_bf16(*pr_zero_args[:5], **pr_zero_args[5])
        assert torch.equal(out_pr_zero[0], torch.zeros_like(out_pr_zero[0]))
        assert torch.isfinite(out_pr_zero).all()


@pytest.mark.parametrize("use_ep", [False, True])
@pytest.mark.parametrize("m,e_local", [(1, 32), (8, 32), (16, 32), (128, 4)])
def test_moe_decode_bf16_sum_vec8_canonical_nan(
    use_ep: bool, m: int, e_local: int
) -> None:
    """P2-1: All BF16 NaNs (Inf-Inf and payload NaN) canonicalize to exact 0x7FC0."""
    dev = torch.device("cuda")
    k, n_inter, topk = 128, 64, 2
    emap = (
        torch.arange(e_local, dtype=torch.int32, device=dev) if use_ep else None
    )

    # 1. (+Inf) + (-Inf) directly inside moe_sum_vec8 (and R1 w2_sum) -> 0x7FC0.
    x = torch.ones((m, k), dtype=torch.bfloat16, device=dev)
    w1 = torch.ones((e_local, 2 * n_inter, k), dtype=torch.float16, device=dev)
    w2 = torch.ones((e_local, k, n_inter), dtype=torch.float16, device=dev)
    ew1_exp = torch.full((e_local,), -7, dtype=torch.int16, device=dev)
    ew2_exp = torch.full((e_local,), 150, dtype=torch.int16, device=dev)
    topk_ids = torch.zeros((m, topk), dtype=torch.int32, device=dev)
    if m == 8:
        # Keep expert 0 in cold-FMA bucket (tc = 2 <= 4) for row 0!
        topk_ids[1:, :] = 1
    topk_weights = torch.tensor(
        [[1.0, -1.0]] * m, dtype=torch.float32, device=dev
    )
    out_inf = v100_ops.moe_decode_bf16(
        x, w1, w2, topk_weights, topk_ids,
        expert_map=emap, ew1_exp=ew1_exp, ew2_exp=ew2_exp,
    )
    bits_inf = out_inf[0].view(torch.uint16)
    assert torch.equal(
        bits_inf, torch.full_like(bits_inf, 0x7FC0)
    ), f"Expected 0x7FC0 for Inf-Inf, got 0x{int(bits_inf[0].item()):04X}"

    # 2. Negative payload qNaN (0xFFC50000) in topk_weights -> 0x7FC0 everywhere.
    ew2_norm = torch.zeros((e_local,), dtype=torch.int16, device=dev)
    neg_qnan = (
        torch.tensor([0xFFC50000], dtype=torch.uint32).view(torch.float32).item()
    )
    tw_nan = torch.full((m, topk), 0.5, dtype=torch.float32, device=dev)
    tw_nan[0, 0] = neg_qnan
    tw_nan[0, 1] = 0.0
    out_nan = v100_ops.moe_decode_bf16(
        x, w1, w2, tw_nan, topk_ids,
        expert_map=emap, ew1_exp=ew1_exp, ew2_exp=ew2_norm,
    )
    bits_nan = out_nan[0].view(torch.uint16)
    assert torch.equal(
        bits_nan, torch.full_like(bits_nan, 0x7FC0)
    ), f"Expected 0x7FC0 for payload NaN, got 0x{int(bits_nan[0].item()):04X}"


@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize("mode", ["all_neg1", "mixed", "oob"])
def test_moe_decode_bf16_regime1_invalid_topk_ids_no_emap(m: int, mode: str) -> None:
    """Regime 1 without expert_map must safely skip invalid topk_ids (<0 or >=E).

    Piecewise CUDA Graph capture in vLLM V1 populates dummy topk_ids=-1 when
    TP>1 and EP=False (expert_map=None).
    """
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(9100 + m)
    e_local, k, n_inter, topk = 64, 256, 128, 8
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.25
    w1_ref = torch.randn(
        e_local, 2 * n_inter, k, generator=g, device=dev, dtype=torch.bfloat16
    ) * 0.05
    w2_ref = torch.randn(
        e_local, k, n_inter, generator=g, device=dev, dtype=torch.bfloat16
    ) * 0.05
    w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)
    tw = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device=dev)

    if mode == "all_neg1":
        tids = torch.full((m, topk), -1, dtype=torch.int32, device=dev)
    elif mode == "oob":
        tids = torch.full((m, topk), e_local + 5, dtype=torch.int32, device=dev)
    else:
        tids = torch.full((m, topk), -1, dtype=torch.int32, device=dev)
        tids[:, 0] = 3
        tids[:, 3] = 17

    out = v100_ops.moe_decode_bf16(
        x, w1, w2, tw, tids, expert_map=None, **ew_kw
    )
    torch.cuda.synchronize()
    assert out.shape == (m, k) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    if mode in ("all_neg1", "oob"):
        assert torch.equal(out, torch.zeros_like(out))
    else:
        emap = torch.arange(e_local, dtype=torch.int32, device=dev)
        out_ep = v100_ops.moe_decode_bf16(
            x, w1, w2, tw, tids, expert_map=emap, **ew_kw
        )
        assert torch.equal(out.view(torch.uint16), out_ep.view(torch.uint16))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,e_local", [(1, 32), (16, 32), (128, 16)])
@pytest.mark.parametrize("mode", ["all_invalid", "mixed_neg1_and_oob"])
def test_moe_decode_invalid_topk_ids_no_emap_all_regimes_poisoned_cache3(
    dtype: torch.dtype, m: int, e_local: int, mode: str
) -> None:
    """P0-1: R1/R2/R3 without expert_map must never read poisoned cache3 slots."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(
        9700 + m + e_local + (1 if dtype == torch.bfloat16 else 0)
    )
    k, n_inter, topk = 256, 128, 4
    x = torch.randn(m, k, generator=g, device=dev, dtype=dtype) * 0.25
    w1_ref = (
        torch.randn(e_local, 2 * n_inter, k, generator=g, device=dev, dtype=dtype)
        / math.sqrt(k)
    )
    w2_ref = (
        torch.randn(e_local, k, n_inter, generator=g, device=dev, dtype=dtype)
        / math.sqrt(n_inter)
    )
    tw = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device=dev)

    if mode == "all_invalid":
        tids = torch.full((m, topk), -1, dtype=torch.int32, device=dev)
        tids[:, 1::2] = e_local + 3
    else:
        tids = torch.full((m, topk), -1, dtype=torch.int32, device=dev)
        tids[:, 0] = torch.arange(m, dtype=torch.int32, device=dev) % e_local
        tids[::2, 2] = (
            torch.arange((m + 1) // 2, dtype=torch.int32, device=dev) + 3
        ) % e_local
        tids[:, 3] = e_local  # out-of-bounds >= E_local

    # Poison both inter and cache3 with NaNs to catch any unguarded slot read!
    inter_p = torch.full((m * topk, n_inter), float("nan"), dtype=dtype, device=dev)
    cache3_p = torch.full((m * topk, k), float("nan"), dtype=dtype, device=dev)
    emap = torch.arange(e_local, dtype=torch.int32, device=dev)

    if dtype == torch.bfloat16:
        w1, w2, ew_kw = _pack_moe_pair(w1_ref, w2_ref)
        out = v100_ops.moe_decode_bf16(
            x,
            w1,
            w2,
            tw,
            tids,
            inter=inter_p,
            cache3=cache3_p,
            expert_map=None,
            **ew_kw,
        )
        out_ep = v100_ops.moe_decode_bf16(
            x, w1, w2, tw, tids, expert_map=emap, **ew_kw
        )
    else:
        out = v100_ops.moe_decode(
            x,
            w1_ref,
            w2_ref,
            tw,
            tids,
            inter=inter_p,
            cache3=cache3_p,
            expert_map=None,
        )
        out_ep = v100_ops.moe_decode(
            x, w1_ref, w2_ref, tw, tids, expert_map=emap
        )

    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), (
        f"Poisoned cache3 leaked into output ({dtype}, M={m}, mode={mode})"
    )
    if mode == "all_invalid":
        assert torch.equal(out, torch.zeros_like(out))
    else:
        assert torch.equal(out.view(torch.uint16), out_ep.view(torch.uint16))
        ref = _ref_moe_fp32(x, w1_ref, w2_ref, tw, tids, expert_map=emap)
        assert _cos_sim(out, ref) > 0.999
        assert _rel_l2(out, ref) < 3e-2
