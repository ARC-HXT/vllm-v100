# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physical V100 CUDA tests for native bfloat16 ops and CoverageAuditor."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.attpatt_v100 import bf16 as v100_bf16
from vllm.attpatt_v100 import ops as v100_ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 0)
    or not v100_bf16.bf16_ops_available(),
    reason="Requires physical V100 (sm_70) with built BF16 _attpatt_v100_ops",
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = af.norm() * bf.norm()
    if float(denom) == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


class CoverageAuditor(TorchDispatchMode):
    """Records any BF16 aten::mm / aten::addmm fallback to slow cuBLAS."""

    def __init__(self) -> None:
        super().__init__()
        self.bf16_mm_calls: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        overload = getattr(func, "overloadpacket", func)
        if overload in (
            torch.ops.aten.mm,
            torch.ops.aten.addmm,
            torch.ops.aten.bmm,
            torch.ops.aten._scaled_mm,
        ):
            tensors = [a for a in args if isinstance(a, torch.Tensor)]
            if any(t.is_cuda and t.dtype == torch.bfloat16 for t in tensors):
                shapes = [tuple(t.shape) for t in tensors[:2]]
                while len(shapes) < 2:
                    shapes.append(())
                self.bf16_mm_calls.append((str(overload), shapes[0], shapes[1]))
        return func(*args, **kwargs)


def test_bf16_pack_weight_inplace_auto_and_subnormal() -> None:
    """In-place packing: 1.00x VRAM, 2^-133 subnormal roundtrip, intact fallback."""
    dev = torch.device("cuda")
    ws = torch.empty(1, dtype=torch.int32, device=dev)

    # 1. Normal matrix + smallest positive BF16 subnormal (2^-133) probe.
    g = torch.Generator(device=dev).manual_seed(11)
    w_orig = torch.randn(128, 256, generator=g, device=dev, dtype=torch.bfloat16)
    subnormal = torch.tensor(2.0**-133, dtype=torch.bfloat16, device=dev)
    assert int(subnormal.view(torch.uint16).item()) == 0x0001
    # Row 0 has all tiny subnormals so per-row scaling must preserve 2^-133 exactly;
    # first test pure subnormal tensor (per-tensor exact roundtrip).
    w_sub = torch.full((4, 64), float(subnormal), dtype=torch.bfloat16, device=dev)
    w_sub_ref = w_sub.clone()
    ptr_sub = w_sub.data_ptr()
    ew_sub, is_row_sub, loss_sub, err_sub = (
        torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(w_sub, ws, 1, 4, 15)
    )
    assert w_sub.data_ptr() == ptr_sub
    assert is_row_sub == 0
    assert loss_sub == 0
    assert err_sub == 0.0
    assert ew_sub.shape == (1,)
    idx_sub = torch.arange(4, dtype=torch.int32, device=dev)
    unpacked_sub = torch.ops._attpatt_v100_ops.bf16_unpack_fp16_embedding(
        w_sub.view(torch.float16), ew_sub, idx_sub, -1
    )
    assert torch.equal(unpacked_sub.view(torch.uint16), w_sub_ref.view(torch.uint16))

    # 2. Standard random weights: per-tensor lossless, 1.00x VRAM, bit-exact.
    w_buf = w_orig.clone()
    ptr_orig = w_buf.data_ptr()
    ew, is_row, loss, err = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_buf, ws, 1, 128, 15
    )
    assert w_buf.data_ptr() == ptr_orig
    assert is_row == 0
    assert loss == 0
    assert err == 0.0
    idx = torch.arange(128, dtype=torch.int64, device=dev)
    unpacked = torch.ops._attpatt_v100_ops.bf16_unpack_fp16_embedding(
        w_buf.view(torch.float16), ew, idx, -1
    )
    assert torch.equal(unpacked.view(torch.uint16), w_orig.view(torch.uint16))

    # 3. Span > 2^32 across rows: read-only precheck preserves original BF16 bytes
    #    before falling back to per-row packing with loss_count == 0!
    w_wide = torch.zeros(16, 64, dtype=torch.bfloat16, device=dev)
    w_wide[0, :] = torch.tensor(1e20, dtype=torch.bfloat16, device=dev)
    w_wide[1, :] = torch.tensor(1.0, dtype=torch.bfloat16, device=dev)
    w_wide[2, :] = subnormal
    w_wide[3:, :] = torch.randn(13, 64, generator=g, device=dev, dtype=torch.bfloat16)
    w_wide_ref = w_wide.clone()
    ptr_wide = w_wide.data_ptr()
    ew_r, is_row_r, loss_r, err_r = (
        torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(w_wide, ws, 1, 16, 15)
    )
    assert w_wide.data_ptr() == ptr_wide
    assert is_row_r == 1
    assert loss_r == 0
    assert err_r == 0.0
    assert ew_r.shape == (16,)
    idx_w = torch.arange(16, dtype=torch.int32, device=dev)
    unpacked_w = torch.ops._attpatt_v100_ops.bf16_unpack_fp16_embedding(
        w_wide.view(torch.float16), ew_r, idx_w, -1
    )
    assert torch.equal(unpacked_w.view(torch.uint16), w_wide_ref.view(torch.uint16))


def test_bf16_unpack_fp16_embedding_padding_and_graph() -> None:
    """Embedding unpack: int32/int64, padding_idx, per-row/per-tensor, CUDA Graph."""
    dev = torch.device("cuda")
    ws = torch.empty(1, dtype=torch.int32, device=dev)
    g = torch.Generator(device=dev).manual_seed(23)
    w_ref = torch.randn(64, 192, generator=g, device=dev, dtype=torch.bfloat16)
    w_buf = w_ref.clone()
    ew, _, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_buf, ws, 1, 64, 15
    )
    assert loss == 0
    w16 = w_buf.view(torch.float16)

    for idx_dtype in (torch.int32, torch.int64):
        idx = torch.tensor([[0, 3, 17, 3], [63, 1, 0, 5]], dtype=idx_dtype, device=dev)
        out = torch.ops._attpatt_v100_ops.bf16_unpack_fp16_embedding(w16, ew, idx, 3)
        expected = w_ref[idx.long()]
        expected[idx == 3] = 0
        assert out.dtype == torch.bfloat16
        assert torch.equal(out.view(torch.uint16), expected.view(torch.uint16))

    # CUDA Graph capture & replay (zero host sync).
    idx_g = torch.tensor([2, 4, 6, 8], dtype=torch.int64, device=dev)
    out_eager = torch.ops._attpatt_v100_ops.bf16_unpack_fp16_embedding(
        w16, ew, idx_g, -1
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = torch.ops._attpatt_v100_ops.bf16_unpack_fp16_embedding(
            w16, ew, idx_g, -1
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph.view(torch.uint16), out_eager.view(torch.uint16))


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize(
    "n,k,with_bias,force_per_row",
    [
        (2560, 2560, False, False),
        (6144, 2560, True, False),
        (512, 1024, True, True),
        (7, 64, True, False),
    ],
)
def test_skinny_gemm_bf16_packed(
    m: int, n: int, k: int, with_bias: bool, force_per_row: bool
) -> None:
    """skinny_gemm_bf16_packed matches FP32 reference across M=1..128."""
    dev = torch.device("cuda")
    ws_pack = torch.empty(1, dtype=torch.int32, device=dev)
    g = torch.Generator(device=dev).manual_seed(1000 + m * 31 + n + k)
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16)
    w_ref = torch.randn(
        n, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    if force_per_row:
        # Force per-row scaling by injecting wide row-0 magnitude.
        w_ref[0] = w_ref[0] * 1e14
        x = x * 1e-4
    bias = (
        torch.randn(n, generator=g, device=dev, dtype=torch.bfloat16)
        if with_bias
        else None
    )
    w_buf = w_ref.clone()
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_buf, ws_pack, 1, n, 15
    )
    assert loss == 0
    w16 = w_buf.view(torch.float16)
    ew_rows = ew if is_row else None
    ew_scalar = 0 if is_row else int(ew.item())

    ws = v100_ops.reserve_gemm_workspace(dev)
    y = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
    torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed(
        x, w16, ew_rows, ew_scalar, bias, ws, y
    )

    ref = x.float() @ w_ref.float().t()
    if bias is not None:
        ref = ref + bias.float()
    ref_bf16 = ref.to(torch.bfloat16)

    # Check row 0 separately when force_per_row injects 1e14 dynamic range.
    if force_per_row:
        assert _rel_l2(y[:, 0], ref_bf16[:, 0]) < 1.5e-2
        assert _rel_l2(y[:, 1:], ref_bf16[:, 1:]) < 1.5e-2
    else:
        assert _cos_sim(y, ref_bf16) > 0.9999
        assert _rel_l2(y, ref_bf16) < 1.5e-2


def test_skinny_gemm_bf16_packed_cuda_graph() -> None:
    """skinny_gemm_bf16_packed captures and replays cleanly inside CUDA Graph."""
    dev = torch.device("cuda")
    ws_pack = torch.empty(1, dtype=torch.int32, device=dev)
    g = torch.Generator(device=dev).manual_seed(77)
    x = torch.randn(16, 1024, generator=g, device=dev, dtype=torch.bfloat16)
    w_buf = torch.randn(2048, 1024, generator=g, device=dev, dtype=torch.bfloat16)
    bias = torch.randn(2048, generator=g, device=dev, dtype=torch.bfloat16)
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_buf, ws_pack, 1, 2048, 15
    )
    assert loss == 0
    w16 = w_buf.view(torch.float16)
    ew_rows = ew if is_row else None
    ew_scalar = 0 if is_row else int(ew.item())
    ws = v100_ops.reserve_gemm_workspace(dev)

    y_eager = torch.empty(16, 2048, dtype=torch.bfloat16, device=dev)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed(
            x, w16, ew_rows, ew_scalar, bias, ws, y_eager
        )
    y_graph = torch.empty_like(y_eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed(
            x, w16, ew_rows, ew_scalar, bias, ws, y_graph
        )
    torch.cuda.current_stream(dev).wait_stream(s)
    y_graph.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_graph.view(torch.uint16), y_eager.view(torch.uint16))


@pytest.mark.parametrize("m", [0, 1, 129, 256, 512, 2048])
def test_bf16_linear_rowcol_and_chunking(m: int) -> None:
    """bf16_linear_rowcol + f32 variant: M=0..2048, chunking, 1e35*1e-35."""
    dev = torch.device("cuda")
    ws_pack = torch.empty(1, dtype=torch.int32, device=dev)
    g = torch.Generator(device=dev).manual_seed(500 + m)
    n, k = 1024, 512
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16)
    w_ref = torch.randn(
        n, k, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(k)
    bias = torch.randn(n, generator=g, device=dev, dtype=torch.bfloat16)
    w_buf = w_ref.clone()
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_buf, ws_pack, 1, n, 15
    )
    assert loss == 0
    w16 = w_buf.view(torch.float16)
    ew_rows = ew if is_row else None
    ew_scalar = 0 if is_row else int(ew.item())

    # Use small chunk_mb=1 to exercise streaming chunking for larger M.
    y = torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
        x, w16, ew_rows, ew_scalar, bias, 1
    )
    y_f32 = torch.ops._attpatt_v100_ops.bf16_linear_rowcol_f32(
        x, w16, ew_rows, ew_scalar, bias, 1
    )
    assert y.shape == (m, n) and y.dtype == torch.bfloat16
    assert y_f32.shape == (m, n) and y_f32.dtype == torch.float32
    if m > 0:
        ref = x.float() @ w_ref.float().t() + bias.float()
        assert _cos_sim(y, ref) > 0.9999
        assert _rel_l2(y, ref) < 1.5e-2
        assert _rel_l2(y_f32, ref) < 5e-3


def test_bf16_linear_rowcol_extreme_scale_and_large_vocab() -> None:
    """Extreme dynamic range 1e35 * 1e-35 + large N=262144 chunked LM head."""
    dev = torch.device("cuda")
    ws_pack = torch.empty(1, dtype=torch.int32, device=dev)

    # 1. Extreme exponent test: 1e35 * 1e-35 (far beyond FP16 [6e-8, 65504] range).
    x_ext = torch.full((4, 64), 1e35, dtype=torch.bfloat16, device=dev)
    w_ext_ref = torch.full((64, 64), 1e-35, dtype=torch.bfloat16, device=dev)
    w_ext = w_ext_ref.clone()
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_ext, ws_pack, 1, 64, 15
    )
    assert loss == 0
    ew_rows = ew if is_row else None
    ew_scalar = 0 if is_row else int(ew.item())
    y_ext = torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
        x_ext, w_ext.view(torch.float16), ew_rows, ew_scalar, None, 128
    )
    ref_ext = x_ext.float() @ w_ext_ref.float().t()
    assert torch.isfinite(y_ext).all()
    assert _rel_l2(y_ext, ref_ext) < 1e-2

    # 1b. Odd / unaligned shapes (M=1,N=1,K=1 and M=3,N=7,K=5) via cublasLt fallback.
    for mo, no, ko in ((1, 1, 1), (3, 7, 5), (17, 13, 19)):
        xo = torch.randn(mo, ko, device=dev, dtype=torch.bfloat16)
        wo_ref = torch.randn(no, ko, device=dev, dtype=torch.bfloat16)
        wo = wo_ref.clone()
        ewo, is_ro, loss_o, _ = (
            torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
                wo, ws_pack, 1, no, 15
            )
        )
        assert loss_o == 0
        yo = torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
            xo,
            wo.view(torch.float16),
            ewo if is_ro else None,
            0 if is_ro else int(ewo.item()),
            None,
            128,
        )
        yo_f32 = torch.ops._attpatt_v100_ops.bf16_linear_rowcol_f32(
            xo,
            wo.view(torch.float16),
            ewo if is_ro else None,
            0 if is_ro else int(ewo.item()),
            None,
            128,
        )
        ref_o = xo.float() @ wo_ref.float().t()
        assert torch.isfinite(yo).all() and torch.isfinite(yo_f32).all()
        assert _rel_l2(yo_f32, ref_o) < 1e-2

    # 2. Gemma-4 vocab width N=262144, M=16 with chunk_mb=16.
    g = torch.Generator(device=dev).manual_seed(901)
    x_v = torch.randn(16, 256, generator=g, device=dev, dtype=torch.bfloat16)
    w_v_ref = (
        torch.randn(262144, 256, generator=g, device=dev, dtype=torch.bfloat16) / 16.0
    )
    w_v = w_v_ref.clone()
    ew_v, is_row_v, loss_v, _ = (
        torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
            w_v, ws_pack, 1, 262144, 15
        )
    )
    assert loss_v == 0
    ew_v_rows = ew_v if is_row_v else None
    ew_v_scalar = 0 if is_row_v else int(ew_v.item())
    y_v = torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
        x_v, w_v.view(torch.float16), ew_v_rows, ew_v_scalar, None, 16
    )
    ref_v = x_v.float() @ w_v_ref.float().t()
    assert y_v.shape == (16, 262144)
    assert _cos_sim(y_v, ref_v) > 0.9999


@pytest.mark.parametrize("head_dim", [128, 256, 512])
@pytest.mark.parametrize("group_size", [1, 2, 4, 8])
@pytest.mark.parametrize("window,softcap", [(0, 0.0), (16, 50.0)])
def test_decode_attn_bf16_and_reshape_cache(
    head_dim: int, group_size: int, window: int, softcap: float
) -> None:
    """reshape_and_cache_bf16 + decode_attn_bf16 match FP32 ref across D/G/SW/cap."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(
        2000 + head_dim + group_size * 13 + window
    )
    batch = 3
    kv_heads = 2
    q_heads = kv_heads * group_size
    page_size = 16
    seq_lens = [19, 37, 52]
    max_pages = 4
    num_blocks = batch * max_pages

    # v0.33 TRITON_ATTN strided KV layout: [num_blocks, kv_heads, page, 2*D]
    raw_cache = torch.zeros(
        num_blocks, kv_heads, page_size, 2 * head_dim, dtype=torch.bfloat16, device=dev
    )
    k_cache = raw_cache[..., :head_dim].permute(0, 2, 1, 3)
    v_cache = raw_cache[..., head_dim:].permute(0, 2, 1, 3)

    total_toks = sum(seq_lens)
    k_src = torch.randn(
        total_toks, kv_heads, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    v_src = torch.randn(
        total_toks, kv_heads, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    block_table = torch.zeros(batch, max_pages, dtype=torch.int32, device=dev)
    slots = []
    for b, sl in enumerate(seq_lens):
        for p in range(max_pages):
            block_table[b, p] = b * max_pages + p
        for t in range(sl):
            slot = int(block_table[b, t // page_size]) * page_size + (t % page_size)
            slots.append(slot)
    slot_mapping = torch.tensor(slots, dtype=torch.int64, device=dev)

    torch.ops._attpatt_v100_ops.reshape_and_cache_bf16(
        k_src, v_src, raw_cache, slot_mapping
    )

    q = torch.randn(
        batch, q_heads, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    out = torch.empty_like(q)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    scale = 1.0 / math.sqrt(head_dim)

    v100_ops.reserve_cuda_decode_scratch(dev, batch, q_heads, head_dim)
    v100_ops.decode_attention_bf16(
        q,
        k_cache,
        v_cache,
        out,
        block_table,
        seq_lens_t,
        scale,
        window=window,
        softcap=softcap,
    )

    # Exact FP32 reference.
    ref = torch.empty_like(q, dtype=torch.float32)
    off = 0
    for b, sl in enumerate(seq_lens):
        kb = k_src[off : off + sl].float()
        vb = v_src[off : off + sl].float()
        off += sl
        start = max(0, sl - window) if window > 0 else 0
        kb = kb[start:]
        vb = vb[start:]
        for h in range(q_heads):
            kvh = h // group_size
            scores = torch.mv(kb[:, kvh, :], q[b, h].float()) * scale
            if softcap > 0.0:
                scores = softcap * torch.tanh(scores / softcap)
            probs = torch.softmax(scores, dim=0)
            ref[b, h] = torch.mv(vb[:, kvh, :].t(), probs)

    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) > 0.9999
    assert _rel_l2(out, ref) < 1e-2


def test_decode_attn_bf16_extreme_range_and_graph() -> None:
    """decode_attn_bf16 handles 1e6 / 1e-20 values (no overflow/underflow) + graph."""
    dev = torch.device("cuda")
    batch, q_heads, kv_heads, head_dim, page_size = 2, 4, 2, 128, 16
    raw_cache = torch.zeros(
        4, kv_heads, page_size, 2 * head_dim, dtype=torch.bfloat16, device=dev
    )
    k_cache = raw_cache[..., :head_dim].permute(0, 2, 1, 3)
    v_cache = raw_cache[..., head_dim:].permute(0, 2, 1, 3)
    k_src = torch.full(
        (16, kv_heads, head_dim), 1e-10, dtype=torch.bfloat16, device=dev
    )
    v_src = torch.full((16, kv_heads, head_dim), 1e6, dtype=torch.bfloat16, device=dev)
    slots = torch.arange(16, dtype=torch.int64, device=dev)
    torch.ops._attpatt_v100_ops.reshape_and_cache_bf16(k_src, v_src, raw_cache, slots)
    q = torch.full((batch, q_heads, head_dim), 1e-10, dtype=torch.bfloat16, device=dev)
    bt = torch.tensor([[0], [0]], dtype=torch.int32, device=dev)
    sl = torch.tensor([16, 8], dtype=torch.int32, device=dev)
    v100_ops.reserve_cuda_decode_scratch(dev, batch, q_heads, head_dim)
    out_eager = torch.empty_like(q)
    v100_ops.decode_attention_bf16(q, k_cache, v_cache, out_eager, bt, sl, 1.0)
    assert torch.isfinite(out_eager).all()
    ref_val = torch.full_like(out_eager, 1e6, dtype=torch.float32)
    assert _rel_l2(out_eager, ref_val) < 1e-2

    out_graph = torch.empty_like(q)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        v100_ops.decode_attention_bf16(q, k_cache, v_cache, out_graph, bt, sl, 1.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph.view(torch.uint16), out_eager.view(torch.uint16))


@pytest.mark.parametrize("causal", [True, False])
def test_triton_unified_attention_bf16_on_v100(causal: bool) -> None:
    """Verify Triton unified_attention prefill/encoder runs in BF16 on sm_70."""
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(700 + int(causal))
    seq_len = 64
    q_heads, kv_heads, head_dim, page_size = 8, 2, 128, 16
    num_blocks = seq_len // page_size
    k_cache = torch.randn(
        num_blocks,
        page_size,
        kv_heads,
        head_dim,
        generator=g,
        device=dev,
        dtype=torch.bfloat16,
    )
    v_cache = torch.randn(
        num_blocks,
        page_size,
        kv_heads,
        head_dim,
        generator=g,
        device=dev,
        dtype=torch.bfloat16,
    )
    q = torch.randn(
        seq_len, q_heads, head_dim, generator=g, device=dev, dtype=torch.bfloat16
    )
    out = torch.empty_like(q)
    cu_q = torch.tensor([0, seq_len], dtype=torch.int32, device=dev)
    seqused_k = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=dev).unsqueeze(0)
    scale = 1.0 / math.sqrt(head_dim)
    unified_attention(
        q=q,
        k=k_cache,
        v=v_cache,
        out=out,
        cu_seqlens_q=cu_q,
        max_seqlen_q=seq_len,
        seqused_k=seqused_k,
        max_seqlen_k=seq_len,
        softmax_scale=scale,
        causal=causal,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )

    kf = k_cache.reshape(seq_len, kv_heads, head_dim).float()
    vf = v_cache.reshape(seq_len, kv_heads, head_dim).float()
    qf = q.float()
    group = q_heads // kv_heads
    ref = torch.empty_like(qf)
    for h in range(q_heads):
        kvh = h // group
        scores = (qf[:, h, :] @ kf[:, kvh, :].t()) * scale
        if causal:
            mask = torch.triu(
                torch.ones(seq_len, seq_len, device=dev, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ref[:, h, :] = probs @ vf[:, kvh, :]

    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) > 0.9995
    assert _rel_l2(out, ref) < 2e-2


def test_fused_sample_topk_bf16() -> None:
    """fused_sample_topk_bf16 matches greedy argmax & logprobs on BF16 logits."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(303)
    b, v = 4, 4096
    logits = torch.randn(b, v, generator=g, device=dev, dtype=torch.bfloat16)
    idx_map = torch.arange(b, dtype=torch.int32, device=dev)
    pos = torch.zeros(b, dtype=torch.int64, device=dev)
    temp = torch.zeros(b, dtype=torch.float32, device=dev)
    top_k = torch.full((b,), 20, dtype=torch.int32, device=dev)
    top_p = torch.ones(b, dtype=torch.float32, device=dev)
    min_p = torch.zeros(b, dtype=torch.float32, device=dev)
    seeds = torch.full((b,), 42, dtype=torch.int64, device=dev)
    rep = torch.ones(b, dtype=torch.float32, device=dev)
    pres = torch.zeros(b, dtype=torch.float32, device=dev)
    mask = torch.zeros((b, (v + 31) // 32), dtype=torch.int32, device=dev)

    sampled, lp_ids, lp_vals, ranks = v100_ops.fused_sample_topk(
        logits,
        idx_map,
        pos,
        temp,
        top_k,
        top_p,
        min_p,
        seeds,
        rep,
        pres,
        mask,
        mask,
        max_k=1,
        num_logprobs=4,
        want_logprobs=True,
        raw_logits_mode=False,
        has_penalties=False,
        use_fp64=False,
    )
    ref_ids = logits.float().argmax(dim=-1)
    assert torch.equal(sampled, ref_ids)
    assert lp_ids is not None and lp_vals is not None and ranks is not None
    assert torch.equal(lp_ids[:, 0], ref_ids)
    ref_lp = torch.log_softmax(logits.float(), dim=-1)
    ref_top = ref_lp.gather(1, ref_ids.unsqueeze(1)).squeeze(1)
    assert float((lp_vals[:, 0] - ref_top).abs().max()) < 1e-4

    # Non-greedy sampling with top-k=10, top-p=0.9 returns valid in-top-k token.
    temp_ng = torch.full((b,), 0.7, dtype=torch.float32, device=dev)
    top_k_ng = torch.full((b,), 10, dtype=torch.int32, device=dev)
    top_p_ng = torch.full((b,), 0.9, dtype=torch.float32, device=dev)
    sampled_ng, _, _, _ = v100_ops.fused_sample_topk(
        logits,
        idx_map,
        pos,
        temp_ng,
        top_k_ng,
        top_p_ng,
        min_p,
        seeds,
        rep,
        pres,
        mask,
        mask,
        max_k=10,
        num_logprobs=0,
        want_logprobs=False,
        raw_logits_mode=False,
        has_penalties=False,
        use_fp64=False,
    )
    top10 = torch.topk(logits.float(), 10, dim=-1).indices
    for row in range(b):
        assert int(sampled_ng[row]) in top10[row].tolist()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_sample_topk_all_nan_row_returns_valid_token(dtype) -> None:
    """One request with NaN logits must not emit an out-of-vocab token id."""
    dev = torch.device("cuda")
    b, v = 2, 32768
    logits = torch.randn(b, v, device=dev, dtype=dtype)
    logits[0] = float("nan")
    ones_f = torch.ones(b, dtype=torch.float32, device=dev)
    mask = torch.zeros((b, (v + 31) // 32), dtype=torch.int32, device=dev)
    sampled, _, _, _ = v100_ops.fused_sample_topk(
        logits,
        torch.arange(b, dtype=torch.int32, device=dev),
        torch.zeros(b, dtype=torch.int64, device=dev),
        ones_f,
        torch.full((b,), 20, dtype=torch.int32, device=dev),
        ones_f,
        torch.zeros(b, dtype=torch.float32, device=dev),
        torch.full((b,), 7, dtype=torch.int64, device=dev),
        ones_f,
        torch.zeros(b, dtype=torch.float32, device=dev),
        mask,
        mask,
        max_k=20,
        num_logprobs=0,
        want_logprobs=False,
        raw_logits_mode=False,
        has_penalties=False,
        use_fp64=False,
    )
    assert 0 <= int(sampled[1]) < v
    assert 0 <= int(sampled[0]) < v, f"NaN row sampled id {int(sampled[0])}"


def test_dlm_argmax_conf_bf16() -> None:
    """dlm_argmax_conf supports BF16 logits for mode 0 (p1) and mode 1 (p1-p2)."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(404)
    logits = torch.randn(8, 8192, generator=g, device=dev, dtype=torch.bfloat16)
    # Inject an exact tie on row 0 to test lowest-index tie breaking.
    logits[0, 10] = 25.0
    logits[0, 5000] = 25.0

    for mode in (0, 1):
        x0, conf = v100_ops.dlm_argmax_conf(logits, mode)
        lf = logits.float()
        lse = torch.logsumexp(lf, dim=-1)
        if mode == 0:
            max_v, ref_x0 = lf.max(dim=-1)
            ref_conf = torch.exp(max_v - lse)
        else:
            top2_v, top2_i = torch.topk(lf, 2, dim=-1)
            ref_x0 = top2_i[:, 0]
            ref_conf = torch.exp(top2_v[:, 0] - lse) - torch.exp(top2_v[:, 1] - lse)
        assert int(x0[0]) == 10
        assert torch.equal(x0[1:], ref_x0[1:])
        assert float((conf - ref_conf).abs().max()) < 1e-5


def test_coverage_auditor_zero_bf16_cublas_fallback() -> None:
    """VoltaBF16LinearMethod + VoltaBF16EmbeddingMethod tied + PLE: 0 BF16 aten::mm."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    dev = torch.device("cuda")
    v100_bf16.reset_packing_audit()
    linear_method = v100_bf16.VoltaBF16LinearMethod()
    embed_method = v100_bf16.VoltaBF16EmbeddingMethod()
    unq_embed_method = UnquantizedEmbeddingMethod()

    class _MockLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int, bias: bool = False) -> None:
            super().__init__()
            g = torch.Generator(device=dev).manual_seed(in_f * 17 + out_f)
            w = torch.randn(
                out_f, in_f, generator=g, device=dev, dtype=torch.bfloat16
            ) / math.sqrt(in_f)
            self.weight = nn.Parameter(w, requires_grad=False)
            self.bias = (
                nn.Parameter(
                    torch.randn(out_f, generator=g, device=dev, dtype=torch.bfloat16),
                    requires_grad=False,
                )
                if bias
                else None
            )
            self.quant_method = linear_method

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.quant_method.apply(self, x, self.bias)

    class _MockEmbed(nn.Module):
        def __init__(self, vocab: int, dim: int):
            super().__init__()
            g = torch.Generator(device=dev).manual_seed(vocab + dim)
            w = torch.randn(vocab, dim, generator=g, device=dev, dtype=torch.bfloat16)
            self.weight = nn.Parameter(w, requires_grad=False)
            self.quant_method = unq_embed_method
            self.use_fused_embedding = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.quant_method.embedding(self, x)

    class _MockLMHead(ParallelLMHead):
        def __init__(self, vocab: int, dim: int) -> None:
            nn.Module.__init__(self)
            self.weight = nn.Parameter(
                torch.empty(vocab, dim, dtype=torch.bfloat16, device=dev),
                requires_grad=False,
            )
            self.bias = None
            self.quant_method = embed_method

    hidden, vocab = 512, 1024
    embed_tokens = _MockEmbed(vocab, hidden)
    lm_head = _MockLMHead(vocab, hidden)
    lm_head.tie_weights(embed_tokens)
    ple_embed = _MockEmbed(vocab, 128)

    qkv = _MockLinear(hidden, hidden * 3, bias=True)
    o_proj = _MockLinear(hidden, hidden, bias=False)
    gate_up = _MockLinear(hidden, hidden * 4, bias=False)
    down = _MockLinear(hidden * 2, hidden, bias=False)
    moe_router = _MockLinear(hidden, 8, bias=False)

    ref_embed_w = embed_tokens.weight.detach().float().clone()
    ref_ple_w = ple_embed.weight.detach().float().clone()
    ref_qkv_w = qkv.weight.detach().float().clone()
    ref_qkv_b = qkv.bias.detach().float().clone()
    ref_router_w = moe_router.weight.detach().float().clone()
    tied_ptr_before = embed_tokens.weight.data_ptr()

    for mod in (qkv, o_proj, gate_up, down, moe_router):
        mod.quant_method.process_weights_after_loading(mod)
        assert not hasattr(mod, "weight") and hasattr(mod, "weight_packed")
    embed_tokens.quant_method.process_weights_after_loading(embed_tokens)
    ple_embed.quant_method.process_weights_after_loading(ple_embed)
    lm_head.quant_method.process_weights_after_loading(lm_head)

    assert not hasattr(embed_tokens, "weight") and not hasattr(lm_head, "weight")
    assert embed_tokens.weight_packed is lm_head.weight_packed
    assert embed_tokens.weight_packed.data_ptr() == tied_ptr_before
    assert embed_tokens.weight_packed.dtype == torch.float16
    assert embed_tokens.use_fused_embedding is False
    assert ple_embed.weight.dtype == torch.bfloat16
    assert not hasattr(ple_embed, "weight_packed")

    summary = v100_bf16.get_packing_audit_summary()
    assert summary["total_layers"] == 6
    assert summary["total_loss_count"] == 0

    for m in (1, 256):
        toks = torch.arange(m, device=dev, dtype=torch.int64) % vocab
        with CoverageAuditor() as auditor:
            h = embed_tokens(toks)
            ple = ple_embed(toks)
            qkv_out = qkv(h)
            _ = o_proj(qkv_out[:, :hidden])
            gu = gate_up(h)
            _ = down(gu[:, : hidden * 2] * gu[:, hidden * 2 :])
            router_logits = moe_router(h)
            logits_bf16 = lm_head.quant_method.apply(lm_head, h)
            logits_f32 = lm_head.quant_method.apply_f32(lm_head, h, lm_head.bias)

        assert auditor.bf16_mm_calls == [], (
            f"Unexpected slow BF16 aten::mm fallback at M={m}: {auditor.bf16_mm_calls}"
        )
        assert h.dtype == torch.bfloat16 and ple.dtype == torch.bfloat16
        assert logits_bf16.dtype == torch.bfloat16 and logits_f32.dtype == torch.float32

        ref_h = ref_embed_w[toks]
        assert torch.equal(
            h.view(torch.uint16), ref_h.to(torch.bfloat16).view(torch.uint16)
        )
        assert torch.equal(
            ple.view(torch.uint16),
            ref_ple_w[toks].to(torch.bfloat16).view(torch.uint16),
        )
        assert _cos_sim(qkv_out, ref_h @ ref_qkv_w.t() + ref_qkv_b) > 0.9999
        assert _cos_sim(router_logits, ref_h @ ref_router_w.t()) > 0.9999
        assert _cos_sim(logits_bf16, ref_h @ ref_embed_w.t()) > 0.9999
        assert _cos_sim(logits_f32, ref_h @ ref_embed_w.t()) > 0.9999


def test_bf16_pack_rejects_nan_inf_intact_and_tracks_max_err() -> None:
    """NaN/Inf weights are rejected without mutating w_buf; intra-row stays coarse."""
    dev = torch.device("cuda")
    ws = torch.empty(1, dtype=torch.int32, device=dev)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        w = torch.randn(16, 64, device=dev, dtype=torch.bfloat16)
        w[3, 7] = bad_val
        w_bits_before = w.view(torch.uint16).clone()
        with pytest.raises(RuntimeError, match="non-finite"):
            torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(w, ws, 1, 16, 15)
        assert torch.equal(w.view(torch.uint16), w_bits_before)

    w_tiny = torch.ones(8, 64, device=dev, dtype=torch.bfloat16)
    w_tiny[2, 5] = torch.tensor(2.0**-40, dtype=torch.bfloat16, device=dev)
    ew, is_row, loss, max_err = (
        torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(w_tiny, ws, 1, 8, 15)
    )
    assert is_row == 0 and ew.shape == (1,)
    assert loss == 1 and 0.0 < max_err <= 2.0**-39


def test_vocab_parallel_embedding_tp2_packed_bf16() -> None:
    """TP=2 tied VoltaBF16EmbeddingMethod zeros non-owned rows before all_reduce."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
        VocabParallelEmbeddingShardIndices,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(601)
    w_ref = torch.randn(32, 64, generator=g, device=dev, dtype=torch.bfloat16) + 2.0

    emb = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    nn.Module.__init__(emb)
    emb.weight = nn.Parameter(w_ref.clone(), requires_grad=False)
    emb.quant_method = UnquantizedEmbeddingMethod()
    emb.tp_size = 2
    emb.use_fused_embedding = True
    emb.reduce_results = True
    emb.embedding_dim = 64
    emb.shard_indices = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=0,
        padded_org_vocab_end_index=32,
        padded_added_vocab_start_index=32,
        padded_added_vocab_end_index=32,
        org_vocab_start_index=0,
        org_vocab_end_index=32,
        added_vocab_start_index=32,
        added_vocab_end_index=32,
    )
    captured: list[torch.Tensor] = []

    class _FakeGroup:
        def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
            captured.append(tensor.clone())
            return tensor

    emb.parallel_group = _FakeGroup()
    lm_head = ParallelLMHead.__new__(ParallelLMHead)
    nn.Module.__init__(lm_head)
    lm_head.quant_method = v100_bf16.VoltaBF16EmbeddingMethod()
    lm_head.tie_weights(emb)
    lm_head.quant_method.process_weights_after_loading(lm_head)
    assert emb.use_fused_embedding is False and not hasattr(emb, "weight")

    inp = torch.tensor([0, 5, 32, 47, 63], dtype=torch.int64, device=dev)
    out = emb.forward(inp)
    assert len(captured) == 1
    pre_reduce = captured[0]
    assert pre_reduce.dtype == torch.bfloat16
    assert torch.equal(pre_reduce[2:], torch.zeros_like(pre_reduce[2:]))
    assert torch.equal(out[:2].view(torch.uint16), w_ref[inp[:2]].view(torch.uint16))


def test_get_and_maybe_dequant_weights_packed_bf16() -> None:
    """Unmodified quant_utils.get_and_maybe_dequant_weights & MLA work on GPU."""
    from vllm.model_executor.layers.attention.mla_attention import (
        _get_kv_b_proj_input_dtype,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_and_maybe_dequant_weights,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(602)
    w_ref = torch.randn(128, 64, generator=g, device=dev, dtype=torch.bfloat16) * 0.02

    layer = nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.input_size_per_partition = 64
    layer.weight = nn.Parameter(w_ref.clone(), requires_grad=False)
    layer.quant_method = v100_bf16.VoltaBF16LinearMethod()
    layer.quant_method.process_weights_after_loading(layer)
    assert not hasattr(layer, "weight")
    assert hasattr(layer, "weight_packed") and hasattr(layer, "weight_exp")
    assert _get_kv_b_proj_input_dtype(layer, use_fp8_prefill=False) == torch.bfloat16

    dq_direct = layer.quant_method.dequantize_weight(layer)
    assert torch.equal(dq_direct.view(torch.uint16), w_ref.view(torch.uint16))

    dq_bf16 = get_and_maybe_dequant_weights(layer, out_dtype=torch.bfloat16)
    assert dq_bf16.dtype == torch.bfloat16
    assert torch.equal(dq_bf16.view(torch.uint16), w_ref.view(torch.uint16))

    dq_f32 = get_and_maybe_dequant_weights(layer, out_dtype=torch.float32)
    assert dq_f32.dtype == torch.float32
    assert torch.allclose(dq_f32, w_ref.float(), atol=1e-6)

    skip_layer = nn.Module()
    skip_layer._cpu_skip_gemm_dispatch = True
    skip_layer.weight = nn.Parameter(w_ref.clone(), requires_grad=False)
    skip_layer.quant_method = v100_bf16.VoltaBF16LinearMethod()
    skip_layer.quant_method.process_weights_after_loading(skip_layer)
    assert skip_layer.weight.dtype == torch.bfloat16
    assert not hasattr(skip_layer, "weight_packed")


def test_coverage_auditor_negative_control() -> None:
    """Negative control: CoverageAuditor catches un-intercepted BF16 F.linear."""
    dev = torch.device("cuda")
    x = torch.randn(4, 64, device=dev, dtype=torch.bfloat16)
    w = torch.randn(32, 64, device=dev, dtype=torch.bfloat16)
    with CoverageAuditor() as auditor:
        _ = torch.nn.functional.linear(x, w)
    assert len(auditor.bf16_mm_calls) >= 1


def test_bf16_non_default_stream_cuda_graph_rowcol_and_skinny() -> None:
    """Sequential multi-stream capture (decode+skinny+rowcol) on shared cuBLASLt."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(603)
    w_ref = torch.randn(
        512, 256, generator=g, device=dev, dtype=torch.bfloat16
    ) / math.sqrt(256)
    bias = torch.randn(512, generator=g, device=dev, dtype=torch.bfloat16)
    layer = nn.Module()
    layer.weight = nn.Parameter(w_ref.clone(), requires_grad=False)
    layer.quant_method = v100_bf16.VoltaBF16LinearMethod()
    layer.quant_method.process_weights_after_loading(layer)

    x_big = torch.randn(256, 256, generator=g, device=dev, dtype=torch.bfloat16)
    x_small = torch.randn(16, 256, generator=g, device=dev, dtype=torch.bfloat16)
    ref_big = x_big.float() @ w_ref.float().t() + bias.float()
    ref_small = x_small.float() @ w_ref.float().t() + bias.float()

    d, kv_h, q_h, page = 128, 2, 8, 16
    raw = torch.zeros(2, kv_h, page, 2 * d, dtype=torch.bfloat16, device=dev)
    kc = raw[..., :d].permute(0, 2, 1, 3)
    vc = raw[..., d:].permute(0, 2, 1, 3)
    ks = torch.randn(16, kv_h, d, generator=g, device=dev, dtype=torch.bfloat16)
    vs = torch.randn(16, kv_h, d, generator=g, device=dev, dtype=torch.bfloat16)
    torch.ops._attpatt_v100_ops.reshape_and_cache_bf16(
        ks, vs, raw, torch.arange(16, dtype=torch.int64, device=dev)
    )
    q_dec = torch.randn(1, q_h, d, generator=g, device=dev, dtype=torch.bfloat16)
    bt = torch.tensor([[0]], dtype=torch.int32, device=dev)
    sl = torch.tensor([16], dtype=torch.int32, device=dev)
    v100_ops.reserve_cuda_decode_scratch(dev, 4, q_h, head_dim=d, num_kv_heads=kv_h)
    o_ref = torch.empty_like(q_dec)
    v100_ops.decode_attention_bf16(q_dec, kc, vc, o_ref, bt, sl, 1.0 / math.sqrt(d))
    torch.cuda.synchronize()

    s1, s2 = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
    o1, o2 = torch.empty_like(q_dec), torch.empty_like(q_dec)

    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=s1):
        y1_big = layer.quant_method.apply(layer, x_big, bias)
        y1_small = layer.quant_method.apply(layer, x_small, bias)
        v100_ops.decode_attention_bf16(q_dec, kc, vc, o1, bt, sl, 1.0 / math.sqrt(d))

    class _SkinnyHitSpy(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.skinny_hits = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed.default:
                self.skinny_hits += 1
            return func(*args, **(kwargs or {}))

    g2 = torch.cuda.CUDAGraph()
    with _SkinnyHitSpy() as spy, torch.cuda.graph(g2, stream=s2):
        y2_big = layer.quant_method.apply(layer, x_big, bias)
        y2_small = layer.quant_method.apply(layer, x_small, bias)
        v100_ops.decode_attention_bf16(q_dec, kc, vc, o2, bt, sl, 1.0 / math.sqrt(d))
    assert spy.skinny_hits == 1

    for t in (y1_big, y1_small, y2_big, y2_small, o1, o2):
        t.zero_()
    g1.replay()
    torch.cuda.synchronize()
    g2.replay()
    torch.cuda.synchronize()

    for yb, ys, od in ((y1_big, y1_small, o1), (y2_big, y2_small, o2)):
        assert _cos_sim(yb, ref_big) > 0.9999 and _rel_l2(yb, ref_big) < 1.5e-2
        assert _cos_sim(ys, ref_small) > 0.9999 and _rel_l2(ys, ref_small) < 1.5e-2
        assert torch.equal(od.view(torch.uint16), o_ref.view(torch.uint16))


def test_bf16_ops_torch_library_opcheck() -> None:
    """Verify schema & fake-tensor contracts with torch.library.opcheck."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(604)
    ws_pack = torch.zeros(1, dtype=torch.int32, device=dev)
    w_buf = torch.randn(64, 64, generator=g, device=dev, dtype=torch.bfloat16)
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_buf, ws_pack, 1, 64, 15
    )
    assert loss == 0
    w16 = w_buf.view(torch.float16)
    ew_rows = ew if is_row else None
    ew_scalar = 0 if is_row else int(ew.item())
    bias = torch.randn(64, generator=g, device=dev, dtype=torch.bfloat16)

    ws = v100_ops.reserve_gemm_workspace(dev)
    x_s = torch.randn(4, 64, generator=g, device=dev, dtype=torch.bfloat16)
    y_s = torch.empty(4, 64, device=dev, dtype=torch.bfloat16)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed,
        (x_s, w16, ew_rows, ew_scalar, bias, ws, y_s),
        test_utils=("test_schema", "test_faketensor"),
    )
    idx = torch.tensor([0, 3, 7], dtype=torch.int64, device=dev)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.bf16_unpack_fp16_embedding,
        (w16, ew, idx, -1),
        test_utils=("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.bf16_linear_rowcol,
        (x_s, w16, ew_rows, ew_scalar, bias, 128),
        test_utils=("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed,
        (x_s, w16, ew, 0, bias, ws, y_s),
        test_utils=("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.bf16_linear_rowcol,
        (x_s, w16, ew, 0, bias, 128),
        test_utils=("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.bf16_linear_rowcol_f32,
        (x_s, w16, ew, 0, bias, 128),
        test_utils=("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.bf16_linear_rowcol_f32,
        (x_s, w16, ew_rows, ew_scalar, bias, 128),
        test_utils=("test_schema", "test_faketensor"),
    )
    d, kv_h, q_h, page = 128, 2, 4, 16
    raw = torch.zeros(2, kv_h, page, 2 * d, dtype=torch.bfloat16, device=dev)
    kc = raw[..., :d].permute(0, 2, 1, 3)
    vc = raw[..., d:].permute(0, 2, 1, 3)
    ks = torch.randn(8, kv_h, d, generator=g, device=dev, dtype=torch.bfloat16)
    vs = torch.randn(8, kv_h, d, generator=g, device=dev, dtype=torch.bfloat16)
    slots = torch.arange(8, dtype=torch.int64, device=dev)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.reshape_and_cache_bf16,
        (ks, vs, raw, slots),
        test_utils=("test_schema", "test_faketensor"),
    )
    q = torch.randn(1, q_h, d, generator=g, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    bt = torch.tensor([[0]], dtype=torch.int32, device=dev)
    sl = torch.tensor([8], dtype=torch.int32, device=dev)
    scratch = v100_ops.reserve_cuda_decode_scratch(dev, 1, q_h, d)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.decode_attn_bf16,
        (q, kc, vc, out, bt, sl, scratch, 1.0 / math.sqrt(d), 0, 0.0),
        test_utils=("test_schema", "test_faketensor"),
    )
    logits = torch.randn(2, 512, generator=g, device=dev, dtype=torch.bfloat16)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.dlm_argmax_conf,
        (logits, 0),
        test_utils=("test_schema", "test_faketensor"),
    )


def test_bf16_linear_rowcol_concurrent_graphs_and_streams() -> None:
    """Zero-workspace cuBLASLt handles 40 concurrent CUDA graphs with zero aliasing."""
    dev = torch.device("cuda")
    m, k, n = 256, 512, 512
    g = torch.Generator(device=dev).manual_seed(2026)
    w_bf16 = torch.randn(n, k, generator=g, device=dev, dtype=torch.bfloat16)
    w_ref = w_bf16.float()
    ws = torch.zeros(1, dtype=torch.int32, device=dev)
    ew, is_row, _, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_bf16, ws, 1, n, 15
    )
    w16 = w_bf16.view(torch.float16)
    ew_rows = ew if is_row else None
    ew_sc = 0 if is_row else int(ew.item())

    num_graphs = 40
    streams = [torch.cuda.Stream(device=dev) for _ in range(num_graphs)]
    graphs = [torch.cuda.CUDAGraph() for _ in range(num_graphs)]
    xs = [
        torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16)
        * (0.5 + 0.05 * i)
        for i in range(num_graphs)
    ]
    refs = [x.float() @ w_ref.t() for x in xs]
    ys = []
    for i in range(num_graphs):
        with torch.cuda.graph(graphs[i], stream=streams[i]):
            ys.append(
                torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
                    xs[i], w16, ew_rows, ew_sc, None, 128
                )
            )
    for _ in range(3):
        for y_i in ys:
            y_i.zero_()
        torch.cuda.synchronize()
        for i in range(num_graphs):
            with torch.cuda.stream(streams[i]):
                graphs[i].replay()
        torch.cuda.synchronize()
        for i in range(num_graphs):
            assert torch.isfinite(ys[i]).all() and _cos_sim(ys[i], refs[i]) > 0.9999


def test_bf16_pack_rejects_zero_coarse_groups_on_nonempty() -> None:
    """num_groups_coarse == 0 must raise on non-empty tensor, succeed on empty."""
    dev = torch.device("cuda")
    ws = torch.zeros(1, dtype=torch.int32, device=dev)
    w = torch.randn(4, 16, device=dev, dtype=torch.bfloat16)
    bits_before = w.view(torch.uint16).clone()
    with pytest.raises(RuntimeError, match="num_groups_coarse"):
        torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(w, ws, 0, 4, 15)
    assert torch.equal(w.view(torch.uint16), bits_before)

    w_empty = torch.empty(0, 16, device=dev, dtype=torch.bfloat16)
    ew, is_fine, loss, err = (
        torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(w_empty, ws, 0, 0, 15)
    )
    assert ew.shape == (0,) and is_fine == 0 and loss == 0 and err == 0.0


def test_get_and_maybe_dequant_weights_replicated_linear(monkeypatch) -> None:
    """quant_utils.get_and_maybe_dequant_weights works on real ReplicatedLinear."""
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_and_maybe_dequant_weights,
    )

    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(2027)
    layer = lin_mod.ReplicatedLinear(64, 128, bias=False, params_dtype=torch.bfloat16)
    layer = layer.to(dev)
    w_ref = torch.randn(128, 64, generator=g, device=dev, dtype=torch.bfloat16) * 0.25
    layer.weight.data.copy_(w_ref)
    layer.quant_method.process_weights_after_loading(layer)
    assert layer.input_size_per_partition == 64

    dq_f32 = get_and_maybe_dequant_weights(layer, out_dtype=torch.float32)
    dq_bf16 = get_and_maybe_dequant_weights(layer, out_dtype=torch.bfloat16)
    assert dq_f32.dtype == torch.float32 and torch.allclose(
        dq_f32, w_ref.float(), atol=1e-6
    )
    assert torch.equal(dq_bf16.view(torch.uint16), w_ref.view(torch.uint16))


def test_layerwise_weight_hot_reload_linear_and_tied_embedding(monkeypatch) -> None:
    """Layerwise reload updates per-tensor/per-row Linear, CUDA Graph, and tied Emb."""
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vpe, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vpe, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vpe.current_platform, "is_cuda", lambda: True)

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(2028)
    with torch.device(dev):
        model = nn.Module()
        model.lin_tensor = lin_mod.ReplicatedLinear(
            128, 64, bias=False, params_dtype=torch.bfloat16
        )
        model.lin_row = lin_mod.ReplicatedLinear(
            128, 64, bias=False, params_dtype=torch.bfloat16
        )
        model.lin_flip = lin_mod.ReplicatedLinear(
            128, 64, bias=False, params_dtype=torch.bfloat16
        )
        model.embed_tokens = vpe.VocabParallelEmbedding(
            64, 128, params_dtype=torch.bfloat16
        )
        model.lm_head = vpe.ParallelLMHead(64, 128, params_dtype=torch.bfloat16)
        model.lm_head.tie_weights(model.embed_tokens)
        record_metadata_for_reloading(model)

    w_t0 = torch.randn(64, 128, generator=g, device=dev, dtype=torch.bfloat16) * 0.25
    w_r0 = torch.randn(64, 128, generator=g, device=dev, dtype=torch.bfloat16) * 0.25
    w_r0[0] *= 1e14
    w_r0[1] *= 1e-2
    w_f0 = torch.randn(64, 128, generator=g, device=dev, dtype=torch.bfloat16) * 0.25
    w_e0 = torch.randn(64, 128, generator=g, device=dev, dtype=torch.bfloat16) * 0.25

    model.lin_tensor.weight.weight_loader(model.lin_tensor.weight, w_t0)
    model.lin_row.weight.weight_loader(model.lin_row.weight, w_r0)
    model.lin_flip.weight.weight_loader(model.lin_flip.weight, w_f0)
    model.embed_tokens.weight.weight_loader(model.embed_tokens.weight, w_e0)

    # Cold-start PWAL in model.modules() order (embed_tokens BEFORE lm_head).
    for mod in (
        model.lin_tensor,
        model.lin_row,
        model.lin_flip,
        model.embed_tokens,
        model.lm_head,
    ):
        mod.quant_method.process_weights_after_loading(mod)

    assert model.embed_tokens.weight_packed is model.lm_head.weight_packed
    assert model.embed_tokens.weight_exp is model.lm_head.weight_exp
    assert model.lin_tensor.weight_exp.shape == (64,)
    assert model.lin_tensor.weight_exp.unique().numel() == 1
    assert model.lin_row.weight_exp.shape == (64,)

    # Capture CUDA Graph BEFORE reload to prove device-side weight_exp tracks reload!
    x_s = torch.randn(16, 128, generator=g, device=dev, dtype=torch.bfloat16)
    x_b = torch.randn(256, 128, generator=g, device=dev, dtype=torch.bfloat16)
    _ = model.lin_tensor(x_s)[0]
    _ = model.lin_tensor(x_b)[0]
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        cg_ys = model.lin_tensor(x_s)[0]
        cg_yb = model.lin_tensor(x_b)[0]
        cg_yf = model.lin_tensor.quant_method.apply_f32(model.lin_tensor, x_s)

    # Reload 1: 16x scale on lin_tensor, lin_row, tied embed_tokens (ONLY embed loaded),
    # and Coarse -> Fine flip on lin_flip!
    w_t1, w_r1, w_e1 = w_t0 * 16.0, w_r0 * 16.0, w_e0 * 16.0
    w_f1 = w_f0.clone()
    w_f1[0] *= 1e14
    w_f1[1] *= 1e-2

    initialize_layerwise_reload(model)
    model.lin_tensor.weight.weight_loader(model.lin_tensor.weight, w_t1)
    model.lin_row.weight.weight_loader(model.lin_row.weight, w_r1)
    model.lin_flip.weight.weight_loader(model.lin_flip.weight, w_f1)
    model.embed_tokens.weight.weight_loader(model.embed_tokens.weight, w_e1)
    finalize_layerwise_reload(model, None)

    # 1. Per-tensor Linear: eager + dequantize + pre-reload CUDA Graph = exact 16x!
    assert torch.equal(
        model.lin_tensor.quant_method.dequantize_weight(model.lin_tensor).view(
            torch.uint16
        ),
        w_t1.view(torch.uint16),
    )
    ref_ts = x_s.float() @ w_t1.float().t()
    ref_tb = x_b.float() @ w_t1.float().t()
    assert _rel_l2(model.lin_tensor(x_s)[0], ref_ts) < 1.5e-2
    assert _rel_l2(model.lin_tensor(x_b)[0], ref_tb) < 1.5e-2
    cg_ys.zero_()
    cg_yb.zero_()
    cg_yf.zero_()
    cg.replay()
    torch.cuda.synchronize()
    assert _rel_l2(cg_ys, ref_ts) < 1.5e-2
    assert _rel_l2(cg_yb, ref_tb) < 1.5e-2
    assert _rel_l2(cg_yf, ref_ts) < 5e-3

    # 2. Per-row Linear & Coarse->Fine Linear.
    assert torch.equal(
        model.lin_row.quant_method.dequantize_weight(model.lin_row).view(torch.uint16),
        w_r1.view(torch.uint16),
    )
    assert _rel_l2(
        model.lin_row(x_s)[0][:, 1:], (x_s.float() @ w_r1.float().t())[:, 1:]
    ) < 1.5e-2
    assert torch.equal(
        model.lin_flip.quant_method.dequantize_weight(model.lin_flip).view(
            torch.uint16
        ),
        w_f1.view(torch.uint16),
    )
    assert _rel_l2(
        model.lin_flip(x_s)[0][:, 1:], (x_s.float() @ w_f1.float().t())[:, 1:]
    ) < 1.5e-2

    # 3. Tied embed_tokens + lm_head: both updated and still tied!
    assert model.embed_tokens.weight_packed is model.lm_head.weight_packed
    assert model.embed_tokens.weight_exp is model.lm_head.weight_exp
    toks = torch.tensor([0, 7, 31, 63], dtype=torch.int64, device=dev)
    emb_out = model.embed_tokens(toks)
    assert torch.equal(emb_out.view(torch.uint16), w_e1[toks].view(torch.uint16))
    ref_lm = x_s.float() @ w_e1.float().t()
    assert (
        _rel_l2(model.lm_head.quant_method.apply(model.lm_head, x_s), ref_lm) < 1.5e-2
    )
    assert (
        _rel_l2(model.lm_head.quant_method.apply_f32(model.lm_head, x_s), ref_lm) < 5e-3
    )

    # 4. Reload 2: Fine -> Coarse keeps lin_row addr; Coarse -> Fine on tied!
    row_exp_ptr = model.lin_row.weight_exp.data_ptr()
    w_e2 = w_e0.clone()
    w_e2[0] *= 1e14
    w_e2[1] *= 1e-2
    initialize_layerwise_reload(model)
    model.lin_row.weight.weight_loader(model.lin_row.weight, w_t0 * 2.0)
    model.embed_tokens.weight.weight_loader(model.embed_tokens.weight, w_e2)
    finalize_layerwise_reload(model, None)
    assert model.lin_row.weight_exp.data_ptr() == row_exp_ptr
    assert torch.equal(
        model.lin_row.quant_method.dequantize_weight(model.lin_row).view(torch.uint16),
        (w_t0 * 2.0).view(torch.uint16),
    )
    assert model.embed_tokens.weight_exp is model.lm_head.weight_exp
    assert torch.equal(
        model.embed_tokens(toks).view(torch.uint16), w_e2[toks].view(torch.uint16)
    )


def test_prewarm_after_deferred_cuda_init_and_f32_plan_eviction() -> None:
    """Deferred CUDA init prewarms cuBLASLt before capture; g_f32_plans evicts."""
    import os
    import subprocess
    import sys

    # Part A: fresh process calling ops.available() BEFORE CUDA init, then skinny
    # linear eagerly + CUDA Graph capture of rowcol/rowcol_f32 (cuBLASLt).
    script = """
import torch
from vllm.attpatt_v100 import bf16 as v100_bf16, ops as v100_ops

assert not torch.cuda.is_initialized()
assert v100_ops.available()
assert not torch.cuda.is_initialized()

dev = torch.device("cuda:0")
w_bf16 = torch.randn(128, 128, device=dev, dtype=torch.bfloat16) * 0.25
w16 = w_bf16.to(torch.float16)
ew = torch.tensor([0], dtype=torch.int16, device=dev)

layer = torch.nn.Module()
layer.register_parameter("weight_packed", torch.nn.Parameter(w16, requires_grad=False))
layer.register_buffer("weight_exp", ew, persistent=True)
layer.quant_method = v100_bf16.VoltaBF16LinearMethod()

x_s = torch.randn(16, 128, device=dev, dtype=torch.bfloat16)
x_b = torch.randn(256, 128, device=dev, dtype=torch.bfloat16)
# First eager call hits skinny_gemm (NOT rowcol!), must still prewarm cuBLASLt!
_ = layer.quant_method.apply(layer, x_s)
torch.cuda.synchronize()

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    yb = layer.quant_method.apply(layer, x_b)
    yf = layer.quant_method.apply_f32(layer, x_s)
yb.zero_()
yf.zero_()
g.replay()
torch.cuda.synchronize()
ref_b = x_b.float() @ w_bf16.float().t()
ref_s = x_s.float() @ w_bf16.float().t()
assert torch.isfinite(yb).all() and torch.isfinite(yf).all()
assert float((yb.float() - ref_b).norm() / ref_b.norm()) < 1.5e-2
assert float((yf - ref_s).norm() / ref_s.norm()) < 5e-3
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=120,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"

    # Part B: trigger >2048 distinct shapes to exercise bounded g_f32_plans eviction
    # + ~CachedPlan() descriptor destruction without error or corruption.
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(2029)
    ws = torch.zeros(1, dtype=torch.int32, device=dev)
    w_ref = torch.randn(16, 16, generator=g, device=dev, dtype=torch.bfloat16) * 0.25
    w_buf = w_ref.clone()
    ew, _, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        w_buf, ws, 1, 16, 15
    )
    assert loss == 0
    w16 = w_buf.view(torch.float16)
    x_all = torch.randn(2060, 16, generator=g, device=dev, dtype=torch.bfloat16)
    for m in range(1, 2061):
        _ = torch.ops._attpatt_v100_ops.bf16_linear_rowcol_f32(
            x_all[:m], w16, ew, 0, None, 128
        )
    y_post = torch.ops._attpatt_v100_ops.bf16_linear_rowcol_f32(
        x_all[:64], w16, ew, 0, None, 128
    )
    ref_post = x_all[:64].float() @ w_ref.float().t()
    assert _rel_l2(y_post, ref_post) < 5e-3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("temp_val", [0.0, 1.0])
def test_r65_sampler_all_nan_with_logprobs_and_small_vocab(
    dtype: torch.dtype, temp_val: float
) -> None:
    """A-01: all-NaN + logprobs, V < num_logprobs, and partial-NaN LSE."""
    dev = torch.device("cuda")
    # 1) All-NaN row + valid row + partial-NaN row with want_logprobs=True.
    b, v, n_lp = 3, 2048, 5
    g = torch.Generator(device=dev).manual_seed(6501)
    logits = torch.randn(b, v, generator=g, device=dev, dtype=dtype)
    logits[0] = float("nan")
    logits[2, 17] = float("nan")  # partial NaN -> LSE must propagate NaN
    ones_f = torch.ones(b, dtype=torch.float32, device=dev)
    temps = torch.full((b,), temp_val, dtype=torch.float32, device=dev)
    mask = torch.zeros((b, (v + 31) // 32), dtype=torch.int32, device=dev)
    sampled, lp_ids, lp_vals, ranks = v100_ops.fused_sample_topk(
        logits,
        torch.arange(b, dtype=torch.int32, device=dev),
        torch.zeros(b, dtype=torch.int64, device=dev),
        temps,
        torch.full((b,), 20, dtype=torch.int32, device=dev),
        ones_f,
        torch.zeros(b, dtype=torch.float32, device=dev),
        torch.full((b,), 11, dtype=torch.int64, device=dev),
        ones_f,
        torch.zeros(b, dtype=torch.float32, device=dev),
        mask,
        mask,
        max_k=20,
        num_logprobs=n_lp,
        want_logprobs=True,
        raw_logits_mode=False,
        has_penalties=False,
        use_fp64=False,
    )
    torch.cuda.synchronize()
    assert 0 <= int(sampled[0]) < v
    assert 0 <= int(sampled[1]) < v
    assert 0 <= int(sampled[2]) < v
    assert lp_ids is not None and lp_vals is not None and ranks is not None
    # Row 0 (all-NaN): sampled logprob is NaN, padded top-k slots are -1 / NaN.
    assert torch.isnan(lp_vals[0]).all()
    assert (lp_ids[0, 1:] == -1).all()
    # Row 1 (clean): finite logprobs and valid ids.
    assert torch.isfinite(lp_vals[1]).all()
    assert ((lp_ids[1] >= 0) & (lp_ids[1] < v)).all()
    # Row 2 (partial NaN): COMPUTE_LSE propagates NaN to all logprobs.
    assert torch.isnan(lp_vals[2]).all()

    # 2) Small vocab V=3 < num_logprobs=5 -> no IMA, OOB slots emit (-1, -inf).
    v_small = 3
    logits_s = torch.tensor(
        [[1.0, 3.0, 2.0]], device=dev, dtype=dtype
    ).contiguous()
    ones_1 = torch.ones(1, dtype=torch.float32, device=dev)
    mask_1 = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    s_out, ids_s, vals_s, _ = v100_ops.fused_sample_topk(
        logits_s,
        torch.zeros(1, dtype=torch.int32, device=dev),
        torch.zeros(1, dtype=torch.int64, device=dev),
        torch.full((1,), temp_val, dtype=torch.float32, device=dev),
        torch.full((1,), 20, dtype=torch.int32, device=dev),
        ones_1,
        torch.zeros(1, dtype=torch.float32, device=dev),
        torch.full((1,), 13, dtype=torch.int64, device=dev),
        ones_1,
        torch.zeros(1, dtype=torch.float32, device=dev),
        mask_1,
        mask_1,
        max_k=20,
        num_logprobs=n_lp,
        want_logprobs=True,
        raw_logits_mode=False,
        has_penalties=False,
        use_fp64=False,
    )
    torch.cuda.synchronize()
    assert 0 <= int(s_out[0]) < v_small
    assert ids_s is not None and vals_s is not None
    assert ids_s[0, 1:4].tolist() == [1, 2, 0]
    assert ids_s[0, 4:].tolist() == [-1, -1]
    assert torch.isneginf(vals_s[0, 4:]).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("b,nq,hkv", [(1, 4, 1), (4, 8, 2), (4, 16, 2), (64, 8, 4)])
def test_r65_decode_attn_zero_seq_len_zeroes_output(
    dtype: torch.dtype, b: int, nq: int, hkv: int
) -> None:
    """A-17: decode_attn_{bf16,fp16} must zero out rows with seq_lens == 0."""
    dev = torch.device("cuda")
    d, page, blocks = 128, 16, 16
    g = torch.Generator(device=dev).manual_seed(6502 + b + nq)
    q = torch.randn(b, nq, d, generator=g, device=dev, dtype=dtype)
    kc = torch.randn(blocks, page, hkv, d, generator=g, device=dev, dtype=dtype)
    vc = torch.randn(blocks, page, hkv, d, generator=g, device=dev, dtype=dtype)
    bt = torch.zeros((b, 4), dtype=torch.int32, device=dev)
    seq_lens = torch.full((b,), 32, dtype=torch.int32, device=dev)
    seq_lens[0] = 0
    if b >= 4:
        seq_lens[-1] = 0
    out = torch.full((b, nq, d), float("nan"), device=dev, dtype=dtype)
    v100_ops.decode_attention(q, kc, vc, out, bt, seq_lens, scale=d**-0.5)
    torch.cuda.synchronize()
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    if b >= 4:
        assert torch.equal(out[-1], torch.zeros_like(out[-1]))
        assert torch.isfinite(out[1]).all()


@pytest.mark.parametrize("seq_len,nq,hkv", [(100, 4, 1), (1024, 4, 1), (1024, 8, 1)])
def test_r65_decode_attn_bf16_extreme_v_1e37_no_overflow(
    seq_len: int, nq: int, hkv: int
) -> None:
    """A-17: decode_attn_bf16 stays finite for V=1e37, L=100..1024 (no +Inf)."""
    dev = torch.device("cuda")
    d, page = 128, 16
    nblk = (seq_len + page - 1) // page
    q = torch.zeros(1, nq, d, device=dev, dtype=torch.bfloat16)
    kc = torch.zeros(nblk, page, hkv, d, device=dev, dtype=torch.bfloat16)
    vc = torch.full((nblk, page, hkv, d), 1e37, device=dev, dtype=torch.bfloat16)
    bt = torch.arange(nblk, dtype=torch.int32, device=dev).unsqueeze(0)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    out = torch.empty(1, nq, d, device=dev, dtype=torch.bfloat16)
    v100_ops.decode_attention_bf16(q, kc, vc, out, bt, sl, scale=d**-0.5)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert float((out.float() - 1e37).abs().max() / 1e37) < 2e-2


def test_r65_canonical_bf16_nan_bit_pattern() -> None:
    """A-17: decode_attn, skinny_gemm, and rmsnorm emit canonical 0x7FC0 NaN."""
    dev = torch.device("cuda")
    # 1) rmsnorm_fp16 (BF16)
    x = torch.full((2, 128), float("nan"), device=dev, dtype=torch.bfloat16)
    w = torch.ones(128, device=dev, dtype=torch.bfloat16)
    y_norm = torch.ops._attpatt_v100_ops.rmsnorm_fp16(x, w, 1e-6, False)
    assert (y_norm.view(torch.uint16) == 0x7FC0).all()

    # 2) skinny_gemm_bf16_packed (M=1 scalar epi & M=16 pair epi)
    w16 = torch.ones((64, 128), device=dev, dtype=torch.float16)
    ew = torch.zeros(64, device=dev, dtype=torch.int16)
    ws = v100_ops.reserve_gemm_workspace(dev, 8 * 1024 * 1024)
    for m in (1, 16):
        xm = torch.full((m, 128), float("nan"), device=dev, dtype=torch.bfloat16)
        ym = torch.empty((m, 64), device=dev, dtype=torch.bfloat16)
        torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed(
            xm, w16, ew, 0, None, ws, ym
        )
        assert (ym.view(torch.uint16) == 0x7FC0).all()

    # 3) decode_attn_bf16
    q = torch.full((1, 4, 128), float("nan"), device=dev, dtype=torch.bfloat16)
    kc = torch.ones((2, 16, 1, 128), device=dev, dtype=torch.bfloat16)
    vc = torch.ones((2, 16, 1, 128), device=dev, dtype=torch.bfloat16)
    bt = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
    sl = torch.tensor([16], dtype=torch.int32, device=dev)
    od = torch.empty((1, 4, 128), device=dev, dtype=torch.bfloat16)
    v100_ops.decode_attention_bf16(q, kc, vc, od, bt, sl, scale=128.0**-0.5)
    assert (od.view(torch.uint16) == 0x7FC0).all()


def test_r65_rope_wide_cos_sin_table_rejected_and_strided_supported() -> None:
    """A-17: wide cos_sin_cache [T, 128] with rotary_dim=64 raises; slice works."""
    dev = torch.device("cuda")
    t, hq, hk, d, rdim = 8, 4, 2, 128, 64
    q_sz, kv_sz = hq * d, hk * d
    g = torch.Generator(device=dev).manual_seed(6503)
    qkv = torch.randn(
        t, q_sz + 2 * kv_sz, generator=g, device=dev, dtype=torch.bfloat16
    )
    pos = torch.arange(t, dtype=torch.int64, device=dev)
    cs_wide = torch.randn(16, 128, generator=g, device=dev, dtype=torch.float32)

    with pytest.raises(RuntimeError):
        torch.ops._attpatt_v100_ops.qkv_rope_inplace_fp16(
            qkv.clone(), pos, cs_wide, q_sz, kv_sz, d, rdim, True
        )
    with pytest.raises(RuntimeError):
        torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
            qkv.clone(), None, None, pos, cs_wide, q_sz, kv_sz, d, rdim,
            1e-6, False, True, False,
        )

    # Strided slice cs_wide[:, :64] has size(1)==rotary_dim and stride(0)==128.
    cs_slice = cs_wide[:, :rdim]
    cs_contig = cs_slice.contiguous()
    qkv_a, qkv_b = qkv.clone(), qkv.clone()
    torch.ops._attpatt_v100_ops.qkv_rope_inplace_fp16(
        qkv_a, pos, cs_slice, q_sz, kv_sz, d, rdim, True
    )
    torch.ops._attpatt_v100_ops.qkv_rope_inplace_fp16(
        qkv_b, pos, cs_contig, q_sz, kv_sz, d, rdim, True
    )
    assert torch.equal(qkv_a.view(torch.uint16), qkv_b.view(torch.uint16))

    qkv_c, qkv_d = qkv.clone(), qkv.clone()
    torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
        qkv_c, None, None, pos, cs_slice, q_sz, kv_sz, d, rdim,
        1e-6, False, True, False,
    )
    torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
        qkv_d, None, None, pos, cs_contig, q_sz, kv_sz, d, rdim,
        1e-6, False, True, False,
    )
    assert torch.equal(qkv_c.view(torch.uint16), qkv_d.view(torch.uint16))


@pytest.mark.parametrize("m", [1, 4, 8, 16, 32, 64])
def test_r65_skinny_gemm_2b_aligned_bias_rejected_cleanly(m: int) -> None:
    """A-18: 2B-aligned bias slice triggers clean TORCH_CHECK, never CUDA IMA."""
    dev = torch.device("cuda")
    n, k = 512, 256
    ws = v100_ops.reserve_gemm_workspace(dev, 8 * 1024 * 1024)
    x16 = torch.randn(m, k, device=dev, dtype=torch.float16)
    w16 = torch.randn(n, k, device=dev, dtype=torch.float16)
    y16 = torch.empty(m, n, device=dev, dtype=torch.float16)
    b_mis = torch.randn(n + 1, device=dev, dtype=torch.float16)[1:]
    assert (b_mis.data_ptr() & 3) == 2
    with pytest.raises(RuntimeError, match="4-byte aligned bias"):
        torch.ops._attpatt_v100_ops.skinny_gemm_fp16(x16, w16, b_mis, ws, y16)

    xb = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
    yb = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
    ew = torch.zeros(n, device=dev, dtype=torch.int16)
    bb_mis = torch.randn(n + 1, device=dev, dtype=torch.bfloat16)[1:]
    assert (bb_mis.data_ptr() & 3) == 2
    with pytest.raises(RuntimeError, match="4-byte aligned bias"):
        torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed(
            xb, w16, ew, 0, bb_mis, ws, yb
        )
    torch.cuda.synchronize()


def test_r65_moe_decode_bf16_non_contiguous_and_misaligned_out() -> None:
    """A-18: ops.moe_decode_bf16 handles non-contiguous and non-16B-aligned out."""
    dev = torch.device("cuda")
    m, k, n_inter, e, topk = 4, 128, 64, 4, 2
    g = torch.Generator(device=dev).manual_seed(6504)
    x = torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16) * 0.25
    w1 = torch.randn(e, 2 * n_inter, k, generator=g, device=dev, dtype=torch.float16)
    w2 = torch.randn(e, k, n_inter, generator=g, device=dev, dtype=torch.float16)
    ew1 = torch.zeros((e, 2 * n_inter), dtype=torch.int16, device=dev)
    ew2 = torch.zeros((e, k), dtype=torch.int16, device=dev)
    topk_ids = torch.tensor(
        [[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32, device=dev
    )
    topk_w = torch.full((m, topk), 0.5, dtype=torch.float32, device=dev)

    ref = v100_ops.moe_decode_bf16(
        x, w1, w2, topk_w, topk_ids, ew1_rows=ew1, ew2_rows=ew2
    )
    # 1) Non-contiguous strided slice out
    big = torch.zeros(m, k * 2, device=dev, dtype=torch.bfloat16)
    out_nc = big[:, :k]
    assert not out_nc.is_contiguous()
    res_nc = v100_ops.moe_decode_bf16(
        x, w1, w2, topk_w, topk_ids, out=out_nc, ew1_rows=ew1, ew2_rows=ew2
    )
    assert res_nc.data_ptr() == out_nc.data_ptr()
    assert torch.equal(out_nc.view(torch.uint16), ref.view(torch.uint16))

    # 2) Contiguous but 2B-aligned (non-16B-aligned) out
    flat = torch.zeros(m * k + 1, device=dev, dtype=torch.bfloat16)
    out_mis = flat[1:].view(m, k)
    assert (out_mis.data_ptr() & 15) != 0
    res_mis = v100_ops.moe_decode_bf16(
        x, w1, w2, topk_w, topk_ids, out=out_mis, ew1_rows=ew1, ew2_rows=ew2
    )
    assert res_mis.data_ptr() == out_mis.data_ptr()
    assert torch.equal(out_mis.view(torch.uint16), ref.view(torch.uint16))


def test_r65_mla_peak_reserve_cuda_graph_and_alignment() -> None:
    """A-06: MLA peak workspace reserve supports B=1 CG capture; misaligned fails."""
    dev = torch.device("cuda")
    v100_ops.clear_caches()
    h, page, nblk = 128, 16, 8
    need = v100_ops.mla_decode_max_workspace_floats(256, h, 0)
    assert need == 5_131_776
    v100_ops.reserve_mla_workspace(dev, need)

    q = torch.randn(1, h, 576, device=dev, dtype=torch.float16)
    kv = torch.randn(nblk, page, 576, device=dev, dtype=torch.float16)
    bt = torch.arange(nblk, dtype=torch.int32, device=dev).unsqueeze(0)
    sl = torch.tensor([64], dtype=torch.int32, device=dev)
    out = torch.empty(1, h, 512, device=dev, dtype=torch.float16)
    lse = torch.empty(1, h, device=dev, dtype=torch.float32)

    # Warmup outside capture, then capture B=1 with small 1-split external workspace
    # so mla_decode falls back to the pre-reserved peak workspace inside capture!
    small_ws = torch.empty(65664, dtype=torch.float32, device=dev)
    v100_ops.mla_decode(q, kv, bt, sl, out, lse, scale=576.0**-0.5, workspace=small_ws)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        v100_ops.mla_decode(
            q, kv, bt, sl, out, lse, scale=576.0**-0.5, workspace=small_ws
        )
    out.zero_()
    cg.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()

    # Misaligned q/kv_cache/out rejected cleanly via TORCH_CHECK.
    q_mis = torch.randn(1 * h * 576 + 1, device=dev, dtype=torch.float16)[1:].view(
        1, h, 576
    )
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        v100_ops.mla_decode(q_mis, kv, bt, sl, out, lse, scale=576.0**-0.5)
    out_mis = torch.empty(1 * h * 512 + 1, device=dev, dtype=torch.float16)[1:].view(
        1, h, 512
    )
    with pytest.raises(RuntimeError, match="4-byte aligned"):
        v100_ops.mla_decode(q, kv, bt, sl, out_mis, lse, scale=576.0**-0.5)


def test_r65_opcheck_all_fp16_and_bf16_meta_and_schema() -> None:
    """A-15: torch.library.opcheck passes schema + FakeTensor for all 7 FP16 ops."""
    dev = torch.device("cuda")
    ns = torch.ops._attpatt_v100_ops
    checks = ("test_schema", "test_faketensor")

    # 1. skinny_gemm_fp16
    ws = v100_ops.reserve_gemm_workspace(dev, 8 * 1024 * 1024)
    x = torch.randn(8, 128, device=dev, dtype=torch.float16)
    w = torch.randn(64, 128, device=dev, dtype=torch.float16)
    y = torch.empty(8, 64, device=dev, dtype=torch.float16)
    torch.library.opcheck(
        ns.skinny_gemm_fp16.default, (x, w, None, ws, y), test_utils=checks
    )

    # 2. moe_decode_fp16
    w1 = torch.randn(4, 128, 128, device=dev, dtype=torch.float16)
    w2 = torch.randn(4, 128, 64, device=dev, dtype=torch.float16)
    tw = torch.full((2, 2), 0.5, device=dev, dtype=torch.float32)
    ti = torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32)
    inter = torch.empty(4, 64, device=dev, dtype=torch.float16)
    c3 = torch.empty(4, 128, device=dev, dtype=torch.float16)
    sc = torch.empty(4096, device=dev, dtype=torch.int32)
    om = torch.empty(2, 128, device=dev, dtype=torch.float16)
    torch.library.opcheck(
        ns.moe_decode_fp16.default,
        (x[:2], w1, w2, tw, ti, None, inter, c3, sc, om),
        test_utils=checks,
    )

    # 3. decode_attn_fp16
    q = torch.randn(1, 4, 128, device=dev, dtype=torch.float16)
    kc = torch.randn(2, 16, 1, 128, device=dev, dtype=torch.float16)
    vc = torch.randn(2, 16, 1, 128, device=dev, dtype=torch.float16)
    od = torch.empty_like(q)
    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([16], device=dev, dtype=torch.int32)
    sf = torch.empty(262144, device=dev, dtype=torch.float32)
    torch.library.opcheck(
        ns.decode_attn_fp16.default,
        (q, kc, vc, od, bt, sl, sf, 128.0**-0.5, 0, 0.0),
        test_utils=checks,
    )

    # 4. fused_sample_topk_fp16
    lg = torch.randn(2, 128, device=dev, dtype=torch.float16)
    im = torch.arange(2, device=dev, dtype=torch.int32)
    ps = torch.zeros(2, device=dev, dtype=torch.int64)
    ones = torch.ones(2, device=dev, dtype=torch.float32)
    zeros = torch.zeros(2, device=dev, dtype=torch.float32)
    tk = torch.full((2,), 10, device=dev, dtype=torch.int32)
    sd = torch.full((2,), 1, device=dev, dtype=torch.int64)
    msk = torch.zeros((2, 4), device=dev, dtype=torch.int32)
    ssc = torch.empty(65536, device=dev, dtype=torch.int32)
    so = torch.empty(2, device=dev, dtype=torch.int64)
    lpi = torch.empty(2, 1, device=dev, dtype=torch.int64)
    lpv = torch.empty(2, 1, device=dev, dtype=torch.float32)
    rk = torch.empty(2, device=dev, dtype=torch.int64)
    torch.library.opcheck(
        ns.fused_sample_topk_fp16.default,
        (lg, im, ps, ones, tk, ones, zeros, sd, ones, zeros, msk, msk,
         ssc, so, lpi, lpv, rk, 10, 0, False, False, False, False),
        test_utils=checks,
    )

    # 5. mla_decode_fp16
    qm = torch.randn(1, 16, 576, device=dev, dtype=torch.float16)
    kvm = torch.randn(2, 16, 576, device=dev, dtype=torch.float16)
    omla = torch.empty(1, 16, 512, device=dev, dtype=torch.float16)
    lsem = torch.empty(1, 16, device=dev, dtype=torch.float32)
    wsm = torch.empty(1024 * 1024, device=dev, dtype=torch.float32)
    torch.library.opcheck(
        ns.mla_decode_fp16.default,
        (qm, kvm, bt, sl, omla, lsem, wsm, 576.0**-0.5, 0, 1),
        test_utils=checks,
    )

    # 6. prefill_gemm_fp16
    xp = torch.randn(512, 4096, device=dev, dtype=torch.float16)
    wp = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    yp = torch.empty(512, 4096, device=dev, dtype=torch.float16)
    torch.library.opcheck(
        ns.prefill_gemm_fp16.default,
        (xp, wp, None, yp),
        test_utils=checks,
    )

    # 7. sw_prefill_fp16
    qp = torch.randn(16, 4, 128, device=dev, dtype=torch.float16)
    op = torch.empty_like(qp)
    cu = torch.tensor([0, 16], device=dev, dtype=torch.int32)
    torch.library.opcheck(
        ns.sw_prefill_fp16.default,
        (qp, kc, vc, op, bt, cu, sl, 16, 128.0**-0.5, 0, 0.0),
        test_utils=checks,
    )
