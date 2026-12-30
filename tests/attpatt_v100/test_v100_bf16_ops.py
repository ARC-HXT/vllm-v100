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
        torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(w_sub, ws, 15)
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
    assert torch.equal(
        unpacked_sub.view(torch.uint16), w_sub_ref.view(torch.uint16)
    )

    # 2. Standard random weights: per-tensor lossless, 1.00x VRAM, bit-exact.
    w_buf = w_orig.clone()
    ptr_orig = w_buf.data_ptr()
    ew, is_row, loss, err = (
        torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(w_buf, ws, 15)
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
        torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(w_wide, ws, 15)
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
    ew, _, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(
        w_buf, ws, 15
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
    w_ref = (
        torch.randn(n, k, generator=g, device=dev, dtype=torch.bfloat16)
        / math.sqrt(k)
    )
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
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(
        w_buf, ws_pack, 15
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
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(
        w_buf, ws_pack, 15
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
    w_ref = (
        torch.randn(n, k, generator=g, device=dev, dtype=torch.bfloat16)
        / math.sqrt(k)
    )
    bias = torch.randn(n, generator=g, device=dev, dtype=torch.bfloat16)
    w_buf = w_ref.clone()
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(
        w_buf, ws_pack, 15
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
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(
        w_ext, ws_pack, 15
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

    # 2. Gemma-4 vocab width N=262144, M=16 with chunk_mb=16.
    g = torch.Generator(device=dev).manual_seed(901)
    x_v = torch.randn(16, 256, generator=g, device=dev, dtype=torch.bfloat16)
    w_v_ref = (
        torch.randn(262144, 256, generator=g, device=dev, dtype=torch.bfloat16) / 16.0
    )
    w_v = w_v_ref.clone()
    ew_v, is_row_v, loss_v, _ = (
        torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(w_v, ws_pack, 15)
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
    torch.ops._attpatt_v100_ops.reshape_and_cache_bf16(
        k_src, v_src, raw_cache, slots
    )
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
        num_blocks, page_size, kv_heads, head_dim,
        generator=g, device=dev, dtype=torch.bfloat16,
    )
    v_cache = torch.randn(
        num_blocks, page_size, kv_heads, head_dim,
        generator=g, device=dev, dtype=torch.bfloat16,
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
    """VoltaBF16LinearMethod + tied LMHead/Embed + untouched PLE: 0 BF16 aten::mm."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    dev = torch.device("cuda")
    v100_bf16.reset_packing_audit()
    linear_method = v100_bf16.VoltaBF16LinearMethod()
    embed_method = UnquantizedEmbeddingMethod()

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
        def __init__(self, vocab: int, dim: int, weight: nn.Parameter | None = None):
            super().__init__()
            if weight is None:
                g = torch.Generator(device=dev).manual_seed(vocab + dim)
                w = torch.randn(
                    vocab, dim, generator=g, device=dev, dtype=torch.bfloat16
                )
                self.weight = nn.Parameter(w, requires_grad=False)
            else:
                self.weight = weight
            self.quant_method = embed_method

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.quant_method.embedding(self, x)

    class _MockLMHead(ParallelLMHead):
        """Lightweight ParallelLMHead stub without distributed group setup."""

        def __init__(self, weight: nn.Parameter) -> None:
            nn.Module.__init__(self)
            self.weight = weight
            self.bias = None
            self.quant_method = embed_method

    hidden = 512
    vocab = 1024
    # Tied embed_tokens <-> lm_head (like Gemma-3 / Gemma-4 / Qwen3).
    embed_tokens = _MockEmbed(vocab, hidden)
    lm_head = _MockLMHead(embed_tokens.weight)
    # Independent Gemma-4 PLE embedding (NOT a ParallelLMHead -> stays BF16).
    ple_embed = _MockEmbed(vocab, 128)

    qkv = _MockLinear(hidden, hidden * 3, bias=True)
    o_proj = _MockLinear(hidden, hidden, bias=False)
    gate_up = _MockLinear(hidden, hidden * 4, bias=False)
    down = _MockLinear(hidden * 2, hidden, bias=False)
    moe_router = _MockLinear(hidden, 8, bias=False)

    # Snapshot FP32 references BEFORE in-place packing.
    ref_embed_w = embed_tokens.weight.detach().float().clone()
    ref_ple_w = ple_embed.weight.detach().float().clone()
    ref_qkv_w = qkv.weight.detach().float().clone()
    ref_qkv_b = qkv.bias.detach().float().clone()
    ref_router_w = moe_router.weight.detach().float().clone()
    tied_ptr_before = embed_tokens.weight.data_ptr()

    # Run post-load packing lifecycle (exactly as vLLM model loader does).
    for mod in (qkv, o_proj, gate_up, down, moe_router):
        mod.quant_method.process_weights_after_loading(mod)
    embed_method.process_weights_after_loading(embed_tokens)
    embed_method.process_weights_after_loading(ple_embed)
    embed_method.process_weights_after_loading(lm_head)

    # Verify 1.00x VRAM tying, fail-fast FP16 view, and untouched PLE.
    assert embed_tokens.weight.data_ptr() == tied_ptr_before
    assert lm_head.weight.data_ptr() == tied_ptr_before
    assert embed_tokens.weight.dtype == torch.float16
    assert getattr(embed_tokens.weight, "_volta_bf16_packed", False) is True
    assert ple_embed.weight.dtype == torch.bfloat16
    assert getattr(ple_embed.weight, "_volta_bf16_packed", False) is False

    summary = v100_bf16.get_packing_audit_summary()
    assert summary["total_layers"] == 6
    assert summary["total_loss_count"] == 0

    # Audit both decode (M=1 -> skinny_gemm_bf16_packed) and prefill (M=256 -> rowcol).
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
            logits_f32 = v100_bf16.apply_packed_bf16_linear_f32(
                h, lm_head.weight, lm_head.bias
            )

        assert auditor.bf16_mm_calls == [], (
            f"Unexpected slow BF16 aten::mm fallback at M={m}: "
            f"{auditor.bf16_mm_calls}"
        )
        assert h.dtype == torch.bfloat16
        assert ple.dtype == torch.bfloat16
        assert logits_bf16.dtype == torch.bfloat16
        assert logits_f32.dtype == torch.float32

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
    """NaN/Inf weights are rejected without mutating w_buf; tiny loss tracks err."""
    dev = torch.device("cuda")
    ws = torch.empty(1, dtype=torch.int32, device=dev)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        w = torch.randn(16, 64, device=dev, dtype=torch.bfloat16)
        w[3, 7] = bad_val
        w_bits_before = w.view(torch.uint16).clone()
        with pytest.raises(RuntimeError, match="non-finite"):
            torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(w, ws, 15)
        assert torch.equal(w.view(torch.uint16), w_bits_before)

    # Single intra-row span > 2^39 forces 1 subnormal-underflow element;
    # verify per-row fallback fires and max_abs_err reports its exact magnitude.
    w_tiny = torch.ones(8, 64, device=dev, dtype=torch.bfloat16)
    w_tiny[2, 5] = torch.tensor(2.0**-40, dtype=torch.bfloat16, device=dev)
    ew, is_row, loss, max_err = (
        torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(w_tiny, ws, 15)
    )
    assert is_row == 1
    assert ew.shape == (8,)
    assert loss == 1
    assert 0.0 < max_err <= 2.0**-39


def test_vocab_parallel_embedding_tp2_packed_bf16() -> None:
    """P0-1 regression: TP=2 packed BF16 VocabParallelEmbedding zeros non-owned."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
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
    assert v100_bf16.pack_weight_parameter_inplace(emb.weight, "tp2_emb", layer=emb)

    inp = torch.tensor([0, 5, 32, 47, 63], dtype=torch.int64, device=dev)
    out = emb.forward(inp)
    assert len(captured) == 1
    pre_reduce = captured[0]
    assert pre_reduce.dtype == torch.bfloat16
    # Non-owned token IDs (32, 47, 63) MUST be strictly zero before all_reduce.
    assert torch.equal(pre_reduce[2:], torch.zeros_like(pre_reduce[2:]))
    # Owned token IDs (0, 5) MUST bit-match original BF16 rows.
    assert torch.equal(
        out[:2].view(torch.uint16), w_ref[inp[:2]].view(torch.uint16)
    )


def test_get_and_maybe_dequant_weights_packed_bf16() -> None:
    """P0-2 regression: MLA/weight consumers unscale Volta-packed BF16 weights."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_and_maybe_dequant_weights,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(602)
    w_ref = torch.randn(128, 64, generator=g, device=dev, dtype=torch.bfloat16) * 0.02

    layer = nn.Module()
    layer.weight = nn.Parameter(w_ref.clone(), requires_grad=False)
    layer.quant_method = v100_bf16.VoltaBF16LinearMethod()
    layer.quant_method.process_weights_after_loading(layer)
    assert v100_bf16.is_packed_bf16_weight(layer.weight)
    assert v100_bf16.get_logical_weight_dtype(layer.weight) == torch.bfloat16
    assert hasattr(layer, "_volta_bf16_ew")

    dq_bf16 = get_and_maybe_dequant_weights(layer, out_dtype=torch.bfloat16)
    assert dq_bf16.dtype == torch.bfloat16
    assert torch.equal(dq_bf16.view(torch.uint16), w_ref.view(torch.uint16))

    dq_f32 = get_and_maybe_dequant_weights(layer, out_dtype=torch.float32)
    assert dq_f32.dtype == torch.float32
    assert torch.equal(dq_f32, w_ref.float())

    # Reload fresh BF16 weights into the same Parameter and re-pack cleanly.
    w_new = torch.randn(128, 64, generator=g, device=dev, dtype=torch.bfloat16) * 5.0
    layer.weight.data = w_new.clone()
    assert not v100_bf16.is_packed_bf16_weight(layer.weight)
    layer.quant_method.process_weights_after_loading(layer)
    dq_new = get_and_maybe_dequant_weights(layer, out_dtype=torch.bfloat16)
    assert torch.equal(dq_new.view(torch.uint16), w_new.view(torch.uint16))

    # _cpu_skip_gemm_dispatch skips redundant packing.
    skip_layer = nn.Module()
    skip_layer._cpu_skip_gemm_dispatch = True
    skip_layer.weight = nn.Parameter(w_ref.clone(), requires_grad=False)
    skip_layer.quant_method = v100_bf16.VoltaBF16LinearMethod()
    skip_layer.quant_method.process_weights_after_loading(skip_layer)
    assert skip_layer.weight.dtype == torch.bfloat16
    assert not v100_bf16.is_packed_bf16_weight(skip_layer.weight)


def test_coverage_auditor_negative_control() -> None:
    """P1-9 negative control: CoverageAuditor catches un-intercepted BF16 F.linear."""
    dev = torch.device("cuda")
    x = torch.randn(4, 64, device=dev, dtype=torch.bfloat16)
    w = torch.randn(32, 64, device=dev, dtype=torch.bfloat16)
    with CoverageAuditor() as auditor:
        _ = torch.nn.functional.linear(x, w)
    assert len(auditor.bf16_mm_calls) >= 1


def test_bf16_non_default_stream_cuda_graph_rowcol_and_skinny() -> None:
    """Sequential multi-stream capture (decode+skinny+rowcol) & 6-stream pool."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(603)
    w_ref = (
        torch.randn(512, 256, generator=g, device=dev, dtype=torch.bfloat16)
        / math.sqrt(256)
    )
    bias = torch.randn(512, generator=g, device=dev, dtype=torch.bfloat16)
    layer = nn.Module()
    layer.weight = nn.Parameter(w_ref.clone(), requires_grad=False)
    layer.quant_method = v100_bf16.VoltaBF16LinearMethod()
    layer.quant_method.process_weights_after_loading(layer)

    x_big = torch.randn(256, 256, generator=g, device=dev, dtype=torch.bfloat16)
    x_small = torch.randn(16, 256, generator=g, device=dev, dtype=torch.bfloat16)
    ref_big = x_big.float() @ w_ref.float().t() + bias.float()
    ref_small = x_small.float() @ w_ref.float().t() + bias.float()

    # Decode attention fixtures (reserved once on default stream like vLLM startup).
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

    # 1. Sequential capture on s1 (like profile_cudagraph_memory) -> exit capture
    #    -> capture on s2 (like capture_model): s2 MUST take over default scratch
    #    and hit skinny_gemm_bf16_packed (NOT silently fall back to rowcol!).
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    o1 = torch.empty_like(q_dec)
    o2 = torch.empty_like(q_dec)

    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=s1):
        y1_big = v100_bf16.apply_packed_bf16_linear(x_big, layer.weight, bias)
        y1_small = v100_bf16.apply_packed_bf16_linear(x_small, layer.weight, bias)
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
        y2_big = v100_bf16.apply_packed_bf16_linear(x_big, layer.weight, bias)
        y2_small = v100_bf16.apply_packed_bf16_linear(x_small, layer.weight, bias)
        v100_ops.decode_attention_bf16(q_dec, kc, vc, o2, bt, sl, 1.0 / math.sqrt(d))
    assert spy.skinny_hits == 1, (
        "Sequential capture stream s2 must hit skinny_gemm_bf16_packed"
    )

    for t in (y1_big, y1_small, y2_big, y2_small, o1, o2):
        t.zero_()
    g1.replay()
    torch.cuda.synchronize()
    g2.replay()
    torch.cuda.synchronize()

    for yb, ys, od in ((y1_big, y1_small, o1), (y2_big, y2_small, o2)):
        assert _cos_sim(yb, ref_big) > 0.9999
        assert _rel_l2(yb, ref_big) < 1.5e-2
        assert _cos_sim(ys, ref_small) > 0.9999
        assert _rel_l2(ys, ref_small) < 1.5e-2
        assert torch.equal(od.view(torch.uint16), o_ref.view(torch.uint16))

    # 2. P1-1 regression: 6 consecutive distinct fresh capture streams (8 total
    #    with s1/s2) + eager refill + 2 more fresh streams with M=256.
    for _ in range(6):
        s_i = torch.cuda.Stream(device=dev)
        gr_i = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr_i, stream=s_i):
            y_i = v100_bf16.apply_packed_bf16_linear(x_big, layer.weight, bias)
        y_i.zero_()
        gr_i.replay()
        torch.cuda.synchronize()
        assert _cos_sim(y_i, ref_big) > 0.9999
    # One eager call refills the spare pool so subsequent fresh captures succeed.
    _ = v100_bf16.apply_packed_bf16_linear(x_big, layer.weight, bias)
    for _ in range(2):
        s_i = torch.cuda.Stream(device=dev)
        gr_i = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr_i, stream=s_i):
            y_i = v100_bf16.apply_packed_bf16_linear(x_big, layer.weight, bias)
        y_i.zero_()
        gr_i.replay()
        torch.cuda.synchronize()
        assert _cos_sim(y_i, ref_big) > 0.9999

    # 3. P2-2 regression: _sync_scale_device caches migrated scale back on weight.
    w_cpu_ew = layer.weight._volta_bf16_ew_tensor.cpu()
    layer.weight._volta_bf16_ew_tensor = w_cpu_ew
    if layer.weight._volta_bf16_ew_rows is not None:
        layer.weight._volta_bf16_ew_rows = w_cpu_ew
    _ = v100_bf16.dequantize_packed_bf16_weight(layer.weight)
    assert layer.weight._volta_bf16_ew_tensor.device == layer.weight.device


def test_bf16_ops_torch_library_opcheck() -> None:
    """P1-3: verify schema & fake-tensor contracts with torch.library.opcheck."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(604)
    ws_pack = torch.zeros(1, dtype=torch.int32, device=dev)
    w_buf = torch.randn(64, 64, generator=g, device=dev, dtype=torch.bfloat16)
    ew, is_row, loss, _ = torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(
        w_buf, ws_pack, 15
    )
    assert loss == 0
    w16 = w_buf.view(torch.float16)
    ew_rows = ew if is_row else None
    ew_scalar = 0 if is_row else int(ew.item())
    bias = torch.randn(64, generator=g, device=dev, dtype=torch.bfloat16)

    # 1. skinny_gemm_bf16_packed (schema -> Tensor(b!))
    ws = v100_ops.reserve_gemm_workspace(dev)
    x_s = torch.randn(4, 64, generator=g, device=dev, dtype=torch.bfloat16)
    y_s = torch.empty(4, 64, device=dev, dtype=torch.bfloat16)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed,
        (x_s, w16, ew_rows, ew_scalar, bias, ws, y_s),
        test_utils=("test_schema", "test_faketensor"),
    )

    # 2. bf16_unpack_fp16_embedding, bf16_linear_rowcol, bf16_linear_rowcol_f32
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
        torch.ops._attpatt_v100_ops.bf16_linear_rowcol_f32,
        (x_s, w16, ew_rows, ew_scalar, bias, 128),
        test_utils=("test_schema", "test_faketensor"),
    )

    # 3. reshape_and_cache_bf16 + decode_attn_bf16 (schema -> Tensor(a!))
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

    # 4. dlm_argmax_conf (BF16)
    logits = torch.randn(2, 512, generator=g, device=dev, dtype=torch.bfloat16)
    torch.library.opcheck(
        torch.ops._attpatt_v100_ops.dlm_argmax_conf,
        (logits, 0),
        test_utils=("test_schema", "test_faketensor"),
    )


def test_bf16_linear_rowcol_40_cuda_graphs_and_concurrent_streams():
    """P1-A: 40 captured CUDA graphs + 48 concurrent streams must have zero aliasing."""
    dev = torch.device("cuda")
    m, k, n = 256, 512, 512
    g = torch.Generator(device=dev).manual_seed(2026)
    w_bf16 = torch.randn(n, k, generator=g, device=dev, dtype=torch.bfloat16)
    w_ref = w_bf16.float()
    ws = torch.zeros(1, dtype=torch.int32, device=dev)
    ew_rows, ew_sc, _, _ = torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(
        w_bf16, ws, 15
    )
    w16 = w_bf16.view(torch.float16)
    ew_arg = ew_rows if ew_rows.numel() == n else None

    # 1. Capture 40 independent CUDA graphs on 40 distinct streams (>32 LRU cap!).
    num_graphs = 40
    streams = [torch.cuda.Stream(device=dev) for _ in range(num_graphs)]
    graphs = [torch.cuda.CUDAGraph() for _ in range(num_graphs)]
    xs = [
        torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16)
        * (0.5 + 0.05 * i)
        for i in range(num_graphs)
    ]
    refs = [(x.float() @ w_ref.t()) for x in xs]
    ys = []
    for i in range(num_graphs):
        with torch.cuda.stream(streams[i]):
            _ = torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
                xs[i], w16, ew_arg, ew_sc, None, 128
            )
        streams[i].synchronize()
        with torch.cuda.graph(graphs[i], stream=streams[i]):
            y_i = torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
                xs[i], w16, ew_arg, ew_sc, None, 128
            )
        ys.append(y_i)

    # Replay all 40 graphs concurrently across their 40 streams for 5 rounds.
    for _ in range(5):
        for y_i in ys:
            y_i.zero_()
        torch.cuda.synchronize()
        for i in range(num_graphs):
            with torch.cuda.stream(streams[i]):
                graphs[i].replay()
        torch.cuda.synchronize()
        for i in range(num_graphs):
            assert torch.isfinite(ys[i]).all(), f"Graph {i} non-finite"
            assert _cos_sim(ys[i], refs[i]) > 0.9999, (
                f"Graph {i} workspace aliasing detected"
            )

    # 2. Launch 48 concurrent non-default streams (>32 cap) without graph capture.
    num_streams = 48
    c_streams = [torch.cuda.Stream(device=dev) for _ in range(num_streams)]
    c_xs = [
        torch.randn(m, k, generator=g, device=dev, dtype=torch.bfloat16)
        * (0.25 + 0.03 * i)
        for i in range(num_streams)
    ]
    c_refs = [(x.float() @ w_ref.t()) for x in c_xs]
    c_ys = [None] * num_streams
    for _ in range(3):
        for i in range(num_streams):
            with torch.cuda.stream(c_streams[i]):
                c_ys[i] = torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
                    c_xs[i], w16, ew_arg, ew_sc, None, 128
                )
        torch.cuda.synchronize()
        for i in range(num_streams):
            assert torch.isfinite(c_ys[i]).all(), f"Stream {i} non-finite"
            assert _cos_sim(c_ys[i], c_refs[i]) > 0.9999, (
                f"Concurrent stream {i} workspace aliasing detected"
            )
