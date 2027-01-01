# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V100 native-BF16 lifecycle tests: weight reload, LoRA, mixed quant, coverage.

These guard the packed-weight contract (`weight_packed` + `weight_exp`, no
`.weight`) at the framework seams that per-op tests do not reach. Tests marked
`xfail(strict=True)` reproduce open architecture-review defects; they flip to
XPASS (and fail the suite) once the production fix lands, forcing removal of
the marker.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.attpatt_v100 import bf16 as v100_bf16

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 0)
    or not v100_bf16.bf16_ops_available(),
    reason="Requires physical V100 (sm_70) with built BF16 _attpatt_v100_ops",
)

DEV = torch.device("cuda")


class _Bf16MatmulAuditor(TorchDispatchMode):
    """Records BF16 aten GEMMs, i.e. falls through to emulated cuBLAS on sm_70."""

    _OPS = (torch.ops.aten.mm, torch.ops.aten.addmm, torch.ops.aten.bmm)

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if getattr(func, "overloadpacket", func) in self._OPS and any(
            isinstance(a, torch.Tensor) and a.is_cuda and a.dtype == torch.bfloat16
            for a in args
        ):
            self.calls.append(str(func))
        return func(*args, **(kwargs or {}))


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


@pytest.fixture
def tp1(monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.lora.layers import logits_processor as lora_lp
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe

    for mod in (lin_mod, param_mod, vpe, lora_lp):
        monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vpe.current_platform, "is_cuda", lambda: True)
    with set_current_vllm_config(VllmConfig()):
        yield


def _per_row_forcing(w: torch.Tensor) -> torch.Tensor:
    """Intra-tensor range > 2^32 makes per-tensor packing lossy -> per-row."""
    w = w.clone()
    w[0] *= 1e14
    w[1] *= 1e-2
    return w


def _packed_tied_embedding(vocab: int = 64, hidden: int = 128):
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe

    g = torch.Generator(device=DEV).manual_seed(77)
    with torch.device(DEV):
        model = nn.Module()
        model.embed_tokens = vpe.VocabParallelEmbedding(
            vocab, hidden, params_dtype=torch.bfloat16
        )
        model.lm_head = vpe.ParallelLMHead(vocab, hidden, params_dtype=torch.bfloat16)
        model.lm_head.tie_weights(model.embed_tokens)
    w = torch.randn(vocab, hidden, generator=g, device=DEV, dtype=torch.bfloat16)
    model.embed_tokens.weight.weight_loader(model.embed_tokens.weight, w)
    for mod in (model.embed_tokens, model.lm_head):
        mod.quant_method.process_weights_after_loading(mod)
    assert not hasattr(model.lm_head, "weight")
    return model


def test_layerwise_reload_coarse_to_fine_keeps_cuda_graph_valid(tp1) -> None:
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    g = torch.Generator(device=DEV).manual_seed(2029)
    with torch.device(DEV):
        model = nn.Module()
        model.lin = ReplicatedLinear(128, 64, bias=False, params_dtype=torch.bfloat16)
        record_metadata_for_reloading(model)
    w0 = torch.randn(64, 128, generator=g, device=DEV, dtype=torch.bfloat16) * 0.25
    model.lin.weight.weight_loader(model.lin.weight, w0)
    model.lin.quant_method.process_weights_after_loading(model.lin)
    assert model.lin.weight_exp.shape == (64,)
    assert model.lin.weight_exp.unique().numel() == 1
    orig_exp_ptr = model.lin.weight_exp.data_ptr()

    x_s = torch.randn(16, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    x_b = torch.randn(256, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    model.lin(x_s)
    model.lin(x_b)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_s = model.lin(x_s)[0]
        y_b = model.lin(x_b)[0]

    w1 = _per_row_forcing(w0)
    initialize_layerwise_reload(model)
    model.lin.weight.weight_loader(model.lin.weight, w1)
    finalize_layerwise_reload(model, None)
    assert model.lin.weight_exp.shape == (64,)
    assert model.lin.weight_exp.unique().numel() > 1, (
        "precondition: per-row after reload"
    )
    assert model.lin.weight_exp.data_ptr() == orig_exp_ptr

    cols = slice(1, None)
    ref_s = (x_s.float() @ w1.float().t())[:, cols]
    ref_b = (x_b.float() @ w1.float().t())[:, cols]
    assert _rel_l2(model.lin(x_s)[0][:, cols], ref_s) < 1.5e-2
    y_s.zero_()
    y_b.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert _rel_l2(y_s[:, cols], ref_s) < 1.5e-2
    assert _rel_l2(y_b[:, cols], ref_b) < 1.5e-2


def test_direct_reload_refuses_or_round_trips_packed_linear(tp1) -> None:
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.model_loader.reload.direct import (
        begin_direct_reload,
        finish_direct_reload,
        record_checkpoint_layout,
    )

    g = torch.Generator(device=DEV).manual_seed(2030)
    with torch.device(DEV):
        model = nn.Module()
        model.lin = ReplicatedLinear(128, 64, bias=False, params_dtype=torch.bfloat16)
    w0 = torch.randn(64, 128, generator=g, device=DEV, dtype=torch.bfloat16) * 0.25
    w1 = w0 * 4.0
    model.lin.weight.weight_loader(model.lin.weight, w0)
    record_checkpoint_layout(model)
    model.lin.quant_method.process_weights_after_loading(model.lin)
    assert hasattr(model.lin, "weight_packed")

    try:
        begin_direct_reload(model)
    except RuntimeError:
        return  # refusing up front is an acceptable contract
    params = dict(model.named_parameters())
    assert "lin.weight" in params, "checkpoint name unreachable after begin"
    params["lin.weight"].weight_loader(params["lin.weight"], w1)
    finish_direct_reload(model, None, DEV)
    x = torch.randn(8, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    assert _rel_l2(model.lin(x)[0], x.float() @ w1.float().t()) < 1.5e-2


def test_lora_wrappers_accept_packed_tied_embedding(tp1) -> None:
    from vllm.config.lora import LoRAConfig
    from vllm.lora.layers import VocabParallelEmbeddingWithLoRA
    from vllm.lora.utils import from_layer_logits_processor
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    model = _packed_tied_embedding()
    lora_cfg = LoRAConfig(max_lora_rank=8, max_loras=1, lora_dtype=torch.bfloat16)
    emb_lora = VocabParallelEmbeddingWithLoRA(model.embed_tokens)
    emb_lora.create_lora_weights(1, lora_cfg, None)
    from_layer_logits_processor(LogitsProcessor(64), model.lm_head, 1, lora_cfg, None)


def test_embed_tokens_as_lm_head_has_no_bf16_gemm_fallback(tp1) -> None:
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    vocab, hidden = 1024, 256
    g = torch.Generator(device=DEV).manual_seed(2031)
    with torch.device(DEV):
        emb = vpe.VocabParallelEmbedding(vocab, hidden, params_dtype=torch.bfloat16)
    w = torch.randn(vocab, hidden, generator=g, device=DEV, dtype=torch.bfloat16)
    emb.weight.weight_loader(emb.weight, w)
    emb.quant_method.process_weights_after_loading(emb)
    h = torch.randn(8, hidden, generator=g, device=DEV, dtype=torch.bfloat16)
    with _Bf16MatmulAuditor() as auditor:
        logits = LogitsProcessor(vocab)(emb, h, skip_gather=True)
    assert _rel_l2(logits, h.float() @ w.float().t()) < 1e-2
    assert auditor.calls == [], auditor.calls


def test_workspace_growth_on_other_stream_keeps_default_stream_buffer(
    monkeypatch,
) -> None:
    import gc
    import weakref

    from vllm.attpatt_v100 import ops as v100_ops

    monkeypatch.setattr(v100_ops, "_gemm_ws_f32", {})
    monkeypatch.setattr(v100_ops, "_retired", [])
    default_key = v100_ops._stream_key(DEV)
    buf = v100_ops.reserve_gemm_workspace(DEV, 1 << 20)
    alive = weakref.ref(buf)
    del buf
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        v100_ops.reserve_gemm_workspace(DEV, 1 << 22)
    gc.collect()
    assert alive() is not None, "default-stream workspace was freed"
    assert (
        v100_ops._gemm_ws_f32[default_key]
        is not v100_ops._gemm_ws_f32[(DEV.index or 0, side.cuda_stream)]
    ), "two streams now alias one workspace"


def test_mixed_quant_unquantized_layer_uses_native_bf16(tp1) -> None:
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )

    class _SkipAllConfig(QuantizationConfig):
        """Models a checkpoint whose `ignore` list covers this layer."""

        def get_name(self):
            return "skip_all_for_test"

        def get_supported_act_dtypes(self):
            return [torch.bfloat16]

        @classmethod
        def get_min_capability(cls):
            return 70

        @staticmethod
        def get_config_filenames():
            return []

        @classmethod
        def from_config(cls, config):
            return cls()

        def get_quant_method(self, layer, prefix):
            return UnquantizedLinearMethod()

    g = torch.Generator(device=DEV).manual_seed(2032)
    with torch.device(DEV):
        lin = ReplicatedLinear(
            256,
            64,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=_SkipAllConfig(),
            prefix="model.layers.0.mlp.gate",
        )
    w = torch.randn(64, 256, generator=g, device=DEV, dtype=torch.bfloat16) * 0.05
    lin.weight.weight_loader(lin.weight, w)
    lin.quant_method.process_weights_after_loading(lin)
    x = torch.randn(8, 256, generator=g, device=DEV, dtype=torch.bfloat16)
    with _Bf16MatmulAuditor() as auditor:
        y = lin(x)[0]
    assert _rel_l2(y, x.float() @ w.float().t()) < 1e-2
    assert auditor.calls == [], auditor.calls


def test_mixed_quant_gate_linear_f32_uses_native_bf16(tp1) -> None:
    """Mixed-quant GateLinear(out_dtype=fp32) uses VoltaBF16 instead of SM80 mm."""
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )

    class _SkipGateConfig(QuantizationConfig):
        def get_name(self):
            return "skip_gate_for_test"

        def get_supported_act_dtypes(self):
            return [torch.bfloat16]

        @classmethod
        def get_min_capability(cls):
            return 70

        @staticmethod
        def get_config_filenames():
            return []

        @classmethod
        def from_config(cls, config):
            return cls()

        def get_quant_method(self, layer, prefix):
            return UnquantizedLinearMethod()

    g = torch.Generator(device=DEV).manual_seed(2033)
    with torch.device(DEV):
        gate = GateLinear(
            256,
            64,
            bias=False,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            quant_config=_SkipGateConfig(),
            prefix="model.layers.0.mlp.gate",
        )
    assert isinstance(gate.quant_method, v100_bf16.VoltaBF16LinearMethod)
    assert gate.allow_cublas_router_gemm is False
    w = torch.randn(64, 256, generator=g, device=DEV, dtype=torch.bfloat16) * 0.05
    gate.weight.weight_loader(gate.weight, w)
    gate.quant_method.process_weights_after_loading(gate)
    x = torch.randn(8, 256, generator=g, device=DEV, dtype=torch.bfloat16)
    with _Bf16MatmulAuditor() as auditor:
        y = gate(x)[0]
    assert y.dtype == torch.float32
    assert _rel_l2(y, x.float() @ w.float().t()) < 5e-3
    assert auditor.calls == [], auditor.calls


def test_layerwise_reload_moe_coarse_to_fine_keeps_cuda_graph_valid(tp1) -> None:
    """MoE w13/w2 fixed [E, R] weight_exp keeps CUDA Graph replay exact on reload."""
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

    init_workspace_manager(DEV)
    e, k, inter, topk = 8, 128, 64, 2
    moe_cfg = FusedMoEConfig(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=inter,
        num_local_experts=e,
        num_logical_experts=e,
        activation=MoEActivation.SILU,
        device=DEV,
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
    with torch.device(DEV):
        model = nn.Module()
        layer = nn.Module()
        layer.quant_method = method
        layer.layer_name = "model.layers.0.mlp.experts"
        layer.top_k = topk
        layer.activation = MoEActivation.SILU
        layer.apply_router_weight_on_input = False
        layer.global_num_experts = e
        layer.expert_map = None
        method.create_weights(
            layer,
            e,
            k,
            inter,
            torch.bfloat16,
            weight_loader=default_weight_loader,
        )
        model.experts = layer
        record_metadata_for_reloading(model)

    g = torch.Generator(device=DEV).manual_seed(2034)
    w13_0 = torch.randn(e, 2 * inter, k, generator=g, device=DEV, dtype=torch.bfloat16)
    w2_0 = torch.randn(e, k, inter, generator=g, device=DEV, dtype=torch.bfloat16)
    w13_0 *= 0.1
    w2_0 *= 0.1
    layer.w13_weight.weight_loader(layer.w13_weight, w13_0)
    layer.w2_weight.weight_loader(layer.w2_weight, w2_0)
    method.process_weights_after_loading(layer)

    assert layer.w13_weight_exp.shape == (e, 2 * inter)
    assert layer.w2_weight_exp.shape == (e, k)
    ew13_ptr = layer.w13_weight_exp.data_ptr()
    ew2_ptr = layer.w2_weight_exp.data_ptr()

    x = torch.randn(4, k, generator=g, device=DEV, dtype=torch.bfloat16) * 0.25
    topk_ids = torch.tensor(
        [[0, 1], [1, 2], [2, 3], [0, 4]], dtype=torch.int32, device=DEV
    )
    topk_w = torch.full((4, topk), 0.5, dtype=torch.float32, device=DEV)
    _ = method.apply(layer, x, topk_w, topk_ids, None, None)
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        y_cg = method.apply(layer, x, topk_w, topk_ids, None, None)

    w13_1 = w13_0.clone()
    w13_1[0, 0] *= 1e14
    w13_1[0, 1] *= 1e-2
    w2_1 = w2_0.clone() * 4.0
    w2_1[1, 0] *= 1e14
    w2_1[1, 1] *= 1e-2

    initialize_layerwise_reload(model)
    layer.w13_weight.weight_loader(layer.w13_weight, w13_1)
    layer.w2_weight.weight_loader(layer.w2_weight, w2_1)
    finalize_layerwise_reload(model, None)

    assert layer.w13_weight_exp.shape == (e, 2 * inter)
    assert layer.w2_weight_exp.shape == (e, k)
    assert layer.w13_weight_exp.data_ptr() == ew13_ptr
    assert layer.w2_weight_exp.data_ptr() == ew2_ptr

    y_eager = method.apply(layer, x, topk_w, topk_ids, None, None)
    y_cg.zero_()
    cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_cg.view(torch.uint16), y_eager.view(torch.uint16))


def test_audit_dedup_strict_mode_and_clear_caches(tp1, monkeypatch) -> None:
    """Audit deduplicates reloads; STRICT raises on lossy pack; clear_caches works."""
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    v100_bf16.reset_packing_audit()
    g = torch.Generator(device=DEV).manual_seed(2035)
    with torch.device(DEV):
        model = nn.Module()
        model.lin = ReplicatedLinear(
            128, 64, bias=False, params_dtype=torch.bfloat16, prefix="audit.lin"
        )
        record_metadata_for_reloading(model)
    w0 = torch.randn(64, 128, generator=g, device=DEV, dtype=torch.bfloat16) * 0.25
    model.lin.weight.weight_loader(model.lin.weight, w0)
    model.lin.quant_method.process_weights_after_loading(model.lin)
    assert v100_bf16.get_packing_audit_summary()["total_layers"] == 1

    # Reload same layer twice -> still 1 layer in audit (deduplicated).
    for _ in range(2):
        initialize_layerwise_reload(model)
        model.lin.weight.weight_loader(model.lin.weight, w0 * 2.0)
        finalize_layerwise_reload(model, None)
    summary = v100_bf16.get_packing_audit_summary()
    assert summary["total_layers"] == 1
    assert len(summary["layers"]) == 1

    # ATTPATT_V100_BF16_STRICT=1 must raise RuntimeError when a row has intra-row loss.
    monkeypatch.setenv("ATTPATT_V100_BF16_STRICT", "1")
    with torch.device(DEV):
        bad_lin = ReplicatedLinear(
            128, 16, bias=False, params_dtype=torch.bfloat16, prefix="audit.bad"
        )
    w_lossy = torch.zeros(16, 128, device=DEV, dtype=torch.bfloat16)
    w_lossy[0, 0] = 1e20
    w_lossy[0, 1] = 1e-20
    bad_lin.weight.weight_loader(bad_lin.weight, w_lossy)
    with pytest.raises(RuntimeError, match="ATTPATT_V100_BF16_STRICT"):
        bad_lin.quant_method.process_weights_after_loading(bad_lin)

    # clear_caches clears Python stream stores and C++ BF16 FP32 scratch cleanly.
    x = torch.randn(256, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    _ = model.lin(x)[0]
    v100_ops.clear_caches()
    assert len(v100_ops._gemm_ws_f32) == 0
    assert len(v100_ops._retired) == 0


def test_mm_encoder_attention_d128_bf16_routes_to_v100_bidir(
    tp1, monkeypatch
) -> None:
    """MMEncoderAttention D=128 BF16 on SM70 routes to bidir_attn_d128_bf16."""
    import torch.nn.functional as F

    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.model_executor.layers.attention.mm_encoder_attention import (
        MMEncoderAttention,
    )

    calls: list[int] = []
    orig_bidir = v100_ops.bidir_attn_d128_bf16

    def _spy(*args, **kwargs):
        calls.append(1)
        return orig_bidir(*args, **kwargs)

    monkeypatch.setattr(v100_ops, "bidir_attn_d128_bf16", _spy)
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        attn = MMEncoderAttention(num_heads=16, head_size=128).to(DEV)
    finally:
        torch.set_default_dtype(prev_dt)

    g = torch.Generator(device=DEV).manual_seed(2036)
    # 1) Uniform batched 4D input (cu_seqlens=None)
    q = torch.randn(2, 64, 16, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(2, 64, 16, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    v = torch.randn(2, 64, 16, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    out = attn.forward_cuda(q, k, v)
    assert len(calls) == 1
    ref = F.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
        scale=attn.scale,
    ).transpose(1, 2)
    assert _rel_l2(out, ref) < 1e-2

    # 2) Packed varlen 3D input (cu_seqlens != None)
    q_var = torch.randn(1, 96, 16 * 128, generator=g, device=DEV, dtype=torch.bfloat16)
    k_var = torch.randn(1, 96, 16 * 128, generator=g, device=DEV, dtype=torch.bfloat16)
    v_var = torch.randn(1, 96, 16 * 128, generator=g, device=DEV, dtype=torch.bfloat16)
    cu = torch.tensor([0, 32, 96], dtype=torch.int32, device=DEV)
    out_var = attn.forward_cuda(q_var, k_var, v_var, cu_seqlens=cu)
    assert len(calls) == 2
    out_v4 = out_var.view(1, 96, 16, 128)
    for s0, s1 in ((0, 32), (32, 96)):
        q_i = q_var[:, s0:s1].view(1, s1 - s0, 16, 128).float().transpose(1, 2)
        k_i = k_var[:, s0:s1].view(1, s1 - s0, 16, 128).float().transpose(1, 2)
        v_i = v_var[:, s0:s1].view(1, s1 - s0, 16, 128).float().transpose(1, 2)
        ref_i = F.scaled_dot_product_attention(
            q_i, k_i, v_i, scale=attn.scale
        ).transpose(1, 2)
        assert _rel_l2(out_v4[:, s0:s1], ref_i) < 1e-2
