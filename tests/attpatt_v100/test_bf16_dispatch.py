# SPDX-License-Identifier: Apache-2.0
"""CPU behavioral tests for SM70 native BF16 execution methods and routing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

pytestmark = pytest.mark.cpu


@pytest.fixture(autouse=True)
def _stub_c_stable_libtorch(monkeypatch) -> None:
    import sys
    import types

    if "vllm._C_stable_libtorch" not in sys.modules:
        try:
            import vllm._C_stable_libtorch  # noqa: F401
        except (ImportError, OSError):
            monkeypatch.setitem(
                sys.modules,
                "vllm._C_stable_libtorch",
                types.ModuleType("vllm._C_stable_libtorch"),
            )


def _enable_v100_bf16(monkeypatch, *, enabled: bool = True) -> None:
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.attpatt_v100 import ops as v100_ops

    monkeypatch.setenv("ATTPATT_V100_BF16", "1" if enabled else "0")
    monkeypatch.setattr(v100_ops, "is_sm70", lambda dev=None: True)
    monkeypatch.setattr(v100_ops, "available", lambda: enabled)
    monkeypatch.setattr(v100_bf16, "bf16_ops_available", lambda: enabled)
    monkeypatch.setattr(v100_bf16, "bf16_moe_ops_available", lambda: enabled)


def test_v100_bf16_enabled_and_cuda_platform_gates(monkeypatch) -> None:
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.platforms.cuda import CudaPlatformBase
    from vllm.platforms.interface import DeviceCapability

    _enable_v100_bf16(monkeypatch, enabled=True)
    assert v100_bf16.v100_bf16_enabled((7, 0)) is True
    assert v100_bf16.v100_bf16_enabled((7, 5)) is False
    assert v100_bf16.v100_bf16_enabled((8, 0)) is False

    # Rollback via ATTPATT_V100_BF16=0 disables SM70 BF16 immediately.
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert v100_bf16.v100_bf16_enabled((7, 0)) is False

    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    plat = CudaPlatformBase()
    monkeypatch.setattr(
        CudaPlatformBase,
        "has_device_capability",
        classmethod(lambda cls, c: int(c) <= 70),
    )
    monkeypatch.setattr(
        CudaPlatformBase,
        "get_device_capability",
        classmethod(lambda cls, i=0: DeviceCapability(7, 0)),
    )
    monkeypatch.setattr(
        CudaPlatformBase, "get_device_name", classmethod(lambda cls, i=0: "Tesla V100")
    )
    assert torch.bfloat16 in plat.supported_dtypes
    CudaPlatformBase.check_if_supports_dtype(torch.bfloat16)

    # Auto-switches compilation backend to eager & disables custom AR for SM70 BF16.
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(
            backend="", use_inductor_graph_partition=True
        ),
        parallel_config=SimpleNamespace(disable_custom_all_reduce=False),
    )
    CudaPlatformBase.apply_config_platform_defaults(cfg)
    assert cfg.compilation_config.backend == "eager"
    assert cfg.compilation_config.use_inductor_graph_partition is False
    assert cfg.parallel_config.disable_custom_all_reduce is True

    # Rollback: ATTPATT_V100_BF16=0 restores stock FP16-only SM70 gate.
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert torch.bfloat16 not in plat.supported_dtypes
    with pytest.raises(ValueError, match="Bfloat16 is only supported"):
        CudaPlatformBase.check_if_supports_dtype(torch.bfloat16)


def test_linear_method_selection_and_no_type_lie(monkeypatch) -> None:
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod

    _enable_v100_bf16(monkeypatch, enabled=True)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    layer = lin_mod.ReplicatedLinear(64, 32, bias=False, params_dtype=torch.bfloat16)
    assert isinstance(layer.quant_method, v100_bf16.VoltaBF16LinearMethod)
    assert isinstance(layer.quant_method, lin_mod.LinearMethodBase)
    assert not isinstance(layer.quant_method, lin_mod.UnquantizedLinearMethod)
    assert layer.quant_method.supports_pre_processed_weights is False
    assert layer.quant_config is None
    assert hasattr(layer, "weight") and layer.weight.dtype == torch.bfloat16

    # Non-BF16 and _cpu_skip_gemm_dispatch stay UnquantizedLinearMethod.
    fp16_layer = lin_mod.ReplicatedLinear(
        64, 32, bias=False, params_dtype=torch.float16
    )
    assert isinstance(fp16_layer.quant_method, lin_mod.UnquantizedLinearMethod)
    skip_stub = SimpleNamespace(_cpu_skip_gemm_dispatch=True)
    assert v100_bf16.maybe_volta_bf16_linear_method(skip_stub, torch.bfloat16) is None

    # Rollback ATTPATT_V100_BF16=0 -> UnquantizedLinearMethod.
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    rb = lin_mod.ReplicatedLinear(64, 32, bias=False, params_dtype=torch.bfloat16)
    assert isinstance(rb.quant_method, lin_mod.UnquantizedLinearMethod)


def test_gate_linear_disables_sm80_cublas_tier_with_zero_patches(monkeypatch) -> None:
    """GateLinear uses VoltaBF16LinearMethod so Tier-6 torch.mm(f32) is off."""
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    _enable_v100_bf16(monkeypatch, enabled=True)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    gate = GateLinear(
        128, 32, bias=False, out_dtype=torch.float32, params_dtype=torch.bfloat16
    )
    assert isinstance(gate.quant_method, v100_bf16.VoltaBF16LinearMethod)
    assert gate.is_unquantized is False
    assert gate.allow_cublas_router_gemm is False

    # Deferred set_out_dtype(float32) also keeps Tier-6 off.
    gate2 = GateLinear(128, 32, bias=False, params_dtype=torch.bfloat16)
    gate2.set_out_dtype(torch.float32)
    assert gate2.allow_cublas_router_gemm is False

    # force_fp32_compute promotes params_dtype to float32 -> UnquantizedLinearMethod.
    gate_f32 = GateLinear(
        128, 32, bias=False, force_fp32_compute=True, params_dtype=torch.bfloat16
    )
    assert isinstance(gate_f32.quant_method, lin_mod.UnquantizedLinearMethod)
    assert gate_f32.weight.dtype == torch.float32

    # Pre-PWAL GateLinear(out_dtype=float32) must also compute true FP32.
    torch.manual_seed(7)
    gate.weight.data.copy_(torch.randn(32, 128, dtype=torch.bfloat16))
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    y_pre, _ = gate(x)
    assert not hasattr(gate, "weight_packed")
    assert y_pre.dtype == torch.float32
    assert torch.allclose(
        y_pre, torch.nn.functional.linear(x.float(), gate.weight.float()), atol=1e-5
    )


def test_replicated_linear_get_and_maybe_dequant_weights(monkeypatch) -> None:
    """ReplicatedLinear exposes input_size_per_partition for quant_utils."""
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_and_maybe_dequant_weights,
    )

    _enable_v100_bf16(monkeypatch, enabled=True)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    layer = lin_mod.ReplicatedLinear(16, 8, bias=False, params_dtype=torch.bfloat16)
    assert layer.input_size_per_partition == 16
    w_ref = torch.randn(8, 16, dtype=torch.bfloat16)
    layer.weight.data.copy_(w_ref)
    dq = get_and_maybe_dequant_weights(layer, out_dtype=torch.bfloat16)
    assert dq.dtype == torch.bfloat16 and torch.equal(
        dq.view(torch.uint16), w_ref.view(torch.uint16)
    )


def test_embedding_method_all_bf16_except_ple_and_lora(monkeypatch) -> None:
    """All unquantized BF16 VocabParallelEmbedding use VoltaBF16 except PLE & LoRA."""
    import vllm.config as vllm_cfg
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe

    _enable_v100_bf16(monkeypatch, enabled=True)
    monkeypatch.setattr(vpe, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vpe, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vpe.current_platform, "is_cuda", lambda: True)

    monkeypatch.setattr(
        vllm_cfg,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(lora_config=None),
    )
    embed = vpe.VocabParallelEmbedding(
        128, 64, params_dtype=torch.bfloat16, prefix="model.embed_tokens"
    )
    ple = vpe.VocabParallelEmbedding(
        128, 32, params_dtype=torch.bfloat16, prefix="model.embed_tokens_per_layer"
    )
    lm_head = vpe.ParallelLMHead(
        128, 64, params_dtype=torch.bfloat16, prefix="lm_head"
    )

    # Standard embed_tokens & lm_head both use VoltaBF16EmbeddingMethod.
    assert isinstance(embed.quant_method, v100_bf16.VoltaBF16EmbeddingMethod)
    assert isinstance(lm_head.quant_method, v100_bf16.VoltaBF16EmbeddingMethod)
    assert embed.use_fused_embedding is False
    assert lm_head.use_fused_embedding is False
    # Pure-lookup PLE table stays UnquantizedEmbeddingMethod.
    assert isinstance(ple.quant_method, vpe.UnquantizedEmbeddingMethod)
    assert ple.use_fused_embedding is True

    # Tying shares weight, propagates quant_method, and keeps fused TP disabled.
    lm_head.tie_weights(embed)
    assert lm_head.weight is embed.weight
    assert embed.quant_method is lm_head.quant_method
    assert embed.use_fused_embedding is False
    assert lm_head._volta_bf16_tied_embed() is embed

    # When LoRA is enabled, embeddings stay unpacked (.weight preserved) while
    # Linear layers remain packed with VoltaBF16LinearMethod.
    monkeypatch.setattr(
        vllm_cfg,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(lora_config=SimpleNamespace(max_lora_rank=8)),
    )
    emb_lora = vpe.VocabParallelEmbedding(
        128, 64, params_dtype=torch.bfloat16, prefix="model.embed_tokens"
    )
    lm_lora = vpe.ParallelLMHead(
        128, 64, params_dtype=torch.bfloat16, prefix="lm_head"
    )
    lin_lora = lin_mod.ReplicatedLinear(
        64, 32, bias=False, params_dtype=torch.bfloat16
    )
    assert isinstance(emb_lora.quant_method, vpe.UnquantizedEmbeddingMethod)
    assert isinstance(lm_lora.quant_method, vpe.UnquantizedEmbeddingMethod)
    assert isinstance(lin_lora.quant_method, v100_bf16.VoltaBF16LinearMethod)


def test_mla_and_quant_utils_work_with_zero_patches(monkeypatch) -> None:
    """Deleted .weight + weight_packed works with unmodified MLA & quant_utils."""
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.model_executor.layers.attention.mla_attention import (
        _get_kv_b_proj_input_dtype,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_and_maybe_dequant_weights,
    )

    layer = nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.input_size_per_partition = 8
    layer.quant_method = v100_bf16.VoltaBF16LinearMethod()
    w_ref = torch.randn(12, 8, dtype=torch.bfloat16)
    # Simulate post-pack state: weight deleted, weight_packed + weight_exp registered.
    w16 = torch.ldexp(w_ref.float(), torch.tensor(10)).to(torch.float16)
    ew = torch.tensor([-10], dtype=torch.int16)
    layer.register_parameter("weight_packed", nn.Parameter(w16, requires_grad=False))
    layer.register_buffer("weight_exp", ew, persistent=True)

    assert not hasattr(layer, "weight")
    assert _get_kv_b_proj_input_dtype(layer, use_fp8_prefill=False) == torch.bfloat16

    # CPU dequantize_weight & unmodified get_and_maybe_dequant_weights (eye path).
    dq_direct = layer.quant_method.dequantize_weight(layer)
    assert dq_direct.dtype == torch.bfloat16
    assert torch.equal(dq_direct.view(torch.uint16), w_ref.view(torch.uint16))

    monkeypatch.setattr(
        layer.quant_method,
        "apply",
        lambda lyr, x, bias=None: (
            x @ lyr.quant_method.dequantize_weight(lyr).to(x.dtype).t()
        ),
    )
    dq_mla = get_and_maybe_dequant_weights(layer, out_dtype=torch.float32)
    assert dq_mla.dtype == torch.float32
    assert torch.allclose(dq_mla, w_ref.float(), atol=1e-6)


def test_logits_processor_uses_apply_f32() -> None:
    """LogitsProcessor._apply_head delegates head_dtype=f32 via apply_f32."""
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    calls: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    class _FakeMethod:
        def apply_f32(self, layer, x, bias=None):
            calls.append((x, bias))
            return torch.ones(x.shape[0], 16, dtype=torch.float32)

    lp = LogitsProcessor.__new__(LogitsProcessor)
    nn.Module.__init__(lp)
    lp.head_dtype = torch.float32
    lm_head = SimpleNamespace(quant_method=_FakeMethod())
    x = torch.zeros(3, 8, dtype=torch.bfloat16)
    out = lp._apply_head(lm_head, x, None)
    assert len(calls) == 1
    assert out.dtype == torch.float32 and out.shape == (3, 16)


def test_moe_method_eligibility_and_experts_fail_loudly(monkeypatch) -> None:
    """Static MoE selection checks invariants; VoltaBF16Experts never OOM-dequants."""
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP,
    )

    _enable_v100_bf16(monkeypatch, enabled=True)
    monkeypatch.setattr(v100_ops, "moe_bf16_enabled", lambda dev=None: True)

    def _cfg(**ov):
        base = dict(
            in_dtype=torch.bfloat16,
            num_local_experts=32,
            hidden_dim=512,
            intermediate_size_per_partition=256,
            activation=MoEActivation.SILU,
            has_bias=False,
            is_lora_enabled=False,
            is_act_and_mul=True,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            activation_situ_beta=None,
            activation_situ_linear_beta=None,
            activation_format=FusedMoEActivationFormat.Standard,
            moe_parallel_config=SimpleNamespace(enable_eplb=False),
        )
        base.update(ov)
        return SimpleNamespace(**base)

    assert v100_bf16.moe_bf16_layer_eligible(_cfg(), torch.bfloat16) is True
    assert (
        v100_bf16.moe_bf16_layer_eligible(
            _cfg(activation=MoEActivation.GELU_TANH), torch.bfloat16
        )
        is True
    )
    # Reject invalid configs statically at selection time.
    for bad in (
        dict(in_dtype=torch.float16),
        dict(num_local_experts=513),
        dict(hidden_dim=510),
        dict(intermediate_size_per_partition=254),
        dict(activation=MoEActivation.RELU2),
        dict(has_bias=True),
        dict(is_lora_enabled=True),
        dict(is_act_and_mul=False),
        dict(moe_parallel_config=SimpleNamespace(enable_eplb=True)),
        dict(activation_format=FusedMoEActivationFormat.BatchedExperts),
    ):
        assert v100_bf16.moe_bf16_layer_eligible(_cfg(**bad), torch.bfloat16) is False
    assert (
        v100_bf16.moe_bf16_layer_eligible(
            _cfg(), torch.bfloat16, layer=SimpleNamespace(swiglu_limit=7.0)
        )
        is False
    )
    assert (
        v100_bf16.moe_bf16_layer_eligible(
            _cfg(),
            torch.bfloat16,
            layer=SimpleNamespace(apply_router_weight_on_input=True),
        )
        is False
    )

    method = v100_bf16.maybe_volta_bf16_moe_method(_cfg(), torch.bfloat16)
    assert isinstance(method, v100_bf16.VoltaBF16FusedMoEMethod)
    assert method.supports_pre_processed_weights is False
    assert method.supports_eplb is False

    experts = v100_bf16.VoltaBF16Experts(_cfg(), FusedMoEQuantConfig.make())
    assert isinstance(
        experts.finalize_weight_and_reduce_impl(), TopKWeightAndReduceNoOP
    )
    z = torch.zeros(2, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="runtime invariant"):
        experts.apply(
            z,
            z,
            z,
            z,
            z,
            z,
            MoEActivation.SILU,
            32,
            None,
            None,
            None,
            z,
            z,
            None,
            apply_router_weight_on_input=True,
        )


def test_triton_attn_unified_routing_and_kv_cache_gate(monkeypatch) -> None:
    """Unified BF16/FP16 dispatch predicates & reshape_and_cache_flash BF16 gate."""
    from vllm.attpatt_v100 import dispatch as d
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.ops import triton_reshape_and_cache_flash as rcf

    _enable_v100_bf16(monkeypatch, enabled=True)
    monkeypatch.setattr(rcf.current_platform, "has_device_capability", lambda c: False)
    monkeypatch.setattr(rcf.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(rcf.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        rcf.current_platform, "get_device_capability", lambda: DeviceCapability(7, 0)
    )
    assert rcf._is_supported_kv_cache_dtype("bfloat16") is True
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert rcf._is_supported_kv_cache_dtype("bfloat16") is False

    # Unified call_ok / decode_attn_route / bf16_prefill_ok / bf16_bidir_ok.
    assert (
        d.call_ok(
            kv_fp16=False,
            kv_bf16=True,
            output_scale=None,
            mm_prefix=None,
            rswa=None,
        )
        is True
    )
    assert (
        d.call_ok(
            kv_fp16=True,
            kv_bf16=False,
            output_scale=None,
            mm_prefix=None,
            rswa=None,
        )
        is True
    )
    assert (
        d.call_ok(
            kv_fp16=False,
            kv_bf16=False,
            output_scale=None,
            mm_prefix=None,
            rswa=None,
        )
        is False
    )
    assert (
        v100_ops.decode_attn_route(
            num_q_heads=16, num_kv_heads=2, head_dim=128, is_bf16=True
        )
        == "cuda_aot"
    )
    assert (
        v100_ops.decode_attn_route(
            num_q_heads=32, num_kv_heads=2, head_dim=128, is_bf16=True
        )
        == "stock_triton"
    )
    assert (
        d.bf16_prefill_ok(
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            sliding_window=(-1, -1),
            softcap=0,
            alibi=False,
            sinks=False,
            causal=True,
            max_query_len=2,
        )
        is True
    )
    assert (
        d.bf16_bidir_ok(
            num_q_heads=28,
            num_kv_heads=4,
            head_dim=128,
            sliding_window=(-1, -1),
            softcap=0,
            alibi=False,
            sinks=False,
        )
        is True
    )


def test_r3b_low_prec_hook_gate_and_prepacked_tp_allreduce(monkeypatch) -> None:
    """R3B rollback switches, dtype gates, and TP=2 RowParallel all-reduce."""
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.attpatt_v100 import ops as v100_ops

    _enable_v100_bf16(monkeypatch, enabled=True)
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.float16) is True
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.bfloat16) is True
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.float32) is False

    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.float16) is True
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.bfloat16) is False
    monkeypatch.setenv("ATTPATT_V100_BF16", "1")

    # Verify apply_prepacked_row_linear preserves TP all-reduce & rank-0 bias.
    calls: list[tuple[torch.Tensor | None, str]] = []

    class _FakeQM:
        def apply_prepacked(self, layer, x16, ex, bias=None):
            calls.append((bias, "apply_prepacked"))
            return torch.ones((x16.shape[0], 16), dtype=torch.bfloat16)

    import vllm.distributed as dist_mod

    ar_calls: list[torch.Tensor] = []
    monkeypatch.setattr(
        dist_mod,
        "tensor_model_parallel_all_reduce",
        lambda t: (ar_calls.append(t), t * 2)[1],
    )

    bias_t = torch.ones(16, dtype=torch.bfloat16)
    x16 = torch.zeros(4, 8, dtype=torch.float16)
    ex = torch.zeros(4, dtype=torch.int16)

    # TP=2, rank=0, reduce_results=True -> bias passed & all_reduce called.
    row_r0 = SimpleNamespace(
        tp_rank=0,
        tp_size=2,
        skip_bias_add=False,
        reduce_results=True,
        bias=bias_t,
        quant_method=_FakeQM(),
    )
    out0 = v100_bf16.apply_prepacked_row_linear(row_r0, x16, ex)
    assert calls[-1][0] is bias_t and len(ar_calls) == 1
    assert float(out0[0, 0]) == 2.0

    # TP=2, rank=1, reduce_results=True -> bias suppressed (None) & all_reduce called.
    row_r1 = SimpleNamespace(
        tp_rank=1,
        tp_size=2,
        skip_bias_add=False,
        reduce_results=True,
        bias=bias_t,
        quant_method=_FakeQM(),
    )
    _ = v100_bf16.apply_prepacked_row_linear(row_r1, x16, ex)
    assert calls[-1][0] is None and len(ar_calls) == 2

    # TP=2, reduce_results=False -> no all_reduce.
    row_no_ar = SimpleNamespace(
        tp_rank=0,
        tp_size=2,
        skip_bias_add=False,
        reduce_results=False,
        bias=None,
        quant_method=_FakeQM(),
    )
    out_no_ar = v100_bf16.apply_prepacked_row_linear(row_no_ar, x16, ex)
    assert len(ar_calls) == 2 and float(out_no_ar[0, 0]) == 1.0

    # ATTPATT_V100_BF16=0 disables apply_bf16_fused_mlp immediately.
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    monkeypatch.setattr(v100_ops, "fused_mlp_enabled", lambda dev=None: True)
    assert (
        v100_bf16.apply_bf16_fused_mlp(
            SimpleNamespace(), SimpleNamespace(), torch.zeros(2, 8), 0
        )
        is None
    )


def test_r3_bf16_qkv_clone_and_mlp_guard_order_cpu(monkeypatch) -> None:
    """CPU check: maybe_bf16_norm_pack_for_qkv clones x; MLP checks guards first."""
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod

    _enable_v100_bf16(monkeypatch, enabled=True)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    qkv = lin_mod.QKVParallelLinear(
        16, 8, 2, 1, bias=False, params_dtype=torch.bfloat16
    )
    qkv.register_parameter(
        "weight_packed", nn.Parameter(torch.zeros(32, 16, dtype=torch.float16), False)
    )
    qkv.register_buffer("weight_exp", torch.zeros(1, dtype=torch.int16))
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    monkeypatch.setattr(
        v100_bf16,
        "rmsnorm_pack_bf16",
        lambda ln, inp, unit_offset=False: (
            torch.zeros(4, 16, dtype=torch.float16),
            torch.zeros(4, dtype=torch.int16),
        ),
    )
    res_pack = v100_bf16.maybe_bf16_norm_pack_for_qkv(object(), qkv, x, None)
    assert res_pack is not None
    _, residual = res_pack
    assert residual.data_ptr() != x.data_ptr()
    assert torch.equal(residual.view(torch.uint16), x.view(torch.uint16))

    # Forward hook on qkv_proj must return None.
    h_qkv = qkv.register_forward_hook(lambda m, i, o: o)
    try:
        assert v100_bf16.maybe_bf16_norm_pack_for_qkv(object(), qkv, x, None) is None
    finally:
        h_qkv.remove()

    # apply_bf16_norm_pack_mlp must NOT call add_rmsnorm_pack_bf16 if disabled.
    called = []
    monkeypatch.setattr(
        v100_bf16,
        "add_rmsnorm_pack_bf16",
        lambda *a, **kw: (called.append(True), None)[1],
    )
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert (
        v100_bf16.apply_bf16_norm_pack_mlp(
            object(), SimpleNamespace(), x, x.clone(), act_type=0
        )
        is None
    )
    assert called == []


def test_ops_available_reload_clears_cached_moe_bf16_op(monkeypatch) -> None:
    """P2-3: Reloading ops.available() must clear _c_moe_decode_bf16_packed."""
    from vllm.attpatt_v100 import ops as v100_ops

    # Default reload path
    sentinel = object()
    monkeypatch.setattr(v100_ops, "_c_moe_decode_bf16_packed", sentinel)
    monkeypatch.setattr(v100_ops, "_loaded", None)
    monkeypatch.delenv("ATTPATT_V100_OPS_SO", raising=False)
    v100_ops.available()
    assert v100_ops._c_moe_decode_bf16_packed is None

    # ATTPATT_V100_OPS_SO override reload path
    monkeypatch.setattr(v100_ops, "_c_moe_decode_bf16_packed", sentinel)
    monkeypatch.setattr(v100_ops, "_loaded", None)
    monkeypatch.setenv("ATTPATT_V100_OPS_SO", "/nonexistent/libattpatt_v100_ops.so")
    assert v100_ops.available() is False
    assert v100_ops._c_moe_decode_bf16_packed is None


def test_ops_extension_import_failure_is_reported(monkeypatch, capsys) -> None:
    import sys

    from vllm.attpatt_v100 import ops as v100_ops

    monkeypatch.delenv("ATTPATT_V100_OPS_SO", raising=False)
    for name in ("_loaded", "_c_moe_decode_bf16_packed", "_has_moe_decode_bf16"):
        monkeypatch.setattr(v100_ops, name, getattr(v100_ops, name))
    monkeypatch.setattr(v100_ops, "_loaded", None)
    monkeypatch.setitem(sys.modules, "vllm._attpatt_v100_ops_C", None)

    assert v100_ops.available() is False
    assert "_attpatt_v100_ops_C" in capsys.readouterr().err


def test_mla_decode_max_workspace_floats_peak_cpu() -> None:
    """mla_decode_max_workspace_floats finds global non-monotonic peak over b<=max_B."""
    from vllm.attpatt_v100 import ops as v100_ops

    assert v100_ops.mla_decode_workspace_floats(256, 128, 0) == 0
    assert v100_ops.mla_decode_workspace_floats(1, 128, 0) == 2_105_344
    assert v100_ops.mla_decode_workspace_floats(39, 128, 0) == 5_131_776
    assert v100_ops.mla_decode_max_workspace_floats(256, 128, 0) == 5_131_776
    assert v100_ops.mla_decode_max_workspace_floats(1, 128, 0) == 2_105_344
    assert v100_ops.mla_decode_max_workspace_floats(0, 128, 0) == 0


def test_r5_bf16_gdn_and_qwen2_moe_mlp_dispatch_cpu(monkeypatch) -> None:
    """CPU check: BF16 GDN dtype gating, rollback, and Qwen2MoeMLP fused wiring."""
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.model_executor.models import qwen2_moe as q2m_mod

    _enable_v100_bf16(monkeypatch, enabled=True)
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.float16) is True
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.bfloat16) is True
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.float32) is False

    # Rollback ATTPATT_V100_BF16=0 disables BF16 GDN while keeping FP16 active.
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.bfloat16) is False
    assert v100_bf16.sm70_low_prec_dtype_ok(torch.float16) is True

    # Qwen2MoeMLP imports _v100_bf16 and delegates BF16 path via apply_bf16_fused_mlp.
    assert hasattr(q2m_mod, "_v100_bf16")


@pytest.mark.parametrize("use_fused_mlp", [False, True])
def test_qwen3_next_layer0_residual_none_no_inplace_mutation(
    use_fused_mlp: bool, monkeypatch
) -> None:
    """P0-2: Layer-0 residual=None clones on V100 BF16; skips clone on non-V100."""
    from vllm.attpatt_v100 import bf16 as v100_bf16
    from vllm.model_executor.models import qwen3_next as q3n_mod

    _enable_v100_bf16(monkeypatch, enabled=True)
    layer = q3n_mod.Qwen3NextDecoderLayer.__new__(q3n_mod.Qwen3NextDecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_type = "full_attention"
    layer.use_attn_reduce_scatter_for_moe = False
    layer.layer_scale = False
    layer.input_layernorm = lambda x: x * 0.5
    layer.self_attn = lambda hidden_states, positions: hidden_states + 1.0

    def _inplace_post_ln(x: torch.Tensor, residual: torch.Tensor):
        residual.add_(x)
        return residual * 0.5, residual

    layer.post_attention_layernorm = _inplace_post_ln
    if use_fused_mlp:
        mlp = q3n_mod.Qwen3NextMLP.__new__(q3n_mod.Qwen3NextMLP)
        nn.Module.__init__(mlp)
        mlp.expert_gate = None
        layer.mlp = mlp

        def _fake_fused_mlp(ln, m, x, residual, act_type, *, unit_offset=False):
            residual.add_(x)
            return residual * 0.25

        monkeypatch.setattr(v100_bf16, "apply_bf16_norm_pack_mlp", _fake_fused_mlp)
    else:
        layer.mlp = lambda x: x * 0.25
        monkeypatch.setattr(
            v100_bf16, "apply_bf16_norm_pack_mlp", lambda *a, **kw: None
        )

    inputs_embeds = torch.randn(4, 16, dtype=torch.bfloat16)
    aux0 = inputs_embeds
    orig_bits = inputs_embeds.view(torch.uint16).clone()
    positions = torch.arange(4, dtype=torch.int64)

    _, out_res = layer(
        hidden_states=inputs_embeds, residual=None, positions=positions
    )
    assert out_res.data_ptr() != inputs_embeds.data_ptr()
    assert torch.equal(inputs_embeds.view(torch.uint16), orig_bits)
    assert torch.equal(aux0.view(torch.uint16), orig_bits)

    # When V100 BF16 is disabled (e.g. non-SM70 or FP16), do not clone residual.
    if not use_fused_mlp:
        monkeypatch.setenv("ATTPATT_V100_BF16", "0")
        layer.post_attention_layernorm = lambda x, r: (x, r)
        inp2 = torch.randn(4, 16, dtype=torch.bfloat16)
        _, out_res2 = layer(hidden_states=inp2, residual=None, positions=positions)
        assert out_res2.data_ptr() == inp2.data_ptr()


def test_gdn_chunk_prefill_misaligned_initial_state_guard_cpu(monkeypatch) -> None:
    """P0-3: chunk_gated_delta_rule_fwd must guard misaligned initial_state."""
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.third_party.flash_linear_attention.ops import chunk as chunk_mod

    _enable_v100_bf16(monkeypatch, enabled=True)
    monkeypatch.setattr(v100_ops, "gdn_prefill_enabled", lambda dev=None: True)

    v100_calls: list[bool] = []
    monkeypatch.setattr(
        v100_ops,
        "gdn_chunk_prefill",
        lambda **kw: (v100_calls.append(True), (kw["v"], None))[1],
    )
    monkeypatch.setattr(chunk_mod, "chunk_local_cumsum", lambda g, **kw: g)
    monkeypatch.setattr(chunk_mod, "chunk_scaled_dot_kkt_fwd", lambda **kw: "A")
    monkeypatch.setattr(chunk_mod, "solve_tril", lambda **kw: "A")
    monkeypatch.setattr(chunk_mod, "recompute_w_u_fwd", lambda **kw: ("w", "u"))
    monkeypatch.setattr(
        chunk_mod, "chunk_gated_delta_rule_fwd_h", lambda **kw: ("h", "vn", "ht")
    )
    monkeypatch.setattr(chunk_mod, "chunk_fwd_o", lambda **kw: kw["v"])

    q = torch.zeros(1, 8, 2, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 8, 2, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 8, 4, 128, dtype=torch.bfloat16)
    g = torch.zeros(1, 8, 4, dtype=torch.float32)
    beta = torch.zeros(1, 8, 4, dtype=torch.float32)
    raw = torch.zeros(1 * 4 * 128 * 128 + 1, dtype=torch.float32)
    h0_mis = raw[1:].view(1, 4, 128, 128)
    assert not v100_ops.is_16b_aligned(h0_mis)

    chunk_mod.chunk_gated_delta_rule_fwd(
        q, k, v, g, beta, 128.0**-0.5, h0_mis, True
    )
    assert v100_calls == []
