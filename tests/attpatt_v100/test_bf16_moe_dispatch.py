# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for V100 (sm_70) native BF16 MoE and GateLinear dispatch."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.cpu


class _Calls(list):
    def kernel(self, name: str):
        def rec(*args, **kwargs):
            self.append((name, args, kwargs))
            return args[0] if args else None

        return rec


def _make_packed_2d(
    rows: int,
    cols: int,
    *,
    per_row: bool = False,
    seed: int = 0,
) -> tuple[torch.nn.Parameter, torch.Tensor]:
    """Build a synthetic CPU Volta-packed 2D FP16 Parameter + exact BF16 ref."""
    g = torch.Generator().manual_seed(seed)
    w_ref = torch.randn(rows, cols, generator=g, dtype=torch.bfloat16)
    if per_row:
        w_ref[0] = w_ref[0] * 1e10
        amax = w_ref.float().abs().amax(dim=1)
        exp = torch.where(
            amax > 0,
            torch.floor(torch.log2(amax)).to(torch.int32) + 1 - 15,
            torch.zeros_like(amax, dtype=torch.int32),
        ).to(torch.int16)
        w16 = torch.ldexp(w_ref.float(), -exp.to(torch.int32).unsqueeze(1)).to(
            torch.float16
        )
        p = torch.nn.Parameter(w16, requires_grad=False)
        p._volta_bf16_packed = True
        p._volta_bf16_packed_version = p._version
        p._volta_bf16_ew_tensor = exp
        p._volta_bf16_ew_scalar = 0
        p._volta_bf16_ew_rows = exp
    else:
        amax = float(w_ref.float().abs().max().item())
        exp_val = (
            (int(torch.floor(torch.log2(torch.tensor(amax))).item()) + 1 - 15)
            if amax > 0
            else 0
        )
        exp = torch.tensor([exp_val], dtype=torch.int16)
        w16 = torch.ldexp(w_ref.float(), torch.tensor(-exp_val, dtype=torch.int32)).to(
            torch.float16
        )
        p = torch.nn.Parameter(w16, requires_grad=False)
        p._volta_bf16_packed = True
        p._volta_bf16_packed_version = p._version
        p._volta_bf16_ew_tensor = exp
        p._volta_bf16_ew_scalar = exp_val
        p._volta_bf16_ew_rows = None
    return p, w_ref


def _make_packed_3d(
    e: int,
    r: int,
    c: int,
    *,
    per_row: bool = False,
    seed: int = 0,
) -> tuple[torch.nn.Parameter, torch.Tensor]:
    """Build a synthetic CPU Volta-packed 3D MoE FP16 Parameter + BF16 ref."""
    g = torch.Generator().manual_seed(seed)
    w_ref = torch.randn(e, r, c, generator=g, dtype=torch.bfloat16)
    if per_row:
        w_ref[0, 0] = w_ref[0, 0] * 1e10
        amax = w_ref.float().abs().amax(dim=2)
        exp = torch.where(
            amax > 0,
            torch.floor(torch.log2(amax)).to(torch.int32) + 1 - 15,
            torch.zeros_like(amax, dtype=torch.int32),
        ).to(torch.int16)
        w16 = torch.ldexp(w_ref.float(), -exp.to(torch.int32).unsqueeze(2)).to(
            torch.float16
        )
        p = torch.nn.Parameter(w16, requires_grad=False)
        p._volta_bf16_packed = True
        p._volta_bf16_packed_version = p._version
        p._volta_bf16_ew_tensor = exp
        p._volta_bf16_ew_exp = None
        p._volta_bf16_ew_rows = exp
        p._volta_bf16_ew_scalar = 0
    else:
        amax = w_ref.float().abs().amax(dim=(1, 2))
        exp = torch.where(
            amax > 0,
            torch.floor(torch.log2(amax)).to(torch.int32) + 1 - 15,
            torch.zeros_like(amax, dtype=torch.int32),
        ).to(torch.int16)
        w16 = torch.ldexp(w_ref.float(), -exp.to(torch.int32).view(e, 1, 1)).to(
            torch.float16
        )
        p = torch.nn.Parameter(w16, requires_grad=False)
        p._volta_bf16_packed = True
        p._volta_bf16_packed_version = p._version
        p._volta_bf16_ew_tensor = exp
        p._volta_bf16_ew_exp = exp
        p._volta_bf16_ew_rows = None
        p._volta_bf16_ew_scalar = 0
    return p, w_ref


def _make_fake_cuda_platform(cap=(7, 0)):
    from vllm.platforms.interface import DeviceCapability

    dc = DeviceCapability(*cap)

    class _Plat:
        device_name = "Tesla V100"

        def is_cuda(self) -> bool:
            return True

        def is_cuda_alike(self) -> bool:
            return True

        def is_rocm(self) -> bool:
            return False

        def is_xpu(self) -> bool:
            return False

        def is_cpu(self) -> bool:
            return False

        def is_tpu(self) -> bool:
            return False

        def is_out_of_tree(self) -> bool:
            return False

        def supports_fp8(self) -> bool:
            return False

        def get_device_capability(self, device_id: int = 0):
            return dc

        def is_device_capability(self, c, device_id: int = 0) -> bool:
            req = (
                DeviceCapability(*c)
                if isinstance(c, tuple)
                else DeviceCapability(c // 10, c % 10)
            )
            return dc == req

        def is_device_capability_family(self, fam: int, device_id: int = 0) -> bool:
            return dc.major * 10 == fam

        def has_device_capability(self, c, device_id: int = 0) -> bool:
            req = (
                DeviceCapability(*c)
                if isinstance(c, tuple)
                else DeviceCapability(c // 10, c % 10)
            )
            return dc >= req

    return _Plat()


def test_gate_linear_packed_bf16_f32_and_bf16_dispatch(monkeypatch):
    """GateLinear with packed Volta weight must never hit torch.mm or cast x to fp16."""
    from vllm.attpatt_v100 import bf16
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers.fused_moe.router import gate_linear as gl

    fake_plat = _make_fake_cuda_platform((7, 0))
    monkeypatch.setattr(gl, "current_platform", fake_plat)
    monkeypatch.setattr(bf16, "v100_bf16_enabled", lambda cap=None: True)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lin_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    seen_f32: list[tuple[torch.dtype, torch.Tensor | None]] = []
    seen_lin: list[tuple[torch.dtype, torch.Tensor | None]] = []

    def _fake_apply_f32(x, weight, bias=None):
        seen_f32.append((x.dtype, bias))
        w = bf16.dequantize_packed_bf16_weight(weight, out_dtype=torch.float32)
        out = x.float() @ w.t()
        if bias is not None:
            out = out + bias.float()
        return out

    def _fake_apply_bf16(x, weight, bias=None):
        seen_lin.append((x.dtype, bias))
        w = bf16.dequantize_packed_bf16_weight(weight, out_dtype=torch.float32)
        out = x.float() @ w.t()
        if bias is not None:
            out = out + bias.float()
        return out.to(torch.bfloat16)

    def _forbid_mm(*args, **kwargs):
        raise AssertionError("GateLinear must NOT call torch.mm on packed BF16 weight")

    monkeypatch.setattr(bf16, "apply_packed_bf16_linear_f32", _fake_apply_f32)
    monkeypatch.setattr(bf16, "apply_packed_bf16_linear", _fake_apply_bf16)

    # 1. out_dtype=float32 (via init and via set_out_dtype): allow_cublas_router_gemm
    #    must be disabled on VoltaBF16LinearMethod, and forward must call f32 helper.
    gate_f32 = gl.GateLinear(
        input_size=32,
        output_size=8,
        bias=False,
        out_dtype=torch.float32,
        params_dtype=torch.bfloat16,
        return_bias=True,
    )
    assert isinstance(gate_f32.quant_method, bf16.VoltaBF16LinearMethod)
    assert gate_f32.allow_cublas_router_gemm is False

    w_packed, w_ref = _make_packed_2d(8, 32, seed=11)
    gate_f32.weight = w_packed
    # Even if allow_cublas_router_gemm were toggled True externally, forward guards it.
    gate_f32.allow_cublas_router_gemm = True
    x = torch.randn(4, 32, dtype=torch.bfloat16)

    monkeypatch.setattr(torch, "mm", _forbid_mm)
    out, out_bias = gate_f32(x)
    assert out.dtype == torch.float32
    assert out_bias is None
    assert seen_f32 == [(torch.bfloat16, None)]
    ref = x.float() @ w_ref.float().t()
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)

    # Also test set_out_dtype(torch.float32) + return_bias=False + bias/skip_bias_add.
    seen_f32.clear()
    gate_late = gl.GateLinear(
        input_size=32,
        output_size=8,
        bias=True,
        out_dtype=None,
        params_dtype=torch.bfloat16,
        skip_bias_add=True,
        return_bias=True,
    )
    gate_late.set_out_dtype(torch.float32)
    assert gate_late.allow_cublas_router_gemm is False
    gate_late.weight = w_packed
    out_sb, ret_bias = gate_late(x)
    assert out_sb.dtype == torch.float32
    assert ret_bias is gate_late.bias
    assert seen_f32 == [(torch.bfloat16, None)]

    # 2. out_dtype=None and out_dtype=torch.bfloat16: must NOT cast x to float16!
    for od in (None, torch.bfloat16):
        seen_lin.clear()
        gate_bf16 = gl.GateLinear(
            input_size=32,
            output_size=8,
            bias=False,
            out_dtype=od,
            params_dtype=torch.bfloat16,
            return_bias=False,
        )
        gate_bf16.weight = w_packed
        out_b = gate_bf16(x)
        assert isinstance(out_b, torch.Tensor)
        assert out_b.dtype == torch.bfloat16
        assert seen_lin == [(torch.bfloat16, None)]
        assert torch.allclose(out_b.float(), ref, rtol=2e-2, atol=2e-2)


def test_routed_experts_selects_volta_bf16_moe_method(monkeypatch):
    """RoutedExperts._get_quant_method selects VoltaBF16FusedMoEMethod on V100 BF16."""
    from vllm.attpatt_v100 import bf16
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle import unquantized as uo
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    fake_plat = _make_fake_cuda_platform((7, 0))
    monkeypatch.setattr(uo, "current_platform", fake_plat)
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.experts import triton_moe

    monkeypatch.setattr(mk, "current_platform", fake_plat)
    monkeypatch.setattr(triton_moe, "current_platform", fake_plat)

    def _make_cfg(
        *,
        in_dtype=torch.bfloat16,
        enable_eplb=False,
        has_bias=False,
        is_lora_enabled=False,
        activation=MoEActivation.SILU,
        hidden_dim=2048,
        inter_dim=512,
    ):
        pcfg = FusedMoEParallelConfig.make_no_parallel()
        pcfg.enable_eplb = enable_eplb
        return FusedMoEConfig(
            num_experts=16,
            experts_per_token=2,
            hidden_dim=hidden_dim,
            intermediate_size=inter_dim,
            num_local_experts=16,
            num_logical_experts=16,
            activation=activation,
            device=torch.device("cpu"),
            routing_method=RoutingMethodType.Default,
            in_dtype=in_dtype,
            max_num_tokens=64,
            moe_parallel_config=pcfg,
            has_bias=has_bias,
            is_lora_enabled=is_lora_enabled,
        )

    re_stub = object.__new__(RoutedExperts)
    re_stub.params_dtype = torch.bfloat16

    monkeypatch.setattr(bf16, "v100_bf16_enabled", lambda cap=None: True)
    monkeypatch.setattr(v100_ops, "moe_enabled", lambda: True)
    monkeypatch.setattr(
        uo,
        "select_unquantized_moe_backend",
        lambda moe_config: (uo.UnquantizedMoeBackend.TRITON, triton_moe.TritonExperts),
    )

    with set_current_vllm_config(VllmConfig()):
        qm = re_stub._get_quant_method("model.layers.0.mlp.experts", None, _make_cfg())
        assert isinstance(qm, bf16.VoltaBF16FusedMoEMethod)
        assert bf16.VoltaBF16FusedMoEMethod.supports_pre_processed_weights is False
        assert qm.supports_pre_processed_weights is False
        assert qm.supports_eplb is True

        # Rollback via ATTPATT_V100_BF16=0 or ATTPATT_V100_MOE=0 -> Unquantized.
        monkeypatch.setattr(bf16, "v100_bf16_enabled", lambda cap=None: False)
        qm_bf16_off = re_stub._get_quant_method("p", None, _make_cfg())
        assert type(qm_bf16_off) is UnquantizedFusedMoEMethod

        monkeypatch.setattr(bf16, "v100_bf16_enabled", lambda cap=None: True)
        monkeypatch.setattr(v100_ops, "moe_enabled", lambda: False)
        qm_moe_off = re_stub._get_quant_method("p", None, _make_cfg())
        assert type(qm_moe_off) is UnquantizedFusedMoEMethod

        # FP16 params or FP16 in_dtype -> plain UnquantizedFusedMoEMethod.
        monkeypatch.setattr(v100_ops, "moe_enabled", lambda: True)
        qm_fp16_in = re_stub._get_quant_method(
            "p", None, _make_cfg(in_dtype=torch.float16)
        )
        assert type(qm_fp16_in) is UnquantizedFusedMoEMethod
        re_stub.params_dtype = torch.float16
        qm_fp16_p = re_stub._get_quant_method("p", None, _make_cfg())
        assert type(qm_fp16_p) is UnquantizedFusedMoEMethod


@pytest.mark.parametrize(
    "case_name,cfg_kw,layer_kw",
    [
        ("eplb", dict(enable_eplb=True), {}),
        ("bias", dict(has_bias=True), {}),
        ("lora", dict(is_lora_enabled=True), {}),
        ("unsupported_act_gelu", dict(activation="gelu"), {}),
        ("unsupported_act_no_mul", dict(activation="silu_no_mul"), {}),
        ("unaligned_k", dict(hidden_dim=2044), {}),
        ("unaligned_n", dict(inter_dim=510), {}),
        ("router_weight_on_input", {}, dict(apply_router_weight_on_input=True)),
        ("clamp_limit", {}, dict(swiglu_limit=7.0)),
    ],
)
def test_volta_bf16_moe_method_skip_packing_cases(
    monkeypatch, case_name, cfg_kw, layer_kw
):
    """VoltaBF16FusedMoEMethod skips packing cleanly on ineligible layers."""
    from vllm.attpatt_v100 import bf16
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts import triton_moe
    from vllm.model_executor.layers.fused_moe.oracle import unquantized as uo
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    monkeypatch.setattr(bf16, "v100_bf16_enabled", lambda cap=None: True)
    monkeypatch.setattr(bf16, "bf16_moe_ops_available", lambda: True)
    monkeypatch.setattr(v100_ops, "moe_enabled", lambda: True)
    monkeypatch.setattr(
        uo,
        "select_unquantized_moe_backend",
        lambda moe_config: (uo.UnquantizedMoeBackend.TRITON, triton_moe.TritonExperts),
    )

    packed_calls = []
    monkeypatch.setattr(
        bf16,
        "pack_moe_weight_parameter_inplace",
        lambda *a, **kw: (packed_calls.append((a, kw)), True)[1],
    )
    monkeypatch.setattr(
        UnquantizedFusedMoEMethod,
        "process_weights_after_loading",
        lambda self, layer: None,
    )

    act_val = cfg_kw.pop("activation", "silu")
    act = MoEActivation.from_str(act_val)
    pcfg = FusedMoEParallelConfig.make_no_parallel()
    pcfg.enable_eplb = cfg_kw.pop("enable_eplb", False)
    k = cfg_kw.pop("hidden_dim", 2048)
    n = cfg_kw.pop("inter_dim", 512)
    cfg = FusedMoEConfig(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=k,
        intermediate_size=n,
        num_local_experts=8,
        num_logical_experts=8,
        activation=act,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Default,
        in_dtype=torch.bfloat16,
        max_num_tokens=64,
        moe_parallel_config=pcfg,
        has_bias=cfg_kw.pop("has_bias", False),
        is_lora_enabled=cfg_kw.pop("is_lora_enabled", False),
    )

    class _FakeCudaParam(torch.nn.Parameter):
        @property
        def is_cuda(self) -> bool:
            return True

    w13_dim = 2 * n if act.is_gated else n
    layer = types.SimpleNamespace(
        layer_name=f"test.{case_name}",
        activation=act,
        top_k=2,
        apply_router_weight_on_input=layer_kw.get(
            "apply_router_weight_on_input", False
        ),
        swiglu_limit=layer_kw.get("swiglu_limit", None),
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_weight=_FakeCudaParam(
            torch.zeros(8, w13_dim, k, dtype=torch.bfloat16), requires_grad=False
        ),
        w2_weight=_FakeCudaParam(
            torch.zeros(8, k, n, dtype=torch.bfloat16), requires_grad=False
        ),
    )

    with set_current_vllm_config(VllmConfig()):
        method = bf16.VoltaBF16FusedMoEMethod(cfg)
        method.process_weights_after_loading(layer)
    assert packed_calls == [], f"Expected skip-packing for {case_name}"


def test_moe_bf16_eligible_and_rollback_switches(monkeypatch):
    """Verify moe_bf16_eligible, rollback switches, and CPU dequant round-trip."""
    from vllm.attpatt_v100 import bf16
    from vllm.attpatt_v100 import ops as v100_ops

    for act in ("silu", "gelu_tanh", "gelu_pytorch_tanh"):
        assert v100_ops.moe_bf16_eligible(
            M=1,
            E=256,
            N_inter=512,
            K=2048,
            is_bf16_input=True,
            is_packed_weights=True,
            activation=act,
            has_quant=False,
            has_bias=False,
            has_expert_map=True,
        )
    # Chunked large M > MOE_MAX_M is still eligible.
    assert v100_ops.moe_bf16_eligible(
        M=40000,
        E=128,
        N_inter=768,
        K=2048,
        is_bf16_input=True,
        is_packed_weights=True,
        activation="silu",
        has_quant=False,
        has_bias=False,
    )

    for bad in (
        dict(M=0),
        dict(E=0),
        dict(E=513),
        dict(N_inter=130),
        dict(K=2044),
        dict(is_bf16_input=False),
        dict(is_packed_weights=False),
        dict(activation="gelu"),
        dict(activation="silu_no_mul"),
        dict(has_quant=True),
        dict(has_bias=True),
        dict(apply_router_weight_on_input=True),
        dict(has_lora=True),
        dict(has_post_hook=True),
        dict(has_clamp=True),
        dict(is_aligned=False),
    ):
        kw = dict(
            M=16,
            E=128,
            N_inter=768,
            K=2048,
            is_bf16_input=True,
            is_packed_weights=True,
            activation="silu",
            has_quant=False,
            has_bias=False,
            is_aligned=True,
        )
        kw.update(bad)
        assert not v100_ops.moe_bf16_eligible(**kw), f"Should reject {bad}"

    # Rollback switches: ATTPATT_V100_BF16=0 and ATTPATT_V100_MOE=0.
    class _DummyOps:
        bf16_pack_weight_inplace_auto = object()
        bf16_pack_moe_weight_inplace_auto = object()
        moe_decode_bf16_packed = object()

    monkeypatch.setattr(v100_ops, "is_sm70", lambda dev=None: True)
    monkeypatch.setattr(v100_ops, "available", lambda: True)
    monkeypatch.setattr(v100_ops, "_has_moe_decode_bf16", None, raising=False)
    monkeypatch.setattr(torch.ops, "_attpatt_v100_ops", _DummyOps(), raising=False)

    monkeypatch.delenv("ATTPATT_V100_BF16", raising=False)
    monkeypatch.delenv("ATTPATT_V100_MOE", raising=False)
    assert v100_ops.moe_bf16_enabled() is True

    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert v100_ops.moe_bf16_enabled() is False

    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    monkeypatch.setenv("ATTPATT_V100_MOE", "0")
    assert v100_ops.moe_bf16_enabled() is False

    monkeypatch.setenv("ATTPATT_V100_MOE", "1")
    monkeypatch.setattr(v100_ops, "is_sm70", lambda dev=None: False)
    assert v100_ops.moe_bf16_enabled() is False

    # CPU dequantize_packed_bf16_moe_weight bit-exact round-trip (per-expert & per-row).
    for per_row in (False, True):
        w_p, w_ref = _make_packed_3d(4, 16, 32, per_row=per_row, seed=7 + int(per_row))
        rec = bf16.dequantize_packed_bf16_moe_weight(w_p, out_dtype=torch.bfloat16)
        assert rec.dtype == torch.bfloat16
        assert torch.equal(rec.view(torch.uint16), w_ref.view(torch.uint16))


def test_triton_experts_and_fused_experts_packed_bf16_routing_and_failsafe(
    monkeypatch,
):
    """TritonExperts & fused_experts_impl route packed BF16 or fail-safe dequant."""
    from vllm.attpatt_v100 import bf16
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.model_executor.layers.fused_moe import fused_moe as fm
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        FusedMoEQuantConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts import triton_moe as tm

    calls = _Calls()
    dequant_calls = []
    triton_w_dtypes = []

    orig_dequant = bf16.dequantize_packed_bf16_moe_weight

    def _spy_dequant(w, out_dtype=torch.bfloat16):
        dequant_calls.append(w.shape)
        return orig_dequant(w, out_dtype=out_dtype)

    monkeypatch.setattr(bf16, "dequantize_packed_bf16_moe_weight", _spy_dequant)
    monkeypatch.setattr(v100_ops, "moe_bf16_enabled", lambda dev=None: True)
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: True)
    monkeypatch.setattr(
        v100_ops, "moe_decode_bf16", calls.kernel("moe_decode_bf16"), raising=False
    )

    def _fake_triton_kernel(A, B, C, *args, **kwargs):
        triton_w_dtypes.append(B.dtype)
        calls.append(("triton_kernel", B.dtype))

    monkeypatch.setattr(tm, "invoke_fused_moe_triton_kernel", _fake_triton_kernel)
    monkeypatch.setattr(
        tm,
        "_prepare_expert_assignment",
        lambda *a, **kw: (
            torch.zeros(16, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        tm,
        "try_get_optimal_moe_config",
        lambda *a, **kw: {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 16,
            "BLOCK_SIZE_K": 16,
            "GROUP_SIZE_M": 1,
        },
    )

    e, m, n_inter, k, topk = 4, 2, 16, 32, 2
    w1, _ = _make_packed_3d(e, 2 * n_inter, k, per_row=False, seed=1)
    w2, _ = _make_packed_3d(e, k, n_inter, per_row=True, seed=2)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    cfg = FusedMoEConfig(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=k,
        intermediate_size=n_inter,
        num_local_experts=e,
        num_logical_experts=e,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Default,
        in_dtype=torch.bfloat16,
        max_num_tokens=16,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
    )
    experts = tm.TritonExperts(cfg, FusedMoEQuantConfig.make())
    monkeypatch.setattr(experts, "activation", lambda *a, **kw: None)
    monkeypatch.setattr(experts, "_finalize_expert_output", lambda *a, **kw: None)

    x = _as_fake_cuda(torch.randn(m, k, dtype=torch.bfloat16))
    out = _as_fake_cuda(torch.empty(m, k, dtype=torch.bfloat16))
    ws13 = torch.empty(m, topk, max(n_inter, k), dtype=torch.bfloat16)
    ws2 = torch.empty(m, topk, max(2 * n_inter, k), dtype=torch.bfloat16)
    tw = torch.ones(m, topk, dtype=torch.float32) / topk
    tids = torch.zeros(m, topk, dtype=torch.int32)

    # 1. Eligible packed BF16 (silu & gelu_tanh) -> moe_decode_bf16, zero dequant.
    for act in (MoEActivation.SILU, MoEActivation.GELU_TANH):
        calls.clear()
        dequant_calls.clear()
        experts.apply(
            out, x, w1, w2, tw, tids, act, e, None, None, None, ws13, ws2, None, False
        )
        assert [c[0] for c in calls] == ["moe_decode_bf16"]
        assert dequant_calls == []

    # 2. Dynamically ineligible (runtime post_gemm2_hook) -> fail-safe dequant to BF16!
    calls.clear()
    dequant_calls.clear()
    triton_w_dtypes.clear()
    monkeypatch.setattr(experts, "_uses_post_gemm2_hook", lambda nt: True)
    monkeypatch.setattr(experts, "_run_post_gemm2_hook", lambda *a, **kw: None)
    experts.apply(
        out,
        x,
        w1,
        w2,
        tw,
        tids,
        MoEActivation.SILU,
        e,
        None,
        None,
        None,
        ws13,
        ws2,
        None,
        False,
    )
    assert len(dequant_calls) == 2
    assert triton_w_dtypes == [torch.bfloat16, torch.bfloat16]

    # 3. Dynamically ineligible (runtime LoRA context) -> fail-safe dequant to BF16!
    calls.clear()
    dequant_calls.clear()
    triton_w_dtypes.clear()
    monkeypatch.setattr(experts, "_uses_post_gemm2_hook", lambda nt: False)
    experts._lora_context = types.SimpleNamespace(
        aux_stream=None, original_hidden_states=None
    )
    monkeypatch.setattr(
        experts, "apply_w13_lora", lambda *a, **kw: (None, None, None, None)
    )
    monkeypatch.setattr(experts, "apply_w2_lora", lambda *a, **kw: None)
    experts.apply(
        out,
        x,
        w1,
        w2,
        tw,
        tids,
        MoEActivation.SILU,
        e,
        None,
        None,
        None,
        ws13,
        ws2,
        None,
        False,
    )
    assert len(dequant_calls) == 2
    assert triton_w_dtypes == [torch.bfloat16, torch.bfloat16]

    # 4. fused_experts_impl: eligible -> moe_decode_bf16; ineligible -> dequant!
    calls.clear()
    dequant_calls.clear()
    fm.fused_experts_impl(x, w1, w2, tw, tids, activation="gelu_pytorch_tanh")
    assert [c[0] for c in calls] == ["moe_decode_bf16"]
    assert dequant_calls == []

    # Ineligible in fused_experts_impl (apply_router_weight_on_input=True) -> dequant!
    calls.clear()
    dequant_calls.clear()
    fm_w_dtypes = []
    monkeypatch.setattr(
        fm,
        "_prepare_expert_assignment",
        lambda *a, **kw: (
            torch.zeros(16, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        fm,
        "try_get_optimal_moe_config",
        lambda *a, **kw: {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 16,
            "BLOCK_SIZE_K": 16,
            "GROUP_SIZE_M": 1,
        },
    )
    monkeypatch.setattr(
        fm,
        "dispatch_fused_moe_kernel",
        lambda A, B, *a, **kw: fm_w_dtypes.append(B.dtype),
    )
    monkeypatch.setattr(fm, "apply_moe_activation", lambda *a, **kw: None)
    monkeypatch.setattr(fm.ops, "moe_sum", lambda *a, **kw: None)
    fm.fused_experts_impl(
        x, w1, w2, tw, tids, apply_router_weight_on_input=True, activation="silu"
    )
    assert len(dequant_calls) == 2
    assert fm_w_dtypes == [torch.bfloat16, torch.bfloat16]


def test_moe_decode_bf16_chunks_large_m(monkeypatch):
    """ops.moe_decode_bf16 automatically chunks M > MOE_MAX_M cleanly."""
    from vllm.attpatt_v100 import ops as v100_ops

    monkeypatch.setattr(v100_ops, "_loaded", True)
    monkeypatch.setattr(v100_ops, "prewarm_attn_carveouts", lambda dev=None: None)
    monkeypatch.setattr(v100_ops, "MOE_MAX_M", 8)
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: True)

    seen_m: list[int] = []

    class _FakeOps:
        def moe_decode_bf16_packed(
            self,
            x,
            w1,
            w2,
            ew1_exp,
            ew1_rows,
            ew2_exp,
            ew2_rows,
            tw,
            tids,
            emap,
            inter,
            cache3,
            scratch,
            x16_ws,
            ex_ws,
            ei_ws,
            out,
            act_type,
        ):
            seen_m.append(int(x.shape[0]))
            out.copy_(x)
            return out

    monkeypatch.setattr(torch.ops, "_attpatt_v100_ops", _FakeOps(), raising=False)
    monkeypatch.setattr(
        v100_ops,
        "reserve_moe_bf16_workspace",
        lambda dev, max_m=512, k=2048, topk=8, e_local=512: (
            torch.empty(16, dtype=torch.int32),
            torch.empty(16, dtype=torch.float16),
            torch.empty(16, dtype=torch.int16),
            torch.empty(16, dtype=torch.int16),
        ),
    )
    w1, _ = _make_packed_3d(4, 32, 16, per_row=False, seed=3)
    w2, _ = _make_packed_3d(4, 16, 16, per_row=False, seed=4)
    x = torch.randn(20, 16, dtype=torch.bfloat16)
    tw = torch.ones(20, 2, dtype=torch.float32) * 0.5
    tids = torch.zeros(20, 2, dtype=torch.int32)
    out = v100_ops.moe_decode_bf16(x, w1, w2, tw, tids)
    assert seen_m == [8, 8, 4]
    assert torch.equal(out.view(torch.uint16), x.view(torch.uint16))
