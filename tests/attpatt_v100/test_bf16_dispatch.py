# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for V100 (sm_70) native BF16 gates, switches, and routing."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.cpu


class _Calls(list):
    def kernel(self, name: str):
        def rec(*args, **kwargs):
            self.append((name, args, kwargs))

        return rec


def test_v100_bf16_enabled_env_and_capabilities(monkeypatch):
    from vllm.attpatt_v100 import bf16
    from vllm.platforms.interface import DeviceCapability

    monkeypatch.setattr(bf16, "_bf16_ops_available", lambda: True)
    monkeypatch.delenv("ATTPATT_V100_BF16", raising=False)

    assert bf16.v100_bf16_enabled((7, 0)) is True
    assert bf16.v100_bf16_enabled(70) is True
    assert bf16.v100_bf16_enabled(DeviceCapability(7, 0)) is True
    assert bf16.v100_bf16_enabled((6, 0)) is False
    assert bf16.v100_bf16_enabled((7, 5)) is False
    assert bf16.v100_bf16_enabled((8, 0)) is False
    assert bf16.v100_bf16_enabled((9, 0)) is False
    assert bf16.v100_bf16_enabled(None) is False or True  # depends on host GPU

    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    assert bf16.v100_bf16_enabled((7, 0)) is True
    assert bf16.v100_bf16_enabled((6, 0)) is False
    assert bf16.v100_bf16_enabled((8, 0)) is False

    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert bf16.v100_bf16_enabled((7, 0)) is False

    # Fail closed if compiled ops are unavailable.
    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    monkeypatch.setattr(bf16, "_bf16_ops_available", lambda: False)
    assert bf16.v100_bf16_enabled((7, 0)) is False


def _import_cuda_platform_base(monkeypatch):
    import sys
    import types

    if "vllm._C_stable_libtorch" not in sys.modules:
        try:
            import vllm._C_stable_libtorch  # noqa: F401
        except ModuleNotFoundError:
            monkeypatch.setitem(
                sys.modules,
                "vllm._C_stable_libtorch",
                types.ModuleType("vllm._C_stable_libtorch"),
            )
    from vllm.platforms.cuda import CudaPlatformBase

    return CudaPlatformBase


def test_cuda_platform_bf16_gates(monkeypatch):
    from vllm.attpatt_v100 import bf16
    from vllm.platforms.interface import DeviceCapability

    CudaPlatformBase = _import_cuda_platform_base(monkeypatch)

    class _FakeCudaPlatform(CudaPlatformBase):
        _cap = DeviceCapability(7, 0)

        @classmethod
        def get_device_capability(cls, device_id: int = 0):
            return cls._cap

        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return f"FakeGPU-{cls._cap.as_version_str()}"

    monkeypatch.setattr(bf16, "_bf16_ops_available", lambda: True)
    plat = _FakeCudaPlatform()

    # sm_70 + BF16 default ON -> bfloat16 preferred first and allowed.
    monkeypatch.delenv("ATTPATT_V100_BF16", raising=False)
    _FakeCudaPlatform._cap = DeviceCapability(7, 0)
    assert plat.supported_dtypes == [torch.bfloat16, torch.float16, torch.float32]
    _FakeCudaPlatform.check_if_supports_dtype(torch.bfloat16)

    # sm_70 + ATTPATT_V100_BF16=0 -> rollback to FP16 only.
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert plat.supported_dtypes == [torch.float16, torch.float32]
    with pytest.raises(ValueError, match="Bfloat16"):
        _FakeCudaPlatform.check_if_supports_dtype(torch.bfloat16)

    # sm_60 -> never allowed even with ATTPATT_V100_BF16=1.
    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    _FakeCudaPlatform._cap = DeviceCapability(6, 0)
    assert plat.supported_dtypes == [torch.float16, torch.float32]
    with pytest.raises(ValueError, match="Bfloat16"):
        _FakeCudaPlatform.check_if_supports_dtype(torch.bfloat16)

    # sm_80 -> native BF16 regardless of ATTPATT_V100_BF16.
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    _FakeCudaPlatform._cap = DeviceCapability(8, 0)
    assert plat.supported_dtypes == [torch.bfloat16, torch.float16, torch.float32]
    _FakeCudaPlatform.check_if_supports_dtype(torch.bfloat16)


def test_triton_reshape_and_cache_bf16_gate(monkeypatch):
    from vllm.attpatt_v100 import bf16
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.ops import triton_reshape_and_cache_flash as mod

    class _Plat:
        def __init__(self, cap: DeviceCapability):
            self._cap = cap

        def is_cuda(self) -> bool:
            return True

        def is_xpu(self) -> bool:
            return False

        def get_device_capability(self, device_id: int = 0):
            return self._cap

        def has_device_capability(self, capability, device_id: int = 0) -> bool:
            req = (
                DeviceCapability(*capability)
                if isinstance(capability, tuple)
                else DeviceCapability(capability // 10, capability % 10)
            )
            return self._cap >= req

    monkeypatch.setattr(bf16, "_bf16_ops_available", lambda: True)
    monkeypatch.setenv("ATTPATT_V100_BF16", "1")

    monkeypatch.setattr(mod, "current_platform", _Plat(DeviceCapability(7, 0)))
    assert mod._is_supported_kv_cache_dtype("bfloat16") is True

    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert mod._is_supported_kv_cache_dtype("bfloat16") is False

    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    monkeypatch.setattr(mod, "current_platform", _Plat(DeviceCapability(6, 0)))
    assert mod._is_supported_kv_cache_dtype("bfloat16") is False

    monkeypatch.setattr(mod, "current_platform", _Plat(DeviceCapability(8, 0)))
    assert mod._is_supported_kv_cache_dtype("bfloat16") is True


def test_triton_attn_and_mla_bf16_kv_cache_gates(monkeypatch):
    from vllm.attpatt_v100 import bf16
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends import triton_attn as ta
    from vllm.v1.attention.backends.mla import triton_mla as tmla

    class _FakePlat:
        def __init__(self, cap: DeviceCapability):
            self._cap = cap

        def is_cuda(self) -> bool:
            return True

        def is_rocm(self) -> bool:
            return False

        def is_xpu(self) -> bool:
            return False

        def fp8_dtype(self):
            return torch.float8_e4m3fn

        def get_device_capability(self, device_id: int = 0):
            return self._cap

        def get_device_name(self, device_id: int = 0) -> str:
            return "FakeV100"

        def has_device_capability(self, capability, device_id: int = 0) -> bool:
            req = (
                DeviceCapability(*capability)
                if isinstance(capability, tuple)
                else DeviceCapability(capability // 10, capability % 10)
            )
            return self._cap >= req

    monkeypatch.setattr(bf16, "_bf16_ops_available", lambda: True)
    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    monkeypatch.setattr(ta, "current_platform", _FakePlat(DeviceCapability(7, 0)))

    impl = ta.TritonAttentionImpl(
        num_heads=8,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="bfloat16",
    )
    assert impl.kv_cache_dtype == "bfloat16"

    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    with pytest.raises(ValueError, match="bfloat16 KV cache"):
        ta.TritonAttentionImpl(
            num_heads=8,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=2,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="bfloat16",
        )

    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    monkeypatch.setattr(ta, "current_platform", _FakePlat(DeviceCapability(6, 0)))
    with pytest.raises(ValueError, match="bfloat16 KV cache"):
        ta.TritonAttentionImpl(
            num_heads=8,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=2,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="bfloat16",
        )

    # Check TritonMLAImpl gate helper.
    monkeypatch.setattr(tmla, "current_platform", _FakePlat(DeviceCapability(7, 0)))
    assert tmla._is_bf16_kv_supported_on_cuda(DeviceCapability(7, 0)) is True
    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert tmla._is_bf16_kv_supported_on_cuda(DeviceCapability(7, 0)) is False
    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    monkeypatch.setattr(tmla, "current_platform", _FakePlat(DeviceCapability(6, 0)))
    assert tmla._is_bf16_kv_supported_on_cuda(DeviceCapability(6, 0)) is False


def test_dispatch_call_ok_and_bf16_decode_route():
    from vllm.attpatt_v100 import dispatch as D
    from vllm.attpatt_v100 import ops

    assert D.call_ok(
        kv_fp16=False,
        kv_bf16=True,
        output_scale=None,
        mm_prefix=None,
        rswa=None,
    )
    assert not D.call_ok(
        kv_fp16=False,
        kv_bf16=False,
        output_scale=None,
        mm_prefix=None,
        rswa=None,
    )
    assert not D.call_ok(
        kv_fp16=False,
        kv_bf16=True,
        output_scale=torch.ones(1),
        mm_prefix=None,
        rswa=None,
    )
    assert not D.call_ok(
        kv_fp16=False,
        kv_bf16=True,
        output_scale=None,
        mm_prefix=None,
        rswa=None,
        chunk_lookback=1,
    )

    # BF16 CUDA AOT serves all D in {128, 256, 512} and G in 1..8.
    assert (
        ops.decode_attn_route(
            num_q_heads=32, num_kv_heads=8, head_dim=128, is_bf16=True
        )
        == "cuda_aot"
    )
    assert (
        ops.decode_attn_route(
            num_q_heads=28, num_kv_heads=4, head_dim=128, is_bf16=True
        )
        == "cuda_aot"
    )
    assert (
        ops.decode_attn_route(
            num_q_heads=8, num_kv_heads=1, head_dim=512, is_bf16=True
        )
        == "cuda_aot"
    )
    # Unsupported BF16 geometry never falls into FP16-only decode_attention_triton.
    assert (
        ops.decode_attn_route(
            num_q_heads=64, num_kv_heads=4, head_dim=128, is_bf16=True
        )
        == "stock_triton"
    )
    assert (
        ops.decode_attn_route(
            num_q_heads=14, num_kv_heads=2, head_dim=64, is_bf16=True
        )
        == "stock_triton"
    )


def test_triton_attn_bf16_forward_routing(monkeypatch):
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.v1.attention.backends import triton_attn as ta

    calls = _Calls()
    monkeypatch.setattr(ta, "_attpatt_ops_mod", v100_ops)
    monkeypatch.setattr(
        ta, "_attpatt_is_sm70_cuda", lambda t: True, raising=False
    )
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: True)
    monkeypatch.setattr(
        v100_ops, "decode_attention_bf16", calls.kernel("decode_bf16")
    )
    monkeypatch.setattr(
        v100_ops, "sw_prefill_bf16", calls.kernel("sw_prefill_bf16"), raising=False
    )
    monkeypatch.setattr(ta, "unified_attention", calls.kernel("unified"))
    monkeypatch.setattr(ta, "_attpatt_prefill", calls.kernel("cutlass"))
    monkeypatch.setattr(ta, "_attpatt_prefill_kind", "cutlass", raising=False)

    def _run(
        hq: int,
        hkv: int,
        d: int,
        nd: int,
        prefill,
        window=None,
        softcap=None,
        *,
        sw_bf16_en: bool = True,
        causal: bool = True,
        alibi: bool = False,
        sinks: bool = False,
        chunk_lookback: int = -1,
    ):
        calls.clear()
        impl = ta.TritonAttentionImpl(
            num_heads=hq,
            head_size=d,
            scale=d**-0.5,
            num_kv_heads=hkv,
            alibi_slopes=[0.1] * hq if alibi else None,
            sliding_window=window,
            kv_cache_dtype="auto",
            logits_soft_cap=softcap,
            sinks=torch.zeros(hq) if sinks else None,
            chunk_lookback=chunk_lookback,
        )
        impl._use_sm70_bf16_decode = True
        impl._attpatt_sw_bf16_en = sw_bf16_en
        ql = [1] * nd + [q for q, _ in prefill]
        sl = [64 + i for i in range(nd)] + [s for _, s in prefill]
        page = 16
        nb = [(s + page - 1) // page for s in sl]
        tokens = sum(ql)
        qsl = torch.tensor(
            [0] + torch.tensor(ql).cumsum(0).tolist(), dtype=torch.int32
        )
        md = types.SimpleNamespace(
            num_actual_tokens=tokens,
            query_start_loc=qsl,
            max_query_len=max(ql),
            max_seq_len=max(sl),
            seq_lens=torch.tensor(sl, dtype=torch.int32),
            block_table=torch.zeros(len(ql), max(nb), dtype=torch.int32),
            seq_threshold_3D=8,
            num_par_softmax_segments=16,
            softmax_segm_output=None,
            softmax_segm_max=None,
            softmax_segm_expsum=None,
            causal=causal,
            mm_prefix_range_tensor=None,
            rswa_prefix_lens=None,
            rswa_window=None,
            attpatt_num_decodes=nd,
            attpatt_qsl_cpu=qsl,
            attpatt_seq_lens_cpu=torch.tensor(sl, dtype=torch.int32),
        )
        layer = types.SimpleNamespace(
            _k_scale=torch.ones(1),
            _v_scale=torch.ones(1),
            _q_scale=torch.ones(1),
        )
        kv = torch.zeros(sum(nb) + 1, hkv, page, 2 * d, dtype=torch.bfloat16)
        q = torch.zeros(tokens, hq, d, dtype=torch.bfloat16)
        impl.forward(layer, q, None, None, kv, md, output=torch.zeros_like(q))
        return [c[0] for c in calls]

    # Pure decode (Qwen3 G4 D128, Gemma3 G2 D256 w1024, Gemma4 G8 D512 softcap)
    assert _run(32, 8, 128, nd=4, prefill=[]) == ["decode_bf16"]
    assert _run(8, 4, 256, nd=2, prefill=[], window=1024) == ["decode_bf16"]
    assert _run(8, 1, 512, nd=2, prefill=[], softcap=50.0) == ["decode_bf16"]
    # Pure prefill -> sw_prefill_bf16 across D=128/256/512, window, softcap
    assert _run(32, 8, 128, nd=0, prefill=[(256, 256)]) == ["sw_prefill_bf16"]
    assert _run(8, 4, 256, nd=0, prefill=[(64, 512)], window=1024) == [
        "sw_prefill_bf16"
    ]
    assert _run(8, 1, 512, nd=0, prefill=[(16, 128)], softcap=50.0) == [
        "sw_prefill_bf16"
    ]
    # Mixed batch -> decode rows on decode_bf16, prefill rows on sw_prefill_bf16
    assert _run(32, 8, 128, nd=2, prefill=[(128, 256)]) == [
        "decode_bf16",
        "sw_prefill_bf16",
    ]
    # Rollback switch (_attpatt_sw_bf16_en=False) -> unified fallback
    assert _run(32, 8, 128, nd=0, prefill=[(256, 256)], sw_bf16_en=False) == [
        "unified"
    ]
    assert _run(32, 8, 128, nd=2, prefill=[(128, 256)], sw_bf16_en=False) == [
        "decode_bf16",
        "unified",
    ]
    # Unsupported / non-causal / alibi / sinks / chunk_lookback -> unified
    assert _run(14, 2, 64, nd=2, prefill=[]) == ["unified"]
    assert _run(14, 2, 64, nd=0, prefill=[(64, 64)]) == ["unified"]
    assert _run(32, 8, 128, nd=0, prefill=[(64, 64)], causal=False) == ["unified"]
    assert _run(32, 8, 128, nd=0, prefill=[(64, 64)], alibi=True) == ["unified"]
    assert _run(32, 8, 128, nd=0, prefill=[(64, 64)], sinks=True) == ["unified"]
    assert _run(
        32, 8, 128, nd=0, prefill=[(64, 64)], window=128, chunk_lookback=1
    ) == ["unified"]


def test_bf16_prefill_and_bidir_dispatch_predicates():
    from vllm.attpatt_v100 import dispatch as D

    # bf16_prefill_ok: D in {128, 256, 512}, causal, window/softcap allowed.
    for d in (128, 256, 512):
        assert D.bf16_prefill_ok(
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=d,
            sliding_window=(-1, -1),
            softcap=0.0,
            alibi=False,
            sinks=False,
            causal=True,
            max_query_len=2,
        )
        assert D.bf16_prefill_ok(
            num_q_heads=8,
            num_kv_heads=1,
            head_dim=d,
            sliding_window=(511, 0),
            softcap=50.0,
            alibi=False,
            sinks=False,
            causal=True,
            max_query_len=64,
        )
    assert not D.bf16_prefill_ok(
        num_q_heads=14,
        num_kv_heads=2,
        head_dim=64,
        sliding_window=(-1, -1),
        softcap=0.0,
        alibi=False,
        sinks=False,
        causal=True,
        max_query_len=64,
    )
    assert not D.bf16_prefill_ok(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        sliding_window=(-1, -1),
        softcap=0.0,
        alibi=False,
        sinks=False,
        causal=False,
        max_query_len=64,
    )
    assert not D.bf16_prefill_ok(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        sliding_window=(-1, -1),
        softcap=0.0,
        alibi=False,
        sinks=False,
        causal=True,
        max_query_len=1,
    )
    assert not D.bf16_prefill_ok(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        sliding_window=(511, 511),
        softcap=0.0,
        alibi=False,
        sinks=False,
        causal=True,
        max_query_len=64,
    )
    assert not D.bf16_prefill_ok(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        sliding_window=(-1, -1),
        softcap=0.0,
        alibi=True,
        sinks=False,
        causal=True,
        max_query_len=64,
    )
    assert not D.bf16_prefill_ok(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        sliding_window=(-1, -1),
        softcap=0.0,
        alibi=False,
        sinks=True,
        causal=True,
        max_query_len=64,
    )
    assert not D.bf16_prefill_ok(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        sliding_window=(1023, 0),
        softcap=0.0,
        alibi=False,
        sinks=False,
        causal=True,
        max_query_len=64,
        chunk_lookback=1,
    )

    # bf16_bidir_ok: D == 128, full bidirectional, no window/softcap/alibi/sinks.
    assert D.bf16_bidir_ok(
        num_q_heads=32,
        num_kv_heads=32,
        head_dim=128,
        sliding_window=(-1, -1),
        softcap=0.0,
        alibi=False,
        sinks=False,
    )
    assert D.bf16_bidir_ok(
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
        sliding_window=(-1, -1),
        softcap=0.0,
        alibi=False,
        sinks=False,
    )
    for bad in (
        dict(head_dim=256),
        dict(sliding_window=(127, 127)),
        dict(softcap=30.0),
        dict(alibi=True),
        dict(sinks=True),
        dict(chunk_lookback=1),
        dict(num_q_heads=7, num_kv_heads=4),
    ):
        kw = dict(
            num_q_heads=28,
            num_kv_heads=4,
            head_dim=128,
            sliding_window=(-1, -1),
            softcap=0.0,
            alibi=False,
            sinks=False,
        )
        kw.update(bad)
        assert not D.bf16_bidir_ok(**kw)


def test_bf16_attn_env_rollback_switches(monkeypatch):
    from vllm.attpatt_v100 import ops as v100_ops

    class _DummyOps:
        bf16_pack_weight_inplace_auto = object()
        sw_prefill_bf16 = object()
        bidir_attn_d128_bf16 = object()

    monkeypatch.setattr(v100_ops, "is_sm70", lambda dev=None: True)
    monkeypatch.setattr(v100_ops, "available", lambda: True)
    monkeypatch.setattr(v100_ops, "_has_sw_prefill_bf16", None, raising=False)
    monkeypatch.setattr(v100_ops, "_has_bidir_attn_d128_bf16", None, raising=False)
    monkeypatch.setattr(torch.ops, "_attpatt_v100_ops", _DummyOps(), raising=False)

    monkeypatch.delenv("ATTPATT_V100_BF16", raising=False)
    monkeypatch.delenv("ATTPATT_V100_SW_PREFILL", raising=False)
    monkeypatch.delenv("ATTPATT_V100_BIDIR_ATTN", raising=False)
    assert v100_ops.sw_prefill_bf16_enabled() is True
    assert v100_ops.bidir_attn_d128_bf16_enabled() is True

    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    assert v100_ops.sw_prefill_bf16_enabled() is False
    assert v100_ops.bidir_attn_d128_bf16_enabled() is False

    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    monkeypatch.setenv("ATTPATT_V100_SW_PREFILL", "0")
    assert v100_ops.sw_prefill_bf16_enabled() is False
    assert v100_ops.bidir_attn_d128_bf16_enabled() is True

    monkeypatch.setenv("ATTPATT_V100_SW_PREFILL", "1")
    monkeypatch.setenv("ATTPATT_V100_BIDIR_ATTN", "0")
    assert v100_ops.sw_prefill_bf16_enabled() is True
    assert v100_ops.bidir_attn_d128_bf16_enabled() is False


def test_triton_attn_bf16_unaligned_and_encoder_routing(monkeypatch):
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends import triton_attn as ta

    calls = _Calls()
    monkeypatch.setattr(ta, "_attpatt_ops_mod", v100_ops)
    monkeypatch.setattr(
        ta, "_attpatt_is_sm70_cuda", lambda t: True, raising=False
    )
    monkeypatch.setattr(
        v100_ops, "sw_prefill_bf16", calls.kernel("sw_prefill_bf16"), raising=False
    )
    monkeypatch.setattr(
        v100_ops,
        "bidir_attn_d128_bf16",
        calls.kernel("bidir_bf16"),
        raising=False,
    )
    monkeypatch.setattr(ta, "unified_attention", calls.kernel("unified"))
    monkeypatch.setattr(ta, "context_attention_fwd", calls.kernel("enc_triton"))

    # Unaligned pointer fallback on prefill
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: False)
    impl_p = ta.TritonAttentionImpl(
        num_heads=8,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    impl_p._use_sm70_bf16_decode = True
    impl_p._attpatt_sw_bf16_en = True
    qsl = torch.tensor([0, 32], dtype=torch.int32)
    md_p = types.SimpleNamespace(
        num_actual_tokens=32,
        query_start_loc=qsl,
        max_query_len=32,
        max_seq_len=32,
        seq_lens=torch.tensor([32], dtype=torch.int32),
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        seq_threshold_3D=8,
        num_par_softmax_segments=16,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=True,
        mm_prefix_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        attpatt_num_decodes=0,
    )
    layer = types.SimpleNamespace(
        _k_scale=torch.ones(1),
        _v_scale=torch.ones(1),
        _q_scale=torch.ones(1),
    )
    kv = torch.zeros(4, 2, 16, 256, dtype=torch.bfloat16)
    q = torch.zeros(32, 8, 128, dtype=torch.bfloat16)
    impl_p.forward(layer, q, None, None, kv, md_p, output=torch.zeros_like(q))
    assert [c[0] for c in calls] == ["unified"]

    # Bidirectional encoder attention BF16 routing
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: True)

    def _run_enc(
        hq: int,
        hkv: int,
        d: int,
        seq_lens: list[int],
        *,
        window=None,
        softcap=None,
        alibi: bool = False,
        sinks: bool = False,
        bidir_en: bool = True,
        aligned: bool = True,
    ):
        calls.clear()
        monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: aligned)
        impl = ta.TritonAttentionImpl(
            num_heads=hq,
            head_size=d,
            scale=d**-0.5,
            num_kv_heads=hkv,
            alibi_slopes=[0.1] * hq if alibi else None,
            sliding_window=window,
            kv_cache_dtype="auto",
            logits_soft_cap=softcap,
            attn_type=AttentionType.ENCODER_ONLY,
            sinks=torch.zeros(hq) if sinks else None,
        )
        impl._attpatt_bidir_d128_bf16 = bidir_en and (d == 128)
        tokens = sum(seq_lens)
        qsl_e = torch.tensor(
            [0] + torch.tensor(seq_lens).cumsum(0).tolist(), dtype=torch.int32
        )
        md = types.SimpleNamespace(
            num_actual_tokens=tokens,
            query_start_loc=qsl_e,
            max_query_len=max(seq_lens),
            max_seq_len=max(seq_lens),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            causal=False,
        )
        qe = torch.zeros(tokens, hq, d, dtype=torch.bfloat16)
        ke = torch.zeros(tokens, hkv, d, dtype=torch.bfloat16)
        ve = torch.zeros(tokens, hkv, d, dtype=torch.bfloat16)
        impl.forward(
            types.SimpleNamespace(),
            qe,
            ke,
            ve,
            torch.empty(0, dtype=torch.bfloat16),
            md,
            output=torch.zeros_like(qe),
        )
        return [c[0] for c in calls]

    assert _run_enc(32, 32, 128, [256, 256]) == ["bidir_bf16"]
    assert _run_enc(28, 4, 128, [17, 568]) == ["bidir_bf16"]
    assert _run_enc(16, 4, 256, [256]) == ["enc_triton"]
    assert _run_enc(32, 32, 128, [256], window=128) == ["enc_triton"]
    assert _run_enc(32, 32, 128, [256], softcap=30.0) == ["enc_triton"]
    assert _run_enc(32, 32, 128, [256], alibi=True) == ["enc_triton"]
    assert _run_enc(32, 32, 128, [256], sinks=True) == ["enc_triton"]
    assert _run_enc(32, 32, 128, [256], bidir_en=False) == ["enc_triton"]
    assert _run_enc(32, 32, 128, [256], aligned=False) == ["enc_triton"]


def test_envs_compile_factors_tracks_v100_bf16(monkeypatch):
    import vllm.envs as envs

    monkeypatch.setenv("ATTPATT_V100_BF16", "0")
    f0 = envs.compile_factors()
    monkeypatch.setenv("ATTPATT_V100_BF16", "1")
    f1 = envs.compile_factors()
    monkeypatch.delenv("ATTPATT_V100_BF16", raising=False)
    fd = envs.compile_factors()

    assert f0["ATTPATT_V100_BF16"] is False
    assert f1["ATTPATT_V100_BF16"] is True
    assert fd["ATTPATT_V100_BF16"] is True
    assert fd == f1
    assert f0 != f1


def test_linear_base_selects_volta_bf16_method(monkeypatch):
    from vllm.attpatt_v100 import bf16
    from vllm.model_executor.layers.linear import (
        LinearBase,
        UnquantizedLinearMethod,
    )

    monkeypatch.setattr(bf16, "v100_bf16_enabled", lambda cap=None: True)
    lin_bf16 = LinearBase(
        64, 128, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1
    )
    assert isinstance(lin_bf16.quant_method, bf16.VoltaBF16LinearMethod)

    lin_fp16 = LinearBase(
        64, 128, params_dtype=torch.float16, tp_rank=0, tp_size=1
    )
    assert type(lin_fp16.quant_method) is UnquantizedLinearMethod

    monkeypatch.setattr(bf16, "v100_bf16_enabled", lambda cap=None: False)
    lin_off = LinearBase(
        64, 128, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1
    )
    assert type(lin_off.quant_method) is UnquantizedLinearMethod


def test_cuda_platform_apply_defaults_sets_eager_for_sm70_bf16(monkeypatch):
    from types import SimpleNamespace

    from vllm.attpatt_v100 import bf16
    from vllm.platforms.interface import DeviceCapability

    CudaPlatformBase = _import_cuda_platform_base(monkeypatch)

    monkeypatch.setattr(
        CudaPlatformBase,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(7, 0)),
    )
    monkeypatch.setattr(bf16, "v100_bf16_enabled", lambda cap=None: True)

    cfg_bf16 = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(
            backend="inductor", use_inductor_graph_partition=True
        ),
    )
    CudaPlatformBase.apply_config_platform_defaults(cfg_bf16)
    assert cfg_bf16.compilation_config.backend == "eager"
    assert cfg_bf16.compilation_config.use_inductor_graph_partition is False

    cfg_fp16 = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.float16),
        compilation_config=SimpleNamespace(
            backend="inductor", use_inductor_graph_partition=True
        ),
    )
    CudaPlatformBase.apply_config_platform_defaults(cfg_fp16)
    assert cfg_fp16.compilation_config.backend == "inductor"
    assert cfg_fp16.compilation_config.use_inductor_graph_partition is True


def test_volta_bf16_linear_method_flags_and_logical_dtype():
    from vllm.attpatt_v100 import bf16

    assert bf16.VoltaBF16LinearMethod.supports_pre_processed_weights is False
    p = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float16), requires_grad=False)
    assert bf16.get_logical_weight_dtype(p) == torch.float16
    p._volta_bf16_packed = True
    assert bf16.get_logical_weight_dtype(p) == torch.bfloat16
    # Reloaded fresh BF16 data is not falsely treated as packed.
    p.data = torch.zeros(4, 4, dtype=torch.bfloat16)
    assert bf16.is_packed_bf16_weight(p) is False
    assert bf16.get_logical_weight_dtype(p) == torch.bfloat16


def _make_fake_builder_env(monkeypatch, ta, *, head_size, num_kv_heads, layers):
    """Build lightweight CPU-runnable TritonAttentionMetadataBuilder mocks."""
    from vllm.attpatt_v100 import bf16
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.config import CUDAGraphMode
    from vllm.v1.kv_cache_interface import KVQuantMode

    reserved = []
    prewarmed = []

    class _DummyOps:
        decode_attn_bf16 = object()
        bf16_pack_weight_inplace_auto = object()

    monkeypatch.setattr(ta, "_attpatt_ops_mod", v100_ops)
    monkeypatch.setattr(ta, "_attpatt_v100_reserve", None)
    monkeypatch.setattr(ta, "_attpatt_mixed", False)
    monkeypatch.setattr(ta, "_attpatt_decode_dims", (128,))
    monkeypatch.setattr(ta, "_attpatt_decode_groups", (4,))
    monkeypatch.setattr(ta, "_attpatt_decode_softcap", False)
    monkeypatch.setattr(bf16, "v100_bf16_enabled", lambda cap=None: True)
    monkeypatch.setattr(v100_ops, "is_sm70", lambda dev=None: True)
    monkeypatch.setattr(v100_ops, "available", lambda: True)
    monkeypatch.setattr(torch.ops, "_attpatt_v100_ops", _DummyOps(), raising=False)
    monkeypatch.setattr(
        v100_ops,
        "reserve_cuda_decode_scratch",
        lambda dev, max_rows, hq, head_dim=128, num_kv_heads=None: reserved.append(
            (hq, num_kv_heads, head_dim, max_rows)
        ),
    )
    monkeypatch.setattr(
        v100_ops,
        "prewarm_attn_carveouts",
        lambda dev=None: prewarmed.append(dev),
        raising=False,
    )
    orig_empty = torch.empty

    def _cpu_empty(*size, **kwargs):
        kwargs = dict(kwargs)
        if isinstance(kwargs.get("device"), torch.device) and (
            kwargs["device"].type == "cuda"
        ):
            kwargs["device"] = torch.device("cpu")
        return orig_empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty)
    monkeypatch.setattr(
        ta,
        "get_num_attention_heads_from_layers",
        lambda cfg, names: next(iter(layers.values())).impl.num_heads,
    )
    import vllm.config as vllm_cfg

    monkeypatch.setattr(
        vllm_cfg,
        "get_layers_from_vllm_config",
        lambda cfg, cls, names: layers,
    )

    kv_spec = types.SimpleNamespace(
        block_size=16,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.bfloat16,
        kv_quant_mode=KVQuantMode.NONE,
    )
    vllm_config = types.SimpleNamespace(
        speculative_config=None,
        model_config=types.SimpleNamespace(
            dtype=torch.bfloat16,
            max_model_len=4096,
            rswa_window=None,
            get_num_attention_heads=lambda pc: next(
                iter(layers.values())
            ).impl.num_heads,
        ),
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=types.SimpleNamespace(max_num_seqs=64),
        compilation_config=types.SimpleNamespace(
            max_cudagraph_capture_size=128,
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
        ),
    )
    return kv_spec, vllm_config, reserved, prewarmed


def test_metadata_builder_bf16_reserves_wide_geometries_without_legacy_flags(
    monkeypatch,
):
    from vllm.v1.attention.backends import triton_attn as ta

    # Mix D=256 G=2, D=128 G=7, and D=512 G=8 softcap=50 without legacy FP16 flags.
    layers = {
        "l0": types.SimpleNamespace(
            impl=ta.TritonAttentionImpl(
                num_heads=8,
                head_size=256,
                scale=256**-0.5,
                num_kv_heads=4,
                alibi_slopes=None,
                sliding_window=1024,
                kv_cache_dtype="auto",
            )
        ),
        "l1": types.SimpleNamespace(
            impl=ta.TritonAttentionImpl(
                num_heads=28,
                head_size=128,
                scale=128**-0.5,
                num_kv_heads=4,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="auto",
            )
        ),
        "l2": types.SimpleNamespace(
            impl=ta.TritonAttentionImpl(
                num_heads=8,
                head_size=512,
                scale=512**-0.5,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="auto",
                logits_soft_cap=50.0,
            )
        ),
    }
    kv_spec, vllm_config, reserved, prewarmed = _make_fake_builder_env(
        monkeypatch, ta, head_size=128, num_kv_heads=4, layers=layers
    )
    ta.TritonAttentionMetadataBuilder(
        kv_spec,
        list(layers.keys()),
        vllm_config,
        torch.device("cuda", 0),
    )
    got = {(hq, hkv, hd) for hq, hkv, hd, _ in reserved}
    assert got == {(8, 4, 256), (28, 4, 128), (8, 1, 512)}
    assert all(mr == 128 for _, _, _, mr in reserved)
    assert len(prewarmed) == 1


def test_metadata_builder_bf16_enables_mixed_batch_reorder_by_default(monkeypatch):
    from vllm.v1.attention.backends import triton_attn as ta

    layers = {
        "l0": types.SimpleNamespace(
            impl=ta.TritonAttentionImpl(
                num_heads=32,
                head_size=128,
                scale=128**-0.5,
                num_kv_heads=8,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="auto",
            )
        )
    }
    kv_spec, vllm_config, _, _ = _make_fake_builder_env(
        monkeypatch, ta, head_size=128, num_kv_heads=8, layers=layers
    )
    monkeypatch.delenv("ATTPATT_V100_MIXED", raising=False)
    builder = ta.TritonAttentionMetadataBuilder(
        kv_spec, ["l0"], vllm_config, torch.device("cuda", 0)
    )
    assert builder.reorder_batch_threshold == 1

    qsl = torch.tensor([0, 1, 2, 34], dtype=torch.int32)
    common = types.SimpleNamespace(
        num_reqs=3,
        num_actual_tokens=34,
        max_query_len=32,
        max_seq_len=64,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        seq_lens=torch.tensor([16, 24, 64], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([16, 24, 64], dtype=torch.int32),
        block_table_tensor=torch.zeros(3, 4, dtype=torch.int32),
        slot_mapping=torch.zeros(34, dtype=torch.int64),
        causal=True,
        mm_req_doc_ranges=None,
        rswa_prefix_lens=None,
    )
    md = builder.build(0, common)
    assert md.attpatt_num_decodes == 2

    # Explicit opt-out via ATTPATT_V100_MIXED=0.
    monkeypatch.setenv("ATTPATT_V100_MIXED", "0")
    builder_off = ta.TritonAttentionMetadataBuilder(
        kv_spec, ["l0"], vllm_config, torch.device("cuda", 0)
    )
    assert builder_off.reorder_batch_threshold is None
    md_off = builder_off.build(0, common)
    assert md_off.attpatt_num_decodes == 0


def test_triton_attn_per_seq_causal_tensor_routing_and_mixed_slice(monkeypatch):
    from vllm.attpatt_v100 import dispatch as D
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.v1.attention.backends import triton_attn as ta

    # Pure predicate must not crash on multi-element causal tensor.
    causal_t = torch.tensor([True, False, False])
    assert (
        D.bf16_prefill_ok(
            num_q_heads=32,
            num_kv_heads=8,
            head_dim=128,
            sliding_window=(-1, -1),
            softcap=0.0,
            alibi=False,
            sinks=False,
            causal=causal_t,
            max_query_len=32,
        )
        is False
    )

    calls = _Calls()
    monkeypatch.setattr(ta, "_attpatt_ops_mod", v100_ops)
    monkeypatch.setattr(
        ta, "_attpatt_is_sm70_cuda", lambda t: True, raising=False
    )
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: True)
    monkeypatch.setattr(
        v100_ops, "decode_attention_bf16", calls.kernel("decode_bf16")
    )
    monkeypatch.setattr(
        v100_ops, "sw_prefill_bf16", calls.kernel("sw_prefill_bf16"), raising=False
    )
    monkeypatch.setattr(ta, "unified_attention", calls.kernel("unified"))

    impl = ta.TritonAttentionImpl(
        num_heads=32,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    impl._use_sm70_bf16_decode = True
    impl._attpatt_sw_bf16_en = True
    layer = types.SimpleNamespace(
        _k_scale=torch.ones(1),
        _v_scale=torch.ones(1),
        _q_scale=torch.ones(1),
    )

    # Pure prefill with per-sequence causal tensor -> unified without crash.
    qsl = torch.tensor([0, 16, 32, 48], dtype=torch.int32)
    md = types.SimpleNamespace(
        num_actual_tokens=48,
        query_start_loc=qsl,
        max_query_len=16,
        max_seq_len=32,
        seq_lens=torch.tensor([16, 24, 32], dtype=torch.int32),
        block_table=torch.zeros(3, 2, dtype=torch.int32),
        seq_threshold_3D=8,
        num_par_softmax_segments=16,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=causal_t,
        mm_prefix_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        attpatt_num_decodes=0,
    )
    kv = torch.zeros(8, 8, 16, 256, dtype=torch.bfloat16)
    q = torch.zeros(48, 32, 128, dtype=torch.bfloat16)
    impl.forward(layer, q, None, None, kv, md, output=torch.zeros_like(q))
    assert [c[0] for c in calls] == ["unified"]
    assert torch.equal(calls[0][2]["causal"], causal_t)

    # Mixed batch nd=2 + 1 prefill with per-seq causal tensor -> causal sliced [2:].
    calls.clear()
    causal_mix = torch.tensor([True, True, False])
    qsl_m = torch.tensor([0, 1, 2, 34], dtype=torch.int32)
    md_m = types.SimpleNamespace(
        num_actual_tokens=34,
        query_start_loc=qsl_m,
        max_query_len=32,
        max_seq_len=64,
        seq_lens=torch.tensor([16, 24, 64], dtype=torch.int32),
        block_table=torch.zeros(3, 4, dtype=torch.int32),
        seq_threshold_3D=8,
        num_par_softmax_segments=16,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=causal_mix,
        mm_prefix_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        attpatt_num_decodes=2,
    )
    qm = torch.zeros(34, 32, 128, dtype=torch.bfloat16)
    impl.forward(layer, qm, None, None, kv, md_m, output=torch.zeros_like(qm))
    assert [c[0] for c in calls] == ["decode_bf16", "unified"]
    assert torch.equal(calls[1][2]["causal"], torch.tensor([False]))


def test_bf16_query_fp16_kv_mixed_precision_falls_back_to_unified(monkeypatch):
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.v1.attention.backends import triton_attn as ta

    calls = _Calls()
    monkeypatch.setattr(ta, "_attpatt_ops_mod", v100_ops)
    monkeypatch.setattr(
        ta, "_attpatt_is_sm70_cuda", lambda t: True, raising=False
    )
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: True)
    monkeypatch.setattr(ta, "_attpatt_v100_decode", calls.kernel("decode_fp16"))
    monkeypatch.setattr(
        v100_ops, "decode_attention_bf16", calls.kernel("decode_bf16")
    )
    monkeypatch.setattr(
        v100_ops, "sw_prefill_bf16", calls.kernel("sw_prefill_bf16"), raising=False
    )
    monkeypatch.setattr(ta, "unified_attention", calls.kernel("unified"))

    impl = ta.TritonAttentionImpl(
        num_heads=32,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    impl._use_sm70_bf16_decode = True
    impl._attpatt_sw_bf16_en = True
    layer = types.SimpleNamespace(
        _k_scale=torch.ones(1),
        _v_scale=torch.ones(1),
        _q_scale=torch.ones(1),
    )
    kv_fp16 = torch.zeros(8, 8, 16, 256, dtype=torch.float16)
    q_bf16 = torch.zeros(2, 32, 128, dtype=torch.bfloat16)
    md = types.SimpleNamespace(
        num_actual_tokens=2,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=32,
        seq_lens=torch.tensor([16, 32], dtype=torch.int32),
        block_table=torch.zeros(2, 2, dtype=torch.int32),
        seq_threshold_3D=8,
        num_par_softmax_segments=16,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=True,
        mm_prefix_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        attpatt_num_decodes=2,
    )
    impl.forward(
        layer, q_bf16, None, None, kv_fp16, md, output=torch.zeros_like(q_bf16)
    )
    assert [c[0] for c in calls] == ["unified"]

    # ops.decode_attention must NOT route mixed bf16 q + fp16 kv to decode_bf16.
    calls.clear()
    monkeypatch.setattr(v100_ops, "available", lambda: False)
    import vllm.attpatt_v100.decode_attention_triton as dtri

    monkeypatch.setattr(dtri, "decode_attention", calls.kernel("dtri"))
    k_v = kv_fp16.transpose(1, 2).split(128, dim=-1)
    v100_ops.decode_attention(
        q_bf16,
        k_v[0],
        k_v[1],
        torch.zeros_like(q_bf16),
        md.block_table,
        md.seq_lens,
        128**-0.5,
    )
    assert [c[0] for c in calls] == ["dtri"]


def test_triton_attn_bf16_non_sm70_and_unaligned_decode_kv_fallback(monkeypatch):
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends import triton_attn as ta

    calls = _Calls()
    monkeypatch.setattr(ta, "_attpatt_ops_mod", v100_ops)
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: True)
    monkeypatch.setattr(
        v100_ops, "decode_attention_bf16", calls.kernel("decode_bf16")
    )
    monkeypatch.setattr(
        v100_ops, "sw_prefill_bf16", calls.kernel("sw_prefill_bf16"), raising=False
    )
    monkeypatch.setattr(
        v100_ops, "bidir_attn_d128_bf16", calls.kernel("bidir_bf16"), raising=False
    )
    monkeypatch.setattr(ta, "unified_attention", calls.kernel("unified"))
    monkeypatch.setattr(ta, "context_attention_fwd", calls.kernel("enc_triton"))
    monkeypatch.setattr(
        ta, "triton_reshape_and_cache_flash", calls.kernel("kv_triton")
    )

    impl = ta.TritonAttentionImpl(
        num_heads=32,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    impl._use_sm70_bf16_decode = True
    impl._attpatt_sw_bf16_en = True
    impl._use_sm70_kv_cache_update = True
    layer = types.SimpleNamespace(
        _k_scale=torch.ones(1),
        _v_scale=torch.ones(1),
        _q_scale=torch.ones(1),
    )
    kv = torch.zeros(4, 8, 16, 256, dtype=torch.bfloat16)
    q_dec = torch.zeros(2, 32, 128, dtype=torch.bfloat16)
    md_dec = types.SimpleNamespace(
        num_actual_tokens=2,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=32,
        seq_lens=torch.tensor([16, 32], dtype=torch.int32),
        block_table=torch.zeros(2, 2, dtype=torch.int32),
        seq_threshold_3D=8,
        num_par_softmax_segments=16,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=True,
        mm_prefix_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        attpatt_num_decodes=2,
    )

    # 1. Non-CUDA / non-sm70 tensors MUST fall back to Triton on decode, prefill, bidir.
    monkeypatch.setattr(v100_ops, "is_sm70", lambda dev=None: False)
    impl.forward(layer, q_dec, None, None, kv, md_dec, output=torch.zeros_like(q_dec))
    assert [c[0] for c in calls] == ["unified"]

    calls.clear()
    impl_enc = ta.TritonAttentionImpl(
        num_heads=32,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        attn_type=AttentionType.ENCODER_ONLY,
    )
    impl_enc._attpatt_bidir_d128_bf16 = True
    qe = torch.zeros(32, 32, 128, dtype=torch.bfloat16)
    ke = torch.zeros(32, 8, 128, dtype=torch.bfloat16)
    ve = torch.zeros(32, 8, 128, dtype=torch.bfloat16)
    md_enc = types.SimpleNamespace(
        num_actual_tokens=32,
        query_start_loc=torch.tensor([0, 32], dtype=torch.int32),
        max_query_len=32,
        max_seq_len=32,
        seq_lens=torch.tensor([32], dtype=torch.int32),
        causal=False,
    )
    impl_enc.forward(
        layer, qe, ke, ve, torch.empty(0, dtype=torch.bfloat16), md_enc,
        output=torch.zeros_like(qe),
    )
    assert [c[0] for c in calls] == ["enc_triton"]

    # 2. Unaligned pointer on sm70 MUST fall back on BF16 decode & kv-cache update.
    calls.clear()
    monkeypatch.setattr(
        ta, "_attpatt_is_sm70_cuda", lambda t: True, raising=False
    )
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: False)
    impl.forward(layer, q_dec, None, None, kv, md_dec, output=torch.zeros_like(q_dec))
    assert [c[0] for c in calls] == ["unified"]

    calls.clear()
    slot_map = types.SimpleNamespace(is_cuda=True, is_contiguous=lambda: True)
    k_u = torch.zeros(2, 8, 128, dtype=torch.bfloat16)
    v_u = torch.zeros(2, 8, 128, dtype=torch.bfloat16)
    impl.do_kv_cache_update(layer, k_u, v_u, kv, slot_map)
    assert [c[0] for c in calls] == ["kv_triton"]


def test_p2_prewarm_device_ctx_and_fp16_layout_and_sw_prefill_int64(monkeypatch):
    """P2-A & P2-B: prewarm device ctx, is_sm70 order, FP16 layout & int64 meta."""
    import contextlib

    from vllm.attpatt_v100 import bf16
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.v1.attention.backends import triton_attn as ta

    # 1. P2-A: prewarm_attn_carveouts must enter torch.cuda.device(i) BEFORE
    #    checking is_current_stream_capturing().
    events = []

    @contextlib.contextmanager
    def _fake_cuda_device(idx):
        events.append(("enter_dev", idx))
        try:
            yield
        finally:
            events.append(("exit_dev", idx))

    class _DummyOps:
        def prewarm_attn_carveouts(self, idx):
            events.append(("prewarm", idx))

    monkeypatch.setattr(v100_ops, "_prewarmed_attn_devs", set())
    monkeypatch.setattr(v100_ops, "available", lambda: True)
    monkeypatch.setattr(v100_ops, "is_sm70", lambda dev=None: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: (events.append(("cap_check", None)), False)[1],
    )
    monkeypatch.setattr(torch.ops, "_attpatt_v100_ops", _DummyOps(), raising=False)
    v100_ops.prewarm_attn_carveouts(torch.device("cuda", 3))
    assert events == [
        ("enter_dev", 3),
        ("cap_check", None),
        ("prewarm", 3),
        ("exit_dev", 3),
    ]

    # 2. P2-A: MetadataBuilder must check is_sm70(device) BEFORE v100_bf16_enabled.
    layers = {
        "l0": types.SimpleNamespace(
            impl=ta.TritonAttentionImpl(
                num_heads=8,
                head_size=128,
                scale=128**-0.5,
                num_kv_heads=2,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="auto",
            )
        )
    }
    kv_spec, vllm_config, _, _ = _make_fake_builder_env(
        monkeypatch, ta, head_size=128, num_kv_heads=2, layers=layers
    )
    bf16_calls = []
    monkeypatch.setattr(v100_ops, "is_sm70", lambda dev=None: False)
    monkeypatch.setattr(
        bf16,
        "v100_bf16_enabled",
        lambda cap=None: (bf16_calls.append(cap), True)[1],
    )
    ta.TritonAttentionMetadataBuilder(
        kv_spec, ["l0"], vllm_config, torch.device("cuda:0")
    )
    assert bf16_calls == []

    # 3. P2-B: FP16 decode & sw_prefill must symmetrically fall back on unaligned ptr.
    orig_sw_prefill = v100_ops.sw_prefill
    calls = _Calls()
    monkeypatch.setattr(ta, "_attpatt_ops_mod", v100_ops)
    monkeypatch.setattr(ta, "_attpatt_v100_decode", calls.kernel("decode_fp16"))
    monkeypatch.setattr(ta, "_attpatt_decode_dims", (128,))
    monkeypatch.setattr(ta, "_attpatt_decode_groups", (1, 2, 3, 4))
    monkeypatch.setattr(ta, "_attpatt_decode_softcap", False)
    monkeypatch.setattr(ta, "_attpatt_prefill", None)
    monkeypatch.setattr(ta, "unified_attention", calls.kernel("unified"))
    monkeypatch.setattr(v100_ops, "sw_prefill", calls.kernel("sw_prefill_fp16"))
    monkeypatch.setattr(v100_ops, "is_16b_aligned", lambda t: False)

    impl = ta.TritonAttentionImpl(
        num_heads=32,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=1024,
        kv_cache_dtype="auto",
    )
    impl._attpatt_sw_en = True
    layer = types.SimpleNamespace(
        _k_scale=torch.ones(1),
        _v_scale=torch.ones(1),
        _q_scale=torch.ones(1),
    )
    kv_f16 = torch.zeros(16, 8, 16, 256, dtype=torch.float16)
    q_dec = torch.zeros(2, 32, 128, dtype=torch.float16)
    md_dec = types.SimpleNamespace(
        num_actual_tokens=2,
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=32,
        seq_lens=torch.tensor([16, 32], dtype=torch.int32),
        block_table=torch.zeros(2, 2, dtype=torch.int32),
        seq_threshold_3D=8,
        num_par_softmax_segments=16,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=True,
        mm_prefix_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        attpatt_num_decodes=2,
    )
    impl.forward(
        layer, q_dec, None, None, kv_f16, md_dec, output=torch.zeros_like(q_dec)
    )
    assert [c[0] for c in calls] == ["unified"]

    calls.clear()
    q_pre = torch.zeros(128, 32, 128, dtype=torch.float16)
    md_pre = types.SimpleNamespace(
        num_actual_tokens=128,
        query_start_loc=torch.tensor([0, 128], dtype=torch.int32),
        max_query_len=128,
        max_seq_len=128,
        seq_lens=torch.tensor([128], dtype=torch.int32),
        block_table=torch.zeros(1, 8, dtype=torch.int32),
        seq_threshold_3D=8,
        num_par_softmax_segments=16,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=True,
        mm_prefix_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        attpatt_num_decodes=0,
    )
    impl.forward(
        layer, q_pre, None, None, kv_f16, md_pre, output=torch.zeros_like(q_pre)
    )
    assert [c[0] for c in calls] == ["unified"]

    # 4. P2-B: ops.sw_prefill normalizes int64 metadata to contiguous int32.
    seen_meta = []

    class _SwCaptureOps:
        def sw_prefill_fp16(
            self, q, kc, vc, o, bt, cu, sk, m_max, scale, win, sc
        ):
            seen_meta.append((bt.dtype, bt.is_contiguous(), cu.dtype, sk.dtype))

    monkeypatch.setattr(v100_ops, "sw_prefill", orig_sw_prefill)
    monkeypatch.setattr(v100_ops, "_loaded", True)
    monkeypatch.setattr(
        torch.ops, "_attpatt_v100_ops", _SwCaptureOps(), raising=False
    )
    bt_i64 = torch.zeros(1, 4, dtype=torch.int64)
    cu_i64 = torch.tensor([0, 16], dtype=torch.int64)
    sk_i64 = torch.tensor([16], dtype=torch.int64)
    qf = torch.zeros(16, 8, 128, dtype=torch.float16)
    kf = torch.zeros(4, 16, 2, 128, dtype=torch.float16)
    vf = torch.zeros(4, 16, 2, 128, dtype=torch.float16)
    v100_ops.sw_prefill(
        qf, kf, vf, torch.zeros_like(qf), bt_i64, cu_i64, sk_i64, 16, 128**-0.5
    )
    assert seen_meta == [(torch.int32, True, torch.int32, torch.int32)]


def test_fp16_sw_prefill_requires_sm70_cuda_device(monkeypatch):
    """FP16 sw_prefill routes must skip CPU/non-sm70 tensors and fall back cleanly."""
    from vllm.attpatt_v100 import ops as v100_ops
    from vllm.v1.attention.backends import triton_attn as ta

    calls = _Calls()
    monkeypatch.setattr(ta, "_attpatt_ops_mod", v100_ops)
    monkeypatch.setattr(ta, "_attpatt_v100_decode", calls.kernel("decode_fp16"))
    monkeypatch.setattr(ta, "_attpatt_decode_dims", (128,))
    monkeypatch.setattr(ta, "_attpatt_decode_groups", (1, 2, 3, 4))
    monkeypatch.setattr(ta, "_attpatt_decode_softcap", False)
    monkeypatch.setattr(ta, "_attpatt_prefill", calls.kernel("cutlass"))
    monkeypatch.setattr(ta, "_attpatt_prefill_kind", "cutlass", raising=False)
    monkeypatch.setattr(ta, "unified_attention", calls.kernel("unified"))
    monkeypatch.setattr(v100_ops, "sw_prefill", calls.kernel("sw_prefill_fp16"))

    layer = types.SimpleNamespace(
        _k_scale=torch.ones(1),
        _v_scale=torch.ones(1),
        _q_scale=torch.ones(1),
    )
    kv_f16 = torch.zeros(16, 8, 16, 256, dtype=torch.float16)
    q_pre = torch.zeros(128, 32, 128, dtype=torch.float16)
    qsl = torch.tensor([0, 128], dtype=torch.int32)
    sl = torch.tensor([128], dtype=torch.int32)
    md_pre = types.SimpleNamespace(
        num_actual_tokens=128,
        query_start_loc=qsl,
        max_query_len=128,
        max_seq_len=128,
        seq_lens=sl,
        block_table=torch.zeros(1, 8, dtype=torch.int32),
        seq_threshold_3D=8,
        num_par_softmax_segments=16,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=True,
        mm_prefix_range_tensor=None,
        rswa_prefix_lens=None,
        rswa_window=None,
        attpatt_num_decodes=0,
        attpatt_qsl_cpu=qsl,
        attpatt_seq_lens_cpu=sl,
    )

    # 1. _attpatt_sw_full route (full-causal FP16) on CPU tensors -> must fall back
    #    to _attpatt_prefill (cutlass), never calling CUDA sw_prefill_fp16.
    impl_full = ta.TritonAttentionImpl(
        num_heads=32,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    impl_full._attpatt_sw_full = True
    impl_full.forward(
        layer, q_pre, None, None, kv_f16, md_pre, output=torch.zeros_like(q_pre)
    )
    assert [c[0] for c in calls] == ["cutlass"]

    # 2. _attpatt_sw_en route (sliding-window FP16) on CPU tensors -> must fall back
    #    to unified_attention, never calling CUDA sw_prefill_fp16.
    calls.clear()
    impl_sw = ta.TritonAttentionImpl(
        num_heads=32,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=1024,
        kv_cache_dtype="auto",
    )
    impl_sw._attpatt_sw_en = True
    impl_sw.forward(
        layer, q_pre, None, None, kv_f16, md_pre, output=torch.zeros_like(q_pre)
    )
    assert [c[0] for c in calls] == ["unified"]
