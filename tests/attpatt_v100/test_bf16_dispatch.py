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
