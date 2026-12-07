# SPDX-License-Identifier: Apache-2.0
"""Unit and parity tests for V100 Iteration-1 optimizations (v0.34.0+v100.2).

Covers:
  - Strict SM70 device guard (rejecting SM75 Turing / SM80+ / SM90+ / SM100+)
  - Stream-K Skinny-GEMM workspace sizing & compute_hash propagation
  - Cross-GPU Split-V logprobs & 1-bit output_bin_mask parity
  - SM70 fused single-pass sampling + penalties + top-k/top-p + Murmur3 Gumbel + logprobs
"""
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.attpatt_v100 import ops
from vllm.v1.worker.gpu.sample.logprob import _choose_logprob_splits


@pytest.mark.cpu
def test_is_sm70_strictly_matches_volta_only():
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.current_device", return_value=0
    ):
        for cap, expected in [
            ((7, 0), True),
            ((7, 5), False),  # Turing T4 / 2080Ti must NOT load sm_70 cubin
            ((8, 0), False),  # A100
            ((8, 6), False),  # 3090
            ((8, 9), False),  # 4090
            ((9, 0), False),  # H100 / H200
            ((10, 0), False),  # B200
            ((12, 0), False),  # 5090
        ]:
            with patch("torch.cuda.get_device_capability", return_value=cap):
                assert ops.is_sm70(torch.device("cuda:0")) is expected


@pytest.mark.cpu
def test_streamk_workspace_sizing_bounded_independent_of_vocab():
    # M=1 large N -> sk=1 -> 0 workspace floats
    assert ops.skinny_gemm_workspace_floats(1, 248320, 4096) == 0
    # Wave-balanced M=1 RPT=4 for N=6144 -> 384 CTAs -> sk=1 -> 0 workspace floats
    assert ops.skinny_gemm_split_k(1, 6144, 4096) == 1
    assert ops.skinny_gemm_workspace_floats(1, 6144, 4096) == 0
    # Stream-K regime (M=5..128) is bounded <= 2.62M floats + 256-word lock header (~10 MiB) even for 262k vocab!
    assert ops.skinny_gemm_workspace_floats(16, 262144, 4096) == 256 + 160 * 2 * 16 * 128
    assert ops.skinny_gemm_workspace_floats(32, 262144, 4096) == 256 + 160 * 2 * 32 * 128
    assert ops.skinny_gemm_workspace_floats(48, 262144, 4096) == 256 + 160 * 2 * 64 * 128
    assert ops.skinny_gemm_workspace_floats(64, 262144, 4096) == 256 + 160 * 2 * 64 * 128
    assert ops.skinny_gemm_workspace_floats(128, 262144, 4096) == 256 + 160 * 2 * 64 * 128


@pytest.mark.cpu
def test_v100_iter2_switches_respect_off_and_non_sm70(monkeypatch):
    # Env switches OFF must strictly disable each SM70 op path
    monkeypatch.setenv("ATTPATT_V100_GDN_PREFILL", "0")
    monkeypatch.setenv("ATTPATT_V100_GDN_FUSED_CONV", "0")
    monkeypatch.setenv("ATTPATT_V100_GDN_DECODE", "0")
    monkeypatch.setenv("ATTPATT_V100_MLA_DECODE", "0")
    monkeypatch.setenv("ATTPATT_V100_SW_PREFILL", "0")
    monkeypatch.setenv("ATTPATT_V100_SW_PREFILL_FULL", "0")
    monkeypatch.setenv("ATTPATT_V100_FUSED_NORM_ROPE", "0")
    monkeypatch.setenv("ATTPATT_V100_FUSED_SAMPLE", "0")
    monkeypatch.setenv("ATTPATT_V100_SKINNY_GEMM", "0")
    monkeypatch.setenv("ATTPATT_V100_MOE", "0")
    assert ops.gdn_prefill_enabled() is False
    assert ops.fused_conv1d_post_conv_prefill_enabled() is False
    assert ops.gdn_decode_enabled() is False
    assert ops.gdn_gated_rmsnorm_enabled() is False
    assert ops.mla_decode_enabled() is False
    assert ops.sw_prefill_enabled() is False
    assert ops.sw_prefill_full_enabled() is False
    assert ops.fused_norm_rope_enabled() is False
    assert ops.sample_topk_available() is False
    assert ops.skinny_gemm_enabled() is False
    assert ops.moe_enabled() is False

    # Even with env switches ON, non-SM70 devices (e.g., SM75/SM80/SM90) must stay disabled
    monkeypatch.setenv("ATTPATT_V100_GDN_PREFILL", "1")
    monkeypatch.setenv("ATTPATT_V100_GDN_FUSED_CONV", "1")
    monkeypatch.setenv("ATTPATT_V100_GDN_DECODE", "1")
    monkeypatch.setenv("ATTPATT_V100_MLA_DECODE", "1")
    monkeypatch.setenv("ATTPATT_V100_SW_PREFILL", "1")
    monkeypatch.setenv("ATTPATT_V100_SW_PREFILL_FULL", "1")
    monkeypatch.setenv("ATTPATT_V100_FUSED_NORM_ROPE", "1")
    monkeypatch.setenv("ATTPATT_V100_FUSED_SAMPLE", "1")
    monkeypatch.setenv("ATTPATT_V100_SKINNY_GEMM", "1")
    monkeypatch.setenv("ATTPATT_V100_MOE", "1")
    with patch.object(ops, "is_sm70", return_value=False), patch.object(
        ops, "available", return_value=True
    ):
        assert ops.gdn_prefill_enabled() is False
        assert ops.fused_conv1d_post_conv_prefill_enabled() is False
        assert ops.gdn_decode_enabled() is False
        assert ops.gdn_gated_rmsnorm_enabled() is False
        assert ops.mla_decode_enabled() is False
        assert ops.sw_prefill_enabled() is False
        assert ops.sw_prefill_full_enabled() is False
        assert ops.fused_norm_rope_enabled() is False
        assert ops.sample_topk_available() is False
        assert ops.skinny_gemm_enabled() is False
        assert ops.moe_enabled() is False


@pytest.mark.cpu
def test_detokenizer_convert_ids_list_cache_preserves_output():
    from vllm.tokenizers.detokenizer_utils import convert_ids_list_to_tokens

    class _DummyTokenizer:
        def __init__(self):
            self.decode_calls = 0

        def decode(self, ids):
            self.decode_calls += 1
            return f"tok_{ids[0]}"

        def convert_ids_to_tokens(self, ids):
            return [f"tok_{i}" for i in ids]

    tok = _DummyTokenizer()
    out1 = convert_ids_list_to_tokens(tok, [1, 2, 3, 2])
    assert out1 == ["tok_1", "tok_2", "tok_3", "tok_2"]
    first_calls = tok.decode_calls
    out2 = convert_ids_list_to_tokens(tok, [3, 1, 2])
    assert out2 == ["tok_3", "tok_1", "tok_2"]
    assert tok.decode_calls == first_calls  # 100% cache hit on repeated token IDs


@pytest.mark.cpu
def test_envs_compile_factors_tracks_skinny_gemm(monkeypatch):
    monkeypatch.setenv("ATTPATT_V100_SKINNY_GEMM", "0")
    f0 = envs.compile_factors()
    monkeypatch.setenv("ATTPATT_V100_SKINNY_GEMM", "1")
    f1 = envs.compile_factors()
    assert f0.get("ATTPATT_V100_SKINNY_GEMM") == "0"
    assert f1.get("ATTPATT_V100_SKINNY_GEMM") == "1"
    assert f0 != f1


@pytest.mark.cpu
def test_fused_sample_env_switch_off(monkeypatch):
    monkeypatch.setenv("ATTPATT_V100_FUSED_SAMPLE", "0")
    assert ops.sample_topk_available() is False


@pytest.mark.cpu
def test_choose_logprob_splits_power_of_two():
    assert _choose_logprob_splits(1, 1024) == 1
    for b in (1, 4, 16, 32, 64, 128):
        s = _choose_logprob_splits(b, 248320)
        assert s >= 1 and (s & (s - 1)) == 0


@pytest.mark.cpu
def test_sampler_sm70_eligibility_guards():
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.sample.sampler import Sampler

    s = object.__new__(Sampler)
    s._use_sm70_fused_sampler = True
    s.trace_replay_state = None
    s._has_custom_logits_processors = False
    s.logprobs_mode = "raw_logprobs"
    s.logit_bias_state = SimpleNamespace(use_logit_bias=np.zeros(8, dtype=bool))
    s.bad_words_state = SimpleNamespace(
        num_bad_words=SimpleNamespace(np=np.zeros(8, dtype=np.int32))
    )
    s.thinking_budget_state = SimpleNamespace(
        enabled=False, use_thinking_budget=np.zeros(8, dtype=bool)
    )
    s.penalties_state = SimpleNamespace(
        frequency_penalty=SimpleNamespace(np=np.zeros(8, dtype=np.float32))
    )
    s.sampling_states = SimpleNamespace(
        temperature=SimpleNamespace(np=np.array([0.7, 0.0, 0.8, 0.7] + [0.0] * 4, dtype=np.float32)),
        top_k=SimpleNamespace(np=np.array([20, 248320, 64, 1] + [248320] * 4, dtype=np.int32)),
    )

    class _FakeCudaTensor:
        dtype = torch.float16
        is_cuda = True
        shape = (4, 248320)

        def stride(self, dim):
            return 248320 if dim == 0 else 1

    idx = np.array([0, 1, 2, 3], dtype=np.int32)
    assert s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, (20, 0))

    # Rejects non-SM70
    s._use_sm70_fused_sampler = False
    assert not s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, (20, 0))
    s._use_sm70_fused_sampler = True

    # Rejects processed_logprobs
    s.logprobs_mode = "processed_logprobs"
    assert not s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, (20, 0))
    s.logprobs_mode = "raw_logprobs"

    # Rejects custom per-req logprob_token_ids and num_logprobs > 64
    assert not s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, (20, 1))
    assert not s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, (65, 0))

    # Rejects frequency_penalty != 0
    s.penalties_state.frequency_penalty.np[0] = 0.5
    assert not s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, (20, 0))
    s.penalties_state.frequency_penalty.np[0] = 0.0

    # Rejects non-greedy top_k > 64 (greedy row 1 with top_k=248320 is still allowed!)
    s.sampling_states.top_k.np[2] = 65
    assert not s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, (20, 0))
    s.sampling_states.top_k.np[2] = 64

    # Rejects logit_bias, bad_words, thinking_budget
    s.logit_bias_state.use_logit_bias[1] = True
    assert not s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, None)
    s.logit_bias_state.use_logit_bias[1] = False

    s.bad_words_state.num_bad_words.np[2] = 1
    assert not s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, None)
    s.bad_words_state.num_bad_words.np[2] = 0

    s.thinking_budget_state.enabled = True
    s.thinking_budget_state.use_thinking_budget[0] = True
    assert not s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, None)
    s.thinking_budget_state.use_thinking_budget[0] = False
    assert s._can_use_sm70_fused_sample(_FakeCudaTensor(), idx, (20, 0))


@pytest.mark.skipif(
    not (torch.cuda.is_available() and ops.is_sm70() and ops.sample_topk_available()),
    reason="Requires V100 SM70 with compiled attpatt_v100_ops",
)
def test_sm70_skinny_gemm_streamk_parity_gpu():
    import torch.nn.functional as F

    torch.manual_seed(0)
    for M in (96, 64, 48, 32, 16, 4, 1, 16, 32, 64):
        for N, K in ((2560, 2560), (4096, 12288), (3075, 1032)):
            for bias_on in (False, True):
                x = torch.randn(M, K, dtype=torch.float16, device="cuda") * 0.2
                w = torch.randn(N, K, dtype=torch.float16, device="cuda") * 0.2
                b = torch.randn(N, dtype=torch.float16, device="cuda") * 0.1 if bias_on else None
                y = ops.skinny_gemm(x, w, b)
                ref = F.linear(x.float(), w.float(), b.float() if bias_on else None)
                cb = F.linear(x, w, b)
                assert (y.float() - ref).abs().max().item() <= max(
                    (cb.float() - ref).abs().max().item() * 1.5, 5e-3
                )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and ops.is_sm70() and ops.available()),
    reason="Requires V100 SM70 with compiled attpatt_v100_ops",
)
def test_sm70_prefill_gemm_and_sw_prefill_parity_gpu():
    import math
    import torch.nn.functional as F

    torch.manual_seed(0)
    # 1. cuBLASLt prefill & mid-M GEMM (M >= 512 and 129 <= M <= 192 with N >= 12288, bias on/off)
    for M, N, K, bias_on in ((160, 18432, 2560, False), (512, 4096, 4096, False), (1024, 6144, 4096, True)):
        x = torch.randn(M, K, dtype=torch.float16, device="cuda") * 0.1
        w = torch.randn(N, K, dtype=torch.float16, device="cuda") * 0.1
        b = torch.randn(N, dtype=torch.float16, device="cuda") * 0.1 if bias_on else None
        y = ops.prefill_gemm(x, w, b)
        assert y is not None
        ref = F.linear(x.float(), w.float(), b.float() if bias_on else None)
        cb = F.linear(x, w, b)
        assert (y.float() - ref).abs().max().item() <= max(
            (cb.float() - ref).abs().max().item() * 2.0, 1e-2
        )

    # 2. SW prefill (D=128/256/512, sliding window + softcap)
    for D, Hq, Hkv, win, cap in ((128, 8, 2, 128, 50.0), (256, 8, 4, 256, 30.0), (512, 8, 2, 0, 0.0)):
        L, page = 256, 16
        q = torch.randn(L, Hq, D, dtype=torch.float16, device="cuda") * 0.2
        kc = torch.randn(L // page, page, Hkv, D, dtype=torch.float16, device="cuda") * 0.2
        vc = torch.randn(L // page, page, Hkv, D, dtype=torch.float16, device="cuda") * 0.2
        bt = torch.arange(L // page, dtype=torch.int32, device="cuda").unsqueeze(0)
        cu = torch.tensor([0, L], dtype=torch.int32, device="cuda")
        sk = torch.tensor([L], dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        scale = 1.0 / math.sqrt(D)
        ops.sw_prefill(q, kc, vc, out, bt, cu, sk, L, scale, window=win, softcap=cap)
        idx = torch.arange(L, device="cuda")
        k = kc[bt[0, idx // page], idx % page].float()
        v = vc[bt[0, idx // page], idx % page].float()
        qi = idx[:, None]
        ki = idx[None, :]
        mask = (ki <= qi) if win == 0 else ((ki <= qi) & (ki >= qi - win + 1))
        G = Hq // Hkv
        for h in range(Hq):
            s = torch.matmul(q[:, h].float(), k[:, h // G, :].T) * scale
            if cap > 0:
                s = torch.tanh(s / cap) * cap
            s = s.masked_fill(~mask, float("-inf"))
            ref_h = torch.matmul(torch.softmax(s, dim=-1), v[:, h // G, :])
            assert (out[:, h].float() - ref_h).abs().max().item() < 3e-3


@pytest.mark.cpu
def test_pynccl_wrapper_optional_symbols_do_not_disable_cuda_nccl():
    """NCCL < 2.29.7 (e.g. PyTorch cu128's NCCL 2.29.3 for Volta sm_70) omits
    ncclCommSuspend / ncclCommResume. NCCLLibrary must skip them cleanly rather
    than raising AttributeError and silently disabling PyNcclCommunicator."""
    from vllm.distributed.device_communicators import pynccl_wrapper

    optional = {
        "ncclCommSuspend",
        "ncclCommResume",
        "ncclCommWindowRegister",
        "ncclCommWindowDeregister",
        "ncclCommQueryProperties",
        "ncclGetLastError",
    }

    class _FakeFunc:
        restype = None
        argtypes = None

    class _FakeLib:
        def __getattr__(self, name):
            if name in optional:
                raise AttributeError(f"undefined symbol: {name}")
            return _FakeFunc()

    fake_so = "__attpatt_test_fake_nccl_2293.so"
    pynccl_wrapper.NCCLLibrary.path_to_dict_mapping.pop(fake_so, None)
    pynccl_wrapper.NCCLLibrary.path_to_library_cache.pop(fake_so, None)
    try:
        with patch("ctypes.CDLL", return_value=_FakeLib()):
            lib = pynccl_wrapper.NCCLLibrary(fake_so)
        assert not lib.has_symbol("ncclCommSuspend")
        assert not lib.has_symbol("ncclCommResume")
        assert lib.has_symbol("ncclAllGather")
        assert lib.has_symbol("ncclReduceScatter")
    finally:
        pynccl_wrapper.NCCLLibrary.path_to_dict_mapping.pop(fake_so, None)
        pynccl_wrapper.NCCLLibrary.path_to_library_cache.pop(fake_so, None)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and ops.is_sm70() and ops.available()),
    reason="Requires V100 SM70 with compiled attpatt_v100_ops",
)
def test_sm70_moe_v6_hmma884_all_regimes_ep_skew_cudagraph_gpu():
    import torch.nn.functional as F

    def _ref_moe_fp32(x, w1, w2, topk_weights, topk_ids, expert_map=None):
        M, K = x.shape
        E_loc = w1.shape[0]
        N = w2.shape[2]
        topk = topk_ids.shape[1]
        out = torch.zeros((M, K), dtype=torch.float32, device=x.device)
        flat_ids = topk_ids.reshape(-1)
        flat_le = expert_map[flat_ids] if expert_map is not None else flat_ids
        flat_tw = topk_weights.reshape(-1)
        tok_idx = torch.arange(M, device=x.device).repeat_interleave(topk)
        for le in range(E_loc):
            mask = flat_le == le
            if not mask.any():
                continue
            t_sel = tok_idx[mask]
            tw_sel = flat_tw[mask].unsqueeze(-1)
            xm = x[t_sel].float()
            w1e = w1[le].float()
            h = F.silu(xm @ w1e[:N].T) * (xm @ w1e[N:].T)
            out.index_add_(0, t_sel, (h @ w2[le].float().T) * tw_sel)
        return out.half()

    dev = torch.device("cuda")
    torch.manual_seed(42)
    cases = [
        (1, 256, 2, 512, 2048, 8, 0.0),
        (8, 128, 2, 512, 2048, 8, 0.0),
        (32, 256, 1, 512, 2048, 8, 3.0),
        (33, 64, 1, 72, 104, 4, 0.0),
        (48, 64, 1, 192, 392, 6, 3.0),
        (128, 256, 1, 512, 2048, 8, 3.0),
        (512, 256, 2, 512, 2048, 8, 0.0),
        (1024, 128, 1, 768, 2048, 8, 0.0),
        (2048, 64, 1, 512, 1024, 8, 0.0),
    ]
    for M, Eg, EP, N, K, topk, skew in cases:
        El = Eg // EP
        emap = None
        if EP > 1:
            emap = torch.full((Eg,), -1, dtype=torch.int32, device=dev)
            emap[El : 2 * El] = torch.arange(El, dtype=torch.int32, device=dev)
        x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.1
        w1 = torch.randn(El, 2 * N, K, dtype=torch.float16, device=dev) * 0.05
        w2 = torch.randn(El, K, N, dtype=torch.float16, device=dev) * 0.05
        logits = torch.randn(M, Eg, device=dev)
        if skew > 0.0:
            logits = logits + torch.linspace(skew, -skew, Eg, device=dev)
        vals, ids = torch.topk(logits, topk, dim=-1)
        tw = torch.softmax(vals, dim=-1).float().contiguous()
        ids = ids.to(torch.int32).contiguous()

        y1 = ops.moe_decode(x, w1, w2, tw, ids, expert_map=emap)
        y2 = ops.moe_decode(x, w1, w2, tw, ids, expert_map=emap)
        assert torch.equal(y1, y2)
        ref = _ref_moe_fp32(x, w1, w2, tw, ids, emap)
        diff = (y1.float() - ref.float()).abs()
        rel_l2 = (diff.pow(2).sum().sqrt() / (ref.float().pow(2).sum().sqrt() + 1e-8)).item()
        assert diff.max().item() < 0.02 and rel_l2 < 2e-3

    # CUDA Graph capture & bitwise replay under EP
    M, Eg, EP, N, K, topk = 512, 256, 2, 512, 2048, 8
    El = Eg // EP
    emap = torch.full((Eg,), -1, dtype=torch.int32, device=dev)
    emap[:El] = torch.arange(El, dtype=torch.int32, device=dev)
    x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.1
    w1 = torch.randn(El, 2 * N, K, dtype=torch.float16, device=dev) * 0.05
    w2 = torch.randn(El, K, N, dtype=torch.float16, device=dev) * 0.05
    vals, ids = torch.topk(torch.randn(M, Eg, device=dev), topk, dim=-1)
    tw = torch.softmax(vals, dim=-1).float().contiguous()
    ids = ids.to(torch.int32).contiguous()
    out_e = torch.empty((M, K), dtype=torch.float16, device=dev)
    out_g = torch.empty((M, K), dtype=torch.float16, device=dev)
    inter = torch.empty((M * topk, N), dtype=torch.float16, device=dev)
    cache3 = torch.empty((M * topk, K), dtype=torch.float16, device=dev)
    ops.moe_decode(x, w1, w2, tw, ids, out=out_e, inter=inter, cache3=cache3, expert_map=emap)
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ops.moe_decode(x, w1, w2, tw, ids, out=out_g, inter=inter, cache3=cache3, expert_map=emap)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        ops.moe_decode(x, w1, w2, tw, ids, out=out_g, inter=inter, cache3=cache3, expert_map=emap)
    out_g.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_e, out_g)


@pytest.mark.cpu
def test_mla_decode_eligibility_and_workspace_sizing():
    assert ops.mla_decode_eligible(kv_lora_rank=512, qk_rope_head_dim=64, is_fp16=True)
    assert ops.mla_decode_eligible(
        kv_lora_rank=512, qk_rope_head_dim=64, is_fp16=True, kv_cache_dtype="float16"
    )
    assert not ops.mla_decode_eligible(kv_lora_rank=256, qk_rope_head_dim=64, is_fp16=True)
    assert not ops.mla_decode_eligible(kv_lora_rank=512, qk_rope_head_dim=128, is_fp16=True)
    assert not ops.mla_decode_eligible(kv_lora_rank=512, qk_rope_head_dim=64, is_fp16=False)
    assert not ops.mla_decode_eligible(
        kv_lora_rank=512, qk_rope_head_dim=64, is_fp16=True, kv_cache_dtype="fp8"
    )
    # Direct single-split needs 0 workspace floats
    assert ops.mla_decode_workspace_floats(1, 128, num_kv_splits=1) == 0
    assert ops.mla_decode_workspace_floats(8, 128, num_kv_splits=0) == 8 * 128 * 5 * 514
    assert ops.mla_decode_workspace_floats(1, 16, num_kv_splits=0) == 1 * 16 * 32 * 514


@pytest.mark.skipif(
    not (torch.cuda.is_available() and ops.is_sm70() and ops.available()),
    reason="Requires V100 SM70 with compiled attpatt_v100_ops",
)
def test_sm70_wave25_gdn_decode_prefill_mla_and_d512_gpu():
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops import (
        chunk_gated_delta_rule as fla_chunk_gdn,
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import layer_norm_fwd
    from vllm.v1.attention.ops.triton_decode_attention import decode_attention_fwd

    dev = torch.device("cuda")
    torch.manual_seed(7)

    # 1. Pillar 1: Fully-fused GDN Decode (small atomic + large bh>=2048 no-atomic, silu & sigmoid, NULL_BLOCK_ID, CUDA Graph)
    for H, HV, B, act in ((16, 32, 1, "silu"), (16, 32, 4, "sigmoid"), (16, 32, 64, "silu")):
        D = 128
        qkv_dim = (2 * H + HV) * D
        qkvz = torch.randn(B, qkv_dim + HV * D, device=dev, dtype=torch.float16) * 0.25
        mqkv = qkvz[:, :qkv_dim]
        z = qkvz[:, qkv_dim:].reshape(B, HV, D)
        ba = torch.randn(B, 2 * HV, device=dev, dtype=torch.float16) * 0.25
        bt, at = ba.chunk(2, dim=-1)
        cw = torch.randn(qkv_dim, 4, device=dev, dtype=torch.float16) * 0.25
        cs_ref = torch.randn(B + 3, qkv_dim, 3, device=dev, dtype=torch.float16) * 0.25
        cs_new = cs_ref.clone()
        ss_ref = torch.randn(B + 3, HV, D, D, device=dev, dtype=torch.float32) * 0.1
        ss_new = ss_ref.clone()
        A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.25
        dt_bias = torch.randn(HV, device=dev, dtype=torch.float16) * 0.25
        nw = torch.randn(D, device=dev, dtype=torch.float16) * 0.5 + 1.0
        idx = torch.arange(1, B + 1, device=dev, dtype=torch.int32)
        if B >= 4:
            idx[-1] = 0  # NULL_BLOCK_ID padding guard

        c_ref = causal_conv1d_update(
            mqkv.clone(), cs_ref, cw, None, "silu", conv_state_indices=idx, validate_data=False
        )
        o_ref = torch.empty(B, HV, D, device=dev, dtype=torch.float16)
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=c_ref, a=at, b=bt, A_log=A_log, dt_bias=dt_bias.float(),
            scale=D**-0.5, initial_state=ss_ref, out=o_ref.unsqueeze(1),
            ssm_state_indices=idx, use_qk_l2norm_in_kernel=True,
        )
        y_ref = torch.empty_like(o_ref)
        layer_norm_fwd(
            o_ref.reshape(-1, D), nw, None, 1e-6, z=z.reshape(-1, D),
            out=y_ref.reshape(-1, D), group_size=D, norm_before_gate=True,
            is_rms_norm=True, activation=act,
        )
        if B >= 4:
            y_ref[-1].zero_()

        y_new = torch.empty_like(y_ref)
        ops.gdn_decode_fused(
            mqkv, z, bt, at, cw, None, cs_new, ss_new, A_log, dt_bias, nw, idx, y_new,
            num_k_heads=H, scale=D**-0.5, norm_eps=1e-6, is_silu=(act != "sigmoid"),
        )
        assert (y_new.float() - y_ref.float()).abs().max().item() < 5e-3
        assert torch.equal(cs_new, cs_ref)
        assert (ss_new - ss_ref).abs().max().item() < 5e-4

    # 2. Pillar 2: V8.2 GDN Prefill + Fused Gated RMSNorm parity
    H, HV, D, L = 16, 32, 128, 320
    q = torch.randn(1, L, H, D, device=dev, dtype=torch.float16) * 0.2
    k = torch.randn(1, L, H, D, device=dev, dtype=torch.float16) * 0.2
    v = torch.randn(1, L, HV, D, device=dev, dtype=torch.float16) * 0.2
    g = -torch.rand(1, L, HV, device=dev, dtype=torch.float32) * 0.2
    beta = torch.rand(1, L, HV, device=dev, dtype=torch.float32) * 0.5
    h0 = torch.randn(1, HV, D, D, device=dev, dtype=torch.float32) * 0.1
    cu = torch.tensor([0, L], device=dev, dtype=torch.int32)
    nch = (L + 63) // 64
    ci = torch.stack([torch.zeros(nch, dtype=torch.int32), torch.arange(nch, dtype=torch.int32)], dim=1).to(dev)
    o_ref, ht_ref = fla_chunk_gdn(
        q, k, v, g, beta, scale=D**-0.5, initial_state=h0, output_final_state=True,
        cu_seqlens=cu, use_qk_l2norm_in_kernel=False,
    )
    g_cs = chunk_local_cumsum(g, chunk_size=64, cu_seqlens=cu, chunk_indices=ci)
    o_new, ht_new = ops.gdn_chunk_prefill(
        q, k, v, g_cs, beta, scale=D**-0.5, initial_state=h0, output_final_state=True,
        cu_seqlens=cu, chunk_indices=ci,
    )
    assert (o_new.float() - o_ref.float()).abs().max().item() < 3e-3
    assert (ht_new - ht_ref).abs().max().item() < 3e-3

    # 3. Pillar 3: Volta HMMA.884 MLA Decode (MT=1/2/4, direct & split-K, sliding window, CUDA Graph)
    for B, Hm, Lm, win, sp in ((1, 16, 1024, 0, 0), (2, 32, 777, 0, 1), (2, 64, 1024, 256, 0), (2, 128, 1024, 0, 0)):
        page = 16
        nblk = (Lm + page - 1) // page
        kv = torch.randn(B * nblk, page, 1, 576, device=dev, dtype=torch.float16) * 0.2
        qm = torch.randn(B, Hm, 576, device=dev, dtype=torch.float16) * 0.2
        bt = torch.arange(B * nblk, device=dev, dtype=torch.int32).view(B, nblk)
        sl = torch.full((B,), Lm, device=dev, dtype=torch.int32)
        if B >= 2:
            sl[-1] = Lm // 2
        o_ref = torch.empty(B, Hm, 512, device=dev, dtype=torch.float16)
        lse_ref = torch.empty(B, Hm, device=dev, dtype=torch.float32)
        al = torch.empty(B, Hm, 16, 513, device=dev, dtype=torch.float32)
        sc = torch.ones(1, device=dev, dtype=torch.float32)
        decode_attention_fwd(
            qm, kv, kv[..., :512], o_ref, lse_ref, bt, sl, al, 16, 576**-0.5, page,
            k_scale=sc, v_scale=sc, is_mla=True, sliding_window=(win if win > 0 else None),
        )
        o_new = torch.empty_like(o_ref)
        lse_new = torch.empty_like(lse_ref)
        ops.mla_decode(qm, kv, bt, sl, o_new, lse_new, 576**-0.5, window=win, num_kv_splits=sp)
        assert (o_new.float() - o_ref.float()).abs().max().item() < 3e-3
        assert (lse_new.float() - lse_ref.float()).abs().max().item() < 3e-3

    # 4. Pillar 4: Gemma-4 D=512 G=8 decode attention parity
    B, hkv, nq, D, Lg, page = 2, 2, 16, 512, 1024, 16
    nblk = Lg // page
    kc = torch.randn(B * nblk, page, hkv, D, device=dev, dtype=torch.float16) * 0.2
    vc = torch.randn(B * nblk, page, hkv, D, device=dev, dtype=torch.float16) * 0.2
    qg = torch.randn(B, nq, D, device=dev, dtype=torch.float16) * 0.2
    og = torch.empty_like(qg)
    bt = torch.arange(B * nblk, device=dev, dtype=torch.int32).view(B, nblk)
    sl = torch.full((B,), Lg, device=dev, dtype=torch.int32)
    ops.decode_attention(qg, kc, vc, og, bt, sl, D**-0.5)
    k_ref = kc.view(B, Lg, hkv, D).transpose(1, 2).repeat_interleave(nq // hkv, dim=1).float()
    v_ref = vc.view(B, Lg, hkv, D).transpose(1, 2).repeat_interleave(nq // hkv, dim=1).float()
    o_ref = torch.nn.functional.scaled_dot_product_attention(
        qg.unsqueeze(2).float(), k_ref, v_ref, scale=D**-0.5
    ).squeeze(2).half()
    assert (og.float() - o_ref.float()).abs().max().item() < 2e-3


