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
    # Stream-K regime (M=5..128) is bounded <= 2.62M floats + 512-word lock header (~10 MiB) even for 262k vocab!
    assert ops.skinny_gemm_workspace_floats(16, 262144, 4096) == 512 + 160 * 2 * 16 * 128
    assert ops.skinny_gemm_workspace_floats(32, 262144, 4096) == 512 + 160 * 2 * 32 * 128
    assert ops.skinny_gemm_workspace_floats(48, 262144, 4096) == 512 + 160 * 2 * 64 * 128
    assert ops.skinny_gemm_workspace_floats(64, 262144, 4096) == 512 + 160 * 2 * 64 * 128
    assert ops.skinny_gemm_workspace_floats(128, 262144, 4096) == 512 + 160 * 2 * 64 * 128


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
    # 1. cuBLASLt prefill & mid-M GEMM (V6 strictly-winning shapes, bias on/off)
    for M, N, K, bias_on in ((160, 18432, 2560, False), (512, 6144, 4096, False), (1024, 4096, 4096, True)):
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

    # 2. SW prefill (D=128 1M & 2M / D=256 / D=512, sliding window + softcap)
    for D, Hq, Hkv, L, win, cap in (
        (128, 8, 2, 256, 128, 50.0),
        (128, 32, 8, 1600, 0, 0.0),
        (256, 8, 4, 256, 256, 30.0),
        (512, 8, 2, 256, 0, 0.0),
    ):
        page = 16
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


@pytest.mark.skipif(
    not (torch.cuda.is_available() and ops.is_sm70() and ops.available()),
    reason="Requires V100 SM70 with compiled attpatt_v100_ops",
)
def test_sm70_wave26_gdn_fp16_act_rmsnorm_v14_gpu():
    import torch.nn.functional as F
    from vllm.model_executor.layers.activation import GeluAndMul, SiluAndMul
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import layer_norm_fwd

    dev = torch.device("cuda")
    torch.manual_seed(11)

    # 1. Pillar 1 V5: GDN Decode with FP16 ssm_state (vLLM default mamba_cache_dtype="auto")
    for H, HV, B in ((16, 32, 1), (16, 32, 8), (16, 32, 32)):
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
        ss_ref = torch.randn(B + 3, HV, D, D, device=dev, dtype=torch.float16) * 0.1
        ss_new = ss_ref.clone()
        A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.25
        dt_bias = torch.randn(HV, device=dev, dtype=torch.float16) * 0.25
        nw = torch.randn(D, device=dev, dtype=torch.float16) * 0.5 + 1.0
        idx = torch.arange(1, B + 1, device=dev, dtype=torch.int32)
        if B >= 8:
            idx[-1] = 0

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
            is_rms_norm=True, activation="silu",
        )
        if B >= 8:
            y_ref[-1].zero_()

        y_new = torch.empty_like(y_ref)
        ops.gdn_decode_fused(
            mqkv, z, bt, at, cw, None, cs_new, ss_new, A_log, dt_bias, nw, idx, y_new,
            num_k_heads=H, scale=D**-0.5, norm_eps=1e-6, is_silu=True,
        )
        assert (y_new.float() - y_ref.float()).abs().max().item() < 5e-3
        assert torch.equal(cs_new, cs_ref)
        assert (ss_new.float() - ss_ref.float()).abs().max().item() < 1e-3

    # 2. Pillar 2 V14: Skinny-GEMM M=1 (1-row), M=8 (BK=256 BN=32), M=32 (BK=256 BN=32/64/128)
    for M in (1, 8, 16, 32):
        for N, K in ((4096, 4096), (6144, 4096), (4096, 12288), (18432, 2560), (24576, 4096)):
            x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.15
            w = torch.randn(N, K, dtype=torch.float16, device=dev) * 0.15
            y1 = ops.skinny_gemm(x, w, None)
            y2 = ops.skinny_gemm(x, w, None)
            assert torch.equal(y1, y2)
            ref = F.linear(x.float(), w.float())
            cb = F.linear(x, w)
            assert (y1.float() - ref).abs().max().item() <= max(
                (cb.float() - ref).abs().max().item() * 1.5, 5e-3
            )

    # 3. Pillar 4: fused_act_and_mul_fp16 + SiluAndMul / GeluAndMul + RMSNorm / GemmaRMSNorm
    for act_type, ref_fn in (
        (0, lambda g, u: (F.silu(g.float()) * u.float()).half()),
        (1, lambda g, u: (F.gelu(g.float(), approximate="tanh") * u.float()).half()),
        (2, lambda g, u: (F.gelu(g.float(), approximate="none") * u.float()).half()),
    ):
        for shape in ((1, 24576), (8, 18432), (32, 20480), (2, 7, 4096)):
            x = torch.randn(shape, dtype=torch.float16, device=dev) * 0.5
            y1 = torch.ops._attpatt_v100_ops.fused_act_and_mul_fp16(x, act_type)
            y2 = torch.ops._attpatt_v100_ops.fused_act_and_mul_fp16(x, act_type)
            assert torch.equal(y1, y2)
            d = shape[-1] // 2
            ref = ref_fn(x[..., :d], x[..., d:])
            assert (y1.float() - ref.float()).abs().max().item() <= 2e-3

    # Layer dispatch + torch.compile(fullgraph=True) zero-graph-break check
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        rms = RMSNorm(4096, eps=1e-6, dtype=torch.float16).to(dev)
        grms = GemmaRMSNorm(2560, eps=1e-6).to(device=dev, dtype=torch.float16)
        silu = SiluAndMul(compile_native=False)
        gelu = GeluAndMul(approximate="tanh")
    assert rms._use_sm70_cuda and grms._use_sm70_cuda
    assert silu._use_sm70_cuda and gelu._use_sm70_cuda

    def _compiled_block(x, r, gx, gr, gu1, gu2):
        y, r_out = rms(x, r)
        gy, gr_out = grms(gx, gr)
        return y, r_out, gy, gr_out, silu(gu1), gelu(gu2)

    fn = torch.compile(_compiled_block, fullgraph=True)
    x = torch.randn(16, 4096, dtype=torch.float16, device=dev)
    r = torch.randn(16, 4096, dtype=torch.float16, device=dev)
    gx = torch.randn(16, 2560, dtype=torch.float16, device=dev)
    gr = torch.randn(16, 2560, dtype=torch.float16, device=dev)
    gu1 = torch.randn(16, 24576, dtype=torch.float16, device=dev)
    gu2 = torch.randn(16, 20480, dtype=torch.float16, device=dev)
    xc, rc, gxc, grc = x.clone(), r.clone(), gx.clone(), gr.clone()
    for t in (xc, rc, gxc, grc, gu1, gu2):
        torch._dynamo.mark_dynamic(t, 0)
    y, r_out, gy, gr_out, a1, a2 = fn(xc, rc, gxc, grc, gu1, gu2)
    # Verify RMSNorm & GemmaRMSNorm math parity
    s_ref = x.float() + r.float()
    y_ref = (s_ref * torch.rsqrt(s_ref.pow(2).mean(-1, keepdim=True) + 1e-6) * rms.weight.float()).half()
    assert (y.float() - y_ref.float()).abs().max().item() < 5e-3
    assert (r_out.float() - s_ref.half().float()).abs().max().item() < 2e-3
    gs_ref = gx.float() + gr.float()
    gy_ref = (gs_ref * torch.rsqrt(gs_ref.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + grms.weight.float())).half()
    assert (gy.float() - gy_ref.float()).abs().max().item() < 5e-3
    assert (a1.float() - (F.silu(gu1[:, :12288].float()) * gu1[:, 12288:].float()).half().float()).abs().max().item() <= 2e-3
    assert (a2.float() - (F.gelu(gu2[:, :10240].float(), approximate="tanh") * gu2[:, 10240:].float()).half().float()).abs().max().item() <= 2e-3


@pytest.mark.gpu
def test_sm70_wave26_round2_sg_v15_attn_v16_gdn_full_gpu():
    """Verify Skinny-GEMM V15 (small_n16, db128_flat, db128_sk + bias/tails), Decode Attn V16
    (1-kernel fused combine + fast-exit inline plan + ALL_G_EPI), Prefill GEMM V7 eligibility sync,
    and single-call zero-Triton gdn_prefill_full_fp16 (in-register cumsum + in-place ssm_state)."""
    if not (ops.is_sm70() and ops.available()):
        pytest.skip("SM70 V100 ops required")
    import torch.nn.functional as F
    from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    torch.manual_seed(42)
    dev = torch.device("cuda")
    ops.reserve_gemm_workspace(dev)

    # 1. Skinny-GEMM V15 shapes (covering small_n16, db128_flat, db128_sk, with & without bias, odd-N tails)
    for M in (7, 8, 16, 19, 32):
        for N, K, use_bias in (
            (64, 2560, False),
            (256, 2560, True),
            (2560, 256, True),
            (2560, 2048, False),
            (2560, 4096, True),
            (3072, 2560, False),
            (4096, 4096, True),
            (4096, 12288, False),
            (2560, 9216, False),
            (18432, 2560, False),
            (257, 1024, True),
            (1027, 1024, True),
        ):
            x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.1
            w = torch.randn(N, K, dtype=torch.float16, device=dev) * 0.1
            b = torch.randn(N, dtype=torch.float16, device=dev) * 0.1 if use_bias else None
            y1 = ops.skinny_gemm(x, w, b)
            y2 = ops.skinny_gemm(x, w, b)
            assert torch.equal(y1, y2), f"SG V15 non-deterministic at {(M, N, K, use_bias)}"
            ref = x.float() @ w.float().T + (b.float() if b is not None else 0.0)
            cb = F.linear(x, w, b)
            tol = max((cb.float() - ref).abs().max().item() * 1.5, 5e-3)
            err = (y1.float() - ref).abs().max().item()
            assert err <= tol, f"SG V15 err={err} > tol={tol} at {(M, N, K, use_bias)}"

    # 2. Decode Attention V16 (1-kernel fused combine + fast-exit inline plan + softcap + varlen)
    for D, hkv, gq, B, lens_list, win, sc_val in (
        (128, 8, 4, 1, [64], -1, 0.0),
        (128, 8, 4, 8, [64, 128, 33, 96, 127, 16, 100, 128], -1, 0.0),
        (128, 8, 4, 8, [512, 128, 1024, 256, 700, 64, 300, 900], -1, 0.0),
        (128, 8, 4, 32, [128] * 32, -1, 0.0),
        (256, 2, 4, 1, [192], 512, 50.0),
        (256, 2, 4, 8, [64, 128, 256, 512, 600, 48, 300, 512], 512, 0.0),
        (256, 2, 4, 32, [96] * 32, 512, 0.0),
        (256, 4, 2, 4, [200, 50, 400, 128], -1, 0.0),
        (512, 2, 4, 4, [64, 256, 512, 100], -1, 30.0),
        (512, 2, 1, 2, [300, 150], -1, 0.0),
    ):
        page = 16
        max_l = max(lens_list)
        max_p = (max_l + page - 1) // page
        nblks = B * max_p + 4
        kc = torch.randn(nblks, page, hkv, D, dtype=torch.float16, device=dev) * 0.2
        vc = torch.randn(nblks, page, hkv, D, dtype=torch.float16, device=dev) * 0.2
        q = torch.randn(B, hkv * gq, D, dtype=torch.float16, device=dev) * 0.2
        bt = torch.arange(B * max_p, dtype=torch.int32, device=dev).view(B, max_p)
        lens = torch.tensor(lens_list, dtype=torch.int32, device=dev)
        scratch = torch.empty(ops.decode_attn_scratch_floats(B, hkv * gq, D, hkv), dtype=torch.float32, device=dev)
        scale = D ** -0.5
        o1 = torch.empty_like(q)
        o2 = torch.empty_like(q)
        torch.ops._attpatt_v100_ops.decode_attn_fp16(q, kc, vc, o1, bt, lens, scratch, scale, win, sc_val)
        torch.ops._attpatt_v100_ops.decode_attn_fp16(q, kc, vc, o2, bt, lens, scratch, scale, win, sc_val)
        assert torch.equal(o1, o2), f"Attn V16 non-deterministic at {(D, hkv, gq, B, win, sc_val)}"
        # FP32 reference
        ref = torch.empty_like(q, dtype=torch.float32)
        for b_i, lv in enumerate(lens_list):
            ws = max(0, lv - win) if win > 0 else 0
            toks_k, toks_v = [], []
            for t in range(ws, lv):
                blk = bt[b_i, t // page].item()
                off = t % page
                toks_k.append(kc[blk, off])
                toks_v.append(vc[blk, off])
            k_seq = torch.stack(toks_k, dim=0).float()  # [S, hkv, D]
            v_seq = torch.stack(toks_v, dim=0).float()
            for hi in range(hkv):
                for gi in range(gq):
                    qh = hi * gq + gi
                    scores = (q[b_i, qh].float() @ k_seq[:, hi].T) * scale
                    if sc_val > 0.0:
                        scores = sc_val * torch.tanh(scores / sc_val)
                    probs = torch.softmax(scores, dim=-1)
                    ref[b_i, qh] = probs @ v_seq[:, hi]
        err = (o1.float() - ref).abs().max().item()
        assert err < 2e-3, f"Attn V16 err={err} at {(D, hkv, gq, B, win, sc_val)}"

    # 3. Single-call zero-Triton gdn_prefill_full vs fused_conv + chunk_local_cumsum + gdn_chunk_prefill
    H, HV = 4, 8
    lens_g = [70, 135]
    L = sum(lens_g)
    qsl = torch.tensor([0, 70, L], dtype=torch.int32, device=dev)
    ci = prepare_chunk_indices(qsl, 64).to(torch.int32).contiguous()
    mixed_qkv = torch.randn(L, (2 * H + HV) * 128, dtype=torch.float16, device=dev) * 0.2
    conv_w = torch.randn((2 * H + HV) * 128, 4, dtype=torch.float16, device=dev) * 0.2
    a = torch.randn(L, HV, dtype=torch.float16, device=dev) * 0.2
    b = torch.randn(L, HV, dtype=torch.float16, device=dev) * 0.2
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.1
    dt_bias = torch.randn(HV, dtype=torch.float16, device=dev) * 0.1
    cs_ref = torch.randn(6, (2 * H + HV) * 128, 3, dtype=torch.float16, device=dev) * 0.1
    cs_new = cs_ref.clone()
    ss_ref = torch.randn(6, HV, 128, 128, dtype=torch.float32, device=dev) * 0.1
    ss_new = ss_ref.clone()
    slots = torch.tensor([2, 5], dtype=torch.int32, device=dev)
    has_init = torch.tensor([False, True], dtype=torch.bool, device=dev)
    scale_g = 128.0 ** -0.5

    q_r, k_r, v_r, g_r, b_r = ops.fused_conv1d_post_conv_prefill(
        mixed_qkv, conv_w, None, cs_ref, has_init, slots, qsl, ci, a, b, A_log, dt_bias, H
    )
    g_cs = chunk_local_cumsum(g_r.unsqueeze(0), chunk_size=64, cu_seqlens=qsl, chunk_indices=ci)
    h0 = torch.stack([torch.zeros_like(ss_ref[0]), ss_ref[5]], dim=0).contiguous()
    o_ref, ht_ref = ops.gdn_chunk_prefill(
        q_r.unsqueeze(0), k_r.unsqueeze(0), v_r.unsqueeze(0), g_cs, b_r.unsqueeze(0),
        scale=scale_g, initial_state=h0, output_final_state=True, cu_seqlens=qsl, chunk_indices=ci,
    )
    ss_ref[2] = ht_ref[0]
    ss_ref[5] = ht_ref[1]

    o_new = torch.empty((L, HV, 128), dtype=torch.float16, device=dev)
    ops.gdn_prefill_full(
        mixed_qkv, conv_w, None, cs_new, ss_new, has_init, slots, slots, has_init,
        qsl, ci, a, b, A_log, dt_bias, o_new, H, scale_g,
    )
    assert torch.equal(cs_new, cs_ref)
    assert (o_new.float() - o_ref.squeeze(0).float()).abs().max().item() <= 1e-3
    assert (ss_new - ss_ref).abs().max().item() <= 1e-4

    # 4. Prefill GEMM V8.2 (strict sk=1, FP32 accum) eligibility sync & parity on winning shapes
    assert not ops.prefill_gemm_eligible(512, 24576, 4096)
    assert ops.prefill_gemm_eligible(512, 4096, 12288)
    assert ops.prefill_gemm_eligible(512, 6144, 4096)
    assert ops.prefill_gemm_eligible(2048, 24576, 4096)
    assert ops.prefill_gemm_eligible(2048, 12352, 2560)
    assert ops.prefill_gemm_eligible(2048, 18432, 2560)
    assert ops.prefill_gemm_eligible(2048, 20480, 2560)
    assert ops.prefill_gemm_eligible(2048, 2560, 10240)
    assert ops.prefill_gemm_eligible(4096, 24576, 4096)
    assert ops.prefill_gemm_eligible(2048, 4096, 12288)
    assert not ops.prefill_gemm_eligible(2048, 6144, 4096)
    for M, N, K in ((512, 6144, 4096), (512, 4096, 12288), (2048, 12352, 2560), (2048, 18432, 2560), (2048, 20480, 2560), (2048, 2560, 10240)):
        x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.05
        w = torch.randn(N, K, dtype=torch.float16, device=dev) * 0.05
        y1 = ops.prefill_gemm(x, w, None)
        y2 = ops.prefill_gemm(x, w, None)
        assert y1 is not None and torch.equal(y1, y2)
        cb = F.linear(x, w, None)
        assert (y1.float() - cb.float()).abs().max().item() <= 2e-2


@pytest.mark.gpu
def test_v16_fused_mlp_ple_kv_and_gemm():
    """Verify V16/V17 breakthroughs: BM=8/32 DB256 + fused GateUp+ActMul + fused PLE + CUDA reshape_and_cache."""
    if not (ops.is_sm70() and ops.available()):
        pytest.skip("SM70 V100 ops required")
    import torch.nn.functional as F

    dev = torch.device("cuda")
    ops.reserve_gemm_workspace(dev)
    torch.manual_seed(2026)

    # 1. Skinny-GEMM V16 (BM=8 DB256, BM=32 32x32/32x64 DB256 512t, .bss fused Split-K, bias & odd-N!)
    for M, N, K, has_bias in [
        (5, 2560, 9216, False),
        (8, 24576, 4096, False),
        (8, 6144, 4096, True),
        (8, 2560, 10240, False),
        (8, 3075, 2560, True),
        (8, 256, 2560, True),
        (16, 4096, 4096, True),
        (20, 2560, 9216, False),
        (32, 12288, 2560, False),
        (32, 2560, 10240, True),
        (32, 2560, 4096, False),
        (32, 3072, 2560, True),
        (32, 3075, 2560, True),
        (32, 24576, 4096, False),
    ]:
        x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.05
        w = torch.randn(N, K, dtype=torch.float16, device=dev) * 0.05
        b = (torch.randn(N, dtype=torch.float16, device=dev) * 0.1) if has_bias else None
        y1 = ops.skinny_gemm(x, w, b)
        y2 = ops.skinny_gemm(x, w, b)
        assert torch.equal(y1, y2), f"V16 skinny_gemm non-deterministic at {(M, N, K, has_bias)}"
        ref = x.float() @ w.float().t() + (b.float() if b is not None else 0.0)
        err = (y1.float() - ref).abs().max().item()
        assert err < 2e-2, f"V16 skinny_gemm err={err} at {(M, N, K, has_bias)}"

    # 2. Fused GateUp + SiLU/GELU-tanh + Mul across ALL M regimes (M=1, 3, 8, 12, 16, 24, 32, 64, 512) & odd-D
    for M, D, K, act_type in [
        (1, 1024, 2560, 0),
        (1, 1024, 2560, 1),
        (3, 1024, 2560, 0),
        (8, 2048, 4096, 0),
        (8, 2048, 2560, 1),
        (8, 131, 512, 0),
        (12, 1024, 2560, 1),
        (16, 2048, 2560, 0),
        (24, 1024, 2560, 1),
        (32, 2048, 4096, 0),
        (32, 2048, 2560, 1),
        (32, 131, 512, 1),
        (64, 1024, 2560, 0),
        (512, 1024, 2560, 1),
    ]:
        x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.05
        w = torch.randn(2 * D, K, dtype=torch.float16, device=dev) * 0.05
        y1 = torch.ops._attpatt_v100_ops.fused_gate_up_act_mul_fp16(x, w, act_type)
        y2 = torch.ops._attpatt_v100_ops.fused_gate_up_act_mul_fp16(x, w, act_type)
        assert torch.equal(y1, y2), f"fused_gu_act non-deterministic at {(M, D, K, act_type)}"
        gu = x.float() @ w.float().t()
        g, u = gu.split(D, dim=-1)
        a = F.silu(g) if act_type == 0 else F.gelu(g, approximate="tanh")
        ref = (a * u).to(torch.float16).float()
        err = (y1.float() - ref).abs().max().item()
        assert err < 2e-2, f"fused_gu_act err={err} at {(M, D, K, act_type)}"

    # 3. Fused Gemma-4 PLE gate + gelu_tanh * ple_in across ALL M regimes (M=1, 4, 8, 16, 32, 512) + strided ple
    for M, N, K in [(1, 256, 2560), (4, 256, 2560), (8, 256, 2560), (16, 259, 2560), (32, 256, 2560), (512, 256, 2560)]:
        x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.05
        w = torch.randn(N, K, dtype=torch.float16, device=dev) * 0.05
        ple_full = torch.randn(M, N + 16, dtype=torch.float16, device=dev) * 0.2
        ple = ple_full[:, :N]  # non-contiguous stride(0) = N + 16
        y1 = torch.ops._attpatt_v100_ops.fused_ple_gate_gelu_mul_fp16(x, w, ple)
        y2 = torch.ops._attpatt_v100_ops.fused_ple_gate_gelu_mul_fp16(x, w, ple)
        assert torch.equal(y1, y2), f"fused_ple non-deterministic at {(M, N, K)}"
        g = x.float() @ w.float().t()
        ref = (F.gelu(g, approximate="tanh") * ple.float()).to(torch.float16).float()
        err = (y1.float() - ref).abs().max().item()
        assert err < 2e-2, f"fused_ple err={err} at {(M, N, K)}"

    # 4. Native SM70 CUDA reshape_and_cache_fp16 (split QKV non-contiguous views, HND & NHD, int64/int32, pad=-1)
    for D, hkv, page, slot_dtype, nhd in [
        (128, 8, 16, torch.int64, False),
        (256, 2, 16, torch.int64, False),
        (512, 2, 16, torch.int32, False),
        (128, 4, 16, torch.int64, True),
    ]:
        T = 37
        qkv = torch.randn(T, (4 * hkv + 2 * hkv) * D, dtype=torch.float16, device=dev)
        _, k_flat, v_flat = qkv.split([4 * hkv * D, hkv * D, hkv * D], dim=-1)
        k = k_flat.view(T, hkv, D)
        v = v_flat.view(T, hkv, D)
        nblk = 12
        if nhd:
            raw = torch.zeros(nblk, page, hkv, 2 * D, dtype=torch.float16, device=dev)
            kv_cache = raw.transpose(1, 2)  # logical [nblk, hkv, page, 2*D] with NHD strides
        else:
            kv_cache = torch.zeros(nblk, hkv, page, 2 * D, dtype=torch.float16, device=dev)
        slots = torch.arange(T, dtype=slot_dtype, device=dev) * 3 + 5
        slots[0] = -1  # padding token must be ignored!
        slots[-1] = -1
        kv_ref = kv_cache.clone()
        torch.ops._attpatt_v100_ops.reshape_and_cache_fp16(k, v, kv_cache, slots)
        for ti in range(T):
            s = int(slots[ti].item())
            if s < 0:
                continue
            blk, off = s // page, s % page
            kv_ref[blk, :, off, :D] = k[ti]
            kv_ref[blk, :, off, D:] = v[ti]
        assert torch.equal(kv_cache, kv_ref), f"reshape_and_cache mismatch at {(D, hkv, page, slot_dtype, nhd)}"


@pytest.mark.gpu
def test_v17_decode_attn_b33_64_bimodal_and_r4_ops():
    """Regression for v100.5 B=33..64 bimodal decode_attn WAR race + Round-4 V17/V10/V5 kernels."""
    if not (ops.is_sm70() and ops.available()):
        pytest.skip("SM70 V100 ops required")
    import torch.nn.functional as F

    dev = torch.device("cuda")
    ops.reserve_gemm_workspace(dev)
    torch.manual_seed(2027)

    # 1. Decode Attention B=33..64 bimodal regression (reproduces exact v100.5 B=56 Qwen3.5-4B crash pattern)
    # Mix of long sequences + short sequences + 0/-1 padding sentinels across B in {33, 48, 49, 52, 55, 56, 60, 64}
    for B, hkv, gq, D, page in [
        (56, 4, 4, 256, 128),
        (55, 4, 4, 256, 64),
        (52, 4, 4, 256, 128),
        (49, 4, 4, 256, 64),
        (33, 4, 4, 256, 64),
        (60, 2, 4, 512, 64),
        (56, 2, 4, 256, 128),
    ]:
        n_long = B // 2
        lens_list = [2048 + (i * 137) % 1024 for i in range(n_long)]
        lens_list += [64 + (i * 23) % 192 for i in range(B - n_long - 2)]
        lens_list += [0, -1]  # zero and negative padding sentinels
        max_l = max(max(lens_list), 1)
        max_p = (max_l + page - 1) // page
        nblks = 64
        kc = torch.randn(nblks, page, hkv, D, dtype=torch.float16, device=dev) * 0.15
        vc = torch.randn(nblks, page, hkv, D, dtype=torch.float16, device=dev) * 0.15
        q = torch.randn(B, hkv * gq, D, dtype=torch.float16, device=dev) * 0.15
        bt = torch.randint(0, nblks, (B, max_p), dtype=torch.int32, device=dev)
        lens = torch.tensor(lens_list, dtype=torch.int32, device=dev)
        scratch = torch.empty(ops.decode_attn_scratch_floats(B, hkv * gq, D, hkv), dtype=torch.float32, device=dev)
        scale = D ** -0.5
        o1 = torch.zeros_like(q)
        o2 = torch.zeros_like(q)
        torch.ops._attpatt_v100_ops.decode_attn_fp16(q, kc, vc, o1, bt, lens, scratch, scale, 0, 0.0)
        torch.ops._attpatt_v100_ops.decode_attn_fp16(q, kc, vc, o2, bt, lens, scratch, scale, 0, 0.0)
        assert torch.equal(o1, o2), f"Attn V17.2 non-deterministic at {(B, hkv, gq, D, page)}"
        # Spot-check FP32 reference on longest, mid, and shortest active rows
        for b_i in (0, n_long - 1, n_long, B - 3):
            lv = lens_list[b_i]
            blks = bt[b_i, : (lv + page - 1) // page].long()
            k_seq = kc[blks].reshape(-1, hkv, D)[:lv].float()
            v_seq = vc[blks].reshape(-1, hkv, D)[:lv].float()
            for hi in range(hkv):
                for gi in range(gq):
                    qh = hi * gq + gi
                    scores = (q[b_i, qh].float() @ k_seq[:, hi].T) * scale
                    ref_v = torch.softmax(scores, dim=-1) @ v_seq[:, hi]
                    err = (o1[b_i, qh].float() - ref_v).abs().max().item()
                    assert err < 2e-3, f"Attn V17.2 err={err} at {(B, hkv, gq, D, page)} row={b_i}"

    # 2. V17 Skinny-GEMM (K=256 direct PLE_up, BM=8 SK, BM=32 32x32 DB256 SK, fused_gu_act BM=32 SK)
    for M, N, K, has_bias in [
        (8, 2560, 256, False),
        (16, 2560, 256, True),
        (32, 2560, 256, False),
        (8, 4096, 12288, False),
        (8, 6144, 4096, True),
        (8, 2560, 9216, False),
        (32, 4096, 12288, False),
        (32, 6144, 4096, True),
        (32, 8192, 2560, False),
    ]:
        x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.05
        w = torch.randn(N, K, dtype=torch.float16, device=dev) * 0.05
        b = (torch.randn(N, dtype=torch.float16, device=dev) * 0.1) if has_bias else None
        y1 = ops.skinny_gemm(x, w, b)
        y2 = ops.skinny_gemm(x, w, b)
        assert torch.equal(y1, y2)
        ref = x.float() @ w.float().t() + (b.float() if b is not None else 0.0)
        assert (y1.float() - ref).abs().max().item() < 2e-2

    for M, D_mlp, K, act_type in [
        (32, 9216, 2560, 0),
        (32, 12288, 4096, 0),
        (32, 10240, 2560, 1),
    ]:
        x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.05
        w = torch.randn(2 * D_mlp, K, dtype=torch.float16, device=dev) * 0.05
        y1 = torch.ops._attpatt_v100_ops.fused_gate_up_act_mul_fp16(x, w, act_type)
        y2 = torch.ops._attpatt_v100_ops.fused_gate_up_act_mul_fp16(x, w, act_type)
        assert torch.equal(y1, y2)
        g, u = (x.float() @ w.float().t()).split(D_mlp, dim=-1)
        a = F.silu(g) if act_type == 0 else F.gelu(g, approximate="tanh")
        assert (y1.float() - (a * u).to(torch.float16).float()).abs().max().item() < 2e-2

    # 3. V10 sw_prefill page=64/128 fast-path (D=128/256/512) vs FP32 reference
    for D, nq, hkv, page, win, sc_val in [
        (128, 32, 8, 64, 0, 0.0),
        (256, 16, 4, 128, 0, 0.0),
        (256, 8, 2, 128, 512, 0.0),
        (512, 8, 2, 64, 0, 0.0),
    ]:
        T = 256
        nblks = 8
        kc = torch.randn(nblks, page, hkv, D, dtype=torch.float16, device=dev) * 0.15
        vc = torch.randn(nblks, page, hkv, D, dtype=torch.float16, device=dev) * 0.15
        q = torch.randn(T, nq, D, dtype=torch.float16, device=dev) * 0.15
        bt = torch.arange(nblks, dtype=torch.int32, device=dev).unsqueeze(0)
        cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
        sk = torch.tensor([T], dtype=torch.int32, device=dev)
        o1 = torch.empty_like(q)
        o2 = torch.empty_like(q)
        ops.sw_prefill(q, kc, vc, o1, bt, cu, sk, T, D ** -0.5, window=win, softcap=sc_val)
        ops.sw_prefill(q, kc, vc, o2, bt, cu, sk, T, D ** -0.5, window=win, softcap=sc_val)
        assert torch.equal(o1, o2)
        k_full = kc[: (T + page - 1) // page].reshape(-1, hkv, D)[:T].float()
        v_full = vc[: (T + page - 1) // page].reshape(-1, hkv, D)[:T].float()
        gq = nq // hkv
        for qi in (0, 63, 127, 255):
            k_lo = max(0, qi + 1 - win) if win > 0 else 0
            for hi in range(hkv):
                scores = (q[qi, hi * gq : (hi + 1) * gq].float() @ k_full[k_lo : qi + 1, hi].T) * (D ** -0.5)
                ref = torch.softmax(scores, dim=-1) @ v_full[k_lo : qi + 1, hi]
                err = (o1[qi, hi * gq : (hi + 1) * gq].float() - ref).abs().max().item()
                assert err < 2e-3, f"sw_prefill V10 err={err} at {(D, page, win)} qi={qi}"

    # 4. V5 GDN decode BV=16 noatomic (B=8, 32, 56, bh >= 256) vs BV=8 atomic parity & determinism
    for B in (8, 32, 56):
        H, HV = 16, 32
        D_qkv = (2 * H + HV) * 128
        qkv = torch.randn(B, D_qkv, dtype=torch.float16, device=dev) * 0.1
        z = torch.randn(B, HV, 128, dtype=torch.float16, device=dev) * 0.1
        b = torch.randn(B, HV, dtype=torch.float16, device=dev) * 0.1
        a = torch.randn(B, HV, dtype=torch.float16, device=dev) * 0.1
        cw = torch.randn(D_qkv, 4, dtype=torch.float16, device=dev) * 0.1
        cs1 = torch.randn(B + 4, D_qkv, 3, dtype=torch.float16, device=dev) * 0.1
        cs2 = cs1.clone()
        ss1 = torch.randn(B + 4, HV, 128, 128, dtype=torch.float32, device=dev) * 0.1
        ss2 = ss1.clone()
        A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.1
        dt_b = torch.randn(HV, dtype=torch.float16, device=dev) * 0.1
        nw = torch.ones(128, dtype=torch.float32, device=dev)
        idx = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
        idx[-1] = -1
        o1 = torch.empty(B, HV, 128, dtype=torch.float16, device=dev)
        o2 = torch.empty(B, HV, 128, dtype=torch.float16, device=dev)
        ops.gdn_decode_fused(qkv, z, b, a, cw, None, cs1, ss1, A_log, dt_b, nw, idx, o1, H, 128**-0.5, 1e-6, True)
        ops.gdn_decode_fused(qkv, z, b, a, cw, None, cs2, ss2, A_log, dt_b, nw, idx, o2, H, 128**-0.5, 1e-6, True)
        assert torch.equal(o1, o2) and torch.equal(ss1, ss2) and torch.equal(cs1, cs2)
        assert (o1[-1] == 0).all()


@pytest.mark.cpu
def test_v100_v18_switches_respect_off_and_non_sm70(monkeypatch):
    monkeypatch.setenv("ATTPATT_V100_GDN_PREFILL", "0")
    monkeypatch.setenv("ATTPATT_V100_FUSED_NORM_ROPE", "0")
    monkeypatch.setenv("ATTPATT_V100_FUSED_ACT_MUL", "0")
    assert ops.gdn_prefill_full_norm_enabled() is False
    assert ops.fused_qk_rmsnorm_rope_gate_enabled() is False
    assert ops.fused_sigmoid_gate_mul_enabled() is False

    monkeypatch.setenv("ATTPATT_V100_GDN_PREFILL", "1")
    monkeypatch.setenv("ATTPATT_V100_FUSED_NORM_ROPE", "1")
    monkeypatch.setenv("ATTPATT_V100_FUSED_ACT_MUL", "1")
    with patch.object(ops, "is_sm70", return_value=False), patch.object(
        ops, "available", return_value=True
    ):
        assert ops.gdn_prefill_full_norm_enabled() is False
        assert ops.fused_qk_rmsnorm_rope_gate_enabled() is False
        assert ops.fused_sigmoid_gate_mul_enabled() is False


@pytest.mark.skipif(
    not (torch.cuda.is_available() and ops.is_sm70() and ops.available()),
    reason="Requires V100 SM70 with compiled attpatt_v100_ops",
)
def test_sm70_v18_kernels_parity_and_determinism_gpu():
    import torch.nn.functional as F
    from vllm.kernels.triton.fused_sigmoid_gate_mul import fused_sigmoid_gate_mul
    from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate

    dev = torch.device("cuda")
    torch.manual_seed(18)

    # 1. Zero-SMEM Register-Shuffle QK-Norm+RoPE (D=128/256/512, full & partial rotary)
    for D, nq, nkv, rot, zc in [
        (128, 32, 8, 128, False),
        (256, 8, 2, 256, True),
        (512, 8, 2, 512, True),
        (256, 8, 2, 128, False),
    ]:
        T = 256
        qkv = torch.randn(T, (nq + 2 * nkv) * D, dtype=torch.float16, device=dev) * 0.2
        qw = torch.randn(D, dtype=torch.float16, device=dev) * 0.2
        kw = torch.randn(D, dtype=torch.float16, device=dev) * 0.2
        pos = torch.arange(T, dtype=torch.int64, device=dev)
        cs = torch.randn(T + 16, rot, dtype=torch.float16, device=dev) * 0.5
        qkv1, qkv2 = qkv.clone(), qkv.clone()
        torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
            qkv1, qw, kw, pos, cs, nq * D, nkv * D, D, rot, 1e-6, zc, True, False
        )
        torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
            qkv2, qw, kw, pos, cs, nq * D, nkv * D, D, rot, 1e-6, zc, True, False
        )
        assert torch.equal(qkv1, qkv2)
        hr = rot // 2
        c = cs[pos, :hr].float().unsqueeze(1)
        s = cs[pos, hr:rot].float().unsqueeze(1)
        for sl, w, nh in [
            (slice(0, nq * D), qw, nq),
            (slice(nq * D, (nq + nkv) * D), kw, nkv),
        ]:
            x0 = qkv[:, sl].view(T, nh, D).float()
            wf = w.float() + (1.0 if zc else 0.0)
            y = x0 * torch.rsqrt(x0.pow(2).mean(-1, keepdim=True) + 1e-6) * wf
            yr = y.clone()
            yr[..., :hr] = y[..., :hr] * c - y[..., hr:rot] * s
            yr[..., hr:rot] = y[..., hr:rot] * c + y[..., :hr] * s
            assert (qkv1[:, sl].view(T, nh, D).float() - yr).abs().max().item() < 5e-3

    # 2. Native SM70 fused_qk_rmsnorm_rope_gate (1D + 2D MRoPE, int32/int64) & fused_sigmoid_gate_mul
    for D, nq, nkv, rot, mrope, beta, pdtype in [
        (256, 16, 4, 64, None, 1.0, torch.int64),
        (256, 16, 4, 64, [11, 11, 10], 1.0, torch.int32),
        (128, 16, 4, 128, None, 0.0, torch.int64),
    ]:
        T = 128
        qg = torch.randn(T, nq * 2 * D, dtype=torch.float16, device=dev) * 0.2
        k = torch.randn(T, nkv * D, dtype=torch.float16, device=dev) * 0.2
        qw = torch.randn(D, dtype=torch.float16, device=dev) * 0.2
        kw = torch.randn(D, dtype=torch.float16, device=dev) * 0.2
        cs = torch.randn(256, rot, dtype=torch.float16, device=dev) * 0.5
        pos = torch.randint(0, 128, (3, T) if mrope else (T,), dtype=pdtype, device=dev)
        q1, k1, g1 = fused_qk_rmsnorm_rope_gate(
            qg, k, qw, kw, cs, pos, 1e-6, nq, nkv, D, rot, mrope, beta
        )
        q2, k2, g2 = fused_qk_rmsnorm_rope_gate(
            qg, k, qw, kw, cs, pos, 1e-6, nq, nkv, D, rot, mrope, beta
        )
        assert torch.equal(q1, q2) and torch.equal(k1, k2) and torch.equal(g1, g2)
        assert torch.equal(g1, qg.view(T, nq, 2, D)[:, :, 1, :].reshape(T, nq * D))
        sgm1 = fused_sigmoid_gate_mul(q1, g1)
        sgm2 = fused_sigmoid_gate_mul(q1, g1)
        assert torch.equal(sgm1, sgm2)
        assert (sgm1.float() - (q1.float() * torch.sigmoid(g1.float()))).abs().max().item() < 2e-3

    # 3. Conv1d V10 warp-parallel + gdn_prefill_full_norm (varlen multi-seq, bitwise vs unfused)
    H, HV = 16, 32
    Dqkv = (2 * H + HV) * 128
    seqlens = [17, 129, 366]
    L, N = sum(seqlens), len(seqlens)
    qkv = torch.randn(L, Dqkv, dtype=torch.float16, device=dev) * 0.1
    cw = torch.randn(Dqkv, 4, dtype=torch.float16, device=dev) * 0.1
    cb = torch.randn(Dqkv, dtype=torch.float16, device=dev) * 0.1
    cs_init = torch.randn(N + 2, Dqkv, 3, dtype=torch.float16, device=dev) * 0.1
    ssm_init = torch.randn(N + 2, HV, 128, 128, dtype=torch.float32, device=dev) * 0.05
    cidx = torch.arange(1, N + 1, dtype=torch.int32, device=dev)
    hinit = torch.tensor([True, False, True], dtype=torch.bool, device=dev)
    qsl = torch.tensor([0, 17, 146, 512], dtype=torch.int32, device=dev)
    a = torch.randn(L, HV, dtype=torch.float16, device=dev) * 0.1
    b = torch.randn(L, HV, dtype=torch.float16, device=dev) * 0.1
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.1
    dt_b = torch.randn(HV, dtype=torch.float16, device=dev) * 0.1
    z = torch.randn(L, HV * 128, dtype=torch.float16, device=dev) * 0.2
    nw = torch.ones(128, dtype=torch.float16, device=dev)
    cs_a, cs_b = cs_init.clone(), cs_init.clone()
    ssm_a, ssm_b = ssm_init.clone(), ssm_init.clone()
    out_a = torch.empty(L, HV, 128, dtype=torch.float16, device=dev)
    out_b = torch.empty(L, HV, 128, dtype=torch.float16, device=dev)
    ops.gdn_prefill_full_norm(
        qkv, cw, cb, cs_a, ssm_a, hinit, cidx, cidx, hinit, qsl, None,
        a, b, A_log, dt_b, z, nw, out_a, H, 128**-0.5, 1e-6, True, True,
    )
    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    ci = prepare_chunk_indices(qsl, 64).to(torch.int32).contiguous()
    ws16 = torch.empty(L * (2 * H + 2 * HV) * 128, dtype=torch.float16, device=dev)
    ws32 = torch.empty(2 * ((L * HV + 63) & ~63), dtype=torch.float32, device=dev)
    torch.ops._attpatt_v100_ops.gdn_prefill_full_fp16(
        qkv, cw, cb, cs_b, ssm_b, hinit, cidx, cidx, hinit, qsl, ci,
        a, b, A_log, dt_b, out_b, ws16, ws32, H, 128**-0.5,
    )
    ops.gdn_gated_rmsnorm(out_b.view(L, HV * 128), z, nw, out_b.view(L, HV * 128), 1e-6, HV, 128, True, True)
    assert torch.equal(out_a, out_b) and torch.equal(cs_a, cs_b) and torch.equal(ssm_a, ssm_b)

    # 4. SW Prefill GQA-4 Packed fast paths (D=128 L<=768, D=256/512 L>=2560)
    for D, nq, hkv, seqlens_sw, win in [
        (128, 32, 8, [193, 319], 128),
        (256, 16, 4, [2600], 0),
        (512, 8, 2, [2600], 0),
    ]:
        page = 16
        L_sw = sum(seqlens_sw)
        maxL = max(seqlens_sw)
        max_blk = (maxL + page - 1) // page
        n_phys = sum((s + page - 1) // page for s in seqlens_sw) + 2
        kc = torch.randn(n_phys, page, hkv, D, dtype=torch.float16, device=dev) * 0.15
        vc = torch.randn(n_phys, page, hkv, D, dtype=torch.float16, device=dev) * 0.15
        q_sw = torch.randn(L_sw, nq, D, dtype=torch.float16, device=dev) * 0.15
        bt = torch.zeros((len(seqlens_sw), max_blk), dtype=torch.int32, device=dev)
        cur = 0
        for i, s in enumerate(seqlens_sw):
            nb = (s + page - 1) // page
            bt[i, :nb] = torch.arange(cur, cur + nb, dtype=torch.int32, device=dev)
            cur += nb
        cu = torch.tensor([0] + [sum(seqlens_sw[: i + 1]) for i in range(len(seqlens_sw))], dtype=torch.int32, device=dev)
        sk = torch.tensor(seqlens_sw, dtype=torch.int32, device=dev)
        o1, o2 = torch.empty_like(q_sw), torch.empty_like(q_sw)
        ops.sw_prefill(q_sw, kc, vc, o1, bt, cu, sk, maxL, D**-0.5, window=win, softcap=0.0)
        ops.sw_prefill(q_sw, kc, vc, o2, bt, cu, sk, maxL, D**-0.5, window=win, softcap=0.0)
        assert torch.equal(o1, o2)
        gq = nq // hkv
        for si, s in enumerate(seqlens_sw):
            s0 = cu[si].item()
            idx = torch.arange(s, device=dev)
            kf = kc[bt[si, idx // page], idx % page].float()
            vf = vc[bt[si, idx // page], idx % page].float()
            for qi in (0, 63, s - 1):
                k_lo = max(0, qi + 1 - win) if win > 0 else 0
                for hi in range(hkv):
                    sc = (q_sw[s0 + qi, hi * gq : (hi + 1) * gq].float() @ kf[k_lo : qi + 1, hi].T) * (D**-0.5)
                    ref = torch.softmax(sc, dim=-1) @ vf[k_lo : qi + 1, hi]
                    assert (o1[s0 + qi, hi * gq : (hi + 1) * gq].float() - ref).abs().max().item() < 3e-3

    # 5. Fast Gemma-4 PLE gate (M=1/8/32) & K<=256 up-proj (M=1/8/32)
    for M in (1, 8, 32):
        x = torch.randn(M, 2560, dtype=torch.float16, device=dev) * 0.1
        wg = torch.randn(256, 2560, dtype=torch.float16, device=dev) * 0.1
        ple = torch.randn(M, 256, dtype=torch.float16, device=dev) * 0.1
        w_up = torch.randn(2560, 256, dtype=torch.float16, device=dev) * 0.1
        p1 = torch.ops._attpatt_v100_ops.fused_ple_gate_gelu_mul_fp16(x, wg, ple)
        p2 = torch.ops._attpatt_v100_ops.fused_ple_gate_gelu_mul_fp16(x, wg, ple)
        assert torch.equal(p1, p2)
        assert (p1.float() - F.gelu(x.float() @ wg.float().T, approximate="tanh") * ple.float()).abs().max().item() < 5e-3
        u1 = ops.skinny_gemm(ple, w_up, None)
        u2 = ops.skinny_gemm(ple, w_up, None)
        assert torch.equal(u1, u2)
        assert (u1.float() - ple.float() @ w_up.float().T).abs().max().item() < 5e-3


@pytest.mark.cpu
def test_audit_fixes_cpu():
    from vllm.attpatt_v100 import gemm as v100_gemm
    from vllm.model_executor.layers.fused_qk_norm_rope import _SM70_QKRG_CACHE

    # A-P0-1: fixed-point Split-K FMA never yields empty splits on K in {4104..6144}
    for m in (1, 2, 4):
        for n in (64, 128, 256):
            for k in (4104, 4608, 5120, 5376, 6144):
                sk = ops.skinny_gemm_split_k(m, n, k)
                assert sk >= 1
                if sk > 1:
                    k_per = ((k + sk - 1) // sk + 7) & ~7
                    assert (sk - 1) * k_per < k

    # A-P2-2: K=0 empty linear avoids ZeroDivisionError
    x0 = torch.empty((4, 0), dtype=torch.float16)
    w0 = torch.empty((8, 0), dtype=torch.float16)
    out0 = v100_gemm.gemm(x0, w0, None)
    assert out0.shape == (4, 8) and (out0 == 0).all()

    # C-P0-2: QKRG capability cache is per-device dict
    assert isinstance(_SM70_QKRG_CACHE, dict)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not ops.is_sm70(),
    reason="Requires SM70 (V100) GPU",
)
def test_audit_fixes_gpu():
    import math
    import torch.nn.functional as F
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5RMSNorm
    from vllm.v1.worker.gpu.dlm import score as dlm_score

    if not ops.available():
        pytest.skip("attpatt V100 native ops library not loaded")
    op = torch.ops._attpatt_v100_ops
    dev = torch.device("cuda")
    torch.manual_seed(0)

    # A-P0-1: Split-K FMA empty-split stale workspace poison guard
    for m, n, k in ((1, 64, 5120), (2, 128, 4104), (4, 256, 4608)):
        x = torch.randn(m, k, dtype=torch.float16, device=dev) * 0.1
        w = torch.randn(n, k, dtype=torch.float16, device=dev) * 0.1
        ws = torch.full((32 * m * n,), 999.0, dtype=torch.float32, device=dev)
        y = torch.empty(m, n, dtype=torch.float16, device=dev)
        op.skinny_gemm_fp16(x, w, None, ws, y)
        assert (y.float() - F.linear(x, w).float()).abs().max().item() < 0.05

    # A-P0-2 / B-P0-1: multi-stream concurrent execution + fresh-stream capture
    s1, s2 = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
    x1 = torch.randn(2, 5120, dtype=torch.float16, device=dev) * 0.1
    w1 = torch.randn(128, 5120, dtype=torch.float16, device=dev) * 0.1
    ws1 = torch.empty(32 * 2 * 128, dtype=torch.float32, device=dev)
    ws2 = torch.empty(32 * 2 * 128, dtype=torch.float32, device=dev)
    y1, y2 = torch.empty(2, 128, dtype=torch.float16, device=dev), torch.empty(
        2, 128, dtype=torch.float16, device=dev
    )
    with torch.cuda.stream(s1):
        op.skinny_gemm_fp16(x1, w1, None, ws1, y1)
    with torch.cuda.stream(s2):
        op.skinny_gemm_fp16(x1, w1, None, ws2, y2)
    torch.cuda.synchronize()
    assert torch.equal(y1, y2)

    # B-P1-4: GDN conv1d SiLU extreme negative inputs must stay finite
    t, hk, hv, d = 4, 2, 4, 128
    c_qkv = (2 * hk + hv) * d
    mq = torch.full((t, c_qkv), -10000.0, dtype=torch.float16, device=dev)
    cw = torch.zeros((c_qkv, 4), dtype=torch.float16, device=dev)
    cw[:, 3] = 1.0
    qo = torch.empty((t, hk, d), dtype=torch.float16, device=dev)
    ko = torch.empty((t, hk, d), dtype=torch.float16, device=dev)
    vo = torch.empty((t, hv, d), dtype=torch.float16, device=dev)
    go = torch.empty((t, hv), dtype=torch.float32, device=dev)
    bo = torch.empty((t, hv), dtype=torch.float32, device=dev)
    op.fused_conv1d_post_conv_prefill_fp16(
        mq,
        cw,
        torch.zeros((c_qkv,), dtype=torch.float16, device=dev),
        torch.zeros((1, c_qkv, 3), dtype=torch.float16, device=dev),
        torch.tensor([False], dtype=torch.bool, device=dev),
        torch.tensor([0], dtype=torch.int32, device=dev),
        torch.tensor([0, t], dtype=torch.int32, device=dev),
        torch.tensor([[0, 0]], dtype=torch.int32, device=dev),
        torch.zeros((t, hv), dtype=torch.float16, device=dev),
        torch.zeros((t, hv), dtype=torch.float16, device=dev),
        torch.zeros((hv,), dtype=torch.float32, device=dev),
        torch.zeros((hv,), dtype=torch.float32, device=dev),
        qo,
        ko,
        vo,
        go,
        bo,
    )
    assert torch.isfinite(vo).all() and vo.abs().max().item() == 0.0

    # A-P1-2 / A-P1-3: DLM argmax_conf sentinel & FP16 softmax overflow
    x_neg = torch.full((1, 256), -3.0e38, dtype=torch.float32, device=dev)
    x_neg[:, 1] = -2.0e38
    assert op.dlm_argmax_conf(x_neg, 0)[0].item() == 1
    x_ovf = torch.full((2, 256), 10000.0, dtype=torch.float16, device=dev)
    _, conf_pt = dlm_score._argmax_conf_torch(x_ovf, 0)
    _, conf_cu = op.dlm_argmax_conf(x_ovf, 0)
    assert (conf_pt - 1.0 / 256.0).abs().max().item() < 1e-5
    assert (conf_cu - 1.0 / 256.0).abs().max().item() < 1e-5

    # C-P0-3: non-contiguous Qwen3_5RMSNorm in-place update
    norm = Qwen3_5RMSNorm(128, eps=1e-6).to(device=dev, dtype=torch.float16)
    x_nc = torch.randn(128, 4, dtype=torch.float16, device=dev).transpose(0, 1)
    r_nc = torch.randn(128, 4, dtype=torch.float16, device=dev).transpose(0, 1)
    r_ref = (r_nc.float() + x_nc.float()).half()
    xo, ro = norm(x_nc, r_nc)
    assert xo is x_nc and ro is r_nc
    assert (r_nc.float() - r_ref.float()).abs().max().item() < 1e-2

    # B-P1-1 / B-P1-2: pure FP32 sample_topk logprob exactness on 8-way tie
    lg = torch.full((2, 256), -20.0, dtype=torch.float16, device=dev)
    lg[:, :8] = 5.0
    lp_vals = torch.empty((2, 3), dtype=torch.float32, device=dev)
    op.fused_sample_topk_fp16(
        lg,
        torch.arange(2, dtype=torch.int32, device=dev),
        torch.zeros(2, dtype=torch.int64, device=dev),
        torch.ones(2, dtype=torch.float32, device=dev),
        torch.full((2,), 2, dtype=torch.int32, device=dev),
        torch.ones(2, dtype=torch.float32, device=dev),
        torch.zeros(2, dtype=torch.float32, device=dev),
        torch.tensor([1, 2], dtype=torch.int64, device=dev),
        torch.ones(2, dtype=torch.float32, device=dev),
        torch.zeros(2, dtype=torch.float32, device=dev),
        torch.empty((0, 0), dtype=torch.int32, device=dev),
        torch.empty((0, 0), dtype=torch.int32, device=dev),
        torch.empty((2 * 520,), dtype=torch.int32, device=dev),
        torch.empty(2, dtype=torch.int64, device=dev),
        torch.empty((2, 3), dtype=torch.int64, device=dev),
        lp_vals,
        torch.empty(2, dtype=torch.int64, device=dev),
        64,
        2,
        True,
        False,
        False,
        False,
    )
    assert (lp_vals[:, 0] + math.log(8.0)).abs().max().item() < 1e-3


@pytest.mark.skipif(
    not torch.cuda.is_available() or not ops.is_sm70(),
    reason="Requires SM70 (V100) GPU",
)
def test_wave3_v100_9_pillars_parity_and_determinism_gpu():
    import math
    import torch.nn.functional as F

    if not ops.available():
        pytest.skip("attpatt V100 native ops library not loaded")
    op = torch.ops._attpatt_v100_ops
    dev = torch.device("cuda")
    torch.manual_seed(2026)

    # Pillar 1: Fused GateUp SiLU & GeLU-tanh (M-group swizzle + K<3584 gate)
    for act_type in (0, 1):
        for M, D, K in ((312, 9216, 2560), (512, 9216, 2560), (2560, 10240, 2560)):
            x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.1
            w = torch.randn(2 * D, K, dtype=torch.float16, device=dev) * 0.1
            y1 = op.fused_gate_up_act_mul_fp16(x, w, act_type)
            y2 = op.fused_gate_up_act_mul_fp16(x, w, act_type)
            assert torch.equal(y1, y2)
            idx = torch.linspace(0, M - 1, min(M, 128), device=dev).long()
            xs = x[idx].float()
            g_ref, u_ref = xs @ w[:D].float().T, xs @ w[D:].float().T
            a_ref = (
                F.silu(g_ref)
                if act_type == 0
                else F.gelu(g_ref, approximate="tanh")
            )
            ref = (a_ref * u_ref).half().float()
            assert (y1[idx].float() - ref).abs().max().item() < 2e-2

    # Pillar 2: GQA-4/8 D=128 2-M-Tile + generalized D=256 SW varlen & prefix-cache
    page = 16
    for D, Hq, Hkv, win in ((128, 32, 8, 512), (128, 32, 4, 0), (256, 16, 4, 512)):
        ms, ls = [37, 1024], [53, 1200]
        tot_m = sum(ms)
        max_blk = max((seq_l + page - 1) // page for seq_l in ls)
        tot_blk = sum((seq_l + page - 1) // page for seq_l in ls)
        q = torch.randn(tot_m, Hq, D, dtype=torch.float16, device=dev) * 0.2
        kc = torch.randn(tot_blk, page, Hkv, D, dtype=torch.float16, device=dev) * 0.2
        vc = torch.randn(tot_blk, page, Hkv, D, dtype=torch.float16, device=dev) * 0.2
        bt = torch.zeros((len(ms), max_blk), dtype=torch.int32, device=dev)
        off = 0
        for i, seq_l in enumerate(ls):
            nb = (seq_l + page - 1) // page
            bt[i, :nb] = torch.arange(off, off + nb, dtype=torch.int32, device=dev)
            off += nb
        cu = torch.tensor([0, ms[0], tot_m], dtype=torch.int32, device=dev)
        sk = torch.tensor(ls, dtype=torch.int32, device=dev)
        o1, o2 = torch.empty_like(q), torch.empty_like(q)
        scale = 1.0 / math.sqrt(D)
        op.sw_prefill_fp16(q, kc, vc, o1, bt, cu, sk, max(ms), scale, win, 0.0)
        op.sw_prefill_fp16(q, kc, vc, o2, bt, cu, sk, max(ms), scale, win, 0.0)
        assert torch.equal(o1, o2)
        gq = Hq // Hkv
        for r in range(len(ms)):
            q0, M, seq_l = int(cu[r].item()), ms[r], ls[r]
            idx = torch.arange(seq_l, device=dev)
            kf = kc[bt[r, idx // page], idx % page].float()
            vf = vc[bt[r, idx // page], idx % page].float()
            for qi in (0, min(31, M - 1), M - 1):
                q_abs = (seq_l - M) + qi
                k_lo = max(0, q_abs - win + 1) if win > 0 else 0
                for hkv in range(Hkv):
                    h0, h1 = hkv * gq, (hkv + 1) * gq
                    qh = q[q0 + qi, h0:h1].float()
                    sc = (qh @ kf[k_lo : q_abs + 1, hkv].T) * scale
                    ref = torch.softmax(sc, dim=-1) @ vf[k_lo : q_abs + 1, hkv]
                    err = (o1[q0 + qi, h0:h1].float() - ref).abs().max().item()
                    assert err < 3e-3

    # Pillar 3: GDN V10 parallel G_gva=2 inv + 4-sync BV64 & 5-sync BV32
    for Hg, HV, L in ((16, 32, 65), (16, 32, 640), (16, 16, 128)):
        D = 128
        q = torch.randn(1, L, Hg, D, device=dev, dtype=torch.float16) * 0.15
        k = torch.randn(1, L, Hg, D, device=dev, dtype=torch.float16) * 0.15
        v = torch.randn(1, L, HV, D, device=dev, dtype=torch.float16) * 0.15
        g = -torch.rand(1, L, HV, device=dev, dtype=torch.float32) * 0.15
        beta = torch.rand(1, L, HV, device=dev, dtype=torch.float32) * 0.5
        h0 = torch.randn(1, HV, D, D, device=dev, dtype=torch.float32) * 0.1
        cu = torch.tensor([0, L], device=dev, dtype=torch.int32)
        nch = (L + 63) // 64
        ci = torch.stack(
            [torch.zeros(nch, dtype=torch.int32), torch.arange(nch, dtype=torch.int32)],
            dim=1,
        ).to(dev)
        g_cs = torch.empty_like(g)
        for c0 in range(0, L, 64):
            g_cs[:, c0 : min(c0 + 64, L)] = g[:, c0 : min(c0 + 64, L)].cumsum(dim=1)
        o1, ht1 = torch.empty_like(v), torch.empty_like(h0)
        o2, ht2 = torch.empty_like(v), torch.empty_like(h0)
        sc_gdn = D**-0.5
        op.gdn_chunk_prefill_fp16(
            q, k, v, g_cs, beta, h0, cu, ci, None, o1, ht1, None, sc_gdn
        )
        op.gdn_chunk_prefill_fp16(
            q, k, v, g_cs, beta, h0, cu, ci, None, o2, ht2, None, sc_gdn
        )
        assert torch.equal(o1, o2) and torch.equal(ht1, ht2)
        # Pure PyTorch FP32 recurrence ground truth (zero kernel self-comparison)
        G = HV // Hg
        qf = q[0].float().repeat_interleave(G, dim=1)
        kf = k[0].float().repeat_interleave(G, dim=1)
        vf, gf, bf = v[0].float(), g[0].float(), beta[0].float()
        h = h0[0].float().clone()
        outs = []
        for t in range(L):
            h = h * torch.exp(gf[t]).unsqueeze(-1).unsqueeze(-1)
            kh = torch.einsum("hvk,hk->hv", h, kf[t])
            delta = bf[t].unsqueeze(-1) * (vf[t] - kh)
            h = h + torch.einsum("hv,hk->hvk", delta, kf[t])
            outs.append(torch.einsum("hvk,hk->hv", h, qf[t]) * sc_gdn)
        o_ref = torch.stack(outs, dim=0).unsqueeze(0).half()
        assert (o1.float() - o_ref.float()).abs().max().item() < 3e-3
        assert (ht1[0] - h).abs().max().item() < 3e-3

    # Pillar 4: B=32 skinny-GEMM zero-lock DB128 / pure-DP / 2-CTA/SM DB128-SK routing
    p4_shapes = (
        (4096, 4096),
        (6144, 4096),
        (4096, 12288),
        (12288, 2560),
        (2560, 9216),
    )
    for M in (17, 32):
        for N, K in p4_shapes:
            x = torch.randn(M, K, dtype=torch.float16, device=dev) * 0.15
            w = torch.randn(N, K, dtype=torch.float16, device=dev) * 0.15
            b = torch.randn(N, dtype=torch.float16, device=dev) * 0.1
            y1 = ops.skinny_gemm(x, w, b)
            y2 = ops.skinny_gemm(x, w, b)
            assert torch.equal(y1, y2)
            ref = F.linear(x.float(), w.float(), b.float())
            cb = F.linear(x, w, b)
            assert (y1.float() - ref).abs().max().item() <= max(
                (cb.float() - ref).abs().max().item() * 1.5, 5e-3
            )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and ops.is_sm70() and ops.available()),
    reason="Requires V100 SM70 with compiled attpatt_v100_ops",
)
def test_v100_10_p0_bimodal_attn_and_fp16_gdn_prefill_gpu():
    """Verify V18 bimodal decode_attn (B=32/56, uniform & skewed) and FP16 ssm_state GDN prefill."""
    import math

    torch.manual_seed(20261222)
    dev = torch.device("cuda")

    # 1) V18 decode_attn: bimodal B=56 (p=576, D=256), bimodal B=32 (D=128), uniform B=56 all_single
    for slens, hq, hkv, d, page in (
        ([4096] * 10 + [128] * 46, 16, 4, 256, 576),
        ([4096] * 4 + [128] * 28, 32, 8, 128, 16),
        ([1024] * 56, 16, 4, 256, 576),
        ([2048] * 8 + [128] * 56, 8, 2, 512, 16),
    ):
        ops._reset_for_tests()
        B = len(slens)
        max_blks = max((s + page - 1) // page for s in slens)
        tot_blks = sum((s + page - 1) // page for s in slens) + 2
        q = torch.randn(B, hq, d, dtype=torch.float16, device=dev) * 0.2
        kc = torch.randn(tot_blks, page, hkv, d, dtype=torch.float16, device=dev) * 0.2
        vc = torch.randn(tot_blks, page, hkv, d, dtype=torch.float16, device=dev) * 0.2
        bt = torch.zeros(B, max_blks, dtype=torch.int32, device=dev)
        cur = 0
        for i_req, s in enumerate(slens):
            nb = (s + page - 1) // page
            bt[i_req, :nb] = torch.arange(cur, cur + nb, dtype=torch.int32, device=dev)
            cur += nb
        seq_t = torch.tensor(slens, dtype=torch.int32, device=dev)
        scale = 1.0 / math.sqrt(d)
        ops.reserve(dev, max(B, 64), hq, head_dim=d, num_kv_heads=hkv)

        o1 = torch.empty_like(q)
        o2 = torch.empty_like(q)
        ops.decode_attention(q, kc, vc, o1, bt, seq_t, scale)
        ops.decode_attention(q, kc, vc, o2, bt, seq_t, scale)
        assert torch.equal(o1, o2), "Non-deterministic decode_attention output"

        # Spot-check first long + last short sequence against exact FP32 reference
        gq = hq // hkv
        for i_chk in (0, B - 1):
            s = slens[i_chk]
            nb = (s + page - 1) // page
            blks = bt[i_chk, :nb]
            k_ref = kc[blks].reshape(nb * page, hkv, d)[:s].float().repeat_interleave(gq, dim=1)
            v_ref = vc[blks].reshape(nb * page, hkv, d)[:s].float().repeat_interleave(gq, dim=1)
            qf = q[i_chk].float()
            scores = torch.einsum("hd,shd->hs", qf, k_ref) * scale
            probs = torch.softmax(scores, dim=-1)
            ref = torch.einsum("hs,shd->hd", probs, v_ref)
            err = (o1[i_chk].float() - ref).abs().max().item()
            assert err < 5e-3, f"decode_attn mismatch (B={B},D={d},i={i_chk}): {err}"

        # CUDA Graph capture & replay on warmed capture stream (exercises FUSE_COMBINE=true)
        og = torch.empty_like(q)
        cap_stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(cap_stream):
            ops.decode_attention(q, kc, vc, og, bt, seq_t, scale)
        cap_stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cap_stream):
            ops.decode_attention(q, kc, vc, og, bt, seq_t, scale)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(og, o1)
        ops._reset_for_tests()

    # 2) GDN prefill_full_norm with FP16 ssm_state (BV64 L=256 and BV32 L=1024, non-zero slot=1)
    Hg, HV = 16, 32
    conv_dim = (2 * Hg + HV) * 128
    sc_gdn = 1.0 / math.sqrt(128.0)
    for L in (256, 1024):
        for has_init_val in (False, True):
            mixed = torch.randn(L, conv_dim, dtype=torch.float16, device=dev) * 0.15
            cw = torch.randn(conv_dim, 4, dtype=torch.float16, device=dev) * 0.1
            cs_f32 = torch.randn(2, conv_dim, 3, dtype=torch.float16, device=dev) * 0.1
            cs_f16 = cs_f32.clone()
            cs_slot0_ref = cs_f16[0].clone()
            ss_init_f16 = torch.randn(2, HV, 128, 128, dtype=torch.float16, device=dev) * 0.05
            if not has_init_val:
                ss_init_f16[1].zero_()
            ss_slot0_ref = ss_init_f16[0].clone()
            ss_f32 = ss_init_f16.float().clone()
            ss_f16 = ss_init_f16.clone()
            has_init = torch.tensor([has_init_val], dtype=torch.bool, device=dev)
            sidx = torch.tensor([1], dtype=torch.int32, device=dev)
            qsl = torch.tensor([0, L], dtype=torch.int32, device=dev)
            n_ch = (L + 63) // 64
            cidx = torch.stack(
                [torch.zeros(n_ch, dtype=torch.int32), torch.arange(n_ch, dtype=torch.int32)],
                dim=1,
            ).to(dev)
            a = torch.randn(L, HV, dtype=torch.float16, device=dev) * 0.1
            b = torch.randn(L, HV, dtype=torch.float16, device=dev) * 0.1
            a_log = torch.zeros(HV, dtype=torch.float32, device=dev)
            dt_bias = torch.zeros(HV, dtype=torch.float16, device=dev)
            z_flat = torch.randn(L, HV * 128, dtype=torch.float16, device=dev) * 0.2
            nw = torch.ones(128, dtype=torch.float16, device=dev)
            o_f32 = torch.empty(L, HV * 128, dtype=torch.float16, device=dev)
            o_f16 = torch.empty(L, HV * 128, dtype=torch.float16, device=dev)

            ops.gdn_prefill_full_norm(
                mixed, cw, None, cs_f32, ss_f32, has_init, sidx, sidx, has_init,
                qsl, cidx, a, b, a_log, dt_bias, z_flat, nw, o_f32,
                Hg, sc_gdn, 1e-6, True, True,
            )
            ops.gdn_prefill_full_norm(
                mixed, cw, None, cs_f16, ss_f16, has_init, sidx, sidx, has_init,
                qsl, cidx, a, b, a_log, dt_bias, z_flat, nw, o_f16,
                Hg, sc_gdn, 1e-6, True, True,
            )
            assert torch.equal(o_f16, o_f32), f"FP16-state GDN output diverged (L={L}, init={has_init_val})"
            assert torch.equal(ss_f16[1], ss_f32[1].half()), f"FP16-state GDN final_state diverged (L={L}, init={has_init_val})"
            assert torch.equal(ss_f16[0], ss_slot0_ref), "Slot 0 ssm_state corrupted!"
            assert torch.equal(cs_f16[0], cs_slot0_ref), "Slot 0 conv_state corrupted!"


@pytest.mark.skipif(
    not (torch.cuda.is_available() and ops.is_sm70() and ops.available()),
    reason="Requires V100 SM70 with compiled attpatt_v100_ops",
)
def test_v100_11_dlm_fused_lmh_and_bidir_v3_gpu():
    """Verify V11 fused dlm_masked_lm_head_argmax_conf (all M regimes, SWZ=8,
    V_org<V, intra-lane/warp/tile ties, CUDA Graph _retired safety) and
    bidir_attn_d128 V3 (MHA & GQA flat L*gq packing, BM=64 & BM=128, varlen)."""
    import math

    from vllm.v1.worker.gpu.dlm import score as dlm_score

    torch.manual_seed(20261222)
    dev = torch.device("cuda")
    ops._reset_for_tests()

    # 1) 2-regime fused dlm_masked_lm_head_argmax_conf (64x128x64 & 128x128x32)
    for K, V, V_org in ((64, 512, 495), (256, 4096, 4079), (512, 2048, 2048)):
        lm_w = torch.randn(V, K, dtype=torch.float16, device=dev) * 0.08
        N = 300
        hidden = torch.randn(N + 8, K, dtype=torch.float16, device=dev) * 0.3
        h_rows = torch.arange(4, 4 + N, dtype=torch.int64, device=dev)
        f_idx = torch.arange(N, dtype=torch.int64, device=dev)
        for mode in (0, 1):
            for m_masked in (0, 1, 7, 32, 33, 64, 65, 128, 129, 257):
                is_mask = torch.zeros(N, dtype=torch.bool, device=dev)
                if m_masked > 0:
                    perm = torch.randperm(N, device=dev)[:m_masked]
                    is_mask[perm] = True
                x0_init = torch.full((N,), -777, dtype=torch.int64, device=dev)
                conf_init = torch.full((N,), -99.0, dtype=torch.float32, device=dev)
                x0_1, conf_1 = x0_init.clone(), conf_init.clone()
                x0_2, conf_2 = x0_init.clone(), conf_init.clone()
                ops.dlm_masked_lm_head_argmax_conf(
                    hidden, h_rows, f_idx, is_mask, lm_w, x0_1, conf_1, V_org, mode
                )
                ops.dlm_masked_lm_head_argmax_conf(
                    hidden, h_rows, f_idx, is_mask, lm_w, x0_2, conf_2, V_org, mode
                )
                assert torch.equal(x0_1, x0_2) and torch.equal(conf_1, conf_2)
                assert torch.equal(x0_1[~is_mask], x0_init[~is_mask])
                assert torch.equal(conf_1[~is_mask], conf_init[~is_mask])
                if m_masked > 0:
                    m_pos = is_mask.nonzero(as_tuple=False).squeeze(-1)
                    ref_logits = hidden[h_rows[m_pos]].float() @ lm_w[:V_org].float().T
                    ref_x0, ref_conf = dlm_score._argmax_conf_torch(ref_logits, mode)
                    assert torch.equal(x0_1[m_pos], ref_x0), (
                        f"argmax mismatch K={K},V={V},V_org={V_org},"
                        f"M={m_masked},mode={mode}"
                    )
                    err = (conf_1[m_pos] - ref_conf).abs().max().item()
                    assert err < 2e-3, (
                        f"conf err={err} at K={K},V={V},V_org={V_org},"
                        f"M={m_masked},mode={mode}"
                    )

    # 1b) Exercise SWZ=8 transitions in both regimes:
    #     64x128x64 (K%1024!=0, M=512/513) and 128x128x32 (K=1024, M=1024/1025)
    for K_swz, V_swz, V_org_swz, m_list in (
        (128, 512, 500, (512, 513)),
        (1024, 512, 500, (128, 129, 1024, 1025)),
        (1024, 1280, 1200, (1050,)),
    ):
        N_swz = max(m_list) + 64
        h_swz = torch.randn(N_swz, K_swz, dtype=torch.float16, device=dev) * 0.25
        w_swz = torch.randn(V_swz, K_swz, dtype=torch.float16, device=dev) * 0.08
        hr_swz = torch.arange(N_swz, dtype=torch.int64, device=dev)
        fi_swz = torch.arange(N_swz, dtype=torch.int64, device=dev)
        for M_swz in m_list:
            im_swz = torch.zeros(N_swz, dtype=torch.bool, device=dev)
            im_swz[:M_swz] = True
            for mode in (0, 1):
                x0_s = torch.full((N_swz,), -1, dtype=torch.int64, device=dev)
                cf_s = torch.full((N_swz,), -1.0, dtype=torch.float32, device=dev)
                ops.dlm_masked_lm_head_argmax_conf(
                    h_swz, hr_swz, fi_swz, im_swz, w_swz, x0_s, cf_s, V_org_swz, mode
                )
                ref_l = h_swz[:M_swz].float() @ w_swz[:V_org_swz].float().T
                rx0, rcf = dlm_score._argmax_conf_torch(ref_l, mode)
                assert torch.equal(x0_s[:M_swz], rx0)
                assert (cf_s[:M_swz] - rcf).abs().max().item() < 2e-3
                assert (x0_s[M_swz:] == -1).all()

    # 2) Adversarial tie-breaking: intra-lane, intra-warp, inter-warp, inter-tile,
    #    padded V_org, all-invalid wn=1 tile boundary (V_org=128/129), and V_org=1.
    K, V = 64, 512
    hid = torch.zeros(140, K, dtype=torch.float16, device=dev)
    hid[:, 0] = 1.0
    hr = torch.arange(140, dtype=torch.int64, device=dev)
    fi = torch.arange(140, dtype=torch.int64, device=dev)
    tie_sets = (
        ([0, 1], 450, 0),          # intra-lane tie
        ([0, 2, 8], 450, 0),       # intra-warp shfl_xor(2/8) tie
        ([0, 32, 64], 450, 0),     # inter-warp sP merge tie
        ([37, 193, 400], 450, 37), # cross-tile combine tie
    )
    for idxs, v_org, exp_idx in tie_sets:
        lm_w = torch.zeros(V, K, dtype=torch.float16, device=dev)
        for ti in idxs:
            lm_w[ti, 0] = 4.0
        lm_w[500, 0] = 10.0  # padded >= v_org, must be ignored
        for m_cnt in (1, 33, 70, 135):
            im = torch.zeros(140, dtype=torch.bool, device=dev)
            im[:m_cnt] = True
            for mode in (0, 1):
                x0 = torch.full((140,), -1, dtype=torch.int64, device=dev)
                cf = torch.full((140,), -1.0, dtype=torch.float32, device=dev)
                ops.dlm_masked_lm_head_argmax_conf(
                    hid, hr, fi, im, lm_w, x0, cf, v_org, mode
                )
                assert (x0[:m_cnt] == exp_idx).all()
                if mode == 1:
                    assert cf[:m_cnt].abs().max().item() < 1e-6
                else:
                    n_tie = len(idxs)
                    exp_p1 = 1.0 / (n_tie + (v_org - n_tie) * math.exp(-4.0))
                    assert (cf[:m_cnt] - exp_p1).abs().max().item() < 1e-5

    # Tile-boundary V_org in {1, 128, 129} across single- and multi-tile M
    lm_w = torch.zeros(V, K, dtype=torch.float16, device=dev)
    lm_w[0, 0] = 2.0
    lm_w[127, 0] = 3.0
    lm_w[128, 0] = 5.0
    for m_cnt in (1, 70):
        im1 = torch.zeros(140, dtype=torch.bool, device=dev)
        im1[:m_cnt] = True
        for v_org, exp_idx in ((1, 0), (128, 127), (129, 128)):
            for mode in (0, 1):
                x0 = torch.full((140,), -1, dtype=torch.int64, device=dev)
                cf = torch.full((140,), -1.0, dtype=torch.float32, device=dev)
                ops.dlm_masked_lm_head_argmax_conf(
                    hid, hr, fi, im1, lm_w, x0, cf, v_org, mode
                )
                assert (x0[:m_cnt] == exp_idx).all()
                if v_org == 1:
                    assert (cf[:m_cnt] - 1.0).abs().max().item() < 1e-6

    # 3) CUDA Graph capture + dynamic M<=128<->M>128 switching + scratch growth
    ops._reset_for_tests()
    N_cg, K_cg, V_cg, V_org_cg = 160, 1024, 1024, 1000
    h_cg = torch.randn(N_cg, K_cg, dtype=torch.float16, device=dev) * 0.1
    w_cg = torch.randn(V_cg, K_cg, dtype=torch.float16, device=dev) * 0.05
    hr_cg = torch.arange(N_cg, dtype=torch.int64, device=dev)
    fi_cg = torch.arange(N_cg, dtype=torch.int64, device=dev)
    im_cg = torch.zeros(N_cg, dtype=torch.bool, device=dev)
    im_cg[:16] = True
    x0_cg = torch.zeros(N_cg, dtype=torch.int64, device=dev)
    cf_cg = torch.zeros(N_cg, dtype=torch.float32, device=dev)
    cap_stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(cap_stream):
        ops.dlm_masked_lm_head_argmax_conf(
            h_cg, hr_cg, fi_cg, im_cg, w_cg, x0_cg, cf_cg, V_org_cg, 1
        )
    cap_stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        ops.dlm_masked_lm_head_argmax_conf(
            h_cg, hr_cg, fi_cg, im_cg, w_cg, x0_cg, cf_cg, V_org_cg, 1
        )
    # Trigger scratch growth after capture (guards _retired retention against UAF)
    h_big = torch.randn(256, K_cg, dtype=torch.float16, device=dev) * 0.1
    hr_big = torch.arange(256, dtype=torch.int64, device=dev)
    im_big = torch.ones(256, dtype=torch.bool, device=dev)
    x0_big = torch.empty(256, dtype=torch.int64, device=dev)
    cf_big = torch.empty(256, dtype=torch.float32, device=dev)
    ops.dlm_masked_lm_head_argmax_conf(
        h_big, hr_big, hr_big, im_big, w_cg, x0_big, cf_big, V_org_cg, 1
    )
    _decoy = torch.full((256 * 1024,), 123.0, dtype=torch.float32, device=dev)
    assert _decoy.numel() > 0
    for m_dyn in (0, 12, 64, 128, 129, 155, 33):
        im_cg.zero_()
        if m_dyn > 0:
            im_cg[:m_dyn] = True
        x0_cg.fill_(-5)
        cf_cg.fill_(-5.0)
        g.replay()
        torch.cuda.synchronize()
        x0_e = torch.full((N_cg,), -5, dtype=torch.int64, device=dev)
        cf_e = torch.full((N_cg,), -5.0, dtype=torch.float32, device=dev)
        ops.dlm_masked_lm_head_argmax_conf(
            h_cg, hr_cg, fi_cg, im_cg, w_cg, x0_e, cf_e, V_org_cg, 1
        )
        assert torch.equal(x0_cg, x0_e) and torch.equal(cf_cg, cf_e)

    # 4) Bidirectional FlashAttention D=128 V3 (all 3 regimes: 64x64, 128x32, 64x32)
    scale = 1.0 / math.sqrt(128.0)
    for slens, hq, hkv in (
        ([312], 32, 32),           # LLaDA 64x64 2-CTA/SM (ctas64=160)
        ([568], 32, 32),           # LLaDA 128x32 2M 2-CTA/SM (ctas128=160)
        ([568], 28, 4),            # Dream GQA-7 128x32 2M 2-CTA/SM (ctas128=128)
        ([0, 1, 31, 145], 28, 4),  # Dream GQA-7 128x32 varlen (ctas128=128, L=0/1)
        ([17, 50], 28, 4),         # Dream GQA-7 64x64 2-CTA/SM (ctas64=48)
        ([64, 65], 16, 4),         # GQA-4 64x64 exact BN=64 & 1-col tail
        ([0, 1, 15, 31], 28, 4),   # Dream GQA-7 64x32 3-CTA/SM (L<=32, L=0/1)
        ([0, 1, 15, 33], 28, 4),   # Dream GQA-7 64x64 2-CTA/SM (L>32, L=0/1)
        ([0, 1, 64, 129], 32, 32), # LLaDA MHA 64x32 3-CTA/SM (ctas64=384)
        ([17, 129, 312], 28, 4),   # Dream GQA-7 64x32 3-CTA/SM varlen
        ([64, 568], 28, 4),        # Dream GQA-7 64x32 3-CTA/SM long varlen
        ([45, 130], 16, 4),        # GQA-4 64x64 2-CTA/SM varlen
    ):
        tot = sum(slens)
        qkv = (
            torch.randn(tot, (hq + 2 * hkv) * 128, dtype=torch.float16, device=dev)
            * 0.2
        )
        q_v = qkv[:, : hq * 128].view(tot, hq, 128)
        k_v = qkv[:, hq * 128 : (hq + hkv) * 128].view(tot, hkv, 128)
        v_v = qkv[:, (hq + hkv) * 128 :].view(tot, hkv, 128)
        cu = torch.tensor([0] + list(np.cumsum(slens)), dtype=torch.int32, device=dev)
        o1 = torch.empty(tot, hq, 128, dtype=torch.float16, device=dev)
        o2 = torch.empty_like(o1)
        ops.bidir_attn_d128(q_v, k_v, v_v, o1, cu, max(slens), scale)
        ops.bidir_attn_d128(q_v, k_v, v_v, o2, cu, max(slens), scale)
        assert torch.equal(o1, o2), (
            f"bidir_attn V3 non-deterministic for {(slens, hq, hkv)}"
        )
        gq = hq // hkv
        off = 0
        for s in slens:
            if s == 0:
                continue
            qf = q_v[off : off + s].float().transpose(0, 1)
            kf = k_v[off : off + s].float().repeat_interleave(gq, dim=1).transpose(0, 1)
            vf = v_v[off : off + s].float().repeat_interleave(gq, dim=1).transpose(0, 1)
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
            ref = torch.matmul(torch.softmax(scores, dim=-1), vf).transpose(0, 1)
            err = (o1[off : off + s].float() - ref).abs().max().item()
            assert err < 2.5e-3, f"bidir_attn V3 err={err} for {(slens, hq, hkv, s)}"
            off += s

    # CUDA Graph replay on bidir_attn_d128 V3 (Dream GQA-7)
    tot = 568 * 2
    qd = torch.randn(tot, 28, 128, dtype=torch.float16, device=dev) * 0.2
    kd = torch.randn(tot, 4, 128, dtype=torch.float16, device=dev) * 0.2
    vd = torch.randn(tot, 4, 128, dtype=torch.float16, device=dev) * 0.2
    cud = torch.tensor([0, 568, tot], dtype=torch.int32, device=dev)
    od_e = torch.empty_like(qd)
    od_g = torch.empty_like(qd)
    ops.bidir_attn_d128(qd, kd, vd, od_e, cud, 568, scale)
    with torch.cuda.stream(cap_stream):
        ops.bidir_attn_d128(qd, kd, vd, od_g, cud, 568, scale)
    cap_stream.synchronize()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, stream=cap_stream):
        ops.bidir_attn_d128(qd, kd, vd, od_g, cud, 568, scale)
    od_g.zero_()
    g2.replay()
    torch.cuda.synchronize()
    assert torch.equal(od_g, od_e)
    ops._reset_for_tests()
