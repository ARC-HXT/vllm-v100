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
    monkeypatch.setenv("ATTPATT_V100_SW_PREFILL", "0")
    monkeypatch.setenv("ATTPATT_V100_SW_PREFILL_FULL", "0")
    monkeypatch.setenv("ATTPATT_V100_FUSED_NORM_ROPE", "0")
    monkeypatch.setenv("ATTPATT_V100_FUSED_SAMPLE", "0")
    monkeypatch.setenv("ATTPATT_V100_SKINNY_GEMM", "0")
    monkeypatch.setenv("ATTPATT_V100_MOE", "0")
    assert ops.gdn_prefill_enabled() is False
    assert ops.fused_conv1d_post_conv_prefill_enabled() is False
    assert ops.sw_prefill_enabled() is False
    assert ops.sw_prefill_full_enabled() is False
    assert ops.fused_norm_rope_enabled() is False
    assert ops.sample_topk_available() is False
    assert ops.skinny_gemm_enabled() is False
    assert ops.moe_enabled() is False

    # Even with env switches ON, non-SM70 devices (e.g., SM75/SM80/SM90) must stay disabled
    monkeypatch.setenv("ATTPATT_V100_GDN_PREFILL", "1")
    monkeypatch.setenv("ATTPATT_V100_GDN_FUSED_CONV", "1")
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
