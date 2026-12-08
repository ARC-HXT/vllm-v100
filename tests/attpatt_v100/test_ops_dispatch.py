# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the unified Layer-1 V100 CUDA ops eligibility and routing rules."""
import pytest

from vllm.attpatt_v100 import ops

pytestmark = pytest.mark.cpu


def test_moe_eligible_accepts_decode_prefill_and_ep_fp16_silu():
    assert ops.moe_eligible(
        M=1, E=256, N_inter=128, K=2048, is_fp16=True, activation="silu",
        has_quant=False, has_bias=False, has_expert_map=False,
        apply_router_weight_on_input=False,
    )
    assert ops.moe_eligible(
        M=128, E=128, N_inter=192, K=2048, is_fp16=True, activation="silu",
        has_quant=False, has_bias=False, has_expert_map=True,
        apply_router_weight_on_input=False,
    )
    assert ops.moe_eligible(
        M=8192, E=32, N_inter=512, K=2048, is_fp16=True, activation="silu",
        has_quant=False, has_bias=False, has_expert_map=True,
        apply_router_weight_on_input=False,
    )


@pytest.mark.parametrize(
    "override",
    [
        dict(M=0),
        dict(M=32769),
        dict(E=513),
        dict(N_inter=130),
        dict(K=2044),
        dict(is_fp16=False),
        dict(activation="gelu"),
        dict(has_quant=True),
        dict(has_bias=True),
        dict(apply_router_weight_on_input=True),
        dict(has_lora=True),
        dict(has_post_hook=True),
        dict(has_clamp=True),
    ],
)
def test_moe_eligible_rejects_unsupported(override):
    kw = dict(
        M=16, E=256, N_inter=128, K=2048, is_fp16=True, activation="silu",
        has_quant=False, has_bias=False, has_expert_map=False,
        apply_router_weight_on_input=False,
    )
    kw.update(override)
    assert not ops.moe_eligible(**kw)


def test_skinny_gemm_eligible():
    assert ops.skinny_gemm_eligible(M=1, N=37888, K=3584, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=1, N=1536, K=2048, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=4, N=1536, K=2048, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=64, N=62080, K=2048, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=64, N=2560, K=4096, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=128, N=4608, K=3584, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=64, N=3072, K=2560, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=64, N=256, K=2560, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=64, N=2560, K=256, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=64, N=64, K=2560, is_fp16=True)
    assert ops.skinny_gemm_eligible(M=5, N=1536, K=2048, is_fp16=True)
    assert not ops.skinny_gemm_eligible(M=5, N=32, K=2560, is_fp16=True)
    assert not ops.skinny_gemm_eligible(M=64, N=256, K=128, is_fp16=True)
    assert not ops.skinny_gemm_eligible(M=64, N=128, K=512, is_fp16=True)
    assert not ops.skinny_gemm_eligible(M=129, N=4608, K=3584, is_fp16=True)
    assert not ops.skinny_gemm_eligible(M=16, N=4608, K=3580, is_fp16=True)
    assert not ops.skinny_gemm_eligible(M=16, N=4608, K=3584, is_fp16=False)
    assert not ops.skinny_gemm_eligible(M=16, N=4608, K=3584, is_fp16=True, is_contiguous=False)


def test_decode_attn_route_auto_splits_fma_and_hmma():
    # G <= 4, D in {128, 256, 512} -> precompiled CUDA AOT
    assert ops.decode_attn_route(num_q_heads=4, num_kv_heads=1, head_dim=256, split_impl="auto") == "cuda_aot"
    assert ops.decode_attn_route(num_q_heads=32, num_kv_heads=8, head_dim=128, split_impl="auto") == "cuda_aot"
    assert ops.decode_attn_route(num_q_heads=8, num_kv_heads=2, head_dim=512, split_impl="auto") == "cuda_aot"
    assert ops.decode_attn_route(num_q_heads=16, num_kv_heads=4, head_dim=256, split_impl="auto") == "cuda_aot"
    # D == 512, G <= 8 (e.g. Gemma-4 31B/E4B full-attention G=8) -> precompiled CUDA AOT V15.1
    assert ops.decode_attn_route(num_q_heads=16, num_kv_heads=2, head_dim=512, split_impl="auto") == "cuda_aot"
    assert ops.decode_attn_route(num_q_heads=8, num_kv_heads=1, head_dim=512, split_impl="auto") == "cuda_aot"
    # G >= 5 (for D <= 256) or D < 128 -> Triton (Volta HMMA)
    assert ops.decode_attn_route(num_q_heads=28, num_kv_heads=4, head_dim=128, split_impl="auto") == "triton"
    assert ops.decode_attn_route(num_q_heads=32, num_kv_heads=4, head_dim=128, split_impl="auto") == "triton"
    assert ops.decode_attn_route(num_q_heads=14, num_kv_heads=2, head_dim=64, split_impl="auto") == "triton"
    # Explicit cuda_aot admits up to G=8, explicit triton always returns triton
    assert ops.decode_attn_route(num_q_heads=28, num_kv_heads=4, head_dim=128, split_impl="cuda_aot") == "cuda_aot"
    assert ops.decode_attn_route(num_q_heads=4, num_kv_heads=1, head_dim=256, split_impl="triton") == "triton"


def test_decode_attn_scratch_sizing():
    n = ops.decode_attn_scratch_floats(max_rows=64, num_q_heads=4, head_dim=256, num_kv_heads=1)
    assert n >= (512 + 64) * 4 * 258 + 2 * 64


def test_prefill_gemm_eligible_dlm_shapes():
    # BM=64 Volta HMMA fast path for non-128-multiple M (LLaDA & Dream B=1)
    assert ops.prefill_gemm_eligible(312, 12288, 4096)
    assert ops.prefill_gemm_eligible(312, 4096, 4096)
    assert ops.prefill_gemm_eligible(312, 24576, 4096)
    assert ops.prefill_gemm_eligible(312, 4096, 12288)
    assert ops.prefill_gemm_eligible(319, 3584, 3584)
    assert ops.prefill_gemm_eligible(319, 3584, 18944)
    assert ops.prefill_gemm_eligible(576, 4608, 3584)
    # 300W-TDP cuBLASLt wins for Dream & LLaDA across B=1..B=8
    assert ops.prefill_gemm_eligible(320, 4608, 3584)
    assert ops.prefill_gemm_eligible(568, 12288, 4096)
    assert ops.prefill_gemm_eligible(576, 12288, 4096)
    assert ops.prefill_gemm_eligible(1248, 12288, 4096)
    assert ops.prefill_gemm_eligible(1248, 4096, 12288)
    assert ops.prefill_gemm_eligible(2272, 12288, 4096)
    assert ops.prefill_gemm_eligible(2272, 4096, 4096)
    assert ops.prefill_gemm_eligible(2272, 4096, 12288)
    assert ops.prefill_gemm_eligible(2496, 4096, 12288)
    assert ops.prefill_gemm_eligible(1276, 4608, 3584)
    assert ops.prefill_gemm_eligible(1276, 3584, 3584)
    assert ops.prefill_gemm_eligible(2552, 37888, 3584)
    # Non-winning (Dream Down B=4 uses native cuBLAS) or unaligned stay False
    assert not ops.prefill_gemm_eligible(1276, 3584, 18944)
    assert not ops.prefill_gemm_eligible(256, 4096, 4096)
    assert not ops.prefill_gemm_eligible(312, 4092, 4096)
