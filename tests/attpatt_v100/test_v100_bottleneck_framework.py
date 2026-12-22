# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the V100 Roofline bottleneck discovery framework."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.attpatt_v100.report import (
    compare_reports,
    render_e2e_markdown,
    render_kernel_markdown,
)
from benchmarks.attpatt_v100.roofline import (
    V100_SXM2_DEFAULT,
    compute_model_roofline,
    roof_decode_attn,
    roof_gdn_decode,
    roof_gemm,
    roof_mla_decode,
    roof_moe,
    roof_prefill_attn,
)
from benchmarks.attpatt_v100.timing import (
    classify_kernel,
    compute_rotating_slots,
    diff_kernel_events,
    summarize_kernel_events,
)


def test_analytical_roofline_formulas() -> None:
    hw = V100_SXM2_DEFAULT

    # Memory-bound M=1 GEMM: 4096x12288 FP16 weight ~ 100.66 MB -> ~117.4 us at 858 GB/s
    r_m1 = roof_gemm(1, 4096, 12288, hw)
    assert r_m1.bound_real == "MEM"
    assert 115.0 < r_m1.roof_real_us < 120.0

    # Compute-bound M=4096 GEMM: 2*4096*24576*4096 = 824.6 GFLOP -> ~9265 us at 89 TF
    r_m4096 = roof_gemm(4096, 24576, 4096, hw, fused_gate_up_act=True)
    assert r_m4096.bound_real == "CMP"
    assert 9200.0 < r_m4096.roof_real_us < 9350.0

    # Decode attention with sliding window and k_eq_v alt bound
    r_sw = roof_decode_attn([8192] * 64, 8, 2, 256, hw, window=512)
    r_full = roof_decode_attn([8192] * 64, 8, 2, 256, hw, window=0)
    assert r_sw.bytes_moved < r_full.bytes_moved / 10.0

    r_g4 = roof_decode_attn([8192] * 8, 32, 4, 512, hw, k_eq_v_alt=True)
    assert r_g4.alt_roof_real_us is not None
    assert r_g4.alt_roof_real_us < r_g4.roof_real_us * 0.6

    # GDN, MLA, MoE, Prefill sanity
    assert roof_gdn_decode(32, 16, 32, 128, hw, state_bytes=2).bound_real == "MEM"
    assert roof_mla_decode(8, 128, 4096, hw).bound_real == "CMP"
    assert roof_moe(32, 128, 8, 2048, 768, 96, hw).roof_real_us > 0
    assert roof_prefill_attn([2048], 32, 8, 128, hw, causal=True).bound_real == "CMP"


def test_model_roofline_config_parsing(tmp_path: Path) -> None:
    # Gemma-4-style config with null num_global_key_value_heads & shared KV layers
    g4_dir = tmp_path / "gemma-4-test"
    g4_dir.mkdir()
    (g4_dir / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "model_type": "gemma4_text",
                    "num_hidden_layers": 42,
                    "hidden_size": 2560,
                    "intermediate_size": 10240,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "global_head_dim": 512,
                    "num_global_key_value_heads": None,
                    "sliding_window": 512,
                    "attention_k_eq_v": False,
                    "num_kv_shared_layers": 18,
                    "vocab_size": 262144,
                    "tie_word_embeddings": True,
                    "layer_types": ["sliding_attention"] * 35 + ["full_attention"] * 7,
                }
            }
        ),
        encoding="utf-8",
    )
    r = compute_model_roofline(g4_dir, phase="decode", seq_lens=[2048] * 8, hw=V100_SXM2_DEFAULT)
    assert r.roof_real_ms > 0
    assert r.alt_roof_real_ms is not None
    assert r.alt_roof_real_ms < r.roof_real_ms


def test_kernel_classifier_and_diff_attribution() -> None:
    assert classify_kernel("attpatt_v100::skinny_gemm_mma884_sk_kernel") == "V100_SKINNY_GEMM"
    assert classify_kernel("attpatt_v100::attn_split_kv_kernel") == "V100_DECODE_ATTN"
    assert classify_kernel("attpatt_v100::gdn_decode_recurrence_bv8_norm_kernel") == "V100_GDN_DECODE"
    assert classify_kernel("triton_poi_fused_silu_and_mul_0") == "TRITON_KERNEL"
    assert classify_kernel("volta_fp16_s884gemm_fp16_128x128_tn") == "CUBLAS_GEMM"

    lo = [("volta_fp16_gemm", 50000.0, 36), ("attpatt_v100::skinny_gemm_m1", 2000.0, 20)]
    hi = [
        ("volta_fp16_gemm", 50000.0, 36),
        ("attpatt_v100::skinny_gemm_m1", 26000.0, 260),
        ("triton_unexpected_slow", 4000.0, 24),
    ]
    diff = diff_kernel_events(lo, hi)
    attr = summarize_kernel_events(diff, wall_ms=36.0, num_steps=24, fallback_alarm_pct=5.0)
    assert "V100_SKINNY_GEMM" in attr.buckets
    assert "CUBLAS_GEMM" not in attr.buckets  # prefill GEMM cleanly subtracted!
    assert len(attr.fallback_alarms) == 1
    assert attr.fallback_alarms[0]["bucket"] == "TRITON_KERNEL"
    assert attr.host_bubble_ms > 0


def test_rotating_slots_and_report_rendering() -> None:
    assert compute_rotating_slots(8 * 1024 * 1024, 6 * 1024 * 1024) >= 6
    assert compute_rotating_slots(512 * 1024 * 1024, 6 * 1024 * 1024) >= 2

    rep_a = {
        "vllm_version": "0.34.0+v100.8",
        "hardware": V100_SXM2_DEFAULT.to_dict(),
        "cases": [
            {
                "status": "OK",
                "family": "skinny_gemm",
                "case": "m32",
                "bound_real": "MEM",
                "median_us": 140.0,
                "spread_pct": 0.4,
                "roof_real_us": 115.0,
                "gap_real_us": 25.0,
                "eff_real_pct": 82.1,
                "eff_raw_pct": 78.3,
                "achieved_str": "705.0 GB/s",
                "note": "",
            }
        ],
    }
    rep_b = {
        **rep_a,
        "vllm_version": "0.34.0+v100.9",
        "cases": [{**rep_a["cases"][0], "median_us": 127.5, "gap_real_us": 12.5, "eff_real_pct": 90.2}],
    }
    md_k = render_kernel_markdown(rep_a)
    assert "Top Bottlenecks" in md_k and "skinny_gemm" in md_k
    cmp_md = compare_reports(rep_a, rep_b)
    assert "+50.0%" in cmp_md

    e2e_rep = {
        "model_name": "Qwen3-8B",
        "vllm_version": "0.34.0+v100.9",
        "hardware": V100_SXM2_DEFAULT.to_dict(),
        "cases": [
            {
                "status": "OK",
                "case": "dec_b8_l2048",
                "phase": "decode",
                "wall_ms": 23.0,
                "roof_real_ms": 20.5,
                "roof_raw_ms": 19.5,
                "gap_real_ms": 2.5,
                "eff_real_pct": 89.1,
                "eff_raw_pct": 84.8,
                "attribution": {
                    "host_bubble_ms": 1.2,
                    "host_bubble_pct": 5.2,
                    "v100_custom_pct": 94.0,
                    "buckets": {"V100_SKINNY_GEMM": {"ms_per_step": 18.0, "pct_gpu": 82.6, "calls_per_step": 144.0}},
                    "fallback_alarms": [],
                },
            }
        ],
    }
    md_e = render_e2e_markdown(e2e_rep)
    assert "Qwen3-8B" in md_e and "V100_SKINNY_GEMM" in md_e


def test_is_16b_aligned_torch_compile_dynamo_safe() -> None:
    """Guard against TorchDynamo TypeError on data_ptr() & 15 during torch.compile."""
    import torch

    from vllm.attpatt_v100.ops import is_16b_aligned

    # Eager checks: base allocation is aligned, +1 fp16 element (2B) is unaligned.
    buf = torch.zeros(64, dtype=torch.float16)
    assert is_16b_aligned(buf) is True
    assert is_16b_aligned(buf[1:]) is False
    assert is_16b_aligned(buf[8:]) is True

    # Under real torch.compile (both static and dynamic shapes), tracing must succeed.
    @torch.compile(backend="eager", fullgraph=True)
    def fn(x: torch.Tensor) -> torch.Tensor:
        if is_16b_aligned(x) and x.stride(0) % 8 == 0:
            return x + 1.0
        return x - 1.0

    x_aligned = torch.zeros(4, 64, dtype=torch.float16)
    torch._dynamo.mark_dynamic(x_aligned, 0)
    out = fn(x_aligned)
    assert torch.all(out == 1.0)

    # Verify zero raw `data_ptr() &` remains in traced vLLM model/layer files.
    repo_root = Path(__file__).resolve().parents[2]
    traced_dirs = [
        repo_root / "vllm" / "model_executor",
        repo_root / "vllm" / "models",
        repo_root / "vllm" / "v1" / "worker" / "gpu" / "dlm",
    ]
    offenders: list[str] = []
    for d in traced_dirs:
        if not d.is_dir():
            continue
        for py in d.rglob("*.py"):
            txt = py.read_text(encoding="utf-8", errors="ignore")
            if "data_ptr() &" in txt:
                offenders.append(str(py.relative_to(repo_root)))
    assert not offenders, f"Found Dynamo-unsafe data_ptr() & in: {offenders}"

