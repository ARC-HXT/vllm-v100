# SPDX-License-Identifier: Apache-2.0
"""Comprehensive cold-L2 microbenchmark suite across all V100 operator families."""

from __future__ import annotations

import math
from typing import Any

from benchmarks.attpatt_v100.roofline import (
    HardwareCeiling,
    OpRoofline,
    roof_decode_attn,
    roof_gdn_decode,
    roof_gdn_prefill,
    roof_gemm,
    roof_mla_decode,
    roof_moe,
    roof_prefill_attn,
    roof_streaming,
)
from benchmarks.attpatt_v100.timing import (
    TimingResult,
    compute_rotating_slots,
    time_cuda_graph_cold_l2,
    time_eager_cold_l2,
)

ALL_FAMILIES = (
    "skinny_gemm",
    "prefill_gemm",
    "decode_attn",
    "sw_prefill",
    "gdn_decode",
    "gdn_prefill",
    "mla_decode",
    "moe_decode",
    "fused_norm_rope",
    "sample_topk",
    "dlm_ops",
)


def _record_case(
    family: str,
    case: str,
    roof: OpRoofline,
    timing: TimingResult,
    *,
    note: str = "",
) -> dict[str, Any]:
    us = timing.median_us
    eff_real = 100.0 * roof.roof_real_us / max(us, 1e-9)
    eff_raw = 100.0 * roof.roof_raw_us / max(us, 1e-9)
    gap_real = us - roof.roof_real_us
    gap_raw = us - roof.roof_raw_us
    if roof.bound_real == "MEM":
        gbps = roof.bytes_moved / (us * 1e3)
        achieved = f"{gbps:.1f} GB/s"
    else:
        tf = roof.flops / (us * 1e6)
        achieved = f"{tf:.2f} TF"

    full_note = note
    if timing.spread_pct > 2.0:
        full_note = f"{full_note} [jitter {timing.spread_pct:.1f}%]".strip()
    if roof.alt_roof_real_us is not None:
        alt_eff = 100.0 * roof.alt_roof_real_us / max(us, 1e-9)
        full_note = f"{full_note} [{roof.alt_note}: {alt_eff:.1f}%]".strip()

    return {
        "status": "OK",
        "family": family,
        "case": case,
        "bound_real": roof.bound_real,
        "bound_raw": roof.bound_raw,
        "median_us": round(us, 3),
        "spread_pct": timing.spread_pct,
        "slots": timing.slots,
        "timing_mode": timing.mode,
        "roof_real_us": round(roof.roof_real_us, 3),
        "roof_raw_us": round(roof.roof_raw_us, 3),
        "gap_real_us": round(gap_real, 3),
        "gap_raw_us": round(gap_raw, 3),
        "eff_real_pct": round(eff_real, 2),
        "eff_raw_pct": round(eff_raw, 2),
        "achieved_str": achieved,
        "bytes_moved": roof.bytes_moved,
        "flops": roof.flops,
        "formula": roof.formula,
        "alt_roof_real_us": (
            round(roof.alt_roof_real_us, 3) if roof.alt_roof_real_us else None
        ),
        "note": full_note,
    }


def _record_error(family: str, case: str, exc: Exception) -> dict[str, Any]:
    return {
        "status": "ERR",
        "family": family,
        "case": case,
        "error": f"{type(exc).__name__}: {exc}",
    }


def _check_finite(t: Any, label: str) -> None:
    import torch

    if not torch.isfinite(t).all().item():
        raise RuntimeError(f"Non-finite output detected in {label}")


def _bench_skinny_gemm(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    # Representative decode shapes across Qwen3-8B, Qwen3.5-4B, Gemma-4, plus
    # the M=129..256 transition boundary.
    shapes = [
        ("q3_8b_qkv_M1", 1, 6144, 4096, False),
        ("q3_8b_down_M1", 1, 4096, 12288, False),
        ("q3_8b_qkv_M8", 8, 6144, 4096, False),
        ("q3_8b_o_M32", 32, 4096, 4096, False),
        ("q3_8b_qkv_M32", 32, 6144, 4096, False),
        ("q3_8b_down_M32", 32, 4096, 12288, False),
        ("q3_8b_down_M64", 64, 4096, 12288, False),
        ("q3_8b_down_M128", 128, 4096, 12288, False),
        ("q35_4b_gdn_in_M32", 32, 12352, 2560, False),
        ("q35_4b_o_gdn_M32", 32, 2560, 4096, False),
        ("q35_4b_down_M32", 32, 2560, 9216, False),
        ("q35_4b_down_M64", 64, 2560, 9216, False),
        ("q3_8b_gu_silu_M1", 1, 24576, 4096, True),
        ("q3_8b_gu_silu_M32", 32, 24576, 4096, True),
        ("q35_4b_gu_silu_M32", 32, 18432, 2560, True),
        ("gemma4_gu_gelu_M32", 32, 20480, 2560, True),
        ("lm_head_q35_M1", 1, 248320, 2560, False),
        ("lm_head_q35_M32", 32, 248320, 2560, False),
    ]
    for name, m, n, k, fused_gu in shapes:
        try:
            roof = roof_gemm(m, n, k, hw, fused_gate_up_act=fused_gu)
            r = compute_rotating_slots(n * k * 2, hw.l2_bytes, max_slots=8)
            xs = [torch.randn(m, k, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            ws = [torch.randn(n, k, dtype=torch.float16, device="cuda") * 0.05 for _ in range(r)]
            out_n = n // 2 if fused_gu else n
            outs = [torch.empty(m, out_n, dtype=torch.float16, device="cuda") for _ in range(r)]

            if fused_gu:
                act_type = 1 if "gelu" in name else 0

                def make_fn(i: int, act: int = act_type):
                    return lambda: torch.ops._attpatt_v100_ops.fused_gate_up_act_mul_fp16(
                        xs[i], ws[i], act
                    )

                y0 = make_fn(0)()
                _check_finite(y0, name)
            else:
                ops.reserve_gemm_workspace(
                    xs[0].device, ops.skinny_gemm_workspace_floats(m, n, k)
                )

                def make_fn(i: int):
                    return lambda: ops.skinny_gemm(xs[i], ws[i], None, outs[i])

                y0 = make_fn(0)()
                _check_finite(y0, name)
                ref = torch.matmul(xs[0].float(), ws[0].float().t()).half()
                max_err = (y0.float() - ref.float()).abs().max().item()
                if max_err > 0.25:
                    raise RuntimeError(f"Parity error {max_err:.4f}")

            t = time_cuda_graph_cold_l2([make_fn(i) for i in range(r)])
            results.append(_record_case("skinny_gemm", name, roof, t))
            del xs, ws, outs
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("skinny_gemm", name, exc))
    return results


def _bench_prefill_gemm(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    # Include the M=256 transition regime and M=512..4096 compute-bound shapes.
    shapes = [
        ("q3_8b_down_M256", 256, 4096, 12288, False),
        ("q3_8b_qkv_M512", 512, 6144, 4096, False),
        ("q3_8b_down_M2048", 2048, 4096, 12288, False),
        ("q3_8b_gu_silu_M512", 512, 24576, 4096, True),
        ("q3_8b_gu_silu_M4096", 4096, 24576, 4096, True),
        ("q35_4b_gdn_in_M2048", 2048, 12352, 2560, False),
        ("q35_4b_gu_silu_M512", 512, 18432, 2560, True),
        ("q35_4b_gu_silu_M4096", 4096, 18432, 2560, True),
        ("gemma4_gu_gelu_M4096", 4096, 20480, 2560, True),
    ]
    for name, m, n, k, fused_gu in shapes:
        try:
            roof = roof_gemm(m, n, k, hw, fused_gate_up_act=fused_gu)
            r = compute_rotating_slots((m * k + n * k) * 2, hw.l2_bytes, max_slots=4)
            xs = [torch.randn(m, k, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            ws = [torch.randn(n, k, dtype=torch.float16, device="cuda") * 0.05 for _ in range(r)]

            if fused_gu:
                act_type = 1 if "gelu" in name else 0

                def make_fn(i: int, act: int = act_type):
                    return lambda: torch.ops._attpatt_v100_ops.fused_gate_up_act_mul_fp16(
                        xs[i], ws[i], act
                    )

                note = "fused_hmma"
            else:
                elig = ops.prefill_gemm_eligible(m, n, k)
                note = "cublaslt_rule" if elig else "F.linear_fallback"

                def make_fn(i: int, use_lt: bool = elig):
                    if use_lt:
                        def _call():
                            res = ops.prefill_gemm(xs[i], ws[i], None)
                            return res if res is not None else F.linear(xs[i], ws[i])

                        return _call
                    return lambda: F.linear(xs[i], ws[i])

            y0 = make_fn(0)()
            _check_finite(y0, name)
            t = time_eager_cold_l2(
                [make_fn(i) for i in range(r)], iters_per_round=6, rounds=7, warmup=4
            )
            results.append(_record_case("prefill_gemm", name, roof, t, note=note))
            del xs, ws
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("prefill_gemm", name, exc))
    return results


def _bench_decode_attn(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    # Uniform short/long, page=576 non-pow2, Gemma-4 D=512 (2KV vs 1KV),
    # sliding window, and realistic BIMODAL mixed batches!
    cases = [
        ("q3_8b_D128_B1_L8K", [8192], 32, 8, 128, 16, 0, False),
        ("q3_8b_D128_B1_L32K", [32768], 32, 8, 128, 16, 0, False),
        ("q3_8b_D128_B8_L8K", [8192] * 8, 32, 8, 128, 16, 0, False),
        ("q3_8b_D128_B32_L2K", [2048] * 32, 32, 8, 128, 16, 0, False),
        (
            "q3_8b_D128_BIMODAL_B32",
            [8192] * 4 + [384] * 28,
            32,
            8,
            128,
            16,
            0,
            False,
        ),
        ("q35_D256_B1_L16K_p576", [16384], 16, 4, 256, 576, 0, False),
        ("q35_D256_B16_L4K_p576", [4096] * 16, 16, 4, 256, 576, 0, False),
        ("q35_D256_B32_L2K_p576", [2048] * 32, 16, 4, 256, 576, 0, False),
        (
            "q35_D256_BIMODAL_B56_p576",
            [16384] * 10 + [384] * 46,
            16,
            4,
            256,
            576,
            0,
            False,
        ),
        ("gemma4_E4B_D512_B1_L16K", [16384], 8, 2, 512, 16, 0, True),
        ("gemma4_E4B_D512_B32_L4K", [4096] * 32, 8, 2, 512, 16, 0, True),
        ("gemma4_E4B_D512_B64_L2K", [2048] * 64, 8, 2, 512, 16, 0, True),
        ("gemma4_31B_D512G8_B1_L32K", [32768], 32, 4, 512, 16, 0, True),
        ("gemma4_31B_D512G8_B8_L8K", [8192] * 8, 32, 4, 512, 16, 0, True),
        ("gemma4_SW512_D256_B64_L8K", [8192] * 64, 8, 2, 256, 16, 512, False),
    ]
    for name, slens, hq, hkv, d, page, win, k_eq_v in cases:
        try:
            b = len(slens)
            roof = roof_decode_attn(
                slens, hq, hkv, d, hw, window=win, k_eq_v_alt=k_eq_v
            )
            max_blks_per_req = max((s + page - 1) // page for s in slens)
            tot_blks = sum((s + page - 1) // page for s in slens) + 4
            kv_bytes_one = tot_blks * page * hkv * d * 2 * 2
            r = compute_rotating_slots(
                kv_bytes_one, hw.l2_bytes, min_slots=2, max_slots=4,
                max_total_bytes=2048 * 1024 * 1024,
            )

            qs = [torch.randn(b, hq, d, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            outs = [torch.empty_like(qs[0]) for _ in range(r)]
            ks = [torch.randn(tot_blks, page, hkv, d, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            vs = [torch.randn(tot_blks, page, hkv, d, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            bt = torch.zeros(b, max_blks_per_req, dtype=torch.int32, device="cuda")
            cursor = 0
            for i_req, s in enumerate(slens):
                nb = (s + page - 1) // page
                bt[i_req, :nb] = torch.arange(cursor, cursor + nb, dtype=torch.int32, device="cuda")
                cursor += nb
            seq_t = torch.tensor(slens, dtype=torch.int32, device="cuda")
            scale = 1.0 / math.sqrt(d)

            ops._reset_for_tests()
            ops.reserve(qs[0].device, max(b, 64), hq, head_dim=d, num_kv_heads=hkv)

            def make_fn(i: int):
                return lambda: ops.decode_attention(
                    qs[i], ks[i], vs[i], outs[i], bt, seq_t, scale, window=win, softcap=0.0
                )

            y0 = make_fn(0)()
            _check_finite(y0, name)
            t = time_cuda_graph_cold_l2([make_fn(i) for i in range(r)])
            results.append(_record_case("decode_attn", name, roof, t))
            ops._reset_for_tests()
            del qs, outs, ks, vs, bt, seq_t
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("decode_attn", name, exc))
    return results


def _bench_sw_prefill(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    cases = [
        ("D128_GQA4_causal_L2048", [2048], 32, 8, 128, 16, 0),
        ("D128_GQA4_SW512_L2048", [2048], 32, 8, 128, 16, 512),
        ("D128_GQA4_SW512_L4096", [4096], 32, 8, 128, 16, 512),
        ("D256_GQA4_causal_L2048_p576", [2048], 16, 4, 256, 576, 0),
        ("D256_GQA4_SW512_L2048", [2048], 8, 2, 256, 16, 512),
        ("D512_GQA4_causal_L2048", [2048], 8, 2, 512, 16, 0),
        ("D512_GQA4_causal_L4096", [4096], 8, 2, 512, 16, 0),
    ]
    for name, slens, hq, hkv, d, page, win in cases:
        try:
            roof = roof_prefill_attn(slens, hq, hkv, d, hw, causal=True, window=win)
            tot_t = sum(slens)
            max_blks = max((s + page - 1) // page for s in slens)
            tot_blks = sum((s + page - 1) // page for s in slens) + 2
            q = torch.randn(tot_t, hq, d, dtype=torch.float16, device="cuda") * 0.1
            out = torch.empty_like(q)
            kc = torch.randn(tot_blks, page, hkv, d, dtype=torch.float16, device="cuda") * 0.1
            vc = torch.randn(tot_blks, page, hkv, d, dtype=torch.float16, device="cuda") * 0.1
            bt = torch.arange(max_blks, dtype=torch.int32, device="cuda").view(1, -1)
            cu = torch.tensor([0, tot_t], dtype=torch.int32, device="cuda")
            seqk = torch.tensor(slens, dtype=torch.int32, device="cuda")
            scale = 1.0 / math.sqrt(d)

            def fn():
                return ops.sw_prefill(
                    q, kc, vc, out, bt, cu, seqk, max(slens), scale, window=win, softcap=0.0
                )

            fn()
            _check_finite(out, name)
            t = time_eager_cold_l2([fn], iters_per_round=8, rounds=7, warmup=4)
            results.append(_record_case("sw_prefill", name, roof, t))
            del q, out, kc, vc, bt, cu, seqk
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("sw_prefill", name, exc))
    return results


def _bench_gdn_decode(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    cases = [
        ("q35_TP1_FP16state_B1", 1, 16, 32, torch.float16),
        ("q35_TP1_FP16state_B8", 8, 16, 32, torch.float16),
        ("q35_TP1_FP16state_B32", 32, 16, 32, torch.float16),
        ("q35_TP1_FP16state_B64", 64, 16, 32, torch.float16),
        ("q35_TP1_FP32state_B32", 32, 16, 32, torch.float32),
        ("q35_TP1_FP32state_B128", 128, 16, 32, torch.float32),
    ]
    for name, b, hk, hv, st_dtype in cases:
        try:
            st_bytes = 2 if st_dtype == torch.float16 else 4
            roof = roof_gdn_decode(b, hk, hv, 128, hw, state_bytes=st_bytes)
            conv_dim = (2 * hk + hv) * 128
            r = compute_rotating_slots(
                b * hv * 128 * 128 * st_bytes, hw.l2_bytes, min_slots=2, max_slots=4
            )
            mixed = [torch.randn(b, conv_dim, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            zs = [torch.randn(b, hv, 128, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            bs_t = [torch.randn(b, hv, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            as_t = [torch.randn(b, hv, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            cw = torch.randn(conv_dim, 4, dtype=torch.float16, device="cuda") * 0.1
            c_states = [torch.zeros(b, conv_dim, 3, dtype=torch.float16, device="cuda") for _ in range(r)]
            s_states = [torch.zeros(b, hv, 128, 128, dtype=st_dtype, device="cuda") for _ in range(r)]
            a_log = torch.zeros(hv, dtype=torch.float32, device="cuda")
            dt_bias = torch.zeros(hv, dtype=torch.float16, device="cuda")
            nw = torch.ones(128, dtype=torch.float16, device="cuda")
            sidx = torch.arange(b, dtype=torch.int32, device="cuda")
            outs = [torch.empty(b, hv, 128, dtype=torch.float16, device="cuda") for _ in range(r)]
            ops.reserve_gdn_decode_workspace(cw.device, b, hk, hv)

            def make_fn(i: int):
                return lambda: ops.gdn_decode_fused(
                    mixed[i], zs[i], bs_t[i], as_t[i], cw, None,
                    c_states[i], s_states[i], a_log, dt_bias, nw, sidx,
                    outs[i], hk, 1.0 / math.sqrt(128), 1e-6, True,
                )

            y0 = make_fn(0)()
            _check_finite(y0, name)
            t = time_cuda_graph_cold_l2([make_fn(i) for i in range(r)])
            results.append(_record_case("gdn_decode", name, roof, t))
            del mixed, zs, bs_t, as_t, c_states, s_states, outs
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("gdn_decode", name, exc))
    return results


def _bench_gdn_prefill(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    hk, hv = 16, 32
    conv_dim = (2 * hk + hv) * 128
    for seq_len, st_dtype in (
        (512, torch.float16),
        (1024, torch.float16),
        (2048, torch.float16),
        (4096, torch.float16),
        (8192, torch.float16),
        (4096, torch.float32),
    ):
        tag = "FP16st" if st_dtype == torch.float16 else "FP32st"
        st_bytes = 2 if st_dtype == torch.float16 else 4
        name = f"q35_gdn_prefill_{tag}_L{seq_len}"
        try:
            roof = roof_gdn_prefill([seq_len], hk, hv, 128, hw, state_bytes=st_bytes)
            mixed = torch.randn(seq_len, conv_dim, dtype=torch.float16, device="cuda") * 0.1
            cw = torch.randn(conv_dim, 4, dtype=torch.float16, device="cuda") * 0.1
            c_state = torch.zeros(1, conv_dim, 3, dtype=torch.float16, device="cuda")
            s_state = torch.zeros(1, hv, 128, 128, dtype=st_dtype, device="cuda")
            has_init = torch.zeros(1, dtype=torch.bool, device="cuda")
            sidx = torch.zeros(1, dtype=torch.int32, device="cuda")
            qsl = torch.tensor([0, seq_len], dtype=torch.int32, device="cuda")
            n_chunks = (seq_len + 63) // 64
            cidx = torch.stack(
                [torch.zeros(n_chunks, dtype=torch.int32), torch.arange(n_chunks, dtype=torch.int32)],
                dim=1,
            ).cuda()
            a = torch.randn(seq_len, hv, dtype=torch.float16, device="cuda") * 0.1
            b_t = torch.randn(seq_len, hv, dtype=torch.float16, device="cuda") * 0.1
            a_log = torch.zeros(hv, dtype=torch.float32, device="cuda")
            dt_bias = torch.zeros(hv, dtype=torch.float16, device="cuda")
            z_flat = torch.randn(seq_len, hv * 128, dtype=torch.float16, device="cuda") * 0.1
            nw = torch.ones(128, dtype=torch.float16, device="cuda")
            out = torch.empty(seq_len, hv * 128, dtype=torch.float16, device="cuda")

            def fn():
                ops.gdn_prefill_full_norm(
                    mixed, cw, None, c_state, s_state, has_init, sidx, sidx, has_init,
                    qsl, cidx, a, b_t, a_log, dt_bias, z_flat, nw, out,
                    hk, 1.0 / math.sqrt(128), 1e-6, True, True,
                )

            fn()
            _check_finite(out, name)
            t = time_eager_cold_l2([fn], iters_per_round=6, rounds=7, warmup=4)
            results.append(_record_case("gdn_prefill", name, roof, t))
            del mixed, c_state, s_state, a, b_t, z_flat, out
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("gdn_prefill", name, exc))
    return results


def _bench_mla_decode(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    cases = [
        ("dsv3_TP8_H16_B1_L4K", 1, 16, 4096),
        ("dsv3_TP8_H16_B1_L16K", 1, 16, 16384),
        ("dsv3_TP8_H16_B8_L4K", 8, 16, 4096),
        ("dsv3_TP4_H32_B8_L4K", 8, 32, 4096),
        ("dsv3_TP2_H64_B8_L4K", 8, 64, 4096),
        ("dsv3_TP1_H128_B1_L4K", 1, 128, 4096),
        ("dsv3_TP1_H128_B8_L4K", 8, 128, 4096),
    ]
    page = 64
    for name, b, h, kv_len in cases:
        try:
            roof = roof_mla_decode(b, h, kv_len, hw)
            nb = (kv_len + page - 1) // page
            tot_blks = b * nb + 2
            kv_bytes = tot_blks * page * 576 * 2
            r = compute_rotating_slots(kv_bytes, hw.l2_bytes, min_slots=2, max_slots=4)

            qs = [torch.randn(b, h, 576, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            kvs = [torch.randn(tot_blks, page, 576, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            outs = [torch.empty(b, h, 512, dtype=torch.float16, device="cuda") for _ in range(r)]
            lses = [torch.empty(b, h, dtype=torch.float32, device="cuda") for _ in range(r)]
            bt = torch.arange(b * nb, dtype=torch.int32, device="cuda").view(b, nb)
            sl = torch.full((b,), kv_len, dtype=torch.int32, device="cuda")
            ws = ops.reserve_mla_workspace(qs[0].device, ops.mla_decode_workspace_floats(b, h, 0))
            scale = 1.0 / math.sqrt(192)

            def make_fn(i: int):
                return lambda: ops.mla_decode(
                    qs[i], kvs[i], bt, sl, outs[i], lses[i], scale, 0, 0, ws
                )

            y0, _ = make_fn(0)()
            _check_finite(y0, name)
            t = time_cuda_graph_cold_l2([make_fn(i) for i in range(r)])
            results.append(_record_case("mla_decode", name, roof, t))
            del qs, kvs, outs, lses, bt, sl
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("mla_decode", name, exc))
    return results


def _bench_moe_decode(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    # Qwen3-30B-A3B shape (E=128, topk=8, K=2048, N=768) under both uniform and Zipf skew!
    cases = [
        ("q3_30bA3B_M1_unif", 1, 128, 8, 2048, 768, False),
        ("q3_30bA3B_M8_unif", 8, 128, 8, 2048, 768, False),
        ("q3_30bA3B_M32_unif", 32, 128, 8, 2048, 768, False),
        ("q3_30bA3B_M32_zipf", 32, 128, 8, 2048, 768, True),
        ("q3_30bA3B_M64_unif", 64, 128, 8, 2048, 768, False),
        ("q3_30bA3B_M512_unif", 512, 128, 8, 2048, 768, False),
        ("q3_30bA3B_M2048_unif", 2048, 128, 8, 2048, 768, False),
    ]
    for name, m, e, topk, k, n_inter, zipf in cases:
        try:
            gen = torch.Generator(device="cuda").manual_seed(42)
            x = torch.randn(m, k, dtype=torch.float16, device="cuda", generator=gen) * 0.1
            w1 = torch.randn(e, 2 * n_inter, k, dtype=torch.float16, device="cuda", generator=gen) * 0.05
            w2 = torch.randn(e, k, n_inter, dtype=torch.float16, device="cuda", generator=gen) * 0.05
            if zipf:
                probs = 1.0 / (torch.arange(1, e + 1, dtype=torch.float32, device="cuda") ** 1.25)
                probs = probs / probs.sum()
                topk_ids = torch.multinomial(probs.expand(m, -1), topk, replacement=False).to(torch.int32)
            else:
                topk_ids = torch.randint(0, e, (m, topk), dtype=torch.int32, device="cuda", generator=gen)
            topk_w = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device="cuda")
            active_e = int(torch.unique(topk_ids).numel())
            roof = roof_moe(m, e, topk, k, n_inter, active_e, hw)

            out = torch.empty(m, k, dtype=torch.float16, device="cuda")
            inter = torch.empty(m * topk, n_inter, dtype=torch.float16, device="cuda")
            cache3 = torch.empty(m * topk, k, dtype=torch.float16, device="cuda")

            def fn():
                return ops.moe_decode(x, w1, w2, topk_w, topk_ids, out, inter, cache3, None)

            y0 = fn()
            _check_finite(y0, name)
            if m <= 64:
                t = time_cuda_graph_cold_l2([fn], inner=2, replays=8, rounds=7)
            else:
                t = time_eager_cold_l2([fn], iters_per_round=6, rounds=7, warmup=4)
            results.append(_record_case("moe_decode", name, roof, t, note=f"activeE={active_e}"))
            del x, w1, w2, topk_ids, topk_w, out, inter, cache3
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("moe_decode", name, exc))
    return results


def _bench_fused_norm_rope(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch

    results: list[dict[str, Any]] = []
    # 1) FusedAddRMSNorm
    for m, d in ((32, 4096), (2048, 4096), (2048, 2560)):
        name = f"fused_add_rmsnorm_M{m}_D{d}"
        try:
            # Read x + residual + w, write x + residual = 4*M*D*2 + D*2
            roof = roof_streaming((4 * m * d + d) * 2, hw, f"fused_add_rmsnorm(M={m},D={d})")
            r = compute_rotating_slots(4 * m * d * 2, hw.l2_bytes, max_slots=8)
            xs = [torch.randn(m, d, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            rs = [torch.randn(m, d, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            w = torch.ones(d, dtype=torch.float16, device="cuda")

            def make_fn(i: int):
                return lambda: torch.ops._attpatt_v100_ops.fused_add_rmsnorm_fp16(
                    xs[i], rs[i], w, 1e-6, False
                )

            make_fn(0)()
            _check_finite(xs[0], name)
            t = time_cuda_graph_cold_l2([make_fn(i) for i in range(r)])
            results.append(_record_case("fused_norm_rope", name, roof, t))
            del xs, rs, w
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("fused_norm_rope", name, exc))

    # 2) QK-Norm + RoPE (Qwen3 D=128 & Gemma-4 D=256)
    for name, m, hq, hkv, d in (
        ("qkv_norm_rope_q3_D128_M32", 32, 32, 8, 128),
        ("qkv_norm_rope_q3_D128_M2048", 2048, 32, 8, 128),
        ("qkv_norm_rope_g4_D256_M2048", 2048, 8, 2, 256),
    ):
        try:
            q_sz, kv_sz = hq * d, hkv * d
            tot_cols = q_sz + 2 * kv_sz
            # In-place read+write Q & K (and V if has_v_norm); here Q+K = (q_sz + kv_sz)
            bytes_rw = 2 * m * (q_sz + kv_sz) * 2 + m * d * 2
            roof = roof_streaming(bytes_rw, hw, f"qkv_norm_rope(M={m},Hq={hq},Hkv={hkv},D={d})")
            r = compute_rotating_slots(m * tot_cols * 2, hw.l2_bytes, max_slots=8)
            qkvs = [torch.randn(m, tot_cols, dtype=torch.float16, device="cuda") * 0.1 for _ in range(r)]
            qw = torch.ones(d, dtype=torch.float16, device="cuda")
            kw = torch.ones(d, dtype=torch.float16, device="cuda")
            pos = torch.arange(m, dtype=torch.int64, device="cuda") % 2048
            cs = torch.randn(4096, d, dtype=torch.float16, device="cuda") * 0.5

            def make_fn(i: int):
                return lambda: torch.ops._attpatt_v100_ops.fused_qkv_norm_rope_fp16(
                    qkvs[i], qw, kw, pos, cs, q_sz, kv_sz, d, d, 1e-6, False, True, False
                )

            make_fn(0)()
            _check_finite(qkvs[0], name)
            t = time_cuda_graph_cold_l2([make_fn(i) for i in range(r)])
            results.append(_record_case("fused_norm_rope", name, roof, t))
            del qkvs, qw, kw, pos, cs
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("fused_norm_rope", name, exc))

    return results


def _bench_sample_topk(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    cases = [
        ("q3_V152K_B1_nopen", 1, 151936, False),
        ("q3_V152K_B32_nopen", 32, 151936, False),
        ("q35_V248K_B32_pen", 32, 248320, True),
        ("gemma4_V262K_B64_nopen", 64, 262144, False),
        ("gemma4_V262K_B64_pen", 64, 262144, True),
    ]
    for name, b, v, has_pen in cases:
        try:
            mask_words = (v + 31) // 32
            bytes_rw = b * v * 2 + (2 * b * mask_words * 4 if has_pen else 0)
            roof = roof_streaming(bytes_rw, hw, f"sample_topk(B={b},V={v},pen={has_pen})")
            r = compute_rotating_slots(b * v * 2, hw.l2_bytes, max_slots=6)
            logits_list = [torch.randn(b, v, dtype=torch.float16, device="cuda") for _ in range(r)]
            idx_map = torch.arange(b, dtype=torch.int32, device="cuda")
            positions = torch.full((b,), 128, dtype=torch.int64, device="cuda")
            temp = torch.full((b,), 0.7, dtype=torch.float32, device="cuda")
            top_k = torch.full((b,), 20, dtype=torch.int32, device="cuda")
            top_p = torch.full((b,), 0.8, dtype=torch.float32, device="cuda")
            min_p = torch.zeros(b, dtype=torch.float32, device="cuda")
            seeds = torch.full((b,), 42, dtype=torch.int64, device="cuda")
            rep = torch.full((b,), 1.05 if has_pen else 1.0, dtype=torch.float32, device="cuda")
            pres = torch.full((b,), 1.5 if has_pen else 0.0, dtype=torch.float32, device="cuda")
            pmask = torch.zeros(b, mask_words, dtype=torch.int32, device="cuda")
            omask = torch.zeros(b, mask_words, dtype=torch.int32, device="cuda")

            def make_fn(i: int):
                return lambda: ops.fused_sample_topk(
                    logits_list[i], idx_map, positions, temp, top_k, top_p, min_p,
                    seeds, rep, pres, pmask, omask, 20, 0, False, False, has_pen, False,
                )

            s0, _, _, _ = make_fn(0)()
            if (s0 < 0).any().item() or (s0 >= v).any().item():
                raise RuntimeError("Sampled token ID out of vocab range")
            t = time_cuda_graph_cold_l2([make_fn(i) for i in range(r)])
            results.append(_record_case("sample_topk", name, roof, t))
            del logits_list, pmask, omask
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("sample_topk", name, exc))
    return results


def _bench_dlm_ops(hw: HardwareCeiling) -> list[dict[str, Any]]:
    import torch
    from vllm.attpatt_v100 import ops

    results: list[dict[str, Any]] = []
    # 1) Bidirectional FlashAttention D=128 (LLaDA MHA & Dream GQA)
    for name, b, seq_len, hq, hkv in (
        ("llada_bidir_B1_L312", 1, 312, 32, 32),
        ("llada_bidir_B1_L568", 1, 568, 32, 32),
        ("llada_bidir_B4_L568", 4, 568, 32, 32),
        ("dream_bidir_B1_L568", 1, 568, 28, 4),
        ("dream_bidir_B4_L568", 4, 568, 28, 4),
    ):
        try:
            slens = [seq_len] * b
            roof = roof_prefill_attn(slens, hq, hkv, 128, hw, causal=False)
            tot = b * seq_len
            q = torch.randn(tot, hq, 128, dtype=torch.float16, device="cuda") * 0.1
            k = torch.randn(tot, hkv, 128, dtype=torch.float16, device="cuda") * 0.1
            v = torch.randn(tot, hkv, 128, dtype=torch.float16, device="cuda") * 0.1
            out = torch.empty_like(q)
            cu = torch.arange(0, tot + 1, seq_len, dtype=torch.int32, device="cuda")
            scale = 1.0 / math.sqrt(128)

            def fn():
                return ops.bidir_attn_d128(q, k, v, out, cu, seq_len, scale)

            fn()
            _check_finite(out, name)
            t = time_cuda_graph_cold_l2([fn], inner=2, replays=8, rounds=7)
            results.append(_record_case("dlm_ops", name, roof, t))
            del q, k, v, out, cu
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("dlm_ops", name, exc))

    # 2) Masked lm_head + argmax_conf (LLaDA V=126464 K=4096, Dream V=152064 K=3584)
    from benchmarks.attpatt_v100.roofline import roof_from_work

    for name, v_sz, k_sz, m_total, m_masked, mode in (
        ("llada_masked_lmh_T312_M1", 126464, 4096, 312, 1, 0),
        ("llada_masked_lmh_T312_M32", 126464, 4096, 312, 32, 0),
        ("llada_masked_lmh_T312_M64", 126464, 4096, 312, 64, 0),
        ("llada_masked_lmh_T568_M128", 126464, 4096, 568, 128, 0),
        ("llada_masked_lmh_T568_M256", 126464, 4096, 568, 256, 0),
        ("dream_masked_lmh_T568_M32_m1", 152064, 3584, 568, 32, 1),
        ("dream_masked_lmh_T568_M128_m1", 152064, 3584, 568, 128, 1),
    ):
        try:
            bytes_rw = (v_sz * k_sz + m_masked * k_sz) * 2 + m_masked * 12
            flops = 2.0 * m_masked * v_sz * k_sz
            roof = roof_from_work(
                bytes_rw, flops, hw, f"dlm_masked_lmh(M={m_masked},V={v_sz},K={k_sz})"
            )
            hidden = torch.randn(m_total, k_sz, dtype=torch.float16, device="cuda") * 0.1
            h_rows = torch.arange(m_total, dtype=torch.int64, device="cuda")
            f_idx = torch.arange(m_total, dtype=torch.int64, device="cuda")
            is_mask = torch.zeros(m_total, dtype=torch.bool, device="cuda")
            is_mask[-m_masked:] = True
            lm_w = torch.randn(v_sz, k_sz, dtype=torch.float16, device="cuda") * 0.02
            x0 = torch.empty(m_total, dtype=torch.int64, device="cuda")
            conf = torch.empty(m_total, dtype=torch.float32, device="cuda")

            def fn():
                ops.dlm_masked_lm_head_argmax_conf(
                    hidden, h_rows, f_idx, is_mask, lm_w, x0, conf, v_sz, mode
                )

            fn()
            _check_finite(conf[-m_masked:], name)
            t = time_cuda_graph_cold_l2([fn], inner=2, replays=6, rounds=7)
            results.append(_record_case("dlm_ops", name, roof, t))
            del hidden, lm_w, x0, conf
            torch.cuda.empty_cache()
        except Exception as exc:
            results.append(_record_error("dlm_ops", name, exc))

    return results


_FAMILY_RUNNERS = {
    "skinny_gemm": _bench_skinny_gemm,
    "prefill_gemm": _bench_prefill_gemm,
    "decode_attn": _bench_decode_attn,
    "sw_prefill": _bench_sw_prefill,
    "gdn_decode": _bench_gdn_decode,
    "gdn_prefill": _bench_gdn_prefill,
    "mla_decode": _bench_mla_decode,
    "moe_decode": _bench_moe_decode,
    "fused_norm_rope": _bench_fused_norm_rope,
    "sample_topk": _bench_sample_topk,
    "dlm_ops": _bench_dlm_ops,
}


def run_kernel_suite(
    hw: HardwareCeiling,
    families: list[str] | None = None,
) -> dict[str, Any]:
    """Run selected V100 operator microbenchmark families and return JSON report."""
    import vllm

    selected = list(ALL_FAMILIES) if not families else families
    all_cases: list[dict[str, Any]] = []
    for fam in selected:
        if fam not in _FAMILY_RUNNERS:
            raise ValueError(f"Unknown family {fam!r}; valid: {list(ALL_FAMILIES)}")
        print(f">>> Benchmarking family: {fam} ...", flush=True)
        fam_cases = _FAMILY_RUNNERS[fam](hw)
        for c in fam_cases:
            if c["status"] == "OK":
                print(
                    f"  [OK]  {c['case']:28s} {c['median_us']:8.2f} us | "
                    f"roof={c['roof_real_us']:7.2f} us | gap={c['gap_real_us']:+8.2f} us | "
                    f"eff={c['eff_real_pct']:5.1f}%R ({c['achieved_str']})",
                    flush=True,
                )
            else:
                print(f"  [ERR] {c['case']:28s} {c['error']}", flush=True)
        all_cases.extend(fam_cases)

    return {
        "kind": "v100_kernel_suite",
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "hardware": hw.to_dict(),
        "families": selected,
        "cases": all_cases,
    }
