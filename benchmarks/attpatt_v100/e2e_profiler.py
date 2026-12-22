# SPDX-License-Identifier: Apache-2.0
"""Whole-model E2E Roofline profiler and silent-fallback auditor on V100."""

from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.attpatt_v100.roofline import (
    HardwareCeiling,
    compute_model_roofline,
)
from benchmarks.attpatt_v100.timing import profile_callable, profile_callable_diff


@dataclass(frozen=True)
class E2ECaseSpec:
    """Declarative specification for one whole-model benchmark case."""

    name: str
    phase: str  # "decode" | "prefill" | "dlm_step"
    seq_lens: list[int]
    profile_steps: int = 8
    diff_lo: int = 8
    diff_hi: int = 72


DEFAULT_CAUSAL_CASES: dict[str, E2ECaseSpec] = {
    "dec_b1_l128": E2ECaseSpec("dec_b1_l128", "decode", [128]),
    "dec_b1_l2048": E2ECaseSpec("dec_b1_l2048", "decode", [2048]),
    "dec_b1_l8192": E2ECaseSpec("dec_b1_l8192", "decode", [8192]),
    "dec_b8_l2048": E2ECaseSpec("dec_b8_l2048", "decode", [2048] * 8),
    "dec_b8_l8192": E2ECaseSpec("dec_b8_l8192", "decode", [8192] * 8),
    "dec_b32_l128": E2ECaseSpec("dec_b32_l128", "decode", [128] * 32),
    "dec_b32_l2048": E2ECaseSpec("dec_b32_l2048", "decode", [2048] * 32),
    "dec_bimodal_b32": E2ECaseSpec(
        "dec_bimodal_b32", "decode", [8192] * 4 + [384] * 28, diff_lo=4, diff_hi=36
    ),
    "dec_bimodal_b56": E2ECaseSpec(
        "dec_bimodal_b56", "decode", [12288] * 10 + [384] * 46, diff_lo=4, diff_hi=36
    ),
    "pre_l512": E2ECaseSpec("pre_l512", "prefill", [512], profile_steps=1),
    "pre_l2048": E2ECaseSpec("pre_l2048", "prefill", [2048], profile_steps=1),
    "pre_l4096": E2ECaseSpec("pre_l4096", "prefill", [4096], profile_steps=1),
}

DEFAULT_DLM_CASES: dict[str, E2ECaseSpec] = {
    "dlm_b1_l312": E2ECaseSpec("dlm_b1_l312", "dlm_step", [312], profile_steps=1),
    "dlm_b4_l312": E2ECaseSpec("dlm_b4_l312", "dlm_step", [312] * 4, profile_steps=1),
    "dlm_b1_l568": E2ECaseSpec("dlm_b1_l568", "dlm_step", [568], profile_steps=1),
}


def _make_prompts(
    seq_lens: list[int], vocab_safe: int = 10000, salt: int = 0
) -> list[dict[str, Any]]:
    # Deterministic non-degenerate token IDs (avoids special tokens & collapse).
    prompts = []
    for i, sl in enumerate(seq_lens):
        base = 500 + ((i + salt * 31) * 97) % 3000
        toks = [base + ((j + salt * 7) * 13) % vocab_safe for j in range(sl)]
        prompts.append({"prompt_token_ids": toks})
    return prompts


def run_e2e_profile(
    model_path: str | Path,
    hw: HardwareCeiling,
    case_names: list[str] | None = None,
    *,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.88,
    max_num_seqs: int = 64,
    enable_prefix_caching: bool = False,
    enforce_eager: bool = False,
    profile_dir: str | None = None,
    is_dlm: bool = False,
    dlm_gen_len: int = 256,
    dlm_steps: int = 64,
) -> dict[str, Any]:
    """Run whole-model E2E Roofline timing + torch.profiler dispatch audit."""
    # Force in-process EngineCore so torch.profiler captures 100% of GPU kernels.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    mp = Path(model_path)
    case_bank = DEFAULT_DLM_CASES if is_dlm else DEFAULT_CAUSAL_CASES
    if not case_names:
        selected_names = (
            list(DEFAULT_DLM_CASES.keys())
            if is_dlm
            else [
                "dec_b1_l2048",
                "dec_b8_l2048",
                "dec_b8_l8192",
                "dec_b32_l2048",
                "pre_l512",
                "pre_l2048",
                "pre_l4096",
            ]
        )
    else:
        selected_names = case_names

    specs = [case_bank[n] for n in selected_names]
    need_len = max(max(s.seq_lens) + 128 for s in specs)
    eff_max_len = max(max_model_len, need_len)

    llm_kwargs: dict[str, Any] = dict(
        model=str(mp),
        dtype="float16",
        trust_remote_code=True,
        max_model_len=eff_max_len,
        max_num_seqs=max(max_num_seqs, max(len(s.seq_lens) for s in specs)),
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=enable_prefix_caching,
        enforce_eager=enforce_eager,
    )
    print(f">>> Initializing vLLM for {mp.name} (max_len={eff_max_len}) ...", flush=True)
    if profile_dir:
        Path(profile_dir).mkdir(parents=True, exist_ok=True)
    llm = LLM(**llm_kwargs)

    # Warmup CUDA graphs and allocator cleanly.
    warm_sp = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
    llm.generate(_make_prompts([64]), warm_sp, use_tqdm=False)
    torch.cuda.synchronize()

    out_cases: list[dict[str, Any]] = []
    for spec in specs:
        print(f">>> Running E2E case: {spec.name} ({spec.phase}) ...", flush=True)
        try:
            prompts = _make_prompts(spec.seq_lens)
            if spec.phase == "decode":
                # Differential steady-state decode: (T(hi) - T(lo)) / (hi - lo).
                # Completely excludes prefill and Python prompt-ingest overhead.
                sp_lo = SamplingParams(
                    temperature=0.0, max_tokens=spec.diff_lo, ignore_eos=True
                )
                sp_hi = SamplingParams(
                    temperature=0.0, max_tokens=spec.diff_hi, ignore_eos=True
                )
                # Warmup exact batch shape once.
                llm.generate(prompts, sp_lo, use_tqdm=False)
                torch.cuda.synchronize()

                t0 = time.perf_counter()
                llm.generate(prompts, sp_lo, use_tqdm=False)
                torch.cuda.synchronize()
                t_lo_ms = (time.perf_counter() - t0) * 1e3

                t0 = time.perf_counter()
                llm.generate(prompts, sp_hi, use_tqdm=False)
                torch.cuda.synchronize()
                t_hi_ms = (time.perf_counter() - t0) * 1e3

                delta_steps = spec.diff_hi - spec.diff_lo
                wall_ms = (t_hi_ms - t_lo_ms) / delta_steps

                # Differential torch.profiler: subtract (prefill + 2 decode) from
                # (prefill + 26 decode) so long-context decode attribution has
                # ZERO prefill contamination!
                prof_lo_tok = 2
                prof_hi_tok = 26
                sp_p_lo = SamplingParams(
                    temperature=0.0, max_tokens=prof_lo_tok, ignore_eos=True
                )
                sp_p_hi = SamplingParams(
                    temperature=0.0, max_tokens=prof_hi_tok, ignore_eos=True
                )
                trace_p = (
                    str(Path(profile_dir) / f"{mp.name}_{spec.name}.json")
                    if profile_dir
                    else None
                )
                attr = profile_callable_diff(
                    lambda: llm.generate(prompts, sp_p_lo, use_tqdm=False),
                    lambda: llm.generate(prompts, sp_p_hi, use_tqdm=False),
                    delta_steps=prof_hi_tok - prof_lo_tok,
                    trace_path=trace_p,
                )
                eff_slens = [s + (spec.diff_lo + spec.diff_hi) // 2 for s in spec.seq_lens]
                mroof = compute_model_roofline(mp, phase="decode", seq_lens=eff_slens, hw=hw)

            elif spec.phase == "prefill":
                sp_pre = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
                llm.generate(_make_prompts(spec.seq_lens, salt=0), sp_pre, use_tqdm=False)
                torch.cuda.synchronize()

                samples = []
                for rep_i in range(3):
                    p_rep = _make_prompts(
                        spec.seq_lens, salt=(rep_i + 1 if enable_prefix_caching else 0)
                    )
                    t0 = time.perf_counter()
                    llm.generate(p_rep, sp_pre, use_tqdm=False)
                    torch.cuda.synchronize()
                    samples.append((time.perf_counter() - t0) * 1e3)
                wall_ms = sorted(samples)[1]

                trace_p = (
                    str(Path(profile_dir) / f"{mp.name}_{spec.name}.json")
                    if profile_dir
                    else None
                )
                p_prof = _make_prompts(
                    spec.seq_lens, salt=(99 if enable_prefix_caching else 0)
                )
                attr = profile_callable(
                    lambda: llm.generate(p_prof, sp_pre, use_tqdm=False),
                    num_steps=1,
                    trace_path=trace_p,
                )
                mroof = compute_model_roofline(
                    mp, phase="prefill", seq_lens=spec.seq_lens, hw=hw
                )

            else:  # dlm_step
                prompt_lens = [max(16, s - dlm_gen_len) for s in spec.seq_lens]
                dlm_prompts = _make_prompts(prompt_lens)
                sp_dlm = SamplingParams(
                    temperature=0.0,
                    max_tokens=dlm_gen_len,
                    extra_args={
                        "diffusion_max_steps": dlm_steps,
                        "diffusion_block_length": 32,
                    },
                )
                llm.generate(dlm_prompts, sp_dlm, use_tqdm=False)
                torch.cuda.synchronize()

                t0 = time.perf_counter()
                llm.generate(dlm_prompts, sp_dlm, use_tqdm=False)
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t0) * 1e3 / dlm_steps

                trace_p = (
                    str(Path(profile_dir) / f"{mp.name}_{spec.name}.json")
                    if profile_dir
                    else None
                )
                attr = profile_callable(
                    lambda: llm.generate(dlm_prompts, sp_dlm, use_tqdm=False),
                    num_steps=dlm_steps,
                    trace_path=trace_p,
                )
                mroof = compute_model_roofline(
                    mp,
                    phase="dlm_step",
                    seq_lens=spec.seq_lens,
                    hw=hw,
                    dlm_masked_tokens=len(spec.seq_lens) * (dlm_gen_len // 2),
                )

            eff_real = 100.0 * mroof.roof_real_ms / max(wall_ms, 1e-9)
            eff_raw = 100.0 * mroof.roof_raw_ms / max(wall_ms, 1e-9)
            gap_real = wall_ms - mroof.roof_real_ms

            case_rec = {
                "status": "OK",
                "case": spec.name,
                "phase": spec.phase,
                "seq_lens": spec.seq_lens,
                "wall_ms": round(wall_ms, 3),
                "roof_real_ms": round(mroof.roof_real_ms, 3),
                "roof_raw_ms": round(mroof.roof_raw_ms, 3),
                "gap_real_ms": round(gap_real, 3),
                "eff_real_pct": round(eff_real, 2),
                "eff_raw_pct": round(eff_raw, 2),
                "bound_real": mroof.bound_real,
                "alt_roof_real_ms": (
                    round(mroof.alt_roof_real_ms, 3)
                    if mroof.alt_roof_real_ms is not None
                    else None
                ),
                "alt_note": mroof.alt_note,
                "attribution": attr.to_dict(),
            }
            print(
                f"  [OK] {spec.name:18s} wall={wall_ms:7.2f}ms | "
                f"roof={mroof.roof_real_ms:6.2f}ms | gap={gap_real:+6.2f}ms | "
                f"eff={eff_real:5.1f}%R | custom={attr.v100_custom_pct:5.1f}% | "
                f"alarms={len(attr.fallback_alarms)}",
                flush=True,
            )
            out_cases.append(case_rec)
        except Exception as exc:
            print(f"  [ERR] {spec.name}: {type(exc).__name__}: {exc}", flush=True)
            out_cases.append(
                {
                    "status": "ERR",
                    "case": spec.name,
                    "phase": spec.phase,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "kind": "v100_e2e_profile",
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "model_name": mp.name,
        "model_path": str(mp),
        "hardware": hw.to_dict(),
        "cases": out_cases,
    }
