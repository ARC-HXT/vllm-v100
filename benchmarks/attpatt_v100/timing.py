# SPDX-License-Identifier: Apache-2.0
"""Cold-L2 CUDA-Graph timing and torch.profiler kernel attribution."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TimingResult:
    """Timing measurement with stability spread metadata."""

    median_us: float
    min_us: float
    max_us: float
    spread_pct: float
    slots: int
    mode: str  # "cuda_graph_cold_l2" or "eager_cold_l2"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_rotating_slots(
    footprint_bytes: float,
    l2_bytes: int,
    *,
    min_slots: int = 2,
    max_slots: int = 16,
    l2_multiplier: int = 8,
    max_total_bytes: int = 1536 * 1024 * 1024,
) -> int:
    """Compute rotating buffer slot count to exceed GPU L2 without OOM."""
    if footprint_bytes <= 0:
        return min_slots
    target = max(l2_bytes * l2_multiplier, 48 * 1024 * 1024)
    need = int(-(-target // footprint_bytes))
    cap = max(1, int(max_total_bytes // footprint_bytes))
    return max(1, min(max(min_slots, need), max_slots, cap))


def time_cuda_graph_cold_l2(
    calls: list[Callable[[], Any]],
    *,
    inner: int = 2,
    replays: int = 12,
    rounds: int = 9,
    warmup: int = 10,
) -> TimingResult:
    """Time rotating-buffer callables inside one CUDA Graph (zero launch OH).

    Args:
        calls: List of R slot callables cycling over distinct device buffers.
        inner: Number of full cycles captured inside one graph.
        replays: Graph replays timed per round.
        rounds: Independent timed rounds (median reported).
        warmup: Untimed graph replays to stabilize GPU clocks.

    Returns:
        TimingResult in microseconds per single call.
    """
    import torch

    n_slots = len(calls)
    cap_stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(cap_stream):
        for fn in calls:
            fn()
    cap_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        for i in range(n_slots * inner):
            calls[i % n_slots]()
    torch.cuda.synchronize()

    for _ in range(warmup):
        graph.replay()

    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(rounds)
    ]
    for s_ev, e_ev in events:
        s_ev.record()
        for _ in range(replays):
            graph.replay()
        e_ev.record()
    torch.cuda.synchronize()

    denom = float(replays * n_slots * inner)
    samples_us = [s.elapsed_time(e) * 1e3 / denom for s, e in events]
    med = statistics.median(samples_us)
    lo, hi = min(samples_us), max(samples_us)
    spread = 100.0 * (hi - lo) / max(med, 1e-9)
    return TimingResult(
        median_us=round(med, 3),
        min_us=round(lo, 3),
        max_us=round(hi, 3),
        spread_pct=round(spread, 2),
        slots=n_slots,
        mode="cuda_graph_cold_l2",
    )


def time_eager_cold_l2(
    calls: list[Callable[[], Any]],
    *,
    iters_per_round: int = 10,
    rounds: int = 7,
    warmup: int = 5,
) -> TimingResult:
    """Time eager callables over rotating buffers with back-to-back events."""
    import torch

    n_slots = len(calls)
    for _ in range(warmup):
        for fn in calls:
            fn()
    torch.cuda.synchronize()

    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(rounds)
    ]
    for s_ev, e_ev in events:
        s_ev.record()
        for i in range(iters_per_round):
            calls[i % n_slots]()
        e_ev.record()
    torch.cuda.synchronize()

    samples_us = [s.elapsed_time(e) * 1e3 / float(iters_per_round) for s, e in events]
    med = statistics.median(samples_us)
    lo, hi = min(samples_us), max(samples_us)
    spread = 100.0 * (hi - lo) / max(med, 1e-9)
    return TimingResult(
        median_us=round(med, 3),
        min_us=round(lo, 3),
        max_us=round(hi, 3),
        spread_pct=round(spread, 2),
        slots=n_slots,
        mode="eager_cold_l2",
    )


# Ordered (bucket_name, regex) table for classifying GPU kernels on V100.
_BUCKET_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("MEMCPY_MEMSET", re.compile(r"^(Memcpy|Memset|cudaMem)", re.I)),
    ("NCCL_COMM", re.compile(r"nccl", re.I)),
    (
        "V100_SKINNY_GEMM",
        re.compile(
            r"(skinny_gemm|gu_act_|fused_gate_up|ple_gate|k256_m|hmma_bm64)", re.I
        ),
    ),
    (
        "V100_DECODE_ATTN",
        re.compile(r"(decode_attn|attn_split|attn_combine|attn_inline_plan|attn_plan)", re.I),
    ),
    ("V100_SW_PREFILL", re.compile(r"(sw_prefill|sw_gqa4|splitd)", re.I)),
    ("V100_GDN_DECODE", re.compile(r"gdn_decode", re.I)),
    (
        "V100_GDN_PREFILL",
        re.compile(
            r"(gdn_kkt|gdn_recurrence|gdn_conv|gdn_prefill|gdn_gated|"
            r"fused_conv1d_post_conv_prefill)",
            re.I,
        ),
    ),
    ("V100_MLA_DECODE", re.compile(r"mla_decode", re.I)),
    ("V100_MOE", re.compile(r"attpatt.*moe|v100_moe|moe_sum_vec|moe_hmma", re.I)),
    (
        "V100_NORM_ROPE",
        re.compile(
            r"(rmsnorm_fp16|rmsnorm_vec8|qkv_norm_rope|qk_rmsnorm_rope|"
            r"fused_qk_norm_rope|qkv_rope_|fused_act_and_mul|gelu_tanh_mul|"
            r"fused_sigmoid_gate_mul|reshape_and_cache_fp16)",
            re.I,
        ),
    ),
    ("V100_SAMPLE", re.compile(r"sample_(topk|greedy|rank)", re.I)),
    (
        "V100_DLM",
        re.compile(r"(bidir_attn|dlm_(argmax|masked|compact|gather)|lm_head_f32_)", re.I),
    ),
    ("CUBLAS_GEMM", re.compile(r"(volta_.*gemm|gemm|cutlass.*gemm|splitKreduce)", re.I)),
    ("CUTLASS_FMHA", re.compile(r"fmha_cutlass", re.I)),
    (
        "TRITON_KERNEL",
        re.compile(r"(^triton_|_triton_|kernel_unified_attention|chunk_gated_delta)", re.I),
    ),
    (
        "PYTORCH_ELEMENTWISE",
        re.compile(r"(at::native::|vectorized_elementwise|unrolled_elementwise|CatArray)", re.I),
    ),
]

V100_CUSTOM_BUCKETS = frozenset(
    {
        "V100_SKINNY_GEMM",
        "V100_DECODE_ATTN",
        "V100_SW_PREFILL",
        "V100_GDN_DECODE",
        "V100_GDN_PREFILL",
        "V100_MLA_DECODE",
        "V100_MOE",
        "V100_NORM_ROPE",
        "V100_SAMPLE",
        "V100_DLM",
    }
)


def classify_kernel(name: str) -> str:
    """Map a raw CUDA kernel name into a semantic V100 attribution bucket."""
    for bucket, pat in _BUCKET_RULES:
        if pat.search(name):
            return bucket
    return "OTHER"


@dataclass
class KernelAttribution:
    """Aggregated GPU profiler breakdown + dispatch audit."""

    wall_ms: float
    gpu_busy_ms: float
    host_bubble_ms: float
    host_bubble_pct: float
    v100_custom_pct: float
    buckets: dict[str, dict[str, Any]]
    top_kernels: list[dict[str, Any]]
    fallback_alarms: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_kernel_events(
    kernel_records: list[tuple[str, float, int]],
    wall_ms: float,
    *,
    num_steps: int = 1,
    fallback_alarm_pct: float = 1.5,
) -> KernelAttribution:
    """Classify and aggregate (kernel_name, total_us, count) profiler records.

    Args:
        kernel_records: Sequence of (kernel_name, total_cuda_us, call_count).
        wall_ms: Total wall-clock time across all `num_steps` in milliseconds.
        num_steps: Number of profiled steps (normalizes reported ms per step).
        fallback_alarm_pct: Flag Triton / PyTorch elementwise / unexpected
            kernels exceeding this percentage of GPU time.

    Returns:
        KernelAttribution normalized to a single step.
    """
    steps = max(1, int(num_steps))
    wall_per_step = wall_ms / steps

    merged: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for name, total_us, count in kernel_records:
        merged[name][0] += total_us / 1e3 / steps
        merged[name][1] += count / steps

    gpu_busy = sum(v[0] for v in merged.values())
    denom = max(gpu_busy, 1e-9)

    bucket_ms: dict[str, float] = defaultdict(float)
    bucket_cnt: dict[str, float] = defaultdict(float)
    top_list: list[dict[str, Any]] = []
    alarms: list[dict[str, Any]] = []

    for name, (ms, cnt) in sorted(
        merged.items(), key=lambda kv: kv[1][0], reverse=True
    ):
        bucket = classify_kernel(name)
        pct = 100.0 * ms / denom
        bucket_ms[bucket] += ms
        bucket_cnt[bucket] += cnt
        item = {
            "name": name[:120],
            "bucket": bucket,
            "ms_per_step": round(ms, 4),
            "pct_gpu": round(pct, 2),
            "calls_per_step": round(cnt, 2),
        }
        if len(top_list) < 20:
            top_list.append(item)
        if (
            bucket in ("TRITON_KERNEL", "PYTORCH_ELEMENTWISE", "OTHER")
            and pct >= fallback_alarm_pct
        ):
            alarms.append(item)

    buckets_out = {
        b: {
            "ms_per_step": round(ms, 4),
            "pct_gpu": round(100.0 * ms / denom, 2),
            "calls_per_step": round(bucket_cnt[b], 2),
        }
        for b, ms in sorted(bucket_ms.items(), key=lambda kv: kv[1], reverse=True)
    }

    custom_ms = sum(
        ms for b, ms in bucket_ms.items() if b in V100_CUSTOM_BUCKETS
    )
    host_bubble = max(0.0, wall_per_step - gpu_busy)
    bubble_pct = 100.0 * host_bubble / max(wall_per_step, 1e-9)

    return KernelAttribution(
        wall_ms=round(wall_per_step, 4),
        gpu_busy_ms=round(gpu_busy, 4),
        host_bubble_ms=round(host_bubble, 4),
        host_bubble_pct=round(bubble_pct, 2),
        v100_custom_pct=round(100.0 * custom_ms / denom, 2),
        buckets=buckets_out,
        top_kernels=top_list,
        fallback_alarms=alarms,
    )


def _collect_cuda_events(prof: Any) -> list[tuple[str, float, int]]:
    records: list[tuple[str, float, int]] = []
    for evt in prof.key_averages():
        cuda_us = getattr(evt, "self_device_time_total", None)
        if cuda_us is None:
            cuda_us = getattr(evt, "self_cuda_time_total", 0.0)
        if cuda_us > 0:
            records.append((evt.key, float(cuda_us), int(evt.count)))
    return records


def diff_kernel_events(
    lo_records: list[tuple[str, float, int]],
    hi_records: list[tuple[str, float, int]],
) -> list[tuple[str, float, int]]:
    """Subtract baseline (prefill+lo) kernel totals from (prefill+hi) totals."""
    lo_map: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for name, us, cnt in lo_records:
        lo_map[name][0] += us
        lo_map[name][1] += cnt

    hi_map: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for name, us, cnt in hi_records:
        hi_map[name][0] += us
        hi_map[name][1] += cnt

    diff: list[tuple[str, float, int]] = []
    for name, (hi_us, hi_cnt) in hi_map.items():
        lo_us, lo_cnt = lo_map.get(name, (0.0, 0.0))
        d_us = hi_us - lo_us
        d_cnt = int(round(max(0.0, hi_cnt - lo_cnt)))
        if d_us > 0.0 and d_cnt > 0:
            diff.append((name, d_us, d_cnt))
    return diff


def profile_callable(
    fn: Callable[[], Any],
    *,
    num_steps: int = 1,
    fallback_alarm_pct: float = 1.5,
    trace_path: str | None = None,
) -> KernelAttribution:
    """Profile a GPU callable with torch.profiler and return attribution."""
    import time
    import torch

    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
    ) as prof:
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1e3

    if trace_path:
        prof.export_chrome_trace(trace_path)

    return summarize_kernel_events(
        _collect_cuda_events(prof),
        wall_ms,
        num_steps=num_steps,
        fallback_alarm_pct=fallback_alarm_pct,
    )


def profile_callable_diff(
    fn_lo: Callable[[], Any],
    fn_hi: Callable[[], Any],
    *,
    delta_steps: int,
    fallback_alarm_pct: float = 1.5,
    trace_path: str | None = None,
) -> KernelAttribution:
    """Differential torch.profiler isolating steady-state decode from prefill."""
    import time
    import torch

    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
    ) as prof_lo:
        t0 = time.perf_counter()
        fn_lo()
        torch.cuda.synchronize()
        wall_lo_ms = (time.perf_counter() - t0) * 1e3

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
    ) as prof_hi:
        t0 = time.perf_counter()
        fn_hi()
        torch.cuda.synchronize()
        wall_hi_ms = (time.perf_counter() - t0) * 1e3

    if trace_path:
        prof_hi.export_chrome_trace(trace_path)

    diff_recs = diff_kernel_events(
        _collect_cuda_events(prof_lo), _collect_cuda_events(prof_hi)
    )
    return summarize_kernel_events(
        diff_recs,
        max(0.0, wall_hi_ms - wall_lo_ms),
        num_steps=delta_steps,
        fallback_alarm_pct=fallback_alarm_pct,
    )
