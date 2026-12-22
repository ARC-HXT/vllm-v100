# SPDX-License-Identifier: Apache-2.0
"""Hardware ceiling calibration and analytical Roofline models for V100."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HardwareCeiling:
    """Measured saturated and nameplate hardware ceilings for a GPU."""

    device_name: str
    compute_capability: str
    sm_count: int
    vram_gib: float
    l2_bytes: int
    bw_real_gbps: float
    bw_raw_gbps: float
    tc_real_tflops: float
    tc_raw_tflops: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HardwareCeiling:
        return cls(**data)


V100_SXM2_DEFAULT = HardwareCeiling(
    device_name="Tesla V100-SXM2-32GB",
    compute_capability="7.0",
    sm_count=80,
    vram_gib=32.0,
    l2_bytes=6 * 1024 * 1024,
    bw_real_gbps=858.0,
    bw_raw_gbps=900.0,
    tc_real_tflops=89.0,
    tc_raw_tflops=125.0,
)

# Nameplate (bw_gbps, fp16_tc_tflops) lookup by device substring.
_NAMEPLATE_TABLE: list[tuple[str, float, float]] = [
    ("V100-SXM2", 900.0, 125.0),
    ("V100-PCIE", 900.0, 112.0),
    ("V100", 900.0, 125.0),
    ("RTX 3090", 936.2, 71.0),
    ("RTX 4090", 1008.0, 165.2),
    ("A100-SXM4-80GB", 2039.0, 312.0),
    ("A100", 1555.0, 312.0),
    ("H100-SXM", 3350.0, 989.0),
    ("H800", 3350.0, 989.0),
]


def _lookup_nameplate(device_name: str) -> tuple[float, float]:
    upper = device_name.upper()
    for key, bw, tc in _NAMEPLATE_TABLE:
        if key.upper() in upper:
            return bw, tc
    return 900.0, 125.0


@dataclass(frozen=True)
class OpRoofline:
    """Implementation-independent theoretical minimum work for an op."""

    bytes_moved: float
    flops: float
    roof_real_us: float
    roof_raw_us: float
    bound_real: str
    bound_raw: str
    formula: str
    alt_roof_real_us: float | None = None
    alt_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def roof_from_work(
    bytes_moved: float,
    flops: float,
    hw: HardwareCeiling,
    formula: str,
    *,
    alt_bytes_moved: float | None = None,
    alt_note: str = "",
) -> OpRoofline:
    """Compute real and nameplate Roofline lower bounds from work totals."""
    mem_real = bytes_moved / (hw.bw_real_gbps * 1e3)
    cmp_real = flops / (hw.tc_real_tflops * 1e6)
    mem_raw = bytes_moved / (hw.bw_raw_gbps * 1e3)
    cmp_raw = flops / (hw.tc_raw_tflops * 1e6)

    roof_real = max(mem_real, cmp_real)
    roof_raw = max(mem_raw, cmp_raw)
    bound_real = "MEM" if mem_real >= cmp_real else "CMP"
    bound_raw = "MEM" if mem_raw >= cmp_raw else "CMP"

    alt_real = None
    if alt_bytes_moved is not None:
        alt_real = max(
            alt_bytes_moved / (hw.bw_real_gbps * 1e3),
            cmp_real,
        )

    return OpRoofline(
        bytes_moved=float(bytes_moved),
        flops=float(flops),
        roof_real_us=float(roof_real),
        roof_raw_us=float(roof_raw),
        bound_real=bound_real,
        bound_raw=bound_raw,
        formula=formula,
        alt_roof_real_us=alt_real,
        alt_note=alt_note,
    )


def roof_gemm(
    m: int,
    n: int,
    k: int,
    hw: HardwareCeiling,
    *,
    elem_bytes: int = 2,
    fused_gate_up_act: bool = False,
) -> OpRoofline:
    """Analytical Roofline for C[M, N] = A[M, K] @ B[N, K]^T."""
    out_n = n // 2 if fused_gate_up_act else n
    bytes_moved = (m * k + n * k + m * out_n) * elem_bytes
    flops = 2.0 * m * n * k
    tag = "fused_gate_up_act" if fused_gate_up_act else "gemm"
    return roof_from_work(
        bytes_moved,
        flops,
        hw,
        f"{tag}(M={m},N={n},K={k}): B=(MK+NK+M*Nout)*{elem_bytes}, F=2MNK",
    )


def roof_decode_attn(
    seq_lens: list[int],
    hq: int,
    hkv: int,
    d: int,
    hw: HardwareCeiling,
    *,
    window: int = 0,
    k_eq_v_alt: bool = False,
    elem_bytes: int = 2,
) -> OpRoofline:
    """Analytical Roofline for single-query paged decode attention."""
    b = len(seq_lens)
    eff_lens = [min(s, window) if window > 0 else s for s in seq_lens]
    tot_kv_tok = sum(eff_lens)
    q_o_bytes = 2 * b * hq * d * elem_bytes
    kv_bytes_2 = 2 * tot_kv_tok * hkv * d * elem_bytes
    kv_bytes_1 = tot_kv_tok * hkv * d * elem_bytes
    flops = 4.0 * tot_kv_tok * hq * d
    return roof_from_work(
        q_o_bytes + kv_bytes_2,
        flops,
        hw,
        f"decode_attn(B={b},Hq={hq},Hkv={hkv},D={d},tok={tot_kv_tok},w={window})",
        alt_bytes_moved=(q_o_bytes + kv_bytes_1) if k_eq_v_alt else None,
        alt_note="true_k_eq_v_1KV_bound" if k_eq_v_alt else "",
    )


def roof_prefill_attn(
    seq_lens: list[int],
    hq: int,
    hkv: int,
    d: int,
    hw: HardwareCeiling,
    *,
    causal: bool = True,
    window: int = 0,
    elem_bytes: int = 2,
) -> OpRoofline:
    """Analytical Roofline for causal, sliding-window, or bidirectional prefill."""
    tot_tok = sum(seq_lens)
    bytes_moved = (2 * tot_tok * hq * d + 2 * tot_tok * hkv * d) * elem_bytes
    pairs = 0.0
    for s in seq_lens:
        if not causal:
            pairs += float(s) * float(s)
        elif window > 0:
            w = min(s, window)
            pairs += 0.5 * w * (w + 1) + float(s - w) * float(w)
        else:
            pairs += 0.5 * s * (s + 1)
    flops = 4.0 * pairs * hq * d
    kind = "bidir" if not causal else (f"sw{window}" if window > 0 else "causal")
    return roof_from_work(
        bytes_moved,
        flops,
        hw,
        f"prefill_attn({kind},B={len(seq_lens)},Hq={hq},Hkv={hkv},D={d},T={tot_tok})",
    )


def roof_gdn_decode(
    b: int,
    hk: int,
    hv: int,
    d: int,
    hw: HardwareCeiling,
    *,
    state_bytes: int = 2,
    conv_w: int = 4,
    elem_bytes: int = 2,
) -> OpRoofline:
    """Analytical Roofline for fused GDN decode step (conv1d + recurrence + norm)."""
    # Essential state traffic: read+write ssm_state [B, Hv, D, D] + conv_state
    ssm_rw = 2.0 * b * hv * d * d * state_bytes
    conv_dim = 2 * hk * d + hv * d
    conv_rw = 2.0 * b * conv_dim * (conv_w - 1) * elem_bytes
    io_bytes = b * (conv_dim + 2 * hv * d) * elem_bytes
    flops = 4.0 * b * hv * d * d
    return roof_from_work(
        ssm_rw + conv_rw + io_bytes,
        flops,
        hw,
        f"gdn_decode(B={b},Hk={hk},Hv={hv},D={d},state={state_bytes}B)",
    )


def roof_gdn_prefill(
    seq_lens: list[int],
    hk: int,
    hv: int,
    d: int,
    hw: HardwareCeiling,
    *,
    chunk_size: int = 64,
    state_bytes: int = 2,
    elem_bytes: int = 2,
) -> OpRoofline:
    """Analytical Roofline for chunked GDN prefill (WY + recurrence + norm)."""
    tot_t = sum(seq_lens)
    b = len(seq_lens)
    conv_dim = 2 * hk * d + hv * d
    io_bytes = tot_t * (conv_dim + 2 * hv * d) * elem_bytes
    state_io = 2.0 * b * hv * d * d * state_bytes
    # WY KKT/QKT (GVA-shared over Hk) + intra-chunk V + inter-chunk h update
    flops = (
        2.0 * tot_t * hk * chunk_size * d
        + 2.0 * tot_t * hv * chunk_size * d
        + 6.0 * tot_t * hv * d * d
    )
    return roof_from_work(
        io_bytes + state_io,
        flops,
        hw,
        f"gdn_prefill(B={b},T={tot_t},Hk={hk},Hv={hv},D={d},C={chunk_size})",
    )


def roof_mla_decode(
    b: int,
    h: int,
    kv_len: int,
    hw: HardwareCeiling,
    *,
    r: int = 512,
    p: int = 64,
    elem_bytes: int = 2,
) -> OpRoofline:
    """Analytical Roofline for absorbed MLA decode (kv_lora_rank=512, rope=64)."""
    w = r + p
    q_o_bytes = b * h * (w + r) * elem_bytes
    kv_bytes = b * kv_len * w * elem_bytes
    flops = 2.0 * b * kv_len * h * (w + r)
    return roof_from_work(
        q_o_bytes + kv_bytes,
        flops,
        hw,
        f"mla_decode(B={b},H={h},L={kv_len},R={r},P={p})",
    )


def roof_moe(
    m: int,
    e: int,
    topk: int,
    k: int,
    n_inter: int,
    active_experts: int,
    hw: HardwareCeiling,
    *,
    elem_bytes: int = 2,
) -> OpRoofline:
    """Analytical Roofline for fused MoE (W13 [E, 2N, K] + W2 [E, K, N])."""
    w_bytes = active_experts * (3 * n_inter * k) * elem_bytes
    act_bytes = m * (2 * k + topk * n_inter) * elem_bytes
    flops = 6.0 * m * topk * n_inter * k
    return roof_from_work(
        w_bytes + act_bytes,
        flops,
        hw,
        f"moe(M={m},E={e},top{topk},activeE={active_experts},K={k},N={n_inter})",
    )


def roof_streaming(
    bytes_moved: float,
    hw: HardwareCeiling,
    formula: str,
    flops: float = 0.0,
) -> OpRoofline:
    """Analytical Roofline for streaming ops (Norm, RoPE, Sampler)."""
    return roof_from_work(bytes_moved, flops, hw, formula)


def calibrate_hardware_ceiling(device: Any = None) -> HardwareCeiling:
    """Measure live saturated HBM copy bandwidth and FP16->FP32 TC TFLOPS."""
    import torch

    dev = torch.device("cuda" if device is None else device)
    with torch.cuda.device(dev):
        props = torch.cuda.get_device_properties(dev)
        name = props.name
        cc = f"{props.major}.{props.minor}"
        sm_count = props.multi_processor_count
        vram_gib = props.total_memory / (1024.0**3)
        l2_bytes = getattr(props, "L2_cache_size", 6 * 1024 * 1024)
        bw_raw, tc_raw = _lookup_nameplate(name)

        # 0) Stabilize GPU boost clocks (~300 ms spin before measuring anything).
        m = n = k = 4096
        a = torch.randn(m, k, dtype=torch.float16, device=dev)
        b = torch.randn(k, n, dtype=torch.float16, device=dev)
        for _ in range(30):
            _ = torch.matmul(a, b)
        torch.cuda.synchronize(dev)

        # 1) Cold-L2 read-dominated HBM bandwidth (256 MiB FP16 streaming read via
        #    amax reduction + read-write copy; takes max to reflect read roof).
        n_elems = 128 * 1024 * 1024  # 256 MiB in fp16
        src = torch.ones(n_elems, dtype=torch.float16, device=dev)
        for _ in range(10):
            _ = src.amax()
        torch.cuda.synchronize(dev)

        bw_samples: list[float] = []
        for _ in range(9):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(10):
                _ = src.amax()
            e_ev.record()
            torch.cuda.synchronize(dev)
            sec = s_ev.elapsed_time(e_ev) / 1e3 / 10.0
            bw_samples.append((n_elems * 2.0) / sec / 1e9)
        bw_real = statistics.median(bw_samples)

        dst = torch.empty(n_elems // 2, dtype=torch.float16, device=dev)
        src_half = src[: n_elems // 2]
        for _ in range(10):
            dst.copy_(src_half)
        torch.cuda.synchronize(dev)
        copy_samples: list[float] = []
        for _ in range(7):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(10):
                dst.copy_(src_half)
            e_ev.record()
            torch.cuda.synchronize(dev)
            sec = s_ev.elapsed_time(e_ev) / 1e3 / 10.0
            copy_samples.append((2.0 * (n_elems // 2) * 2.0) / sec / 1e9)
        bw_real = max(bw_real, statistics.median(copy_samples))
        del src, dst, src_half

        # 2) Saturated 300W-TDP FP16->FP32 Tensor Core GEMM (4096x4096x4096).
        for _ in range(15):
            _ = torch.matmul(a, b)
        torch.cuda.synchronize(dev)

        tc_samples: list[float] = []
        for _ in range(9):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(10):
                _ = torch.matmul(a, b)
            e_ev.record()
            torch.cuda.synchronize(dev)
            sec = s_ev.elapsed_time(e_ev) / 1e3 / 10.0
            tc_samples.append((2.0 * m * n * k) / sec / 1e12)
        tc_real = statistics.median(tc_samples)
        del a, b
        torch.cuda.empty_cache()

    return HardwareCeiling(
        device_name=name,
        compute_capability=cc,
        sm_count=sm_count,
        vram_gib=round(vram_gib, 2),
        l2_bytes=l2_bytes,
        bw_real_gbps=round(bw_real, 1),
        bw_raw_gbps=bw_raw,
        tc_real_tflops=round(tc_real, 1),
        tc_raw_tflops=tc_raw,
    )


def _load_text_config(model_path: Path) -> dict[str, Any]:
    cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        merged = dict(cfg)
        merged.update(cfg["text_config"])
        return merged
    return cfg


def _exact_text_weight_bytes(model_path: Path, cfg: dict[str, Any]) -> int:
    """Count active text-backbone FP16 parameter bytes from safetensors."""
    idx_file = model_path / "model.safetensors.index.json"
    if idx_file.is_file():
        meta = json.loads(idx_file.read_text(encoding="utf-8"))
        # Read only tensor headers via safetensors metadata without loading weights.
        shard_files = sorted({model_path / s for s in meta["weight_map"].values()})
    else:
        shard_files = sorted(model_path.glob("*.safetensors"))

    if not shard_files:
        return 0

    skip_prefixes = ("vision", "visual", "audio", "multi_modal_projector", "mtp.")
    total_elems = 0
    has_lm_head = False
    for sf in shard_files:
        with sf.open("rb") as f:
            hdr_len = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            low = name.lower()
            if any(p in low for p in skip_prefixes):
                continue
            if "embed_tokens" in low or "wte" in low:
                # Embedding lookup only reads active token rows, not full vocab.
                continue
            if "lm_head" in low or "ff_out" in low:
                has_lm_head = True
            shape = info.get("shape", [])
            if shape:
                total_elems += math.prod(shape)

    # Tied lm_head still reads [vocab, hidden] once per token step if not stored separately.
    if cfg.get("tie_word_embeddings", False) and not has_lm_head:
        vocab = int(cfg.get("vocab_size", 0))
        hidden = int(cfg.get("hidden_size", 0))
        if vocab and hidden:
            total_elems += vocab * hidden

    return total_elems * 2  # FP16 active bytes


@dataclass(frozen=True)
class ModelRoofline:
    """Analytical whole-model step Roofline breakdown."""

    model_name: str
    model_type: str
    phase: str
    weight_bytes: float
    kv_ssm_bytes: float
    total_bytes: float
    total_flops: float
    roof_real_ms: float
    roof_raw_ms: float
    bound_real: str
    alt_roof_real_ms: float | None = None
    alt_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_model_roofline(
    model_path: str | Path,
    *,
    phase: str,
    seq_lens: list[int],
    hw: HardwareCeiling,
    query_lens: list[int] | None = None,
    ssm_state_bytes: int = 2,
    dlm_masked_tokens: int | None = None,
) -> ModelRoofline:
    """Compute exact mathematical Roofline for a model step from config.json.

    Args:
        model_path: Directory containing Hugging Face config.json + safetensors.
        phase: One of "decode", "prefill", or "dlm_step".
        seq_lens: Per-request context lengths (including query tokens).
        hw: Calibrated HardwareCeiling.
        query_lens: Per-request query lengths (defaults to 1 for decode,
            seq_lens for prefill/dlm_step).
        ssm_state_bytes: Bytes per element of GDN ssm_state (2 for FP16, 4 FP32).
        dlm_masked_tokens: Active masked tokens scored by lm_head in a DLM step.

    Returns:
        ModelRoofline with real and nameplate lower bounds in milliseconds.
    """
    mp = Path(model_path)
    cfg = _load_text_config(mp)
    mtype = str(cfg.get("model_type", "unknown"))
    n_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layers") or 0)
    hidden = int(cfg.get("hidden_size") or cfg.get("d_model") or 0)
    hq = int(cfg.get("num_attention_heads") or cfg.get("n_heads") or 0)
    hkv = int(cfg.get("num_key_value_heads") or cfg.get("n_kv_heads") or hq)
    head_dim = int(cfg.get("head_dim") or (hidden // max(hq, 1)))
    inter = int(cfg.get("intermediate_size") or cfg.get("mlp_hidden_size") or 0)
    vocab = int(cfg.get("vocab_size") or cfg.get("embedding_size") or 0)

    if query_lens is None:
        query_lens = [1] * len(seq_lens) if phase == "decode" else list(seq_lens)
    tot_q = sum(query_lens)
    b = len(seq_lens)

    # Identify layer types for hybrid architectures (Qwen3.5, Gemma-4).
    layer_types: list[str] = cfg.get("layer_types") or []
    if not layer_types:
        full_interval = cfg.get("full_attention_interval")
        if full_interval and "qwen3_5" in mtype:
            layer_types = [
                "full_attention" if (i + 1) % int(full_interval) == 0 else "linear_attention"
                for i in range(n_layers)
            ]
        else:
            layer_types = ["full_attention"] * n_layers

    weight_bytes = float(_exact_text_weight_bytes(mp, cfg))
    if weight_bytes == 0.0:
        # Fallback analytical weight estimate if safetensors absent (unit tests).
        n_full = sum(1 for t in layer_types if t != "linear_attention")
        per_attn = hidden * (hq * head_dim + 2 * hkv * head_dim) + hq * head_dim * hidden
        per_mlp = 3 * hidden * inter
        weight_bytes = float((n_full * per_attn + n_layers * per_mlp + vocab * hidden) * 2)

    # Linear GEMM FLOPs: 2 * tot_q * (active linear params excluding lm_head)
    # + 2 * lm_tokens * vocab * hidden.
    lm_tokens = (
        dlm_masked_tokens
        if (phase == "dlm_step" and dlm_masked_tokens is not None)
        else (b if phase == "prefill" else tot_q)
    )
    lm_weight_bytes = float(vocab * hidden * 2)
    backbone_weight_bytes = max(0.0, weight_bytes - lm_weight_bytes)
    linear_flops = (
        2.0 * tot_q * (backbone_weight_bytes / 2.0)
        + 2.0 * lm_tokens * (lm_weight_bytes / 2.0)
    )

    kv_ssm_bytes = 0.0
    kv_ssm_bytes_alt = 0.0
    has_alt = False
    attn_flops = 0.0

    sw = int(cfg.get("sliding_window") or 0)
    global_head_dim = int(cfg.get("global_head_dim") or head_dim)
    global_hkv = int(cfg.get("num_global_key_value_heads") or hkv)
    k_eq_v = bool(cfg.get("attention_k_eq_v", False))
    n_kv_shared = int(cfg.get("num_kv_shared_layers") or 0)
    n_unique_layers = max(1, n_layers - n_kv_shared)

    gdn_hk = int(cfg.get("linear_num_key_heads") or 16)
    gdn_hv = int(cfg.get("linear_num_value_heads") or 32)
    gdn_d = int(cfg.get("linear_key_head_dim") or 128)

    for idx, lt in enumerate(layer_types):
        if lt == "linear_attention":
            if phase == "decode":
                r = roof_gdn_decode(
                    b, gdn_hk, gdn_hv, gdn_d, hw, state_bytes=ssm_state_bytes
                )
            else:
                r = roof_gdn_prefill(
                    seq_lens, gdn_hk, gdn_hv, gdn_d, hw, state_bytes=ssm_state_bytes
                )
            kv_ssm_bytes += r.bytes_moved
            kv_ssm_bytes_alt += r.bytes_moved
            attn_flops += r.flops
            continue

        is_sw = lt == "sliding_attention"
        d_l = head_dim if is_sw else global_head_dim
        hkv_l = hkv if is_sw else global_hkv
        w_l = sw if is_sw else 0
        shared_kv = idx >= n_unique_layers

        if phase == "decode":
            r = roof_decode_attn(
                seq_lens,
                hq,
                hkv_l,
                d_l,
                hw,
                window=w_l,
                k_eq_v_alt=(k_eq_v and not is_sw),
            )
            layer_kv = r.bytes_moved
            kv_ssm_bytes += layer_kv
            if shared_kv:
                has_alt = True
                kv_ssm_bytes_alt += 2 * b * hq * d_l * 2
            elif k_eq_v and not is_sw:
                has_alt = True
                eff_tok = sum(min(s, w_l) if w_l > 0 else s for s in seq_lens)
                kv_ssm_bytes_alt += 2 * b * hq * d_l * 2 + eff_tok * hkv_l * d_l * 2
            else:
                kv_ssm_bytes_alt += layer_kv
            attn_flops += r.flops
        else:
            causal = phase != "dlm_step"
            r = roof_prefill_attn(
                seq_lens, hq, hkv_l, d_l, hw, causal=causal, window=w_l
            )
            kv_ssm_bytes += r.bytes_moved
            kv_ssm_bytes_alt += r.bytes_moved
            attn_flops += r.flops

    total_bytes = weight_bytes + kv_ssm_bytes
    total_flops = linear_flops + attn_flops
    mem_real_ms = total_bytes / (hw.bw_real_gbps * 1e6)
    cmp_real_ms = total_flops / (hw.tc_real_tflops * 1e9)
    mem_raw_ms = total_bytes / (hw.bw_raw_gbps * 1e6)
    cmp_raw_ms = total_flops / (hw.tc_raw_tflops * 1e9)

    alt_ms = None
    alt_note = ""
    if has_alt:
        alt_total = weight_bytes + kv_ssm_bytes_alt
        alt_ms = max(alt_total / (hw.bw_real_gbps * 1e6), cmp_real_ms)
        alt_note = "k_eq_v_1KV + kv_sharing_dedup lower bound"

    return ModelRoofline(
        model_name=mp.name,
        model_type=mtype,
        phase=phase,
        weight_bytes=weight_bytes,
        kv_ssm_bytes=kv_ssm_bytes,
        total_bytes=total_bytes,
        total_flops=total_flops,
        roof_real_ms=max(mem_real_ms, cmp_real_ms),
        roof_raw_ms=max(mem_raw_ms, cmp_raw_ms),
        bound_real="MEM" if mem_real_ms >= cmp_real_ms else "CMP",
        alt_roof_real_ms=alt_ms,
        alt_note=alt_note,
    )
