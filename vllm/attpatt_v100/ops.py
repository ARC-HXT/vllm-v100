# SPDX-License-Identifier: Apache-2.0
"""Unified Layer-1 Zero-Table Dispatcher for hand-written V100 (sm_70) CUDA decode kernels.

Loads precompiled `vllm._attpatt_v100_ops_C` (built into the V100 wheel via
cmake/external_projects/attpatt_v100_ops.cmake) or an explicit standalone `.so` via
`ATTPATT_V100_OPS_SO=/path/to/libattpatt_v100_ops.so`.

Provides three strict-FP32-accumulated, bitwise-deterministic FP16 decode op families with
ZERO offline tuning tables and pre-allocated CUDA-graph-safe per-device scratch:
  1. MoE Decode (`moe_decode`): double-warp M=1..4 fused 2-kernel, zero-sync FMA M=5..32,
     and Volta WMMA fused MoE M=33..128 (1.04x-2.21x vs stock Triton across all tested models).
  2. Skinny-GEMM (`skinny_gemm`): zero-SMEM FMA M=1 (94-101% HBM), SMEM FMA M=2..4, and
     Volta WMMA M=5..128 (up to 1.61x vs stock cuBLAS F.linear at M=64, arbitrary shapes).
  3. Page-Aware Split-KV Decode Attention (`decode_attention`): precomputed per-chunk page
     mapping (arbitrary PAGE=16/528, zero div/mod in inner loops) + 8-warp D-tiled parallel
     combine (1.02x-1.41x vs Triton for G <= 4, up to 98.3% HBM); auto-routes G >= 5 or
     D in {64, 80, 96} to `decode_attention_triton`.
"""
import ctypes
import os
import sys

import torch

SUPPORTED_HEAD_DIMS = (64, 80, 96, 128, 256, 512)
CUDA_AOT_HEAD_DIMS = (128, 256, 512)
SUPPORTED_GROUPS = tuple(range(1, 17))
CUDA_AOT_AUTO_GROUPS = (1, 2, 3, 4)
CUDA_AOT_MAX_GROUPS = tuple(range(1, 9))
SOFTCAP = True

MOE_MAX_M = 128
MOE_MAX_E = 512
GEMM_MAX_M = 128

_loaded: bool | None = None
_logged: set[str] = set()
_retired: list[torch.Tensor] = []

# Per-device CUDA-graph-safe scratch buffers (allocated lazily outside capture)
_moe_scratch_i32: dict[int, torch.Tensor] = {}
_gemm_ws_f32: dict[int, torch.Tensor] = {}
_attn_scratch_f32: dict[int, torch.Tensor] = {}
_attn_locked: set[int] = set()


def _log(msg: str) -> None:
    if msg not in _logged:
        _logged.add(msg)
        print(f"[attpatt V100 ops] {msg}", file=sys.stderr, flush=True)


def available() -> bool:
    """Try loading precompiled V100 ops extension (or ATTPATT_V100_OPS_SO); idempotent."""
    global _loaded
    if _loaded is not None:
        return _loaded
    override = os.environ.get("ATTPATT_V100_OPS_SO")
    if override:
        try:
            torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
            for lib in ("libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so"):
                p = os.path.join(torch_lib, lib)
                if os.path.exists(p):
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
            torch.ops.load_library(override)
            _loaded = hasattr(torch.ops, "_attpatt_v100_ops")
            if _loaded:
                _log(f"loaded standalone ops from {override}")
            return _loaded
        except Exception as e:  # noqa: BLE001
            _log(f"failed to load ATTPATT_V100_OPS_SO={override}: {e}")
            _loaded = False
            return False
    try:
        import vllm._attpatt_v100_ops_C  # noqa: F401
        _loaded = hasattr(torch.ops, "_attpatt_v100_ops")
    except Exception:  # noqa: BLE001
        _loaded = False
    return _loaded


def is_sm70(device=None) -> bool:
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    try:
        major, _ = torch.cuda.get_device_capability(dev)
        return major == 7
    except Exception:  # noqa: BLE001
        return False


def moe_enabled() -> bool:
    """Enabled by default on sm70 when ops extension is loaded; set ATTPATT_V100_MOE=0 to disable."""
    val = os.environ.get("ATTPATT_V100_MOE")
    if val == "0":
        return False
    if val == "1":
        return available()
    return available() and is_sm70()


def skinny_gemm_enabled() -> bool:
    """Layer-1 zero-table CUDA skinny-GEMM enabled when ATTPATT_V100_SKINNY_GEMM=1 or ATTPATT_V100_GEMM=1."""
    if os.environ.get("ATTPATT_V100_SKINNY_GEMM") == "0":
        return False
    if os.environ.get("ATTPATT_V100_SKINNY_GEMM") == "1" or os.environ.get("ATTPATT_V100_GEMM") == "1":
        return available()
    return False


# ---------------------------------------------------------------------------
# Pure-Python eligibility & routing predicates (CPU unit-tested without CUDA)
# ---------------------------------------------------------------------------

def moe_eligible(
    *,
    M: int,
    E: int,
    N_inter: int,
    K: int,
    is_fp16: bool,
    activation: str,
    has_quant: bool,
    has_bias: bool,
    has_expert_map: bool,
    apply_router_weight_on_input: bool,
    has_lora: bool = False,
    has_post_hook: bool = False,
) -> bool:
    return (
        1 <= M <= MOE_MAX_M
        and 1 <= E <= MOE_MAX_E
        and N_inter > 0
        and K > 0
        and (N_inter % 8 == 0)
        and (K % 8 == 0)
        and is_fp16
        and activation == "silu"
        and not has_quant
        and not has_bias
        and not has_expert_map
        and not apply_router_weight_on_input
        and not has_lora
        and not has_post_hook
    )


def skinny_gemm_eligible(
    *,
    M: int,
    N: int,
    K: int,
    is_fp16: bool,
    is_contiguous: bool = True,
) -> bool:
    return (
        1 <= M <= GEMM_MAX_M
        and N > 0
        and K > 0
        and (K % 8 == 0)
        and is_fp16
        and is_contiguous
    )


def decode_attn_route(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    split_impl: str = "auto",
) -> str:
    """Returns 'cuda_aot' or 'triton' for split-KV decode attention.
    Measured V100 crossover: hand-written CUDA AOT beats Triton on G <= 4 for D in {128, 256, 512}
    (up to 1.41x faster, 98.3% HBM); Triton's Volta HMMA path wins on G >= 5 or D < 128."""
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return "triton"
    g = num_q_heads // num_kv_heads
    if split_impl == "cuda_aot":
        if head_dim in CUDA_AOT_HEAD_DIMS and g in CUDA_AOT_MAX_GROUPS:
            return "cuda_aot"
        return "triton"
    if split_impl == "auto":
        if head_dim in CUDA_AOT_HEAD_DIMS and g in CUDA_AOT_AUTO_GROUPS:
            return "cuda_aot"
        return "triton"
    return "triton"


def decode_attn_scratch_floats(max_rows: int, num_q_heads: int, head_dim: int, num_kv_heads: int) -> int:
    # Matches v100_decode_attn.cu: target=1280 when B*hkv > 32 (wave-balanced 4 waves), else 512 worst-case
    hkv = max(1, num_kv_heads)
    target = 1280 if (max_rows * hkv > 32) else 512
    max_items = (target + hkv - 1) // hkv + max_rows
    return max_items * num_q_heads * (head_dim + 2) + 2 * max_rows + 16


# ---------------------------------------------------------------------------
# Runtime dispatchers with CUDA-graph-safe pre-allocated scratch
# ---------------------------------------------------------------------------

def _dev_idx(device) -> int:
    d = torch.device(device)
    return d.index if d.index is not None else torch.cuda.current_device()


def _get_moe_scratch(device, need_i32: int) -> torch.Tensor:
    i = _dev_idx(device)
    buf = _moe_scratch_i32.get(i)
    if buf is None or buf.numel() < need_i32:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attpatt V100 MoE scratch must be sized before CUDA graph capture")
        if buf is not None:
            _retired.append(buf)
        # Pre-size generously (covers up to E=512, M=128, topk=16 -> ~12 KiB)
        cap = max(need_i32, 2 * MOE_MAX_E + 2 + MOE_MAX_M * 16)
        buf = torch.empty(cap, dtype=torch.int32, device=torch.device("cuda", i))
        _moe_scratch_i32[i] = buf
    return buf


def moe_decode(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor | None = None,
    inter: torch.Tensor | None = None,
    cache3: torch.Tensor | None = None,
) -> torch.Tensor:
    M, K = x.shape
    E = w1.shape[0]
    N_inter = w2.shape[2]
    topk = topk_ids.shape[1]

    if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
        topk_weights = topk_weights.to(torch.float32).contiguous()
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        topk_ids = topk_ids.to(torch.int32).contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    if not w1.is_contiguous():
        w1 = w1.contiguous()
    if not w2.is_contiguous():
        w2 = w2.contiguous()

    if out is None:
        out = torch.empty((M, K), dtype=torch.float16, device=x.device)
    if inter is None or inter.numel() < M * topk * N_inter or inter.dtype != torch.float16:
        inter = torch.empty((M * topk, N_inter), dtype=torch.float16, device=x.device)
    else:
        inter = inter.view(-1)[: M * topk * N_inter].view(M * topk, N_inter)
    if cache3 is None or cache3.numel() < M * topk * K or cache3.dtype != torch.float16:
        cache3 = torch.empty((M * topk, K), dtype=torch.float16, device=x.device)
    else:
        cache3 = cache3.view(-1)[: M * topk * K].view(M * topk, K)

    need_i32 = 2 * E + 2 + M * topk
    scratch = _get_moe_scratch(x.device, need_i32)
    return torch.ops._attpatt_v100_ops.moe_decode_fp16(
        x, w1, w2, topk_weights, topk_ids, inter, cache3, scratch, out
    )


def reserve_gemm_workspace(device, min_floats: int = 8 * 1024 * 1024) -> torch.Tensor:
    """Reserve per-device FP32 split-K workspace for skinny_gemm (default 32 MB = 8M floats)."""
    i = _dev_idx(device)
    buf = _gemm_ws_f32.get(i)
    if buf is None or buf.numel() < min_floats:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attpatt V100 skinny_gemm workspace must be reserved before CUDA graph capture")
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty(min_floats, dtype=torch.float32, device=torch.device("cuda", i))
        _gemm_ws_f32[i] = buf
    return buf


def skinny_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Layer-1 zero-table CUDA skinny-GEMM for 1 <= M <= 128, FP16 contiguous, K % 8 == 0."""
    N, K = weight.shape
    M = x.numel() // K
    x2 = x.view(M, K)
    if out is None:
        y = torch.empty((*x.shape[:-1], N), dtype=x.dtype, device=x.device)
    else:
        y = out
    # Max split-K is 8 (for M<=4) or 4 (for M=5..128)
    max_sk = 8 if M <= 4 else 4
    need = max_sk * M * N
    ws = _gemm_ws_f32.get(_dev_idx(x.device))
    if ws is None or ws.numel() < need:
        if torch.cuda.is_current_stream_capturing():
            return torch.nn.functional.linear(x, weight, bias)
        ws = reserve_gemm_workspace(x.device, max(need, 8 * 1024 * 1024))
    torch.ops._attpatt_v100_ops.skinny_gemm_fp16(x2, weight, bias, ws, y.view(M, N))
    return y


# ---------------------------------------------------------------------------
# Drop-in Split-KV Decode Attention module facade (auto: CUDA AOT G<=4 + Triton G>=5)
# ---------------------------------------------------------------------------

def _load(head_dim: int = 128) -> None:
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"attpatt V100 decode supports head dims {SUPPORTED_HEAD_DIMS}")
    available()


def reserve(device, max_rows, num_q_heads, max_tokens=None, page=None, exact=False, head_dim=128, num_kv_heads=None):
    """Reserve scratch for both CUDA AOT (G<=4) and Triton fallback (G>=5) before CUDA graph capture."""
    hkv = num_kv_heads or max(1, num_q_heads // 4)
    split_impl = os.environ.get("ATTPATT_V100_SPLIT_IMPL", "auto")
    route = decode_attn_route(num_q_heads=num_q_heads, num_kv_heads=hkv, head_dim=head_dim, split_impl=split_impl)
    if route == "cuda_aot" and available():
        i = _dev_idx(device)
        need = decode_attn_scratch_floats(max_rows, num_q_heads, head_dim, hkv)
        buf = _attn_scratch_f32.get(i)
        if buf is None or (buf.numel() < need) or (exact and buf.numel() != need):
            if i in _attn_locked:
                raise RuntimeError("attpatt V100 CUDA decode scratch is captured by a CUDA graph and cannot be reallocated")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("attpatt V100 CUDA decode scratch: call reserve() before CUDA graph capture")
            if buf is not None:
                _retired.append(buf)
            _attn_scratch_f32[i] = buf = torch.empty(need, dtype=torch.float32, device=torch.device("cuda", i))
            _log(f"reserved CUDA decode scratch {need * 4 / 1e6:.1f} MB on cuda:{i} "
                 f"(up to {max_rows} rows x {num_q_heads} q heads x D={head_dim})")
        return buf
    from vllm.attpatt_v100 import decode_attention_triton as dtri
    return dtri.reserve(device, max_rows, num_q_heads, max_tokens=max_tokens, page=page, exact=exact,
                        head_dim=head_dim, num_kv_heads=num_kv_heads)


def decode_attention(q, k_cache, v_cache, out, block_table, seq_lens, scale, window=0, softcap=0.0):
    B, nq, D = q.shape
    hkv = k_cache.shape[2]
    split_impl = os.environ.get("ATTPATT_V100_SPLIT_IMPL", "auto")
    route = decode_attn_route(num_q_heads=nq, num_kv_heads=hkv, head_dim=D, split_impl=split_impl)
    if route == "cuda_aot" and available():
        i = _dev_idx(q.device)
        need = decode_attn_scratch_floats(B, nq, D, hkv)
        buf = _attn_scratch_f32.get(i)
        if buf is None or buf.numel() < need:
            buf = reserve(q.device, max(B, 64), nq, head_dim=D, num_kv_heads=hkv)
        if torch.cuda.is_current_stream_capturing():
            _attn_locked.add(i)
        torch.ops._attpatt_v100_ops.decode_attn_fp16(
            q, k_cache, v_cache, out, block_table, seq_lens, buf, float(scale), int(window), float(softcap)
        )
        return out
    from vllm.attpatt_v100 import decode_attention_triton as dtri
    return dtri.decode_attention(q, k_cache, v_cache, out, block_table, seq_lens, scale,
                                 window=window, softcap=softcap)


def _reset_for_tests() -> None:
    _moe_scratch_i32.clear()
    _gemm_ws_f32.clear()
    _attn_scratch_f32.clear()
    _attn_locked.clear()
    _retired.clear()
