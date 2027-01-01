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

MOE_MAX_M = 32768
MOE_MAX_E = 512
MOE_BF16_ACTIVATIONS = frozenset({"silu", "gelu_tanh", "gelu_pytorch_tanh"})
GEMM_MAX_M = 128

_loaded: bool | None = None
_logged: set[str] = set()
_retired: list[torch.Tensor] = []

# Per-(device, stream) CUDA-graph-safe scratch buffers (allocated lazily outside capture)
_moe_scratch_i32: dict[tuple[int, int], torch.Tensor] = {}
_gemm_ws_f32: dict[tuple[int, int], torch.Tensor] = {}
_attn_scratch_f32: dict[tuple[int, int], torch.Tensor] = {}
_sample_scratch_i32: dict[tuple[int, int], torch.Tensor] = {}
_gdn_ws_f16: dict[tuple[int, int], torch.Tensor] = {}
_gdn_ws_f32: dict[tuple[int, int], torch.Tensor] = {}
_gdn_dec_ws_f32: dict[tuple[int, int], torch.Tensor] = {}
_gdn_dec_done_i32: dict[tuple[int, int], torch.Tensor] = {}
_mla_ws_f32: dict[tuple[int, int], torch.Tensor] = {}
_dlm_lm_hidden_f16: dict[tuple[int, int], torch.Tensor] = {}
_dlm_lm_src_i64: dict[tuple[int, int], torch.Tensor] = {}
_dlm_lm_flat_i64: dict[tuple[int, int], torch.Tensor] = {}
_dlm_lm_logits_f32: dict[tuple[int, int], torch.Tensor] = {}
_dlm_lm_cnt_i32: dict[tuple[int, int], torch.Tensor] = {}
_attn_locked: set[tuple[int, int]] = set()


class _Bf16ScratchManager:
    """Consolidated per-(device, stream) BF16 pack & MoE scratch manager."""

    def __init__(self) -> None:
        self._pack_ws: dict[tuple[int, int], torch.Tensor] = {}
        self._moe_stores: dict[str, dict[tuple[int, int], torch.Tensor]] = {
            "scratch_i32": {},
            "x16_ws": {},
            "ex_ws": {},
            "ei_ws": {},
        }
        self._moe_tuples: dict[
            tuple[int, int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def get_pack_ws(self, device, min_elems: int = 1) -> torch.Tensor:
        ensure_prewarmed(device)
        key, buf = _lookup_stream_buf(self._pack_ws, device, min_elems)
        if buf is None or buf.numel() < min_elems:
            buf = torch.zeros(
                max(min_elems, 1), dtype=torch.int32, device=torch.device("cuda", key[0])
            )
            self._pack_ws[key] = buf
        return buf

    def _ensure_moe_buf(
        self, name: str, device, need: int, dtype: torch.dtype, min_cap: int = 1
    ) -> torch.Tensor:
        store = self._moe_stores[name]
        key, buf = _lookup_stream_buf(store, device, need)
        i = key[0]
        if buf is None or buf.numel() < need:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"attpatt V100 MoE BF16 {name} must be reserved before "
                    "CUDA graph capture"
                )
            if buf is not None:
                _retired.append(buf)
            cap = max(need, min_cap)
            buf = torch.empty(cap, dtype=dtype, device=torch.device("cuda", i))
            store[key] = buf
        return buf

    def reserve_moe(
        self,
        device,
        max_m: int = 512,
        k: int = 2048,
        topk: int = 8,
        e_local: int = MOE_MAX_E,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m, kv = max(1, int(max_m)), max(8, int(k))
        tk, e = max(1, int(topk)), max(1, min(int(e_local), MOE_MAX_E))
        total_pairs = m * tk
        need_i32 = 3 * e + 8 + total_pairs + 3 * (total_pairs // 32 + 2 * e + 4)
        default_i32 = (
            3 * MOE_MAX_E + 8 + 4096 * 8 + 3 * (4096 * 8 // 32 + 2 * MOE_MAX_E + 4)
        )
        tup = (
            self._ensure_moe_buf(
                "scratch_i32", device, need_i32, torch.int32, default_i32
            ),
            self._ensure_moe_buf("x16_ws", device, m * kv, torch.float16, 512 * kv),
            self._ensure_moe_buf("ex_ws", device, m, torch.int16, 512),
            self._ensure_moe_buf("ei_ws", device, total_pairs, torch.int16, 512 * tk),
        )
        prewarm_attn_carveouts(device)
        if not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            self._moe_tuples[_stream_key(device)] = tup
        return tup

    def get_moe(
        self, device, m: int, k: int, topk: int, e_local: int, regime1: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tup = self._moe_tuples.get(_stream_key(device))
        if tup is not None:
            if regime1:
                return tup
            scratch, x16, ex, ei = tup
            total_pairs = m * topk
            need_i32 = (
                3 * e_local
                + 8
                + total_pairs
                + 3 * (total_pairs // 32 + 2 * e_local + 4)
            )
            if (
                scratch.numel() >= need_i32
                and x16.numel() >= m * k
                and ex.numel() >= m
                and ei.numel() >= total_pairs
            ):
                return tup
        return self.reserve_moe(device, max_m=m, k=k, topk=topk, e_local=e_local)

    def clear_caches(self) -> None:
        self._pack_ws.clear()
        for store in self._moe_stores.values():
            store.clear()
        self._moe_tuples.clear()


_bf16_scratch = _Bf16ScratchManager()


def get_bf16_pack_ws(device, min_elems: int = 1) -> torch.Tensor:
    return _bf16_scratch.get_pack_ws(device, min_elems)


def get_skinny_gemm_workspace(device, m: int, n: int, k: int) -> torch.Tensor | None:
    """Return a ready per-(device, stream) FP32 workspace for skinny_gemm."""
    _, ws = _lookup_stream_buf(_gemm_ws_f32, device, 2_621_952)
    if ws is not None and ws.numel() >= 2_621_952:
        return ws
    need = skinny_gemm_workspace_floats(m, n, k)
    _, ws = _lookup_stream_buf(_gemm_ws_f32, device, need)
    if ws is not None and ws.numel() >= need:
        return ws
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty(1, dtype=torch.float32, device=device) if need == 0 else None
        )
    return reserve_gemm_workspace(device, max(need, 8 * 1024 * 1024))


def clear_caches() -> None:
    """Clear per-stream scratch caches and C++ BF16 FP32 scratch (outside capture)."""
    global _c_moe_decode_bf16_packed
    _bf16_scratch.clear_caches()
    for store in (
        _moe_scratch_i32,
        _gemm_ws_f32,
        _attn_scratch_f32,
        _sample_scratch_i32,
        _gdn_ws_f16,
        _gdn_ws_f32,
        _gdn_dec_ws_f32,
        _gdn_dec_done_i32,
        _mla_ws_f32,
        _dlm_lm_hidden_f16,
        _dlm_lm_src_i64,
        _dlm_lm_flat_i64,
        _dlm_lm_logits_f32,
        _dlm_lm_cnt_i32,
    ):
        store.clear()
    _attn_locked.clear()
    _capture_fallback_owner.clear()
    _retired.clear()
    _c_moe_decode_bf16_packed = None
    if _loaded:
        fn = getattr(torch.ops._attpatt_v100_ops, "clear_bf16_f32_scratch", None)
        if fn is not None:
            fn()


def is_16b_aligned(t: torch.Tensor) -> bool:
    """Dynamo-safe 16-byte pointer alignment guard for vectorized SM70 ops.

    Under torch.compile, CUDA allocator outputs and model row slices are
    16-byte aligned and C++ TORCH_CHECK remains the runtime safety guard;
    avoiding data_ptr()/storage_offset() prevents Dynamo graph breaks.
    """
    if torch.compiler.is_compiling():
        return True
    return (t.data_ptr() & 15) == 0


def _stream_key(device) -> tuple[int, int]:
    i = _dev_idx(device)
    if torch.cuda.is_available():
        return (i, int(torch.cuda.current_stream(i).cuda_stream))
    return (i, 0)


_capture_fallback_owner: dict[tuple[int, int], tuple[torch.cuda.Stream, int]] = {}


def _lookup_stream_buf(
    store: dict[tuple[int, int], torch.Tensor], device, need: int
) -> tuple[tuple[int, int], torch.Tensor | None]:
    key = _stream_key(device)
    buf = store.get(key)
    if buf is not None and buf.numel() >= need:
        return key, buf
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        # Reuse pre-reserved default-stream buffer for sequential captures
        # (e.g. profile_cudagraph_memory -> capture_model -> encoder/MTP),
        # while rejecting true concurrent multi-stream capture aliasing.
        owner_key = (id(store), key[0])
        owner_entry = _capture_fallback_owner.get(owner_key)
        can_take = owner_entry is None or owner_entry[1] == key[1]
        if not can_take:
            try:
                with torch.cuda.stream(owner_entry[0]):
                    owner_still_capturing = torch.cuda.is_current_stream_capturing()
            except Exception:  # noqa: BLE001
                owner_still_capturing = False
            can_take = not owner_still_capturing
        if can_take:
            fallback = store.get((key[0], 0))
            if fallback is not None and fallback.numel() >= need:
                _capture_fallback_owner[owner_key] = (
                    torch.cuda.current_stream(key[0]),
                    key[1],
                )
                return (key[0], 0), fallback
    return key, buf
_sm70_cache: dict[int, bool] = {}
_has_prefill_gemm: bool | None = None
_has_gdn_prefill_full: bool | None = None
_has_gdn_prefill_full_norm: bool | None = None
_has_qk_rmsnorm_rope_gate: bool | None = None
_has_sigmoid_gate_mul: bool | None = None
_has_bidir_attn_d128: bool | None = None
_has_sw_prefill_bf16: bool | None = None
_has_bidir_attn_d128_bf16: bool | None = None
_has_moe_decode_bf16: bool | None = None
_c_moe_decode_bf16_packed = None
_prewarmed_attn_devs: set[int] = set()
_has_dlm_argmax_conf: bool | None = None
_has_dlm_masked_lm_head: bool | None = None
_has_qkv_rope_inplace: bool | None = None
_has_fused_norm_rope: bool | None = None
_has_fused_mlp: bool | None = None
_ORIG_GET_DEV_CAP = torch.cuda.get_device_capability
_ORIG_CUDA_IS_AVAIL = torch.cuda.is_available
_cuda_avail_cache: bool | None = None


def _log(msg: str) -> None:
    if msg not in _logged:
        _logged.add(msg)
        print(f"[attpatt V100 ops] {msg}", file=sys.stderr, flush=True)


def available() -> bool:
    """Try loading precompiled V100 ops extension (or ATTPATT_V100_OPS_SO); idempotent."""
    global _loaded, _c_moe_decode_bf16_packed, _has_moe_decode_bf16
    if _loaded is not None:
        return _loaded
    _c_moe_decode_bf16_packed = None
    _has_moe_decode_bf16 = None
    override = os.environ.get("ATTPATT_V100_OPS_SO")
    if override:
        try:
            torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
            for lib in ("libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so"):
                p = os.path.join(torch_lib, lib)
                if os.path.exists(p):
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
            try:
                import nvidia.cublas as _nv_cublas

                _cublas_dir = os.path.join(list(_nv_cublas.__path__)[0], "lib")
                for _cb_lib in ("libcublasLt.so.12", "libcublas.so.12"):
                    _cb_so = os.path.join(_cublas_dir, _cb_lib)
                    if os.path.exists(_cb_so):
                        ctypes.CDLL(_cb_so, mode=ctypes.RTLD_GLOBAL)
            except Exception:  # noqa: BLE001
                pass
            torch.ops.load_library(override)
            _loaded = hasattr(torch.ops, "_attpatt_v100_ops")
            if _loaded:
                _log(f"loaded standalone ops from {override}")
        except Exception as e:  # noqa: BLE001
            _log(f"failed to load ATTPATT_V100_OPS_SO={override}: {e}")
            _loaded = False
            return False
        if _loaded and torch.cuda.is_initialized():
            prewarm_attn_carveouts()
        return _loaded
    try:
        try:
            import nvidia.cublas as _nv_cublas

            _cublas_dir = os.path.join(list(_nv_cublas.__path__)[0], "lib")
            for _cb_lib in ("libcublasLt.so.12", "libcublas.so.12"):
                _cb_so = os.path.join(_cublas_dir, _cb_lib)
                if os.path.exists(_cb_so):
                    ctypes.CDLL(_cb_so, mode=ctypes.RTLD_GLOBAL)
        except Exception:  # noqa: BLE001
            pass
        import vllm._attpatt_v100_ops_C  # noqa: F401
        _loaded = hasattr(torch.ops, "_attpatt_v100_ops")
    except Exception as e:  # noqa: BLE001
        print(
            f"[attpatt V100 ops] failed to import vllm._attpatt_v100_ops_C: {e}",
            file=sys.stderr,
            flush=True,
        )
        _loaded = False
    if _loaded and torch.cuda.is_initialized():
        prewarm_attn_carveouts()
    return _loaded


def prewarm_attn_carveouts(device=None) -> None:
    """Pre-configure SM70 attention dynamic SMEM carveouts outside graph capture."""
    if not (available() and torch.cuda.is_available()):
        return
    if not is_sm70(device):
        return
    i = torch.cuda.current_device() if device is None else _dev_idx(device)
    if i in _prewarmed_attn_devs:
        return
    with torch.cuda.device(i):
        if torch.cuda.is_current_stream_capturing():
            return
        fn = getattr(torch.ops._attpatt_v100_ops, "prewarm_attn_carveouts", None)
        if fn is None:
            return
        fn(i)
    _prewarmed_attn_devs.add(i)


def ensure_prewarmed(device=None) -> None:
    """Idempotently prewarm SM70 carveouts and cuBLASLt for `device` outside capture."""
    if torch.compiler.is_compiling():
        return
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return
        idx = device.index if device.index is not None else -1
    elif isinstance(device, int):
        idx = device
    else:
        idx = -1
    if idx >= 0 and idx in _prewarmed_attn_devs:
        return
    prewarm_attn_carveouts(device)


def is_sm70(device=None) -> bool:
    global _cuda_avail_cache
    unpatched = (
        torch.cuda.get_device_capability is _ORIG_GET_DEV_CAP
        and torch.cuda.is_available is _ORIG_CUDA_IS_AVAIL
    )
    if unpatched:
        avail = _cuda_avail_cache
        if avail is None:
            avail = _ORIG_CUDA_IS_AVAIL()
            _cuda_avail_cache = avail
        if not avail:
            return False
        if device is None:
            idx = torch.cuda.current_device()
        elif isinstance(device, torch.device):
            if device.type != "cuda":
                return False
            idx = device.index if device.index is not None else torch.cuda.current_device()
        elif isinstance(device, int):
            idx = device
        else:
            dev = torch.device(device)
            if dev.type != "cuda":
                return False
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
        cached = _sm70_cache.get(idx)
        if cached is not None:
            return cached
        try:
            major, minor = _ORIG_GET_DEV_CAP(idx)
            res = (major, minor) == (7, 0)
        except Exception:  # noqa: BLE001
            res = False
        _sm70_cache[idx] = res
        return res
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    try:
        major, minor = torch.cuda.get_device_capability(dev)
        return (major, minor) == (7, 0)
    except Exception:  # noqa: BLE001
        return False


def moe_enabled() -> bool:
    """Enabled by default on sm70 when ops extension is loaded; set ATTPATT_V100_MOE=0 to disable."""
    val = os.environ.get("ATTPATT_V100_MOE")
    if val is not None and val.strip().lower() in ("0", "false", "no", "off"):
        return False
    return is_sm70() and available()


def moe_bf16_enabled(device=None) -> bool:
    """Return True when SM70 native BF16 fused MoE kernels are enabled."""
    global _has_moe_decode_bf16
    val = os.environ.get("ATTPATT_V100_MOE")
    if val is not None and val.strip().lower() in ("0", "false", "no", "off"):
        return False
    if not (is_sm70(device) and available()):
        return False
    from vllm.attpatt_v100.bf16 import v100_bf16_enabled

    if not v100_bf16_enabled((7, 0)):
        return False
    if _has_moe_decode_bf16 is None:
        _has_moe_decode_bf16 = hasattr(
            torch.ops._attpatt_v100_ops, "moe_decode_bf16_packed"
        )
    return _has_moe_decode_bf16


def skinny_gemm_enabled() -> bool:
    """Layer-1 zero-table CUDA skinny-GEMM enabled on sm70 when ATTPATT_V100_SKINNY_GEMM=1 or ATTPATT_V100_GEMM=1."""
    sg = os.environ.get("ATTPATT_V100_SKINNY_GEMM")
    if sg == "0":
        return False
    if sg == "1" or os.environ.get("ATTPATT_V100_GEMM") == "1":
        return is_sm70() and available()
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
    has_expert_map: bool = False,
    apply_router_weight_on_input: bool = False,
    has_lora: bool = False,
    has_post_hook: bool = False,
    has_clamp: bool = False,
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
        and not apply_router_weight_on_input
        and not has_lora
        and not has_post_hook
        and not has_clamp
    )


def moe_bf16_eligible(
    *,
    M: int,
    E: int,
    N_inter: int,
    K: int,
    is_bf16_input: bool,
    is_packed_weights: bool,
    activation: str,
    has_quant: bool,
    has_bias: bool,
    has_expert_map: bool = False,
    apply_router_weight_on_input: bool = False,
    has_lora: bool = False,
    has_post_hook: bool = False,
    has_clamp: bool = False,
    is_aligned: bool = True,
) -> bool:
    """Pure-Python eligibility predicate for SM70 native BF16 fused MoE."""
    return (
        M >= 1
        and 1 <= E <= MOE_MAX_E
        and N_inter > 0
        and K > 0
        and (N_inter % 8 == 0)
        and (K % 8 == 0)
        and is_bf16_input
        and is_packed_weights
        and activation in MOE_BF16_ACTIVATIONS
        and not has_quant
        and not has_bias
        and not apply_router_weight_on_input
        and not has_lora
        and not has_post_hook
        and not has_clamp
        and is_aligned
    )


def skinny_gemm_eligible(
    *,
    M: int,
    N: int,
    K: int,
    is_fp16: bool,
    is_contiguous: bool = True,
) -> bool:
    # V13 BK=128 Stream-K HMMA.884 beats cuBLAS 1.6x-4.4x down to small matrices
    # (Gemma-4 PLE 256x2560 / 2560x256, o_proj 2560x2048, Qwen3.5 in_proj_ba 64x2560).
    if M >= 5 and (N < 64 or K < 256 or N * K < 131_072):
        return False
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
    is_bf16: bool = False,
) -> str:
    """Returns 'cuda_aot', 'triton', or 'stock_triton' for split-KV decode attention.

    For FP16 (`is_bf16=False`), hand-written CUDA AOT beats Triton on G <= 4 for
    D in {128, 256, 512} AND on D == 512 for G <= 8; Triton's Volta HMMA path
    wins on G >= 5 for D <= 256 or D < 128.
    For BF16 (`is_bf16=True`), CUDA AOT (`decode_attn_bf16`) serves all D in
    {128, 256, 512} and G in 1..8, while unsupported geometries return
    'stock_triton' (avoiding the FP16-only `decode_attention_triton` kernel).
    """
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return "stock_triton" if is_bf16 else "triton"
    g = num_q_heads // num_kv_heads
    if is_bf16:
        if head_dim in CUDA_AOT_HEAD_DIMS and g in CUDA_AOT_MAX_GROUPS:
            return "cuda_aot"
        return "stock_triton"
    if split_impl == "cuda_aot":
        if head_dim in CUDA_AOT_HEAD_DIMS and g in CUDA_AOT_MAX_GROUPS:
            return "cuda_aot"
        return "triton"
    if split_impl == "auto":
        if head_dim == 512 and g in CUDA_AOT_MAX_GROUPS:
            return "cuda_aot"
        if head_dim in CUDA_AOT_HEAD_DIMS and g in CUDA_AOT_AUTO_GROUPS:
            return "cuda_aot"
        return "triton"
    return "triton"


def mla_decode_eligible(
    *,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    is_fp16: bool,
    kv_cache_dtype: str = "auto",
    is_contiguous_last: bool = True,
) -> bool:
    """Pure-Python eligibility predicate for SM70 native Volta HMMA.884 absorbed MLA decode."""
    return (
        kv_lora_rank == 512
        and qk_rope_head_dim == 64
        and is_fp16
        and kv_cache_dtype in ("auto", "float16", "half")
        and is_contiguous_last
    )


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
    if isinstance(device, torch.device):
        idx = device.index
        return idx if idx is not None else torch.cuda.current_device()
    if isinstance(device, int):
        return device
    d = torch.device(device)
    return d.index if d.index is not None else torch.cuda.current_device()


def _get_moe_scratch(device, need_i32: int) -> torch.Tensor:
    key, buf = _lookup_stream_buf(_moe_scratch_i32, device, need_i32)
    i = key[0]
    if buf is None or buf.numel() < need_i32:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attpatt V100 MoE scratch must be sized before CUDA graph capture")
        if buf is not None:
            _retired.append(buf)
        # Pre-size generously (covers decode & mid-size EP batches without realloc, grows for large prefill)
        cap = max(need_i32, 3 * MOE_MAX_E + 8 + 4096 * 8 + 3 * (4096 * 8 // 32 + 2 * MOE_MAX_E + 4))
        buf = torch.empty(cap, dtype=torch.int32, device=torch.device("cuda", i))
        _moe_scratch_i32[key] = buf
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
    expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    if _loaded is None:
        available()
    M, K = x.shape
    E = w1.shape[0]
    N_inter = w2.shape[2]
    topk = topk_ids.shape[1]

    if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
        topk_weights = topk_weights.to(torch.float32).contiguous()
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        topk_ids = topk_ids.to(torch.int32).contiguous()
    if expert_map is not None and (expert_map.dtype != torch.int32 or not expert_map.is_contiguous()):
        expert_map = expert_map.to(torch.int32).contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    if not w1.is_contiguous():
        w1 = w1.contiguous()
    if not w2.is_contiguous():
        w2 = w2.contiguous()

    if out is None:
        out = torch.empty((M, K), dtype=torch.float16, device=x.device)
    out_stor = out.untyped_storage().data_ptr()

    # Regime 1 (M=1 or M<=4 & E_local>=32) reads inter and writes out concurrently in w2_sum
    # and never touches cache3. In vLLM TritonExperts, workspace13 (inter) aliases output!
    # Redirect inter -> cache3 (workspace2) when aliased with out to prevent a read/write race.
    regime1 = M == 1 or (M <= 4 and E >= 32)
    if regime1 and inter is not None and inter.untyped_storage().data_ptr() == out_stor:
        if (
            cache3 is not None
            and cache3.dtype == torch.float16
            and cache3.numel() >= M * topk * N_inter
            and cache3.untyped_storage().data_ptr() != out_stor
        ):
            inter = cache3
        else:
            inter = None

    if inter is None or inter.numel() < M * topk * N_inter or inter.dtype != torch.float16:
        inter = torch.empty((M * topk, N_inter), dtype=torch.float16, device=x.device)
    else:
        inter = inter.view(-1)[: M * topk * N_inter].view(M * topk, N_inter)

    if (
        cache3 is None
        or cache3.numel() < M * topk * K
        or cache3.dtype != torch.float16
        or (not regime1 and cache3.untyped_storage().data_ptr() == out_stor)
    ):
        cache3 = torch.empty((M * topk, K), dtype=torch.float16, device=x.device)
    else:
        cache3 = cache3.view(-1)[: M * topk * K].view(M * topk, K)

    total_pairs = M * topk
    max_tiles = total_pairs // 32 + 2 * E + 4
    need_i32 = 3 * E + 8 + total_pairs + 3 * max_tiles
    scratch = _get_moe_scratch(x.device, need_i32)
    return torch.ops._attpatt_v100_ops.moe_decode_fp16(
        x, w1, w2, topk_weights, topk_ids, expert_map, inter, cache3, scratch, out
    )


def reserve_moe_bf16_workspace(
    device,
    max_m: int = 512,
    k: int = 2048,
    topk: int = 8,
    e_local: int = MOE_MAX_E,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reserve per-(device, stream) CUDA-graph-safe scratch for moe_decode_bf16."""
    return _bf16_scratch.reserve_moe(
        device, max_m=max_m, k=k, topk=topk, e_local=e_local
    )


def moe_decode_bf16(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor | None = None,
    inter: torch.Tensor | None = None,
    cache3: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    activation: str = "silu",
    ew1_exp: torch.Tensor | None = None,
    ew1_rows: torch.Tensor | None = None,
    ew2_exp: torch.Tensor | None = None,
    ew2_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM70 native BF16 fused MoE (Regimes 1-3, TP & EP, silu & gelu_tanh)."""
    global _c_moe_decode_bf16_packed
    if _loaded is None:
        available()
    dev = x.device
    dev_idx = dev.index
    if dev_idx is None or dev_idx not in _prewarmed_attn_devs:
        ensure_prewarmed(dev)

    if activation == "silu":
        act_type = 0
    elif activation in ("gelu_tanh", "gelu_pytorch_tanh"):
        act_type = 1
    else:
        raise ValueError(f"moe_decode_bf16 unsupported activation: {activation!r}")

    if (ew1_exp is None) == (ew1_rows is None) or (ew2_exp is None) == (
        ew2_rows is None
    ):
        raise ValueError("moe_decode_bf16 requires explicit ew1/ew2 exponent tensors")

    num_tokens, k = x.shape
    num_experts = w1.shape[0]
    n_inter = w2.shape[2]
    topk = topk_ids.shape[1]

    if out is None:
        out = torch.empty((num_tokens, k), dtype=torch.bfloat16, device=dev)
    if num_tokens == 0:
        return out
    orig_out = None
    if not out.is_contiguous() or (out.data_ptr() & 15) != 0:
        orig_out = out
        out = torch.empty((num_tokens, k), dtype=out.dtype, device=dev)

    if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
        topk_weights = topk_weights.to(torch.float32).contiguous()
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        topk_ids = topk_ids.to(torch.int32).contiguous()
    if expert_map is not None and (
        expert_map.dtype != torch.int32 or not expert_map.is_contiguous()
    ):
        expert_map = expert_map.to(torch.int32).contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    if not w1.is_contiguous():
        w1 = w1.contiguous()
    if not w2.is_contiguous():
        w2 = w2.contiguous()

    max_chunk = min(MOE_MAX_M, (1 << 30) // max(1, topk))
    if num_tokens > max_chunk:
        out_stor = out.untyped_storage().data_ptr()
        chunk_inter = inter
        if (
            chunk_inter is not None
            and chunk_inter.untyped_storage().data_ptr() == out_stor
        ):
            chunk_inter = torch.empty(
                (max_chunk * topk, n_inter), dtype=torch.bfloat16, device=dev
            )
        chunk_cache3 = cache3
        if (
            chunk_cache3 is not None
            and chunk_cache3.untyped_storage().data_ptr() == out_stor
        ):
            chunk_cache3 = torch.empty(
                (max_chunk * topk, k), dtype=torch.bfloat16, device=dev
            )
        for m0 in range(0, num_tokens, max_chunk):
            m1 = min(num_tokens, m0 + max_chunk)
            moe_decode_bf16(
                x[m0:m1],
                w1,
                w2,
                topk_weights[m0:m1],
                topk_ids[m0:m1],
                out=out[m0:m1],
                inter=chunk_inter,
                cache3=chunk_cache3,
                expert_map=expert_map,
                activation=activation,
                ew1_exp=ew1_exp,
                ew1_rows=ew1_rows,
                ew2_exp=ew2_exp,
                ew2_rows=ew2_rows,
            )
        if orig_out is not None:
            orig_out.copy_(out)
            return orig_out
        return out

    out_stor = out.untyped_storage().data_ptr()
    regime1 = num_tokens == 1 or (num_tokens <= 4 and num_experts >= 32)
    mt = num_tokens * topk
    need_inter = mt * n_inter
    need_cache3 = mt * k

    # Regime 1 reads inter and writes out concurrently in w2_sum and never touches
    # cache3. Redirect aliased workspace13 -> workspace2 (cache3) when possible.
    if (
        regime1
        and inter is not None
        and inter.untyped_storage().data_ptr() == out_stor
    ):
        if (
            cache3 is not None
            and cache3.dtype == torch.bfloat16
            and cache3.is_contiguous()
            and (cache3.data_ptr() & 15) == 0
            and cache3.numel() >= need_inter
            and cache3.untyped_storage().data_ptr() != out_stor
        ):
            inter = cache3
        else:
            inter = None

    if (
        inter is None
        or inter.numel() < need_inter
        or inter.dtype != torch.bfloat16
        or not inter.is_contiguous()
        or (inter.data_ptr() & 15) != 0
    ):
        inter = torch.empty((mt, n_inter), dtype=torch.bfloat16, device=dev)
    elif inter.shape != (mt, n_inter):
        inter = inter.view(-1)[:need_inter].view(mt, n_inter)

    if regime1:
        if (
            cache3 is None
            or cache3.dtype != torch.bfloat16
            or not cache3.is_contiguous()
            or cache3.numel() < 1
        ):
            cache3 = torch.empty((1,), dtype=torch.bfloat16, device=dev)
    else:
        inter_stor = inter.untyped_storage().data_ptr()
        if (
            cache3 is None
            or cache3.numel() < need_cache3
            or cache3.dtype != torch.bfloat16
            or not cache3.is_contiguous()
            or (cache3.data_ptr() & 15) != 0
            or cache3.untyped_storage().data_ptr() == out_stor
            or cache3.untyped_storage().data_ptr() == inter_stor
        ):
            cache3 = torch.empty((mt, k), dtype=torch.bfloat16, device=dev)
        elif cache3.shape != (mt, k):
            cache3 = cache3.view(-1)[:need_cache3].view(mt, k)

    scratch, x16_ws, ex_ws, ei_ws = _bf16_scratch.get_moe(
        dev, num_tokens, k, topk, num_experts, regime1
    )
    fn = _c_moe_decode_bf16_packed
    if fn is None:
        fn = torch.ops._attpatt_v100_ops.moe_decode_bf16_packed
        _c_moe_decode_bf16_packed = fn
    res = fn(
        x,
        w1,
        w2,
        ew1_exp,
        ew1_rows,
        ew2_exp,
        ew2_rows,
        topk_weights,
        topk_ids,
        expert_map,
        inter,
        cache3,
        scratch,
        x16_ws,
        ex_ws,
        ei_ws,
        out,
        act_type,
    )
    if orig_out is not None:
        orig_out.copy_(res)
        return orig_out
    return res


def skinny_gemm_split_k(M: int, N: int, K: int) -> int:
    """Exact split-K factor for Regime 1 (M <= 4) matching v100_skinny_gemm.cu."""
    if M <= 4:
        rows_per_cta = 4 if N <= 3072 else (8 if N <= 5120 else 16)
        n_blocks = (N + rows_per_cta - 1) // rows_per_cta
        if n_blocks >= 160 and N * K <= 3_000_000:
            return 1
        sk = 1
        while n_blocks * sk < 320 and sk < 8 and (K // (sk * 2)) >= 512:
            sk *= 2
        k_vecs = K >> 3
        while sk > 1:
            kvps = (((k_vecs + sk - 1) // sk) + 31) & ~31
            eff_sk = (k_vecs + kvps - 1) // kvps
            if eff_sk == sk:
                break
            sk = eff_sk
        return sk
    return 1


def skinny_gemm_workspace_floats(M: int, N: int, K: int) -> int:
    """Minimum FP32 workspace floats required by v100_skinny_gemm.cu V14 (512-word lock header + partials)."""
    lock_reserve = 512
    if M <= 4:
        sk = skinny_gemm_split_k(M, N, K)
        return 0 if sk <= 1 else lock_reserve + sk * M * N
    if M <= 16:
        return lock_reserve + 160 * 2 * 16 * 128
    if M <= 32:
        return lock_reserve + 160 * 2 * 32 * 128
    return lock_reserve + 160 * 2 * 64 * 128


def reserve_gemm_workspace(device, min_floats: int = 8 * 1024 * 1024) -> torch.Tensor:
    """Reserve per-(device, stream) zero-initialized FP32 workspace for skinny_gemm (default 32 MB = 8M floats)."""
    ensure_prewarmed(device)
    key, buf = _lookup_stream_buf(_gemm_ws_f32, device, min_floats)
    i = key[0]
    if buf is None or buf.numel() < min_floats:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attpatt V100 skinny_gemm workspace must be reserved before CUDA graph capture")
        if buf is not None:
            _retired.append(buf)
        # Zero-init once so in-kernel Stream-K locks start at 0 (and self-reset to 0 after every call).
        buf = torch.zeros(min_floats, dtype=torch.float32, device=torch.device("cuda", i))
        _gemm_ws_f32[key] = buf
    return buf


def skinny_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Layer-1 zero-table CUDA skinny-GEMM for 1 <= M <= 128, FP16 contiguous, K % 8 == 0."""
    if _loaded is None:
        available()
    N, K = weight.shape
    M = x.numel() // K
    x2 = x.view(M, K)
    if out is None:
        y = torch.empty((*x.shape[:-1], N), dtype=x.dtype, device=x.device)
    else:
        y = out
    _, ws = _lookup_stream_buf(_gemm_ws_f32, x.device, 2_621_952)
    # Default 8M-float reservation exceeds worst-case workspace for all valid M <= 128 shapes
    # (512-word lock header + max Stream-K = 2,621,952 floats; max Regime-1 split-K = 41,472 floats).
    if ws is None or ws.numel() < 2_621_952:
        need = skinny_gemm_workspace_floats(M, N, K)
        _, ws = _lookup_stream_buf(_gemm_ws_f32, x.device, need)
        if ws is None or ws.numel() < need:
            if torch.cuda.is_current_stream_capturing():
                if need == 0:
                    ws = torch.empty(1, dtype=torch.float32, device=x.device)
                else:
                    return torch.nn.functional.linear(x, weight, bias)
            else:
                ws = reserve_gemm_workspace(x.device, max(need, 8 * 1024 * 1024))
    torch.ops._attpatt_v100_ops.skinny_gemm_fp16(x2, weight, bias, ws, y.view(M, N))
    return y


# ---------------------------------------------------------------------------
# Drop-in Split-KV Decode Attention module facade (auto: CUDA AOT G<=4 + Triton G>=5)
# ---------------------------------------------------------------------------

def _load(head_dim: int = 128) -> None:
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"attpatt V100 decode supports head dims {SUPPORTED_HEAD_DIMS}")
    if available() and torch.cuda.is_initialized():
        prewarm_attn_carveouts()


def reserve_cuda_decode_scratch(
    device,
    max_rows: int,
    num_q_heads: int,
    head_dim: int = 128,
    num_kv_heads: int | None = None,
    exact: bool = False,
) -> torch.Tensor:
    """Reserve per-(device, stream) FP32 scratch for CUDA AOT decode (FP16 & BF16)."""
    ensure_prewarmed(device)
    hkv = num_kv_heads or max(1, num_q_heads // 4)
    need = decode_attn_scratch_floats(max_rows, num_q_heads, head_dim, hkv)
    key, buf = _lookup_stream_buf(_attn_scratch_f32, device, need)
    i = key[0]
    if buf is None or (buf.numel() < need) or (exact and buf.numel() != need):
        if key in _attn_locked:
            raise RuntimeError(
                "attpatt V100 CUDA decode scratch is captured by a CUDA graph "
                "and cannot be reallocated"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "attpatt V100 CUDA decode scratch: call reserve() before CUDA graph capture"
            )
        if buf is not None:
            _retired.append(buf)
        cap = need
        if not exact and key[1] != 0:
            default_buf = _attn_scratch_f32.get((i, 0))
            if default_buf is not None and default_buf.numel() > cap:
                cap = default_buf.numel()
        buf = torch.empty(cap, dtype=torch.float32, device=torch.device("cuda", i))
        _attn_scratch_f32[key] = buf
        _log(
            f"reserved CUDA decode scratch {need * 4 / 1e6:.1f} MB on cuda:{i} "
            f"(up to {max_rows} rows x {num_q_heads} q heads x D={head_dim})"
        )
    return buf


def reserve(device, max_rows, num_q_heads, max_tokens=None, page=None, exact=False, head_dim=128, num_kv_heads=None):
    """Reserve scratch for both CUDA AOT (G<=4) and Triton fallback (G>=5) before CUDA graph capture."""
    hkv = num_kv_heads or max(1, num_q_heads // 4)
    split_impl = os.environ.get("ATTPATT_V100_SPLIT_IMPL", "auto")
    route = decode_attn_route(num_q_heads=num_q_heads, num_kv_heads=hkv, head_dim=head_dim, split_impl=split_impl)
    if route == "cuda_aot" and available():
        return reserve_cuda_decode_scratch(
            device, max_rows, num_q_heads, head_dim=head_dim, num_kv_heads=hkv, exact=exact
        )
    from vllm.attpatt_v100 import decode_attention_triton as dtri
    return dtri.reserve(device, max_rows, num_q_heads, max_tokens=max_tokens, page=page, exact=exact,
                        head_dim=head_dim, num_kv_heads=num_kv_heads)


def decode_attention_bf16(
    q, k_cache, v_cache, out, block_table, seq_lens, scale, window=0, softcap=0.0
):
    """SM70 native BF16 split-KV decode attention (zero scaling, FP32 softmax)."""
    if _loaded is None:
        available()
    ensure_prewarmed(q.device)
    B, nq, D = q.shape
    hkv = k_cache.shape[2]
    need = decode_attn_scratch_floats(B, nq, D, hkv)
    key, buf = _lookup_stream_buf(_attn_scratch_f32, q.device, need)
    if buf is None or buf.numel() < need:
        buf = reserve_cuda_decode_scratch(
            q.device, max(B, 64), nq, head_dim=D, num_kv_heads=hkv
        )
    if torch.cuda.is_current_stream_capturing():
        _attn_locked.add(key)
    torch.ops._attpatt_v100_ops.decode_attn_bf16(
        q, k_cache, v_cache, out, block_table, seq_lens, buf,
        float(scale), int(window), float(softcap),
    )
    return out


def decode_attention(q, k_cache, v_cache, out, block_table, seq_lens, scale, window=0, softcap=0.0):
    if (
        q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and v_cache.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
    ):
        return decode_attention_bf16(
            q, k_cache, v_cache, out, block_table, seq_lens, scale,
            window=window, softcap=softcap,
        )
    B, nq, D = q.shape
    hkv = k_cache.shape[2]
    split_impl = os.environ.get("ATTPATT_V100_SPLIT_IMPL", "auto")
    route = decode_attn_route(num_q_heads=nq, num_kv_heads=hkv, head_dim=D, split_impl=split_impl)
    if route == "cuda_aot" and available():
        need = decode_attn_scratch_floats(B, nq, D, hkv)
        key, buf = _lookup_stream_buf(_attn_scratch_f32, q.device, need)
        if buf is None or buf.numel() < need:
            buf = reserve(q.device, max(B, 64), nq, head_dim=D, num_kv_heads=hkv)
        if torch.cuda.is_current_stream_capturing():
            _attn_locked.add(key)
        torch.ops._attpatt_v100_ops.decode_attn_fp16(
            q, k_cache, v_cache, out, block_table, seq_lens, buf, float(scale), int(window), float(softcap)
        )
        return out
    from vllm.attpatt_v100 import decode_attention_triton as dtri
    return dtri.decode_attention(q, k_cache, v_cache, out, block_table, seq_lens, scale,
                                 window=window, softcap=softcap)


def sample_topk_available(*, bf16: bool = False) -> bool:
    """True when SM70 fused single-pass sampling+logprobs op is loaded and enabled."""
    if os.environ.get("ATTPATT_V100_FUSED_SAMPLE", "1") == "0":
        return False
    op_name = "fused_sample_topk_bf16" if bf16 else "fused_sample_topk_fp16"
    return is_sm70() and available() and hasattr(torch.ops._attpatt_v100_ops, op_name)


def _get_sample_scratch(device, need_words: int) -> torch.Tensor:
    key, buf = _lookup_stream_buf(_sample_scratch_i32, device, need_words)
    i = key[0]
    if buf is None or buf.numel() < need_words:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"attpatt V100 sample scratch ({need_words} words) must be reserved before CUDA graph capture"
            )
        if buf is not None:
            _retired.append(buf)
        # Generous default (covers up to B=256, S=64/16, K_CAP=64, 4 arrays -> ~1.1M words = 4.4 MB)
        cap = max(need_words, 1024 * 1024)
        buf = torch.empty(cap, dtype=torch.int32, device=torch.device("cuda", i))
        _sample_scratch_i32[key] = buf
    return buf


def fused_sample_topk(
    logits: torch.Tensor,
    idx_map: torch.Tensor,
    positions: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    min_p: torch.Tensor,
    seeds: torch.Tensor,
    rep_penalty: torch.Tensor,
    pres_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_mask: torch.Tensor,
    max_k: int,
    num_logprobs: int,
    want_logprobs: bool,
    raw_logits_mode: bool,
    has_penalties: bool,
    use_fp64: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-pass SM70 FP16 fused sampling + penalties + top-k/top-p + Murmur3 Gumbel + logprobs."""
    if _loaded is None:
        available()
    B, V = logits.shape
    if idx_map.dtype != torch.int32 or not idx_map.is_contiguous():
        idx_map = idx_map.to(torch.int32).contiguous()
    if positions.dtype != torch.int64 or not positions.is_contiguous():
        positions = positions.to(torch.int64).contiguous()

    k_cap = 32 if (max_k <= 32 and (not want_logprobs or num_logprobs <= 32)) else 64
    splits = 1
    while splits < 64 and B * splits < 160 and (V // (splits * 2)) >= 2048:
        splits *= 2
    track_raw = want_logprobs and has_penalties
    bs = B * splits
    need_words = (4 if track_raw else 2) * bs * k_cap + 2 * bs + 2 * B + 16
    scratch = _get_sample_scratch(logits.device, need_words)

    sampled = torch.empty(B, dtype=torch.int64, device=logits.device)
    if want_logprobs:
        lp_ids = torch.empty((B, 1 + num_logprobs), dtype=torch.int64, device=logits.device)
        lp_vals = torch.empty((B, 1 + num_logprobs), dtype=torch.float32, device=logits.device)
        ranks = torch.empty(B, dtype=torch.int64, device=logits.device)
    else:
        lp_ids = sampled
        lp_vals = logits.new_empty((1,), dtype=torch.float32)
        ranks = sampled

    sample_op = (
        torch.ops._attpatt_v100_ops.fused_sample_topk_bf16
        if logits.dtype == torch.bfloat16
        else torch.ops._attpatt_v100_ops.fused_sample_topk_fp16
    )
    sample_op(
        logits,
        idx_map,
        positions,
        temperature,
        top_k,
        top_p,
        min_p,
        seeds,
        rep_penalty,
        pres_penalty,
        prompt_bin_mask,
        output_bin_mask,
        scratch,
        sampled,
        lp_ids,
        lp_vals,
        ranks,
        int(max_k),
        int(num_logprobs),
        bool(want_logprobs),
        bool(raw_logits_mode),
        bool(has_penalties),
        bool(use_fp64),
    )
    if want_logprobs:
        return sampled, lp_ids, lp_vals, ranks
    return sampled, None, None, None


def gdn_prefill_enabled(device=None) -> bool:
    """True when SM70 Volta HMMA GDN chunked prefill op is loaded and enabled."""
    if os.environ.get("ATTPATT_V100_GDN_PREFILL", "1") == "0":
        return False
    return (
        is_sm70(device)
        and available()
        and hasattr(torch.ops._attpatt_v100_ops, "gdn_chunk_prefill_fp16")
    )


def _get_gdn_prefill_scratch(device, need_f16: int) -> torch.Tensor:
    key, buf = _lookup_stream_buf(_gdn_ws_f16, device, need_f16)
    i = key[0]
    if buf is None or buf.numel() < need_f16:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"attpatt V100 GDN prefill FP16 scratch ({need_f16} halves) must be reserved before CUDA graph capture"
            )
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty(need_f16, dtype=torch.float16, device=torch.device("cuda", i))
        _gdn_ws_f16[key] = buf
    return buf


def _get_gdn_prefill_scratch_f32(device, need_f32: int) -> torch.Tensor:
    key, buf = _lookup_stream_buf(_gdn_ws_f32, device, need_f32)
    i = key[0]
    if buf is None or buf.numel() < need_f32:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"attpatt V100 GDN prefill FP32 scratch ({need_f32} floats) must be reserved before CUDA graph capture"
            )
        if buf is not None:
            _retired.append(buf)
        buf = torch.empty(need_f32, dtype=torch.float32, device=torch.device("cuda", i))
        _gdn_ws_f32[key] = buf
    return buf


def gdn_prefill_full_enabled(device=None) -> bool:
    """True when single-call zero-Triton SM70 GDN prefill (conv+cumsum+kkt+recurrence+in-place state) is enabled."""
    global _has_gdn_prefill_full
    if os.environ.get("ATTPATT_V100_GDN_FUSED_CONV", "1") == "0":
        return False
    if os.environ.get("ATTPATT_V100_GDN_PREFILL", "1") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    if _has_gdn_prefill_full is None:
        _has_gdn_prefill_full = hasattr(torch.ops._attpatt_v100_ops, "gdn_prefill_full_fp16")
    return _has_gdn_prefill_full


def gdn_prefill_full(
    mixed_qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    conv_has_initial_state: torch.Tensor | None,
    conv_cache_indices: torch.Tensor | None,
    ssm_state_indices: torch.Tensor,
    ssm_has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    chunk_indices: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out: torch.Tensor,
    num_k_heads: int,
    scale: float,
) -> None:
    """Single-call zero-Triton SM70 GDN prefill: conv1d+L2+g_cumsum+kkt_inv+recurrence with in-place ssm_state."""
    if _loaded is None:
        available()
    L = mixed_qkv.shape[0]
    if L == 0:
        return
    if query_start_loc.dtype != torch.int32 or not query_start_loc.is_contiguous():
        query_start_loc = query_start_loc.to(torch.int32).contiguous()
    if chunk_indices is None:
        from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

        chunk_indices = prepare_chunk_indices(query_start_loc, 64)
    if chunk_indices.dtype != torch.int32 or not chunk_indices.is_contiguous():
        chunk_indices = chunk_indices.to(torch.int32).contiguous()
    if conv_cache_indices is not None and (conv_cache_indices.dtype != torch.int32 or not conv_cache_indices.is_contiguous()):
        conv_cache_indices = conv_cache_indices.to(torch.int32).contiguous()
    if conv_has_initial_state is not None and not conv_has_initial_state.is_contiguous():
        conv_has_initial_state = conv_has_initial_state.contiguous()
    if ssm_state_indices.dtype != torch.int32 or not ssm_state_indices.is_contiguous():
        ssm_state_indices = ssm_state_indices.to(torch.int32).contiguous()
    if not ssm_has_initial_state.is_contiguous():
        ssm_has_initial_state = ssm_has_initial_state.contiguous()
    if not conv_w.is_contiguous():
        conv_w = conv_w.contiguous()
    if conv_b is not None and not conv_b.is_contiguous():
        conv_b = conv_b.contiguous()
    if A_log.dtype != torch.float32 or not A_log.is_contiguous():
        A_log = A_log.to(torch.float32).contiguous()
    if not dt_bias.is_contiguous():
        dt_bias = dt_bias.contiguous()

    HV = ssm_state.shape[1]
    need_f16 = L * (2 * num_k_heads + 2 * HV) * 128
    g_stride = (L * HV + 63) & ~63
    need_f32 = 2 * g_stride
    dev = mixed_qkv.device
    ensure_prewarmed(dev)
    ws16 = _get_gdn_prefill_scratch(dev, need_f16)
    ws32 = _get_gdn_prefill_scratch_f32(dev, need_f32)
    torch.ops._attpatt_v100_ops.gdn_prefill_full_fp16(
        mixed_qkv,
        conv_w,
        conv_b,
        conv_state,
        ssm_state,
        conv_has_initial_state,
        conv_cache_indices,
        ssm_state_indices,
        ssm_has_initial_state,
        query_start_loc,
        chunk_indices,
        a,
        b,
        A_log,
        dt_bias,
        out,
        ws16,
        ws32,
        int(num_k_heads),
        float(scale),
    )


def gdn_prefill_full_norm_enabled(device=None) -> bool:
    """True when single-call SM70 GDN prefill + fused gated RMSNorm op is loaded and enabled."""
    global _has_gdn_prefill_full_norm
    if not gdn_prefill_full_enabled(device):
        return False
    if _has_gdn_prefill_full_norm is None:
        _has_gdn_prefill_full_norm = hasattr(
            torch.ops._attpatt_v100_ops, "gdn_prefill_full_norm_fp16"
        )
    return _has_gdn_prefill_full_norm


def gdn_prefill_full_norm(
    mixed_qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    conv_has_initial_state: torch.Tensor | None,
    conv_cache_indices: torch.Tensor | None,
    ssm_state_indices: torch.Tensor,
    ssm_has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    chunk_indices: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    z_flat: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    num_k_heads: int,
    scale: float,
    norm_eps: float,
    norm_before_gate: bool = True,
    is_silu: bool = True,
) -> None:
    """Single-call zero-Triton SM70 GDN prefill + gated RMSNorm (4 kernels in 1 C++ op)."""
    if _loaded is None:
        available()
    L = mixed_qkv.shape[0]
    if L == 0:
        return
    if query_start_loc.dtype != torch.int32 or not query_start_loc.is_contiguous():
        query_start_loc = query_start_loc.to(torch.int32).contiguous()
    if chunk_indices is None:
        from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

        chunk_indices = prepare_chunk_indices(query_start_loc, 64)
    if chunk_indices.dtype != torch.int32 or not chunk_indices.is_contiguous():
        chunk_indices = chunk_indices.to(torch.int32).contiguous()
    if conv_cache_indices is not None and (conv_cache_indices.dtype != torch.int32 or not conv_cache_indices.is_contiguous()):
        conv_cache_indices = conv_cache_indices.to(torch.int32).contiguous()
    if conv_has_initial_state is not None and not conv_has_initial_state.is_contiguous():
        conv_has_initial_state = conv_has_initial_state.contiguous()
    if ssm_state_indices.dtype != torch.int32 or not ssm_state_indices.is_contiguous():
        ssm_state_indices = ssm_state_indices.to(torch.int32).contiguous()
    if not ssm_has_initial_state.is_contiguous():
        ssm_has_initial_state = ssm_has_initial_state.contiguous()
    if not conv_w.is_contiguous():
        conv_w = conv_w.contiguous()
    if conv_b is not None and not conv_b.is_contiguous():
        conv_b = conv_b.contiguous()
    if A_log.dtype != torch.float32 or not A_log.is_contiguous():
        A_log = A_log.to(torch.float32).contiguous()
    if not dt_bias.is_contiguous():
        dt_bias = dt_bias.contiguous()
    if not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()

    HV = ssm_state.shape[1]
    need_f16 = L * (2 * num_k_heads + 2 * HV) * 128
    g_stride = (L * HV + 63) & ~63
    need_f32 = 2 * g_stride
    dev = mixed_qkv.device
    ensure_prewarmed(dev)
    ws16 = _get_gdn_prefill_scratch(dev, need_f16)
    ws32 = _get_gdn_prefill_scratch_f32(dev, need_f32)
    torch.ops._attpatt_v100_ops.gdn_prefill_full_norm_fp16(
        mixed_qkv,
        conv_w,
        conv_b,
        conv_state,
        ssm_state,
        conv_has_initial_state,
        conv_cache_indices,
        ssm_state_indices,
        ssm_has_initial_state,
        query_start_loc,
        chunk_indices,
        a,
        b,
        A_log,
        dt_bias,
        z_flat,
        norm_weight,
        out,
        ws16,
        ws32,
        int(num_k_heads),
        float(scale),
        float(norm_eps),
        bool(norm_before_gate),
        bool(is_silu),
    )


def fused_conv1d_post_conv_prefill_enabled(device=None) -> bool:
    """True when SM70 fused causal_conv1d + post_conv_prep prefill op is loaded and enabled."""
    if os.environ.get("ATTPATT_V100_GDN_FUSED_CONV", "1") == "0":
        return False
    return (
        gdn_prefill_enabled(device)
        and hasattr(torch.ops._attpatt_v100_ops, "fused_conv1d_post_conv_prefill_fp16")
    )


def fused_conv1d_post_conv_prefill(
    mixed_qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    conv_state: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    chunk_indices: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass SM70 fused causal_conv1d (W=4, SiLU) + conv_state update + post_conv_prep."""
    if _loaded is None:
        available()
    L = mixed_qkv.shape[0]
    H = num_k_heads
    HV = A_log.shape[0]
    dev = mixed_qkv.device
    io_dtype = mixed_qkv.dtype
    q_out = torch.empty((L, H, 128), dtype=io_dtype, device=dev)
    k_out = torch.empty((L, H, 128), dtype=io_dtype, device=dev)
    v_out = torch.empty((L, HV, 128), dtype=io_dtype, device=dev)
    g_out = torch.empty((L, HV), dtype=torch.float32, device=dev)
    beta_out = torch.empty((L, HV), dtype=torch.float32, device=dev)
    if L == 0:
        return q_out, k_out, v_out, g_out, beta_out

    if query_start_loc.dtype != torch.int32 or not query_start_loc.is_contiguous():
        query_start_loc = query_start_loc.to(torch.int32).contiguous()
    if chunk_indices is None:
        from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

        chunk_indices = prepare_chunk_indices(query_start_loc, 64)
    if chunk_indices.dtype != torch.int32 or not chunk_indices.is_contiguous():
        chunk_indices = chunk_indices.to(torch.int32).contiguous()
    if cache_indices is not None and (cache_indices.dtype != torch.int32 or not cache_indices.is_contiguous()):
        cache_indices = cache_indices.to(torch.int32).contiguous()
    if has_initial_state is not None and not has_initial_state.is_contiguous():
        has_initial_state = has_initial_state.contiguous()
    if not conv_w.is_contiguous():
        conv_w = conv_w.contiguous()
    if conv_b is not None and not conv_b.is_contiguous():
        conv_b = conv_b.contiguous()
    if A_log.dtype != torch.float32 or not A_log.is_contiguous():
        A_log = A_log.to(torch.float32).contiguous()
    if not dt_bias.is_contiguous():
        dt_bias = dt_bias.contiguous()

    torch.ops._attpatt_v100_ops.fused_conv1d_post_conv_prefill_fp16(
        mixed_qkv,
        conv_w,
        conv_b,
        conv_state,
        has_initial_state,
        cache_indices,
        query_start_loc,
        chunk_indices,
        a,
        b,
        A_log,
        dt_bias,
        q_out,
        k_out,
        v_out,
        g_out,
        beta_out,
    )
    return q_out, k_out, v_out, g_out, beta_out


def gdn_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    core_attn_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Volta HMMA.884 WMMA GDN chunked prefill (K=128, V=128, BT=64, FP16 I/O, FP32 state)."""
    if _loaded is None:
        available()
    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.to(torch.float32).contiguous()
    if beta.dtype != torch.float32 or not beta.is_contiguous():
        beta = beta.to(torch.float32).contiguous()
    if initial_state is not None:
        if initial_state.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            initial_state = initial_state.to(torch.float32)
        if not initial_state.is_contiguous():
            initial_state = initial_state.contiguous()

    if cu_seqlens is not None:
        from vllm.third_party.flash_linear_attention.ops.index import (
            prepare_chunk_indices,
        )

        if cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
            cu_seqlens = cu_seqlens.to(torch.int32).contiguous()
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
        if chunk_indices.dtype != torch.int32 or not chunk_indices.is_contiguous():
            chunk_indices = chunk_indices.to(torch.int32).contiguous()
        chunk_offsets = None
        N = cu_seqlens.size(0) - 1
    else:
        N = q.size(0)

    if core_attn_out is not None:
        assert core_attn_out.numel() >= v.numel(), (
            f"core_attn_out too small: {core_attn_out.numel()} < {v.numel()}"
        )
        out = core_attn_out.reshape(-1)[: v.numel()].view(*v.shape)
        if not out.is_contiguous():
            out = torch.empty_like(v)
    else:
        out = torch.empty_like(v)

    H = v.size(2)
    if (
        q.size(1) == 0
        or N == 0
        or (chunk_indices is not None and chunk_indices.size(0) == 0)
    ):
        if output_final_state:
            if initial_state is not None:
                final_state = initial_state.to(torch.float32).clone()
            else:
                final_state = torch.zeros(
                    (N, H, 128, 128), dtype=torch.float32, device=q.device
                )
        else:
            final_state = None
        if core_attn_out is not None and out.data_ptr() != core_attn_out.data_ptr():
            out = core_attn_out.reshape(-1)[: v.numel()].view(*v.shape)
        return out, final_state

    final_state = (
        torch.empty((N, H, 128, 128), dtype=torch.float32, device=q.device)
        if output_final_state
        else None
    )
    # V8 minimum-bytes workspace: Ai [bth, 64] + Aqk [bth, 64] (+ e_aqk [bthg] for BF16)
    ensure_prewarmed(q.device)
    extra_bf16 = q.size(2) if q.dtype == torch.bfloat16 else 0
    need_f16 = q.size(0) * q.size(1) * (H * 128 + extra_bf16)
    scratch_f16 = _get_gdn_prefill_scratch(q.device, need_f16)

    torch.ops._attpatt_v100_ops.gdn_chunk_prefill_fp16(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        out,
        final_state,
        scratch_f16,
        float(scale),
    )
    if core_attn_out is not None and out.data_ptr() != core_attn_out.data_ptr():
        core_attn_out.reshape(-1)[: v.numel()].view(*v.shape).copy_(out)
        out = core_attn_out.reshape(-1)[: v.numel()].view(*v.shape)
    return out, final_state


def sw_prefill_enabled(device=None) -> bool:
    """True when SM70 Volta HMMA paged causal full / sliding-window / softcap prefill is enabled."""
    if os.environ.get("ATTPATT_V100_SW_PREFILL", "1") == "0":
        return False
    return is_sm70(device) and available() and hasattr(torch.ops._attpatt_v100_ops, "sw_prefill_fp16")


def sw_prefill_bf16_enabled(device=None) -> bool:
    """True when SM70 native BF16 paged causal/SW/softcap prefill is enabled."""
    global _has_sw_prefill_bf16
    if os.environ.get("ATTPATT_V100_SW_PREFILL", "1") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    from vllm.attpatt_v100.bf16 import v100_bf16_enabled

    if not v100_bf16_enabled((7, 0)):
        return False
    if _has_sw_prefill_bf16 is None:
        _has_sw_prefill_bf16 = hasattr(
            torch.ops._attpatt_v100_ops, "sw_prefill_bf16"
        )
    return _has_sw_prefill_bf16


def sw_prefill_full_enabled(device=None) -> bool:
    """True when full-causal D in {128, 256, 512} prefill routes to SM70 paged sw_prefill_fp16 (zero gather)."""
    if os.environ.get("ATTPATT_V100_SW_PREFILL_FULL", "1") == "0":
        return False
    return sw_prefill_enabled(device)


def fused_norm_rope_enabled(device=None) -> bool:
    """True when SM70 fused RMSNorm / post-add-pre-RMSNorm / QK-Norm+RoPE ops are enabled."""
    global _has_fused_norm_rope
    if os.environ.get("ATTPATT_V100_FUSED_NORM_ROPE", "1") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    if _has_fused_norm_rope is None:
        _has_fused_norm_rope = hasattr(
            torch.ops._attpatt_v100_ops, "fused_qkv_norm_rope_fp16"
        )
    return _has_fused_norm_rope


def fused_act_and_mul_enabled(device=None) -> bool:
    """True when SM70 vectorized 2D-grid fused act-and-mul (SiLU / GELU) ops are enabled."""
    if os.environ.get("ATTPATT_V100_FUSED_ACT_MUL", "1") == "0":
        return False
    return (
        is_sm70(device)
        and available()
        and hasattr(torch.ops._attpatt_v100_ops, "fused_act_and_mul_fp16")
    )


def fused_mlp_enabled(device=None) -> bool:
    """True when SM70 fused GateUp+Act+Mul (M=1..inf) op is enabled."""
    global _has_fused_mlp
    if os.environ.get("ATTPATT_V100_FUSED_MLP", "1") == "0":
        return False
    if os.environ.get("ATTPATT_V100_SKINNY_GEMM") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    if _has_fused_mlp is None:
        _has_fused_mlp = hasattr(
            torch.ops._attpatt_v100_ops, "fused_gate_up_act_mul_fp16"
        )
    return _has_fused_mlp


def fused_ple_enabled(device=None) -> bool:
    """True when SM70 fused Gemma-4 PLE gate+gelu_tanh*ple op is enabled."""
    if os.environ.get("ATTPATT_V100_FUSED_PLE", "1") == "0":
        return False
    return (
        is_sm70(device)
        and available()
        and hasattr(torch.ops._attpatt_v100_ops, "fused_ple_gate_gelu_mul_fp16")
    )


def fused_qk_rmsnorm_rope_gate_enabled(device=None) -> bool:
    """True when SM70 native zero-SMEM QK-RMSNorm+RoPE+Gate op is enabled (replaces Triton)."""
    global _has_qk_rmsnorm_rope_gate
    if os.environ.get("ATTPATT_V100_FUSED_NORM_ROPE", "1") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    if _has_qk_rmsnorm_rope_gate is None:
        _has_qk_rmsnorm_rope_gate = hasattr(
            torch.ops._attpatt_v100_ops, "fused_qk_rmsnorm_rope_gate_fp16"
        )
    return _has_qk_rmsnorm_rope_gate


def fused_sigmoid_gate_mul_enabled(device=None) -> bool:
    """True when SM70 native vectorized sigmoid-gate-mul op is enabled (replaces Triton)."""
    global _has_sigmoid_gate_mul
    if os.environ.get("ATTPATT_V100_FUSED_ACT_MUL", "1") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    if _has_sigmoid_gate_mul is None:
        _has_sigmoid_gate_mul = hasattr(
            torch.ops._attpatt_v100_ops, "fused_sigmoid_gate_mul_fp16"
        )
    return _has_sigmoid_gate_mul


def reshape_and_cache_enabled(device=None) -> bool:
    """True when SM70 native CUDA reshape_and_cache_fp16 op is enabled."""
    if os.environ.get("ATTPATT_V100_CUDA_KV_CACHE", "1") == "0":
        return False
    return (
        is_sm70(device)
        and available()
        and hasattr(torch.ops._attpatt_v100_ops, "reshape_and_cache_fp16")
    )


def _norm_sw_prefill_meta(
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if cu_seqlens_q.dtype != torch.int32 or not cu_seqlens_q.is_contiguous():
        cu_seqlens_q = cu_seqlens_q.to(torch.int32).contiguous()
    if seqused_k.dtype != torch.int32 or not seqused_k.is_contiguous():
        seqused_k = seqused_k.to(torch.int32).contiguous()
    if block_table.dtype != torch.int32 or block_table.stride(-1) != 1:
        block_table = block_table.to(torch.int32).contiguous()
    return block_table, cu_seqlens_q, seqused_k


def sw_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    max_seqlen_q: int,
    scale: float,
    window: int = 0,
    softcap: float = 0.0,
) -> torch.Tensor:
    """Volta HMMA.884 paged causal/SW/softcap prefill (D=128/256/512, FP16 I/O)."""
    if _loaded is None:
        available()
    ensure_prewarmed(query.device)
    block_table, cu_seqlens_q, seqused_k = _norm_sw_prefill_meta(
        block_table, cu_seqlens_q, seqused_k
    )
    torch.ops._attpatt_v100_ops.sw_prefill_fp16(
        query,
        key_cache,
        value_cache,
        output,
        block_table,
        cu_seqlens_q,
        seqused_k,
        int(max_seqlen_q),
        float(scale),
        int(window),
        float(softcap),
    )
    return output


def sw_prefill_bf16(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    max_seqlen_q: int,
    scale: float,
    window: int = 0,
    softcap: float = 0.0,
) -> torch.Tensor:
    """Volta HMMA.884 native BF16 paged causal/SW/softcap prefill (D=128/256/512)."""
    if _loaded is None:
        available()
    ensure_prewarmed(query.device)
    block_table, cu_seqlens_q, seqused_k = _norm_sw_prefill_meta(
        block_table, cu_seqlens_q, seqused_k
    )
    torch.ops._attpatt_v100_ops.sw_prefill_bf16(
        query,
        key_cache,
        value_cache,
        output,
        block_table,
        cu_seqlens_q,
        seqused_k,
        int(max_seqlen_q),
        float(scale),
        int(window),
        float(softcap),
    )
    return output


def prefill_gemm_eligible(M: int, N: int, K: int) -> bool:
    """Exact pure-Python match of v100_prefill_gemm.cpp V8.2 rules; avoids wasted torch.empty() on fallback shapes."""
    if (N & 7) != 0 or (K & 7) != 0:
        return False
    if (N & 127) == 0 and (K & 63) == 0:
        if 193 <= M <= 384 and (
            (N == 4096 and K >= 10000)
            or (N == 4096 and K == 4096 and M > 256)
            or (N == 12288 and K == 4096)
            or (N == 24576 and K == 4096)
            or (N == 3584 and K == 3584 and M > 256)
            or (N == 3584 and K >= 16384 and M > 256)
        ):
            return True
        if 512 < M <= 640 and N == 4608 and K == 3584:
            return True
    if M < 512:
        return (129 <= M <= 192 and N >= 12288) or (
            193 <= M <= 384 and N == 4608 and K == 3584
        )
    if M < 1024:
        if N == 12288 and K == 4096:
            return True
        if N == 4096 and (K >= 10000 or K == 4096):
            return True
        if 5120 <= N <= 8192 and K == 4096:
            return True
        if K <= 3072 and ((12288 <= N <= 19456) or (2048 <= N <= 2560)):
            return True
        return False
    if M < 3072:
        if K == 4096 and (N >= 20480 or N == 12288 or N == 4096):
            return True
        if N == 4096 and K >= 10000:
            return True
        if N == 4608 and K == 3584:
            return True
        if N == 3584 and K == 3584:
            return True
        if N >= 32768 and K == 3584 and M >= 2048:
            return True
        if K <= 3072 and (N >= 12288 or (3072 <= N <= 4096)):
            return True
        if N <= 3072 and ((9000 <= K <= 9728) or (10000 <= K <= 11264) or K == 4096 or K == 2048):
            return True
        return False
    if K == 4096 and (N >= 20480 or N == 4096 or (5120 <= N <= 8192)):
        return True
    if K <= 3072 and (N >= 10240 or (2048 <= N <= 2560)):
        return True
    if N <= 3072 and ((10000 <= K <= 11264) or K == 4096 or K == 2048):
        return True
    return False


def prefill_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-table SM70 cuBLASLt GEMM V7 (FP32 accum); None on fallback without wasted output allocation."""
    global _has_prefill_gemm
    if _loaded is None:
        available()
    if not _loaded:
        return None
    if _has_prefill_gemm is None:
        _has_prefill_gemm = hasattr(torch.ops._attpatt_v100_ops, "prefill_gemm_fp16")
    if not _has_prefill_gemm:
        return None
    N, K = weight.shape
    M = x.numel() // K
    if not prefill_gemm_eligible(M, N, K):
        return None
    ensure_prewarmed(x.device)
    y = torch.empty((*x.shape[:-1], N), dtype=torch.float16, device=x.device)
    ok = torch.ops._attpatt_v100_ops.prefill_gemm_fp16(x.view(M, K), weight, bias, y.view(M, N))
    return y if ok else None


def gdn_decode_enabled(device=None) -> bool:
    """True when SM70 fully-fused GDN decode (conv1d+L2+gate+recurrence+RMSNormGated) is enabled."""
    if os.environ.get("ATTPATT_V100_GDN_DECODE", "1") == "0":
        return False
    return (
        is_sm70(device)
        and available()
        and hasattr(torch.ops._attpatt_v100_ops, "gdn_decode_fused_fp16")
    )


def reserve_gdn_decode_workspace(
    device,
    max_batch: int = 256,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-allocate CUDA-graph-safe scratch_f32 and zero-init self-resetting done_cnt for GDN decode."""
    bh = max(1, max_batch) * max(1, num_v_heads)
    need_f32 = 2 * max(1, max_batch) * max(1, num_k_heads) * 128 + 2 * bh * 128 + 2 * bh
    cap_f32 = max(need_f32, 4 * 1024 * 1024)
    key_ws, ws = _lookup_stream_buf(_gdn_dec_ws_f32, device, need_f32)
    i = key_ws[0]
    if ws is None or ws.numel() < need_f32:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attpatt V100 GDN decode scratch must be reserved before CUDA graph capture")
        if ws is not None:
            _retired.append(ws)
        ws = torch.empty(cap_f32, dtype=torch.float32, device=torch.device("cuda", i))
        _gdn_dec_ws_f32[key_ws] = ws
    cap_done = max(bh, 16384)
    key_done, done = _lookup_stream_buf(_gdn_dec_done_i32, device, bh)
    if done is None or done.numel() < bh:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attpatt V100 GDN decode done_cnt must be reserved before CUDA graph capture")
        if done is not None:
            _retired.append(done)
        done = torch.zeros(cap_done, dtype=torch.int32, device=torch.device("cuda", i))
        _gdn_dec_done_i32[key_done] = done
    return ws, done


def gdn_decode_fused(
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    state_indices: torch.Tensor,
    out: torch.Tensor,
    num_k_heads: int,
    scale: float,
    norm_eps: float,
    is_silu: bool = True,
) -> torch.Tensor:
    """SM70 fully-fused GDN decode (conv1d + L2-norm + gating + BV=8 recurrence + RMSNormGated)."""
    if _loaded is None:
        available()
    B = mixed_qkv.shape[0]
    if B == 0:
        return out
    HV = ssm_state.shape[1]
    if not conv_w.is_contiguous():
        conv_w = conv_w.contiguous()
    if conv_b is not None and not conv_b.is_contiguous():
        conv_b = conv_b.contiguous()
    if A_log.dtype != torch.float32 or not A_log.is_contiguous():
        A_log = A_log.to(torch.float32).contiguous()
    if not dt_bias.is_contiguous():
        dt_bias = dt_bias.contiguous()
    if not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()
    if state_indices.dtype != torch.int32 or not state_indices.is_contiguous():
        state_indices = state_indices.to(torch.int32).contiguous()

    ensure_prewarmed(mixed_qkv.device)
    ws, done = reserve_gdn_decode_workspace(mixed_qkv.device, B, num_k_heads, HV)
    torch.ops._attpatt_v100_ops.gdn_decode_fused_fp16(
        mixed_qkv,
        z,
        b,
        a,
        conv_w,
        conv_b,
        conv_state,
        ssm_state,
        A_log,
        dt_bias,
        norm_weight,
        state_indices,
        out,
        ws,
        done,
        int(num_k_heads),
        float(scale),
        float(norm_eps),
        bool(is_silu),
    )
    return out


def gdn_gated_rmsnorm_enabled(device=None) -> bool:
    """True when SM70 zero-SMEM D=128 fused GDN gated RMSNorm is enabled."""
    if os.environ.get("ATTPATT_V100_FUSED_NORM_ROPE", "1") == "0":
        return False
    return (
        is_sm70(device)
        and available()
        and hasattr(torch.ops._attpatt_v100_ops, "fused_gdn_gated_rmsnorm_fp16")
    )


def gdn_gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    num_v_heads: int,
    head_v_dim: int = 128,
    norm_before_gate: bool = True,
    is_silu: bool = True,
) -> torch.Tensor:
    """SM70 16-threads/head uint4 fused GDN gated RMSNorm (D=128, supports in-place out==x)."""
    if _loaded is None:
        available()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    torch.ops._attpatt_v100_ops.fused_gdn_gated_rmsnorm_fp16(
        x,
        z,
        weight,
        out,
        float(eps),
        int(num_v_heads),
        int(head_v_dim),
        bool(norm_before_gate),
        bool(is_silu),
    )
    return out


def mla_decode_enabled(device=None) -> bool:
    """True when SM70 Volta HMMA.884 split-K absorbed MLA decode (R=512, P=64) is enabled."""
    if os.environ.get("ATTPATT_V100_MLA_DECODE", "1") == "0":
        return False
    return (
        is_sm70(device)
        and available()
        and hasattr(torch.ops._attpatt_v100_ops, "mla_decode_fp16")
    )


def mla_decode_workspace_floats(B: int, H: int, num_kv_splits: int = 0) -> int:
    """Exact FP32 workspace floats required by v100_mla_decode.cu V2."""
    if B <= 0 or H <= 0:
        return 0
    mt = 4 if H >= 48 else (2 if H >= 24 else 1)
    mh = 16 * mt
    n_hb = (H + mh - 1) // mh
    target_ctas = 160 if mt == 1 else 80
    if num_kv_splits <= 0:
        base_ctas = B * n_hb
        cap = 32 if base_ctas <= 2 else 64
        nsplit = 1 if base_ctas >= target_ctas else max(1, min(cap, (target_ctas + base_ctas - 1) // base_ctas))
    else:
        nsplit = min(128, num_kv_splits)
    if nsplit <= 1:
        return 0
    return B * H * nsplit * 514


def mla_decode_max_workspace_floats(
    max_B: int, H: int, num_kv_splits: int = 0
) -> int:
    """Peak FP32 workspace floats across all batch sizes b in 1..max_B."""
    if max_B <= 0 or H <= 0:
        return 0
    if num_kv_splits > 0:
        return mla_decode_workspace_floats(max_B, H, num_kv_splits)
    mt = 4 if H >= 48 else (2 if H >= 24 else 1)
    target_ctas = 160 if mt == 1 else 80
    upper = min(int(max_B), target_ctas)
    return max(mla_decode_workspace_floats(b, H, 0) for b in range(1, upper + 1))


def reserve_mla_workspace(device, min_floats: int) -> torch.Tensor:
    """Reserve per-(device, stream) CUDA-graph-safe FP32 scratch for SM70 MLA decode."""
    ensure_prewarmed(device)
    need = max(1, min_floats)
    key, buf = _lookup_stream_buf(_mla_ws_f32, device, need)
    i = key[0]
    if buf is None or buf.numel() < need:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attpatt V100 MLA decode scratch must be reserved before CUDA graph capture")
        if buf is not None:
            _retired.append(buf)
        cap = max(need, 8 * 1024 * 1024)
        buf = torch.empty(cap, dtype=torch.float32, device=torch.device("cuda", i))
        _mla_ws_f32[key] = buf
    return buf


def mla_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    window: int = 0,
    num_kv_splits: int = 0,
    workspace: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SM70 Volta HMMA.884 split-K absorbed MLA decode (R=512, P=64, FP16 I/O, FP32 accum/softmax)."""
    if _loaded is None:
        available()
    B, H = q.shape[0], q.shape[1]
    if B == 0 or H == 0:
        return out, lse
    if block_table.dtype != torch.int32 or block_table.stride(-1) != 1:
        block_table = block_table.to(torch.int32).contiguous()
    if seq_lens.dtype != torch.int32 or not seq_lens.is_contiguous():
        seq_lens = seq_lens.to(torch.int32).contiguous()
    need = mla_decode_workspace_floats(B, H, num_kv_splits)
    if (
        workspace is not None
        and workspace.is_cuda
        and workspace.dtype == torch.float32
        and workspace.is_contiguous()
        and workspace.numel() >= need
    ):
        ws = workspace.view(-1)
    else:
        ws = reserve_mla_workspace(q.device, need)
    torch.ops._attpatt_v100_ops.mla_decode_fp16(
        q,
        kv_cache,
        block_table,
        seq_lens,
        out,
        lse,
        ws,
        float(scale),
        int(window or 0),
        int(num_kv_splits),
    )
    return out, lse


def bidir_attn_d128_enabled(device=None) -> bool:
    """True when SM70 Volta HMMA.884 bidirectional attention (D=128) is enabled."""
    global _has_bidir_attn_d128
    if os.environ.get("ATTPATT_V100_BIDIR_ATTN", "1") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    if _has_bidir_attn_d128 is None:
        _has_bidir_attn_d128 = hasattr(
            torch.ops._attpatt_v100_ops, "bidir_attn_d128_fp16"
        )
    return _has_bidir_attn_d128


def bidir_attn_d128(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float,
) -> torch.Tensor:
    """Volta HMMA.884 varlen bidirectional attention (D=128, MHA+GQA, CG-safe)."""
    if _loaded is None:
        available()
    ensure_prewarmed(query.device)
    if cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
        cu_seqlens = cu_seqlens.to(torch.int32).contiguous()
    torch.ops._attpatt_v100_ops.bidir_attn_d128_fp16(
        query, key, value, output, cu_seqlens, int(max_seqlen), float(scale)
    )
    return output


def bidir_attn_d128_bf16_enabled(device=None) -> bool:
    """True when SM70 native BF16 bidirectional attention (D=128) is enabled."""
    global _has_bidir_attn_d128_bf16
    if os.environ.get("ATTPATT_V100_BIDIR_ATTN", "1") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    from vllm.attpatt_v100.bf16 import v100_bf16_enabled

    if not v100_bf16_enabled((7, 0)):
        return False
    if _has_bidir_attn_d128_bf16 is None:
        _has_bidir_attn_d128_bf16 = hasattr(
            torch.ops._attpatt_v100_ops, "bidir_attn_d128_bf16"
        )
    return _has_bidir_attn_d128_bf16


def bidir_attn_d128_bf16(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float,
) -> torch.Tensor:
    """Volta HMMA.884 native BF16 varlen bidirectional attention (D=128, MHA+GQA)."""
    if _loaded is None:
        available()
    ensure_prewarmed(query.device)
    if cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous():
        cu_seqlens = cu_seqlens.to(torch.int32).contiguous()
    torch.ops._attpatt_v100_ops.bidir_attn_d128_bf16(
        query, key, value, output, cu_seqlens, int(max_seqlen), float(scale)
    )
    return output


def dlm_argmax_conf_enabled(device=None) -> bool:
    """True when SM70 single-pass FP32 DLM argmax+confidence kernel is enabled."""
    global _has_dlm_argmax_conf
    if os.environ.get("ATTPATT_V100_DLM_SCORE", "1") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    if _has_dlm_argmax_conf is None:
        _has_dlm_argmax_conf = hasattr(torch.ops._attpatt_v100_ops, "dlm_argmax_conf")
    return _has_dlm_argmax_conf


def dlm_argmax_conf(
    logits: torch.Tensor, mode: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass FP32 lowest-index argmax + online softmax confidence."""
    if _loaded is None:
        available()
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    return torch.ops._attpatt_v100_ops.dlm_argmax_conf(logits, int(mode))


def dlm_masked_lm_head_enabled(device=None) -> bool:
    """True when SM70 zero-host-sync masked-row lm_head + argmax_conf is enabled."""
    global _has_dlm_masked_lm_head
    if (
        os.environ.get("ATTPATT_V100_DLM_MASKED_LM_HEAD", "1") == "0"
        or os.environ.get("ATTPATT_V100_DLM_SCORE", "1") == "0"
    ):
        return False
    if not (is_sm70(device) and available()):
        return False
    if _has_dlm_masked_lm_head is None:
        _has_dlm_masked_lm_head = hasattr(
            torch.ops._attpatt_v100_ops, "dlm_masked_lm_head_argmax_conf"
        )
    return _has_dlm_masked_lm_head


def _reserve_dlm_lm_head_scratch(
    device, max_rows: int, K: int, V: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cg_err = "attpatt V100 DLM lm_head scratch resized during CUDA graph capture"
    need_h = max(1, max_rows) * K
    key_h, h_buf = _lookup_stream_buf(_dlm_lm_hidden_f16, device, need_h)
    dev = torch.device("cuda", key_h[0])
    if h_buf is None or h_buf.numel() < need_h:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(cg_err)
        if h_buf is not None:
            _retired.append(h_buf)
        h_buf = torch.empty(need_h, dtype=torch.float16, device=dev)
        _dlm_lm_hidden_f16[key_h] = h_buf

    need_r = max(1, max_rows)
    key_src, src_buf = _lookup_stream_buf(_dlm_lm_src_i64, device, need_r)
    if src_buf is None or src_buf.numel() < need_r:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(cg_err)
        if src_buf is not None:
            _retired.append(src_buf)
        src_buf = torch.empty(need_r, dtype=torch.int64, device=dev)
        _dlm_lm_src_i64[key_src] = src_buf

    key_flat, flat_buf = _lookup_stream_buf(_dlm_lm_flat_i64, device, need_r)
    if flat_buf is None or flat_buf.numel() < need_r:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(cg_err)
        if flat_buf is not None:
            _retired.append(flat_buf)
        flat_buf = torch.empty(need_r, dtype=torch.int64, device=dev)
        _dlm_lm_flat_i64[key_flat] = flat_buf

    need_l = max(1, max_rows) * ((V + 127) >> 7) * 4
    key_l, l_buf = _lookup_stream_buf(_dlm_lm_logits_f32, device, need_l)
    if l_buf is None or l_buf.numel() < need_l:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(cg_err)
        if l_buf is not None:
            _retired.append(l_buf)
        l_buf = torch.empty(need_l, dtype=torch.float32, device=dev)
        _dlm_lm_logits_f32[key_l] = l_buf

    key_cnt, cnt_buf = _lookup_stream_buf(_dlm_lm_cnt_i32, device, 1)
    if cnt_buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(cg_err)
        cnt_buf = torch.empty(1, dtype=torch.int32, device=dev)
        _dlm_lm_cnt_i32[key_cnt] = cnt_buf
    return h_buf, src_buf, flat_buf, l_buf, cnt_buf


def dlm_masked_lm_head_argmax_conf(
    hidden_states: torch.Tensor,
    hidden_rows: torch.Tensor,
    flat_idx: torch.Tensor,
    is_masked_flat: torch.Tensor,
    lm_head_weight: torch.Tensor,
    x0_flat: torch.Tensor,
    conf_flat: torch.Tensor,
    org_vocab_size: int,
    mode: int = 0,
) -> None:
    """Zero-host-sync masked-row compaction + FP16->FP32 lm_head + argmax_conf."""
    if _loaded is None:
        available()
    n = hidden_rows.numel()
    if n == 0:
        return
    if not hidden_rows.is_contiguous():
        hidden_rows = hidden_rows.contiguous()
    if not flat_idx.is_contiguous():
        flat_idx = flat_idx.contiguous()
    if not is_masked_flat.is_contiguous():
        is_masked_flat = is_masked_flat.contiguous()
    v, k = lm_head_weight.shape
    h_buf, src_buf, flat_buf, l_buf, cnt_buf = _reserve_dlm_lm_head_scratch(
        hidden_states.device, n, k, v
    )
    torch.ops._attpatt_v100_ops.dlm_masked_lm_head_argmax_conf(
        hidden_states,
        hidden_rows,
        flat_idx,
        is_masked_flat,
        lm_head_weight,
        x0_flat,
        conf_flat,
        h_buf,
        src_buf,
        flat_buf,
        l_buf,
        cnt_buf,
        int(org_vocab_size),
        int(mode),
    )


def qkv_rope_inplace_enabled(device=None) -> bool:
    """True when SM70 zero-SMEM in-place QKV NeoX RoPE is enabled."""
    global _has_qkv_rope_inplace
    if os.environ.get("ATTPATT_V100_FUSED_NORM_ROPE", "1") == "0":
        return False
    if not (is_sm70(device) and available()):
        return False
    if _has_qkv_rope_inplace is None:
        _has_qkv_rope_inplace = hasattr(
            torch.ops._attpatt_v100_ops, "qkv_rope_inplace_fp16"
        )
    return _has_qkv_rope_inplace


def _reset_for_tests() -> None:
    _moe_scratch_i32.clear()
    _bf16_scratch.clear_caches()
    _gemm_ws_f32.clear()
    _attn_scratch_f32.clear()
    _sample_scratch_i32.clear()
    _gdn_ws_f16.clear()
    _gdn_ws_f32.clear()
    _gdn_dec_ws_f32.clear()
    _gdn_dec_done_i32.clear()
    _mla_ws_f32.clear()
    _dlm_lm_hidden_f16.clear()
    _dlm_lm_src_i64.clear()
    _dlm_lm_flat_i64.clear()
    _dlm_lm_logits_f32.clear()
    _dlm_lm_cnt_i32.clear()
    _attn_locked.clear()
    _prewarmed_attn_devs.clear()
    _retired.clear()
