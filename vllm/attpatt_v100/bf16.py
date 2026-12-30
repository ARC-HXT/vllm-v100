# SPDX-License-Identifier: Apache-2.0
"""V100 (sm_70) native BF16 execution via in-place audited FP16 packing.

Provides:
  - `v100_bf16_enabled(device_capability=None)`: runtime switch (default ON on
    sm_70 when `_attpatt_v100_ops` BF16 ops are loaded; `ATTPATT_V100_BF16=0`
    rolls back immediately to FP16).
  - `VoltaBF16LinearMethod`: dedicated `UnquantizedLinearMethod` subclass that
    packs BF16 weights 2B->2B in-place (1.00x VRAM) with lossless round-trip
    audit, replacing `layer.weight.data` with a fail-fast `torch.float16` view
    of the same storage, and routing forward calls to `skinny_gemm_bf16_packed`
    (`1 <= M <= 128`) or `bf16_linear_rowcol` (`M > 128` / unaligned).
  - `pack_weight_parameter_inplace`, `unpack_embedding_weight`, and
    `apply_packed_bf16_linear` / `apply_packed_bf16_linear_f32` for tied
    embeddings, `ParallelLMHead`, and `head_dtype=float32` (DLM / RL).
"""

from __future__ import annotations

import os
import threading
from typing import Any

import torch

from vllm.attpatt_v100 import ops as _v100_ops
from vllm.logger import init_logger

logger = init_logger(__name__)

_OFF_VALUES = frozenset({"0", "false", "no", "off"})

# Single persistent 4B device workspace per GPU reused across load-time packing.
_max_bits_ws: dict[int, torch.Tensor] = {}

_audit_lock = threading.Lock()
_pack_audit: dict[str, Any] = {
    "total_layers": 0,
    "tensor_scaled": 0,
    "row_scaled": 0,
    "total_loss_count": 0,
    "total_elements": 0,
    "layers": [],
}

_ops_registered = False
_ops_reg_lock = threading.Lock()
_attpatt_v100_bf16_linear_op = None
_attpatt_v100_bf16_linear_f32_op = None
_attpatt_v100_bf16_embedding_op = None
_volta_bf16_linear_method_cls: type | None = None


def _is_cap_sm70(cap: Any) -> bool:
    """Return True iff `cap` represents compute capability 7.0 (Volta V100)."""
    if cap is None:
        return False
    if isinstance(cap, tuple):
        return len(cap) == 2 and int(cap[0]) == 7 and int(cap[1]) == 0
    if isinstance(cap, int):
        return cap == 70
    major = getattr(cap, "major", None)
    minor = getattr(cap, "minor", None)
    if major is not None and minor is not None:
        return int(major) == 7 and int(minor) == 0
    return False


def _bf16_ops_available() -> bool:
    """Return True when `_attpatt_v100_ops` with BF16 kernels is loaded."""
    return _v100_ops.available() and hasattr(
        torch.ops._attpatt_v100_ops, "bf16_pack_weight_inplace_auto"
    )


bf16_ops_available = _bf16_ops_available


def v100_bf16_enabled(device_capability: Any = None) -> bool:
    """Return True when native V100 (sm_70) BF16 execution is enabled.

    Args:
        device_capability: Optional explicit capability (`(7, 0)`, `70`, or
            `DeviceCapability`) for unit tests and NVML-only callers that must
            not initialize a CUDA context.

    Returns:
        True on sm_70 when BF16 ops are loaded and `ATTPATT_V100_BF16` is not
        set to a falsy value (`0`, `false`, `no`, `off`).
    """
    raw = os.environ.get("ATTPATT_V100_BF16")
    if raw is not None and raw.strip().lower() in _OFF_VALUES:
        return False
    if device_capability is not None:
        if not _is_cap_sm70(device_capability):
            return False
        return _bf16_ops_available()
    return _v100_ops.is_sm70() and _bf16_ops_available()


def _get_max_bits_ws(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _max_bits_ws.get(idx)
    if ws is None:
        ws = torch.zeros(1, dtype=torch.int32, device=torch.device("cuda", idx))
        _max_bits_ws[idx] = ws
    return ws


def reset_packing_audit() -> None:
    """Reset the global load-time weight packing audit ledger (for tests)."""
    with _audit_lock:
        _pack_audit["total_layers"] = 0
        _pack_audit["tensor_scaled"] = 0
        _pack_audit["row_scaled"] = 0
        _pack_audit["total_loss_count"] = 0
        _pack_audit["total_elements"] = 0
        _pack_audit["layers"] = []


def get_packing_audit_summary() -> dict[str, Any]:
    """Return a snapshot of the load-time BF16->FP16 weight packing audit."""
    with _audit_lock:
        return {
            "total_layers": _pack_audit["total_layers"],
            "tensor_scaled": _pack_audit["tensor_scaled"],
            "row_scaled": _pack_audit["row_scaled"],
            "total_loss_count": _pack_audit["total_loss_count"],
            "total_elements": _pack_audit["total_elements"],
            "layers": list(_pack_audit["layers"]),
        }


def log_packing_audit_summary() -> None:
    """Emit a single-line summary log when any BF16 weights were packed."""
    summary = get_packing_audit_summary()
    if summary["total_layers"] == 0:
        return
    msg = (
        "[attpatt V100 BF16] packed %d layers (%d per-tensor, %d per-row, "
        "total_loss_count=%d, total_elements=%d)"
    )
    if summary["total_loss_count"] > 0:
        logger.warning(
            msg,
            summary["total_layers"],
            summary["tensor_scaled"],
            summary["row_scaled"],
            summary["total_loss_count"],
            summary["total_elements"],
        )
    else:
        logger.info(
            msg,
            summary["total_layers"],
            summary["tensor_scaled"],
            summary["row_scaled"],
            summary["total_loss_count"],
            summary["total_elements"],
        )


def is_packed_bf16_weight(weight: torch.Tensor | None) -> bool:
    """Return True if `weight` has been in-place packed into Volta FP16 format."""
    return weight is not None and bool(getattr(weight, "_volta_bf16_packed", False))


def pack_weight_parameter_inplace(
    weight: torch.nn.Parameter,
    layer_name: str = "",
    target_exp: int = 15,
) -> bool:
    """Pack a 2D CUDA BF16 weight parameter 2B->2B in-place with lossless audit.

    Swaps `weight.data` to a `torch.float16` view of the exact same storage
    (1.00x VRAM, fail-fast against accidental unscaled reads) and attaches
    `_volta_bf16_*` scale metadata directly onto the `Parameter` object so tied
    weights (`embed_tokens.weight` / `lm_head.weight`) share it automatically.

    Args:
        weight: 2D CUDA `torch.bfloat16` Parameter to pack in-place.
        layer_name: Optional module prefix for the audit ledger.
        target_exp: Target FP16 exponent ceiling (default 15).

    Returns:
        True if the parameter is packed (including if already packed).
    """
    if is_packed_bf16_weight(weight):
        return True
    if not (
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.ndim == 2
    ):
        return False
    if not _bf16_ops_available():
        return False

    _ensure_custom_ops_registered()

    if not weight.data.is_contiguous():
        weight.data = weight.data.contiguous()

    ws = _get_max_bits_ws(weight.device)
    ew_i16, is_per_row, loss_count = (
        torch.ops._attpatt_v100_ops.bf16_pack_weight_inplace_auto(
            weight.data, ws, int(target_exp)
        )
    )
    # Same 2-byte storage viewed as FP16 (zero extra VRAM, fail-fast dtype guard).
    weight.data = weight.data.view(torch.float16)
    weight._volta_bf16_packed = True
    weight._volta_bf16_ew_tensor = ew_i16
    if is_per_row == 0:
        ew_scalar = int(ew_i16.item())
        weight._volta_bf16_ew_scalar = ew_scalar
        weight._volta_bf16_ew_rows = None
        exp_min = ew_scalar
        exp_max = ew_scalar
        mode = "per_tensor"
    else:
        weight._volta_bf16_ew_scalar = 0
        weight._volta_bf16_ew_rows = ew_i16
        exp_min = int(ew_i16.min().item()) if ew_i16.numel() > 0 else 0
        exp_max = int(ew_i16.max().item()) if ew_i16.numel() > 0 else 0
        mode = "per_row"

    numel = int(weight.numel())
    loss_i = int(loss_count)
    with _audit_lock:
        _pack_audit["total_layers"] += 1
        if is_per_row == 0:
            _pack_audit["tensor_scaled"] += 1
        else:
            _pack_audit["row_scaled"] += 1
        _pack_audit["total_loss_count"] += loss_i
        _pack_audit["total_elements"] += numel
        _pack_audit["layers"].append(
            {
                "name": layer_name,
                "shape": tuple(weight.shape),
                "mode": mode,
                "exp_range": (exp_min, exp_max),
                "loss_count": loss_i,
            }
        )

    if loss_i > 0:
        logger.warning(
            "[attpatt V100 BF16] layer=%s shape=%s mode=%s exp=[%d,%d] loss_count=%d",
            layer_name or "<unnamed>",
            tuple(weight.shape),
            mode,
            exp_min,
            exp_max,
            loss_i,
        )
    else:
        logger.debug(
            "[attpatt V100 BF16] packed layer=%s shape=%s mode=%s exp=[%d,%d] loss=0",
            layer_name or "<unnamed>",
            tuple(weight.shape),
            mode,
            exp_min,
            exp_max,
        )

    # Pre-reserve skinny_gemm workspace outside any CUDA graph capture.
    if not torch.cuda.is_current_stream_capturing():
        _v100_ops.reserve_gemm_workspace(weight.device)
    return True


def _bf16_linear_impl(
    x: torch.Tensor,
    w16: torch.Tensor,
    ew_rows: torch.Tensor | None,
    ew_scalar: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    n, k = w16.shape
    if k == 0 or n == 0 or x.numel() == 0:
        return torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
            x, w16, ew_rows, int(ew_scalar), bias, 128
        )
    m = x.numel() // k
    if (
        1 <= m <= _v100_ops.GEMM_MAX_M
        and (k & 7) == 0
        and w16.is_contiguous()
        and _v100_ops.is_16b_aligned(w16)
    ):
        x2 = x.view(m, k) if x.is_contiguous() else x.contiguous().view(m, k)
        bias_c = None
        if bias is not None:
            bias_c = bias if bias.is_contiguous() else bias.contiguous()
        if _v100_ops.is_16b_aligned(x2) and (
            bias_c is None or _v100_ops.is_16b_aligned(bias_c)
        ):
            _, ws = _v100_ops._lookup_stream_buf(
                _v100_ops._gemm_ws_f32, x.device, 2_621_952
            )
            if ws is None or ws.numel() < 2_621_952:
                need = _v100_ops.skinny_gemm_workspace_floats(m, n, k)
                _, ws = _v100_ops._lookup_stream_buf(
                    _v100_ops._gemm_ws_f32, x.device, need
                )
                if ws is None or ws.numel() < need:
                    if torch.cuda.is_current_stream_capturing():
                        if need == 0:
                            ws = torch.empty(1, dtype=torch.float32, device=x.device)
                        else:
                            ws = None
                    else:
                        ws = _v100_ops.reserve_gemm_workspace(
                            x.device, max(need, 8 * 1024 * 1024)
                        )
            if ws is not None:
                y = torch.empty(
                    (*x.shape[:-1], n), dtype=torch.bfloat16, device=x.device
                )
                torch.ops._attpatt_v100_ops.skinny_gemm_bf16_packed(
                    x2, w16, ew_rows, int(ew_scalar), bias_c, ws, y.view(m, n)
                )
                return y
    return torch.ops._attpatt_v100_ops.bf16_linear_rowcol(
        x, w16, ew_rows, int(ew_scalar), bias, 128
    )


def _bf16_linear_fake(
    x: torch.Tensor,
    w16: torch.Tensor,
    ew_rows: torch.Tensor | None,
    ew_scalar: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], w16.shape[0]), dtype=torch.bfloat16)


def _bf16_linear_f32_impl(
    x: torch.Tensor,
    w16: torch.Tensor,
    ew_rows: torch.Tensor | None,
    ew_scalar: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return torch.ops._attpatt_v100_ops.bf16_linear_rowcol_f32(
        x, w16, ew_rows, int(ew_scalar), bias, 128
    )


def _bf16_linear_f32_fake(
    x: torch.Tensor,
    w16: torch.Tensor,
    ew_rows: torch.Tensor | None,
    ew_scalar: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], w16.shape[0]), dtype=torch.float32)


def _bf16_embedding_impl(
    w16: torch.Tensor,
    ew_tensor: torch.Tensor,
    indices: torch.Tensor,
    padding_idx: int,
) -> torch.Tensor:
    return torch.ops._attpatt_v100_ops.bf16_unpack_fp16_embedding(
        w16, ew_tensor, indices, int(padding_idx)
    )


def _bf16_embedding_fake(
    w16: torch.Tensor,
    ew_tensor: torch.Tensor,
    indices: torch.Tensor,
    padding_idx: int,
) -> torch.Tensor:
    return w16.new_empty((*indices.shape, w16.shape[1]), dtype=torch.bfloat16)


def _ensure_custom_ops_registered() -> None:
    global _ops_registered
    global _attpatt_v100_bf16_linear_op
    global _attpatt_v100_bf16_linear_f32_op
    global _attpatt_v100_bf16_embedding_op
    if _ops_registered:
        return
    with _ops_reg_lock:
        if _ops_registered:
            return
        from vllm.utils.torch_utils import (
            direct_register_custom_op,
            eager_bypass_custom_op,
        )

        direct_register_custom_op(
            op_name="attpatt_v100_bf16_linear",
            op_func=_bf16_linear_impl,
            fake_impl=_bf16_linear_fake,
        )
        _attpatt_v100_bf16_linear_op = eager_bypass_custom_op(
            "attpatt_v100_bf16_linear", _bf16_linear_impl
        )
        direct_register_custom_op(
            op_name="attpatt_v100_bf16_linear_f32",
            op_func=_bf16_linear_f32_impl,
            fake_impl=_bf16_linear_f32_fake,
        )
        _attpatt_v100_bf16_linear_f32_op = eager_bypass_custom_op(
            "attpatt_v100_bf16_linear_f32", _bf16_linear_f32_impl
        )
        direct_register_custom_op(
            op_name="attpatt_v100_bf16_embedding",
            op_func=_bf16_embedding_impl,
            fake_impl=_bf16_embedding_fake,
        )
        _attpatt_v100_bf16_embedding_op = eager_bypass_custom_op(
            "attpatt_v100_bf16_embedding", _bf16_embedding_impl
        )
        _ops_registered = True


def apply_packed_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply an in-place Volta-packed BF16 weight to `x` (returns BF16)."""
    _ensure_custom_ops_registered()
    ew_rows = getattr(weight, "_volta_bf16_ew_rows", None)
    ew_scalar = int(getattr(weight, "_volta_bf16_ew_scalar", 0))
    if x.dtype != torch.bfloat16:
        orig_dtype = x.dtype
        out = _attpatt_v100_bf16_linear_f32_op(
            x.to(torch.bfloat16), weight, ew_rows, ew_scalar, bias
        )
        return out if orig_dtype == torch.float32 else out.to(orig_dtype)
    if bias is not None and bias.dtype != torch.bfloat16:
        bias = bias.to(torch.bfloat16)
    return _attpatt_v100_bf16_linear_op(x, weight, ew_rows, ew_scalar, bias)


def apply_packed_bf16_linear_f32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply an in-place Volta-packed BF16 weight returning exact FP32 logits."""
    _ensure_custom_ops_registered()
    ew_rows = getattr(weight, "_volta_bf16_ew_rows", None)
    ew_scalar = int(getattr(weight, "_volta_bf16_ew_scalar", 0))
    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    if bias is not None and bias.dtype not in (torch.bfloat16, torch.float32):
        bias = bias.to(torch.float32)
    return _attpatt_v100_bf16_linear_f32_op(x_bf16, weight, ew_rows, ew_scalar, bias)


def unpack_embedding_weight(
    weight: torch.Tensor,
    indices: torch.Tensor,
    padding_idx: int = -1,
) -> torch.Tensor:
    """Lookup rows from a Volta-packed FP16 embedding table as bit-exact BF16."""
    _ensure_custom_ops_registered()
    ew_tensor = getattr(weight, "_volta_bf16_ew_tensor", None)
    if ew_tensor is None:
        raise RuntimeError(
            "Packed BF16 embedding weight is missing _volta_bf16_ew_tensor metadata"
        )
    if indices.dtype not in (torch.int32, torch.int64):
        indices = indices.to(torch.int64)
    return _attpatt_v100_bf16_embedding_op(weight, ew_tensor, indices, int(padding_idx))


def _get_volta_bf16_linear_method_cls() -> type:
    global _volta_bf16_linear_method_cls
    if _volta_bf16_linear_method_cls is not None:
        return _volta_bf16_linear_method_cls

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class VoltaBF16LinearMethod(UnquantizedLinearMethod):
        """Unquantized linear method executing BF16 via Volta FP16 Tensor Cores."""

        supports_pre_processed_weights = True

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            weight = getattr(layer, "weight", None)
            if (
                isinstance(weight, torch.nn.Parameter)
                and weight.is_cuda
                and weight.dtype == torch.bfloat16
                and weight.ndim == 2
                and v100_bf16_enabled()
            ):
                pack_weight_parameter_inplace(
                    weight, layer_name=getattr(layer, "prefix", "")
                )
                return
            super().process_weights_after_loading(layer)

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if is_packed_bf16_weight(layer.weight):
                return apply_packed_bf16_linear(x, layer.weight, bias)
            return super().apply(layer, x, bias)

    _volta_bf16_linear_method_cls = VoltaBF16LinearMethod
    return VoltaBF16LinearMethod


def __getattr__(name: str) -> Any:
    if name == "VoltaBF16LinearMethod":
        return _get_volta_bf16_linear_method_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
