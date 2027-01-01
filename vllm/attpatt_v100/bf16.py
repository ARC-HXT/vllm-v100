# SPDX-License-Identifier: Apache-2.0
"""V100 (sm_70) native BF16 execution via in-place audited FP16 packing."""

import os
import sys
import threading
import weakref
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from vllm.attpatt_v100 import ops as _v100_ops
from vllm.logger import init_logger
from vllm.model_executor.utils import set_weight_attrs

logger = init_logger(__name__)
_OFF_VALUES = frozenset({"0", "false", "no", "off"})
_ON_VALUES = frozenset({"1", "true", "yes", "on"})
_audit_lock = threading.Lock()
_pack_audit_by_key: dict[str, dict[str, Any]] = {}
_pack_audit_dirty = False
_pack_audit: dict[str, Any] = {
    "total_layers": 0,
    "tensor_scaled": 0,
    "row_scaled": 0,
    "total_loss_count": 0,
    "max_abs_err": 0.0,
    "total_elements": 0,
    "layers": [],
}
_ops_reg_lock = threading.Lock()
_ops_registered = False
_bf16_linear_op = _bf16_linear_f32_op = _bf16_embedding_op = None
_bf16_linear_prepacked_op = _bf16_gate_up_act_pack_op = None
_cls_cache: dict[str, type] = {}
_has_bf16_pack_op: bool | None = None
_has_bf16_moe_op: bool | None = None
_has_bf16_fusion_op: bool | None = None
_envs_mod: Any = None
_dist_mod: Any = None
_rms_norm_cls: type | None = None
_gemma_rms_norm_cls: type | None = None
_qkv_linear_cls: type | None = None
_merged_col_linear_cls: type | None = None
_row_linear_cls: type | None = None
_c_skinny_packed: Any = None
_c_skinny_prepacked: Any = None
_c_linear_rowcol: Any = None
_c_linear_rowcol_f32: Any = None
_c_linear_prepacked: Any = None
_c_gate_up_act_pack: Any = None
_c_unpack_emb: Any = None
_c_rmsnorm_pack: Any = None
_c_add_rmsnorm_pack: Any = None


def _ensure_c_ops() -> None:
    global _c_skinny_packed, _c_skinny_prepacked, _c_linear_rowcol
    global _c_linear_rowcol_f32, _c_linear_prepacked, _c_gate_up_act_pack
    global _c_unpack_emb, _c_rmsnorm_pack, _c_add_rmsnorm_pack
    if _c_linear_rowcol is None:
        ns = torch.ops._attpatt_v100_ops
        _c_skinny_packed = ns.skinny_gemm_bf16_packed
        _c_linear_rowcol = ns.bf16_linear_rowcol
        _c_linear_rowcol_f32 = ns.bf16_linear_rowcol_f32
        _c_unpack_emb = ns.bf16_unpack_fp16_embedding
        _c_skinny_prepacked = getattr(ns, "skinny_gemm_bf16_prepacked", None)
        _c_linear_prepacked = getattr(ns, "bf16_linear_prepacked", None)
        _c_gate_up_act_pack = getattr(ns, "bf16_gate_up_act_pack", None)
        _c_rmsnorm_pack = getattr(ns, "bf16_rmsnorm_pack", None)
        _c_add_rmsnorm_pack = getattr(ns, "bf16_add_rmsnorm_pack", None)


def _ensure_norm_refs() -> None:
    global _envs_mod, _rms_norm_cls, _gemma_rms_norm_cls
    if _rms_norm_cls is None:
        from vllm import envs
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm

        _envs_mod = envs
        _rms_norm_cls = RMSNorm
        _gemma_rms_norm_cls = GemmaRMSNorm


def _ensure_linear_refs() -> None:
    global _qkv_linear_cls, _merged_col_linear_cls, _row_linear_cls
    if _qkv_linear_cls is None:
        from vllm.model_executor.layers.linear import (
            MergedColumnParallelLinear,
            QKVParallelLinear,
            RowParallelLinear,
        )

        _qkv_linear_cls = QKVParallelLinear
        _merged_col_linear_cls = MergedColumnParallelLinear
        _row_linear_cls = RowParallelLinear


def _ensure_dist_mod() -> Any:
    global _dist_mod
    if _dist_mod is None:
        import vllm.distributed as dist_mod

        _dist_mod = dist_mod
    return _dist_mod


def _is_cap_sm70(cap: Any) -> bool:
    if cap == (7, 0):
        return True
    if isinstance(cap, tuple):
        return len(cap) == 2 and int(cap[0]) == 7 and int(cap[1]) == 0
    if isinstance(cap, int):
        return cap == 70
    maj, mn = getattr(cap, "major", None), getattr(cap, "minor", None)
    return maj is not None and mn is not None and int(maj) == 7 and int(mn) == 0


def bf16_ops_available() -> bool:
    global _has_bf16_pack_op
    if not _v100_ops.available():
        return False
    if _has_bf16_pack_op is None:
        _has_bf16_pack_op = hasattr(
            torch.ops._attpatt_v100_ops, "bf16_pack_groups_inplace_auto"
        )
    return _has_bf16_pack_op


def bf16_moe_ops_available() -> bool:
    global _has_bf16_moe_op
    if not bf16_ops_available():
        return False
    if _has_bf16_moe_op is None:
        _has_bf16_moe_op = hasattr(
            torch.ops._attpatt_v100_ops, "moe_decode_bf16_packed"
        )
    return _has_bf16_moe_op


def bf16_fusion_ops_available() -> bool:
    global _has_bf16_fusion_op
    if not bf16_ops_available():
        return False
    if _has_bf16_fusion_op is None:
        _has_bf16_fusion_op = hasattr(
            torch.ops._attpatt_v100_ops, "bf16_gate_up_act_pack"
        )
    return _has_bf16_fusion_op


def _warn_if_volta_bf16_conflict() -> None:
    if "volta_bf16._C" in sys.modules or (
        os.environ.get("VOLTA_BF16", "").strip().lower() in _ON_VALUES
    ):
        logger.warning_once(
            "[attpatt V100 BF16] Detected standalone volta_bf16._C or VOLTA_BF16=1 "
            "in the same process; uninstall standalone volta-bf16 or unset VOLTA_BF16 "
            "to avoid aten::mm/addmm/bmm override conflicts."
        )


def v100_bf16_enabled(device_capability: Any = None) -> bool:
    raw = os.environ.get("ATTPATT_V100_BF16")
    if raw is not None and raw.strip().lower() in _OFF_VALUES:
        return False
    is_sm70 = (
        _is_cap_sm70(device_capability)
        if device_capability is not None
        else _v100_ops.is_sm70()
    )
    if not is_sm70:
        return False
    if not bf16_ops_available():
        logger.warning_once(
            "[attpatt V100 BF16] Native SM70 BF16 ops unavailable on V100; "
            "falling back to float16 (set ATTPATT_V100_BF16=0 to silence)."
        )
        return False
    _warn_if_volta_bf16_conflict()
    return True


def sm70_low_prec_dtype_ok(dtype: torch.dtype) -> bool:
    """True for FP16 always, or BF16 when ATTPATT_V100_BF16 is active."""
    if dtype == torch.float16:
        return True
    if dtype == torch.bfloat16:
        return v100_bf16_enabled((7, 0))
    return False


def reset_packing_audit() -> None:
    global _pack_audit_dirty
    with _audit_lock:
        _pack_audit_by_key.clear()
        _pack_audit_dirty = False
        _pack_audit.update(
            total_layers=0,
            tensor_scaled=0,
            row_scaled=0,
            total_loss_count=0,
            max_abs_err=0.0,
            total_elements=0,
            layers=[],
        )


def get_packing_audit_summary() -> dict[str, Any]:
    with _audit_lock:
        return {**_pack_audit, "layers": list(_pack_audit["layers"])}


def _maybe_log_packing_summary() -> None:
    global _pack_audit_dirty
    if not _pack_audit_dirty:
        return
    with _audit_lock:
        if not _pack_audit_dirty:
            return
        _pack_audit_dirty = False
        n = _pack_audit["total_layers"]
        if n <= 0:
            return
        n_c = _pack_audit["tensor_scaled"]
        n_r = _pack_audit["row_scaled"]
        elems_m = _pack_audit["total_elements"] / 1e6
        loss = _pack_audit["total_loss_count"]
        err = _pack_audit["max_abs_err"]
    logger.info(
        "[attpatt V100 BF16] packed %d layers (%d coarse, %d per_row, "
        "%.2fM elems, loss=%d, max_err=%.3e)",
        n,
        n_c,
        n_r,
        elems_m,
        loss,
        err,
    )


def _pack_inplace(
    buf: torch.Tensor,
    coarse: int,
    fine: int,
    name: str,
    mode_c: str,
    mode_f: str,
    target_exp: int = 15,
    layer_key: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    global _pack_audit_dirty
    if not buf.is_contiguous():
        buf = buf.contiguous()
    ws = _v100_ops.get_bf16_pack_ws(buf.device, max(1, coarse))
    ew, is_fine, loss, err = torch.ops._attpatt_v100_ops.bf16_pack_groups_inplace_auto(
        buf, ws, int(coarse), int(fine), int(target_exp)
    )
    fine_b, w16 = bool(is_fine), buf.view(torch.float16)
    emin = int(ew.min().item()) if ew.numel() > 0 else 0
    emax = int(ew.max().item()) if ew.numel() > 0 else 0
    mode, loss_i, err_f = (mode_f if fine_b else mode_c), int(loss), float(err)
    entry = {
        "name": name,
        "shape": tuple(w16.shape),
        "mode": mode,
        "is_fine": fine_b,
        "numel": int(w16.numel()),
        "exp_range": (emin, emax),
        "loss_count": loss_i,
        "max_abs_err": err_f,
    }
    key = layer_key or name or f"<unnamed:{id(buf)}>"
    with _audit_lock:
        _pack_audit_by_key[key] = entry
        vals = list(_pack_audit_by_key.values())
        _pack_audit["total_layers"] = len(vals)
        _pack_audit["row_scaled"] = sum(1 for v in vals if v["is_fine"])
        _pack_audit["tensor_scaled"] = len(vals) - _pack_audit["row_scaled"]
        _pack_audit["total_loss_count"] = sum(v["loss_count"] for v in vals)
        _pack_audit["max_abs_err"] = max((v["max_abs_err"] for v in vals), default=0.0)
        _pack_audit["total_elements"] = sum(v["numel"] for v in vals)
        _pack_audit["layers"] = [
            {k: v for k, v in e.items() if k not in ("is_fine", "numel")} for e in vals
        ]
        _pack_audit_dirty = True
    if loss_i > 0:
        msg = (
            f"[attpatt V100 BF16] layer={name or '<unnamed>'} shape={entry['shape']} "
            f"mode={mode} exp=[{emin},{emax}] loss={loss_i} max_err={err_f:.3e}"
        )
        if os.environ.get("ATTPATT_V100_BF16_STRICT", "").strip().lower() in _ON_VALUES:
            raise RuntimeError(f"{msg} (ATTPATT_V100_BF16_STRICT=1)")
        logger.warning("%s", msg)
    return w16, ew, fine_b


def _dequantize_weight(
    w16: torch.Tensor, ew: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    if ew.device != w16.device:
        ew = ew.to(w16.device)
    if w16.numel() == 0:
        return torch.empty_like(w16, dtype=out_dtype)
    if w16.is_cuda and bf16_ops_available():
        if w16.ndim == 2:
            w2d, ew1, shp = w16, ew, w16.shape
        else:
            e, r, c = w16.shape
            w2d = (w16 if w16.is_contiguous() else w16.contiguous()).view(e * r, c)
            ew1 = (
                ew.unsqueeze(1).expand(e, r).contiguous().view(-1)
                if ew.ndim == 1
                else ew.contiguous().view(-1)
            )
            shp = (e, r, c)
        idx = torch.arange(w2d.shape[0], dtype=torch.int32, device=w16.device)
        out = torch.ops._attpatt_v100_ops.bf16_unpack_fp16_embedding(
            w2d, ew1, idx, -1
        ).view(*shp)
        return out if out_dtype == torch.bfloat16 else out.to(out_dtype)
    exp = ew.to(torch.int32)
    exp_b = (
        (exp if exp.numel() == 1 else exp.unsqueeze(1))
        if w16.ndim == 2
        else exp.view(w16.shape[0], 1 if exp.ndim == 1 else w16.shape[1], 1)
    )
    return torch.ldexp(w16.float(), exp_b).to(out_dtype)


def _bf16_linear_impl(
    x: torch.Tensor,
    w16: torch.Tensor,
    ew_rows: torch.Tensor | None,
    ew_scalar: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    _v100_ops.ensure_prewarmed(x.device)
    if _c_linear_rowcol is None:
        _ensure_c_ops()
    n, k = w16.shape
    if k > 0 and n > 0 and x.numel() > 0:
        m = x.numel() // k
        if (
            1 <= m <= _v100_ops.GEMM_MAX_M
            and (k & 7) == 0
            and w16.is_contiguous()
            and _v100_ops.is_16b_aligned(w16)
        ):
            x2 = x.view(m, k) if x.is_contiguous() else x.contiguous().view(m, k)
            bc = bias if (bias is None or bias.is_contiguous()) else bias.contiguous()
            if _v100_ops.is_16b_aligned(x2) and (
                bc is None or _v100_ops.is_16b_aligned(bc)
            ):
                ws = _v100_ops.get_skinny_gemm_workspace(x.device, m, n, k)
                if ws is not None:
                    y = x.new_empty((*x.shape[:-1], n), dtype=torch.bfloat16)
                    _c_skinny_packed(
                        x2, w16, ew_rows, int(ew_scalar), bc, ws, y.view(m, n)
                    )
                    return y
    return _c_linear_rowcol(x, w16, ew_rows, int(ew_scalar), bias, 256)


def _bf16_linear_f32_impl(
    x: torch.Tensor,
    w16: torch.Tensor,
    ew_rows: torch.Tensor | None,
    ew_scalar: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    _v100_ops.ensure_prewarmed(x.device)
    if _c_linear_rowcol_f32 is None:
        _ensure_c_ops()
    if bias is not None and bias.dtype not in (torch.bfloat16, torch.float32):
        bias = bias.to(torch.float32)
    return _c_linear_rowcol_f32(x, w16, ew_rows, int(ew_scalar), bias, 256)


def _bf16_linear_prepacked_impl(
    x16: torch.Tensor,
    ex: torch.Tensor,
    w16: torch.Tensor,
    ew_rows: torch.Tensor | None,
    ew_scalar: int,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    _v100_ops.ensure_prewarmed(x16.device)
    if _c_linear_prepacked is None:
        _ensure_c_ops()
    n, k = w16.shape
    if k > 0 and n > 0 and x16.numel() > 0:
        m = x16.numel() // k
        if (
            1 <= m <= _v100_ops.GEMM_MAX_M
            and (k & 7) == 0
            and w16.is_contiguous()
            and _v100_ops.is_16b_aligned(w16)
        ):
            x2 = x16.view(m, k) if x16.is_contiguous() else x16.contiguous().view(m, k)
            bc = bias if (bias is None or bias.is_contiguous()) else bias.contiguous()
            if _v100_ops.is_16b_aligned(x2) and (
                bc is None or _v100_ops.is_16b_aligned(bc)
            ):
                ws = _v100_ops.get_skinny_gemm_workspace(x16.device, m, n, k)
                if ws is not None:
                    y = x16.new_empty((*x16.shape[:-1], n), dtype=torch.bfloat16)
                    _c_skinny_prepacked(
                        x2, ex, w16, ew_rows, int(ew_scalar), bc, ws, y.view(m, n)
                    )
                    return y
    return _c_linear_prepacked(x16, ex, w16, ew_rows, int(ew_scalar), bias, 256)


def _bf16_gate_up_act_pack_impl(
    x_bf16: torch.Tensor | None,
    x16_opt: torch.Tensor | None,
    ex_opt: torch.Tensor | None,
    w_gu16: torch.Tensor,
    ew_gu: torch.Tensor | None,
    ew_gu_scalar: int,
    act_type: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _v100_ops.ensure_prewarmed(w_gu16.device)
    if _c_gate_up_act_pack is None:
        _ensure_c_ops()
    return _c_gate_up_act_pack(
        x_bf16, x16_opt, ex_opt, w_gu16, ew_gu, int(ew_gu_scalar), int(act_type), 256
    )


def _bf16_embed_impl(
    w16: torch.Tensor, ew: torch.Tensor, indices: torch.Tensor, padding_idx: int
) -> torch.Tensor:
    if _c_unpack_emb is None:
        _ensure_c_ops()
    return _c_unpack_emb(w16, ew, indices, int(padding_idx))


def _ensure_custom_ops_registered() -> None:
    global _ops_registered, _bf16_linear_op, _bf16_linear_f32_op, _bf16_embedding_op
    global _bf16_linear_prepacked_op, _bf16_gate_up_act_pack_op
    if _ops_registered:
        return
    with _ops_reg_lock:
        if _ops_registered:
            return
        from vllm.utils.torch_utils import (
            direct_register_custom_op,
            eager_bypass_custom_op,
        )

        def _fake_lin(dt: torch.dtype):
            return lambda x, w, er, es, b: x.new_empty(
                (*x.shape[:-1], w.shape[0]), dtype=dt
            )

        def _fake_prepacked(x16, ex, w, er, es, b):
            return x16.new_empty((*x16.shape[:-1], w.shape[0]), dtype=torch.bfloat16)

        def _fake_gu_act_pack(xb, x16, ex, w, er, es, at):
            ref = x16 if x16 is not None else xb
            assert ref is not None
            d = w.shape[0] // 2
            m = ref.numel() // max(1, ref.shape[-1]) if ref.ndim > 1 else 1
            return (
                w.new_empty((*ref.shape[:-1], d), dtype=torch.float16),
                w.new_empty((m,), dtype=torch.int16),
            )

        specs = (
            ("attpatt_v100_bf16_linear", _bf16_linear_impl, _fake_lin(torch.bfloat16)),
            (
                "attpatt_v100_bf16_linear_f32",
                _bf16_linear_f32_impl,
                _fake_lin(torch.float32),
            ),
            (
                "attpatt_v100_bf16_embedding",
                _bf16_embed_impl,
                lambda w, ew, idx, p: w.new_empty(
                    (*idx.shape, w.shape[1]), dtype=torch.bfloat16
                ),
            ),
            (
                "attpatt_v100_bf16_linear_prepacked",
                _bf16_linear_prepacked_impl,
                _fake_prepacked,
            ),
            (
                "attpatt_v100_bf16_gate_up_act_pack",
                _bf16_gate_up_act_pack_impl,
                _fake_gu_act_pack,
            ),
        )
        ops_out = []
        for name, fn, fake in specs:
            direct_register_custom_op(name, fn, fake_impl=fake)
            ops_out.append(eager_bypass_custom_op(name, fn))
        (
            _bf16_linear_op,
            _bf16_linear_f32_op,
            _bf16_embedding_op,
            _bf16_linear_prepacked_op,
            _bf16_gate_up_act_pack_op,
        ) = ops_out
        _ops_registered = True


def _reconcile_reload_exp_buffer(
    layer: torch.nn.Module,
    buf_name: str,
    new_ew: torch.Tensor,
    tied_partner: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Keep layerwise reload copy_() valid if coarse/fine exponent shape changes."""
    from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO

    info = LAYERWISE_INFO.get(layer)
    if info is None or info.kernel_tensors is None:
        return new_ew
    orig_bufs = info.kernel_tensors[1]
    orig_ew = orig_bufs.get(buf_name)
    if orig_ew is None or orig_ew.shape == new_ew.shape:
        return new_ew
    # Fine buffer can absorb a coarse exponent in-place, preserving CUDA graph addr.
    if orig_ew.ndim == 1 and new_ew.numel() == 1:
        return new_ew.expand(orig_ew.shape).contiguous()
    if orig_ew.ndim == 2 and new_ew.ndim == 1 and new_ew.shape[0] == orig_ew.shape[0]:
        return new_ew.unsqueeze(1).expand(orig_ew.shape).contiguous()
    # Coarse buffer cannot hold a fine exponent in-place: swap buffer in reload state.
    orig_bufs[buf_name] = new_ew
    if tied_partner is not None:
        p_info = LAYERWISE_INFO.get(tied_partner)
        if p_info is not None and p_info.kernel_tensors is not None:
            if p_info.kernel_tensors[1].get(buf_name) is orig_ew:
                p_info.kernel_tensors[1][buf_name] = new_ew
        elif getattr(tied_partner, buf_name, None) is orig_ew:
            tied_partner.register_buffer(buf_name, new_ew, persistent=True)
    return new_ew


def _attach_packed_2d(
    layer,
    packed_param: Parameter,
    ew: torch.Tensor,
    tied_partner: torch.nn.Module | None = None,
) -> torch.Tensor:
    ew = _reconcile_reload_exp_buffer(layer, "weight_exp", ew, tied_partner)
    if hasattr(layer, "weight"):
        delattr(layer, "weight")
    layer.register_parameter("weight_packed", packed_param)
    layer.register_buffer("weight_exp", ew, persistent=True)
    return ew


def _pack_2d_layer(
    layer: torch.nn.Module,
    default_pfx: str,
    tied_partner: torch.nn.Module | None = None,
):
    w = getattr(layer, "weight", None)
    if not (
        isinstance(w, Parameter)
        and w.is_cuda
        and w.dtype == torch.bfloat16
        and w.ndim == 2
    ):
        return None
    _ensure_custom_ops_registered()
    n_rows = int(w.shape[0])
    pfx = getattr(layer, "prefix", "") or default_pfx
    lkey = getattr(layer, "prefix", "") or f"id:{id(layer)}"
    w16, ew, _ = _pack_inplace(
        w.data, 1, n_rows, pfx, "per_tensor", "per_row", layer_key=lkey
    )
    # Always allocate fixed per-row shape [N] so layerwise reloads copy in-place
    # without ever changing pointer or launch mode for captured CUDA graphs.
    if n_rows > 0 and ew.numel() != n_rows:
        ew = ew.expand(n_rows).contiguous()
    packed = Parameter(w16, requires_grad=False)
    ew = _attach_packed_2d(layer, packed, ew, tied_partner=tied_partner)
    if not torch.cuda.is_current_stream_capturing():
        _v100_ops.ensure_prewarmed(w16.device)
        _v100_ops.reserve_gemm_workspace(w16.device)
    return packed, ew


def _apply_2d(layer, x, bias=None, *, force_f32: bool = False) -> torch.Tensor:
    if _pack_audit_dirty and not torch.compiler.is_compiling():
        _maybe_log_packing_summary()
    want_f32 = force_f32 or getattr(layer, "out_dtype", None) == torch.float32
    if not hasattr(layer, "weight_packed"):
        if want_f32:
            b = bias.float() if bias is not None else None
            return F.linear(x.float(), layer.weight.float(), b)
        return F.linear(x, layer.weight, bias)
    _ensure_custom_ops_registered()
    w16, ew = layer.weight_packed, layer.weight_exp
    if ew.device != w16.device:
        ew = ew.to(w16.device)
        layer.weight_exp = ew
    if want_f32 or x.dtype != torch.bfloat16:
        out_dt = torch.float32 if want_f32 else x.dtype
        x_in = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        b_in = (
            bias
            if (bias is None or bias.dtype in (torch.bfloat16, torch.float32))
            else bias.to(torch.float32)
        )
        out = _bf16_linear_f32_op(x_in, w16, ew, 0, b_in)
        return out if out_dt == torch.float32 else out.to(out_dt)
    if bias is not None and bias.dtype != torch.bfloat16:
        bias = bias.to(torch.bfloat16)
    return _bf16_linear_op(x, w16, ew, 0, bias)


class _Volta2DMethodMixin:
    supports_pre_processed_weights = False

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del input_size, output_size
        w = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(w, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", w)
        set_weight_attrs(w, extra_weight_attrs)

    def apply(self, layer, x, bias=None) -> torch.Tensor:
        return _apply_2d(layer, x, bias)

    def apply_prepacked(
        self, layer, x16: torch.Tensor, ex: torch.Tensor, bias=None
    ) -> torch.Tensor:
        _ensure_custom_ops_registered()
        w16, ew = layer.weight_packed, layer.weight_exp
        if ew.device != w16.device:
            ew = ew.to(w16.device)
            layer.weight_exp = ew
        if bias is not None and bias.dtype != torch.bfloat16:
            bias = bias.to(torch.bfloat16)
        return _bf16_linear_prepacked_op(x16, ex, w16, ew, 0, bias)

    def apply_f32(self, layer, x, bias=None) -> torch.Tensor:
        return _apply_2d(layer, x, bias, force_f32=True)

    def dequantize_weight(self, layer) -> torch.Tensor:
        if hasattr(layer, "weight_packed"):
            return _dequantize_weight(layer.weight_packed, layer.weight_exp)
        return layer.weight


def _get_linear_method_cls() -> type:
    if "linear" not in _cls_cache:
        from vllm.model_executor.layers.linear import LinearMethodBase

        class VoltaBF16LinearMethod(_Volta2DMethodMixin, LinearMethodBase):
            def create_weights(
                self,
                layer: torch.nn.Module,
                input_size_per_partition: int,
                output_partition_sizes: list[int],
                input_size: int,
                output_size: int,
                params_dtype: torch.dtype,
                **extra_weight_attrs,
            ):
                super().create_weights(
                    layer,
                    input_size_per_partition,
                    output_partition_sizes,
                    input_size,
                    output_size,
                    params_dtype,
                    **extra_weight_attrs,
                )
                if not hasattr(layer, "input_size_per_partition"):
                    layer.input_size_per_partition = input_size_per_partition

            def process_weights_after_loading(self, layer) -> None:
                if (
                    not hasattr(layer, "input_size_per_partition")
                    and hasattr(layer, "input_size")
                ):
                    layer.input_size_per_partition = layer.input_size
                if not getattr(layer, "_cpu_skip_gemm_dispatch", False):
                    _pack_2d_layer(layer, "")

        _cls_cache["linear"] = VoltaBF16LinearMethod
    return _cls_cache["linear"]


def _get_embedding_method_cls() -> type:
    if "embed" not in _cls_cache:
        from vllm.model_executor.layers.quantization.base_config import (
            QuantizeMethodBase,
        )
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        class VoltaBF16EmbeddingMethod(_Volta2DMethodMixin, QuantizeMethodBase):
            def tie_weights(self, layer, embed_tokens):
                layer.weight = embed_tokens.weight
                embed_tokens.quant_method = layer.quant_method
                embed_tokens.use_fused_embedding = False
                layer._volta_bf16_tied_embed = weakref.ref(embed_tokens)
                embed_tokens._volta_bf16_tied_lm_head = weakref.ref(layer)
                return layer

            def process_weights_after_loading(self, layer) -> None:
                orig_w = getattr(layer, "weight", None)
                if orig_w is None:
                    return
                is_lm_head = isinstance(layer, ParallelLMHead)
                ref = getattr(
                    layer,
                    "_volta_bf16_tied_embed"
                    if is_lm_head
                    else "_volta_bf16_tied_lm_head",
                    None,
                )
                partner = ref() if ref is not None else None
                partner_shared = (
                    partner is not None and getattr(partner, "weight", None) is orig_w
                )
                res = _pack_2d_layer(
                    layer,
                    "lm_head" if is_lm_head else "embed_tokens",
                    tied_partner=partner,
                )
                if res is None:
                    return
                packed, ew = res
                if not is_lm_head:
                    layer.use_fused_embedding = False
                if partner_shared and partner is not None:
                    if is_lm_head:
                        partner.use_fused_embedding = False
                    _attach_packed_2d(partner, packed, ew)

            def embedding(self, layer, input_: torch.Tensor) -> torch.Tensor:
                if not hasattr(layer, "weight_packed"):
                    return F.embedding(input_, layer.weight)
                _ensure_custom_ops_registered()
                w16, ew = layer.weight_packed, layer.weight_exp
                if ew.device != w16.device:
                    ew = ew.to(w16.device)
                    layer.weight_exp = ew
                idx = (
                    input_
                    if input_.dtype in (torch.int32, torch.int64)
                    else input_.long()
                )
                return _bf16_embedding_op(w16, ew, idx, -1)

        _cls_cache["embed"] = VoltaBF16EmbeddingMethod
    return _cls_cache["embed"]


def moe_bf16_layer_eligible(
    moe_config: Any, params_dtype: torch.dtype, layer: torch.nn.Module | None = None
) -> bool:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )

    e = int(moe_config.num_local_experts)
    k, ni = int(moe_config.hidden_dim), int(moe_config.intermediate_size_per_partition)
    return (
        params_dtype == torch.bfloat16
        and moe_config.in_dtype == torch.bfloat16
        and 1 <= e <= _v100_ops.MOE_MAX_E
        and k > 0 and ni > 0 and (k % 8) == 0 and (ni % 8) == 0
        and moe_config.activation in (MoEActivation.SILU, MoEActivation.GELU_TANH)
        and not moe_config.has_bias
        and not moe_config.is_lora_enabled
        and not moe_config.moe_parallel_config.enable_eplb
        and moe_config.is_act_and_mul
        and moe_config.activation_format == FusedMoEActivationFormat.Standard
        and (
            layer is None
            or (
                not getattr(layer, "apply_router_weight_on_input", False)
                and getattr(layer, "swiglu_limit", None) is None
                and getattr(layer, "swiglu_alpha", None) is None
                and getattr(layer, "swiglu_beta", None) is None
            )
        )
    )


def _get_moe_experts_cls() -> type:
    if "experts" not in _cls_cache:
        import vllm.model_executor.layers.fused_moe.modular_kernel as mk
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
            TopKWeightAndReduceNoOP,
        )

        class VoltaBF16Experts(mk.FusedMoEExpertsModular):
            def __init__(self, moe_config, quant_config, layer_ref=None):
                super().__init__(moe_config, quant_config)
                self._layer_ref = layer_ref

            activation_format = staticmethod(
                lambda: mk.FusedMoEActivationFormat.Standard
            )
            _supports_current_device = staticmethod(lambda: True)
            _supports_no_act_and_mul = staticmethod(lambda: False)
            _supports_quant_scheme = staticmethod(lambda w, a: w is None and a is None)
            _supports_activation = staticmethod(
                lambda act: act in (MoEActivation.SILU, MoEActivation.GELU_TANH)
            )
            _supports_parallel_config = staticmethod(lambda cfg: not cfg.enable_eplb)

            def workspace_shapes(
                self,
                M: int,
                N: int,
                K: int,
                topk: int,
                global_num_experts: int,
                local_num_experts: int,
                expert_tokens_meta,
                activation,
            ):
                del global_num_experts, local_num_experts, expert_tokens_meta
                return (
                    (M, topk, self.adjust_N_for_activation(N, activation)),
                    (M, topk, K),
                    (M, K),
                )

            def finalize_weight_and_reduce_impl(self):
                return TopKWeightAndReduceNoOP()

            def apply(
                self,
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            ) -> None:
                if (
                    apply_router_weight_on_input or self.post_gemm2_hook is not None
                    or a1q_scale is not None or a2_scale is not None
                    or hidden_states.dtype != torch.bfloat16
                    or output.dtype != torch.bfloat16
                ):
                    raise RuntimeError("VoltaBF16Experts runtime invariant violated")
                layer = self._layer_ref() if self._layer_ref is not None else None
                if layer is None or not hasattr(layer, "w13_weight_exp"):
                    raise RuntimeError("VoltaBF16Experts missing exponent buffers")
                ew1, ew2 = layer.w13_weight_exp, layer.w2_weight_exp
                if ew1.device != w1.device:
                    ew1 = ew1.to(w1.device)
                    layer.w13_weight_exp = ew1
                if ew2.device != w2.device:
                    ew2 = ew2.to(w2.device)
                    layer.w2_weight_exp = ew2
                act_s = getattr(activation, "value", str(activation))
                _v100_ops.moe_decode_bf16(
                    hidden_states, w1, w2, topk_weights, topk_ids,
                    out=output, inter=workspace13, cache3=workspace2,
                    expert_map=expert_map, activation=act_s,
                    ew1_exp=ew1 if ew1.ndim == 1 else None,
                    ew1_rows=ew1 if ew1.ndim == 2 else None,
                    ew2_exp=ew2 if ew2.ndim == 1 else None,
                    ew2_rows=ew2 if ew2.ndim == 2 else None,
                )

        _cls_cache["experts"] = VoltaBF16Experts
    return _cls_cache["experts"]


def _get_moe_method_cls() -> type:
    if "moe" not in _cls_cache:
        from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
        from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
            FusedMoEMethodBase,
        )
        from vllm.model_executor.layers.fused_moe.oracle.base import make_moe_kernel

        class VoltaBF16FusedMoEMethod(FusedMoEMethodBase):
            supports_pre_processed_weights = False

            def __init__(self, moe) -> None:
                super().__init__(moe)
                self.supports_pre_processed_weights = False

            def create_weights(
                self,
                layer,
                num_experts: int,
                hidden_size: int,
                intermediate_size_per_partition: int,
                params_dtype: torch.dtype,
                **extra_weight_attrs,
            ):
                ui = self.moe.intermediate_size_per_partition_unpadded
                uh = self.moe.hidden_dim_unpadded
                assert ui is not None and uh is not None
                inter = intermediate_size_per_partition
                for nm, shp, nel in (
                    (
                        "w13_weight",
                        (num_experts, 2 * inter, hidden_size),
                        num_experts * 2 * ui * uh,
                    ),
                    (
                        "w2_weight",
                        (num_experts, hidden_size, inter),
                        num_experts * uh * ui,
                    ),
                ):
                    p = Parameter(
                        torch.empty(*shp, dtype=params_dtype), requires_grad=False
                    )
                    layer.register_parameter(nm, p)
                    set_weight_attrs(p, extra_weight_attrs)
                    p.weight_loader_numel = nel

            def get_fused_moe_quant_config(self, layer) -> FusedMoEQuantConfig:
                return FusedMoEQuantConfig.make()

            def process_weights_after_loading(self, layer) -> None:
                super().process_weights_after_loading(layer)
                if not (hasattr(layer, "w13_weight") and hasattr(layer, "w2_weight")):
                    return
                pfx = getattr(layer, "layer_name", "")
                e, _, k = (int(x) for x in layer.w13_weight.shape)
                for nm in ("w13_weight", "w2_weight"):
                    w = getattr(layer, nm)
                    r = int(w.shape[1])
                    lkey = f"{pfx or f'id:{id(layer)}'}.{nm}"
                    w16, ew, fine = _pack_inplace(
                        w.data, e, e * r, f"{pfx}.{nm}" if pfx else nm,
                        "moe_per_expert", "moe_per_row", layer_key=lkey,
                    )
                    # Fixed per-row [E, R] shape keeps CUDA Graph addresses & launch
                    # mode invariant across coarse<->fine layerwise weight reloads.
                    ew_2d = (
                        ew.view(e, r)
                        if fine
                        else ew.view(e, 1).expand(e, r).contiguous()
                    )
                    ew_t = _reconcile_reload_exp_buffer(layer, f"{nm}_exp", ew_2d)
                    delattr(layer, nm)
                    layer.register_parameter(
                        f"{nm}_packed", Parameter(w16, requires_grad=False)
                    )
                    layer.register_buffer(f"{nm}_exp", ew_t, persistent=True)
                self.moe_quant_config = self.get_fused_moe_quant_config(layer)
                rt = (
                    layer._expert_routing_tables()
                    if hasattr(layer, "_expert_routing_tables")
                    else None
                )
                self.moe_kernel = make_moe_kernel(
                    self.moe_quant_config, self.moe, _get_moe_experts_cls(),
                    routing_tables=rt, experts_kwargs={"layer_ref": weakref.ref(layer)},
                    experts_log="Using %s MoE backend",
                )
                if self.moe_kernel.fused_experts.post_gemm2_hook is not None:
                    raise RuntimeError("VoltaBF16FusedMoEMethod: no post_gemm2_hook")
                if not torch.cuda.is_current_stream_capturing():
                    dev = layer.w13_weight_packed.device
                    _v100_ops.ensure_prewarmed(dev)
                    max_m = 512
                    try:
                        from vllm.config import get_current_vllm_config_or_none

                        vcfg = get_current_vllm_config_or_none()
                        ccfg = getattr(vcfg, "compilation_config", None)
                        cap = getattr(ccfg, "max_cudagraph_capture_size", None)
                        if isinstance(cap, int) and cap > max_m:
                            max_m = cap
                    except Exception:  # noqa: BLE001
                        pass
                    _v100_ops.reserve_moe_bf16_workspace(
                        dev, max_m=max_m, k=k,
                        topk=int(getattr(layer, "top_k", self.moe.experts_per_token)),
                        e_local=e,
                    )

            def apply(
                self,
                layer,
                x,
                topk_weights,
                topk_ids,
                shared_experts,
                shared_experts_input,
            ):
                assert self.moe_kernel is not None
                return self.moe_kernel.apply(
                    hidden_states=x,
                    w1=layer.w13_weight_packed,
                    w2=layer.w2_weight_packed,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    activation=layer.activation,
                    apply_router_weight_on_input=layer.apply_router_weight_on_input,
                    global_num_experts=layer.global_num_experts,
                    expert_map=layer.expert_map,
                    shared_experts=shared_experts,
                    shared_experts_input=shared_experts_input,
                )

            def dequantize_weight(self, layer):
                w13 = _dequantize_weight(layer.w13_weight_packed, layer.w13_weight_exp)
                w2 = _dequantize_weight(layer.w2_weight_packed, layer.w2_weight_exp)
                return iter([(slice(0, w13.shape[0]), w13, w2)])

        _cls_cache["moe"] = VoltaBF16FusedMoEMethod
    return _cls_cache["moe"]


def _is_lora_enabled() -> bool:
    try:
        from vllm.config import get_current_vllm_config_or_none

        vcfg = get_current_vllm_config_or_none()
        return vcfg is not None and vcfg.lora_config is not None
    except Exception:  # noqa: BLE001
        return False


def is_volta_bf16_method(method: Any) -> bool:
    if method is None:
        return False
    if isinstance(method, _Volta2DMethodMixin):
        return True
    moe_cls = _cls_cache.get("moe")
    return moe_cls is not None and isinstance(method, moe_cls)


def maybe_volta_bf16_linear_method(layer: torch.nn.Module, params_dtype: torch.dtype):
    if (
        params_dtype != torch.bfloat16
        or getattr(layer, "_cpu_skip_gemm_dispatch", False)
        or not v100_bf16_enabled()
    ):
        return None
    return _get_linear_method_cls()()


def maybe_volta_bf16_embedding_method(
    layer: torch.nn.Module, params_dtype: torch.dtype
):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    if (
        params_dtype != torch.bfloat16
        or not isinstance(layer, VocabParallelEmbedding)
        or not v100_bf16_enabled()
    ):
        return None
    pfx = (getattr(layer, "prefix", "") or "").lower()
    # Exclude Gemma-4 / Gemma-3n pure-lookup Per-Layer Embedding (PLE) tables.
    if "per_layer" in pfx:
        return None
    if _is_lora_enabled():
        logger.info_once(
            "[attpatt V100 BF16] LoRA enabled: keeping embedding/lm_head unpacked "
            "(.weight) for LoRA wrappers; Linear layers remain packed."
        )
        return None
    return _get_embedding_method_cls()()


def maybe_volta_bf16_moe_method(
    moe_config: Any, params_dtype: torch.dtype, layer: torch.nn.Module | None = None
):
    if (
        not v100_bf16_enabled()
        or not _v100_ops.moe_bf16_enabled()
        or not bf16_moe_ops_available()
        or not moe_bf16_layer_eligible(moe_config, params_dtype, layer=layer)
    ):
        return None
    return _get_moe_method_cls()(moe_config)


def maybe_replace_unquantized_method(
    layer: torch.nn.Module,
    quant_method: Any,
    params_dtype: torch.dtype,
    *,
    moe_config: Any = None,
) -> Any:
    """Upgrade a resolved Unquantized*Method to native SM70 VoltaBF16 when eligible."""
    cls_name = type(quant_method).__name__
    if cls_name == "UnquantizedLinearMethod":
        return maybe_volta_bf16_linear_method(layer, params_dtype) or quant_method
    if cls_name == "UnquantizedEmbeddingMethod":
        return maybe_volta_bf16_embedding_method(layer, params_dtype) or quant_method
    if cls_name == "UnquantizedFusedMoEMethod" and moe_config is not None:
        return (
            maybe_volta_bf16_moe_method(moe_config, params_dtype, layer=layer)
            or quant_method
        )
    return quant_method


def _has_forward_hooks(mod: Any) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_forward_pre_hooks", None)
    )


def _is_packed_bf16_linear(layer: Any, expected_cls: type) -> bool:
    return (
        type(layer) is expected_cls
        and hasattr(layer, "weight_packed")
        and hasattr(layer, "weight_exp")
        and hasattr(layer.quant_method, "apply_prepacked")
    )


def _norm_layer_pack_eligible(
    norm_layer: Any, x: torch.Tensor, unit_offset: bool
) -> bool:
    if _rms_norm_cls is None:
        _ensure_norm_refs()
    expected_cls = _gemma_rms_norm_cls if unit_offset else _rms_norm_cls
    if type(norm_layer) is not expected_cls:
        return False
    if norm_layer._forward_hooks or norm_layer._forward_pre_hooks:
        return False
    return (
        not _envs_mod.VLLM_BATCH_INVARIANT
        and getattr(norm_layer, "has_weight", True)
        and getattr(norm_layer, "variance_size_override", None) is None
        and norm_layer.weight.dtype == torch.bfloat16
        and norm_layer.weight.device == x.device
        and norm_layer.weight.is_contiguous()
    )


def rmsnorm_pack_bf16(
    norm_layer: Any,
    x: torch.Tensor,
    *,
    unit_offset: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused BF16 RMSNorm + FP16 activation row pack -> (x16, ex)."""
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.stride(1) != 1
        or not _norm_layer_pack_eligible(norm_layer, x, unit_offset)
        or not v100_bf16_enabled((7, 0))
        or not _v100_ops.fused_norm_rope_enabled(x.device)
        or not bf16_fusion_ops_available()
    ):
        return None
    if _c_rmsnorm_pack is None:
        _ensure_c_ops()
    return _c_rmsnorm_pack(
        x, norm_layer.weight, float(norm_layer.variance_epsilon), bool(unit_offset)
    )


def _add_rmsnorm_pack_bf16_inner(
    norm_layer: Any,
    x: torch.Tensor,
    residual: torch.Tensor,
    unit_offset: bool,
    *,
    check_global_gates: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.stride(1) != 1
        or not residual.is_cuda
        or residual.dtype != torch.bfloat16
        or residual.device != x.device
        or residual.shape != x.shape
        or residual.stride(1) != 1
        or (residual.shape[0] > 1 and residual.stride(0) < residual.shape[1])
        or not _norm_layer_pack_eligible(norm_layer, x, unit_offset)
        or not _v100_ops.fused_norm_rope_enabled(x.device)
    ):
        return None
    if check_global_gates and (
        not v100_bf16_enabled((7, 0)) or not bf16_fusion_ops_available()
    ):
        return None
    if _c_add_rmsnorm_pack is None:
        _ensure_c_ops()
    return _c_add_rmsnorm_pack(
        x,
        residual,
        norm_layer.weight,
        float(norm_layer.variance_epsilon),
        bool(unit_offset),
    )


def add_rmsnorm_pack_bf16(
    norm_layer: Any,
    x: torch.Tensor,
    residual: torch.Tensor,
    *,
    unit_offset: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused BF16 in-place residual-add + RMSNorm + FP16 row pack -> (x16, ex)."""
    return _add_rmsnorm_pack_bf16_inner(
        norm_layer, x, residual, unit_offset, check_global_gates=True
    )


def apply_prepacked_column_linear(
    layer: Any, x16: torch.Tensor, ex: torch.Tensor
) -> torch.Tensor:
    """Run ColumnParallelLinear/QKVParallelLinear from prepacked (x16, ex)."""
    bias = layer.bias if not layer.skip_bias_add else None
    output_parallel = layer.quant_method.apply_prepacked(layer, x16, ex, bias)
    if layer.gather_output and layer.tp_size > 1:
        return _ensure_dist_mod().tensor_model_parallel_all_gather(output_parallel)
    return output_parallel


def apply_prepacked_row_linear(
    layer: Any, x16: torch.Tensor, ex: torch.Tensor
) -> torch.Tensor:
    """Run RowParallelLinear from prepacked (x16, ex), preserving TP all-reduce."""
    bias = None if (layer.tp_rank > 0 or layer.skip_bias_add) else layer.bias
    output_parallel = layer.quant_method.apply_prepacked(layer, x16, ex, bias)
    if layer.reduce_results and layer.tp_size > 1:
        return _ensure_dist_mod().tensor_model_parallel_all_reduce(output_parallel)
    return output_parallel


def maybe_bf16_norm_pack_for_qkv(
    norm_layer: Any,
    qkv_proj: Any,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    *,
    unit_offset: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor] | None:
    """Fused (add+)RMSNorm+pack feeding a packed BF16 QKVParallelLinear."""
    if _qkv_linear_cls is None:
        _ensure_linear_refs()
    if not (
        _is_packed_bf16_linear(qkv_proj, _qkv_linear_cls)
        and not qkv_proj.skip_bias_add
        and not _has_forward_hooks(qkv_proj)
    ):
        return None
    if residual is None:
        pre = rmsnorm_pack_bf16(norm_layer, x, unit_offset=unit_offset)
        # Clone x so later in-place add_rmsnorm_pack never mutates inputs_embeds
        # or Eagle3 aux_hidden_states[0].
        return (pre, x.clone()) if pre is not None else None
    pre = add_rmsnorm_pack_bf16(norm_layer, x, residual, unit_offset=unit_offset)
    return (pre, residual) if pre is not None else None


def _mlp_bf16_fusion_eligible(
    gate_up_proj: Any,
    down_proj: Any,
    dev: torch.device,
    act_type: int,
    mlp: Any = None,
) -> bool:
    if _qkv_linear_cls is None:
        _ensure_linear_refs()
    return (
        act_type in (0, 1)
        and v100_bf16_enabled((7, 0))
        and _v100_ops.fused_mlp_enabled(dev)
        and bf16_fusion_ops_available()
        and _is_packed_bf16_linear(gate_up_proj, _merged_col_linear_cls)
        and _is_packed_bf16_linear(down_proj, _row_linear_cls)
        and gate_up_proj.bias is None
        and not gate_up_proj.gather_output
        and down_proj.input_is_parallel
        and not down_proj.skip_bias_add
        and not _has_forward_hooks(gate_up_proj)
        and not _has_forward_hooks(down_proj)
        and (mlp is None or not _has_forward_hooks(mlp))
    )


def _run_bf16_fused_mlp(
    gate_up_proj: Any,
    down_proj: Any,
    x_bf16: torch.Tensor | None,
    x16_opt: torch.Tensor | None,
    ex_opt: torch.Tensor | None,
    act_type: int,
) -> torch.Tensor:
    _ensure_custom_ops_registered()
    w_gu, ew_gu = gate_up_proj.weight_packed, gate_up_proj.weight_exp
    if ew_gu.device != w_gu.device:
        ew_gu = ew_gu.to(w_gu.device)
        gate_up_proj.weight_exp = ew_gu
    mid16, e_mid = _bf16_gate_up_act_pack_op(
        x_bf16, x16_opt, ex_opt, w_gu, ew_gu, 0, int(act_type)
    )
    return apply_prepacked_row_linear(down_proj, mid16, e_mid)


def apply_bf16_fused_mlp(
    gate_up_proj: Any,
    down_proj: Any,
    x: torch.Tensor | None,
    act_type: int,
    *,
    prepacked: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Fused BF16 GateUp+Act+Pack -> prepacked RowParallelLinear down_proj."""
    if prepacked is not None:
        x16_opt, ex_opt = prepacked
        x_bf16 = None
        dev = x16_opt.device
    else:
        if x is None or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim < 2:
            return None
        x_bf16, x16_opt, ex_opt = x, None, None
        dev = x.device

    if not _mlp_bf16_fusion_eligible(gate_up_proj, down_proj, dev, act_type):
        return None
    return _run_bf16_fused_mlp(
        gate_up_proj, down_proj, x_bf16, x16_opt, ex_opt, act_type
    )


def apply_bf16_norm_pack_mlp(
    norm_layer: Any,
    mlp: Any,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    act_type: int = 0,
    *,
    unit_offset: bool = False,
) -> torch.Tensor | None:
    """Fused BF16 add+RMSNorm+pack -> GateUp+Act+Pack -> prepacked down_proj."""
    if residual is None or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    gate_up_proj = getattr(mlp, "gate_up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    if not _mlp_bf16_fusion_eligible(
        gate_up_proj, down_proj, x.device, act_type, mlp=mlp
    ):
        return None
    pre = _add_rmsnorm_pack_bf16_inner(
        norm_layer, x, residual, unit_offset, check_global_gates=False
    )
    if pre is None:
        return None
    return _run_bf16_fused_mlp(gate_up_proj, down_proj, None, pre[0], pre[1], act_type)


def __getattr__(name: str) -> Any:
    mapping = {
        "VoltaBF16LinearMethod": _get_linear_method_cls,
        "VoltaBF16EmbeddingMethod": _get_embedding_method_cls,
        "VoltaBF16FusedMoEMethod": _get_moe_method_cls,
        "VoltaBF16Experts": _get_moe_experts_cls,
    }
    if name in mapping:
        return mapping[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
