# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-Performance Triton-only Attention layer."""

from dataclasses import dataclass, replace
from typing import ClassVar

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import (
    compute_mm_prefix_range_tensor,
    get_num_attention_heads_from_layers,
    set_triton_ptr_range,
    split_decodes_and_prefills as _attpatt_split,
)
from vllm.v1.attention.ops.triton_prefill_attention import context_attention_fwd
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from vllm.v1.attention.ops.triton_unified_attention import (
    MAX_3D_QUERY_LEN,
    unified_attention,
)
import os as _os
_attpatt_v100_decode = None
_attpatt_v100_reserve = None
_attpatt_decode_dims = (128,)
_attpatt_decode_groups = (4,)  # query heads per KV head the decode kernel serves
_attpatt_decode_softcap = False  # whether it applies a logit softcap
if _os.environ.get("ATTPATT_V100_DECODE") == "1":  # attpatt V100 decode patch
    if _os.environ.get("ATTPATT_V100_SPLIT") == "1":  # attpatt V100 decode patch: split-KV kernel
        # auto: precompiled CUDA AOT for G<=4 + Triton Volta HMMA for G>=5;
        # rollback switches: ATTPATT_V100_SPLIT_IMPL=triton or =cuda (legacy JIT)
        _attpatt_split_impl = _os.environ.get("ATTPATT_V100_SPLIT_IMPL", "auto")
        if _attpatt_split_impl == "cuda":
            from vllm.attpatt_v100 import decode_attention_split as _attpatt_split_mod
        elif _attpatt_split_impl == "triton":
            from vllm.attpatt_v100 import decode_attention_triton as _attpatt_split_mod
        else:
            from vllm.attpatt_v100 import ops as _attpatt_split_mod
            if not _attpatt_split_mod.available():
                from vllm.attpatt_v100 import decode_attention_triton as _attpatt_split_mod
        _attpatt_decode_dims = _attpatt_split_mod.SUPPORTED_HEAD_DIMS
        _attpatt_decode_groups = _attpatt_split_mod.SUPPORTED_GROUPS
        _attpatt_decode_softcap = _attpatt_split_mod.SOFTCAP
        _attpatt_load, _attpatt_v100_decode = _attpatt_split_mod._load, _attpatt_split_mod.decode_attention
        _attpatt_v100_reserve = _attpatt_split_mod.reserve
    else:
        from vllm.attpatt_v100.decode_attention import _load as _attpatt_load, decode_attention as _attpatt_v100_decode
    _attpatt_load()  # build / load the extension now, never inside CUDA graph capture
_attpatt_mixed = _attpatt_v100_decode is not None and _os.environ.get("ATTPATT_V100_MIXED") == "1"  # attpatt V100 mixed-batch patch
# attpatt V100 prefill patch: prefill rows of mixed / prefill batches on tensor cores; 1 = 1Cat flash-attention-v100
# paged prefill kernel (JIT), 2 = torch cutlass memory-efficient attention on gathered KV; needs the mixed-batch patch
_attpatt_prefill = None
_attpatt_prefill_kind = None  # "flash" (1) or "cutlass" (2): which geometries it serves, vllm/attpatt_v100/dispatch.py
_attpatt_encoder_prefill = None  # bidirectional encoder attention (LLaDA / Dream DLM) on sm70 cutlass tensor cores
_attpatt_splitd_available = lambda: False  # noqa: E731 - D256 Split-D prefill: only with the cutlass prefill (2)
if _os.environ.get("ATTPATT_V100_PREFILL") == "2":
    from vllm.attpatt_v100.prefill_attention import encoder_attention as _attpatt_encoder_prefill
if _attpatt_mixed and _os.environ.get("ATTPATT_V100_PREFILL") == "1":
    from vllm.attpatt_v100.fa_v100_prefill import _load as _attpatt_prefill_load, prefill_attention as _attpatt_prefill
    _attpatt_prefill_load()  # build / load the extension now, never inside CUDA graph capture
    _attpatt_prefill_kind = "flash"
elif _attpatt_mixed and _os.environ.get("ATTPATT_V100_PREFILL") == "2":
    from vllm.attpatt_v100.prefill_attention import prefill_attention as _attpatt_prefill
    from vllm.attpatt_v100.prefill_attention import splitd_available as _attpatt_splitd_available
    _attpatt_prefill_kind = "cutlass"
from vllm.attpatt_v100 import dispatch as _attpatt_dispatch  # pure rules, no CUDA; used only with the patches on
try:
    from vllm.attpatt_v100 import ops as _attpatt_ops_mod
except Exception:  # noqa: BLE001
    _attpatt_ops_mod = None


def _attpatt_is_sm70_cuda(t: torch.Tensor) -> bool:
    """Return True iff `t` resides on an SM70 (V100) CUDA device."""
    return (
        _attpatt_ops_mod is not None
        and t.is_cuda
        and _attpatt_ops_mod.is_sm70(t.device)
    )


def _attn_layout_ok(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
) -> bool:
    """Return True when Q/KV/O satisfy SM70 16B alignment and 8-element strides."""
    align_fn = (
        _attpatt_ops_mod.is_16b_aligned
        if _attpatt_ops_mod is not None
        else (lambda t: torch.compiler.is_compiling() or (t.data_ptr() & 15) == 0)
    )
    return (
        query.stride(2) == 1
        and key_cache.stride(3) == 1
        and value_cache.stride(3) == 1
        and output.stride(2) == 1
        and (
            (
                query.stride(0)
                | query.stride(1)
                | key_cache.stride(0)
                | key_cache.stride(1)
                | key_cache.stride(2)
                | value_cache.stride(0)
                | value_cache.stride(1)
                | value_cache.stride(2)
                | output.stride(0)
                | output.stride(1)
            )
            & 7
        )
        == 0
        and align_fn(query)
        and align_fn(key_cache)
        and align_fn(value_cache)
        and align_fn(output)
    )
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
    is_quantized_kv_cache,
)

logger = init_logger(__name__)


# constants
MIN_LAUNCH_GRID_SIZE_2D = 128  # Minimum launch grid size of 2D kernel
NUM_PAR_SOFTMAX_SEGMENTS = 16  # Number of parallel tiled softmax segments


@dataclass
class TritonAttentionMetadata:
    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    seq_threshold_3D: int
    num_par_softmax_segments: int
    softmax_segm_output: torch.Tensor
    softmax_segm_max: torch.Tensor
    softmax_segm_expsum: torch.Tensor

    causal: bool | torch.Tensor

    # Optional aot scheduling
    scheduler_metadata: torch.Tensor | None = None
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None = None
    mm_prefix_range_tensor: torch.Tensor | None = None
    rswa_prefix_lens: torch.Tensor | None = None
    rswa_window: int | None = None


def _attpatt_decode_geometries(
    vllm_config,
    layer_names,
    num_heads_q,
    num_heads_kv,
    head_dim,
    *,
    decode_dims=None,
    decode_groups=None,
    decode_softcap=None,
):
    """(q heads, KV heads, head dim) of every layer of a cache group the V100 decode kernel serves (dispatch.decode_ok
    with the layer's window, softcap, alibi, sinks and chunking), deduplicated; layers that cannot be looked up are
    taken with the group's geometry"""
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention import Attention
    dims = _attpatt_decode_dims if decode_dims is None else decode_dims
    groups = _attpatt_decode_groups if decode_groups is None else decode_groups
    softcap_ok = _attpatt_decode_softcap if decode_softcap is None else decode_softcap
    try:
        layers = get_layers_from_vllm_config(vllm_config, Attention, layer_names)
    except Exception:  # noqa: BLE001 - no layer objects (e.g. a builder created without a model)
        layers = {}
    out = set()
    for name in layer_names:
        impl = getattr(layers.get(name), "impl", None)
        if not isinstance(impl, TritonAttentionImpl):
            impl = None
        hq = impl.num_heads if impl is not None else num_heads_q
        hkv = impl.num_kv_heads if impl is not None else num_heads_kv
        hd = impl.head_size if impl is not None else head_dim
        if _attpatt_dispatch.decode_ok(
                num_q_heads=hq, num_kv_heads=hkv, head_dim=hd,
                sliding_window=tuple(impl.sliding_window) if impl is not None else (-1, -1),
                softcap=impl.logits_soft_cap if impl is not None else 0,
                alibi=impl is not None and impl.alibi_slopes is not None,
                sinks=impl is not None and impl.sinks is not None, decode_dims=dims,
                split_kernel=True, chunk_lookback=impl.chunk_lookback if impl is not None else -1,
                decode_groups=groups, decode_softcap=softcap_ok):
            out.add((hq, hkv, hd))
    return sorted(out)


class TritonAttentionMetadataBuilder(AttentionMetadataBuilder[TritonAttentionMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS
    # Step-dependent fields reference persistent input buffers directly.
    supports_draft_decode_metadata_update = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        self.block_size = kv_cache_spec.block_size
        self._attpatt_bf16_mixed = False
        # attpatt V100 prefill patch: the host lengths (seq_lens_cpu_upper_bound) are exact only without speculative
        # decoding (gpu/model_runner.py: num_computed_tokens_np is an upper bound when drafts can be rejected)
        self._attpatt_prefill_ok = _attpatt_prefill is not None and vllm_config.speculative_config is None
        self._attpatt_encoder_prefill_ok = _attpatt_encoder_prefill is not None

        model_config = vllm_config.model_config
        # Compatible with models with non-uniform per-layer head counts.
        self.num_heads_q = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or model_config.get_num_attention_heads(vllm_config.parallel_config)
        # Each cache group has its own geometry. A model-level maximum (e.g.
        # Gemma4's D512 full attention alongside D256 sliding attention) must
        # not determine another group's buffers or its split-kernel eligibility.
        self.num_heads_kv = kv_cache_spec.num_kv_heads
        self.headdim = kv_cache_spec.head_size
        if _attpatt_v100_reserve is not None:
            # split-KV kernel: build every head dim this group's decode layers run on it and reserve their scratch,
            # before CUDA graph capture (a cache group can mix sliding / full layers, softcap on / off; one build per
            # head dim holds every G template with and without softcap, vllm/attpatt_v100/decode_attention_split.py)
            for hq, hkv, hd in _attpatt_decode_geometries(vllm_config, layer_names, self.num_heads_q,
                                                          self.num_heads_kv, self.headdim):
                _attpatt_v100_reserve(device, vllm_config.scheduler_config.max_num_seqs, hq,
                                      model_config.max_model_len, self.block_size, head_dim=hd, num_kv_heads=hkv)
        if _attpatt_ops_mod is not None and device.type == "cuda":
            if _attpatt_ops_mod.is_sm70(device) and _attpatt_ops_mod.available():
                _attpatt_ops_mod.prewarm_attn_carveouts(device)
                from vllm.attpatt_v100.bf16 import v100_bf16_enabled

                if (
                    v100_bf16_enabled((7, 0))
                    and hasattr(torch.ops._attpatt_v100_ops, "decode_attn_bf16")
                    and (
                        kv_cache_spec.dtype == torch.bfloat16
                        or model_config.dtype == torch.bfloat16
                    )
                ):
                    if _os.environ.get("ATTPATT_V100_MIXED") != "0":
                        self._attpatt_bf16_mixed = True
                    bf16_max_rows = max(
                        vllm_config.scheduler_config.max_num_seqs,
                        vllm_config.compilation_config.max_cudagraph_capture_size or 0,
                    )
                    for hq, hkv, hd in _attpatt_decode_geometries(
                        vllm_config,
                        layer_names,
                        self.num_heads_q,
                        self.num_heads_kv,
                        self.headdim,
                        decode_dims=_attpatt_ops_mod.CUDA_AOT_HEAD_DIMS,
                        decode_groups=_attpatt_ops_mod.CUDA_AOT_MAX_GROUPS,
                        decode_softcap=True,
                    ):
                        _attpatt_ops_mod.reserve_cuda_decode_scratch(
                            device,
                            bf16_max_rows,
                            hq,
                            head_dim=hd,
                            num_kv_heads=hkv,
                        )
        if _attpatt_mixed or self._attpatt_bf16_mixed:
            self._init_reorder_batch_threshold(1)

        # Check if CUDA Graphs are enabled for decode
        self.decode_cudagraph_enabled = (
            self.vllm_config.compilation_config.cudagraph_mode
            in (
                CUDAGraphMode.FULL_AND_PIECEWISE,
                CUDAGraphMode.FULL_DECODE_ONLY,
                CUDAGraphMode.FULL,
            )
        )

        # The launch grid for the 2D kernel is defined as (num_q_blocks, num_heads_kv).
        # A lower bound for num_q_blocks is the number of sequences.
        # To ensure the minimum launch grid size is achieved, the number of sequences
        # must be at least equal to the threshold below.
        # If this threshold is not reached (i.e., the batch size is not large enough),
        # the 3D kernel will be selected instead.
        self.seq_threshold_3D = MIN_LAUNCH_GRID_SIZE_2D // self.num_heads_kv

        # Modify the threshold if needed.
        if self.decode_cudagraph_enabled:
            capture_sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes
            assert capture_sizes, "CUDA Graphs enabled but no capture sizes specified."

            # Select the CUDA Graph capture size closest to self.seq_threshold_3D
            # as threshold. This ensures that each captured graph covers the
            # correct execution path.
            self.seq_threshold_3D = min(
                capture_sizes,
                key=lambda x: abs(x - self.seq_threshold_3D),
            )

        self.num_par_softmax_segments = NUM_PAR_SOFTMAX_SEGMENTS
        # On SM120, batches whose 16-segment decode grid under-fills the SMs use
        # 64. This counts requests, not Q blocks, on purpose: for 1..11 verify
        # requests (K=3/5, 8 q / 1 KV head, 2k-128k context) 64 segments were
        # faster or within 6% at 2k, and 1.1-3.6x faster from 8k up.
        self.max_seqs_64_segments = 0
        if current_platform.is_cuda() and current_platform.is_device_capability(
            (12, 0)
        ):
            self.max_seqs_64_segments = (current_platform.num_compute_units() - 1) // (
                NUM_PAR_SOFTMAX_SEGMENTS * self.num_heads_kv
            )
        headdim_padded = next_power_of_2(self.headdim)
        max_query_len_3d = 1
        speculative_config = vllm_config.speculative_config
        # The INT4 launcher runs multi-query batches in 2D only.
        if (
            speculative_config is not None
            and kv_cache_spec.kv_quant_mode != KVQuantMode.INT4_PER_TOKEN_HEAD
        ):
            num_speculative_tokens = speculative_config.num_speculative_tokens or 0
            query_len = 1 + num_speculative_tokens * (
                2 if speculative_config.speculator_config.parallel_drafting else 1
            )
            max_query_len_3d = min(query_len, MAX_3D_QUERY_LEN)
        # Scratch is indexed by query token, including verification tokens.
        max_num_seqs_3d = min(
            self.seq_threshold_3D, vllm_config.scheduler_config.max_num_seqs
        )
        max_num_tokens_3d = max_num_seqs_3d * max_query_len_3d
        if self.max_seqs_64_segments > 0:
            self.num_par_softmax_segments = 64
            # build() reuses this scratch at 16 segments with proportionally more rows.
            max_num_tokens_3d = max(
                min(self.max_seqs_64_segments, max_num_seqs_3d) * max_query_len_3d,
                cdiv(
                    max_num_tokens_3d,
                    self.num_par_softmax_segments // NUM_PAR_SOFTMAX_SEGMENTS,
                ),
            )
        self.softmax_segm_output = torch.empty(
            (
                max_num_tokens_3d,
                self.num_heads_q,
                self.num_par_softmax_segments,
                headdim_padded,
            ),
            dtype=torch.float32,
            device=device,
        )
        self.softmax_segm_max = torch.empty(
            (max_num_tokens_3d, self.num_heads_q, self.num_par_softmax_segments),
            dtype=torch.float32,
            device=device,
        )
        self.softmax_segm_expsum = torch.empty(
            (max_num_tokens_3d, self.num_heads_q, self.num_par_softmax_segments),
            dtype=torch.float32,
            device=device,
        )
        self.rswa_window = model_config.rswa_window
        # R-SWA restages prefix lengths in build(), which the no-op
        # update_draft_decode_metadata() does not refresh.
        self.supports_draft_decode_metadata_update = self.rswa_window is None
        self.persistent_rswa_prefix_lens: torch.Tensor | None = None
        if self.rswa_window is not None:
            self.persistent_rswa_prefix_lens = torch.empty(
                vllm_config.scheduler_config.max_num_seqs,
                dtype=torch.int32,
                device=device,
            )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> TritonAttentionMetadata:
        attn_metadata = self.build(0, common_attn_metadata)
        # When doing full graph capture, setting seq_lens to
        # max_model_len will cause graph capture to be extremely
        # slow, so here we set it to 1.
        attn_metadata.seq_lens.fill_(1)
        return attn_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> TritonAttentionMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len

        max_seq_len = common_attn_metadata.max_seq_len
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping

        attn_metadata = TritonAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=query_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            block_table=block_table_tensor,
            slot_mapping=slot_mapping,
            causal=common_attn_metadata.causal,
            seq_threshold_3D=self.seq_threshold_3D,
            num_par_softmax_segments=self.num_par_softmax_segments,
            softmax_segm_output=self.softmax_segm_output,
            softmax_segm_max=self.softmax_segm_max,
            softmax_segm_expsum=self.softmax_segm_expsum,
        )
        if self.max_seqs_64_segments > 0 and (
            self.max_seqs_64_segments < seq_lens.shape[0]
            or self.softmax_segm_max.shape[0] < num_actual_tokens
        ):
            # The 16-segment grid fills the SMs, or the 64-segment rows cannot
            # hold every query token: same scratch, 16-segment layout.
            segments = NUM_PAR_SOFTMAX_SEGMENTS
            attn_metadata.num_par_softmax_segments = segments
            attn_metadata.softmax_segm_output = self.softmax_segm_output.view(
                -1, self.num_heads_q, segments, self.softmax_segm_output.shape[-1]
            )
            attn_metadata.softmax_segm_max = self.softmax_segm_max.view(
                -1, self.num_heads_q, segments
            )
            attn_metadata.softmax_segm_expsum = self.softmax_segm_expsum.view(
                -1, self.num_heads_q, segments
            )

        mm_ranges = common_attn_metadata.mm_req_doc_ranges
        if mm_ranges is not None:
            attn_metadata.mm_prefix_range = mm_ranges
            attn_metadata.mm_prefix_range_tensor = compute_mm_prefix_range_tensor(
                mm_ranges, num_reqs, seq_lens.device
            )

        rswa_prefix_lens = common_attn_metadata.rswa_prefix_lens
        if self.rswa_window is not None and rswa_prefix_lens is not None:
            assert self.persistent_rswa_prefix_lens is not None
            rswa_prefix_lens = rswa_prefix_lens.to(
                device=self.device, dtype=torch.int32, non_blocking=True
            )
            persistent_prefix_lens = self.persistent_rswa_prefix_lens[:num_reqs]
            persistent_prefix_lens.copy_(rswa_prefix_lens[:num_reqs])
            attn_metadata.rswa_prefix_lens = persistent_prefix_lens
            attn_metadata.rswa_window = self.rswa_window

        # attpatt V100 mixed-batch patch: number of leading decode requests (query length 1)
        attn_metadata.attpatt_num_decodes = (
            _attpatt_split(common_attn_metadata, 1)[0]
            if (_attpatt_mixed or self._attpatt_bf16_mixed)
            else 0
        )
        if self._attpatt_prefill_ok or self._attpatt_encoder_prefill_ok:  # attpatt V100 prefill / encoder patches
            attn_metadata.attpatt_qsl_cpu = common_attn_metadata.query_start_loc_cpu
            attn_metadata.attpatt_seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        return attn_metadata

    def update_draft_decode_metadata(self, _metadata: TritonAttentionMetadata) -> None:
        pass


class TritonAttentionBackend(AttentionBackend):
    @classmethod
    def customize_spec(cls, spec: "AttentionSpec") -> "AttentionSpec":
        """Per-token-head modes pack inline fp32 scales after each head's
        data, so the content is (data + one scale) per K/V side."""
        mode = spec.kv_quant_mode
        if spec.state_content_bytes is not None or not mode.is_per_token_head:
            return spec
        hs_k, hs_v = spec.head_size, spec.head_size_v
        if mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
            hs_k, hs_v = hs_k // 2, hs_v // 2
        scale_bytes = get_dtype_size(torch.float32)
        content = (hs_k + hs_v) * get_dtype_size(spec.dtype) + 2 * scale_bytes
        return replace(spec, state_content_bytes=content)

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
        "int4_per_token_head",
        "int8_per_token_head",
        "fp8_per_token_head",
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        if block_size is None:
            return True
        return block_size % 16 == 0

    forward_includes_kv_cache_update: bool = False

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN"

    @classmethod
    def supports_rswa(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type["TritonAttentionImpl"]:
        return TritonAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["TritonAttentionMetadataBuilder"]:
        return TritonAttentionMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size >= 32

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """TritonAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True


class TritonAttentionImpl(AttentionImpl):
    # Per-token-head quant: scale views carved from inline head padding.
    _k_scale_cache: torch.Tensor | None = None
    _v_scale_cache: torch.Tensor | None = None

    def _ensure_scale_caches(self, kv_cache: torch.Tensor) -> None:
        """Extract per-head scale views from the padded content dimension.

        The KV cache is packed as logical shape
        ``(num_blocks, nkv, block_size, 2 * (hs + pad))`` where
        ``pad = sizeof(float32) / sizeof(cache_dtype)``.  The content dim holds
        ``[K(hs) | K_scale(pad) | V(hs) | V_scale(pad)]`` per (head, slot); the
        last ``pad`` elements of each half hold one float32 scale.  We create
        strided float32 views over those bytes.  ``kv_cache`` must be the
        packed logical tensor (call before any transpose), but may have HND or
        NHD physical strides.

        Scale shape: ``(num_blocks, block_size, num_kv_heads)``
        """
        if self._k_scale_cache is not None:
            return
        from vllm.utils.torch_utils import get_dtype_size

        num_blocks, nkv, block_size, content = kv_cache.shape
        dtype_sz = kv_cache.element_size()
        scale_pad = get_dtype_size(torch.float32) // dtype_sz  # e.g. 4
        padded_hs = content // 2
        hs = padded_hs - scale_pad

        raw = kv_cache.untyped_storage()
        base_f32 = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(
            raw
        )

        def to_f32_units(elements: int) -> int:
            nbytes = elements * dtype_sz
            assert nbytes % 4 == 0
            return nbytes // 4

        # Actual strides (in float32 units) from the tensor. The logical cache
        # may be physically NHD, so do not assume C-contiguous HND layout.
        strides = kv_cache.stride()
        block_f32 = to_f32_units(strides[0])
        head_f32 = to_f32_units(strides[1])
        slot_f32 = to_f32_units(strides[2])
        # Scale sits at byte offset hs within each (K, then V) content half.
        base_off_f32 = to_f32_units(kv_cache.storage_offset())
        k_scale_off_f32 = base_off_f32 + to_f32_units(hs)
        v_scale_off_f32 = base_off_f32 + to_f32_units(padded_hs + hs)

        # Not initialized: each scale is written with its token before any
        # unmasked read, and an extensible KV cache backs only a prefix of
        # num_blocks during warmup.
        # K scales (first content half)
        self._k_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(block_f32, slot_f32, head_f32),
            storage_offset=k_scale_off_f32,
        )

        # V scales (second content half)
        self._v_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(block_f32, slot_f32, head_f32),
            storage_offset=v_scale_off_f32,
        )
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, self._k_scale_cache, self._v_scale_cache)

    def fused_output_quant_supported(self, quant_key: QuantKey):
        return quant_key == kFp8StaticTensorSym

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: int | None = None,
        sinks: torch.Tensor | None = None,
        use_alibi_sqrt: bool = False,
        chunk_lookback: int = -1,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if current_platform.is_cuda():
            cap = current_platform.get_device_capability()
            cap_str = cap.as_version_str() if cap is not None else "unknown"
            dev = current_platform.get_device_name()
            if self.kv_cache_dtype.startswith("fp8") and not (
                current_platform.has_device_capability(89)
            ):
                suggested = (
                    "float16" if (cap is None or cap.to_int() < 80) else "bfloat16"
                )
                raise ValueError(
                    f"FP8 KV cache is not supported by the Triton attention backend "
                    f"on {dev} (compute capability {cap_str}); native FP8 (fp8e4nv) "
                    f"requires SM89+. Re-run with --kv-cache-dtype {suggested}."
                )
            if self.kv_cache_dtype == "bfloat16":
                from vllm.attpatt_v100.bf16 import v100_bf16_enabled

                if not (
                    current_platform.has_device_capability(80)
                    or v100_bf16_enabled(cap)
                ):
                    raise ValueError(
                        f"bfloat16 KV cache is not supported on {dev} (compute capability "
                        f"{cap_str}); bfloat16 requires SM80+. Re-run with "
                        f"--kv-cache-dtype float16."
                    )
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        self.fp8_dtype = current_platform.fp8_dtype()

        self.sinks = sinks
        if sinks is not None:
            assert sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                f"heads in the layer. Sinks shape: {sinks.shape}, "
                f"num_heads: {num_heads}."
            )
        self.use_alibi_sqrt = use_alibi_sqrt
        self.chunk_lookback = chunk_lookback
        self.supports_quant_query_input = current_platform.is_cuda()
        if current_platform.is_rocm():
            # Enable GPUs with fp8 MMA support
            from vllm.platforms.rocm import on_gfx11, on_gfx90a

            self.supports_quant_query_input = not (on_gfx90a() or on_gfx11())

        self._kv_quant_mode = get_kv_quant_mode(kv_cache_dtype)
        self._is_per_token_head_quant = self._kv_quant_mode.is_per_token_head

        # Enable tensor descriptors for Q/K/V load/store on platforms that
        # benefit from HW 2D block reads (Intel XPU).  The dead branch
        # is eliminated at Triton compile time, so other platforms see
        # zero cost when TD is off.
        #
        # ``VLLM_TRITON_USE_TD`` is tri-state:
        #   - unset (None): auto-select (TD on for XPU, off elsewhere),
        #   - ``1``: force TD on regardless of platform,
        #   - ``0``: force TD off regardless of platform (useful for A/B).
        td_override = envs.VLLM_TRITON_USE_TD
        if td_override is None:
            self.use_td = current_platform.is_xpu()
        else:
            self.use_td = td_override
        self._set_kv_ptr_range = current_platform.is_rocm()
        self._is_quantized_kv = is_quantized_kv_cache(self.kv_cache_dtype)
        from vllm.attpatt_v100.bf16 import v100_bf16_enabled as _v100_bf16_enabled

        self._use_sm70_bf16_decode = (
            _attpatt_ops_mod is not None
            and _v100_bf16_enabled()
            and hasattr(torch.ops._attpatt_v100_ops, "decode_attn_bf16")
        )
        self._use_sm70_kv_cache_update = (
            _attpatt_ops_mod is not None
            and not self._is_per_token_head_quant
            and not self._is_quantized_kv
            and (
                self.kv_cache_dtype in ("auto", "float16")
                or (self.kv_cache_dtype == "bfloat16" and self._use_sm70_bf16_decode)
            )
            and (self.head_size & 7) == 0
            and _attpatt_ops_mod.reshape_and_cache_enabled()
        )
        self._attpatt_sw_full = (
            _attpatt_ops_mod is not None and _attpatt_ops_mod.sw_prefill_full_enabled()
        )
        self._attpatt_sw_en = (
            _attpatt_ops_mod is not None and _attpatt_ops_mod.sw_prefill_enabled()
        )
        self._attpatt_sw_bf16_en = (
            _attpatt_ops_mod is not None and _attpatt_ops_mod.sw_prefill_bf16_enabled()
        )
        self._attpatt_bidir_d128 = (
            _attpatt_ops_mod is not None
            and self.head_size == 128
            and _attpatt_ops_mod.bidir_attn_d128_enabled()
        )
        self._attpatt_bidir_d128_bf16 = (
            _attpatt_ops_mod is not None
            and self.head_size == 128
            and _attpatt_ops_mod.bidir_attn_d128_bf16_enabled()
        )
        self._kv_view_cache: (
            tuple[torch.Tensor, int, tuple[int, ...], torch.Tensor, torch.Tensor] | None
        ) = None

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with Paged Attention impl. in Triton.

        Args:
            layer: The attention layer, providing the q/k/v quantization scales.
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, num_kv_heads, block_size, 2 * head_size]
            attn_metadata: Metadata for attention.
            output: Tensor that the attention result is written into.
            output_scale: Scale for fused output quantization.
            output_block_scale: Block scale for fused output quantization;
                not supported by this backend.

        Returns:
            shape = [num_tokens, num_heads * head_size]

        """
        if output_block_scale is not None:
            raise NotImplementedError(
                "fused block_scale output quantization is not yet supported"
                " for TritonAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        num_actual_tokens = attn_metadata.num_actual_tokens

        # Handle encoder attention differently - no KV cache needed
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
            )

        # KV cache arrives in logical (B, H, N, 2*hs) order.
        # Per-token-head quantized KV cache: handled by the core unified
        # kernel, which dequantizes per-(token, head) inline via constexpr
        # branches (INT8 / FP8) and dispatches to the packed INT4 kernel.
        if self._is_per_token_head_quant:
            key_cache, value_cache = self._pth_key_value_caches(kv_cache)
            k_scale_cache = self._k_scale_cache
            v_scale_cache = self._v_scale_cache
            q_descale = k_descale = v_descale = None
        # FP8 per-tensor / auto path (original flow).
        else:
            c = self._kv_view_cache
            if (
                c is not None
                and c[0] is kv_cache
                and c[1] == kv_cache.data_ptr()
                and c[2] == kv_cache.shape
            ):
                key_cache, value_cache = c[3], c[4]
            else:
                kv_t = kv_cache.transpose(1, 2)
                key_cache, value_cache = kv_t.split(self.head_size, dim=-1)
                if self._is_quantized_kv and key_cache.dtype != self.fp8_dtype:
                    key_cache = key_cache.view(self.fp8_dtype)
                    value_cache = value_cache.view(self.fp8_dtype)
                if self._set_kv_ptr_range:
                    set_triton_ptr_range(kv_t, key_cache, value_cache)
                else:
                    self._kv_view_cache = (
                        kv_cache,
                        kv_cache.data_ptr(),
                        kv_cache.shape,
                        key_cache,
                        value_cache,
                    )
            q_descale = k_descale = v_descale = None
            k_scale_cache = None
            v_scale_cache = None

        cu_seqlens_q = attn_metadata.query_start_loc
        seqused_k = attn_metadata.seq_lens
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_seq_len
        block_table = attn_metadata.block_table

        mm_prefix_range_tensor = attn_metadata.mm_prefix_range_tensor

        q_lo = 0
        causal = attn_metadata.causal
        if (
            (self._use_sm70_bf16_decode or self._attpatt_sw_bf16_en)
            and _attpatt_is_sm70_cuda(query)
            and key_cache.dtype == torch.bfloat16
            and value_cache.dtype == torch.bfloat16
            and query.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and _attpatt_dispatch.call_ok(
                kv_fp16=False,
                kv_bf16=True,
                output_scale=output_scale,
                mm_prefix=mm_prefix_range_tensor,
                rswa=attn_metadata.rswa_window,
                chunk_lookback=self.chunk_lookback,
            )
        ):
            bf16_route = self.__dict__.get("_attpatt_bf16_route")
            if bf16_route is None:
                dec_bf16 = _attpatt_dispatch.decode_ok(
                    num_q_heads=query.shape[1],
                    num_kv_heads=key_cache.shape[2],
                    head_dim=query.shape[2],
                    sliding_window=tuple(self.sliding_window),
                    softcap=self.logits_soft_cap,
                    alibi=self.alibi_slopes is not None,
                    sinks=self.sinks is not None,
                    decode_dims=_attpatt_ops_mod.CUDA_AOT_HEAD_DIMS,
                    split_kernel=True,
                    chunk_lookback=self.chunk_lookback,
                    decode_groups=_attpatt_ops_mod.CUDA_AOT_MAX_GROUPS,
                    decode_softcap=True,
                )
                pre_bf16 = _attpatt_dispatch.bf16_prefill_ok(
                    num_q_heads=query.shape[1],
                    num_kv_heads=key_cache.shape[2],
                    head_dim=query.shape[2],
                    sliding_window=tuple(self.sliding_window),
                    softcap=self.logits_soft_cap,
                    alibi=self.alibi_slopes is not None,
                    sinks=self.sinks is not None,
                    causal=True,
                    max_query_len=2,
                    chunk_lookback=self.chunk_lookback,
                )
                win_toks = _attpatt_dispatch.window_tokens(tuple(self.sliding_window))
                bf16_kw = {"window": win_toks} if win_toks else {}
                if self.logits_soft_cap:
                    bf16_kw["softcap"] = self.logits_soft_cap
                bf16_route = self._attpatt_bf16_route = (
                    dec_bf16,
                    pre_bf16,
                    win_toks,
                    bf16_kw,
                )
            dec_bf16, pre_bf16, win_toks, bf16_kw = bf16_route
            bf16_layout_ok = _attn_layout_ok(query, key_cache, value_cache, output)
            if (
                bf16_layout_ok
                and self._use_sm70_bf16_decode
                and dec_bf16
                and max_seqlen_q == 1
            ):
                q_in = (
                    query
                    if num_actual_tokens == query.shape[0]
                    else query[:num_actual_tokens]
                )
                o_in = (
                    output
                    if num_actual_tokens == output.shape[0]
                    else output[:num_actual_tokens]
                )
                _attpatt_ops_mod.decode_attention_bf16(
                    q_in,
                    key_cache,
                    value_cache,
                    o_in,
                    block_table,
                    seqused_k,
                    self.scale,
                    **bf16_kw,
                )
                return output
            nd = getattr(attn_metadata, "attpatt_num_decodes", 0)
            if (
                bf16_layout_ok
                and self._use_sm70_bf16_decode
                and dec_bf16
                and nd > 0
            ):
                _attpatt_ops_mod.decode_attention_bf16(
                    query[:nd],
                    key_cache,
                    value_cache,
                    output[:nd],
                    block_table[:nd],
                    seqused_k[:nd],
                    self.scale,
                    **bf16_kw,
                )
                q_lo = nd
                cu_seqlens_q = cu_seqlens_q[nd:] - nd
                seqused_k = seqused_k[nd:]
                block_table = block_table[nd:]
                if isinstance(causal, torch.Tensor):
                    causal = causal[nd:]
            if (
                bf16_layout_ok
                and self._attpatt_sw_bf16_en
                and pre_bf16
                and attn_metadata.causal is True
                and max_seqlen_q >= 2
                and num_actual_tokens > q_lo
            ):
                q_in = (
                    query
                    if (q_lo == 0 and num_actual_tokens == query.shape[0])
                    else query[q_lo:num_actual_tokens]
                )
                o_in = (
                    output
                    if (q_lo == 0 and num_actual_tokens == output.shape[0])
                    else output[q_lo:num_actual_tokens]
                )
                if (
                    _attpatt_ops_mod.is_16b_aligned(q_in)
                    and _attpatt_ops_mod.is_16b_aligned(o_in)
                ):
                    _attpatt_ops_mod.sw_prefill_bf16(
                        q_in,
                        key_cache,
                        value_cache,
                        o_in,
                        block_table,
                        cu_seqlens_q,
                        seqused_k,
                        max_seqlen_q,
                        self.scale,
                        window=win_toks,
                        softcap=float(self.logits_soft_cap or 0.0),
                    )
                    return output
        elif _attpatt_v100_decode is not None and _attpatt_dispatch.call_ok(  # attpatt V100 decode / prefill patches
                kv_fp16=(
                    key_cache.dtype == torch.float16
                    and value_cache.dtype == torch.float16
                    and query.dtype == torch.float16
                    and output.dtype == torch.float16
                ), output_scale=output_scale,
                mm_prefix=mm_prefix_range_tensor, rswa=attn_metadata.rswa_window,
                chunk_lookback=self.chunk_lookback):
            # decode rows and prefill rows are decided independently (vllm/attpatt_v100/dispatch.py)
            route = self.__dict__.get("_attpatt_route")
            if route is None:
                dec = _attpatt_dispatch.decode_ok(
                    num_q_heads=query.shape[1], num_kv_heads=key_cache.shape[2], head_dim=query.shape[2],
                    sliding_window=tuple(self.sliding_window), softcap=self.logits_soft_cap,
                    alibi=self.alibi_slopes is not None, sinks=self.sinks is not None,
                    decode_dims=_attpatt_decode_dims, split_kernel=_attpatt_v100_reserve is not None,
                    chunk_lookback=self.chunk_lookback, decode_groups=_attpatt_decode_groups,
                    decode_softcap=_attpatt_decode_softcap)
                pre = _attpatt_prefill is not None and _attpatt_dispatch.prefill_ok(
                    kind=_attpatt_prefill_kind, head_dim=query.shape[2], sliding_window=tuple(self.sliding_window),
                    softcap=self.logits_soft_cap, alibi=self.alibi_slopes is not None,
                    sinks=self.sinks is not None, decode=dec, chunk_lookback=self.chunk_lookback)
                win_toks = _attpatt_dispatch.window_tokens(tuple(self.sliding_window))
                kw = {"window": win_toks} if win_toks else {}
                if self.logits_soft_cap:
                    kw["softcap"] = self.logits_soft_cap
                route = self._attpatt_route = (dec, pre, win_toks, kw)
            dec, pre, window, _attpatt_kw = route
            fp16_layout_ok = _attn_layout_ok(query, key_cache, value_cache, output)
            # v0.33 KV layout: key_cache / value_cache are strided views [blocks, page, kv_heads, D] of the
            # [blocks, kv_heads, page, 2 * D] cache (the kernels take strides; head_dim stays contiguous)
            if fp16_layout_ok and dec and max_seqlen_q == 1:
                q_in = query if num_actual_tokens == query.shape[0] else query[:num_actual_tokens]
                o_in = output if num_actual_tokens == output.shape[0] else output[:num_actual_tokens]
                _attpatt_v100_decode(q_in, key_cache, value_cache, o_in,
                                     block_table, seqused_k, self.scale, **_attpatt_kw)
                return output
            nd = getattr(attn_metadata, "attpatt_num_decodes", 0)
            seq_lens_cpu = getattr(attn_metadata, "attpatt_seq_lens_cpu", None)
            if (
                pre
                and max_seqlen_q > 1
                and seq_lens_cpu is not None
                and attn_metadata.causal is True
                and _attpatt_dispatch.prefill_kernel(
                        kind=_attpatt_prefill_kind, head_dim=query.shape[2],
                        sliding_window=tuple(self.sliding_window), max_query_len=max_seqlen_q,
                        splitd=_attpatt_prefill_kind == "cutlass" and _attpatt_splitd_available()) != "triton"):
                # attpatt V100 prefill patch: prefill rows on tensor cores; decode rows [0, nd) on the CUDA decode
                # kernel where it serves the geometry, otherwise on the stock kernel restricted to those rows
                qsl_cpu = attn_metadata.attpatt_qsl_cpu
                if nd > 0 and dec and fp16_layout_ok:
                    _attpatt_v100_decode(query[:nd], key_cache, value_cache, output[:nd], block_table[:nd],
                                         seqused_k[:nd], self.scale, **_attpatt_kw)
                elif nd > 0:
                    if not self._is_per_token_head_quant:
                        descale_shape = (cu_seqlens_q.shape[0] - 1, key_cache.shape[2])
                        q_descale = (
                            layer._q_scale
                            if (self._kv_quant_mode == KVQuantMode.FP8_PER_TENSOR and query.dtype == self.fp8_dtype)
                            else None
                        )
                        k_descale = layer._k_scale.expand(descale_shape)
                        v_descale = layer._v_scale.expand(descale_shape)
                    unified_attention(
                        q=query[:nd], k=key_cache, v=value_cache, out=output[:nd],
                        cu_seqlens_q=cu_seqlens_q[:nd + 1], max_seqlen_q=1, seqused_k=seqused_k[:nd],
                        max_seqlen_k=max_seqlen_k, softmax_scale=self.scale, causal=attn_metadata.causal,
                        alibi_slopes=None, use_alibi_sqrt=self.use_alibi_sqrt, window_size=self.sliding_window,
                        block_table=block_table[:nd], softcap=0, q_descale=q_descale, k_descale=k_descale[:nd],
                        v_descale=v_descale[:nd], seq_threshold_3D=attn_metadata.seq_threshold_3D,
                        num_par_softmax_segments=attn_metadata.num_par_softmax_segments,
                        softmax_segm_output=attn_metadata.softmax_segm_output,
                        softmax_segm_max=attn_metadata.softmax_segm_max,
                        softmax_segm_expsum=attn_metadata.softmax_segm_expsum, sinks=None,
                        output_scale=None, mm_prefix_range=None, rswa_prefix_lens=None, rswa_window=None,
                        kv_quant_mode=self._kv_quant_mode, k_scale_cache=k_scale_cache, v_scale_cache=v_scale_cache,
                        chunk_lookback=self.chunk_lookback, use_td=self.use_td,
                        mm_prefix_clamp_sliding_window=getattr(layer, "mm_prefix_clamp_sliding_window", False))
                if (
                    fp16_layout_ok
                    and _attpatt_is_sm70_cuda(query)
                    and self._attpatt_sw_full
                    and max_seqlen_q >= 128
                    and query.dtype == torch.float16
                    and self.head_size in (128, 256, 512)
                    and window is not None
                    and self.alibi_slopes is None
                    and self.sinks is None
                ):
                    q_in = query if (nd == 0 and num_actual_tokens == query.shape[0]) else query[nd:num_actual_tokens]
                    o_in = output if (nd == 0 and num_actual_tokens == output.shape[0]) else output[nd:num_actual_tokens]
                    if (
                        _attpatt_ops_mod.is_16b_aligned(q_in)
                        and _attpatt_ops_mod.is_16b_aligned(o_in)
                    ):
                        _attpatt_ops_mod.sw_prefill(
                            q_in,
                            key_cache,
                            value_cache,
                            o_in,
                            block_table[nd:] if nd > 0 else block_table,
                            (cu_seqlens_q[nd:] - nd) if nd > 0 else cu_seqlens_q,
                            seqused_k[nd:] if nd > 0 else seqused_k,
                            max_seqlen_q,
                            self.scale,
                            window=window,
                            softcap=float(self.logits_soft_cap or 0.0),
                        )
                        return output
                _attpatt_prefill(query, key_cache, value_cache, output, block_table, qsl_cpu, seq_lens_cpu, nd,
                                 qsl_cpu.shape[0] - 1, self.scale, **_attpatt_kw)
                return output
            if fp16_layout_ok and dec and nd > 0:
                # rows [0, nd) are decode requests with one query token each: CUDA kernel; the rest: stock kernel
                _attpatt_v100_decode(query[:nd], key_cache, value_cache, output[:nd], block_table[:nd],
                                     seqused_k[:nd], self.scale, **_attpatt_kw)
                q_lo = nd
                cu_seqlens_q = cu_seqlens_q[nd:] - nd
                seqused_k = seqused_k[nd:]
                block_table = block_table[nd:]
                if isinstance(causal, torch.Tensor):
                    causal = causal[nd:]
            if (
                fp16_layout_ok
                and _attpatt_is_sm70_cuda(query)
                and self._attpatt_sw_en
                and max_seqlen_q >= 128
                and attn_metadata.causal is True
                and window is not None
                and (window > 0 or (self.logits_soft_cap or 0.0) > 0.0)
                and query.dtype == torch.float16
                and self.head_size in (128, 256, 512)
                and self.alibi_slopes is None
                and self.sinks is None
            ):
                q_in = query if (q_lo == 0 and num_actual_tokens == query.shape[0]) else query[q_lo:num_actual_tokens]
                o_in = output if (q_lo == 0 and num_actual_tokens == output.shape[0]) else output[q_lo:num_actual_tokens]
                if (
                    _attpatt_ops_mod.is_16b_aligned(q_in)
                    and _attpatt_ops_mod.is_16b_aligned(o_in)
                ):
                    _attpatt_ops_mod.sw_prefill(
                        q_in,
                        key_cache,
                        value_cache,
                        o_in,
                        block_table,
                        cu_seqlens_q,
                        seqused_k,
                        max_seqlen_q,
                        self.scale,
                        window=window,
                        softcap=float(self.logits_soft_cap or 0.0),
                    )
                    return output
        if not self._is_per_token_head_quant:
            descale_shape = (
                attn_metadata.query_start_loc.shape[0] - 1,
                key_cache.shape[2],
            )
            q_descale = (
                layer._q_scale
                if (
                    self._kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
                    and query.dtype == self.fp8_dtype
                )
                else None
            )
            k_descale = layer._k_scale.expand(descale_shape)
            v_descale = layer._v_scale.expand(descale_shape)
            if q_lo > 0:
                k_descale = k_descale[q_lo:]
                v_descale = v_descale[q_lo:]
        seq_threshold_3D = attn_metadata.seq_threshold_3D
        num_par_softmax_segments = attn_metadata.num_par_softmax_segments
        softmax_segm_output = attn_metadata.softmax_segm_output
        softmax_segm_max = attn_metadata.softmax_segm_max
        softmax_segm_expsum = attn_metadata.softmax_segm_expsum
        unified_attention(
            q=query[q_lo:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=output[q_lo:num_actual_tokens],
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=causal,
            alibi_slopes=self.alibi_slopes,
            use_alibi_sqrt=self.use_alibi_sqrt,
            window_size=self.sliding_window,
            block_table=block_table,
            softcap=self.logits_soft_cap,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            seq_threshold_3D=seq_threshold_3D,
            num_par_softmax_segments=num_par_softmax_segments,
            softmax_segm_output=softmax_segm_output,
            softmax_segm_max=softmax_segm_max,
            softmax_segm_expsum=softmax_segm_expsum,
            sinks=self.sinks,
            output_scale=output_scale,
            mm_prefix_range=mm_prefix_range_tensor,
            rswa_prefix_lens=attn_metadata.rswa_prefix_lens,
            rswa_window=attn_metadata.rswa_window,
            kv_quant_mode=self._kv_quant_mode,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            chunk_lookback=self.chunk_lookback,
            use_td=self.use_td,
            mm_prefix_clamp_sliding_window=getattr(
                layer, "mm_prefix_clamp_sliding_window", False
            ),
        )

        return output

    def _pth_key_value_caches(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token-head K/V cache views (ensures scale caches; FP8 retyped)."""
        self._ensure_scale_caches(kv_cache)
        padded_hs = kv_cache.shape[-1] // 2
        key_cache, value_cache = kv_cache.transpose(1, 2).split(padded_hs, dim=-1)
        if self._kv_quant_mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, key_cache, value_cache)
        return key_cache, value_cache

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        """Forward pass for encoder attention without KV cache.

        Args:
            query: shape = [num_encoder_tokens, num_heads, head_size]
            key: shape = [num_encoder_tokens, num_kv_heads, head_size]
            value: shape = [num_encoder_tokens, num_kv_heads, head_size]
            output: shape = [num_encoder_tokens, num_heads, head_size]
            attn_metadata: Encoder attention metadata
            layer: The attention layer

        """
        # Quantized KV cache is not supported for encoder attention.
        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError(
                "quantized KV cache is not supported for encoder attention"
            )

        # Use encoder-specific metadata for sequence information
        query_start_loc = attn_metadata.query_start_loc
        max_query_len = attn_metadata.max_query_len

        if (
            query.dtype == torch.float16
            and key.dtype == torch.float16
            and value.dtype == torch.float16
        ):
            enc_ok = self.__dict__.get("_attpatt_enc_ok")
            if enc_ok is None:
                enc_ok = self._attpatt_enc_ok = _attpatt_dispatch.encoder_prefill_ok(
                    num_q_heads=query.shape[1],
                    num_kv_heads=key.shape[1],
                    head_dim=query.shape[2],
                    sliding_window=tuple(self.sliding_window),
                    softcap=self.logits_soft_cap,
                    alibi=self.alibi_slopes is not None,
                    sinks=self.sinks is not None,
                    chunk_lookback=self.chunk_lookback,
                )
            if enc_ok:
                if (
                    self._attpatt_bidir_d128
                    and query.is_cuda
                    and _attpatt_ops_mod.is_sm70(query.device)
                    and query.stride(2) == 1
                    and key.stride(2) == 1
                    and value.stride(2) == 1
                    and output.stride(2) == 1
                    and (
                        (
                            query.stride(0)
                            | query.stride(1)
                            | key.stride(0)
                            | key.stride(1)
                            | value.stride(0)
                            | value.stride(1)
                            | output.stride(0)
                            | output.stride(1)
                        )
                        & 7
                    )
                    == 0
                    and (
                        (
                            query.data_ptr()
                            | key.data_ptr()
                            | value.data_ptr()
                            | output.data_ptr()
                        )
                        & 15
                    )
                    == 0
                ):
                    _attpatt_ops_mod.bidir_attn_d128(
                        query,
                        key,
                        value,
                        output,
                        query_start_loc,
                        max_query_len,
                        self.scale,
                    )
                    return output
                if _attpatt_encoder_prefill is not None:
                    qsl_cpu = getattr(attn_metadata, "attpatt_qsl_cpu", None)
                    if (
                        qsl_cpu is not None
                        and _attpatt_dispatch.encoder_prefill_kernel(
                            head_dim=query.shape[2], max_query_len=max_query_len
                        )
                        == "cutlass"
                    ):
                        _attpatt_encoder_prefill(
                            query,
                            key,
                            value,
                            output,
                            qsl_cpu,
                            qsl_cpu.shape[0] - 1,
                            self.scale,
                        )
                        return output
        elif (
            self._attpatt_bidir_d128_bf16
            and _attpatt_is_sm70_cuda(query)
            and query.dtype == torch.bfloat16
            and key.dtype == torch.bfloat16
            and value.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
        ):
            bf16_bidir_ok = self.__dict__.get("_attpatt_bf16_bidir_ok")
            if bf16_bidir_ok is None:
                bf16_bidir_ok = self._attpatt_bf16_bidir_ok = (
                    _attpatt_dispatch.bf16_bidir_ok(
                        num_q_heads=query.shape[1],
                        num_kv_heads=key.shape[1],
                        head_dim=query.shape[2],
                        sliding_window=tuple(self.sliding_window),
                        softcap=self.logits_soft_cap,
                        alibi=self.alibi_slopes is not None,
                        sinks=self.sinks is not None,
                        chunk_lookback=self.chunk_lookback,
                    )
                )
            if (
                bf16_bidir_ok
                and query.stride(2) == 1
                and key.stride(2) == 1
                and value.stride(2) == 1
                and output.stride(2) == 1
                and (
                    (
                        query.stride(0)
                        | query.stride(1)
                        | key.stride(0)
                        | key.stride(1)
                        | value.stride(0)
                        | value.stride(1)
                        | output.stride(0)
                        | output.stride(1)
                    )
                    & 7
                )
                == 0
                and _attpatt_ops_mod.is_16b_aligned(query)
                and _attpatt_ops_mod.is_16b_aligned(key)
                and _attpatt_ops_mod.is_16b_aligned(value)
                and _attpatt_ops_mod.is_16b_aligned(output)
            ):
                _attpatt_ops_mod.bidir_attn_d128_bf16(
                    query,
                    key,
                    value,
                    output,
                    query_start_loc,
                    max_query_len,
                    self.scale,
                )
                return output

        # No KV cache: K/V length is the query length, not seq_lens.
        seq_lens = query_start_loc[1:] - query_start_loc[:-1]

        # Call flash attention directly on Q, K, V tensors
        context_attention_fwd(
            q=query,
            k=key,
            v=value,
            o=output,
            b_start_loc=query_start_loc,
            b_seq_len=seq_lens,
            max_input_len=max_query_len,
            is_causal=False,  # Encoder attention is bidirectional
            softmax_scale=self.scale,
            sliding_window_q=self.sliding_window[0],
            sliding_window_k=self.sliding_window[1],
            sinks=self.sinks,
        )
        return output

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return
        # Reshape the input keys and values and store them in the cache.
        if self._is_per_token_head_quant:
            key_cache, value_cache = self._pth_key_value_caches(kv_cache)
            k_scale_cache = self._k_scale_cache
            v_scale_cache = self._v_scale_cache
            triton_reshape_and_cache_flash_per_token_head_quant(
                key,
                value,
                key_cache,
                value_cache,
                k_scale_cache,
                v_scale_cache,
                slot_mapping,
                kv_quant_mode=self._kv_quant_mode,
            )
            return
        # Fast SM70 native CUDA 16-bit KV-cache scatter (FP16 & BF16, zero Triton overhead!)
        if (
            self._use_sm70_kv_cache_update
            and _attpatt_is_sm70_cuda(key)
            and key.dtype == value.dtype == kv_cache.dtype
            and (
                key.dtype == torch.float16
                or (key.dtype == torch.bfloat16 and self._use_sm70_bf16_decode)
            )
            and slot_mapping.is_cuda
            and slot_mapping.is_contiguous()
        ):
            ks0, ks1, ks2 = key.stride()
            vs0, vs1, vs2 = value.stride()
            cs0, cs1, cs2, cs3 = kv_cache.stride()
            if (
                ks2 == 1
                and vs2 == 1
                and cs3 == 1
                and ((ks0 | ks1 | vs0 | vs1 | cs0 | cs1 | cs2) & 7) == 0
                and _attpatt_ops_mod.is_16b_aligned(key)
                and _attpatt_ops_mod.is_16b_aligned(value)
                and _attpatt_ops_mod.is_16b_aligned(kv_cache)
            ):
                if key.dtype == torch.bfloat16:
                    torch.ops._attpatt_v100_ops.reshape_and_cache_bf16(
                        key, value, kv_cache, slot_mapping
                    )
                else:
                    torch.ops._attpatt_v100_ops.reshape_and_cache_fp16(
                        key, value, kv_cache, slot_mapping
                    )
                return
        # For decoder and cross-attention, use KV cache as before.
        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        if self._is_quantized_kv:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, key_cache, value_cache)
        triton_reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def fused_rope_kvcache_supported(self):
        if self._is_per_token_head_quant:
            return False
        return rocm_aiter_ops.is_enabled()

    def do_rope_and_kv_cache_update(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
    ):
        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        flash_layout = True

        is_fp8_kv_cache = is_quantized_kv_cache(self.kv_cache_dtype)
        if is_fp8_kv_cache:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)

        rocm_aiter_ops.triton_rope_and_cache(
            query,
            key,
            value,
            positions,
            cos_sin_cache,
            is_neox,
            key_cache,
            value_cache,
            layer_slot_mapping,
            layer._k_scale,
            layer._v_scale,
            flash_layout,
            is_fp8_kv_cache,
        )
