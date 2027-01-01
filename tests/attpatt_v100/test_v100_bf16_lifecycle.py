# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V100 native-BF16 lifecycle tests: weight reload, LoRA, mixed quant, coverage.

These guard the packed-weight contract (`weight_packed` + `weight_exp`, no
`.weight`) at the framework seams that per-op tests do not reach. Tests marked
`xfail(strict=True)` reproduce open architecture-review defects; they flip to
XPASS (and fail the suite) once the production fix lands, forcing removal of
the marker.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.attpatt_v100 import bf16 as v100_bf16

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (7, 0)
    or not v100_bf16.bf16_ops_available(),
    reason="Requires physical V100 (sm_70) with built BF16 _attpatt_v100_ops",
)

DEV = torch.device("cuda")


class _Bf16MatmulAuditor(TorchDispatchMode):
    """Records BF16 aten GEMMs, i.e. falls through to emulated cuBLAS on sm_70."""

    _OPS = (torch.ops.aten.mm, torch.ops.aten.addmm, torch.ops.aten.bmm)

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if getattr(func, "overloadpacket", func) in self._OPS and any(
            isinstance(a, torch.Tensor) and a.is_cuda and a.dtype == torch.bfloat16
            for a in args
        ):
            self.calls.append(str(func))
        return func(*args, **(kwargs or {}))


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


@pytest.fixture
def tp1(monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor import parameter as param_mod
    from vllm.model_executor.layers import linear as lin_mod
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe

    for mod in (lin_mod, param_mod, vpe):
        monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vpe.current_platform, "is_cuda", lambda: True)
    with set_current_vllm_config(VllmConfig()):
        yield


def _per_row_forcing(w: torch.Tensor) -> torch.Tensor:
    """Intra-tensor range > 2^32 makes per-tensor packing lossy -> per-row."""
    w = w.clone()
    w[0] *= 1e14
    w[1] *= 1e-2
    return w


def _packed_tied_embedding(vocab: int = 64, hidden: int = 128):
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe

    g = torch.Generator(device=DEV).manual_seed(77)
    with torch.device(DEV):
        model = nn.Module()
        model.embed_tokens = vpe.VocabParallelEmbedding(
            vocab, hidden, params_dtype=torch.bfloat16
        )
        model.lm_head = vpe.ParallelLMHead(vocab, hidden, params_dtype=torch.bfloat16)
        model.lm_head.tie_weights(model.embed_tokens)
    w = torch.randn(vocab, hidden, generator=g, device=DEV, dtype=torch.bfloat16)
    model.embed_tokens.weight.weight_loader(model.embed_tokens.weight, w)
    for mod in (model.embed_tokens, model.lm_head):
        mod.quant_method.process_weights_after_loading(mod)
    assert not hasattr(model.lm_head, "weight")
    return model


@pytest.mark.xfail(
    strict=True,
    reason="bf16.py:_reconcile_reload_exp_buffer swaps a coarse weight_exp for a "
    "new per-row buffer on reload; CUDA graphs captured earlier keep the old "
    "pointer and the per-tensor launch mode, so replay uses stale exponents.",
)
def test_layerwise_reload_coarse_to_fine_keeps_cuda_graph_valid(tp1) -> None:
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    g = torch.Generator(device=DEV).manual_seed(2029)
    with torch.device(DEV):
        model = nn.Module()
        model.lin = ReplicatedLinear(128, 64, bias=False, params_dtype=torch.bfloat16)
        record_metadata_for_reloading(model)
    w0 = torch.randn(64, 128, generator=g, device=DEV, dtype=torch.bfloat16) * 0.25
    model.lin.weight.weight_loader(model.lin.weight, w0)
    model.lin.quant_method.process_weights_after_loading(model.lin)
    assert model.lin.weight_exp.numel() == 1

    x_s = torch.randn(16, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    x_b = torch.randn(256, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    model.lin(x_s)
    model.lin(x_b)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_s = model.lin(x_s)[0]
        y_b = model.lin(x_b)[0]

    w1 = _per_row_forcing(w0)
    initialize_layerwise_reload(model)
    model.lin.weight.weight_loader(model.lin.weight, w1)
    finalize_layerwise_reload(model, None)
    assert model.lin.weight_exp.numel() == 64, "precondition: per-row after reload"

    cols = slice(1, None)
    ref_s = (x_s.float() @ w1.float().t())[:, cols]
    ref_b = (x_b.float() @ w1.float().t())[:, cols]
    assert _rel_l2(model.lin(x_s)[0][:, cols], ref_s) < 1.5e-2
    # Row 0 (x1e14) needs exponent 31 and row 1 (x1e-2) exponent -22; the stale
    # per-tensor exponent -15 leaves graph outputs off by 2^-46 and 2^7.
    y_s.zero_()
    y_b.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert _rel_l2(y_s[:, cols], ref_s) < 1.5e-2
    assert _rel_l2(y_b[:, cols], ref_b) < 1.5e-2


@pytest.mark.xfail(
    strict=True,
    reason="Packing deletes `.weight` and registers a new `weight_packed` "
    "Parameter, so VLLM_RELOAD_MODE=direct can neither view it back nor find "
    "the checkpoint name, and begin_direct_reload does not refuse up front.",
)
def test_direct_reload_refuses_or_round_trips_packed_linear(tp1) -> None:
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.model_loader.reload.direct import (
        begin_direct_reload,
        finish_direct_reload,
        record_checkpoint_layout,
    )

    g = torch.Generator(device=DEV).manual_seed(2030)
    with torch.device(DEV):
        model = nn.Module()
        model.lin = ReplicatedLinear(128, 64, bias=False, params_dtype=torch.bfloat16)
    w0 = torch.randn(64, 128, generator=g, device=DEV, dtype=torch.bfloat16) * 0.25
    w1 = w0 * 4.0
    model.lin.weight.weight_loader(model.lin.weight, w0)
    record_checkpoint_layout(model)
    model.lin.quant_method.process_weights_after_loading(model.lin)
    assert hasattr(model.lin, "weight_packed")

    try:
        begin_direct_reload(model)
    except RuntimeError:
        return  # refusing up front is an acceptable contract
    params = dict(model.named_parameters())
    assert "lin.weight" in params, "checkpoint name unreachable after begin"
    params["lin.weight"].weight_loader(params["lin.weight"], w1)
    finish_direct_reload(model, None, DEV)
    x = torch.randn(8, 128, generator=g, device=DEV, dtype=torch.bfloat16)
    assert _rel_l2(model.lin(x)[0], x.float() @ w1.float().t()) < 1.5e-2


@pytest.mark.xfail(
    strict=True,
    raises=AttributeError,
    reason="LoRA wrappers read `embed_tokens.weight` / `lm_head.weight` "
    "(lora/layers/vocab_parallel_embedding.py:38, lora/utils.py:147), which "
    "tied-embedding packing deleted; maybe_volta_bf16_* never checks LoRA.",
)
def test_lora_wrappers_accept_packed_tied_embedding(tp1) -> None:
    from vllm.config.lora import LoRAConfig
    from vllm.lora.layers import VocabParallelEmbeddingWithLoRA
    from vllm.lora.utils import from_layer_logits_processor
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    model = _packed_tied_embedding()
    lora_cfg = LoRAConfig(max_lora_rank=8, max_loras=1, lora_dtype=torch.bfloat16)
    emb_lora = VocabParallelEmbeddingWithLoRA(model.embed_tokens)
    emb_lora.create_lora_weights(1, lora_cfg, None)
    from_layer_logits_processor(LogitsProcessor(64), model.lm_head, 1, lora_cfg, None)


@pytest.mark.xfail(
    strict=True,
    reason="gemma2/gemma3n/commandr/cohere2_moe pass `model.embed_tokens` (a "
    "VocabParallelEmbedding, not ParallelLMHead) to LogitsProcessor; "
    "maybe_volta_bf16_embedding_method only packs ParallelLMHead, so the LM head "
    "runs as a BF16 aten::mm on emulated cuBLAS.",
)
def test_embed_tokens_as_lm_head_has_no_bf16_gemm_fallback(tp1) -> None:
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    vocab, hidden = 1024, 256
    g = torch.Generator(device=DEV).manual_seed(2031)
    with torch.device(DEV):
        emb = vpe.VocabParallelEmbedding(vocab, hidden, params_dtype=torch.bfloat16)
    w = torch.randn(vocab, hidden, generator=g, device=DEV, dtype=torch.bfloat16)
    emb.weight.weight_loader(emb.weight, w)
    emb.quant_method.process_weights_after_loading(emb)
    h = torch.randn(8, hidden, generator=g, device=DEV, dtype=torch.bfloat16)
    with _Bf16MatmulAuditor() as auditor:
        logits = LogitsProcessor(vocab)(emb, h, skip_gather=True)
    assert _rel_l2(logits, h.float() @ w.float().t()) < 1e-2
    assert auditor.calls == [], auditor.calls


@pytest.mark.xfail(
    strict=True,
    reason="ops.py reserve_* helpers overwrite the (dev, 0) alias with another "
    "stream's larger buffer without retiring the old one: the default stream's "
    "buffer is freed (pointer captured by earlier graphs dangles) and both streams "
    "now share one Stream-K lock workspace.",
)
def test_workspace_growth_on_other_stream_keeps_default_stream_buffer(
    monkeypatch,
) -> None:
    import gc
    import weakref

    from vllm.attpatt_v100 import ops as v100_ops

    monkeypatch.setattr(v100_ops, "_gemm_ws_f32", {})
    monkeypatch.setattr(v100_ops, "_retired", [])
    default_key = v100_ops._stream_key(DEV)
    buf = v100_ops.reserve_gemm_workspace(DEV, 1 << 20)
    alive = weakref.ref(buf)
    del buf
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        v100_ops.reserve_gemm_workspace(DEV, 1 << 22)
    gc.collect()
    assert alive() is not None, "default-stream workspace was freed"
    assert (
        v100_ops._gemm_ws_f32[default_key]
        is not v100_ops._gemm_ws_f32[(DEV.index or 0, side.cuda_stream)]
    ), "two streams now alias one workspace"


@pytest.mark.xfail(
    strict=True,
    reason="linear.py routes to VoltaBF16LinearMethod only when quant_config is "
    "None; a quantized/mixed checkpoint's unquantized BF16 layers get the quant "
    "config's UnquantizedLinearMethod and fall back to emulated BF16 cuBLAS.",
)
def test_mixed_quant_unquantized_layer_uses_native_bf16(tp1) -> None:
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )

    class _SkipAllConfig(QuantizationConfig):
        """Models a checkpoint whose `ignore` list covers this layer."""

        def get_name(self):
            return "skip_all_for_test"

        def get_supported_act_dtypes(self):
            return [torch.bfloat16]

        @classmethod
        def get_min_capability(cls):
            return 70

        @staticmethod
        def get_config_filenames():
            return []

        @classmethod
        def from_config(cls, config):
            return cls()

        def get_quant_method(self, layer, prefix):
            return UnquantizedLinearMethod()

    g = torch.Generator(device=DEV).manual_seed(2032)
    with torch.device(DEV):
        lin = ReplicatedLinear(
            256,
            64,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=_SkipAllConfig(),
            prefix="model.layers.0.mlp.gate",
        )
    w = torch.randn(64, 256, generator=g, device=DEV, dtype=torch.bfloat16) * 0.05
    lin.weight.weight_loader(lin.weight, w)
    lin.quant_method.process_weights_after_loading(lin)
    x = torch.randn(8, 256, generator=g, device=DEV, dtype=torch.bfloat16)
    with _Bf16MatmulAuditor() as auditor:
        y = lin(x)[0]
    assert _rel_l2(y, x.float() @ w.float().t()) < 1e-2
    assert auditor.calls == [], auditor.calls
