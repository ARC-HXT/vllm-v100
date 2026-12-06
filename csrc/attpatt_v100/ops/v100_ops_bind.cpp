// SPDX-License-Identifier: Apache-2.0
// PyTorch custom op registrations for hand-written V100 (sm_70) decode CUDA kernels.
// Supports both standalone .so builds (tools/attpatt_v100_build_ops.py) and
// in-wheel CMake extension builds (vllm._attpatt_v100_ops_C, ATTPATT_V100_CMAKE_EXT).
#include <torch/all.h>
#include <torch/library.h>

#ifdef ATTPATT_V100_CMAKE_EXT
#include "core/registration.h"
#endif

namespace attpatt_v100 {

at::Tensor moe_decode_fp16(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& w2,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    at::Tensor& inter,
    at::Tensor& cache3,
    at::Tensor& scratch_i32,
    at::Tensor& out);

at::Tensor skinny_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& ws,
    at::Tensor& y);

at::Tensor decode_attn_fp16(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    at::Tensor& out,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    at::Tensor& scratch_f32,
    double scale,
    int64_t window,
    double softcap);

void fused_sample_topk_fp16(
    const at::Tensor& logits,
    const at::Tensor& idx_map,
    const at::Tensor& positions,
    const at::Tensor& temperature,
    const at::Tensor& top_k,
    const at::Tensor& top_p,
    const at::Tensor& min_p,
    const at::Tensor& seeds,
    const at::Tensor& rep_penalty,
    const at::Tensor& pres_penalty,
    const at::Tensor& prompt_bin_mask,
    const at::Tensor& output_bin_mask,
    at::Tensor& scratch_i32,
    at::Tensor& sampled_out,
    at::Tensor& lp_ids_out,
    at::Tensor& lp_vals_out,
    at::Tensor& ranks_out,
    int64_t max_k,
    int64_t num_logprobs,
    bool want_logprobs,
    bool raw_logits_mode,
    bool has_penalties,
    bool use_fp64);

void gdn_chunk_prefill_fp16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const c10::optional<at::Tensor>& initial_state,
    const c10::optional<at::Tensor>& cu_seqlens,
    const c10::optional<at::Tensor>& chunk_indices,
    const c10::optional<at::Tensor>& chunk_offsets,
    at::Tensor& out,
    const c10::optional<at::Tensor>& final_state,
    double scale);

void sw_prefill_fp16(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    at::Tensor& out,
    const at::Tensor& block_table,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& seqused_k,
    int64_t max_seqlen_q,
    double scale,
    int64_t window,
    double softcap);

bool prefill_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y);

}  // namespace attpatt_v100

TORCH_LIBRARY(_attpatt_v100_ops, m) {
  m.def(
      "moe_decode_fp16(Tensor x, Tensor w1, Tensor w2, Tensor topk_weights, "
      "Tensor topk_ids, Tensor(a!) inter, Tensor(b!) cache3, Tensor(c!) scratch_i32, "
      "Tensor(d!) out) -> Tensor");
  m.def(
      "skinny_gemm_fp16(Tensor x, Tensor w, Tensor? bias, Tensor(a!) ws, "
      "Tensor(b!) y) -> Tensor");
  m.def(
      "decode_attn_fp16(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) out, "
      "Tensor block_table, Tensor seq_lens, Tensor(b!) scratch_f32, "
      "float scale, int window, float softcap) -> Tensor");
  m.def(
      "fused_sample_topk_fp16(Tensor logits, Tensor idx_map, Tensor positions, "
      "Tensor temperature, Tensor top_k, Tensor top_p, Tensor min_p, Tensor seeds, "
      "Tensor rep_penalty, Tensor pres_penalty, Tensor prompt_bin_mask, Tensor output_bin_mask, "
      "Tensor(a!) scratch_i32, Tensor(b!) sampled_out, Tensor(c!) lp_ids_out, "
      "Tensor(d!) lp_vals_out, Tensor(e!) ranks_out, int max_k, int num_logprobs, "
      "bool want_logprobs, bool raw_logits_mode, bool has_penalties, bool use_fp64) -> ()");
  m.def(
      "gdn_chunk_prefill_fp16(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor? initial_state, Tensor? cu_seqlens, Tensor? chunk_indices, "
      "Tensor? chunk_offsets, Tensor(a!) out, Tensor(b!)? final_state, float scale) -> ()");
  m.def(
      "sw_prefill_fp16(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) out, "
      "Tensor block_table, Tensor cu_seqlens_q, Tensor seqused_k, "
      "int max_seqlen_q, float scale, int window, float softcap) -> ()");
  m.def(
      "prefill_gemm_fp16(Tensor x, Tensor w, Tensor? bias, Tensor(a!) y) -> bool");
}

TORCH_LIBRARY_IMPL(_attpatt_v100_ops, CUDA, m) {
  m.impl("moe_decode_fp16", &attpatt_v100::moe_decode_fp16);
  m.impl("skinny_gemm_fp16", &attpatt_v100::skinny_gemm_fp16);
  m.impl("decode_attn_fp16", &attpatt_v100::decode_attn_fp16);
  m.impl("fused_sample_topk_fp16", &attpatt_v100::fused_sample_topk_fp16);
  m.impl("gdn_chunk_prefill_fp16", &attpatt_v100::gdn_chunk_prefill_fp16);
  m.impl("sw_prefill_fp16", &attpatt_v100::sw_prefill_fp16);
  m.impl("prefill_gemm_fp16", &attpatt_v100::prefill_gemm_fp16);
}

#ifdef ATTPATT_V100_CMAKE_EXT
REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
#endif
