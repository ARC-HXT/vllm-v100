// SPDX-License-Identifier: Apache-2.0
// PyTorch custom op registrations for hand-written V100 (sm_70) decode CUDA kernels.
// Supports both standalone .so builds (tools/attpatt_v100_build_ops.py) and
// in-wheel CMake extension builds (vllm._attpatt_v100_ops_C, ATTPATT_V100_CMAKE_EXT).
#include "kernels.cuh"
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <torch/library.h>

static_assert(
    VOLTA_BF16_CORE_ABI == 4,
    "vllm-v100 requires volta_bf16 core ABI v4 (v0_4)");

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
    const c10::optional<at::Tensor>& expert_map,
    at::Tensor& inter,
    at::Tensor& cache3,
    at::Tensor& scratch_i32,
    at::Tensor& out);

std::tuple<at::Tensor, int64_t, int64_t, double> bf16_pack_groups_inplace_auto(
    at::Tensor& w_buf,
    at::Tensor& ws_buf,
    int64_t num_groups_coarse,
    int64_t num_groups_fine,
    int64_t target_exp);

at::Tensor moe_decode_bf16_packed(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& w2,
    const c10::optional<at::Tensor>& ew1_exp,
    const c10::optional<at::Tensor>& ew1_rows,
    const c10::optional<at::Tensor>& ew2_exp,
    const c10::optional<at::Tensor>& ew2_rows,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& expert_map,
    at::Tensor& inter,
    at::Tensor& cache3,
    at::Tensor& scratch_i32,
    at::Tensor& x16_ws,
    at::Tensor& ex_ws,
    at::Tensor& ei_ws,
    at::Tensor& out,
    int64_t act_type);

at::Tensor skinny_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& ws,
    at::Tensor& y);

at::Tensor skinny_gemm_bf16_packed(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& ws,
    at::Tensor& y_bf16);

at::Tensor skinny_gemm_bf16_prepacked(
    const at::Tensor& x16,
    const at::Tensor& ex,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& ws,
    at::Tensor& y_bf16);

at::Tensor bf16_unpack_fp16_embedding(
    const at::Tensor& w16,
    const at::Tensor& ew_i16,
    const at::Tensor& indices,
    int64_t padding_idx);

at::Tensor bf16_linear_rowcol(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb);

at::Tensor bf16_linear_rowcol_f32(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb);

at::Tensor bf16_linear_prepacked(
    const at::Tensor& x16,
    const at::Tensor& ex,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb);

std::tuple<at::Tensor, at::Tensor> bf16_rmsnorm_pack(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    bool unit_offset);

std::tuple<at::Tensor, at::Tensor> bf16_add_rmsnorm_pack(
    const at::Tensor& x,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps,
    bool unit_offset);

std::tuple<at::Tensor, at::Tensor> bf16_gate_up_act_pack(
    const c10::optional<at::Tensor>& x_bf16,
    const c10::optional<at::Tensor>& x16_opt,
    const c10::optional<at::Tensor>& ex_opt,
    const at::Tensor& w_gu16,
    const c10::optional<at::Tensor>& ew_gu,
    int64_t ew_gu_scalar,
    int64_t act_type,
    int64_t chunk_mb);

at::Tensor fused_gate_up_act_mul_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    int64_t act_type);

at::Tensor fused_ple_gate_gelu_mul_fp16(
    const at::Tensor& x,
    const at::Tensor& w_gate,
    const at::Tensor& ple_in);

void reshape_and_cache_fp16(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& kv_cache,
    const at::Tensor& slot_mapping);

void reshape_and_cache_bf16(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& kv_cache,
    const at::Tensor& slot_mapping);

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

at::Tensor decode_attn_bf16(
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

void fused_sample_topk_bf16(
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
    const c10::optional<at::Tensor>& scratch_f16,
    double scale);

void fused_conv1d_post_conv_prefill_fp16(
    const at::Tensor& mixed_qkv,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_b,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& has_initial_state,
    const c10::optional<at::Tensor>& cache_indices,
    const at::Tensor& query_start_loc,
    const at::Tensor& chunk_indices,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    at::Tensor& g_out,
    at::Tensor& beta_out);

void gdn_prefill_full_fp16(
    const at::Tensor& mixed_qkv,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_b,
    at::Tensor& conv_state,
    at::Tensor& ssm_state,
    const c10::optional<at::Tensor>& conv_has_initial_state,
    const c10::optional<at::Tensor>& conv_cache_indices,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& ssm_has_initial_state,
    const at::Tensor& query_start_loc,
    const at::Tensor& chunk_indices,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    at::Tensor& out,
    at::Tensor& scratch_f16,
    at::Tensor& scratch_f32,
    int64_t num_k_heads,
    double scale);

void gdn_prefill_full_norm_fp16(
    const at::Tensor& mixed_qkv,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_b,
    at::Tensor& conv_state,
    at::Tensor& ssm_state,
    const c10::optional<at::Tensor>& conv_has_initial_state,
    const c10::optional<at::Tensor>& conv_cache_indices,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& ssm_has_initial_state,
    const at::Tensor& query_start_loc,
    const at::Tensor& chunk_indices,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& z_flat,
    const at::Tensor& norm_weight,
    at::Tensor& out,
    at::Tensor& scratch_f16,
    at::Tensor& scratch_f32,
    int64_t num_k_heads,
    double scale,
    double norm_eps,
    bool norm_before_gate,
    bool is_silu);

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

void sw_prefill_bf16(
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

void prewarm_attn_carveouts(int64_t device_index);
void prewarm_mla_carveouts_for_device(int dev_idx);
void prewarm_skinny_gemm_carveouts_for_device(int dev_idx);
void clear_bf16_f32_scratch();

inline void prewarm_all_carveouts(int64_t device_index) {
  int dev_idx = static_cast<int>(device_index);
  if (dev_idx < 0) {
    C10_CUDA_CHECK(cudaGetDevice(&dev_idx));
  }
  prewarm_attn_carveouts(dev_idx);
  prewarm_mla_carveouts_for_device(dev_idx);
  prewarm_skinny_gemm_carveouts_for_device(dev_idx);
}

bool prefill_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y);

at::Tensor rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    bool unit_offset);

void fused_add_rmsnorm_fp16(
    at::Tensor& x,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps,
    bool unit_offset);

std::tuple<at::Tensor, at::Tensor> fused_post_add_pre_rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& w_post,
    const at::Tensor& w_pre,
    double eps,
    bool unit_offset);

void fused_qkv_norm_rope_fp16(
    at::Tensor& qkv,
    const c10::optional<at::Tensor>& q_w,
    const c10::optional<at::Tensor>& k_w,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    int64_t q_size,
    int64_t kv_size,
    int64_t head_dim,
    int64_t rotary_dim,
    double eps,
    bool unit_offset,
    bool is_neox,
    bool has_v_norm);

at::Tensor fused_post_add_scale_rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& w_post,
    const c10::optional<at::Tensor>& scale_opt,
    double eps,
    bool unit_offset);

std::tuple<at::Tensor, at::Tensor> fused_post_add_scale_pre_rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& w_post,
    const at::Tensor& w_pre,
    const at::Tensor& scale,
    double eps,
    bool unit_offset);

void fused_gdn_gated_rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& z,
    const at::Tensor& weight,
    at::Tensor& out,
    double eps,
    int64_t num_v_heads,
    int64_t head_v_dim,
    bool norm_before_gate,
    bool is_silu);

at::Tensor fused_act_and_mul_fp16(
    const at::Tensor& x,
    int64_t act_type);

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_qk_rmsnorm_rope_gate_fp16(
    const at::Tensor& q_gate,
    const at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& positions,
    double eps,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t rotary_dim,
    double norm_beta,
    int64_t mrope_section_h,
    int64_t mrope_section_w);

at::Tensor fused_sigmoid_gate_mul_fp16(
    const at::Tensor& x,
    const at::Tensor& gate);

void gdn_decode_fused_fp16(
    const at::Tensor& mixed_qkv,
    const at::Tensor& z,
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_b,
    at::Tensor& conv_state,
    at::Tensor& ssm_state,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& norm_weight,
    const at::Tensor& state_indices,
    at::Tensor& out,
    at::Tensor& scratch_f32,
    at::Tensor& done_cnt,
    int64_t num_k_heads,
    double scale,
    double norm_eps,
    bool is_silu);

void mla_decode_fp16(
    const at::Tensor& q,
    const at::Tensor& kv_cache,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    at::Tensor& out,
    at::Tensor& lse,
    at::Tensor& scratch_f32,
    double scale,
    int64_t window,
    int64_t num_kv_splits);

void bidir_attn_d128_fp16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    const at::Tensor& cu_seqlens,
    int64_t max_seqlen,
    double scale);

void bidir_attn_d128_bf16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    const at::Tensor& cu_seqlens,
    int64_t max_seqlen,
    double scale);

std::tuple<at::Tensor, at::Tensor> dlm_argmax_conf(
    const at::Tensor& logits,
    int64_t mode);

void dlm_masked_lm_head_argmax_conf(
    const at::Tensor& hidden_states,
    const at::Tensor& hidden_rows,
    const at::Tensor& flat_idx,
    const at::Tensor& is_masked_flat,
    const at::Tensor& lm_head_weight,
    at::Tensor& x0_flat,
    at::Tensor& conf_flat,
    at::Tensor& compact_hidden,
    at::Tensor& compact_src,
    at::Tensor& compact_flat,
    at::Tensor& logits_ws,
    at::Tensor& d_num_masked,
    int64_t org_vocab_size,
    int64_t mode);

void qkv_rope_inplace_fp16(
    at::Tensor& qkv,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    int64_t q_size,
    int64_t kv_size,
    int64_t head_dim,
    int64_t rotary_dim,
    bool is_neox);

inline at::Tensor moe_decode_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor& out) {
  return out;
}

inline at::Tensor skinny_gemm_fp16_meta(
    const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
    at::Tensor&, at::Tensor& y) {
  return y;
}

inline at::Tensor decode_attn_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor& out,
    const at::Tensor&, const at::Tensor&, at::Tensor&, double, int64_t, double) {
  return out;
}

inline void fused_sample_topk_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    int64_t, int64_t, bool, bool, bool, bool) {}

inline void mla_decode_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, double, int64_t, int64_t) {}

inline bool prefill_gemm_fp16_meta(
    const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
    at::Tensor&) {
  return true;
}

inline void sw_prefill_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    int64_t, double, int64_t, double) {}

inline at::Tensor rmsnorm_fp16_meta(
    const at::Tensor& x, const at::Tensor&, double, bool) {
  return at::empty_like(x);
}

inline void fused_add_rmsnorm_fp16_meta(
    at::Tensor&, at::Tensor&, const at::Tensor&, double, bool) {}

inline std::tuple<at::Tensor, at::Tensor> fused_post_add_pre_rmsnorm_fp16_meta(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor&, const at::Tensor&, double, bool) {
  return {at::empty_like(x), at::empty_like(residual)};
}

inline void fused_qkv_norm_rope_fp16_meta(
    at::Tensor&, const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t, int64_t,
    double, bool, bool, bool) {}

inline at::Tensor fused_post_add_scale_rmsnorm_fp16_meta(
    const at::Tensor& x, const at::Tensor&, const at::Tensor&,
    const c10::optional<at::Tensor>&, double, bool) {
  return at::empty_like(x);
}

inline std::tuple<at::Tensor, at::Tensor> fused_post_add_scale_pre_rmsnorm_fp16_meta(
    const at::Tensor& x, const at::Tensor& residual, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, double, bool) {
  return {at::empty_like(x), at::empty_like(residual)};
}

inline void fused_gdn_gated_rmsnorm_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
    double, int64_t, int64_t, bool, bool) {}

inline at::Tensor fused_act_and_mul_fp16_meta(
    const at::Tensor& x, int64_t) {
  auto out_sizes = x.sym_sizes().vec();
  out_sizes.back() = out_sizes.back() / 2;
  return at::empty_symint(out_sizes, x.options());
}

inline at::Tensor fused_gate_up_act_mul_fp16_meta(
    const at::Tensor& x, const at::Tensor& w, int64_t) {
  auto out_sizes = x.sym_sizes().vec();
  out_sizes.back() = w.sym_size(0) / 2;
  return at::empty_symint(out_sizes, x.options());
}

inline at::Tensor fused_ple_gate_gelu_mul_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor& ple_in) {
  return at::empty_like(ple_in);
}

inline void reshape_and_cache_fp16_meta(
    const at::Tensor&, const at::Tensor&, at::Tensor&, const at::Tensor&) {}

inline void reshape_and_cache_bf16_meta(
    const at::Tensor&, const at::Tensor&, at::Tensor&, const at::Tensor&) {}

inline at::Tensor decode_attn_bf16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor& out,
    const at::Tensor&, const at::Tensor&, at::Tensor&, double, int64_t, double) {
  return out;
}

inline void fused_sample_topk_bf16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    int64_t, int64_t, bool, bool, bool, bool) {}

inline at::Tensor skinny_gemm_bf16_packed_meta(
    const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&, int64_t,
    const c10::optional<at::Tensor>&, at::Tensor&, at::Tensor& y_bf16) {
  return y_bf16;
}

inline at::Tensor skinny_gemm_bf16_prepacked_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const c10::optional<at::Tensor>&, int64_t,
    const c10::optional<at::Tensor>&, at::Tensor&, at::Tensor& y_bf16) {
  return y_bf16;
}

inline std::tuple<at::Tensor, int64_t, int64_t, double> bf16_pack_groups_inplace_auto_meta(
    at::Tensor& w_buf, at::Tensor&, int64_t num_groups_coarse, int64_t, int64_t) {
  return {at::empty({num_groups_coarse}, w_buf.options().dtype(torch::kInt16)), 0, 0, 0.0};
}

inline at::Tensor moe_decode_bf16_packed_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    at::Tensor& out, int64_t) {
  return out;
}

inline at::Tensor bf16_unpack_fp16_embedding_meta(
    const at::Tensor& w16, const at::Tensor&, const at::Tensor& indices, int64_t) {
  auto out_sizes = indices.sym_sizes().vec();
  out_sizes.push_back(w16.sym_size(1));
  return at::empty_symint(out_sizes, w16.options().dtype(torch::kBFloat16));
}

inline at::Tensor bf16_linear_rowcol_meta(
    const at::Tensor& x_bf16, const at::Tensor& w16,
    const c10::optional<at::Tensor>&, int64_t,
    const c10::optional<at::Tensor>&, int64_t) {
  auto out_sizes = x_bf16.sym_sizes().vec();
  out_sizes.back() = w16.sym_size(0);
  return at::empty_symint(out_sizes, x_bf16.options().dtype(torch::kBFloat16));
}

inline at::Tensor bf16_linear_rowcol_f32_meta(
    const at::Tensor& x_bf16, const at::Tensor& w16,
    const c10::optional<at::Tensor>&, int64_t,
    const c10::optional<at::Tensor>&, int64_t) {
  auto out_sizes = x_bf16.sym_sizes().vec();
  out_sizes.back() = w16.sym_size(0);
  return at::empty_symint(out_sizes, x_bf16.options().dtype(torch::kFloat32));
}

inline at::Tensor bf16_linear_prepacked_meta(
    const at::Tensor& x16, const at::Tensor&, const at::Tensor& w16,
    const c10::optional<at::Tensor>&, int64_t,
    const c10::optional<at::Tensor>&, int64_t) {
  auto out_sizes = x16.sym_sizes().vec();
  out_sizes.back() = w16.sym_size(0);
  return at::empty_symint(out_sizes, x16.options().dtype(torch::kBFloat16));
}

inline std::tuple<at::Tensor, at::Tensor> bf16_rmsnorm_pack_meta(
    const at::Tensor& x, const at::Tensor&, double, bool) {
  return {
      at::empty_symint(x.sym_sizes(), x.options().dtype(torch::kFloat16)),
      at::empty_symint({x.sym_size(0)}, x.options().dtype(torch::kInt16)),
  };
}

inline std::tuple<at::Tensor, at::Tensor> bf16_add_rmsnorm_pack_meta(
    const at::Tensor& x, at::Tensor&, const at::Tensor&, double, bool) {
  return {
      at::empty_symint(x.sym_sizes(), x.options().dtype(torch::kFloat16)),
      at::empty_symint({x.sym_size(0)}, x.options().dtype(torch::kInt16)),
  };
}

inline std::tuple<at::Tensor, at::Tensor> bf16_gate_up_act_pack_meta(
    const c10::optional<at::Tensor>& x_bf16,
    const c10::optional<at::Tensor>& x16_opt,
    const c10::optional<at::Tensor>&,
    const at::Tensor& w_gu16,
    const c10::optional<at::Tensor>&, int64_t, int64_t, int64_t) {
  const at::Tensor& x_ref = (x16_opt.has_value() && x16_opt->defined())
                                ? *x16_opt
                                : x_bf16.value();
  auto out_sizes = x_ref.sym_sizes().vec();
  out_sizes.back() = w_gu16.sym_size(0) / 2;
  c10::SymInt M = 1;
  for (size_t i = 0; i + 1 < out_sizes.size(); ++i) M = M * out_sizes[i];
  return {
      at::empty_symint(out_sizes, w_gu16.options().dtype(torch::kFloat16)),
      at::empty_symint({M}, w_gu16.options().dtype(torch::kInt16)),
  };
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_qk_rmsnorm_rope_gate_fp16_meta(
    const at::Tensor& q_gate, const at::Tensor& k, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, double, int64_t num_q_heads, int64_t num_kv_heads,
    int64_t head_dim, int64_t, double, int64_t, int64_t) {
  auto n = q_gate.sym_size(0);
  auto q_out = at::empty_symint({n, c10::SymInt(num_q_heads * head_dim)}, q_gate.options());
  auto k_out = at::empty_symint({n, c10::SymInt(num_kv_heads * head_dim)}, k.options());
  auto g_out = at::empty_symint({n, c10::SymInt(num_q_heads * head_dim)}, q_gate.options());
  return {q_out, k_out, g_out};
}

inline at::Tensor fused_sigmoid_gate_mul_fp16_meta(
    const at::Tensor& x, const at::Tensor&) {
  return at::empty_like(x);
}

inline void sw_prefill_bf16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    int64_t, double, int64_t, double) {}

inline void bidir_attn_d128_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
    const at::Tensor&, int64_t, double) {}

inline void bidir_attn_d128_bf16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
    const at::Tensor&, int64_t, double) {}

inline std::tuple<at::Tensor, at::Tensor> dlm_argmax_conf_meta(
    const at::Tensor& logits, int64_t) {
  auto n = logits.sym_size(0);
  auto idx = at::empty_symint({n}, logits.options().dtype(torch::kInt64));
  auto conf = at::empty_symint({n}, logits.options().dtype(torch::kFloat32));
  return {idx, conf};
}

inline void dlm_masked_lm_head_argmax_conf_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t) {}

inline void qkv_rope_inplace_fp16_meta(
    at::Tensor&, const at::Tensor&, const at::Tensor&,
    int64_t, int64_t, int64_t, int64_t, bool) {}

inline void gdn_chunk_prefill_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, at::Tensor&,
    const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&, double) {}

inline void fused_conv1d_post_conv_prefill_fp16_meta(
    const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
    at::Tensor&, const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    at::Tensor&, at::Tensor&) {}

inline void gdn_prefill_full_fp16_meta(
    const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
    at::Tensor&, at::Tensor&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    int64_t, double) {}

inline void gdn_prefill_full_norm_fp16_meta(
    const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
    at::Tensor&, at::Tensor&, const c10::optional<at::Tensor>&,
    const c10::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, int64_t, double, double, bool, bool) {}

inline void gdn_decode_fused_fp16_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const c10::optional<at::Tensor>&, at::Tensor&, at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, int64_t, double, double, bool) {}

}  // namespace attpatt_v100

TORCH_LIBRARY(_attpatt_v100_ops, m) {
  m.def(
      "moe_decode_fp16(Tensor x, Tensor w1, Tensor w2, Tensor topk_weights, "
      "Tensor topk_ids, Tensor? expert_map, Tensor(a!) inter, Tensor(b!) cache3, "
      "Tensor(c!) scratch_i32, Tensor(d!) out) -> Tensor(d!)");
  m.def(
      "bf16_pack_groups_inplace_auto(Tensor(a!) w_buf, Tensor(b!) ws_buf, "
      "int num_groups_coarse, int num_groups_fine, int target_exp=15) -> (Tensor, int, int, float)");
  m.def(
      "moe_decode_bf16_packed(Tensor x, Tensor w1, Tensor w2, "
      "Tensor? ew1_exp, Tensor? ew1_rows, Tensor? ew2_exp, Tensor? ew2_rows, "
      "Tensor topk_weights, Tensor topk_ids, Tensor? expert_map, "
      "Tensor(a!) inter, Tensor(b!) cache3, Tensor(c!) scratch_i32, "
      "Tensor(d!) x16_ws, Tensor(e!) ex_ws, Tensor(f!) ei_ws, "
      "Tensor(g!) out, int act_type=0) -> Tensor(g!)");
  m.def(
      "skinny_gemm_fp16(Tensor x, Tensor w, Tensor? bias, Tensor(a!) ws, "
      "Tensor(b!) y) -> Tensor(b!)");
  m.def(
      "skinny_gemm_bf16_packed(Tensor x_bf16, Tensor w16, Tensor? ew_rows, "
      "int ew_scalar, Tensor? bias, Tensor(a!) ws, Tensor(b!) y_bf16) -> Tensor(b!)");
  m.def(
      "skinny_gemm_bf16_prepacked(Tensor x16, Tensor ex, Tensor w16, Tensor? ew_rows, "
      "int ew_scalar, Tensor? bias, Tensor(a!) ws, Tensor(b!) y_bf16) -> Tensor(b!)");
  m.def(
      "bf16_unpack_fp16_embedding(Tensor w16, Tensor ew_i16, Tensor indices, "
      "int padding_idx=-1) -> Tensor");
  m.def(
      "bf16_linear_rowcol(Tensor x_bf16, Tensor w16, Tensor? ew_rows, int ew_scalar, "
      "Tensor? bias, int chunk_mb=256) -> Tensor");
  m.def(
      "bf16_linear_rowcol_f32(Tensor x_bf16, Tensor w16, Tensor? ew_rows, int ew_scalar, "
      "Tensor? bias, int chunk_mb=256) -> Tensor");
  m.def(
      "bf16_linear_prepacked(Tensor x16, Tensor ex, Tensor w16, Tensor? ew_rows, "
      "int ew_scalar, Tensor? bias, int chunk_mb=256) -> Tensor");
  m.def(
      "bf16_rmsnorm_pack(Tensor x, Tensor weight, float eps, bool unit_offset=False) "
      "-> (Tensor, Tensor)");
  m.def(
      "bf16_add_rmsnorm_pack(Tensor x, Tensor(a!) residual, Tensor weight, float eps, "
      "bool unit_offset=False) -> (Tensor, Tensor)");
  m.def(
      "bf16_gate_up_act_pack(Tensor? x_bf16, Tensor? x16_opt, Tensor? ex_opt, "
      "Tensor w_gu16, Tensor? ew_gu, int ew_gu_scalar, int act_type, int chunk_mb=256) "
      "-> (Tensor, Tensor)");
  m.def(
      "decode_attn_fp16(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) out, "
      "Tensor block_table, Tensor seq_lens, Tensor(b!) scratch_f32, "
      "float scale, int window, float softcap) -> Tensor(a!)");
  m.def(
      "decode_attn_bf16(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) out, "
      "Tensor block_table, Tensor seq_lens, Tensor(b!) scratch_f32, "
      "float scale, int window, float softcap) -> Tensor(a!)");
  m.def(
      "fused_sample_topk_fp16(Tensor logits, Tensor idx_map, Tensor positions, "
      "Tensor temperature, Tensor top_k, Tensor top_p, Tensor min_p, Tensor seeds, "
      "Tensor rep_penalty, Tensor pres_penalty, Tensor prompt_bin_mask, Tensor output_bin_mask, "
      "Tensor(a!) scratch_i32, Tensor(b!) sampled_out, Tensor(c!) lp_ids_out, "
      "Tensor(d!) lp_vals_out, Tensor(e!) ranks_out, int max_k, int num_logprobs, "
      "bool want_logprobs, bool raw_logits_mode, bool has_penalties, bool use_fp64) -> ()");
  m.def(
      "fused_sample_topk_bf16(Tensor logits, Tensor idx_map, Tensor positions, "
      "Tensor temperature, Tensor top_k, Tensor top_p, Tensor min_p, Tensor seeds, "
      "Tensor rep_penalty, Tensor pres_penalty, Tensor prompt_bin_mask, Tensor output_bin_mask, "
      "Tensor(a!) scratch_i32, Tensor(b!) sampled_out, Tensor(c!) lp_ids_out, "
      "Tensor(d!) lp_vals_out, Tensor(e!) ranks_out, int max_k, int num_logprobs, "
      "bool want_logprobs, bool raw_logits_mode, bool has_penalties, bool use_fp64) -> ()");
  m.def(
      "gdn_chunk_prefill_fp16(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor? initial_state, Tensor? cu_seqlens, Tensor? chunk_indices, "
      "Tensor? chunk_offsets, Tensor(a!) out, Tensor(b!)? final_state, "
      "Tensor(c!)? scratch_f16, float scale) -> ()");
  m.def(
      "fused_conv1d_post_conv_prefill_fp16(Tensor mixed_qkv, Tensor conv_w, Tensor? conv_b, "
      "Tensor(a!) conv_state, Tensor? has_initial_state, Tensor? cache_indices, "
      "Tensor query_start_loc, Tensor chunk_indices, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor(b!) q_out, Tensor(c!) k_out, "
      "Tensor(d!) v_out, Tensor(e!) g_out, Tensor(f!) beta_out) -> ()");
  m.def(
      "gdn_prefill_full_fp16(Tensor mixed_qkv, Tensor conv_w, Tensor? conv_b, "
      "Tensor(a!) conv_state, Tensor(b!) ssm_state, Tensor? conv_has_initial_state, "
      "Tensor? conv_cache_indices, Tensor ssm_state_indices, Tensor ssm_has_initial_state, "
      "Tensor query_start_loc, Tensor chunk_indices, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor(c!) out, Tensor(d!) scratch_f16, "
      "Tensor(e!) scratch_f32, int num_k_heads, float scale) -> ()");
  m.def(
      "gdn_prefill_full_norm_fp16(Tensor mixed_qkv, Tensor conv_w, Tensor? conv_b, "
      "Tensor(a!) conv_state, Tensor(b!) ssm_state, Tensor? conv_has_initial_state, "
      "Tensor? conv_cache_indices, Tensor ssm_state_indices, Tensor ssm_has_initial_state, "
      "Tensor query_start_loc, Tensor chunk_indices, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor z_flat, Tensor norm_weight, Tensor(c!) out, "
      "Tensor(d!) scratch_f16, Tensor(e!) scratch_f32, int num_k_heads, float scale, "
      "float norm_eps, bool norm_before_gate, bool is_silu) -> ()");
  m.def(
      "sw_prefill_fp16(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) out, "
      "Tensor block_table, Tensor cu_seqlens_q, Tensor seqused_k, "
      "int max_seqlen_q, float scale, int window, float softcap) -> ()");
  m.def(
      "sw_prefill_bf16(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) out, "
      "Tensor block_table, Tensor cu_seqlens_q, Tensor seqused_k, "
      "int max_seqlen_q, float scale, int window, float softcap) -> ()");
  m.def(
      "prewarm_attn_carveouts(int device_index=-1) -> ()",
      &attpatt_v100::prewarm_all_carveouts);
  m.def(
      "clear_bf16_f32_scratch() -> ()",
      &attpatt_v100::clear_bf16_f32_scratch);
  m.def(
      "prefill_gemm_fp16(Tensor x, Tensor w, Tensor? bias, Tensor(a!) y) -> bool");
  m.def(
      "rmsnorm_fp16(Tensor x, Tensor weight, float eps, bool unit_offset) -> Tensor");
  m.def(
      "fused_add_rmsnorm_fp16(Tensor(a!) x, Tensor(b!) residual, Tensor weight, "
      "float eps, bool unit_offset) -> ()");
  m.def(
      "fused_post_add_pre_rmsnorm_fp16(Tensor x, Tensor residual, Tensor w_post, "
      "Tensor w_pre, float eps, bool unit_offset) -> (Tensor, Tensor)");
  m.def(
      "fused_qkv_norm_rope_fp16(Tensor(a!) qkv, Tensor? q_w, Tensor? k_w, "
      "Tensor positions, Tensor cos_sin_cache, int q_size, int kv_size, "
      "int head_dim, int rotary_dim, float eps, bool unit_offset, "
      "bool is_neox, bool has_v_norm) -> ()");
  m.def(
      "fused_post_add_scale_rmsnorm_fp16(Tensor x, Tensor residual, Tensor w_post, "
      "Tensor? scale_opt, float eps, bool unit_offset) -> Tensor");
  m.def(
      "fused_post_add_scale_pre_rmsnorm_fp16(Tensor x, Tensor residual, Tensor w_post, "
      "Tensor w_pre, Tensor scale, float eps, bool unit_offset) -> (Tensor, Tensor)");
  m.def(
      "fused_gdn_gated_rmsnorm_fp16(Tensor x, Tensor z, Tensor weight, Tensor(a!) out, "
      "float eps, int num_v_heads, int head_v_dim, bool norm_before_gate, bool is_silu) -> ()");
  m.def(
      "fused_act_and_mul_fp16(Tensor x, int act_type) -> Tensor");
  m.def(
      "gdn_decode_fused_fp16(Tensor mixed_qkv, Tensor z, Tensor b, Tensor a, "
      "Tensor conv_w, Tensor? conv_b, Tensor(a!) conv_state, Tensor(b!) ssm_state, "
      "Tensor A_log, Tensor dt_bias, Tensor norm_weight, Tensor state_indices, "
      "Tensor(c!) out, Tensor(d!) scratch_f32, Tensor(e!) done_cnt, "
      "int num_k_heads, float scale, float norm_eps, bool is_silu) -> ()");
  m.def(
      "mla_decode_fp16(Tensor q, Tensor kv_cache, Tensor block_table, Tensor seq_lens, "
      "Tensor(a!) out, Tensor(b!) lse, Tensor(c!) scratch_f32, "
      "float scale, int window, int num_kv_splits) -> ()");
  m.def(
      "fused_gate_up_act_mul_fp16(Tensor x, Tensor w, int act_type) -> Tensor");
  m.def(
      "fused_ple_gate_gelu_mul_fp16(Tensor x, Tensor w_gate, Tensor ple_in) -> Tensor");
  m.def(
      "reshape_and_cache_fp16(Tensor key, Tensor value, Tensor(a!) kv_cache, Tensor slot_mapping) -> ()");
  m.def(
      "reshape_and_cache_bf16(Tensor key, Tensor value, Tensor(a!) kv_cache, Tensor slot_mapping) -> ()");
  m.def(
      "fused_qk_rmsnorm_rope_gate_fp16(Tensor q_gate, Tensor k, Tensor q_weight, Tensor k_weight, "
      "Tensor cos_sin_cache, Tensor positions, float eps, int num_q_heads, int num_kv_heads, "
      "int head_dim, int rotary_dim, float norm_beta, int mrope_section_h, int mrope_section_w) "
      "-> (Tensor, Tensor, Tensor)");
  m.def(
      "fused_sigmoid_gate_mul_fp16(Tensor x, Tensor gate) -> Tensor");
  m.def(
      "bidir_attn_d128_fp16(Tensor q, Tensor k, Tensor v, Tensor(a!) out, "
      "Tensor cu_seqlens, int max_seqlen, float scale) -> ()");
  m.def(
      "bidir_attn_d128_bf16(Tensor q, Tensor k, Tensor v, Tensor(a!) out, "
      "Tensor cu_seqlens, int max_seqlen, float scale) -> ()");
  m.def(
      "dlm_argmax_conf(Tensor logits, int mode) -> (Tensor, Tensor)");
  m.def(
      "dlm_masked_lm_head_argmax_conf(Tensor hidden_states, Tensor hidden_rows, "
      "Tensor flat_idx, Tensor is_masked_flat, Tensor lm_head_weight, "
      "Tensor(a!) x0_flat, Tensor(b!) conf_flat, Tensor(c!) compact_hidden, "
      "Tensor(d!) compact_src, Tensor(e!) compact_flat, Tensor(f!) logits_ws, "
      "Tensor(g!) d_num_masked, int org_vocab_size, int mode) -> ()");
  m.def(
      "qkv_rope_inplace_fp16(Tensor(a!) qkv, Tensor positions, Tensor cos_sin_cache, "
      "int q_size, int kv_size, int head_dim, int rotary_dim, bool is_neox) -> ()");
}

TORCH_LIBRARY_IMPL(_attpatt_v100_ops, CUDA, m) {
  m.impl("moe_decode_fp16", &attpatt_v100::moe_decode_fp16);
  m.impl("bf16_pack_groups_inplace_auto", &attpatt_v100::bf16_pack_groups_inplace_auto);
  m.impl("moe_decode_bf16_packed", &attpatt_v100::moe_decode_bf16_packed);
  m.impl("skinny_gemm_fp16", &attpatt_v100::skinny_gemm_fp16);
  m.impl("skinny_gemm_bf16_packed", &attpatt_v100::skinny_gemm_bf16_packed);
  m.impl("skinny_gemm_bf16_prepacked", &attpatt_v100::skinny_gemm_bf16_prepacked);
  m.impl("bf16_unpack_fp16_embedding", &attpatt_v100::bf16_unpack_fp16_embedding);
  m.impl("bf16_linear_rowcol", &attpatt_v100::bf16_linear_rowcol);
  m.impl("bf16_linear_rowcol_f32", &attpatt_v100::bf16_linear_rowcol_f32);
  m.impl("bf16_linear_prepacked", &attpatt_v100::bf16_linear_prepacked);
  m.impl("bf16_rmsnorm_pack", &attpatt_v100::bf16_rmsnorm_pack);
  m.impl("bf16_add_rmsnorm_pack", &attpatt_v100::bf16_add_rmsnorm_pack);
  m.impl("bf16_gate_up_act_pack", &attpatt_v100::bf16_gate_up_act_pack);
  m.impl("decode_attn_fp16", &attpatt_v100::decode_attn_fp16);
  m.impl("decode_attn_bf16", &attpatt_v100::decode_attn_bf16);
  m.impl("fused_sample_topk_fp16", &attpatt_v100::fused_sample_topk_fp16);
  m.impl("fused_sample_topk_bf16", &attpatt_v100::fused_sample_topk_bf16);
  m.impl("gdn_chunk_prefill_fp16", &attpatt_v100::gdn_chunk_prefill_fp16);
  m.impl("fused_conv1d_post_conv_prefill_fp16", &attpatt_v100::fused_conv1d_post_conv_prefill_fp16);
  m.impl("gdn_prefill_full_fp16", &attpatt_v100::gdn_prefill_full_fp16);
  m.impl("gdn_prefill_full_norm_fp16", &attpatt_v100::gdn_prefill_full_norm_fp16);
  m.impl("sw_prefill_fp16", &attpatt_v100::sw_prefill_fp16);
  m.impl("sw_prefill_bf16", &attpatt_v100::sw_prefill_bf16);
  m.impl("prefill_gemm_fp16", &attpatt_v100::prefill_gemm_fp16);
  m.impl("rmsnorm_fp16", &attpatt_v100::rmsnorm_fp16);
  m.impl("fused_add_rmsnorm_fp16", &attpatt_v100::fused_add_rmsnorm_fp16);
  m.impl("fused_post_add_pre_rmsnorm_fp16", &attpatt_v100::fused_post_add_pre_rmsnorm_fp16);
  m.impl("fused_qkv_norm_rope_fp16", &attpatt_v100::fused_qkv_norm_rope_fp16);
  m.impl("fused_post_add_scale_rmsnorm_fp16", &attpatt_v100::fused_post_add_scale_rmsnorm_fp16);
  m.impl("fused_post_add_scale_pre_rmsnorm_fp16", &attpatt_v100::fused_post_add_scale_pre_rmsnorm_fp16);
  m.impl("fused_gdn_gated_rmsnorm_fp16", &attpatt_v100::fused_gdn_gated_rmsnorm_fp16);
  m.impl("fused_act_and_mul_fp16", &attpatt_v100::fused_act_and_mul_fp16);
  m.impl("gdn_decode_fused_fp16", &attpatt_v100::gdn_decode_fused_fp16);
  m.impl("mla_decode_fp16", &attpatt_v100::mla_decode_fp16);
  m.impl("fused_gate_up_act_mul_fp16", &attpatt_v100::fused_gate_up_act_mul_fp16);
  m.impl("fused_ple_gate_gelu_mul_fp16", &attpatt_v100::fused_ple_gate_gelu_mul_fp16);
  m.impl("reshape_and_cache_fp16", &attpatt_v100::reshape_and_cache_fp16);
  m.impl("reshape_and_cache_bf16", &attpatt_v100::reshape_and_cache_bf16);
  m.impl("fused_qk_rmsnorm_rope_gate_fp16", &attpatt_v100::fused_qk_rmsnorm_rope_gate_fp16);
  m.impl("fused_sigmoid_gate_mul_fp16", &attpatt_v100::fused_sigmoid_gate_mul_fp16);
  m.impl("bidir_attn_d128_fp16", &attpatt_v100::bidir_attn_d128_fp16);
  m.impl("bidir_attn_d128_bf16", &attpatt_v100::bidir_attn_d128_bf16);
  m.impl("dlm_argmax_conf", &attpatt_v100::dlm_argmax_conf);
  m.impl("dlm_masked_lm_head_argmax_conf", &attpatt_v100::dlm_masked_lm_head_argmax_conf);
  m.impl("qkv_rope_inplace_fp16", &attpatt_v100::qkv_rope_inplace_fp16);
}

TORCH_LIBRARY_IMPL(_attpatt_v100_ops, Meta, m) {
  m.impl("moe_decode_fp16", &attpatt_v100::moe_decode_fp16_meta);
  m.impl("skinny_gemm_fp16", &attpatt_v100::skinny_gemm_fp16_meta);
  m.impl("decode_attn_fp16", &attpatt_v100::decode_attn_fp16_meta);
  m.impl("fused_sample_topk_fp16", &attpatt_v100::fused_sample_topk_fp16_meta);
  m.impl("mla_decode_fp16", &attpatt_v100::mla_decode_fp16_meta);
  m.impl("prefill_gemm_fp16", &attpatt_v100::prefill_gemm_fp16_meta);
  m.impl("sw_prefill_fp16", &attpatt_v100::sw_prefill_fp16_meta);
  m.impl("rmsnorm_fp16", &attpatt_v100::rmsnorm_fp16_meta);
  m.impl("fused_add_rmsnorm_fp16", &attpatt_v100::fused_add_rmsnorm_fp16_meta);
  m.impl("fused_post_add_pre_rmsnorm_fp16", &attpatt_v100::fused_post_add_pre_rmsnorm_fp16_meta);
  m.impl("fused_qkv_norm_rope_fp16", &attpatt_v100::fused_qkv_norm_rope_fp16_meta);
  m.impl("fused_post_add_scale_rmsnorm_fp16", &attpatt_v100::fused_post_add_scale_rmsnorm_fp16_meta);
  m.impl("fused_post_add_scale_pre_rmsnorm_fp16", &attpatt_v100::fused_post_add_scale_pre_rmsnorm_fp16_meta);
  m.impl("fused_gdn_gated_rmsnorm_fp16", &attpatt_v100::fused_gdn_gated_rmsnorm_fp16_meta);
  m.impl("fused_act_and_mul_fp16", &attpatt_v100::fused_act_and_mul_fp16_meta);
  m.impl("fused_gate_up_act_mul_fp16", &attpatt_v100::fused_gate_up_act_mul_fp16_meta);
  m.impl("fused_ple_gate_gelu_mul_fp16", &attpatt_v100::fused_ple_gate_gelu_mul_fp16_meta);
  m.impl("reshape_and_cache_fp16", &attpatt_v100::reshape_and_cache_fp16_meta);
  m.impl("reshape_and_cache_bf16", &attpatt_v100::reshape_and_cache_bf16_meta);
  m.impl("decode_attn_bf16", &attpatt_v100::decode_attn_bf16_meta);
  m.impl("fused_sample_topk_bf16", &attpatt_v100::fused_sample_topk_bf16_meta);
  m.impl("skinny_gemm_bf16_packed", &attpatt_v100::skinny_gemm_bf16_packed_meta);
  m.impl("skinny_gemm_bf16_prepacked", &attpatt_v100::skinny_gemm_bf16_prepacked_meta);
  m.impl("bf16_pack_groups_inplace_auto", &attpatt_v100::bf16_pack_groups_inplace_auto_meta);
  m.impl("moe_decode_bf16_packed", &attpatt_v100::moe_decode_bf16_packed_meta);
  m.impl("bf16_unpack_fp16_embedding", &attpatt_v100::bf16_unpack_fp16_embedding_meta);
  m.impl("bf16_linear_rowcol", &attpatt_v100::bf16_linear_rowcol_meta);
  m.impl("bf16_linear_rowcol_f32", &attpatt_v100::bf16_linear_rowcol_f32_meta);
  m.impl("bf16_linear_prepacked", &attpatt_v100::bf16_linear_prepacked_meta);
  m.impl("bf16_rmsnorm_pack", &attpatt_v100::bf16_rmsnorm_pack_meta);
  m.impl("bf16_add_rmsnorm_pack", &attpatt_v100::bf16_add_rmsnorm_pack_meta);
  m.impl("bf16_gate_up_act_pack", &attpatt_v100::bf16_gate_up_act_pack_meta);
  m.impl("fused_qk_rmsnorm_rope_gate_fp16", &attpatt_v100::fused_qk_rmsnorm_rope_gate_fp16_meta);
  m.impl("fused_sigmoid_gate_mul_fp16", &attpatt_v100::fused_sigmoid_gate_mul_fp16_meta);
  m.impl("sw_prefill_bf16", &attpatt_v100::sw_prefill_bf16_meta);
  m.impl("bidir_attn_d128_fp16", &attpatt_v100::bidir_attn_d128_fp16_meta);
  m.impl("bidir_attn_d128_bf16", &attpatt_v100::bidir_attn_d128_bf16_meta);
  m.impl("dlm_argmax_conf", &attpatt_v100::dlm_argmax_conf_meta);
  m.impl("dlm_masked_lm_head_argmax_conf", &attpatt_v100::dlm_masked_lm_head_argmax_conf_meta);
  m.impl("qkv_rope_inplace_fp16", &attpatt_v100::qkv_rope_inplace_fp16_meta);
  m.impl("gdn_chunk_prefill_fp16", &attpatt_v100::gdn_chunk_prefill_fp16_meta);
  m.impl("fused_conv1d_post_conv_prefill_fp16", &attpatt_v100::fused_conv1d_post_conv_prefill_fp16_meta);
  m.impl("gdn_prefill_full_fp16", &attpatt_v100::gdn_prefill_full_fp16_meta);
  m.impl("gdn_prefill_full_norm_fp16", &attpatt_v100::gdn_prefill_full_norm_fp16_meta);
  m.impl("gdn_decode_fused_fp16", &attpatt_v100::gdn_decode_fused_fp16_meta);
}

#ifdef ATTPATT_V100_CMAKE_EXT
REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
#endif
