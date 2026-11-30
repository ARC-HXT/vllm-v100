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
}

TORCH_LIBRARY_IMPL(_attpatt_v100_ops, CUDA, m) {
  m.impl("moe_decode_fp16", &attpatt_v100::moe_decode_fp16);
  m.impl("skinny_gemm_fp16", &attpatt_v100::skinny_gemm_fp16);
  m.impl("decode_attn_fp16", &attpatt_v100::decode_attn_fp16);
}

#ifdef ATTPATT_V100_CMAKE_EXT
REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
#endif
