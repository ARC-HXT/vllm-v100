// SPDX-License-Identifier: Apache-2.0
// PyTorch custom op registrations for hand-written V100 (sm_70) decode CUDA kernels.
#include <torch/all.h>
#include <torch/library.h>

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

}  // namespace attpatt_v100

TORCH_LIBRARY(_attpatt_v100_ops, m) {
  m.def(
      "moe_decode_fp16(Tensor x, Tensor w1, Tensor w2, Tensor topk_weights, Tensor topk_ids, "
      "Tensor(a!) inter, Tensor(b!) cache3, Tensor(c!) scratch_i32, Tensor(d!) out) -> Tensor(d!)");
  m.impl("moe_decode_fp16", torch::kCUDA, &attpatt_v100::moe_decode_fp16);

  m.def(
      "skinny_gemm_fp16(Tensor x, Tensor w, Tensor? bias, Tensor(a!) ws, Tensor(b!) y) -> Tensor(b!)");
  m.impl("skinny_gemm_fp16", torch::kCUDA, &attpatt_v100::skinny_gemm_fp16);
}
