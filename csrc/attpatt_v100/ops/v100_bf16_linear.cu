// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Thin BF16 Linear, Unified Grouped Pack, and Embedding Unpack.
// Delegates 100% of pack/audit/quantize/epilogue kernels to volta_bf16::core
// and FP16->FP32 GEMM to the shared zero-workspace cuBLASLt dispatcher.

#include "format.cuh"
#include "kernels.cuh"

#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <tuple>

namespace attpatt_v100 {

void prewarm_cublaslt_for_device(int32_t dev);
bool cublaslt_gemm_f16_to_f32(
    const at::Tensor& x16, const at::Tensor& w16, at::Tensor& c_f32);

namespace {

inline void check_cuda(cudaError_t err, const char* op) {
  TORCH_CHECK(err == cudaSuccess, "attpatt_v100::", op, ": ", cudaGetErrorString(err));
}

template <bool OUT_FP32>
at::Tensor bf16_linear_rowcol_impl(
    const at::Tensor& x_bf16, const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows, int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias, int64_t chunk_mb) {
  TORCH_CHECK(x_bf16.is_cuda() && x_bf16.dtype() == torch::kBFloat16 && x_bf16.dim() >= 1);
  const auto dev = x_bf16.device();
  TORCH_CHECK(w16.is_cuda() && w16.device() == dev && w16.dtype() == torch::kFloat16 &&
              w16.dim() == 2 && w16.stride(1) == 1 && w16.stride(0) >= w16.size(1));
  const int64_t N = w16.size(0), K = w16.size(1);
  TORCH_CHECK(x_bf16.size(-1) == K, "bf16_linear_rowcol K mismatch");

  at::Tensor ew_c, bias_c;
  const int16_t* eb_base = nullptr;
  bool ew_is_scalar_tensor = false;
  if (ew_rows.has_value() && ew_rows->defined()) {
    TORCH_CHECK(ew_rows->is_cuda() && ew_rows->device() == dev &&
                ew_rows->dtype() == torch::kInt16 && ew_rows->dim() == 1 &&
                (ew_rows->size(0) == N || ew_rows->size(0) == 1));
    ew_c = ew_rows->contiguous();
    if (ew_c.size(0) == 1) {
      ew_is_scalar_tensor = true;
    } else {
      eb_base = ew_c.data_ptr<int16_t>();
    }
  }
  const bool has_bias = bias.has_value() && bias->defined();
  bool bias_f32 = false;
  if (has_bias) {
    const auto& b = bias.value();
    TORCH_CHECK(b.is_cuda() && b.device() == dev && b.dim() == 1 && b.size(0) == N &&
                (OUT_FP32 ? (b.dtype() == torch::kBFloat16 || b.dtype() == torch::kFloat32)
                          : (b.dtype() == torch::kBFloat16)));
    bias_f32 = OUT_FP32 && (b.dtype() == torch::kFloat32);
    bias_c = b.contiguous();
  }

  auto out_sizes = x_bf16.sizes().vec();
  out_sizes.back() = N;
  const auto out_dtype = OUT_FP32 ? torch::kFloat32 : torch::kBFloat16;
  at::Tensor out = at::empty(out_sizes, x_bf16.options().dtype(out_dtype));
  const int64_t M = (K > 0) ? (x_bf16.numel() / K) : (out.numel() / std::max<int64_t>(1, N));
  if (M == 0 || N == 0) return out;
  if (K == 0) {
    if (has_bias) out.view({M, N}).copy_(bias_c.to(out_dtype).unsqueeze(0).expand({M, N}));
    else out.zero_();
    return out;
  }
  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  at::Tensor x2 = (x_bf16.dim() == 2 && x_bf16.stride(1) == 1 && x_bf16.stride(0) >= K)
                      ? x_bf16 : x_bf16.contiguous().view({M, K});
  at::Tensor a16 = at::empty({M, K}, x_bf16.options().dtype(torch::kFloat16));
  at::Tensor ea = at::empty({M}, x_bf16.options().dtype(torch::kInt16));
  check_cuda(volta_bf16::core::quantize_rows(
      reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr()),
      reinterpret_cast<__half*>(a16.data_ptr()), ea.data_ptr<int16_t>(),
      M, K, x2.stride(0), x2.stride(1), K, volta_bf16::core::kDefaultTargetExp, stream),
      "quantize_rows");
  if (ew_is_scalar_tensor) {
    ea.add_(ew_c);
  }

  const int64_t chunk_bytes = std::max<int64_t>(16, chunk_mb) * 1024LL * 1024LL;
  int64_t n_chunk = N, m_chunk = M;
  if (M * N * static_cast<int64_t>(sizeof(float)) > chunk_bytes) {
    const int64_t max_el = chunk_bytes / static_cast<int64_t>(sizeof(float));
    const int64_t nc = max_el / std::max<int64_t>(1, M);
    n_chunk = (nc >= 128) ? std::min<int64_t>(N, (nc / 128) * 128) : std::min<int64_t>(N, 128);
    if (nc < 128) {
      const int64_t mc = max_el / std::max<int64_t>(1, n_chunk);
      m_chunk = std::max<int64_t>(1, std::min<int64_t>(M, mc >= 64 ? (mc / 64) * 64 : mc));
    }
  }

  const bool inplace_f32 = OUT_FP32 && (m_chunk == M) && (n_chunk == N);
  at::Tensor scratch = inplace_f32
      ? out.view({M, N}) : at::empty({m_chunk, n_chunk}, x_bf16.options().dtype(torch::kFloat32));
  const int16_t* ea_base = ea.data_ptr<int16_t>();
  const int eb_s = (eb_base || ew_is_scalar_tensor) ? 0 : static_cast<int>(ew_scalar);

  for (int64_t m0 = 0; m0 < M; m0 += m_chunk) {
    const int64_t mc = std::min<int64_t>(m_chunk, M - m0);
    at::Tensor a_sub = a16.narrow(0, m0, mc);
    for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
      const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
      at::Tensor w_sub = w16.narrow(0, n0, nc);
      at::Tensor c_sub = inplace_f32
          ? scratch : scratch.view({-1}).narrow(0, 0, mc * nc).view({mc, nc});
      TORCH_CHECK(cublaslt_gemm_f16_to_f32(a_sub, w_sub, c_sub),
                  "cublaslt_gemm_f16_to_f32 failed for M=", mc, " N=", nc, " K=", K);
      const int16_t* eb_slice = eb_base ? (eb_base + n0) : nullptr;
      if constexpr (OUT_FP32) {
        const __nv_bfloat16* b16 = (has_bias && !bias_f32)
            ? (reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr()) + n0) : nullptr;
        const float* b32 = (has_bias && bias_f32) ? (bias_c.data_ptr<float>() + n0) : nullptr;
        check_cuda(volta_bf16::core::epilogue_ldexp_2d_f32(
            c_sub.data_ptr<float>(), ea_base + m0, eb_slice, b16, b32,
            out.data_ptr<float>() + m0 * N + n0, mc, nc, N, 1, 1.0f, stream, eb_s),
            "epilogue_ldexp_2d_f32");
      } else {
        const __nv_bfloat16* b16 = has_bias
            ? (reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr()) + n0) : nullptr;
        check_cuda(volta_bf16::core::epilogue_ldexp_2d(
            c_sub.data_ptr<float>(), ea_base + m0, eb_slice, b16, 0, has_bias ? 1 : 0,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) + m0 * N + n0,
            mc, nc, N, 1, 1.0f, has_bias ? 1.0f : 0.0f, stream, eb_s),
            "epilogue_ldexp_2d");
      }
    }
  }
  return out;
}

}  // namespace

std::tuple<at::Tensor, int64_t, int64_t, double> bf16_pack_groups_inplace_auto(
    at::Tensor& w_buf, at::Tensor& ws_buf,
    int64_t num_groups_coarse, int64_t num_groups_fine, int64_t target_exp) {
  TORCH_CHECK(w_buf.is_cuda() && w_buf.dtype() == torch::kBFloat16 && w_buf.is_contiguous());
  const auto dev = w_buf.device();
  TORCH_CHECK(ws_buf.is_cuda() && ws_buf.device() == dev &&
              (ws_buf.dtype() == torch::kInt32 || ws_buf.dtype() == torch::kUInt32) &&
              ws_buf.is_contiguous() && ws_buf.numel() >= 1);
  TORCH_CHECK(num_groups_coarse >= 0 && num_groups_fine >= 0 &&
              target_exp >= -1000 && target_exp <= 1000);

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  prewarm_cublaslt_for_device(dev.index());

  const int64_t numel = w_buf.numel();
  if (numel == 0) {
    at::Tensor ew_c = at::zeros({num_groups_coarse}, w_buf.options().dtype(torch::kInt16));
    w_buf.unsafeGetTensorImpl()->bump_version();
    return {ew_c, 0, 0, 0.0};
  }
  TORCH_CHECK(num_groups_coarse >= 1,
              "bf16_pack_groups_inplace_auto: num_groups_coarse must be >= 1 for non-empty tensor");
  TORCH_CHECK(numel % num_groups_coarse == 0 &&
              (num_groups_fine == 0 || numel % num_groups_fine == 0));
  at::Tensor ew_c = at::empty({num_groups_coarse}, w_buf.options().dtype(torch::kInt16));

  __nv_bfloat16* x_ptr = reinterpret_cast<__nv_bfloat16*>(w_buf.data_ptr());
  // Zero-init so upper 32-bit halves of uint32_t slots [1],[2] are defined for initcheck.
  at::Tensor audit_dev = at::zeros({3}, w_buf.options().dtype(torch::kInt64));
  uint64_t* audit_u64 = reinterpret_cast<uint64_t*>(audit_dev.data_ptr<int64_t>());

  auto audit_ro = [&](int64_t ng, int64_t ge, at::Tensor& ew_out) {
    at::Tensor tmp_ws;
    uint32_t* gws = nullptr;
    if (ng <= 128 && ge > 65536) {
      gws = (ws_buf.numel() >= ng)
                ? reinterpret_cast<uint32_t*>(ws_buf.data_ptr())
                : reinterpret_cast<uint32_t*>(
                      (tmp_ws = at::empty({ng}, w_buf.options().dtype(torch::kInt32))).data_ptr());
    }
    check_cuda(volta_bf16::core::audit_groups_bf16_to_fp16_ro(
        x_ptr, ng, ge, ew_out.data_ptr<int16_t>(), audit_u64,
        reinterpret_cast<uint32_t*>(audit_u64 + 1),
        reinterpret_cast<uint32_t*>(audit_u64 + 2), gws, static_cast<int>(target_exp), stream),
        "audit_groups_bf16_to_fp16_ro");
    uint64_t h[3] = {0ULL, 0ULL, 0ULL};
    check_cuda(cudaMemcpyAsync(h, audit_u64, sizeof(h), cudaMemcpyDeviceToHost, stream), "memcpy");
    check_cuda(cudaStreamSynchronize(stream), "sync");
    float err_f = 0.0f;
    uint32_t err_bits = static_cast<uint32_t>(h[1] & 0xFFFFFFFFULL);
    std::memcpy(&err_f, &err_bits, sizeof(err_f));
    return std::make_tuple(h[0], err_f, static_cast<uint32_t>(h[2] & 0xFFFFFFFFULL));
  };

  auto [loss_c, err_c, nf] = audit_ro(num_groups_coarse, numel / num_groups_coarse, ew_c);
  TORCH_CHECK(nf == 0u,
              "bf16_pack_groups_inplace_auto: non-finite (NaN/Inf) weight detected; "
              "refusing in-place pack so original BF16 tensor remains intact");

  bool use_fine = false;
  at::Tensor ew_f;
  uint64_t loss_f = loss_c;
  float err_f = err_c;
  if (loss_c != 0ULL && num_groups_fine > num_groups_coarse) {
    ew_f = at::empty({num_groups_fine}, w_buf.options().dtype(torch::kInt16));
    uint32_t nf_f = 0u;
    std::tie(loss_f, err_f, nf_f) = audit_ro(num_groups_fine, numel / num_groups_fine, ew_f);
    use_fine = (loss_f < loss_c) || (err_f < err_c);
  }

  at::Tensor& ew_sel = use_fine ? ew_f : ew_c;
  const int64_t ng_sel = use_fine ? num_groups_fine : num_groups_coarse;
  check_cuda(volta_bf16::core::convert_groups_bf16_to_fp16_inplace(
      x_ptr, ng_sel, numel / ng_sel, ew_sel.data_ptr<int16_t>(), stream),
      "convert_groups_bf16_to_fp16_inplace");
  w_buf.unsafeGetTensorImpl()->bump_version();
  return {ew_sel, use_fine ? 1 : 0,
          static_cast<int64_t>(use_fine ? loss_f : loss_c),
          static_cast<double>(use_fine ? err_f : err_c)};
}

at::Tensor bf16_unpack_fp16_embedding(
    const at::Tensor& w16, const at::Tensor& ew_i16,
    const at::Tensor& indices, int64_t padding_idx) {
  TORCH_CHECK(w16.is_cuda() && w16.dtype() == torch::kFloat16 &&
              w16.dim() == 2 && w16.stride(1) == 1);
  const auto dev = w16.device();
  const int64_t V = w16.size(0), H = w16.size(1);
  TORCH_CHECK(ew_i16.is_cuda() && ew_i16.device() == dev && ew_i16.dtype() == torch::kInt16 &&
              ew_i16.dim() == 1 && (ew_i16.numel() == 1 || ew_i16.numel() == V));
  TORCH_CHECK(indices.is_cuda() && indices.device() == dev &&
              (indices.dtype() == torch::kInt32 || indices.dtype() == torch::kInt64));
  auto out_sizes = indices.sizes().vec();
  out_sizes.push_back(H);
  at::Tensor out = at::empty(out_sizes, w16.options().dtype(torch::kBFloat16));
  const int64_t n = indices.numel();
  if (n == 0 || H == 0) return out;
  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  at::Tensor ew_c = ew_i16.contiguous(), idx_c = indices.contiguous();
  const bool per_row = (ew_c.numel() != 1);
  if (idx_c.dtype() == torch::kInt32) {
    check_cuda(volta_bf16::core::unpack_fp16_embedding_rows_i32(
        reinterpret_cast<const __half*>(w16.data_ptr()), ew_c.data_ptr<int16_t>(),
        idx_c.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        n, V, H, w16.stride(0), H, per_row, padding_idx, stream), "unpack_emb_i32");
  } else {
    check_cuda(volta_bf16::core::unpack_fp16_embedding_rows_i64(
        reinterpret_cast<const __half*>(w16.data_ptr()), ew_c.data_ptr<int16_t>(),
        idx_c.data_ptr<int64_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        n, V, H, w16.stride(0), H, per_row, padding_idx, stream), "unpack_emb_i64");
  }
  return out;
}

at::Tensor bf16_linear_rowcol(
    const at::Tensor& x, const at::Tensor& w16, const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar, const c10::optional<at::Tensor>& bias, int64_t chunk_mb) {
  return bf16_linear_rowcol_impl<false>(x, w16, ew_rows, ew_scalar, bias, chunk_mb);
}
at::Tensor bf16_linear_rowcol_f32(
    const at::Tensor& x, const at::Tensor& w16, const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar, const c10::optional<at::Tensor>& bias, int64_t chunk_mb) {
  return bf16_linear_rowcol_impl<true>(x, w16, ew_rows, ew_scalar, bias, chunk_mb);
}

}  // namespace attpatt_v100
