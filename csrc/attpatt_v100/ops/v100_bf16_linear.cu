// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Native BF16 Linear, Audited In-Place Packing, and Packed Embedding Lookup.
// Directly delegates to third_party/volta-bf16/volta_bf16/core/{format.cuh,kernels.cuh}
// (single numerical source of truth, zero duplicate TORCH_LIBRARY, zero wheel dependency).

#include "format.cuh"
#include "kernels.cuh"

#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <tuple>

namespace attpatt_v100 {
namespace {

static_assert(
    sizeof(unsigned long long) == sizeof(uint64_t),
    "uint64_t atomicAdd size mismatch");

inline void check_bf16_cuda(cudaError_t err, const char* op) {
  TORCH_CHECK(
      err == cudaSuccess,
      "attpatt_v100::", op, " CUDA error: ", cudaGetErrorString(err));
}

inline void check_bf16_cublas(cublasStatus_t st, const char* op) {
  TORCH_CHECK(
      st == CUBLAS_STATUS_SUCCESS,
      "attpatt_v100::", op, " cuBLAS error: ", static_cast<int>(st));
}

cublasHandle_t get_bf16_cublas_handle(int dev_idx, cudaStream_t stream) {
  static std::mutex mu;
  static std::array<cublasHandle_t, 64> handles{};
  TORCH_CHECK(
      dev_idx >= 0 && dev_idx < 64,
      "attpatt_v100: invalid CUDA device index: ", dev_idx);
  cublasHandle_t handle = nullptr;
  {
    std::lock_guard<std::mutex> lock(mu);
    handle = handles[dev_idx];
    if (handle == nullptr) {
      check_bf16_cublas(cublasCreate(&handle), "cublasCreate");
      check_bf16_cublas(
          cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH),
          "cublasSetMathMode");
      handles[dev_idx] = handle;
    }
  }
  check_bf16_cublas(cublasSetStream(handle, stream), "cublasSetStream");
  return handle;
}

__device__ __forceinline__ float ro_fmax_finite_bf16x2(float amax, uint32_t b2_bits) {
  const float f0 = volta_bf16::core::bf16_to_f32_fast(
      static_cast<uint16_t>(b2_bits & 0xFFFFu));
  const float f1 = volta_bf16::core::bf16_to_f32_fast(
      static_cast<uint16_t>(b2_bits >> 16));
  if (volta_bf16::core::is_finite_f32(f0)) amax = fmaxf(amax, fabsf(f0));
  if (volta_bf16::core::is_finite_f32(f1)) amax = fmaxf(amax, fabsf(f1));
  return amax;
}

__device__ __forceinline__ uint64_t ro_count_lossy_bf16x2(uint32_t b2_bits, int shift) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  const float f0 = volta_bf16::core::bf16_to_f32_fast(u0);
  const float f1 = volta_bf16::core::bf16_to_f32_fast(u1);
  const __half2 h2 = __floats2half2_rn(ldexpf(f0, shift), ldexpf(f1, shift));
  const float2 hf = __half22float2(h2);
  const __nv_bfloat162 r2 = __floats2bfloat162_rn(
      ldexpf(hf.x, -shift), ldexpf(hf.y, -shift));
  uint32_t r2_bits;
  std::memcpy(&r2_bits, &r2, sizeof(r2_bits));
  const uint16_t r0 = static_cast<uint16_t>(r2_bits & 0xFFFFu);
  const uint16_t r1 = static_cast<uint16_t>(r2_bits >> 16);
  const bool loss0 = ((u0 & 0x7F80u) == 0x7F80u) || (r0 != u0);
  const bool loss1 = ((u1 & 0x7F80u) == 0x7F80u) || (r1 != u1);
  return static_cast<uint64_t>(loss0) + static_cast<uint64_t>(loss1);
}

// ---------------------------------------------------------------------------
// Read-only pre-check kernels: NEVER mutate w_buf before loss_count == 0
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) bf16_ro_amax_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ max_bits_ws,
    int64_t numel8) {
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  float amax = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel8;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint4 v = __ldg(xv + i);
    amax = ro_fmax_finite_bf16x2(amax, v.x);
    amax = ro_fmax_finite_bf16x2(amax, v.y);
    amax = ro_fmax_finite_bf16x2(amax, v.z);
    amax = ro_fmax_finite_bf16x2(amax, v.w);
  }
  __shared__ float smem[32];
  amax = volta_bf16::core::block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.0f) {
    atomicMax(max_bits_ws, __float_as_uint(amax));
  }
}

__global__ void __launch_bounds__(256) bf16_ro_amax_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ max_bits_ws,
    int64_t numel) {
  float amax = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float f = __bfloat162float(__ldg(x + i));
    if (volta_bf16::core::is_finite_f32(f)) amax = fmaxf(amax, fabsf(f));
  }
  __shared__ float smem[32];
  amax = volta_bf16::core::block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.0f) {
    atomicMax(max_bits_ws, __float_as_uint(amax));
  }
}

__global__ void __launch_bounds__(32) bf16_ro_finalize_exp_kernel(
    const uint32_t* __restrict__ max_bits_ws,
    int16_t* __restrict__ tensor_exp_out,
    int target_exp) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const float amax = __uint_as_float(*max_bits_ws);
    *tensor_exp_out = static_cast<int16_t>(
        volta_bf16::core::compute_scale_exp(amax, target_exp));
  }
}

__global__ void __launch_bounds__(256) bf16_ro_audit_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ tensor_exp,
    uint64_t* __restrict__ loss_count_out,
    int64_t numel8) {
  const int shift = -static_cast<int>(__ldg(tensor_exp));
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  uint64_t local_loss = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel8;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint4 v = __ldg(xv + i);
    local_loss += ro_count_lossy_bf16x2(v.x, shift);
    local_loss += ro_count_lossy_bf16x2(v.y, shift);
    local_loss += ro_count_lossy_bf16x2(v.z, shift);
    local_loss += ro_count_lossy_bf16x2(v.w, shift);
  }
  __shared__ uint64_t smem[32];
  const uint64_t block_loss = volta_bf16::core::block_sum_u64(local_loss, smem);
  if (threadIdx.x == 0 && block_loss != 0ULL) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(loss_count_out),
        static_cast<unsigned long long>(block_loss));
  }
}

__global__ void __launch_bounds__(256) bf16_ro_audit_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ tensor_exp,
    uint64_t* __restrict__ loss_count_out,
    int64_t numel) {
  const int shift = -static_cast<int>(__ldg(tensor_exp));
  uint64_t local_loss = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    local_loss += volta_bf16::core::is_bf16_pack_lossy(__ldg(x + i), shift)
                      ? 1ULL
                      : 0ULL;
  }
  __shared__ uint64_t smem[32];
  const uint64_t block_loss = volta_bf16::core::block_sum_u64(local_loss, smem);
  if (threadIdx.x == 0 && block_loss != 0ULL) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(loss_count_out),
        static_cast<unsigned long long>(block_loss));
  }
}

// ---------------------------------------------------------------------------
// FP32 output ldexp epilogue (for head_dtype=float32 / DLM exact logits)
// ---------------------------------------------------------------------------
template <bool BIAS_IS_FP32>
__global__ void __launch_bounds__(256) bf16_epilogue_ldexp_2d_f32_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    const void* __restrict__ bias_v,
    float* __restrict__ out,
    int64_t M,
    int64_t Nc,
    int64_t out_sm,
    int eb_scalar) {
  const int64_t total = M * Nc;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc;
    const int64_t n = idx - m * Nc;
    const int e = static_cast<int>(__ldg(ea + m)) +
                  (eb != nullptr ? static_cast<int>(__ldg(eb + n)) : eb_scalar);
    float v = ldexpf(c_fp32[idx], e);
    if (bias_v != nullptr) {
      if constexpr (BIAS_IS_FP32) {
        v += __ldg(reinterpret_cast<const float*>(bias_v) + n);
      } else {
        v += __bfloat162float(
            __ldg(reinterpret_cast<const __nv_bfloat16*>(bias_v) + n));
      }
    }
    out[m * out_sm + n] = v;
  }
}

template <bool OUT_FP32>
at::Tensor bf16_linear_rowcol_impl(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb) {
  TORCH_CHECK(
      x_bf16.is_cuda() && x_bf16.dtype() == torch::kBFloat16 && x_bf16.dim() >= 1,
      "bf16_linear_rowcol expects CUDA bfloat16 input with dim >= 1");
  const auto dev = x_bf16.device();
  TORCH_CHECK(
      w16.is_cuda() && w16.device() == dev && w16.dtype() == torch::kFloat16 &&
          w16.dim() == 2 && w16.stride(1) == 1 && w16.stride(0) >= w16.size(1),
      "bf16_linear_rowcol expects row-major 2D CUDA float16 packed weight on same device");
  const int64_t N = w16.size(0);
  const int64_t K = w16.size(1);
  TORCH_CHECK(
      x_bf16.size(-1) == K,
      "bf16_linear_rowcol K mismatch: x.size(-1)=", x_bf16.size(-1), " vs w.size(1)=", K);

  const bool has_ew_rows = ew_rows.has_value() && ew_rows->defined();
  at::Tensor ew_rows_c;
  const int16_t* eb_base = nullptr;
  if (has_ew_rows) {
    TORCH_CHECK(
        ew_rows->is_cuda() && ew_rows->device() == dev &&
            ew_rows->dtype() == torch::kInt16 && ew_rows->dim() == 1 &&
            ew_rows->size(0) == N,
        "bf16_linear_rowcol ew_rows must be 1D CUDA int16 of length N");
    ew_rows_c = ew_rows->contiguous();
    eb_base = ew_rows_c.data_ptr<int16_t>();
  }

  const bool has_bias = bias.has_value() && bias->defined();
  at::Tensor bias_c;
  bool bias_is_f32 = false;
  if (has_bias) {
    const auto& b = bias.value();
    TORCH_CHECK(
        b.is_cuda() && b.device() == dev && b.dim() == 1 && b.size(0) == N,
        "bf16_linear_rowcol bias must be 1D CUDA tensor of length N on same device");
    if constexpr (OUT_FP32) {
      TORCH_CHECK(
          b.dtype() == torch::kBFloat16 || b.dtype() == torch::kFloat32,
          "bf16_linear_rowcol_f32 bias must be bfloat16 or float32");
      bias_is_f32 = (b.dtype() == torch::kFloat32);
    } else {
      TORCH_CHECK(
          b.dtype() == torch::kBFloat16,
          "bf16_linear_rowcol bias must be bfloat16");
    }
    bias_c = b.contiguous();
  }

  auto out_sizes = x_bf16.sizes().vec();
  out_sizes.back() = N;
  const auto out_dtype = OUT_FP32 ? torch::kFloat32 : torch::kBFloat16;
  at::Tensor out = at::empty(out_sizes, x_bf16.options().dtype(out_dtype));
  const int64_t M = (K > 0) ? (x_bf16.numel() / K) : (out.numel() / std::max<int64_t>(1, N));
  if (M == 0 || N == 0) {
    return out;
  }
  if (K == 0) {
    if (has_bias) {
      out.view({M, N}).copy_(bias_c.to(out_dtype).unsqueeze(0).expand({M, N}));
    } else {
      out.zero_();
    }
    return out;
  }

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();

  at::Tensor x2;
  if (x_bf16.dim() == 2 && x_bf16.stride(1) == 1 && x_bf16.stride(0) >= K) {
    x2 = x_bf16;
  } else {
    x2 = x_bf16.contiguous().view({M, K});
  }

  at::Tensor a16 = at::empty({M, K}, x_bf16.options().dtype(torch::kFloat16));
  at::Tensor ea = at::empty({M}, x_bf16.options().dtype(torch::kInt16));
  check_bf16_cuda(
      volta_bf16::core::quantize_rows(
          reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr()),
          reinterpret_cast<__half*>(a16.data_ptr()),
          ea.data_ptr<int16_t>(),
          M, K, x2.stride(0), x2.stride(1), K,
          volta_bf16::core::kDefaultTargetExp, stream),
      "quantize_rows");

  const int64_t chunk_bytes =
      std::max<int64_t>(16, chunk_mb) * 1024LL * 1024LL;
  const int64_t total_fp32_bytes = M * N * static_cast<int64_t>(sizeof(float));
  int64_t n_chunk = N;
  int64_t m_chunk = M;
  if (total_fp32_bytes > chunk_bytes) {
    const int64_t max_elems = chunk_bytes / static_cast<int64_t>(sizeof(float));
    const int64_t nc = max_elems / std::max<int64_t>(1, M);
    if (nc >= 128) {
      n_chunk = std::min<int64_t>(N, (nc / 128) * 128);
    } else {
      n_chunk = std::min<int64_t>(N, 128);
      const int64_t mc = max_elems / std::max<int64_t>(1, n_chunk);
      m_chunk = std::max<int64_t>(
          1, std::min<int64_t>(M, (mc >= 64) ? ((mc / 64) * 64) : mc));
    }
  }

  at::Tensor scratch = at::empty({m_chunk, n_chunk}, x_bf16.options().dtype(torch::kFloat32));
  cublasHandle_t handle = get_bf16_cublas_handle(dev.index(), stream);
  const __half* a_base = reinterpret_cast<const __half*>(a16.data_ptr());
  const __half* w_base = reinterpret_cast<const __half*>(w16.data_ptr());
  const int64_t ldw = w16.stride(0);
  const int16_t* ea_base = ea.data_ptr<int16_t>();
  const int eb_s = has_ew_rows ? 0 : static_cast<int>(ew_scalar);

  for (int64_t m0 = 0; m0 < M; m0 += m_chunk) {
    const int64_t mc = std::min<int64_t>(m_chunk, M - m0);
    for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
      const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
      float* c_ptr = scratch.data_ptr<float>();
      check_bf16_cublas(
          volta_bf16::core::cublas_gemm_16f_to_32f(
              handle,
              /*b_is_row_major=*/false,
              /*a_is_row_major=*/true,
              mc, nc, K,
              w_base + n0 * ldw, ldw,
              a_base + m0 * K, K,
              c_ptr, nc,
              1.0f),
          "cublas_gemm_16f_to_32f");

      const int16_t* eb_slice = eb_base ? (eb_base + n0) : nullptr;
      if constexpr (OUT_FP32) {
        float* out_ptr = out.data_ptr<float>() + m0 * N + n0;
        const int64_t total = mc * nc;
        const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
        if (has_bias && bias_is_f32) {
          bf16_epilogue_ldexp_2d_f32_kernel<true><<<blocks, 256, 0, stream>>>(
              c_ptr, ea_base + m0, eb_slice,
              bias_c.data_ptr<float>() + n0,
              out_ptr, mc, nc, N, eb_s);
        } else {
          const void* b_ptr = has_bias
              ? static_cast<const void*>(
                    reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr()) + n0)
              : nullptr;
          bf16_epilogue_ldexp_2d_f32_kernel<false><<<blocks, 256, 0, stream>>>(
              c_ptr, ea_base + m0, eb_slice,
              b_ptr, out_ptr, mc, nc, N, eb_s);
        }
        check_bf16_cuda(cudaGetLastError(), "epilogue_ldexp_2d_f32");
      } else {
        const __nv_bfloat16* b_ptr = has_bias
            ? (reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr()) + n0)
            : nullptr;
        __nv_bfloat16* out_ptr =
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) + m0 * N + n0;
        check_bf16_cuda(
            volta_bf16::core::epilogue_ldexp_2d(
                c_ptr,
                ea_base + m0,
                eb_slice,
                b_ptr,
                /*bias_sm=*/0,
                /*bias_sn=*/has_bias ? 1 : 0,
                out_ptr,
                mc, nc,
                /*out_sm=*/N,
                /*out_sn=*/1,
                /*alpha=*/1.0f,
                /*beta=*/has_bias ? 1.0f : 0.0f,
                stream,
                eb_s),
            "epilogue_ldexp_2d");
      }
    }
  }
  return out;
}

}  // namespace

std::tuple<at::Tensor, int64_t, int64_t> bf16_pack_weight_inplace_auto(
    at::Tensor& w_buf,
    at::Tensor& max_bits_ws,
    int64_t target_exp) {
  TORCH_CHECK(
      w_buf.is_cuda() && w_buf.dtype() == torch::kBFloat16 &&
          w_buf.dim() == 2 && w_buf.is_contiguous(),
      "bf16_pack_weight_inplace_auto expects contiguous 2D CUDA bfloat16 tensor");
  const auto dev = w_buf.device();
  TORCH_CHECK(
      max_bits_ws.is_cuda() && max_bits_ws.device() == dev &&
          (max_bits_ws.dtype() == torch::kInt32 || max_bits_ws.dtype() == torch::kUInt32) &&
          max_bits_ws.is_contiguous() && max_bits_ws.numel() >= 1,
      "bf16_pack_weight_inplace_auto expects contiguous CUDA int32/uint32 max_bits_ws (>=1 elem)");
  TORCH_CHECK(
      target_exp >= -1000 && target_exp <= 1000,
      "bf16_pack_weight_inplace_auto target_exp out of range: ", target_exp);

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  // Pre-warm per-device cuBLAS handle at weight load time (never during graph capture).
  (void)get_bf16_cublas_handle(dev.index(), stream);

  const int64_t N = w_buf.size(0);
  const int64_t K = w_buf.size(1);
  const int64_t numel = N * K;
  at::Tensor ew_tensor = at::empty({1}, w_buf.options().dtype(torch::kInt16));
  if (numel == 0) {
    ew_tensor.zero_();
    w_buf.unsafeGetTensorImpl()->bump_version();
    return {ew_tensor, 0, 0};
  }

  at::Tensor loss_dev = at::empty({1}, w_buf.options().dtype(torch::kInt64));
  uint64_t* loss_u64 = reinterpret_cast<uint64_t*>(loss_dev.data_ptr<int64_t>());
  uint32_t* max_bits = reinterpret_cast<uint32_t*>(max_bits_ws.data_ptr());
  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(w_buf.data_ptr());
  __half* y_ptr = reinterpret_cast<__half*>(w_buf.data_ptr());

  // Read-only Pass 1 + Pass 2 pre-check: NEVER overwrite w_buf before confirming 0 loss.
  check_bf16_cuda(cudaMemsetAsync(max_bits, 0, sizeof(uint32_t), stream), "memset max_bits");
  check_bf16_cuda(cudaMemsetAsync(loss_u64, 0, sizeof(uint64_t), stream), "memset loss");
  const bool vec_ok = ((numel & 7) == 0) && volta_bf16::core::is_aligned16(x_ptr);
  if (vec_ok) {
    const int64_t numel8 = numel >> 3;
    const int blocks = static_cast<int>(std::min<int64_t>((numel8 + 255) / 256, 2048));
    bf16_ro_amax_vec_kernel<<<blocks, 256, 0, stream>>>(x_ptr, max_bits, numel8);
    bf16_ro_finalize_exp_kernel<<<1, 32, 0, stream>>>(
        max_bits, ew_tensor.data_ptr<int16_t>(), static_cast<int>(target_exp));
    bf16_ro_audit_vec_kernel<<<blocks, 256, 0, stream>>>(
        x_ptr, ew_tensor.data_ptr<int16_t>(), loss_u64, numel8);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((numel + 255) / 256, 2048));
    bf16_ro_amax_general_kernel<<<blocks, 256, 0, stream>>>(x_ptr, max_bits, numel);
    bf16_ro_finalize_exp_kernel<<<1, 32, 0, stream>>>(
        max_bits, ew_tensor.data_ptr<int16_t>(), static_cast<int>(target_exp));
    bf16_ro_audit_general_kernel<<<blocks, 256, 0, stream>>>(
        x_ptr, ew_tensor.data_ptr<int16_t>(), loss_u64, numel);
  }
  check_bf16_cuda(cudaGetLastError(), "bf16_ro_precheck");

  uint64_t precheck_loss = 0;
  check_bf16_cuda(
      cudaMemcpyAsync(&precheck_loss, loss_u64, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream),
      "memcpy precheck_loss");
  check_bf16_cuda(cudaStreamSynchronize(stream), "sync precheck_loss");

  if (precheck_loss == 0ULL) {
    check_bf16_cuda(
        volta_bf16::core::pack_tensor_bf16_to_fp16_audit(
            x_ptr, y_ptr, ew_tensor.data_ptr<int16_t>(), loss_u64, max_bits,
            numel, static_cast<int>(target_exp), stream),
        "pack_tensor_bf16_to_fp16_audit");
    uint64_t final_loss = 0;
    check_bf16_cuda(
        cudaMemcpyAsync(&final_loss, loss_u64, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream),
        "memcpy final_loss");
    check_bf16_cuda(cudaStreamSynchronize(stream), "sync final_loss");
    w_buf.unsafeGetTensorImpl()->bump_version();
    return {ew_tensor, 0, static_cast<int64_t>(final_loss)};
  }

  // Fallback to per-row packing while original BF16 bytes in w_buf are 100% intact.
  at::Tensor ew_rows = at::empty({N}, w_buf.options().dtype(torch::kInt16));
  check_bf16_cuda(
      volta_bf16::core::pack_rows_bf16_to_fp16_audit(
          x_ptr, y_ptr, ew_rows.data_ptr<int16_t>(), loss_u64,
          N, K, K, 1, K, static_cast<int>(target_exp), stream),
      "pack_rows_bf16_to_fp16_audit");
  uint64_t row_loss = 0;
  check_bf16_cuda(
      cudaMemcpyAsync(&row_loss, loss_u64, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream),
      "memcpy row_loss");
  check_bf16_cuda(cudaStreamSynchronize(stream), "sync row_loss");
  w_buf.unsafeGetTensorImpl()->bump_version();
  return {ew_rows, 1, static_cast<int64_t>(row_loss)};
}

at::Tensor bf16_unpack_fp16_embedding(
    const at::Tensor& w16,
    const at::Tensor& ew_i16,
    const at::Tensor& indices,
    int64_t padding_idx) {
  TORCH_CHECK(
      w16.is_cuda() && w16.dtype() == torch::kFloat16 &&
          w16.dim() == 2 && w16.stride(1) == 1,
      "bf16_unpack_fp16_embedding expects 2D row-major CUDA float16 w16");
  const auto dev = w16.device();
  const int64_t vocab_size = w16.size(0);
  const int64_t hidden_size = w16.size(1);
  TORCH_CHECK(
      ew_i16.is_cuda() && ew_i16.device() == dev &&
          ew_i16.dtype() == torch::kInt16 && ew_i16.dim() == 1 &&
          (ew_i16.numel() == 1 || ew_i16.numel() == vocab_size),
      "bf16_unpack_fp16_embedding expects 1D CUDA int16 ew_i16 of length 1 or vocab_size");
  TORCH_CHECK(
      indices.is_cuda() && indices.device() == dev &&
          (indices.dtype() == torch::kInt32 || indices.dtype() == torch::kInt64),
      "bf16_unpack_fp16_embedding expects CUDA int32 or int64 indices");

  auto out_sizes = indices.sizes().vec();
  out_sizes.push_back(hidden_size);
  at::Tensor out = at::empty(out_sizes, w16.options().dtype(torch::kBFloat16));
  const int64_t num_indices = indices.numel();
  if (num_indices == 0 || hidden_size == 0) {
    return out;
  }

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  at::Tensor ew_c = ew_i16.contiguous();
  at::Tensor idx_c = indices.contiguous();
  const bool per_row_exp = (ew_c.numel() != 1);

  if (idx_c.dtype() == torch::kInt32) {
    check_bf16_cuda(
        volta_bf16::core::unpack_fp16_embedding_rows_i32(
            reinterpret_cast<const __half*>(w16.data_ptr()),
            ew_c.data_ptr<int16_t>(),
            idx_c.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            num_indices, vocab_size, hidden_size,
            w16.stride(0), hidden_size, per_row_exp, padding_idx, stream),
        "unpack_fp16_embedding_rows_i32");
  } else {
    check_bf16_cuda(
        volta_bf16::core::unpack_fp16_embedding_rows_i64(
            reinterpret_cast<const __half*>(w16.data_ptr()),
            ew_c.data_ptr<int16_t>(),
            idx_c.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            num_indices, vocab_size, hidden_size,
            w16.stride(0), hidden_size, per_row_exp, padding_idx, stream),
        "unpack_fp16_embedding_rows_i64");
  }
  return out;
}

at::Tensor bf16_linear_rowcol(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb) {
  return bf16_linear_rowcol_impl<false>(x_bf16, w16, ew_rows, ew_scalar, bias, chunk_mb);
}

at::Tensor bf16_linear_rowcol_f32(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb) {
  return bf16_linear_rowcol_impl<true>(x_bf16, w16, ew_rows, ew_scalar, bias, chunk_mb);
}

}  // namespace attpatt_v100
