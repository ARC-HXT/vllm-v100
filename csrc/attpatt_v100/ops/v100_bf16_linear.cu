// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Thin BF16 Linear, Prepacked Launchers, Fused Norm+Pack,
// Fused GateUp+Act+Pack, Unified Grouped Pack, and Embedding Unpack.
// Delegates 100% of pack/audit/quantize/norm/act/epilogue kernels to volta_bf16::core,
// FP16->FP32 GEMM to the shared zero-workspace cuBLASLt dispatcher, and M<=128 to V13 skinny GEMM.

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
bool hmma_gu_act_bf16(
    const at::Tensor& x16,
    const at::Tensor& ex,
    const at::Tensor& w_gu16,
    const int16_t* eb_ptr,
    bool eb_is_scalar,
    int eb_scalar,
    void* mid_bf16_ptr,
    int64_t act_type);
void skinny_gemm_bf16_prepacked_auto_ws(
    const at::Tensor& x16,
    const at::Tensor& ex,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y_bf16);

namespace {

inline void check_cuda(cudaError_t err, const char* op) {
  TORCH_CHECK(err == cudaSuccess, "attpatt_v100::", op, ": ", cudaGetErrorString(err));
}

inline bool is_ptr_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// ---------------------------------------------------------------------------
// 1-Pass Wide (4096 < D <= 24576) Pack Kernels (1024t/CTA, 0/0 spills!)
// Eliminates 2-pass HBM reads on Qwen3-4B (D=9728), Gemma-4 (10240/20480),
// Llama-8B (14336), and Dream-7B (18944) while keeping volta-bf16 clean.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float wide_u4_amax_finite(float amax, const uint4& v) {
  auto upd = [&](uint32_t w) {
    const uint32_t a0 = w & 0x7FFFu;
    const uint32_t a1 = (w >> 16) & 0x7FFFu;
    if (a0 < 0x7F80u) amax = fmaxf(amax, __uint_as_float(a0 << 16));
    if (a1 < 0x7F80u) amax = fmaxf(amax, __uint_as_float(a1 << 16));
  };
  upd(v.x);
  upd(v.y);
  upd(v.z);
  upd(v.w);
  return amax;
}

__device__ __forceinline__ float wide_block_max_1024(float val, float* smem32) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, o));
  }
  if (lane == 0) smem32[warp] = val;
  __syncthreads();
  if (warp == 0) {
    float v = smem32[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    if (lane == 0) smem32[0] = v;
  }
  __syncthreads();
  return smem32[0];
}

__device__ __forceinline__ uint4 wide_bf16_u4_to_half8(
    const uint4& raw, int shift, bool fast_shift, float s_fast) {
  if (fast_shift) {
    return volta_bf16::core::bf16_u4_scale_single_mul(raw, s_fast);
  }
  auto cvt2 = [&](uint32_t w) -> uint32_t {
    const float f0 = __uint_as_float((w & 0xFFFFu) << 16);
    const float f1 = __uint_as_float(w & 0xFFFF0000u);
    const __half2 h = __floats2half2_rn(
        volta_bf16::core::bf16_ldexp_3step(f0, shift),
        volta_bf16::core::bf16_ldexp_3step(f1, shift));
    uint32_t out;
    std::memcpy(&out, &h, sizeof(out));
    return out;
  };
  return make_uint4(cvt2(raw.x), cvt2(raw.y), cvt2(raw.z), cvt2(raw.w));
}

template <int ACT_TYPE>
__device__ __forceinline__ float wide_act_f32(float x) {
  if constexpr (ACT_TYPE == 0) {
    return x / (1.0f + expf(-x));
  } else {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * fmaf(0.044715f * x * x, x, x)));
  }
}

template <int ACT_TYPE>
__device__ __forceinline__ uint4 wide_act_mul_bf16_u4(const uint4& gv, const uint4& uv) {
  auto pair_fn = [&](uint32_t g, uint32_t u) -> uint32_t {
    const float g0 = __uint_as_float((g & 0xFFFFu) << 16);
    const float g1 = __uint_as_float(g & 0xFFFF0000u);
    const float u0 = __uint_as_float((u & 0xFFFFu) << 16);
    const float u1 = __uint_as_float(u & 0xFFFF0000u);
    const __nv_bfloat162 y = __floats2bfloat162_rn(
        wide_act_f32<ACT_TYPE>(g0) * u0, wide_act_f32<ACT_TYPE>(g1) * u1);
    uint32_t out;
    std::memcpy(&out, &y, sizeof(out));
    return out;
  };
  return make_uint4(
      pair_fn(gv.x, uv.x), pair_fn(gv.y, uv.y), pair_fn(gv.z, uv.z), pair_fn(gv.w, uv.w));
}

template <int CACHE_VECS>
__global__ void __launch_bounds__(1024, 1) quantize_rows_inplace_wide_1pass_kernel(
    uint4* __restrict__ buf,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t K8,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  uint4* row_ptr = buf + row * K8;
  uint4 r[CACHE_VECS];
  float amax = 0.0f;
#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int64_t idx = static_cast<int64_t>(threadIdx.x) + static_cast<int64_t>(c) * 1024;
    if (idx < K8) {
      r[c] = row_ptr[idx];
      amax = wide_u4_amax_finite(amax, r[c]);
    }
  }
  __shared__ float smem[32];
  amax = wide_block_max_1024(amax, smem);
  const int e_inv = volta_bf16::core::compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) e_inv_out[row] = static_cast<int16_t>(e_inv);
  const int shift = -e_inv;
  const bool fast_s = static_cast<uint32_t>(shift + 126) <= 252u;
  const float s_fast = fast_s ? volta_bf16::core::bf16_pow2_f32(shift) : 1.0f;
#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int64_t idx = static_cast<int64_t>(threadIdx.x) + static_cast<int64_t>(c) * 1024;
    if (idx < K8) {
      row_ptr[idx] = wide_bf16_u4_to_half8(r[c], shift, fast_s, s_fast);
    }
  }
}

template <int ACT_TYPE, int CACHE_VECS>
__global__ void __launch_bounds__(1024, 1) fused_act_mul_pack_wide_1pass_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t D8,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up) + row * (D8 << 1);
  const uint4* u_ptr = g_ptr + D8;
  uint4* y_ptr = reinterpret_cast<uint4*>(y16_out) + row * D8;
  uint4 r[CACHE_VECS];
  float amax = 0.0f;
#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int64_t idx = static_cast<int64_t>(threadIdx.x) + static_cast<int64_t>(c) * 1024;
    if (idx < D8) {
      r[c] = wide_act_mul_bf16_u4<ACT_TYPE>(__ldg(g_ptr + idx), __ldg(u_ptr + idx));
      amax = wide_u4_amax_finite(amax, r[c]);
    }
  }
  __shared__ float smem[32];
  amax = wide_block_max_1024(amax, smem);
  const int e_inv = volta_bf16::core::compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) e_inv_out[row] = static_cast<int16_t>(e_inv);
  const int shift = -e_inv;
  const bool fast_s = static_cast<uint32_t>(shift + 126) <= 252u;
  const float s_fast = fast_s ? volta_bf16::core::bf16_pow2_f32(shift) : 1.0f;
#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int64_t idx = static_cast<int64_t>(threadIdx.x) + static_cast<int64_t>(c) * 1024;
    if (idx < D8) {
      y_ptr[idx] = wide_bf16_u4_to_half8(r[c], shift, fast_s, s_fast);
    }
  }
}

void launch_quantize_rows_inplace_fast(
    void* buf_ptr,
    int16_t* e_inv_out,
    int64_t M,
    int64_t D,
    cudaStream_t stream) {
  if ((D & 7) == 0 && D > 4096 && D <= 24576 && is_ptr_aligned16(buf_ptr)) {
    const int64_t D8 = D >> 3;
    const unsigned grid = static_cast<unsigned>(M);
    if (D8 <= 2048) {
      quantize_rows_inplace_wide_1pass_kernel<2><<<grid, 1024, 0, stream>>>(
          reinterpret_cast<uint4*>(buf_ptr), e_inv_out, M, D8, volta_bf16::core::kDefaultTargetExp);
    } else {
      quantize_rows_inplace_wide_1pass_kernel<3><<<grid, 1024, 0, stream>>>(
          reinterpret_cast<uint4*>(buf_ptr), e_inv_out, M, D8, volta_bf16::core::kDefaultTargetExp);
    }
    check_cuda(cudaGetLastError(), "quantize_rows_inplace_wide_1pass");
    return;
  }
  check_cuda(volta_bf16::core::quantize_rows_inplace(
      reinterpret_cast<__nv_bfloat16*>(buf_ptr),
      e_inv_out, M, D, D, nullptr, volta_bf16::core::kDefaultTargetExp, stream),
      "quantize_rows_inplace");
}

void launch_fused_act_mul_pack_fast(
    const __nv_bfloat16* gate_up,
    __half* mid16,
    int16_t* e_mid,
    int64_t M,
    int64_t D,
    int act_type,
    cudaStream_t stream) {
  if ((D & 7) == 0 && D > 4096 && D <= 24576 &&
      is_ptr_aligned16(gate_up) && is_ptr_aligned16(mid16)) {
    const int64_t D8 = D >> 3;
    const unsigned grid = static_cast<unsigned>(M);
    if (act_type == 0) {
      if (D8 <= 2048) {
        fused_act_mul_pack_wide_1pass_kernel<0, 2><<<grid, 1024, 0, stream>>>(
            gate_up, mid16, e_mid, M, D8, volta_bf16::core::kDefaultTargetExp);
      } else {
        fused_act_mul_pack_wide_1pass_kernel<0, 3><<<grid, 1024, 0, stream>>>(
            gate_up, mid16, e_mid, M, D8, volta_bf16::core::kDefaultTargetExp);
      }
    } else {
      if (D8 <= 2048) {
        fused_act_mul_pack_wide_1pass_kernel<1, 2><<<grid, 1024, 0, stream>>>(
            gate_up, mid16, e_mid, M, D8, volta_bf16::core::kDefaultTargetExp);
      } else {
        fused_act_mul_pack_wide_1pass_kernel<1, 3><<<grid, 1024, 0, stream>>>(
            gate_up, mid16, e_mid, M, D8, volta_bf16::core::kDefaultTargetExp);
      }
    }
    check_cuda(cudaGetLastError(), "fused_act_mul_pack_wide_1pass");
    return;
  }
  check_cuda(volta_bf16::core::fused_act_mul_pack(
      gate_up, mid16, e_mid, M, D, D << 1, D, act_type,
      volta_bf16::core::kDefaultTargetExp, stream),
      "fused_act_mul_pack");
}

template <bool OUT_FP32>
void bf16_prepacked_gemm_epilogue(
    const at::Tensor& a16,
    const at::Tensor& ea,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb,
    at::Tensor& out) {
  const auto dev = a16.device();
  const int64_t M = a16.size(0), K = a16.size(1), N = w16.size(0);

  at::Tensor ew_c, bias_c;
  const int16_t* eb_base = nullptr;
  bool eb_is_scalar = false;
  if (ew_rows.has_value() && ew_rows->defined()) {
    TORCH_CHECK(ew_rows->is_cuda() && ew_rows->device() == dev &&
                ew_rows->dtype() == torch::kInt16 && ew_rows->dim() == 1 &&
                (ew_rows->size(0) == N || ew_rows->size(0) == 1));
    ew_c = ew_rows->contiguous();
    eb_base = ew_c.data_ptr<int16_t>();
    eb_is_scalar = (ew_c.size(0) == 1);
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

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  at::Tensor ea_c = ea.is_contiguous() ? ea : ea.contiguous();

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
      ? out.view({M, N}) : at::empty({m_chunk, n_chunk}, a16.options().dtype(torch::kFloat32));
  const int16_t* ea_base = ea_c.data_ptr<int16_t>();
  const int eb_s = eb_base ? 0 : static_cast<int>(ew_scalar);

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
      const int16_t* eb_slice = eb_base ? (eb_is_scalar ? eb_base : (eb_base + n0)) : nullptr;
      if constexpr (OUT_FP32) {
        const __nv_bfloat16* b16 = (has_bias && !bias_f32)
            ? (reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr()) + n0) : nullptr;
        const float* b32 = (has_bias && bias_f32) ? (bias_c.data_ptr<float>() + n0) : nullptr;
        check_cuda(volta_bf16::core::epilogue_ldexp_2d_f32(
            c_sub.data_ptr<float>(), ea_base + m0, eb_slice, b16, b32,
            out.data_ptr<float>() + m0 * N + n0, mc, nc, N, 1, 1.0f, stream, eb_s, eb_is_scalar),
            "epilogue_ldexp_2d_f32");
      } else {
        const __nv_bfloat16* b16 = has_bias
            ? (reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr()) + n0) : nullptr;
        check_cuda(volta_bf16::core::epilogue_ldexp_2d(
            c_sub.data_ptr<float>(), ea_base + m0, eb_slice, b16, 0, has_bias ? 1 : 0,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) + m0 * N + n0,
            mc, nc, N, 1, 1.0f, has_bias ? 1.0f : 0.0f, stream, eb_s, eb_is_scalar),
            "epilogue_ldexp_2d");
      }
    }
  }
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

  auto out_sizes = x_bf16.sizes().vec();
  out_sizes.back() = N;
  const auto out_dtype = OUT_FP32 ? torch::kFloat32 : torch::kBFloat16;
  at::Tensor out = at::empty(out_sizes, x_bf16.options().dtype(out_dtype));
  const int64_t M = (K > 0) ? (x_bf16.numel() / K) : (out.numel() / std::max<int64_t>(1, N));
  if (M == 0 || N == 0) return out;
  if (K == 0) {
    if (bias.has_value() && bias->defined()) {
      TORCH_CHECK(bias->is_cuda() && bias->device() == dev && bias->dim() == 1 && bias->size(0) == N);
      out.view({M, N}).copy_(bias->contiguous().to(out_dtype).unsqueeze(0).expand({M, N}));
    } else {
      out.zero_();
    }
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

  bf16_prepacked_gemm_epilogue<OUT_FP32>(a16, ea, w16, ew_rows, ew_scalar, bias, chunk_mb, out);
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

at::Tensor bf16_linear_prepacked(
    const at::Tensor& x16,
    const at::Tensor& ex,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb) {
  TORCH_CHECK(x16.is_cuda() && x16.dtype() == torch::kFloat16 && x16.dim() >= 1);
  const auto dev = x16.device();
  TORCH_CHECK(ex.is_cuda() && ex.device() == dev && ex.dtype() == torch::kInt16 && ex.dim() == 1);
  TORCH_CHECK(w16.is_cuda() && w16.device() == dev && w16.dtype() == torch::kFloat16 &&
              w16.dim() == 2 && w16.stride(1) == 1 && w16.stride(0) >= w16.size(1));
  const int64_t N = w16.size(0), K = w16.size(1);
  TORCH_CHECK(x16.size(-1) == K, "bf16_linear_prepacked K mismatch");

  auto out_sizes = x16.sizes().vec();
  out_sizes.back() = N;
  at::Tensor out = at::empty(out_sizes, x16.options().dtype(torch::kBFloat16));
  const int64_t M = (K > 0) ? (x16.numel() / K) : (out.numel() / std::max<int64_t>(1, N));
  TORCH_CHECK(ex.size(0) == M, "bf16_linear_prepacked ex length mismatch");
  if (M == 0 || N == 0) return out;
  if (K == 0) {
    if (bias.has_value() && bias->defined()) {
      TORCH_CHECK(bias->is_cuda() && bias->device() == dev && bias->dim() == 1 && bias->size(0) == N);
      out.view({M, N}).copy_(bias->contiguous().to(torch::kBFloat16).unsqueeze(0).expand({M, N}));
    } else {
      out.zero_();
    }
    return out;
  }

  at::Tensor x2 = (x16.dim() == 2 && x16.stride(1) == 1 && x16.stride(0) >= K)
                      ? x16 : x16.contiguous().view({M, K});
  if (M <= 128 && (K & 7) == 0 && w16.is_contiguous() && is_ptr_aligned16(w16.data_ptr())) {
    at::Tensor x2c = x2.is_contiguous() ? x2 : x2.contiguous();
    const bool has_bias = bias.has_value() && bias->defined();
    at::Tensor bc;
    if (has_bias) {
      TORCH_CHECK(bias->is_cuda() && bias->device() == dev && bias->dtype() == torch::kBFloat16 &&
                  bias->dim() == 1 && bias->size(0) == N);
      bc = bias->is_contiguous() ? *bias : bias->contiguous();
    }
    if (is_ptr_aligned16(x2c.data_ptr()) && (!has_bias || is_ptr_aligned16(bc.data_ptr()))) {
      at::Tensor y2 = out.view({M, N});
      skinny_gemm_bf16_prepacked_auto_ws(
          x2c, ex, w16, ew_rows, ew_scalar, has_bias ? c10::optional<at::Tensor>(bc) : c10::nullopt, y2);
      return out;
    }
  }
  bf16_prepacked_gemm_epilogue<false>(x2, ex, w16, ew_rows, ew_scalar, bias, chunk_mb, out);
  return out;
}

std::tuple<at::Tensor, at::Tensor> bf16_rmsnorm_pack(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    bool unit_offset) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1,
              "bf16_rmsnorm_pack requires 2D CUDA BF16 x with stride(1)==1");
  const auto dev = x.device();
  const int64_t M = x.size(0), H = x.size(1);
  TORCH_CHECK(weight.is_cuda() && weight.device() == dev && weight.dtype() == torch::kBFloat16 &&
              weight.is_contiguous() && weight.numel() == H,
              "bf16_rmsnorm_pack requires contiguous CUDA BF16 weight of length H");
  c10::DeviceGuard device_guard(dev);
  at::Tensor y16 = at::empty({M, H}, x.options().dtype(torch::kFloat16));
  at::Tensor ex = at::empty({M}, x.options().dtype(torch::kInt16));
  if (M == 0) return {y16, ex};
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  check_cuda(volta_bf16::core::fused_rmsnorm_pack(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
      reinterpret_cast<__half*>(y16.data_ptr()),
      ex.data_ptr<int16_t>(),
      M, H, x.stride(0), H, static_cast<float>(eps), unit_offset,
      volta_bf16::core::kDefaultTargetExp, stream),
      "fused_rmsnorm_pack");
  return {y16, ex};
}

std::tuple<at::Tensor, at::Tensor> bf16_add_rmsnorm_pack(
    const at::Tensor& x,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps,
    bool unit_offset) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1,
              "bf16_add_rmsnorm_pack requires 2D CUDA BF16 x with stride(1)==1");
  const auto dev = x.device();
  const int64_t M = x.size(0), H = x.size(1);
  TORCH_CHECK(residual.is_cuda() && residual.device() == dev &&
              residual.dtype() == torch::kBFloat16 && residual.dim() == 2 &&
              residual.stride(1) == 1 && residual.sizes() == x.sizes() &&
              (M <= 1 || residual.stride(0) >= H),
              "bf16_add_rmsnorm_pack requires matching 2D CUDA BF16 residual with non-overlapping rows");
  TORCH_CHECK(weight.is_cuda() && weight.device() == dev && weight.dtype() == torch::kBFloat16 &&
              weight.is_contiguous() && weight.numel() == H,
              "bf16_add_rmsnorm_pack requires contiguous CUDA BF16 weight of length H");
  c10::DeviceGuard device_guard(dev);
  at::Tensor y16 = at::empty({M, H}, x.options().dtype(torch::kFloat16));
  at::Tensor ex = at::empty({M}, x.options().dtype(torch::kInt16));
  if (M == 0) return {y16, ex};
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  check_cuda(volta_bf16::core::fused_add_rmsnorm_pack(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
      reinterpret_cast<__half*>(y16.data_ptr()),
      ex.data_ptr<int16_t>(),
      M, H, x.stride(0), residual.stride(0), H, static_cast<float>(eps), unit_offset,
      volta_bf16::core::kDefaultTargetExp, stream),
      "fused_add_rmsnorm_pack");
  return {y16, ex};
}

std::tuple<at::Tensor, at::Tensor> bf16_gate_up_act_pack(
    const c10::optional<at::Tensor>& x_bf16,
    const c10::optional<at::Tensor>& x16_opt,
    const c10::optional<at::Tensor>& ex_opt,
    const at::Tensor& w_gu16,
    const c10::optional<at::Tensor>& ew_gu,
    int64_t ew_gu_scalar,
    int64_t act_type,
    int64_t chunk_mb) {
  TORCH_CHECK(act_type == 0 || act_type == 1,
              "bf16_gate_up_act_pack supports act_type 0 (SiLU) or 1 (GeLU-tanh)");
  TORCH_CHECK(w_gu16.is_cuda() && w_gu16.dtype() == torch::kFloat16 &&
              w_gu16.dim() == 2 && w_gu16.stride(1) == 1 && w_gu16.stride(0) >= w_gu16.size(1) &&
              (w_gu16.size(0) & 1) == 0,
              "bf16_gate_up_act_pack requires 2D CUDA FP16 w_gu16 with even rows 2*D");
  const auto dev = w_gu16.device();
  const int64_t two_d = w_gu16.size(0);
  const int64_t D = two_d >> 1;
  const int64_t K = w_gu16.size(1);

  const bool has_pre = x16_opt.has_value() && x16_opt->defined();
  c10::IntArrayRef in_sizes;
  at::Tensor x16_2d, ex_1d;
  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();

  if (has_pre) {
    const auto& x16 = *x16_opt;
    TORCH_CHECK(ex_opt.has_value() && ex_opt->defined(),
                "bf16_gate_up_act_pack requires ex_opt when x16_opt is provided");
    const auto& ex = *ex_opt;
    TORCH_CHECK(x16.is_cuda() && x16.device() == dev && x16.dtype() == torch::kFloat16 &&
                x16.dim() >= 1 && x16.size(-1) == K);
    TORCH_CHECK(ex.is_cuda() && ex.device() == dev && ex.dtype() == torch::kInt16 && ex.dim() == 1);
    in_sizes = x16.sizes();
    const int64_t M = (K > 0) ? (x16.numel() / K) : [&]() {
      int64_t m = 1;
      for (int64_t i = 0; i + 1 < x16.dim(); ++i) m *= x16.size(i);
      return m;
    }();
    TORCH_CHECK(ex.size(0) == M, "bf16_gate_up_act_pack ex_opt length mismatch");
    if (M > 0 && K > 0) {
      x16_2d = (x16.dim() == 2 && x16.stride(1) == 1 && x16.stride(0) >= K)
                   ? x16 : x16.contiguous().view({M, K});
      ex_1d = ex.is_contiguous() ? ex : ex.contiguous();
    }
  } else {
    TORCH_CHECK(x_bf16.has_value() && x_bf16->defined(),
                "bf16_gate_up_act_pack requires either x16_opt or x_bf16");
    const auto& xb = *x_bf16;
    TORCH_CHECK(xb.is_cuda() && xb.device() == dev && xb.dtype() == torch::kBFloat16 &&
                xb.dim() >= 1 && xb.size(-1) == K);
    in_sizes = xb.sizes();
    const int64_t M = (K > 0) ? (xb.numel() / K) : [&]() {
      int64_t m = 1;
      for (int64_t i = 0; i + 1 < xb.dim(); ++i) m *= xb.size(i);
      return m;
    }();
    if (M > 0 && K > 0) {
      at::Tensor x2 = (xb.dim() == 2 && xb.stride(1) == 1 && xb.stride(0) >= K)
                          ? xb : xb.contiguous().view({M, K});
      x16_2d = at::empty({M, K}, w_gu16.options().dtype(torch::kFloat16));
      ex_1d = at::empty({M}, w_gu16.options().dtype(torch::kInt16));
      check_cuda(volta_bf16::core::quantize_rows(
          reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr()),
          reinterpret_cast<__half*>(x16_2d.data_ptr()),
          ex_1d.data_ptr<int16_t>(),
          M, K, x2.stride(0), x2.stride(1), K, volta_bf16::core::kDefaultTargetExp, stream),
          "quantize_rows");
    }
  }

  auto out_sizes = in_sizes.vec();
  out_sizes.back() = D;
  int64_t M = 1;
  for (size_t i = 0; i + 1 < out_sizes.size(); ++i) M *= out_sizes[i];

  at::Tensor mid16 = at::empty(out_sizes, w_gu16.options().dtype(torch::kFloat16));
  at::Tensor e_mid = at::empty({M}, w_gu16.options().dtype(torch::kInt16));
  if (M == 0) return {mid16, e_mid};
  if (D == 0 || K == 0) {
    if (D > 0) mid16.zero_();
    e_mid.zero_();
    return {mid16, e_mid};
  }

  at::Tensor ew_c;
  const int16_t* eb_ptr = nullptr;
  int eb_len = 0;
  int eb_s = static_cast<int>(ew_gu_scalar);
  if (ew_gu.has_value() && ew_gu->defined()) {
    TORCH_CHECK(ew_gu->is_cuda() && ew_gu->device() == dev &&
                ew_gu->dtype() == torch::kInt16 && ew_gu->dim() == 1 &&
                (ew_gu->size(0) == 1 || ew_gu->size(0) == two_d),
                "bf16_gate_up_act_pack ew_gu must be 1D CUDA int16 of length 1 or 2*D");
    ew_c = ew_gu->contiguous();
    eb_ptr = ew_c.data_ptr<int16_t>();
    eb_len = static_cast<int>(ew_c.size(0));
    eb_s = 0;
  }

  // Prefill zero-workspace fast path (M > 128): Volta HMMA.884 fused GateUp+ldexp+Act+Mul
  // directly into mid16's 2B storage + 1-pass in-place BF16->FP16 row pack!
  // Zero [M, 2*D] FP32 scratch, zero [M, 2*D] BF16 buffer, zero 2-pass epilogue!
  if (M > 128 && (D & 63) == 0 && (K & 31) == 0 && (M > 384 || (D & 127) == 0) &&
      w_gu16.is_contiguous() && is_ptr_aligned16(w_gu16.data_ptr()) &&
      is_ptr_aligned16(mid16.data_ptr())) {
    at::Tensor x2c = x16_2d.is_contiguous() ? x16_2d : x16_2d.contiguous();
    if (is_ptr_aligned16(x2c.data_ptr())) {
      const bool eb_is_scalar = (eb_ptr != nullptr && eb_len == 1);
      if (hmma_gu_act_bf16(
              x2c, ex_1d, w_gu16, eb_ptr, eb_is_scalar, eb_s, mid16.data_ptr(), act_type)) {
        launch_quantize_rows_inplace_fast(
            mid16.data_ptr(), e_mid.data_ptr<int16_t>(), M, D, stream);
        return {mid16, e_mid};
      }
    }
  }

  const int64_t chunk_bytes = std::max<int64_t>(16, chunk_mb) * 1024LL * 1024LL;
  const int64_t row_f32_bytes = two_d * static_cast<int64_t>(sizeof(float));

  // Fallback prefill path (M > 128, unaligned D/K): cuBLASLt FP16->FP32 -> epilogue_act_mul_pack_f32.
  if (M > 128 && row_f32_bytes <= chunk_bytes) {
    int64_t m_chunk = M;
    if (M * row_f32_bytes > chunk_bytes) {
      const int64_t mc = chunk_bytes / row_f32_bytes;
      m_chunk = std::max<int64_t>(1, std::min<int64_t>(M, mc >= 64 ? (mc / 64) * 64 : mc));
    }
    at::Tensor c_scratch = at::empty({m_chunk, two_d}, w_gu16.options().dtype(torch::kFloat32));
    const int16_t* ex_ptr = ex_1d.data_ptr<int16_t>();
    __half* mid_ptr = reinterpret_cast<__half*>(mid16.data_ptr());
    int16_t* emid_ptr = e_mid.data_ptr<int16_t>();

    for (int64_t m0 = 0; m0 < M; m0 += m_chunk) {
      const int64_t mc = std::min<int64_t>(m_chunk, M - m0);
      at::Tensor a_sub = x16_2d.narrow(0, m0, mc);
      at::Tensor c_sub = (mc == m_chunk)
          ? c_scratch : c_scratch.view({-1}).narrow(0, 0, mc * two_d).view({mc, two_d});
      TORCH_CHECK(cublaslt_gemm_f16_to_f32(a_sub, w_gu16, c_sub),
                  "cublaslt_gemm_f16_to_f32 failed in bf16_gate_up_act_pack for M=", mc,
                  " N=", two_d, " K=", K);
      check_cuda(volta_bf16::core::epilogue_act_mul_pack_f32(
          c_sub.data_ptr<float>(), ex_ptr + m0, eb_ptr, eb_len, eb_s,
          mid_ptr + m0 * D, emid_ptr + m0, mc, D, static_cast<int>(act_type),
          volta_bf16::core::kDefaultTargetExp, stream),
          "epilogue_act_mul_pack_f32");
    }
    return {mid16, e_mid};
  }

  // Decode (M <= 128) or pathological huge-D fallback: prepacked linear -> 1-pass fused_act_mul_pack.
  at::Tensor gate_up = at::empty({M, two_d}, w_gu16.options().dtype(torch::kBFloat16));
  if (M <= 128 && (K & 7) == 0 && w_gu16.is_contiguous() && is_ptr_aligned16(w_gu16.data_ptr())) {
    at::Tensor x2c = x16_2d.is_contiguous() ? x16_2d : x16_2d.contiguous();
    if (is_ptr_aligned16(x2c.data_ptr())) {
      skinny_gemm_bf16_prepacked_auto_ws(
          x2c, ex_1d, w_gu16, ew_gu, ew_gu_scalar, c10::nullopt, gate_up);
    } else {
      bf16_prepacked_gemm_epilogue<false>(
          x16_2d, ex_1d, w_gu16, ew_gu, ew_gu_scalar, c10::nullopt, chunk_mb, gate_up);
    }
  } else {
    bf16_prepacked_gemm_epilogue<false>(
        x16_2d, ex_1d, w_gu16, ew_gu, ew_gu_scalar, c10::nullopt, chunk_mb, gate_up);
  }
  launch_fused_act_mul_pack_fast(
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
      reinterpret_cast<__half*>(mid16.data_ptr()),
      e_mid.data_ptr<int16_t>(), M, D, static_cast<int>(act_type), stream);
  return {mid16, e_mid};
}

}  // namespace attpatt_v100
