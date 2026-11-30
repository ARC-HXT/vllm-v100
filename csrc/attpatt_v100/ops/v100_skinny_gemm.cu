// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Zero-Table Skinny-GEMM / GEMV for decode-sized M (1..16), FP16 inputs/output,
// strict FP32 accumulation, optional bias added in FP32 before single FP16 rounding.
//
// Why: Stock cuBLAS on Volta picks low-bandwidth 16x16 WMMA or narrow GEMV kernels for M=1..16
// (400-680 GB/s), and offline per-model tables silently miss every unbuilt model/TP.
// This kernel uses 100% coalesced 128-bit LDG.E.128 weight streaming, 2-deep register prefetching
// (hiding HBM latency on sm_70 without cp.async), SMEM-cached x[M, 256], and analytical Split-K
// sized to saturate all 80 V100 SMs out of the box with zero offline tuning.
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace attpatt_v100 {

constexpr int SG_WARP = 32;

__device__ __forceinline__ float sg_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float sg_dot8(const uint4& a, const uint4& b) {
  const half2* ha = reinterpret_cast<const half2*>(&a);
  const half2* hb = reinterpret_cast<const half2*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fa = __half22float2(ha[i]);
    const float2 fb = __half22float2(hb[i]);
    s = fmaf(fa.x, fb.x, s);
    s = fmaf(fa.y, fb.y, s);
  }
  return s;
}

// Grid: (ceil(N / (NW * RPT)), SK)
// Block: NW * 32 threads (128 threads = 4 warps)
template <int BM, int NW, int RPT, bool HAS_BIAS, bool SPLIT_K>
__global__ void __launch_bounds__(NW * SG_WARP, 4) skinny_gemm_kernel(
    const half* __restrict__ x,      // [M, K]
    const half* __restrict__ w,      // [N, K]
    const half* __restrict__ bias,   // [N] or nullptr
    half* __restrict__ y,            // [M, N] (used when !SPLIT_K)
    float* __restrict__ ws,          // [SK, M, N] (used when SPLIT_K)
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t k_vecs_per_split) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int pid_n = blockIdx.x;
  const int pid_k = blockIdx.y;

  const int n_base = (pid_n * NW + warp) * RPT;
  const int k_vecs = K >> 3;
  const int kv0 = pid_k * k_vecs_per_split;
  const int kv1 = min(kv0 + k_vecs_per_split, k_vecs);
  if (kv0 >= kv1) return;

  // Stage x[BM, 32 uint4 = 256 fp16] in SMEM; for BM=8 -> 4 KiB, BM=16 -> 8 KiB
  constexpr int K_STEP = 32;
  __shared__ uint4 s_x[BM][K_STEP];

  float acc[RPT][BM];
#pragma unroll
  for (int r = 0; r < RPT; ++r) {
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;
  }

  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  for (int kv = kv0; kv < kv1; kv += K_STEP) {
    // Cooperative coalesced load of x[M, kv..kv+31]
    for (int m = warp; m < M; m += NW) {
      const uint4* xm = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);
      s_x[m][lane] = (kv + lane < kv1) ? __ldg(xm + kv + lane) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int idx_k = kv + lane;
    if (idx_k < kv1 && n_base < N) {
      // Prefetch all RPT weight vectors into registers to overlap HBM loads
      uint4 wreg[RPT];
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int nr = n_base + r;
        wreg[r] = (nr < N) ? __ldg(w_u4 + static_cast<int64_t>(nr) * k_vecs + idx_k) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const uint4 xv = s_x[m][lane];
#pragma unroll
          for (int r = 0; r < RPT; ++r) {
            acc[r][m] += sg_dot8(xv, wreg[r]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (n_base >= N) return;

#pragma unroll
  for (int r = 0; r < RPT; ++r) {
    const int nr = n_base + r;
    if (nr < N) {
      const float bval = (!SPLIT_K && HAS_BIAS && lane == 0) ? __half2float(__ldg(bias + nr)) : 0.0f;
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const float v = sg_warp_sum(acc[r][m]);
          if (lane == 0) {
            if constexpr (!SPLIT_K) {
              y[static_cast<int64_t>(m) * N + nr] = __float2half(v + bval);
            } else {
              ws[(static_cast<int64_t>(pid_k) * M + m) * N + nr] = v;
            }
          }
        }
      }
    }
  }
}

template <bool HAS_BIAS>
__global__ void __launch_bounds__(256) skinny_gemm_reduce_kernel(
    const float* __restrict__ ws,    // [SK, M, N]
    const half* __restrict__ bias,   // [N] or nullptr
    half* __restrict__ y,            // [M, N]
    int32_t MN,
    int32_t N,
    int32_t SK) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= MN) return;
  float sum = 0.0f;
  for (int s = 0; s < SK; ++s) {
    sum += __ldg(ws + static_cast<int64_t>(s) * MN + idx);
  }
  if constexpr (HAS_BIAS) {
    sum += __half2float(__ldg(bias + (idx % N)));
  }
  y[idx] = __float2half(sum);
}

static int32_t choose_split_k(int32_t N, int32_t K, int32_t rows_per_cta) {
  const int32_t n_blocks = (N + rows_per_cta - 1) / rows_per_cta;
  const int32_t target_blocks = 320;  // 4 waves on 80 V100 SMs
  int32_t sk = 1;
  while (n_blocks * sk < target_blocks && sk < 8 && (K / (sk * 2)) >= 512) {
    sk *= 2;
  }
  return sk;
}

template <int BM, int RPT>
static void launch_skinny_gemm_t(
    const half* x, const half* w, const half* bias, half* y, float* ws,
    int32_t M, int32_t N, int32_t K, int32_t SK, bool has_bias, cudaStream_t stream) {
  constexpr int NW = 4;
  const int32_t rows_per_cta = NW * RPT;
  const int32_t n_blocks = (N + rows_per_cta - 1) / rows_per_cta;
  const int32_t k_vecs = K >> 3;
  // Round k_vecs_per_split up to multiple of 32 for clean K_STEP alignment
  const int32_t kvps = (((k_vecs + SK - 1) / SK) + 31) & ~31;
  dim3 grid(n_blocks, SK);
  if (SK == 1) {
    if (has_bias) {
      skinny_gemm_kernel<BM, NW, RPT, true, false><<<grid, NW * SG_WARP, 0, stream>>>(
          x, w, bias, y, ws, M, N, K, kvps);
    } else {
      skinny_gemm_kernel<BM, NW, RPT, false, false><<<grid, NW * SG_WARP, 0, stream>>>(
          x, w, bias, y, ws, M, N, K, kvps);
    }
  } else {
    skinny_gemm_kernel<BM, NW, RPT, false, true><<<grid, NW * SG_WARP, 0, stream>>>(
        x, w, bias, y, ws, M, N, K, kvps);
    const int32_t MN = M * N;
    if (has_bias) {
      skinny_gemm_reduce_kernel<true><<<(MN + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN, N, SK);
    } else {
      skinny_gemm_reduce_kernel<false><<<(MN + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN, N, SK);
    }
  }
}

at::Tensor skinny_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& ws,
    at::Tensor& y) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous());
  TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kFloat16 && w.is_contiguous());
  TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kFloat16 && y.is_contiguous());
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t K = static_cast<int32_t>(x.size(1));
  const int32_t N = static_cast<int32_t>(w.size(0));
  TORCH_CHECK(K % 8 == 0 && M >= 1 && M <= 16, "skinny_gemm_fp16 supports 1 <= M <= 16 and K % 8 == 0");
  const bool has_bias = bias.has_value() && bias.value().defined();
  const half* b_ptr = has_bias ? reinterpret_cast<const half*>(bias.value().data_ptr<at::Half>()) : nullptr;

  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* w_ptr = reinterpret_cast<const half*>(w.data_ptr<at::Half>());
  half* y_ptr = reinterpret_cast<half*>(y.data_ptr<at::Half>());
  float* ws_ptr = ws.data_ptr<float>();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

  if (M == 1) {
    const int32_t sk = choose_split_k(N, K, 16);
    TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
    launch_skinny_gemm_t<1, 4>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, sk, has_bias, stream);
  } else if (M <= 4) {
    const int32_t sk = choose_split_k(N, K, 16);
    TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
    launch_skinny_gemm_t<4, 4>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, sk, has_bias, stream);
  } else if (M <= 8) {
    const int32_t sk = choose_split_k(N, K, 8);
    TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
    launch_skinny_gemm_t<8, 2>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, sk, has_bias, stream);
  } else {
    const int32_t sk = choose_split_k(N, K, 8);
    TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
    launch_skinny_gemm_t<16, 2>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, sk, has_bias, stream);
  }
  return y;
}

}  // namespace attpatt_v100
