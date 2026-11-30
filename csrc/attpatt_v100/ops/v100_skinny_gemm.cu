// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) V4 Zero-Table Skinny-GEMM for decode M = 1..128 (FP16 inputs/output, FP32 accum).
//
// Iteration 4 upgrades driven by ncu_v3.csv:
//   - M = 1: Zero-SMEM UNROLL_K=2 FMA (800-865 GB/s = 94-101% HBM PHY!).
//   - M = 2..4: SMEM-staged x FMA (776-835 GB/s = 91-98% HBM!).
//   - M = 5..32: 2-stage SMEM ping-pong Volta WMMA (BK=64, 128 B full cache lines, 1 __syncthreads()
//                per K=64 tile -> fixes V3's 62% long-scoreboard / 15% barrier stall!).
//   - M = 33..128: BM=64, BN=128, BK=64 (8 warps, 2x2 WMMA tiles/warp -> 2x arithmetic intensity per
//                SMEM load, 2x fewer CTAs / half A traffic, 32.8 KiB SMEM <= 48 KiB!).
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

namespace attpatt_v100 {

using namespace nvcuda;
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

// ---------------------------------------------------------------------------
// Regime 1a: M = 1 Zero-SMEM FMA (800-865 GB/s measured)
// ---------------------------------------------------------------------------
template <int NW, int RPT, bool HAS_BIAS, bool SPLIT_K>
__global__ void __launch_bounds__(NW * SG_WARP, 4) skinny_gemm_m1_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const half* __restrict__ bias,
    half* __restrict__ y,
    float* __restrict__ ws,
    int32_t N,
    int32_t K,
    int32_t k_vecs_per_split) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_base = (blockIdx.x * NW + warp) * RPT;
  if (n_base >= N) return;

  const int k_vecs = K >> 3;
  const int pid_k = blockIdx.y;
  const int kv0 = pid_k * k_vecs_per_split;
  const int kv1 = min(kv0 + k_vecs_per_split, k_vecs);
  if (kv0 >= kv1) return;

  float acc[RPT];
#pragma unroll
  for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  int kv = kv0 + lane;
  for (; kv + 32 < kv1; kv += 64) {
    const uint4 xv0 = __ldg(x_u4 + kv);
    const uint4 xv1 = __ldg(x_u4 + kv + 32);
    uint4 w0[RPT], w1[RPT];
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
      const int nr = n_base + r;
      const int64_t row = static_cast<int64_t>(nr) * k_vecs;
      w0[r] = (nr < N) ? __ldg(w_u4 + row + kv) : make_uint4(0, 0, 0, 0);
      w1[r] = (nr < N) ? __ldg(w_u4 + row + kv + 32) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int r = 0; r < RPT; ++r) acc[r] += sg_dot8(xv0, w0[r]) + sg_dot8(xv1, w1[r]);
  }
  if (kv < kv1) {
    const uint4 xv0 = __ldg(x_u4 + kv);
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
      const int nr = n_base + r;
      if (nr < N) acc[r] += sg_dot8(xv0, __ldg(w_u4 + static_cast<int64_t>(nr) * k_vecs + kv));
    }
  }

#pragma unroll
  for (int r = 0; r < RPT; ++r) {
    const int nr = n_base + r;
    if (nr < N) {
      const float bval = (!SPLIT_K && HAS_BIAS && lane == 0) ? __half2float(__ldg(bias + nr)) : 0.0f;
      const float v = sg_warp_sum(acc[r]);
      if (lane == 0) {
        if constexpr (!SPLIT_K) y[nr] = __float2half(v + bval);
        else ws[static_cast<int64_t>(pid_k) * N + nr] = v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 1b: M = 2..4 SMEM-staged x FMA (776-835 GB/s measured)
// ---------------------------------------------------------------------------
template <int BM, int NW, int RPT, bool HAS_BIAS, bool SPLIT_K>
__global__ void __launch_bounds__(NW * SG_WARP, 4) skinny_gemm_m4_smem_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const half* __restrict__ bias,
    half* __restrict__ y,
    float* __restrict__ ws,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t k_vecs_per_split) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_base = (blockIdx.x * NW + warp) * RPT;
  const int k_vecs = K >> 3;
  const int pid_k = blockIdx.y;
  const int kv0 = pid_k * k_vecs_per_split;
  const int kv1 = min(kv0 + k_vecs_per_split, k_vecs);
  if (kv0 >= kv1) return;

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
    for (int m = warp; m < M; m += NW) {
      const uint4* xm = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);
      s_x[m][lane] = (kv + lane < kv1) ? __ldg(xm + kv + lane) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int idx_k = kv + lane;
    if (idx_k < kv1 && n_base < N) {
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
          for (int r = 0; r < RPT; ++r) acc[r][m] += sg_dot8(xv, wreg[r]);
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
            if constexpr (!SPLIT_K) y[static_cast<int64_t>(m) * N + nr] = __float2half(v + bval);
            else ws[(static_cast<int64_t>(pid_k) * M + m) * N + nr] = v;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 2a: M = 5..32 2-Stage SMEM Ping-Pong Volta WMMA (BK=64, 1 sync/tile!)
//   - BM=16, BN=64, 4 warps (WM=1, WN=4): 23.0 KiB SMEM -> 4 CTAs/SM
//   - BM=32, BN=64, 8 warps (WM=2, WN=4): 27.6 KiB SMEM -> 3 CTAs/SM
// ---------------------------------------------------------------------------
template <int BM, int BN, int WM_WARPS, int WN_WARPS, bool HAS_BIAS, bool SPLIT_K>
__global__ void __launch_bounds__(WM_WARPS * WN_WARPS * 32, (WM_WARPS * WN_WARPS >= 8 ? 2 : 3)) skinny_gemm_wmma_2stage_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const half* __restrict__ bias,
    half* __restrict__ y,
    float* __restrict__ ws,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t k_per_split) {
  constexpr int NT = WM_WARPS * WN_WARPS * 32;
  constexpr int BK = 64;
  constexpr int BK_PAD = 72;
  constexpr int K_VECS_TILE = BK / 8;
  constexpr int WARP_M_TILES = (BM / 16) / WM_WARPS;
  constexpr int WARP_N_TILES = (BN / 16) / WN_WARPS;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int warp_m = warp / WN_WARPS;
  const int warp_n = warp % WN_WARPS;

  const int m0 = blockIdx.z * BM;
  const int n0 = blockIdx.x * BN;
  const int pid_k = blockIdx.y;
  const int k_start = pid_k * k_per_split;
  const int k_end = min(k_start + k_per_split, K);
  if (m0 >= M || n0 >= N || k_start >= k_end) return;

  __shared__ __align__(16) union {
    struct {
      half A[2][BM][BK_PAD];
      half B[2][BN][BK_PAD];
    } ab;
    float C[BM][BN];
  } smem;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WARP_M_TILES][WARP_N_TILES];
#pragma unroll
  for (int i = 0; i < WARP_M_TILES; ++i)
#pragma unroll
    for (int j = 0; j < WARP_N_TILES; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  const int k_vecs = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  constexpr int A_VECS = BM * K_VECS_TILE;
  constexpr int B_VECS = BN * K_VECS_TILE;
  constexpr int A_ITERS = (A_VECS + NT - 1) / NT;
  constexpr int B_ITERS = (B_VECS + NT - 1) / NT;

  int stage = 0;
  {
    const int kv_base = k_start >> 3;
#pragma unroll
    for (int t = 0; t < A_ITERS; ++t) {
      const int idx = tid + t * NT;
      if (idx < A_VECS) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int gm = m0 + r;
        const int gkv = kv_base + c;
        const uint4 val = (gm < M && (gkv << 3) < k_end)
                              ? __ldg(x_u4 + static_cast<int64_t>(gm) * k_vecs + gkv)
                              : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&smem.ab.A[0][r][c * 8])[0] = val;
      }
    }
#pragma unroll
    for (int t = 0; t < B_ITERS; ++t) {
      const int idx = tid + t * NT;
      if (idx < B_VECS) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int gn = n0 + r;
        const int gkv = kv_base + c;
        const uint4 val = (gn < N && (gkv << 3) < k_end)
                              ? __ldg(w_u4 + static_cast<int64_t>(gn) * k_vecs + gkv)
                              : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&smem.ab.B[0][r][c * 8])[0] = val;
      }
    }
  }
  __syncthreads();

  for (int k = k_start; k < k_end; k += BK) {
    const int next_k = k + BK;
    const int next_stage = stage ^ 1;
    uint4 reg_a[A_ITERS];
    uint4 reg_b[B_ITERS];
    if (next_k < k_end) {
      const int kv_base = next_k >> 3;
#pragma unroll
      for (int t = 0; t < A_ITERS; ++t) {
        const int idx = tid + t * NT;
        if (idx < A_VECS) {
          const int r = idx >> 3;
          const int c = idx & 7;
          const int gm = m0 + r;
          const int gkv = kv_base + c;
          reg_a[t] = (gm < M && (gkv << 3) < k_end)
                         ? __ldg(x_u4 + static_cast<int64_t>(gm) * k_vecs + gkv)
                         : make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int t = 0; t < B_ITERS; ++t) {
        const int idx = tid + t * NT;
        if (idx < B_VECS) {
          const int r = idx >> 3;
          const int c = idx & 7;
          const int gn = n0 + r;
          const int gkv = kv_base + c;
          reg_b[t] = (gn < N && (gkv << 3) < k_end)
                         ? __ldg(w_u4 + static_cast<int64_t>(gn) * k_vecs + gkv)
                         : make_uint4(0, 0, 0, 0);
        }
      }
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k_sub = ks * 16;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[WARP_M_TILES];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[WARP_N_TILES];
#pragma unroll
      for (int i = 0; i < WARP_M_TILES; ++i)
        wmma::load_matrix_sync(fa[i], &smem.ab.A[stage][(warp_m * WARP_M_TILES + i) * 16][k_sub], BK_PAD);
#pragma unroll
      for (int j = 0; j < WARP_N_TILES; ++j)
        wmma::load_matrix_sync(fb[j], &smem.ab.B[stage][(warp_n * WARP_N_TILES + j) * 16][k_sub], BK_PAD);
#pragma unroll
      for (int i = 0; i < WARP_M_TILES; ++i)
#pragma unroll
        for (int j = 0; j < WARP_N_TILES; ++j)
          wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
    }

    // 2-stage ping-pong: NO pre-write __syncthreads() needed -> only ONE sync per K=64 tile!
    if (next_k < k_end) {
#pragma unroll
      for (int t = 0; t < A_ITERS; ++t) {
        const int idx = tid + t * NT;
        if (idx < A_VECS) {
          const int r = idx >> 3;
          const int c = idx & 7;
          reinterpret_cast<uint4*>(&smem.ab.A[next_stage][r][c * 8])[0] = reg_a[t];
        }
      }
#pragma unroll
      for (int t = 0; t < B_ITERS; ++t) {
        const int idx = tid + t * NT;
        if (idx < B_VECS) {
          const int r = idx >> 3;
          const int c = idx & 7;
          reinterpret_cast<uint4*>(&smem.ab.B[next_stage][r][c * 8])[0] = reg_b[t];
        }
      }
      __syncthreads();
      stage = next_stage;
    }
  }

  __syncthreads();
#pragma unroll
  for (int i = 0; i < WARP_M_TILES; ++i)
#pragma unroll
    for (int j = 0; j < WARP_N_TILES; ++j)
      wmma::store_matrix_sync(&smem.C[(warp_m * WARP_M_TILES + i) * 16][(warp_n * WARP_N_TILES + j) * 16],
                              acc[i][j], BN, wmma::mem_row_major);
  __syncthreads();

  constexpr int TOTAL_C = BM * BN;
  for (int idx = tid; idx < TOTAL_C; idx += NT) {
    const int r = idx / BN;
    const int c = idx - r * BN;
    const int gm = m0 + r;
    const int gn = n0 + c;
    if (gm < M && gn < N) {
      float val = smem.C[r][c];
      if constexpr (!SPLIT_K) {
        if constexpr (HAS_BIAS) val += __half2float(__ldg(bias + gn));
        y[static_cast<int64_t>(gm) * N + gn] = __float2half(val);
      } else {
        ws[(static_cast<int64_t>(pid_k) * M + gm) * N + gn] = val;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 2b: M = 33..128 Wide-Tile BM=64, BN=128, BK=64 (8 warps, 2x2 WMMA/warp!)
//   - 2x arithmetic intensity per SMEM load vs BN=64 (cuts LDS/HMMA ratio in half!)
//   - Half the CTAs -> cuts A[M, K] HBM reads in half!
//   - 1-stage SMEM + register prefetch: max(27.6 KiB ab, 32.8 KiB C) = 32.8 KiB <= 48 KiB
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool SPLIT_K>
__global__ void __launch_bounds__(256, 2) skinny_gemm_wmma_64x128_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const half* __restrict__ bias,
    half* __restrict__ y,
    float* __restrict__ ws,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t k_per_split) {
  constexpr int BM = 64;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int BK_PAD = 72;
  constexpr int NT = 256;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int warp_m = warp >> 2;  // 0..1 (each covers 32 M rows = 2 WMMA tiles)
  const int warp_n = warp & 3;   // 0..3 (each covers 32 N cols = 2 WMMA tiles)

  const int m0 = blockIdx.z * BM;
  const int n0 = blockIdx.x * BN;
  const int pid_k = blockIdx.y;
  const int k_start = pid_k * k_per_split;
  const int k_end = min(k_start + k_per_split, K);
  if (m0 >= M || n0 >= N || k_start >= k_end) return;

  __shared__ __align__(16) union {
    struct {
      half A[BM][BK_PAD];
      half B[BN][BK_PAD];
    } ab;
    float C[BM][BN];
  } smem;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  const int k_vecs = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  // Initial tile load: A = 512 uint4 (2/thread), B = 1024 uint4 (4/thread)
  {
    const int kv_base = k_start >> 3;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int idx = tid + t * NT;
      const int r = idx >> 3;
      const int c = idx & 7;
      const int gm = m0 + r;
      const int gkv = kv_base + c;
      const uint4 val = (gm < M && (gkv << 3) < k_end)
                            ? __ldg(x_u4 + static_cast<int64_t>(gm) * k_vecs + gkv)
                            : make_uint4(0, 0, 0, 0);
      reinterpret_cast<uint4*>(&smem.ab.A[r][c * 8])[0] = val;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int idx = tid + t * NT;
      const int r = idx >> 3;
      const int c = idx & 7;
      const int gn = n0 + r;
      const int gkv = kv_base + c;
      const uint4 val = (gn < N && (gkv << 3) < k_end)
                            ? __ldg(w_u4 + static_cast<int64_t>(gn) * k_vecs + gkv)
                            : make_uint4(0, 0, 0, 0);
      reinterpret_cast<uint4*>(&smem.ab.B[r][c * 8])[0] = val;
    }
  }
  __syncthreads();

  for (int k = k_start; k < k_end; k += BK) {
    const int next_k = k + BK;
    uint4 reg_a[2];
    uint4 reg_b[4];
    if (next_k < k_end) {
      const int kv_base = next_k >> 3;
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const int idx = tid + t * NT;
        const int r = idx >> 3;
        const int c = idx & 7;
        const int gm = m0 + r;
        const int gkv = kv_base + c;
        reg_a[t] = (gm < M && (gkv << 3) < k_end)
                       ? __ldg(x_u4 + static_cast<int64_t>(gm) * k_vecs + gkv)
                       : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int idx = tid + t * NT;
        const int r = idx >> 3;
        const int c = idx & 7;
        const int gn = n0 + r;
        const int gkv = kv_base + c;
        reg_b[t] = (gn < N && (gkv << 3) < k_end)
                       ? __ldg(w_u4 + static_cast<int64_t>(gn) * k_vecs + gkv)
                       : make_uint4(0, 0, 0, 0);
      }
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k_sub = ks * 16;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[2];
      wmma::load_matrix_sync(fa[0], &smem.ab.A[warp_m * 32][k_sub], BK_PAD);
      wmma::load_matrix_sync(fa[1], &smem.ab.A[warp_m * 32 + 16][k_sub], BK_PAD);
      wmma::load_matrix_sync(fb[0], &smem.ab.B[warp_n * 32][k_sub], BK_PAD);
      wmma::load_matrix_sync(fb[1], &smem.ab.B[warp_n * 32 + 16][k_sub], BK_PAD);
      wmma::mma_sync(acc[0][0], fa[0], fb[0], acc[0][0]);
      wmma::mma_sync(acc[0][1], fa[0], fb[1], acc[0][1]);
      wmma::mma_sync(acc[1][0], fa[1], fb[0], acc[1][0]);
      wmma::mma_sync(acc[1][1], fa[1], fb[1], acc[1][1]);
    }

    if (next_k < k_end) {
      __syncthreads();
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const int idx = tid + t * NT;
        const int r = idx >> 3;
        const int c = idx & 7;
        reinterpret_cast<uint4*>(&smem.ab.A[r][c * 8])[0] = reg_a[t];
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int idx = tid + t * NT;
        const int r = idx >> 3;
        const int c = idx & 7;
        reinterpret_cast<uint4*>(&smem.ab.B[r][c * 8])[0] = reg_b[t];
      }
      __syncthreads();
    }
  }

  __syncthreads();
  wmma::store_matrix_sync(&smem.C[warp_m * 32][warp_n * 32], acc[0][0], BN, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m * 32][warp_n * 32 + 16], acc[0][1], BN, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m * 32 + 16][warp_n * 32], acc[1][0], BN, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m * 32 + 16][warp_n * 32 + 16], acc[1][1], BN, wmma::mem_row_major);
  __syncthreads();

  constexpr int TOTAL_C = BM * BN;
  for (int idx = tid; idx < TOTAL_C; idx += NT) {
    const int r = idx >> 7;
    const int c = idx & 127;
    const int gm = m0 + r;
    const int gn = n0 + c;
    if (gm < M && gn < N) {
      float val = smem.C[r][c];
      if constexpr (!SPLIT_K) {
        if constexpr (HAS_BIAS) val += __half2float(__ldg(bias + gn));
        y[static_cast<int64_t>(gm) * N + gn] = __float2half(val);
      } else {
        ws[(static_cast<int64_t>(pid_k) * M + gm) * N + gn] = val;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Vectorized Split-K reduction kernel
// ---------------------------------------------------------------------------
template <bool HAS_BIAS>
__global__ void __launch_bounds__(256) skinny_gemm_reduce_vec4_kernel(
    const float* __restrict__ ws,
    const half* __restrict__ bias,
    half* __restrict__ y,
    int32_t MN_vec4,
    int32_t N_vec4,
    int32_t SK) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= MN_vec4) return;
  const float4* ws4 = reinterpret_cast<const float4*>(ws);
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < SK; ++s) {
    const float4 v = __ldg(ws4 + static_cast<int64_t>(s) * MN_vec4 + idx);
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  if constexpr (HAS_BIAS) {
    const int n4 = idx % N_vec4;
    const half2* b2 = reinterpret_cast<const half2*>(bias) + n4 * 2;
    const float2 bf0 = __half22float2(__ldg(b2));
    const float2 bf1 = __half22float2(__ldg(b2 + 1));
    acc.x += bf0.x; acc.y += bf0.y; acc.z += bf1.x; acc.w += bf1.y;
  }
  uint2 out2;
  half2* h2 = reinterpret_cast<half2*>(&out2);
  h2[0] = __floats2half2_rn(acc.x, acc.y);
  h2[1] = __floats2half2_rn(acc.z, acc.w);
  reinterpret_cast<uint2*>(y)[idx] = out2;
}

template <bool HAS_BIAS>
__global__ void __launch_bounds__(256) skinny_gemm_reduce_scalar_kernel(
    const float* __restrict__ ws,
    const half* __restrict__ bias,
    half* __restrict__ y,
    int32_t MN,
    int32_t N,
    int32_t SK) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= MN) return;
  float sum = 0.0f;
  for (int s = 0; s < SK; ++s) sum += __ldg(ws + static_cast<int64_t>(s) * MN + idx);
  if constexpr (HAS_BIAS) sum += __half2float(__ldg(bias + (idx % N)));
  y[idx] = __float2half(sum);
}

static void launch_reduce(
    const float* ws, const half* bias, half* y, int32_t M, int32_t N, int32_t SK, bool has_bias, cudaStream_t stream) {
  const int32_t MN = M * N;
  if ((N & 3) == 0) {
    const int32_t MN4 = MN >> 2;
    const int32_t N4 = N >> 2;
    if (has_bias) skinny_gemm_reduce_vec4_kernel<true><<<(MN4 + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN4, N4, SK);
    else skinny_gemm_reduce_vec4_kernel<false><<<(MN4 + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN4, N4, SK);
  } else {
    if (has_bias) skinny_gemm_reduce_scalar_kernel<true><<<(MN + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN, N, SK);
    else skinny_gemm_reduce_scalar_kernel<false><<<(MN + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN, N, SK);
  }
}

static int32_t choose_split_k_fma(int32_t N, int32_t K, int32_t rows_per_cta) {
  const int32_t n_blocks = (N + rows_per_cta - 1) / rows_per_cta;
  int32_t sk = 1;
  while (n_blocks * sk < 320 && sk < 8 && (K / (sk * 2)) >= 512) sk *= 2;
  return sk;
}

static int32_t choose_split_k_wmma(int32_t M, int32_t N, int32_t K, int32_t BM, int32_t BN) {
  const int32_t base_blocks = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
  int32_t sk = 1;
  while (base_blocks * sk < 240 && sk < 4 && (K / (sk * 2)) >= 512) sk *= 2;
  return sk;
}

template <int RPT>
static void launch_m1(
    const half* x, const half* w, const half* bias, half* y, float* ws,
    int32_t N, int32_t K, int32_t SK, bool has_bias, cudaStream_t stream) {
  constexpr int NW = 4;
  const int32_t n_blocks = (N + NW * RPT - 1) / (NW * RPT);
  const int32_t k_vecs = K >> 3;
  const int32_t kvps = (((k_vecs + SK - 1) / SK) + 31) & ~31;
  dim3 grid(n_blocks, SK);
  if (SK == 1) {
    if (has_bias) skinny_gemm_m1_kernel<NW, RPT, true, false><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, N, K, kvps);
    else skinny_gemm_m1_kernel<NW, RPT, false, false><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, N, K, kvps);
  } else {
    skinny_gemm_m1_kernel<NW, RPT, false, true><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, N, K, kvps);
    launch_reduce(ws, bias, y, 1, N, SK, has_bias, stream);
  }
}

template <int RPT>
static void launch_m4(
    const half* x, const half* w, const half* bias, half* y, float* ws,
    int32_t M, int32_t N, int32_t K, int32_t SK, bool has_bias, cudaStream_t stream) {
  constexpr int NW = 4;
  const int32_t n_blocks = (N + NW * RPT - 1) / (NW * RPT);
  const int32_t k_vecs = K >> 3;
  const int32_t kvps = (((k_vecs + SK - 1) / SK) + 31) & ~31;
  dim3 grid(n_blocks, SK);
  if (SK == 1) {
    if (has_bias) skinny_gemm_m4_smem_kernel<4, NW, RPT, true, false><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, M, N, K, kvps);
    else skinny_gemm_m4_smem_kernel<4, NW, RPT, false, false><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, M, N, K, kvps);
  } else {
    skinny_gemm_m4_smem_kernel<4, NW, RPT, false, true><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, M, N, K, kvps);
    launch_reduce(ws, bias, y, M, N, SK, has_bias, stream);
  }
}

template <int BM, int BN, int WM_WARPS, int WN_WARPS>
static void launch_wmma_2stage(
    const half* x, const half* w, const half* bias, half* y, float* ws,
    int32_t M, int32_t N, int32_t K, int32_t SK, bool has_bias, cudaStream_t stream) {
  constexpr int NT = WM_WARPS * WN_WARPS * 32;
  const int32_t n_blocks = (N + BN - 1) / BN;
  const int32_t m_blocks = (M + BM - 1) / BM;
  const int32_t kps = (((K + SK - 1) / SK) + 63) & ~63;
  dim3 grid(n_blocks, SK, m_blocks);
  if (SK == 1) {
    if (has_bias) skinny_gemm_wmma_2stage_kernel<BM, BN, WM_WARPS, WN_WARPS, true, false><<<grid, NT, 0, stream>>>(x, w, bias, y, ws, M, N, K, kps);
    else skinny_gemm_wmma_2stage_kernel<BM, BN, WM_WARPS, WN_WARPS, false, false><<<grid, NT, 0, stream>>>(x, w, bias, y, ws, M, N, K, kps);
  } else {
    skinny_gemm_wmma_2stage_kernel<BM, BN, WM_WARPS, WN_WARPS, false, true><<<grid, NT, 0, stream>>>(x, w, bias, y, ws, M, N, K, kps);
    launch_reduce(ws, bias, y, M, N, SK, has_bias, stream);
  }
}

static void launch_wmma_64x128(
    const half* x, const half* w, const half* bias, half* y, float* ws,
    int32_t M, int32_t N, int32_t K, int32_t SK, bool has_bias, cudaStream_t stream) {
  const int32_t n_blocks = (N + 127) / 128;
  const int32_t m_blocks = (M + 63) / 64;
  const int32_t kps = (((K + SK - 1) / SK) + 63) & ~63;
  dim3 grid(n_blocks, SK, m_blocks);
  if (SK == 1) {
    if (has_bias) skinny_gemm_wmma_64x128_kernel<true, false><<<grid, 256, 0, stream>>>(x, w, bias, y, ws, M, N, K, kps);
    else skinny_gemm_wmma_64x128_kernel<false, false><<<grid, 256, 0, stream>>>(x, w, bias, y, ws, M, N, K, kps);
  } else {
    skinny_gemm_wmma_64x128_kernel<false, true><<<grid, 256, 0, stream>>>(x, w, bias, y, ws, M, N, K, kps);
    launch_reduce(ws, bias, y, M, N, SK, has_bias, stream);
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
  TORCH_CHECK(K % 8 == 0 && M >= 1 && M <= 128, "skinny_gemm_fp16 supports 1 <= M <= 128 and K % 8 == 0");

  const bool has_bias = bias.has_value() && bias.value().defined();
  const half* b_ptr = has_bias ? reinterpret_cast<const half*>(bias.value().data_ptr<at::Half>()) : nullptr;
  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* w_ptr = reinterpret_cast<const half*>(w.data_ptr<at::Half>());
  half* y_ptr = reinterpret_cast<half*>(y.data_ptr<at::Half>());
  float* ws_ptr = ws.data_ptr<float>();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

  if (M == 1) {
    if (N <= 8192) {
      const int32_t sk = choose_split_k_fma(N, K, 8);
      TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
      launch_m1<2>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, N, K, sk, has_bias, stream);
    } else {
      const int32_t sk = choose_split_k_fma(N, K, 16);
      TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
      launch_m1<4>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, N, K, sk, has_bias, stream);
    }
  } else if (M <= 4) {
    if (N <= 8192) {
      const int32_t sk = choose_split_k_fma(N, K, 8);
      TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
      launch_m4<2>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, sk, has_bias, stream);
    } else {
      const int32_t sk = choose_split_k_fma(N, K, 16);
      TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
      launch_m4<4>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, sk, has_bias, stream);
    }
  } else if (M <= 16) {
    const int32_t sk = choose_split_k_wmma(M, N, K, 16, 64);
    TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
    launch_wmma_2stage<16, 64, 1, 4>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, sk, has_bias, stream);
  } else if (M <= 32 && N <= 8192) {
    // Narrow projections at M=17..32: BM=32, BN=64 2-stage avoids 50% M-padding waste and doubles N-blocks
    const int32_t sk = choose_split_k_wmma(M, N, K, 32, 64);
    TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
    launch_wmma_2stage<32, 64, 2, 4>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, sk, has_bias, stream);
  } else {
    // Wide projections (M=17..32, N>8192) and all M=33..128: wide BM=64, BN=128, BK=64 (2x2 WMMA/warp)
    const int32_t sk = choose_split_k_wmma(M, N, K, 64, 128);
    TORCH_CHECK(sk == 1 || ws.numel() >= static_cast<int64_t>(sk) * M * N);
    launch_wmma_64x128(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, sk, has_bias, stream);
  }
  return y;
}

}  // namespace attpatt_v100
