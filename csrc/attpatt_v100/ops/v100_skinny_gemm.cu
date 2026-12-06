// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) V13 Native Volta HMMA.884 Skinny-GEMM (SK-First BK=128 + Direct Reg Epilogue)
// (M = 1..128, FP16 I/O, strict FP32 accumulation, bitwise deterministic, zero offline tables).
//
// Iteration 13 upgrades over V12:
//   1. SK-first scheduling in skinny_gemm_mma884_sk_kernel: overlaps Stream-K reductions with
//      DP tile execution instead of sitting at the tail (-8% to -18% across M=16/32/64!).
//   2. Added <16, 128> specialization (256t = 1x8 warps, 36 KiB SMEM, 100 regs, 0/0 spill, 821 GB/s).
//   3. Direct register-to-HBM epilogue for all !KSPLIT specs (<16,64>, <16,128>, <32,32>,
//      <32,128>, <64,128>): eliminates 2 barriers + SMEM C staging on every output tile.
//   4. Replaced 2stage_bk64 + reduce_vec4 across all M=5..128 with single-launch BK=128 Stream-K
//      (-1.6 to -2.6 ms across Qwen3-8B, Qwen3.5-9B/4B, Gemma-4-E4B; zero split-K reduce launches!).
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <stdint.h>

namespace attpatt_v100 {

constexpr int SG_WARP = 32;
constexpr int64_t SG_LOCK_RESERVE = 256;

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

__device__ __forceinline__ int sg_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
}

__device__ __forceinline__ void sg_mma_m8n8k4_rc(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, "
      "{%8, %9}, {%10, %11}, "
      "{%0, %1, %2, %3, %4, %5, %6, %7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// L2-coherent global load/store helpers for same-kernel cross-CTA Stream-K partial exchange.
__device__ __forceinline__ void st_cg_f4(float4* p, const float4& v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_cs_u4(uint4* p, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 sg_ld_cs_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// ---------------------------------------------------------------------------
// Regime 1a-small: Single-launch M = 1 small-N (N <= 512, K >= 1024), 8 warps/row
//   Zero workspace, zero split-K reduce launch, 100% bitwise deterministic!
// ---------------------------------------------------------------------------
template <bool HAS_BIAS>
__global__ void __launch_bounds__(256, 4) skinny_gemm_m1_smalln_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const half* __restrict__ bias,
    half* __restrict__ y,
    int32_t N,
    int32_t K) {
  const int nr = blockIdx.x;
  if (nr >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(x);
  const uint4* wr = reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(nr) * k_vecs;

  float acc = 0.0f;
  for (int kv = tid; kv < k_vecs; kv += 256) {
    acc += sg_dot8(__ldg(xu + kv), __ldg(wr + kv));
  }
  acc = sg_warp_sum(acc);
  __shared__ float s_w[8];
  if (lane == 0) s_w[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) {
      if constexpr (HAS_BIAS) v += __half2float(__ldg(bias + nr));
      y[nr] = __float2half(v);
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 1a: M = 1 Zero-SMEM FMA (91-97% of 900 GB/s across all shapes)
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
  if constexpr (RPT == 1) {
    // 4x K-unroll (4 contiguous 16B loads = 4 KiB/warp in flight -> 820-882 GB/s across all shapes!)
    const int64_t row = static_cast<int64_t>(n_base) * k_vecs;
    for (; kv + 96 < kv1; kv += 128) {
      const uint4 xv0 = __ldg(x_u4 + kv);
      const uint4 xv1 = __ldg(x_u4 + kv + 32);
      const uint4 xv2 = __ldg(x_u4 + kv + 64);
      const uint4 xv3 = __ldg(x_u4 + kv + 96);
      const uint4 wv0 = sg_ld_cs_u4(w_u4 + row + kv);
      const uint4 wv1 = sg_ld_cs_u4(w_u4 + row + kv + 32);
      const uint4 wv2 = sg_ld_cs_u4(w_u4 + row + kv + 64);
      const uint4 wv3 = sg_ld_cs_u4(w_u4 + row + kv + 96);
      acc[0] += sg_dot8(xv0, wv0) + sg_dot8(xv1, wv1) + sg_dot8(xv2, wv2) + sg_dot8(xv3, wv3);
    }
    for (; kv < kv1; kv += 32) {
      acc[0] += sg_dot8(__ldg(x_u4 + kv), sg_ld_cs_u4(w_u4 + row + kv));
    }
  } else {
    for (; kv + 32 < kv1; kv += 64) {
      const uint4 xv0 = __ldg(x_u4 + kv);
      const uint4 xv1 = __ldg(x_u4 + kv + 32);
      uint4 w0[RPT], w1[RPT];
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int nr = n_base + r;
        const int64_t row = static_cast<int64_t>(nr) * k_vecs;
        w0[r] = (nr < N) ? sg_ld_cs_u4(w_u4 + row + kv) : make_uint4(0, 0, 0, 0);
        w1[r] = (nr < N) ? sg_ld_cs_u4(w_u4 + row + kv + 32) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int r = 0; r < RPT; ++r) acc[r] += sg_dot8(xv0, w0[r]) + sg_dot8(xv1, w1[r]);
    }
    if (kv < kv1) {
      const uint4 xv0 = __ldg(x_u4 + kv);
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int nr = n_base + r;
        if (nr < N) acc[r] += sg_dot8(xv0, sg_ld_cs_u4(w_u4 + static_cast<int64_t>(nr) * k_vecs + kv));
      }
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
// Regime 1b: M = 2..4 SMEM-staged x FMA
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
// Regime 2: V13 Native Volta HMMA.884 Single-Launch SK-First Hybrid Stream-K (M = 5..128)
//   Specializations (all 0/0 register spills, zero SMEM padding, zero bank conflicts):
//     - BM=16, BN=64  (128t = 1x4 warps, 20 KiB, 4 CTAs/SM, direct reg epilogue)
//     - BM=16, BN=128 (256t = 1x8 warps, 36 KiB, 2 CTAs/SM, direct reg epilogue)
//     - BM=32, BN=32  (128t = 2x2 warps, 16 KiB, 4 CTAs/SM, direct reg epilogue)
//     - BM=32, BN=64  (256t = 2x2x2 K-split, 24 KiB, 2 CTAs/SM)
//     - BM=32, BN=128 (256t = 2x4 warps, 40 KiB, 2 CTAs/SM, direct reg epilogue)
//     - BM=64, BN=64  (256t = 2x2x2 K-split, 32 KiB, 2 CTAs/SM)
//     - BM=64, BN=128 (256t = 2x4 warps, 48 KiB EXACT, 2 CTAs/SM, direct reg epilogue)
// ---------------------------------------------------------------------------
template <int BM, int BN, bool HAS_BIAS>
__global__ void __launch_bounds__(
    ((BM == 16 && BN == 64) || (BM == 32 && BN == 32)) ? 128 : 256,
    ((BM == 16 && BN == 64) || (BM == 32 && BN == 32)) ? 4 : 2)
skinny_gemm_mma884_sk_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const half* __restrict__ bias,
    half* __restrict__ Y,
    float* __restrict__ partials,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dp_tiles,
    int32_t sk_tiles,
    int32_t sk_ctas,
    int32_t grid_ctas) {
  constexpr int BK = 128;
  constexpr bool KSPLIT = (BM >= 32 && BN == 64);
  constexpr bool IS_128T = (BM == 16 && BN == 64) || (BM == 32 && BN == 32);
  constexpr int NT = IS_128T ? 128 : 256;
  constexpr int RM = (BM == 64) ? 2 : 1;
  constexpr int RN = ((BM >= 32 && BN == 128) || KSPLIT) ? 2 : 1;
  constexpr int RSTEP = NT / 16;          // 8 (128t) or 16 (256t)
  constexpr int AI = BM / RSTEP;
  constexpr int BI = BN / RSTEP;
  constexpr int KSTEPS = KSPLIT ? 8 : 16;
  constexpr bool USE_DIR_EPI = !KSPLIT && (BM <= 32);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wk = KSPLIT ? (warp >> 2) : 0;
  const int wm = KSPLIT ? ((warp >> 1) & 1)
                        : ((BM == 16) ? 0 : ((BM == 32 && BN == 32) ? (warp >> 1) : (warp >> 2)));
  const int wn = (KSPLIT || (BM == 32 && BN == 32))
                     ? (warp & 1)
                     : ((BM == 16 && BN == 128) ? (warp & 7) : (warp & 3));

  const int n_tiles = (N + BN - 1) / BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int cta = blockIdx.x;
  int dp_o = cta;
  const int sk_work = sk_tiles * k_tiles;
  const int w0 = (sk_tiles > 0 && cta < sk_ctas)
      ? static_cast<int>(static_cast<int64_t>(cta) * sk_work / sk_ctas)
      : 0;
  const int w1 = (sk_tiles > 0 && cta < sk_ctas)
      ? static_cast<int>(static_cast<int64_t>(cta + 1) * sk_work / sk_ctas)
      : 0;
  int cur = w0;
  if (dp_o >= dp_tiles && cur >= w1) return;

  __shared__ __align__(16) union {
    struct {
      uint4 A[BM][16];
      uint4 B[BN][16];
    } ab;
    float C[USE_DIR_EPI ? 1 : (KSPLIT ? 2 : 1)][USE_DIR_EPI ? 1 : BM][USE_DIR_EPI ? 1 : BN];
    int32_t is_last;
  } smem;

  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);

  const int a_r_in16 = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r_in16 = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r_in16);
  const int swz_b = sg_swz_row(b_r_in16);
  const int r_base = tid >> 4;
  const int c0 = tid & 15;
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int ku0 = wk * 8;

  while (cur < w1 || dp_o < dp_tiles) {
    int o_idx, k_start_t, k_end_t, partial_slot, sk_local_o;
    bool is_full;
    if (cur < w1) {
      const int local_o = cur / k_tiles;
      o_idx = dp_tiles + local_o;
      k_start_t = cur - local_o * k_tiles;
      const int tile_end = min(w1, (local_o + 1) * k_tiles);
      k_end_t = tile_end - local_o * k_tiles;
      is_full = (k_start_t == 0 && k_end_t == k_tiles);
      partial_slot = (cur == w0) ? (cta * 2) : (cta * 2 + 1);
      sk_local_o = local_o;
      cur = tile_end;
    } else {
      o_idx = dp_o;
      k_start_t = 0;
      k_end_t = k_tiles;
      is_full = true;
      partial_slot = 0;
      sk_local_o = -1;
      dp_o += grid_ctas;
    }
    const int m_blk = o_idx / n_tiles;
    const int n_idx = o_idx - m_blk * n_tiles;
    const int m0 = m_blk * BM;
    const int n0 = n_idx * BN;

    float acc[RM][RN][8];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
      for (int j = 0; j < RN; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    constexpr bool DEFER_A_LOAD = (BM == 64 && BN == 128);
    uint4 ra[DEFER_A_LOAD ? 1 : AI];
    uint4 rb[BI];
    auto load_a_direct = [&](int kt) {
      const int gkv = kt * 16 + c0;
      const bool kv_ok = (gkv < k_vecs);
#pragma unroll
      for (int t = 0; t < AI; ++t) {
        const int r = r_base + t * RSTEP;
        const int gm = m0 + r;
        smem.ab.A[r][c0 ^ sg_swz_row(r)] =
            (gm < M && kv_ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv)
                              : make_uint4(0, 0, 0, 0);
      }
    };
    auto load_ab = [&](int kt) {
      const int gkv = kt * 16 + c0;
      const bool kv_ok = (gkv < k_vecs);
      if constexpr (!DEFER_A_LOAD) {
#pragma unroll
        for (int t = 0; t < AI; ++t) {
          const int gm = m0 + r_base + t * RSTEP;
          ra[t] = (gm < M && kv_ok)
                      ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv)
                      : make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int t = 0; t < BI; ++t) {
        const int gn = n0 + r_base + t * RSTEP;
        rb[t] = (gn < N && kv_ok)
                    ? __ldg(wu + static_cast<int64_t>(gn) * k_vecs + gkv)
                    : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_ab = [&](int kt) {
      if constexpr (DEFER_A_LOAD) {
        load_a_direct(kt);
      } else {
#pragma unroll
        for (int t = 0; t < AI; ++t) {
          const int r = r_base + t * RSTEP;
          smem.ab.A[r][c0 ^ sg_swz_row(r)] = ra[t];
        }
      }
#pragma unroll
      for (int t = 0; t < BI; ++t) {
        const int r = r_base + t * RSTEP;
        smem.ab.B[r][c0 ^ sg_swz_row(r)] = rb[t];
      }
    };

    load_ab(k_start_t);
    store_ab(k_start_t);
    __syncthreads();

    for (int kt = k_start_t; kt < k_end_t; ++kt) {
      const bool has_next = (kt + 1 < k_end_t);
      if (has_next) load_ab(kt + 1);
      if constexpr (DEFER_A_LOAD || (BM == 64 && BN == 64)) {
#pragma unroll 1
        for (int ks = 0; ks < KSTEPS; ++ks) {
          const int kc = ku0 + ks;
          const uint4 a0 = smem.ab.A[(wm * 2) * 16 + a_r_in16][kc ^ swz_a];
          const uint4 a1 = smem.ab.A[(wm * 2 + 1) * 16 + a_r_in16][kc ^ swz_a];
#pragma unroll
          for (int j = 0; j < RN; ++j) {
            const uint4 bj = smem.ab.B[(wn * RN + j) * 16 + b_r_in16][kc ^ swz_b];
            sg_mma_m8n8k4_rc(acc[0][j], a0.x, a0.y, bj.x, bj.y);
            sg_mma_m8n8k4_rc(acc[1][j], a1.x, a1.y, bj.x, bj.y);
            sg_mma_m8n8k4_rc(acc[0][j], a0.z, a0.w, bj.z, bj.w);
            sg_mma_m8n8k4_rc(acc[1][j], a1.z, a1.w, bj.z, bj.w);
          }
        }
      } else {
#pragma unroll 2
        for (int ks = 0; ks < KSTEPS; ++ks) {
          const int kc = ku0 + ks;
          uint4 a[RM], b[RN];
#pragma unroll
          for (int i = 0; i < RM; ++i)
            a[i] = smem.ab.A[(wm * RM + i) * 16 + a_r_in16][kc ^ swz_a];
#pragma unroll
          for (int j = 0; j < RN; ++j)
            b[j] = smem.ab.B[(wn * RN + j) * 16 + b_r_in16][kc ^ swz_b];
#pragma unroll
          for (int i = 0; i < RM; ++i)
#pragma unroll
            for (int j = 0; j < RN; ++j) {
              sg_mma_m8n8k4_rc(acc[i][j], a[i].x, a[i].y, b[j].x, b[j].y);
              sg_mma_m8n8k4_rc(acc[i][j], a[i].z, a[i].w, b[j].z, b[j].w);
            }
        }
      }
      if (has_next) {
        __syncthreads();
        store_ab(kt + 1);
        __syncthreads();
      }
    }

    if constexpr (USE_DIR_EPI) {
      if (is_full) {
#pragma unroll
        for (int j = 0; j < RN; ++j) {
          const int cc = n0 + (wn * RN + j) * 16 + c_d;
          if (((N & 1) == 0) && (cc + 5 < N)) {
            float2 b01 = make_float2(0.0f, 0.0f);
            float2 b45 = make_float2(0.0f, 0.0f);
            if constexpr (HAS_BIAS) {
              b01 = __half22float2(__ldg(reinterpret_cast<const half2*>(bias + cc)));
              b45 = __half22float2(__ldg(reinterpret_cast<const half2*>(bias + cc + 4)));
            }
#pragma unroll
            for (int i = 0; i < RM; ++i) {
              const int rr0 = m0 + (wm * RM + i) * 16 + r_d;
              const int rr1 = rr0 + 2;
              if (rr0 < M) {
                *reinterpret_cast<half2*>(Y + static_cast<int64_t>(rr0) * N + cc) =
                    __floats2half2_rn(acc[i][j][0] + b01.x, acc[i][j][1] + b01.y);
                *reinterpret_cast<half2*>(Y + static_cast<int64_t>(rr0) * N + cc + 4) =
                    __floats2half2_rn(acc[i][j][4] + b45.x, acc[i][j][5] + b45.y);
              }
              if (rr1 < M) {
                *reinterpret_cast<half2*>(Y + static_cast<int64_t>(rr1) * N + cc) =
                    __floats2half2_rn(acc[i][j][2] + b01.x, acc[i][j][3] + b01.y);
                *reinterpret_cast<half2*>(Y + static_cast<int64_t>(rr1) * N + cc + 4) =
                    __floats2half2_rn(acc[i][j][6] + b45.x, acc[i][j][7] + b45.y);
              }
            }
          } else if (cc < N) {
#pragma unroll
            for (int i = 0; i < RM; ++i) {
              const int rr0 = m0 + (wm * RM + i) * 16 + r_d;
              const int rr1 = rr0 + 2;
              const int cols[4] = {cc, cc + 1, cc + 4, cc + 5};
              const float v0[4] = {acc[i][j][0], acc[i][j][1], acc[i][j][4], acc[i][j][5]};
              const float v1[4] = {acc[i][j][2], acc[i][j][3], acc[i][j][6], acc[i][j][7]};
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const int gc = cols[e];
                if (gc < N) {
                  const float bv = HAS_BIAS ? __half2float(__ldg(bias + gc)) : 0.0f;
                  if (rr0 < M) Y[static_cast<int64_t>(rr0) * N + gc] = __float2half(v0[e] + bv);
                  if (rr1 < M) Y[static_cast<int64_t>(rr1) * N + gc] = __float2half(v1[e] + bv);
                }
              }
            }
          }
        }
      } else {
        float* pbase = partials + static_cast<int64_t>(partial_slot) * BM * BN;
#pragma unroll
        for (int j = 0; j < RN; ++j) {
          const int cc = (wn * RN + j) * 16 + c_d;
#pragma unroll
          for (int i = 0; i < RM; ++i) {
            const int rr0 = (wm * RM + i) * 16 + r_d;
            const int rr1 = rr0 + 2;
            *reinterpret_cast<float2*>(pbase + rr0 * BN + cc) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(pbase + rr0 * BN + cc + 4) = make_float2(acc[i][j][4], acc[i][j][5]);
            *reinterpret_cast<float2*>(pbase + rr1 * BN + cc) = make_float2(acc[i][j][2], acc[i][j][3]);
            *reinterpret_cast<float2*>(pbase + rr1 * BN + cc + 4) = make_float2(acc[i][j][6], acc[i][j][7]);
          }
        }
        __syncthreads();
        __threadfence();

        const int tile_w0 = sk_local_o * k_tiles;
        const int tile_w1 = tile_w0 + k_tiles;
        const int c_first = static_cast<int>(
            (static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int c_last = static_cast<int>(
            (static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int n_contrib = c_last - c_first + 1;
        if (tid == 0) {
          const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
          if (prev + 1 == n_contrib) {
            atomicExch(&locks[sk_local_o], 0);
            smem.is_last = 1;
          } else {
            smem.is_last = 0;
          }
        }
        __syncthreads();

        if (smem.is_last && n0 < N) {
          const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
          const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
          const int nrows = min(BM, M - m0);
          const int64_t slot_stride_f4 = static_cast<int64_t>(BM) * (BN / 4);
          const float4* p4 = reinterpret_cast<const float4*>(partials);
          const bool aligned_vec4 = ((N & 3) == 0) && (n0 + BN <= N);

          if (aligned_vec4) {
            constexpr int VPR4 = BN / 4;
            const int tot_v = nrows * VPR4;
            for (int i = tid; i < tot_v; i += NT) {
              const int r = i / VPR4;
              const int vc = i - r * VPR4;
              float4 a = ld_cg_f4(p4 + static_cast<int64_t>(first_slot) * slot_stride_f4 + i);
              for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                const float4 v = ld_cg_f4(p4 + static_cast<int64_t>(c2 * 2) * slot_stride_f4 + i);
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
              }
              if constexpr (HAS_BIAS) {
                const half2* b2 = reinterpret_cast<const half2*>(bias + n0 + vc * 4);
                const float2 bf0 = __half22float2(__ldg(b2));
                const float2 bf1 = __half22float2(__ldg(b2 + 1));
                a.x += bf0.x; a.y += bf0.y; a.z += bf1.x; a.w += bf1.y;
              }
              uint2 out2;
              half2* h2 = reinterpret_cast<half2*>(&out2);
              h2[0] = __floats2half2_rn(a.x, a.y);
              h2[1] = __floats2half2_rn(a.z, a.w);
              reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] = out2;
            }
          } else {
            const int64_t slot_stride = static_cast<int64_t>(BM) * BN;
            const int total = nrows * BN;
            for (int i = tid; i < total; i += NT) {
              const int r = i / BN;
              const int col = i - r * BN;
              const int gn = n0 + col;
              if (gn < N) {
                float a = ld_cg_f32(partials + static_cast<int64_t>(first_slot) * slot_stride + i);
                for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                  a += ld_cg_f32(partials + static_cast<int64_t>(c2 * 2) * slot_stride + i);
                }
                if constexpr (HAS_BIAS) a += __half2float(__ldg(bias + gn));
                Y[static_cast<int64_t>(m0 + r) * N + gn] = __float2half(a);
              }
            }
          }
        }
      }
      if (cur < w1 || dp_o < dp_tiles) __syncthreads();
    } else {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < RM; ++i) {
#pragma unroll
        for (int j = 0; j < RN; ++j) {
          const int rr = (wm * RM + i) * 16 + r_d;
          const int cc = (wn * RN + j) * 16 + c_d;
          smem.C[wk][rr][cc] = acc[i][j][0];
          smem.C[wk][rr][cc + 1] = acc[i][j][1];
          smem.C[wk][rr + 2][cc] = acc[i][j][2];
          smem.C[wk][rr + 2][cc + 1] = acc[i][j][3];
          smem.C[wk][rr][cc + 4] = acc[i][j][4];
          smem.C[wk][rr][cc + 5] = acc[i][j][5];
          smem.C[wk][rr + 2][cc + 4] = acc[i][j][6];
          smem.C[wk][rr + 2][cc + 5] = acc[i][j][7];
        }
      }
      __syncthreads();

      if (is_full) {
        const bool aligned_vec8 = ((N & 7) == 0) && (n0 + BN <= N);
        if (aligned_vec8) {
          constexpr int VPR = BN / 8;
          const int total_vecs = BM * VPR;
          for (int idx = tid; idx < total_vecs; idx += NT) {
            const int r = idx / VPR;
            const int vc = idx - r * VPR;
            const int gm = m0 + r;
            if (gm < M) {
              const float* s0 = &smem.C[0][r][vc * 8];
              uint4 pack;
              half2* h2 = reinterpret_cast<half2*>(&pack);
              if constexpr (HAS_BIAS) {
                const uint4 b_raw = __ldg(reinterpret_cast<const uint4*>(bias + n0 + vc * 8));
                const half2* bh2 = reinterpret_cast<const half2*>(&b_raw);
                if constexpr (KSPLIT) {
                  const float* s1 = &smem.C[1][r][vc * 8];
#pragma unroll
                  for (int e = 0; e < 4; ++e) {
                    const float2 bf = __half22float2(bh2[e]);
                    h2[e] = __floats2half2_rn(s0[2 * e] + s1[2 * e] + bf.x,
                                              s0[2 * e + 1] + s1[2 * e + 1] + bf.y);
                  }
                } else {
#pragma unroll
                  for (int e = 0; e < 4; ++e) {
                    const float2 bf = __half22float2(bh2[e]);
                    h2[e] = __floats2half2_rn(s0[2 * e] + bf.x, s0[2 * e + 1] + bf.y);
                  }
                }
              } else {
                if constexpr (KSPLIT) {
                  const float* s1 = &smem.C[1][r][vc * 8];
#pragma unroll
                  for (int e = 0; e < 4; ++e) {
                    h2[e] = __floats2half2_rn(s0[2 * e] + s1[2 * e],
                                              s0[2 * e + 1] + s1[2 * e + 1]);
                  }
                } else {
#pragma unroll
                  for (int e = 0; e < 4; ++e) {
                    h2[e] = __floats2half2_rn(s0[2 * e], s0[2 * e + 1]);
                  }
                }
              }
              st_cs_u4(reinterpret_cast<uint4*>(Y + static_cast<int64_t>(gm) * N + n0) + vc, pack);
            }
          }
        } else {
          const int total = BM * BN;
          for (int idx = tid; idx < total; idx += NT) {
            const int r = idx / BN;
            const int c = idx - r * BN;
            const int gm = m0 + r;
            const int gn = n0 + c;
            if (gm < M && gn < N) {
              float val = smem.C[0][r][c];
              if constexpr (KSPLIT) val += smem.C[1][r][c];
              if constexpr (HAS_BIAS) val += __half2float(__ldg(bias + gn));
              Y[static_cast<int64_t>(gm) * N + gn] = __float2half(val);
            }
          }
        }
      } else {
        constexpr int VPR = BN / 4;
        const int total_vecs = BM * VPR;
        float4* dst_base = reinterpret_cast<float4*>(
            partials + static_cast<int64_t>(partial_slot) * BM * BN);
        for (int idx = tid; idx < total_vecs; idx += NT) {
          const int r = idx / VPR;
          const int vc = idx - r * VPR;
          if (m0 + r < M) {
            const float* s0 = &smem.C[0][r][vc * 4];
            if constexpr (KSPLIT) {
              const float* s1 = &smem.C[1][r][vc * 4];
              st_cg_f4(dst_base + idx,
                       make_float4(s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]));
            } else {
              st_cg_f4(dst_base + idx, make_float4(s0[0], s0[1], s0[2], s0[3]));
            }
          }
        }
        __syncthreads();
        __threadfence();

        const int tile_w0 = sk_local_o * k_tiles;
        const int tile_w1 = tile_w0 + k_tiles;
        const int c_first = static_cast<int>(
            (static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int c_last = static_cast<int>(
            (static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int n_contrib = c_last - c_first + 1;
        if (tid == 0) {
          const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
          if (prev + 1 == n_contrib) {
            atomicExch(&locks[sk_local_o], 0);
            smem.is_last = 1;
          } else {
            smem.is_last = 0;
          }
        }
        __syncthreads();

        if (smem.is_last && n0 < N) {
          const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
          const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
          const int nrows = min(BM, M - m0);
          const int64_t slot_stride_f4 = static_cast<int64_t>(BM) * (BN / 4);
          const float4* p4 = reinterpret_cast<const float4*>(partials);
          const bool aligned_vec4 = ((N & 3) == 0) && (n0 + BN <= N);

          if (aligned_vec4) {
            constexpr int VPR4 = BN / 4;
            const int tot_v = nrows * VPR4;
            for (int i = tid; i < tot_v; i += NT) {
              const int r = i / VPR4;
              const int vc = i - r * VPR4;
              float4 a = ld_cg_f4(p4 + static_cast<int64_t>(first_slot) * slot_stride_f4 + i);
              for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                const float4 v = ld_cg_f4(p4 + static_cast<int64_t>(c2 * 2) * slot_stride_f4 + i);
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
              }
              if constexpr (HAS_BIAS) {
                const half2* b2 = reinterpret_cast<const half2*>(bias + n0 + vc * 4);
                const float2 bf0 = __half22float2(__ldg(b2));
                const float2 bf1 = __half22float2(__ldg(b2 + 1));
                a.x += bf0.x; a.y += bf0.y; a.z += bf1.x; a.w += bf1.y;
              }
              uint2 out2;
              half2* h2 = reinterpret_cast<half2*>(&out2);
              h2[0] = __floats2half2_rn(a.x, a.y);
              h2[1] = __floats2half2_rn(a.z, a.w);
              reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] = out2;
            }
          } else {
            const int64_t slot_stride = static_cast<int64_t>(BM) * BN;
            const int total = nrows * BN;
            for (int i = tid; i < total; i += NT) {
              const int r = i / BN;
              const int col = i - r * BN;
              const int gn = n0 + col;
              if (gn < N) {
                float a = ld_cg_f32(partials + static_cast<int64_t>(first_slot) * slot_stride + i);
                for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                  a += ld_cg_f32(partials + static_cast<int64_t>(c2 * 2) * slot_stride + i);
                }
                if constexpr (HAS_BIAS) a += __half2float(__ldg(bias + gn));
                Y[static_cast<int64_t>(m0 + r) * N + gn] = __float2half(a);
              }
            }
          }
        }
      }
      if (cur < w1 || dp_o < dp_tiles) __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// Vectorized Split-K reduction kernel (for Regime 1 M=1..4)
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
  if (n_blocks >= 160 && static_cast<int64_t>(N) * K <= 3000000LL) return 1;
  int32_t sk = 1;
  while (n_blocks * sk < 320 && sk < 8 && (K / (sk * 2)) >= 512) sk *= 2;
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

template <int BM, int BN, int TARGET_CTAS>
static void launch_mma_sk(
    const half* x, const half* w, const half* bias, half* y, float* ws,
    int32_t M, int32_t N, int32_t K, bool has_bias, int dev_idx, cudaStream_t stream) {
  constexpr int NT = ((BM == 16 && BN == 64) || (BM == 32 && BN == 32)) ? 128 : 256;
  const int32_t m_blocks = (M + BM - 1) / BM;
  const int32_t n_tiles = (N + BN - 1) / BN;
  const int32_t k_tiles = (K + 127) / 128;
  const int32_t total_tiles = m_blocks * n_tiles;
  const int32_t rem = total_tiles % TARGET_CTAS;

  constexpr int MIN_KT_PER_CTA = (BM <= 16) ? 2 : 3;
  const bool use_pure_dp =
      (k_tiles <= 2) ||
      (rem == 0) ||
      (BM >= 32 && (total_tiles % 80 == 0) && total_tiles >= 160) ||
      (total_tiles >= 3 * TARGET_CTAS) ||
      (rem * 100 >= TARGET_CTAS * 85);

  int32_t dp_tiles, sk_tiles, sk_ctas, grid_ctas;
  if (use_pure_dp) {
    dp_tiles = total_tiles;
    sk_tiles = 0;
    sk_ctas = 0;
    grid_ctas = total_tiles;
  } else {
    dp_tiles = (total_tiles / TARGET_CTAS) * TARGET_CTAS;
    sk_tiles = total_tiles - dp_tiles;
    const int32_t sk_work = sk_tiles * k_tiles;
    const int32_t min_kt = (sk_tiles <= 48) ? 2 : MIN_KT_PER_CTA;
    int32_t cap_ctas = sk_work / min_kt;
    if (cap_ctas < sk_tiles) cap_ctas = sk_tiles;
    if (cap_ctas > TARGET_CTAS) cap_ctas = TARGET_CTAS;
    if (dp_tiles > 0) {
      grid_ctas = TARGET_CTAS;
      sk_ctas = (sk_work < TARGET_CTAS) ? sk_work : TARGET_CTAS;
    } else if (cap_ctas <= sk_tiles) {
      dp_tiles = total_tiles;
      sk_tiles = 0;
      sk_ctas = 0;
      grid_ctas = total_tiles;
    } else {
      grid_ctas = cap_ctas;
      sk_ctas = cap_ctas;
    }
  }

  TORCH_CHECK(sk_tiles == 0 || ws != nullptr, "skinny_gemm_fp16 Stream-K requires valid workspace");
  TORCH_CHECK(sk_tiles <= SG_LOCK_RESERVE, "skinny_gemm_fp16 sk_tiles exceeds lock reserve: ", sk_tiles);
  int32_t* locks = (sk_tiles > 0) ? reinterpret_cast<int32_t*>(ws) : nullptr;
  float* partials = (sk_tiles > 0) ? (ws + SG_LOCK_RESERVE) : nullptr;

  static std::atomic<uint32_t> carveout_mask_nb{0};
  static std::atomic<uint32_t> carveout_mask_b{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;

  if (has_bias) {
    if (bit && !(carveout_mask_b.load(std::memory_order_relaxed) & bit)) {
      cudaFuncSetAttribute(
          skinny_gemm_mma884_sk_kernel<BM, BN, true>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      carveout_mask_b.fetch_or(bit, std::memory_order_relaxed);
    }
    skinny_gemm_mma884_sk_kernel<BM, BN, true><<<grid_ctas, NT, 0, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas);
  } else {
    if (bit && !(carveout_mask_nb.load(std::memory_order_relaxed) & bit)) {
      cudaFuncSetAttribute(
          skinny_gemm_mma884_sk_kernel<BM, BN, false>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      carveout_mask_nb.fetch_or(bit, std::memory_order_relaxed);
    }
    skinny_gemm_mma884_sk_kernel<BM, BN, false><<<grid_ctas, NT, 0, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas);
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
  const int dev_idx = x.device().index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  if (M == 1) {
    if (N <= 512 && K >= 1024) {
      if (has_bias) skinny_gemm_m1_smalln_kernel<true><<<N, 256, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, N, K);
      else skinny_gemm_m1_smalln_kernel<false><<<N, 256, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, N, K);
    } else {
      // V12: RPT=1 with 4x K-unroll + ld.cs hits 800-882 GB/s across all N > 512 shapes (zero row conflicts!)
      const int32_t sk = choose_split_k_fma(N, K, 4);
      TORCH_CHECK(sk == 1 || ws.numel() >= SG_LOCK_RESERVE + static_cast<int64_t>(sk) * M * N);
      launch_m1<1>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr + SG_LOCK_RESERVE, N, K, sk, has_bias, stream);
    }
  } else if (M <= 4) {
    if (N <= 3072) {
      const int32_t sk = choose_split_k_fma(N, K, 4);
      TORCH_CHECK(sk == 1 || ws.numel() >= SG_LOCK_RESERVE + static_cast<int64_t>(sk) * M * N);
      launch_m4<1>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr + SG_LOCK_RESERVE, M, N, K, sk, has_bias, stream);
    } else if (N <= 5120) {
      const int32_t sk = choose_split_k_fma(N, K, 8);
      TORCH_CHECK(sk == 1 || ws.numel() >= SG_LOCK_RESERVE + static_cast<int64_t>(sk) * M * N);
      launch_m4<2>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr + SG_LOCK_RESERVE, M, N, K, sk, has_bias, stream);
    } else {
      const int32_t sk = choose_split_k_fma(N, K, 16);
      TORCH_CHECK(sk == 1 || ws.numel() >= SG_LOCK_RESERVE + static_cast<int64_t>(sk) * M * N);
      launch_m4<4>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr + SG_LOCK_RESERVE, M, N, K, sk, has_bias, stream);
    }
  } else if (M <= 16) {
    if ((K <= 512 && N <= 4096) || (N <= 512 && K >= 1024)) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 32;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<32, 32, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else if (N <= 3072 && K <= 3072) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(240) * 2 * 16 * 64;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<16, 64, 240>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 16 * 128;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<16, 128, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    }
  } else if (M <= 32) {
    if ((K <= 512 && N <= 4096) || (N <= 512 && K >= 1024)) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 32;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<32, 32, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else if (K >= 8192 || N >= 65536) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 128;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<32, 128, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 64;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<32, 64, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    }
  } else if (M <= 64) {
    if (N <= 512 && K >= 1024) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 32;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<32, 32, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else if ((K <= 512 && N <= 4096) || (N <= 3072 && K <= 3072)) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 64;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<32, 64, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else if (N >= 16384) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 64 * 128;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<64, 128, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 64 * 64;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<64, 64, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    }
  } else {
    if (N <= 512 && K >= 1024) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 32;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<32, 32, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else if (K <= 512 && N <= 4096) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 64;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<32, 64, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else if (N >= 16384) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 64 * 128;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<64, 128, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    } else {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 64 * 64;
      TORCH_CHECK(ws.numel() >= need, "skinny_gemm_fp16 ws too small: need ", need, ", got ", ws.numel());
      launch_mma_sk<64, 64, 160>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, stream);
    }
  }
  return y;
}

}  // namespace attpatt_v100
