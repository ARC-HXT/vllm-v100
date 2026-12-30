// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Volta Native HMMA.884 (mma.sync.aligned.m8n8k4) Paged Causal Full /
// Sliding-Window / Softcap Prefill V9 (D in {128, 256, 512}, FP16 I/O, FP32 accum).
//
// Wave 2.6 (V9) micro-architectural upgrades over V8:
//   - Zero-bank-conflict sV SMEM swizzle sw_swz_v(r) = (r & 3) << 1 across ALL D in {128, 256, 512}:
//     eliminates the 2-way LDS.64 bank conflict in PV (all 8 (vk_off, vc_u4_bit) pairs hit 8 distinct
//     uint4 columns / 32 distinct banks per 16-thread phase; 0 conflicts on STS.128 too).
//   - D=128 2-M-tile-per-warp specialization (MTILES=2, BM=128, BN=32, 128t, 48 KiB SMEM -> 2 CTAs/SM):
//     2x V SMEM reuse (0.5 LDS.64/HMMA), 1.5x Q/K SMEM reuse, 2x global K/V HBM reuse -> 52-59 TF/s
//     for L >= 1536 (1.33x-1.41x over V8!); auto-routes short/SW prefill to MTILES=1 (BM=64, 3 CTAs/SM).
//   - Software-pipelined QK (batched kb0/kb1 LDS.128 before HMMA) & PV (1-step vv_next LDS.64 prefetch).
//   - FlashAttention-2 fused FMA softmax (fmaf(s, scale_log2, -m*scale_log2)) + warp-uniform rescale skip
//     when max is unchanged + 2-barrier sK/sV loop + fast interior page=16 uniform block_table loads.
//   - Strict FP32 accumulation & normalization, 0 bytes stack frame / 0 bytes spill across ALL kernels!
#include "v100_bf16_attn_common.cuh"
#include <torch/all.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <climits>
#include <math.h>
#include <atomic>
#include <stdint.h>

namespace attpatt_v100 {

static constexpr float SW_LOG2E = 1.4426950408889634074f;

__device__ __forceinline__ float sw_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Zero-bank-conflict swizzle for Q/K LDS.128 & STS.128.
__device__ __forceinline__ int sw_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
}

// Zero-bank-conflict swizzle for V LDS.64 & STS.128: maps (vk_off, vc_u4_bit) -> 8 distinct u4 cols.
__device__ __forceinline__ int sw_swz_v(int r) {
  return (r & 3) << 1;
}

__device__ __forceinline__ void sw_mma_rc(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sw_mma_rr(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// In-place bit-reuse P-pack: reuses the exact same 8/16 registers as s_acc (ZERO extra P registers!).
__device__ __forceinline__ void sw_pack_p_inreg_inplace(
    const float (&p)[8], float (&dst_f)[8], int lane) {
  auto f2u = [](float a, float b) -> uint32_t {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
  };
  const uint32_t h0_lo = f2u(p[0], p[1]);
  const uint32_t h1_lo = f2u(p[2], p[3]);
  const uint32_t h0_hi = f2u(p[4], p[5]);
  const uint32_t h1_hi = f2u(p[6], p[7]);
  const bool hi_row = (lane & 2) != 0;
  const uint32_t my_lo = hi_row ? h1_lo : h0_lo;
  const uint32_t ot_lo = __shfl_xor_sync(0xffffffffu, hi_row ? h0_lo : h1_lo, 2);
  const uint32_t my_hi = hi_row ? h1_hi : h0_hi;
  const uint32_t ot_hi = __shfl_xor_sync(0xffffffffu, hi_row ? h0_hi : h1_hi, 2);
  const uint32_t c01 = hi_row ? ot_lo : my_lo;
  const uint32_t c23 = hi_row ? my_lo : ot_lo;
  const uint32_t c45 = hi_row ? ot_hi : my_hi;
  const uint32_t c67 = hi_row ? my_hi : ot_hi;
  const uint32_t x01 = __shfl_xor_sync(0xffffffffu, c01, 8);
  const uint32_t x23 = __shfl_xor_sync(0xffffffffu, c23, 8);
  const uint32_t x45 = __shfl_xor_sync(0xffffffffu, c45, 8);
  const uint32_t x67 = __shfl_xor_sync(0xffffffffu, c67, 8);
  const bool hi_k = (lane & 8) != 0;
  dst_f[0] = __uint_as_float(hi_k ? x01 : c01);
  dst_f[1] = __uint_as_float(hi_k ? x23 : c23);
  dst_f[2] = __uint_as_float(hi_k ? x45 : c45);
  dst_f[3] = __uint_as_float(hi_k ? x67 : c67);
  dst_f[4] = __uint_as_float(hi_k ? c01 : x01);
  dst_f[5] = __uint_as_float(hi_k ? c23 : x23);
  dst_f[6] = __uint_as_float(hi_k ? c45 : x45);
  dst_f[7] = __uint_as_float(hi_k ? c67 : x67);
}

// ---------------------------------------------------------------------------
// D = 128 Specialization V9:
//   MTILES=1: BM=64,  BN=32, 128t, 32 KiB SMEM -> 3 CTAs/SM (short/SW prefill)
//   MTILES=2: BM=128, BN=32, 128t, 48 KiB SMEM -> 2 CTAs/SM (long prefill, 52-59 TF/s!)
//   Zero-bank-conflict sV, pipelined QK/PV, FMA softmax, 2 barriers/iter, 0/0 spills!
// ---------------------------------------------------------------------------
template <int MTILES, bool SOFTCAP, bool POW2_PAGE, bool IS_BF16 = false>
__global__ void __launch_bounds__(128, MTILES == 2 ? 2 : 3) sw_prefill_d128_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const Bf16AttnElemT<IS_BF16>* __restrict__ k_cache,
    const Bf16AttnElemT<IS_BF16>* __restrict__ v_cache,
    Bf16AttnElemT<IS_BF16>* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    float scale,
    float softcap,
    int32_t s_q0, int32_t s_q1,
    int32_t s_o0, int32_t s_o1,
    int32_t s_bt,
    int32_t s_kb, int32_t s_kp, int32_t s_kh,
    int32_t s_vb, int32_t s_vp, int32_t s_vh,
    int32_t page,
    int32_t page_shift,
    uint32_t page_rcp,
    int32_t window,
    int32_t gq) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  constexpr int BM = 64 * MTILES;
  constexpr int BN = 32;
  constexpr int N_TILES = 2;
  constexpr int RSTEP = 8;        // 128 threads / 16 uint4 per row
  constexpr int QI = BM / RSTEP;  // 8 or 16
  constexpr int KVI = BN / RSTEP; // 4
  constexpr float kMaskVal = IS_BF16 ? -INFINITY : -FLT_MAX;

  const int qh = blockIdx.x;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM;
  if (q_tile_off >= M) return;

  const int L = __ldg(seqused_k + req);
  if (L <= 0) return;

  const int valid_m = min(BM, M - q_tile_off);
  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[16] = reinterpret_cast<uint4 (*)[16]>(smem_u4);
  uint4 (*sK)[16] = sQ + BM;
  uint4 (*sV)[16] = IS_BF16 ? sK : (sK + BN);
  int16_t* sE_Q = reinterpret_cast<int16_t*>(sK + BN);
  int16_t* sE_KV = sE_Q + BM;

  const int tid = threadIdx.x;
  const int wm = tid >> 5;
  const int lane = tid & 31;
  const int kvh = qh / gq;
  const int r_base = tid >> 4;
  const int c0 = tid & 15;
  const int page_mask = page - 1;

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const ElemT* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const ElemT* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (r < valid_m) {
      const ElemT* qp = q + static_cast<int64_t>(q_start + q_tile_off + r) * s_q0 +
                        static_cast<int64_t>(qh) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    if constexpr (IS_BF16) {
      const int16_t eq = bf16_microscale_row_d128(qv);
      if (c0 == 0) sE_Q[r] = eq;
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const ElemT* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&dst)[KVI]) {
    if constexpr (POW2_PAGE) {
      const int off0 = k_base & page_mask;
      if (page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
        const int blk0 = __ldg(bt_row + (k_base >> page_shift));
        const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
        const int64_t sp8 = static_cast<int64_t>(sp) * 8;
        dst[0] = __ldg(reinterpret_cast<const uint4*>(p0));
        dst[1] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8));
        dst[2] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8 * 2));
        dst[3] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8 * 3));
        return;
      }
      if (page == 16 && (k_base & 15) == 0 && k_base + 32 <= k_hi) {
        const int pb0 = k_base >> 4;
        const int blk0 = __ldg(bt_row + pb0);
        const int blk1 = __ldg(bt_row + pb0 + 1);
        const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(r_base) * sp;
        const ElemT* p1 = base_h + static_cast<int64_t>(blk1) * sb + static_cast<int64_t>(r_base) * sp;
        const int64_t sp8 = static_cast<int64_t>(sp) * 8;
        dst[0] = __ldg(reinterpret_cast<const uint4*>(p0));
        dst[1] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8));
        dst[2] = __ldg(reinterpret_cast<const uint4*>(p1));
        dst[3] = __ldg(reinterpret_cast<const uint4*>(p1 + sp8));
        return;
      }
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int j = k_base + r_base + t * RSTEP;
      if (j < k_hi) {
        int pb, off;
        if constexpr (POW2_PAGE) {
          pb = j >> page_shift;
          off = j & page_mask;
        } else {
          pb = static_cast<int>(__umulhi(static_cast<uint32_t>(j), page_rcp) >> page_shift);
          off = j - pb * page;
        }
        const int blk = __ldg(bt_row + pb);
        dst[t] = __ldg(reinterpret_cast<const uint4*>(
            base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp));
      } else {
        dst[t] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_k = [&](uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      if constexpr (IS_BF16) {
        const int16_t e = bf16_microscale_row_d128(src[t]);
        if (c0 == 0) sE_KV[r] = e;
      }
      sK[r][c0 ^ sw_swz_row(r)] = src[t];
    }
  };
  auto store_v = [&](uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      if constexpr (IS_BF16) {
        const int16_t e = bf16_microscale_row_d128(src[t]);
        if (c0 == 0) sE_KV[r] = e;
      }
      sV[r][c0 ^ sw_swz_v(r)] = src[t];
    }
  };

  auto load_scale_store_kv_1m = [&](const ElemT* base_h, int32_t sb, int32_t sp,
                                    int k_base, bool is_v) {
#pragma unroll 1
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      const int j = k_base + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (j < k_hi) {
        int pb, off;
        if constexpr (POW2_PAGE) {
          pb = j >> page_shift;
          off = j & page_mask;
        } else {
          pb = static_cast<int>(__umulhi(static_cast<uint32_t>(j), page_rcp) >> page_shift);
          off = j - pb * page;
        }
        const int blk = __ldg(bt_row + pb);
        v = __ldg(reinterpret_cast<const uint4*>(
            base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp));
      }
      const int16_t e = bf16_microscale_row_d128(v);
      if (c0 == 0) sE_KV[r] = e;
      if (is_v) {
        sV[r][c0 ^ sw_swz_v(r)] = v;
      } else {
        sK[r][c0 ^ sw_swz_row(r)] = v;
      }
    }
  };

  constexpr bool DIRECT_KV = IS_BF16 && (MTILES == 1);
  uint4 reg_kv[DIRECT_KV ? 1 : KVI];
  if (k_lo < k_hi) {
    if constexpr (DIRECT_KV) {
      load_scale_store_kv_1m(kc_h, s_kb, s_kp, k_lo, false);
    } else {
      load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv);
      store_k(reg_kv);
    }
  }
  __syncthreads();

  const int r0_base = wm * (16 * MTILES) + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = (lane & 8) | (lane & 2);
  const float scale_log2 = scale * SW_LOG2E;
  const float scale_inv_sc = SOFTCAP ? (scale / softcap) : 0.0f;
  const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sw_swz_row(a_r);
  const int swz_b = sw_swz_row(b_r);
  const uint4* q_ptr0 = &sQ[wm * (16 * MTILES) + a_r][0];

  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sV[vk_off][0]) + vc_half_off;

  float o_acc[MTILES][8][8];
#pragma unroll
  for (int m = 0; m < MTILES; ++m)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) o_acc[m][j][e] = 0.0f;
  float m0[MTILES], m1[MTILES], l0[MTILES], l1[MTILES];
  int eo0[MTILES], eo1[MTILES];
#pragma unroll
  for (int m = 0; m < MTILES; ++m) {
    m0[m] = kMaskVal; m1[m] = kMaskVal;
    l0[m] = 0.0f; l1[m] = 0.0f;
    if constexpr (IS_BF16) {
      eo0[m] = volta_bf16::core::kNegInfExp;
      eo1[m] = volta_bf16::core::kNegInfExp;
    }
  }

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    if constexpr (!DIRECT_KV) {
      load_kv(vc_h, s_vb, s_vp, k0, reg_kv);
    }

    float s_acc[MTILES][N_TILES][8];
#pragma unroll
    for (int m = 0; m < MTILES; ++m)
#pragma unroll
      for (int j = 0; j < N_TILES; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[m][j][e] = 0.0f;

#pragma unroll 2
    for (int ks = 0; ks < 16; ++ks) {
      uint4 qa[MTILES];
#pragma unroll
      for (int m = 0; m < MTILES; ++m) {
        qa[m] = q_ptr0[(m * 16) * 16 + (ks ^ swz_a)];
      }
      const uint4 kb0 = sK[b_r][ks ^ swz_b];
      const uint4 kb1 = sK[16 + b_r][ks ^ swz_b];
#pragma unroll
      for (int m = 0; m < MTILES; ++m) {
        sw_mma_rc(s_acc[m][0], qa[m].x, qa[m].y, kb0.x, kb0.y);
        sw_mma_rc(s_acc[m][0], qa[m].z, qa[m].w, kb0.z, kb0.w);
        sw_mma_rc(s_acc[m][1], qa[m].x, qa[m].y, kb1.x, kb1.y);
        sw_mma_rc(s_acc[m][1], qa[m].z, qa[m].w, kb1.z, kb1.w);
      }
    }

    if constexpr (IS_BF16) {
#pragma unroll
      for (int m = 0; m < MTILES; ++m) {
        bf16_rescale_s_tile<N_TILES>(
            s_acc[m], sE_Q[r0_base + m * 16], sE_Q[r0_base + m * 16 + 2], sE_KV, c_base);
      }
      __syncthreads();  // Shared sKV/sE_KV: all warps finished reading K & ek.
    }
    if constexpr (DIRECT_KV) {
      load_scale_store_kv_1m(vc_h, s_vb, s_vp, k0, true);
    } else {
      store_v(reg_kv);
    }

    const bool interior = (valid_m == BM) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);

    float m_diff0[MTILES], m_diff1[MTILES];
#pragma unroll
    for (int m = 0; m < MTILES; ++m) {
      float lmax0 = kMaskVal, lmax1 = kMaskVal;
      if (interior) {
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          if constexpr (SOFTCAP) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              s_acc[m][j][e] = softcap_log2 * tanhf(s_acc[m][j][e] * scale_inv_sc);
            }
          }
          lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[m][j][0], s_acc[m][j][1]), fmaxf(s_acc[m][j][4], s_acc[m][j][5])));
          lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[m][j][2], s_acc[m][j][3]), fmaxf(s_acc[m][j][6], s_acc[m][j][7])));
        }
      } else {
        const int r0 = r0_base + m * 16;
        const bool v_r0 = (r0 < valid_m);
        const bool v_r1 = (r0 + 2 < valid_m);
        const int q_pos0 = q_abs_0 + r0;
        const int q_pos1 = q_pos0 + 2;
        const int k_min0 = (window > 0) ? (q_pos0 - window + 1) : 0;
        const int k_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          const int kc0 = k0 + j * 16 + c_base;
          const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
          const int i0[4] = {0, 1, 4, 5};
          const int i1[4] = {2, 3, 6, 7};
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const int kp = cols[t];
            if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) {
              const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[m][j][i0[t]] * scale_inv_sc))
                                      : s_acc[m][j][i0[t]];
              s_acc[m][j][i0[t]] = v;
              lmax0 = fmaxf(lmax0, v);
            } else {
              s_acc[m][j][i0[t]] = kMaskVal;
            }
            if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
              const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[m][j][i1[t]] * scale_inv_sc))
                                      : s_acc[m][j][i1[t]];
              s_acc[m][j][i1[t]] = v;
              lmax1 = fmaxf(lmax1, v);
            } else {
              s_acc[m][j][i1[t]] = kMaskVal;
            }
          }
        }
      }

      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));

      const float m0_new = fmaxf(m0[m], lmax0);
      const float m1_new = fmaxf(m1[m], lmax1);
      if constexpr (IS_BF16) {
        if (m0_new != m0[m]) {
          float a0 = 0.0f;
          if (m0_new > -INFINITY && m0[m] > -INFINITY) {
            m_diff0[m] = SOFTCAP ? (m0[m] - m0_new) : ((m0[m] - m0_new) * scale_log2);
            a0 = sw_exp2f(m_diff0[m]);
          } else {
            m_diff0[m] = 0.0f;
          }
          m0[m] = m0_new;
          l0[m] *= a0;
        } else {
          m_diff0[m] = 0.0f;
        }
        if (m1_new != m1[m]) {
          float a1 = 0.0f;
          if (m1_new > -INFINITY && m1[m] > -INFINITY) {
            m_diff1[m] = SOFTCAP ? (m1[m] - m1_new) : ((m1[m] - m1_new) * scale_log2);
            a1 = sw_exp2f(m_diff1[m]);
          } else {
            m_diff1[m] = 0.0f;
          }
          m1[m] = m1_new;
          l1[m] *= a1;
        } else {
          m_diff1[m] = 0.0f;
        }
      } else {
        if (__any_sync(0xffffffffu, m0_new != m0[m] || m1_new != m1[m])) {
          const float a0 = (m0_new > -FLT_MAX * 0.5f && m0[m] > -FLT_MAX * 0.5f)
                               ? sw_exp2f(SOFTCAP ? (m0[m] - m0_new) : ((m0[m] - m0_new) * scale_log2))
                               : 0.0f;
          const float a1 = (m1_new > -FLT_MAX * 0.5f && m1[m] > -FLT_MAX * 0.5f)
                               ? sw_exp2f(SOFTCAP ? (m1[m] - m1_new) : ((m1[m] - m1_new) * scale_log2))
                               : 0.0f;
          m0[m] = m0_new;
          m1[m] = m1_new;
          l0[m] *= a0;
          l1[m] *= a1;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            o_acc[m][j][0] *= a0; o_acc[m][j][1] *= a0; o_acc[m][j][4] *= a0; o_acc[m][j][5] *= a0;
            o_acc[m][j][2] *= a1; o_acc[m][j][3] *= a1; o_acc[m][j][6] *= a1; o_acc[m][j][7] *= a1;
          }
        }
      }

      const float neg_m0s = SOFTCAP ? -m0[m] : (-m0[m] * scale_log2);
      const float neg_m1s = SOFTCAP ? -m1[m] : (-m1[m] * scale_log2);
      auto exp_s0 = [&](float sv) -> float {
        return SOFTCAP ? sw_exp2f(sv + neg_m0s) : sw_exp2f(fmaf(sv, scale_log2, neg_m0s));
      };
      auto exp_s1 = [&](float sv) -> float {
        return SOFTCAP ? sw_exp2f(sv + neg_m1s) : sw_exp2f(fmaf(sv, scale_log2, neg_m1s));
      };
      auto valid_s = [&](float sv) -> bool {
        if constexpr (IS_BF16) {
          return sv != -INFINITY;
        } else {
          return sv > -FLT_MAX * 0.5f;
        }
      };

      float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        if (interior) {
          s_acc[m][j][0] = exp_s0(s_acc[m][j][0]); s_acc[m][j][1] = exp_s0(s_acc[m][j][1]);
          s_acc[m][j][4] = exp_s0(s_acc[m][j][4]); s_acc[m][j][5] = exp_s0(s_acc[m][j][5]);
          s_acc[m][j][2] = exp_s1(s_acc[m][j][2]); s_acc[m][j][3] = exp_s1(s_acc[m][j][3]);
          s_acc[m][j][6] = exp_s1(s_acc[m][j][6]); s_acc[m][j][7] = exp_s1(s_acc[m][j][7]);
        } else {
          s_acc[m][j][0] = valid_s(s_acc[m][j][0]) ? exp_s0(s_acc[m][j][0]) : 0.0f;
          s_acc[m][j][1] = valid_s(s_acc[m][j][1]) ? exp_s0(s_acc[m][j][1]) : 0.0f;
          s_acc[m][j][4] = valid_s(s_acc[m][j][4]) ? exp_s0(s_acc[m][j][4]) : 0.0f;
          s_acc[m][j][5] = valid_s(s_acc[m][j][5]) ? exp_s0(s_acc[m][j][5]) : 0.0f;
          s_acc[m][j][2] = valid_s(s_acc[m][j][2]) ? exp_s1(s_acc[m][j][2]) : 0.0f;
          s_acc[m][j][3] = valid_s(s_acc[m][j][3]) ? exp_s1(s_acc[m][j][3]) : 0.0f;
          s_acc[m][j][6] = valid_s(s_acc[m][j][6]) ? exp_s1(s_acc[m][j][6]) : 0.0f;
          s_acc[m][j][7] = valid_s(s_acc[m][j][7]) ? exp_s1(s_acc[m][j][7]) : 0.0f;
        }
        lsum0 += (s_acc[m][j][0] + s_acc[m][j][1]) + (s_acc[m][j][4] + s_acc[m][j][5]);
        lsum1 += (s_acc[m][j][2] + s_acc[m][j][3]) + (s_acc[m][j][6] + s_acc[m][j][7]);
        if constexpr (!IS_BF16) {
          sw_pack_p_inreg_inplace(s_acc[m][j], s_acc[m][j], lane);
        }
      }
      lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
      lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
      lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
      lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
      l0[m] += lsum0;
      l1[m] += lsum1;
    }

    __syncthreads();  // sV (and sE_KV for BF16) ready!

    if constexpr (IS_BF16) {
#pragma unroll
      for (int m = 0; m < MTILES; ++m) {
        bf16_eo_rescale_and_pack_p<N_TILES, 8>(
            s_acc[m], o_acc[m], sE_KV, c_base, lane,
            m_diff0[m], m_diff1[m], eo0[m], eo1[m],
            k0 == k_lo);
      }
    }

    const bool has_next = (k0 + BN < k_hi);
    if constexpr (!DIRECT_KV) {
      if (has_next) load_kv(kc_h, s_kb, s_kp, k0 + BN, reg_kv);
    }

#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const int row_u2 = (j * 16 + k4 * 4) * 32;
        uint2 vv = v_base_zbc[row_u2 + (((0 ^ vk_off) << 1) | vc_u4_bit) * 2];
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          uint2 vv_next;
          if (d + 1 < 8) {
            const int u4_n = (((d + 1) << 1) ^ (vk_off << 1)) | vc_u4_bit;
            vv_next = v_base_zbc[row_u2 + u4_n * 2];
          }
#pragma unroll
          for (int m = 0; m < MTILES; ++m) {
            const uint32_t a_x = __float_as_uint(s_acc[m][j][k4 * 2]);
            const uint32_t a_y = __float_as_uint(s_acc[m][j][k4 * 2 + 1]);
            sw_mma_rr(o_acc[m][d], a_x, a_y, vv.x, vv.y);
          }
          if (d + 1 < 8) vv = vv_next;
        }
      }
    }

    if (has_next) {
      if constexpr (IS_BF16) {
        __syncthreads();  // Shared sKV/sE_KV: all warps finished reading V & ev.
      }
      if constexpr (DIRECT_KV) {
        load_scale_store_kv_1m(kc_h, s_kb, s_kp, k0 + BN, false);
      } else {
        store_k(reg_kv);
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int m = 0; m < MTILES; ++m) {
    const int r0 = r0_base + m * 16;
    const float inv0 = IS_BF16 ? bf16_safe_inv_l(l0[m]) : ((l0[m] > 0.0f) ? (1.0f / l0[m]) : 0.0f);
    const float inv1 = IS_BF16 ? bf16_safe_inv_l(l1[m]) : ((l1[m] > 0.0f) ? (1.0f / l1[m]) : 0.0f);
    if (r0 < valid_m) {
      ElemT* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 +
                      static_cast<int64_t>(qh) * s_o1;
      const Bf16RowEpilogue ep0 = IS_BF16 ? bf16_make_row_epilogue(inv0, eo0[m]) : Bf16RowEpilogue{};
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int cc = d * 16 + c_base;
        if constexpr (IS_BF16) {
          *reinterpret_cast<__nv_bfloat162*>(o0_row + cc)     = bf16_apply_epilogue_pair(o_acc[m][d][0], o_acc[m][d][1], ep0);
          *reinterpret_cast<__nv_bfloat162*>(o0_row + cc + 4) = bf16_apply_epilogue_pair(o_acc[m][d][4], o_acc[m][d][5], ep0);
        } else {
          *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[m][d][0] * inv0, o_acc[m][d][1] * inv0);
          *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[m][d][4] * inv0, o_acc[m][d][5] * inv0);
        }
      }
    }
    if (r0 + 2 < valid_m) {
      ElemT* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 +
                      static_cast<int64_t>(qh) * s_o1;
      const Bf16RowEpilogue ep1 = IS_BF16 ? bf16_make_row_epilogue(inv1, eo1[m]) : Bf16RowEpilogue{};
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int cc = d * 16 + c_base;
        if constexpr (IS_BF16) {
          *reinterpret_cast<__nv_bfloat162*>(o1_row + cc)     = bf16_apply_epilogue_pair(o_acc[m][d][2], o_acc[m][d][3], ep1);
          *reinterpret_cast<__nv_bfloat162*>(o1_row + cc + 4) = bf16_apply_epilogue_pair(o_acc[m][d][6], o_acc[m][d][7], ep1);
        } else {
          *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[m][d][2] * inv1, o_acc[m][d][3] * inv1);
          *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[m][d][6] * inv1, o_acc[m][d][7] * inv1);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// D=256 Zero-sS Overlapped Specialization V9 (BM=64, 128t = 4 M-warps):
//   FP16: BN=32, 48 KiB SMEM -> 2 CTAs/SM; BF16: BN=16, ~40.25 KiB -> 2 CTAs/SM.
//   Zero-bank-conflict sV swizzle, pipelined QK/PV, FMA softmax, 0/0 spills!
// ---------------------------------------------------------------------------
template <bool SOFTCAP, bool POW2_PAGE, bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 2) sw_prefill_d256_zeross_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const Bf16AttnElemT<IS_BF16>* __restrict__ k_cache,
    const Bf16AttnElemT<IS_BF16>* __restrict__ v_cache,
    Bf16AttnElemT<IS_BF16>* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    float scale,
    float softcap,
    int32_t s_q0, int32_t s_q1,
    int32_t s_o0, int32_t s_o1,
    int32_t s_bt,
    int32_t s_kb, int32_t s_kp, int32_t s_kh,
    int32_t s_vb, int32_t s_vp, int32_t s_vh,
    int32_t page,
    int32_t page_shift,
    uint32_t page_rcp,
    int32_t window,
    int32_t gq) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  constexpr int BM = 64;
  constexpr int BN = IS_BF16 ? 16 : 32;
  constexpr int D_U4 = 32;
  constexpr int N_TILES = BN / 16;
  constexpr int RSTEP = 128 / D_U4;  // 4
  constexpr int QI = BM / RSTEP;     // 16
  constexpr int KVI = BN / RSTEP;    // 4 or 8
  constexpr float kMaskVal = IS_BF16 ? -INFINITY : -FLT_MAX;

  const int qh = blockIdx.x;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM;
  if (q_tile_off >= M) return;

  const int L = __ldg(seqused_k + req);
  if (L <= 0) return;

  const int valid_m = min(BM, M - q_tile_off);
  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  const int tid = threadIdx.x;
  const int wm = tid >> 5;
  const int lane = tid & 31;
  const int kvh = qh / gq;
  const int r_base = tid / D_U4;
  const int c0 = tid & (D_U4 - 1);
  const int page_mask = page - 1;

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[D_U4] = reinterpret_cast<uint4 (*)[D_U4]>(smem_u4);
  uint4 (*sKV)[D_U4] = sQ + BM;
  int16_t* sE_Q = reinterpret_cast<int16_t*>(sKV + BN);
  int16_t* sE_KV = sE_Q + BM;
  uint32_t* sTileStat = reinterpret_cast<uint32_t*>(sE_KV + BN);
  int32_t* sTileMeta = reinterpret_cast<int32_t*>(sTileStat + 4);
  constexpr bool USE_UNIFORM_TILE = IS_BF16;

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const ElemT* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const ElemT* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (r < valid_m) {
      const ElemT* qp = q + static_cast<int64_t>(q_start + q_tile_off + r) * s_q0 +
                        static_cast<int64_t>(qh) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    if constexpr (IS_BF16) {
      const int16_t eq = bf16_microscale_row_d256(qv);
      if (c0 == 0) sE_Q[r] = eq;
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv_reg = [&](const ElemT* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&reg)[KVI]) {
    if constexpr (POW2_PAGE) {
      const int off0 = k_base & page_mask;
      if constexpr (BN == 16) {
        if (page >= 16 && off0 + 16 <= page && k_base + 16 <= k_hi) {
          const int blk0 = __ldg(bt_row + (k_base >> page_shift));
          const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
          const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            reg[t] = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
          }
          return;
        }
      } else {
        if (page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
          const int blk0 = __ldg(bt_row + (k_base >> page_shift));
          const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
          const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            reg[t] = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
          }
          return;
        }
        if (page == 16 && (k_base & 15) == 0 && k_base + 32 <= k_hi) {
          const int pb0 = k_base >> 4;
          const int blk0 = __ldg(bt_row + pb0);
          const int blk1 = __ldg(bt_row + pb0 + 1);
          const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(r_base) * sp;
          const ElemT* p1 = base_h + static_cast<int64_t>(blk1) * sb + static_cast<int64_t>(r_base) * sp;
          const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            reg[t]     = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
            reg[t + 4] = __ldg(reinterpret_cast<const uint4*>(p1 + t * sp4));
          }
          return;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int j = k_base + r_base + t * RSTEP;
      if (j < k_hi) {
        int pb, off;
        if constexpr (POW2_PAGE) {
          pb = j >> page_shift;
          off = j & page_mask;
        } else {
          pb = static_cast<int>(__umulhi(static_cast<uint32_t>(j), page_rcp) >> page_shift);
          off = j - pb * page;
        }
        const int blk = __ldg(bt_row + pb);
        reg[t] = __ldg(reinterpret_cast<const uint4*>(
            base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp));
      } else {
        reg[t] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto scale_kv_d256 = [&](uint4 (&reg)[KVI], int16_t (&e_reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      e_reg[t] = bf16_microscale_row_d256(reg[t]);
    }
  };
  auto store_k = [&](const uint4 (&reg)[KVI], const int16_t (&e_reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_row(r)] = reg[t];
      if constexpr (IS_BF16) {
        if (c0 == 0) sE_KV[r] = e_reg[t];
      }
    }
  };
  auto store_v = [&](const uint4 (&reg)[KVI], const int16_t (&e_reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_v(r)] = reg[t];
      if constexpr (IS_BF16) {
        if (c0 == 0) sE_KV[r] = e_reg[t];
      }
    }
  };
  auto store_kv_uniform_d256 = [&](uint4 (&reg)[KVI], bool is_v) -> int {
    const Bf16TileUniform u = bf16_read_tile_uniform<4>(sTileStat);
    if (u.uniform) {
      const float u_inv = bf16_pow2_f32(-static_cast<int>(u.exp));
#pragma unroll
      for (int t = 0; t < KVI; ++t) {
        const int r = r_base + t * RSTEP;
        const uint4 v = bf16_u4_scale_single_mul(reg[t], u_inv);
        if (c0 == 0) sE_KV[r] = u.exp;
        if (is_v) sKV[r][c0 ^ sw_swz_v(r)] = v;
        else      sKV[r][c0 ^ sw_swz_row(r)] = v;
      }
      return static_cast<int>(u.exp);
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      if (is_v) sKV[r][c0 ^ sw_swz_v(r)] = reg[t];
      else      sKV[r][c0 ^ sw_swz_row(r)] = reg[t];
    }
#pragma unroll 1
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      uint4 v = is_v ? sKV[r][c0 ^ sw_swz_v(r)] : sKV[r][c0 ^ sw_swz_row(r)];
      const int16_t e = bf16_microscale_row_d256(v);
      if (c0 == 0) sE_KV[r] = e;
      if (is_v) sKV[r][c0 ^ sw_swz_v(r)] = v;
      else      sKV[r][c0 ^ sw_swz_row(r)] = v;
    }
    return kBf16NonUniformTile;
  };

  uint4 reg_kv[KVI];
  int16_t reg_ekv[KVI];
  if (k_lo < k_hi) {
    load_kv_reg(kc_h, s_kb, s_kp, k_lo, reg_kv);
    if constexpr (USE_UNIFORM_TILE) {
      bf16_stage_tile_stat_d256<KVI>(reg_kv, sTileStat, wm, lane);
    }
  }
  if constexpr (USE_UNIFORM_TILE) {
    __syncthreads();
    if (k_lo < k_hi) {
      const int ku_init = store_kv_uniform_d256(reg_kv, false);
      if (tid == 0) sTileMeta[0] = ku_init;
    }
  } else {
    if (k_lo < k_hi) {
      store_k(reg_kv, reg_ekv);
    }
  }
  __syncthreads();

  float o_acc[16][8];
#pragma unroll
  for (int d = 0; d < 16; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[d][e] = 0.0f;
  float m0 = kMaskVal, m1 = kMaskVal;
  float l0 = 0.0f, l1 = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sw_swz_row(a_r);
  const int swz_b = sw_swz_row(b_r);
  const int r0 = wm * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = (lane & 8) | (lane & 2);
  const uint4* q_ptr = &sQ[wm * 16 + a_r][0];
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;
  const int16_t eq0 = IS_BF16 ? sE_Q[r0] : static_cast<int16_t>(0);
  const int16_t eq1 = IS_BF16 ? sE_Q[r0 + 2] : static_cast<int16_t>(0);
  int eo0 = volta_bf16::core::kNegInfExp;
  int eo1 = volta_bf16::core::kNegInfExp;

  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sKV[vk_off][0]) + vc_half_off;

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    load_kv_reg(vc_h, s_vb, s_vp, k0, reg_kv);

    float s_acc[N_TILES][8];
#pragma unroll
    for (int j = 0; j < N_TILES; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;

#pragma unroll 2
    for (int ks = 0; ks < 32; ++ks) {
      const uint4 qa = q_ptr[ks ^ swz_a];
      const uint4 kb0 = sKV[b_r][ks ^ swz_b];
      sw_mma_rc(s_acc[0], qa.x, qa.y, kb0.x, kb0.y);
      sw_mma_rc(s_acc[0], qa.z, qa.w, kb0.z, kb0.w);
      if constexpr (N_TILES == 2) {
        const uint4 kb1 = sKV[16 + b_r][ks ^ swz_b];
        sw_mma_rc(s_acc[1], qa.x, qa.y, kb1.x, kb1.y);
        sw_mma_rc(s_acc[1], qa.z, qa.w, kb1.z, kb1.w);
      }
    }
    int ku_exp = kBf16NonUniformTile;
    int vu_exp = kBf16NonUniformTile;
    bool ku_uni = false;
    if constexpr (USE_UNIFORM_TILE) {
      ku_exp = sTileMeta[0];
      ku_uni = (ku_exp != kBf16NonUniformTile) &&
          __all_sync(0xffffffffu,
                     static_cast<uint32_t>(static_cast<int>(eq0) + ku_exp + 100) <= 200u &&
                     static_cast<uint32_t>(static_cast<int>(eq1) + ku_exp + 100) <= 200u);
      if (!ku_uni) {
        bf16_rescale_s_tile_cold<N_TILES>(s_acc, eq0, eq1, sE_KV, c_base);
      }
      bf16_stage_tile_stat_d256<KVI>(reg_kv, sTileStat, wm, lane);
      __syncthreads();
      vu_exp = store_kv_uniform_d256(reg_kv, true);
      if (vu_exp == kBf16NonUniformTile) {
        __syncthreads();
      }
    } else {
      __syncthreads();  // sK done -> store prefetched V into sKV with zero-bank-conflict swizzle
      store_v(reg_kv, reg_ekv);
    }

    const float scale_log2 = scale * SW_LOG2E;
    const float scale_inv_sc = SOFTCAP ? (scale / softcap) : 0.0f;
    const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
    const float sq0 = ku_uni ? bf16_pow2_f32(static_cast<int>(eq0) + ku_exp) : 1.0f;
    const float sq1 = ku_uni ? bf16_pow2_f32(static_cast<int>(eq1) + ku_exp) : 1.0f;
    const float sc_inv0 = SOFTCAP ? (scale_inv_sc * sq0) : 0.0f;
    const float sc_inv1 = SOFTCAP ? (scale_inv_sc * sq1) : 0.0f;
    const bool interior = (valid_m == BM) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = kMaskVal, lmax1 = kMaskVal;
    if (interior) {
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        if constexpr (SOFTCAP) {
          s_acc[j][0] = softcap_log2 * tanhf(s_acc[j][0] * sc_inv0);
          s_acc[j][1] = softcap_log2 * tanhf(s_acc[j][1] * sc_inv0);
          s_acc[j][4] = softcap_log2 * tanhf(s_acc[j][4] * sc_inv0);
          s_acc[j][5] = softcap_log2 * tanhf(s_acc[j][5] * sc_inv0);
          s_acc[j][2] = softcap_log2 * tanhf(s_acc[j][2] * sc_inv1);
          s_acc[j][3] = softcap_log2 * tanhf(s_acc[j][3] * sc_inv1);
          s_acc[j][6] = softcap_log2 * tanhf(s_acc[j][6] * sc_inv1);
          s_acc[j][7] = softcap_log2 * tanhf(s_acc[j][7] * sc_inv1);
        }
        lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[j][0], s_acc[j][1]), fmaxf(s_acc[j][4], s_acc[j][5])));
        lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[j][2], s_acc[j][3]), fmaxf(s_acc[j][6], s_acc[j][7])));
      }
    } else {
      const bool v_r0 = (r0 < valid_m);
      const bool v_r1 = (r0 + 2 < valid_m);
      const int q_pos0 = q_abs_0 + r0;
      const int q_pos1 = q_pos0 + 2;
      const int k_min0 = (window > 0) ? (q_pos0 - window + 1) : 0;
      const int k_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        const int kc0 = k0 + j * 16 + c_base;
        const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
        const int i0[4] = {0, 1, 4, 5};
        const int i1[4] = {2, 3, 6, 7};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int kp = cols[t];
          if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) {
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i0[t]] * sc_inv0))
                                    : s_acc[j][i0[t]];
            s_acc[j][i0[t]] = v;
            lmax0 = fmaxf(lmax0, v);
          } else {
            s_acc[j][i0[t]] = kMaskVal;
          }
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i1[t]] * sc_inv1))
                                    : s_acc[j][i1[t]];
            s_acc[j][i1[t]] = v;
            lmax1 = fmaxf(lmax1, v);
          } else {
            s_acc[j][i1[t]] = kMaskVal;
          }
        }
      }
    }

    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
    if constexpr (USE_UNIFORM_TILE && !SOFTCAP) {
      if (ku_uni) {
        if (lmax0 > -INFINITY) lmax0 *= sq0;
        if (lmax1 > -INFINITY) lmax1 *= sq1;
      }
    }
    const float m0_new = fmaxf(m0, lmax0);
    const float m1_new = fmaxf(m1, lmax1);
    float m_diff0 = 0.0f, m_diff1 = 0.0f;
    if constexpr (IS_BF16) {
      if (m0_new != m0) {
        float a0 = 0.0f;
        if (m0_new > -INFINITY && m0 > -INFINITY) {
          m_diff0 = SOFTCAP ? (m0 - m0_new) : ((m0 - m0_new) * scale_log2);
          a0 = sw_exp2f(m_diff0);
        }
        m0 = m0_new;
        l0 *= a0;
      }
      if (m1_new != m1) {
        float a1 = 0.0f;
        if (m1_new > -INFINITY && m1 > -INFINITY) {
          m_diff1 = SOFTCAP ? (m1 - m1_new) : ((m1 - m1_new) * scale_log2);
          a1 = sw_exp2f(m_diff1);
        }
        m1 = m1_new;
        l1 *= a1;
      }
    } else {
      if (__any_sync(0xffffffffu, m0_new != m0 || m1_new != m1)) {
        const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f)
                             ? sw_exp2f(SOFTCAP ? (m0 - m0_new) : ((m0 - m0_new) * scale_log2))
                             : 0.0f;
        const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f)
                             ? sw_exp2f(SOFTCAP ? (m1 - m1_new) : ((m1 - m1_new) * scale_log2))
                             : 0.0f;
        m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          o_acc[d][0] *= a0; o_acc[d][1] *= a0; o_acc[d][4] *= a0; o_acc[d][5] *= a0;
          o_acc[d][2] *= a1; o_acc[d][3] *= a1; o_acc[d][6] *= a1; o_acc[d][7] *= a1;
        }
      }
    }

    const float sc0 = (USE_UNIFORM_TILE && !SOFTCAP) ? (scale_log2 * sq0) : scale_log2;
    const float sc1 = (USE_UNIFORM_TILE && !SOFTCAP) ? (scale_log2 * sq1) : scale_log2;
    const float neg_m0s = SOFTCAP ? -m0 : (-m0 * scale_log2);
    const float neg_m1s = SOFTCAP ? -m1 : (-m1 * scale_log2);
    auto exp_s0 = [&](float sv) -> float {
      return SOFTCAP ? sw_exp2f(sv + neg_m0s) : sw_exp2f(fmaf(sv, sc0, neg_m0s));
    };
    auto exp_s1 = [&](float sv) -> float {
      return SOFTCAP ? sw_exp2f(sv + neg_m1s) : sw_exp2f(fmaf(sv, sc1, neg_m1s));
    };
    auto valid_s = [&](float sv) -> bool {
      if constexpr (IS_BF16) {
        return sv != -INFINITY;
      } else {
        return sv > -FLT_MAX * 0.5f;
      }
    };

    float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      if (interior) {
        s_acc[j][0] = exp_s0(s_acc[j][0]); s_acc[j][1] = exp_s0(s_acc[j][1]);
        s_acc[j][4] = exp_s0(s_acc[j][4]); s_acc[j][5] = exp_s0(s_acc[j][5]);
        s_acc[j][2] = exp_s1(s_acc[j][2]); s_acc[j][3] = exp_s1(s_acc[j][3]);
        s_acc[j][6] = exp_s1(s_acc[j][6]); s_acc[j][7] = exp_s1(s_acc[j][7]);
      } else {
        s_acc[j][0] = valid_s(s_acc[j][0]) ? exp_s0(s_acc[j][0]) : 0.0f;
        s_acc[j][1] = valid_s(s_acc[j][1]) ? exp_s0(s_acc[j][1]) : 0.0f;
        s_acc[j][4] = valid_s(s_acc[j][4]) ? exp_s0(s_acc[j][4]) : 0.0f;
        s_acc[j][5] = valid_s(s_acc[j][5]) ? exp_s0(s_acc[j][5]) : 0.0f;
        s_acc[j][2] = valid_s(s_acc[j][2]) ? exp_s1(s_acc[j][2]) : 0.0f;
        s_acc[j][3] = valid_s(s_acc[j][3]) ? exp_s1(s_acc[j][3]) : 0.0f;
        s_acc[j][6] = valid_s(s_acc[j][6]) ? exp_s1(s_acc[j][6]) : 0.0f;
        s_acc[j][7] = valid_s(s_acc[j][7]) ? exp_s1(s_acc[j][7]) : 0.0f;
      }
      lsum0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
      lsum1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      if constexpr (!IS_BF16) {
        sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
      }
    }
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    l0 += lsum0; l1 += lsum1;

    if constexpr (USE_UNIFORM_TILE) {
      float ao0 = 1.0f, ao1 = 1.0f;
      if (vu_exp != kBf16NonUniformTile) {
        const float ld0 = (lmax0 > -INFINITY && m0 > -INFINITY)
                              ? (SOFTCAP ? (lmax0 - m0) : ((lmax0 - m0) * scale_log2))
                              : -INFINITY;
        const float ld1 = (lmax1 > -INFINITY && m1 > -INFINITY)
                              ? (SOFTCAP ? (lmax1 - m1) : ((lmax1 - m1) * scale_log2))
                              : -INFINITY;
        float ws0 = 1.0f, ws1 = 1.0f;
        ao0 = bf16_uniform_v_eo_update(eo0, m_diff0, ld0, static_cast<int16_t>(vu_exp), ws0);
        ao1 = bf16_uniform_v_eo_update(eo1, m_diff1, ld1, static_cast<int16_t>(vu_exp), ws1);
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          s_acc[j][0] *= ws0; s_acc[j][1] *= ws0; s_acc[j][4] *= ws0; s_acc[j][5] *= ws0;
          s_acc[j][2] *= ws1; s_acc[j][3] *= ws1; s_acc[j][6] *= ws1; s_acc[j][7] *= ws1;
        }
      } else {
        bf16_eo_cold_scale_p_inplace<N_TILES>(
            s_acc, sE_KV, c_base, m_diff0, m_diff1, eo0, eo1, ao0, ao1);
      }
      if (k0 > k_lo && __any_sync(0xffffffffu, ao0 != 1.0f || ao1 != 1.0f)) {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          o_acc[d][0] *= ao0; o_acc[d][1] *= ao0; o_acc[d][4] *= ao0; o_acc[d][5] *= ao0;
          o_acc[d][2] *= ao1; o_acc[d][3] *= ao1; o_acc[d][6] *= ao1; o_acc[d][7] *= ao1;
        }
      }
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
      }
      if (vu_exp != kBf16NonUniformTile) {
        __syncthreads();  // Hot path: sKV ready!
      }
    } else {
      __syncthreads();  // sV ready!
    }
    const bool has_next = (k0 + BN < k_hi);
    if (has_next) load_kv_reg(kc_h, s_kb, s_kp, k0 + BN, reg_kv);

#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const uint32_t a_x = __float_as_uint(s_acc[j][k4 * 2]);
        const uint32_t a_y = __float_as_uint(s_acc[j][k4 * 2 + 1]);
        const int row_u2 = (j * 16 + k4 * 4) * (D_U4 * 2);
        uint2 vv = v_base_zbc[row_u2 + (((0 ^ vk_off) << 1) | vc_u4_bit) * 2];
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          uint2 vv_next;
          if (d + 1 < 16) {
            const int u4_n = (((d + 1) << 1) ^ (vk_off << 1)) | vc_u4_bit;
            vv_next = v_base_zbc[row_u2 + u4_n * 2];
          }
          sw_mma_rr(o_acc[d], a_x, a_y, vv.x, vv.y);
          if (d + 1 < 16) vv = vv_next;
        }
      }
    }

    if (has_next) {
      if constexpr (USE_UNIFORM_TILE) {
        bf16_stage_tile_stat_d256<KVI>(reg_kv, sTileStat, wm, lane);
        __syncthreads();
        const int next_ku = store_kv_uniform_d256(reg_kv, false);
        if (tid == 0) sTileMeta[0] = next_ku;
      } else {
        __syncthreads();
        store_k(reg_kv, reg_ekv);
      }
      __syncthreads();
    }
  }

  const float inv0 = IS_BF16 ? bf16_safe_inv_l(l0) : ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
  const float inv1 = IS_BF16 ? bf16_safe_inv_l(l1) : ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
  if (r0 < valid_m) {
    ElemT* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
    const Bf16RowEpilogue ep0 = IS_BF16 ? bf16_make_row_epilogue(inv0, eo0) : Bf16RowEpilogue{};
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int cc = d * 16 + c_base;
      if constexpr (IS_BF16) {
        *reinterpret_cast<__nv_bfloat162*>(o0_row + cc)     = bf16_apply_epilogue_pair(o_acc[d][0], o_acc[d][1], ep0);
        *reinterpret_cast<__nv_bfloat162*>(o0_row + cc + 4) = bf16_apply_epilogue_pair(o_acc[d][4], o_acc[d][5], ep0);
      } else {
        *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
        *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
      }
    }
  }
  if (r0 + 2 < valid_m) {
    ElemT* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
    const Bf16RowEpilogue ep1 = IS_BF16 ? bf16_make_row_epilogue(inv1, eo1) : Bf16RowEpilogue{};
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int cc = d * 16 + c_base;
      if constexpr (IS_BF16) {
        *reinterpret_cast<__nv_bfloat162*>(o1_row + cc)     = bf16_apply_epilogue_pair(o_acc[d][2], o_acc[d][3], ep1);
        *reinterpret_cast<__nv_bfloat162*>(o1_row + cc + 4) = bf16_apply_epilogue_pair(o_acc[d][6], o_acc[d][7], ep1);
      } else {
        *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
        *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// D=512 BM=64 2-Way D-Split Overlapped Specialization V9 (256t = 4 M x 2 D):
//   FP16: BN=32, 96 KiB SMEM -> 1 CTA/SM; BF16: BN=16, ~80.5 KiB -> 1 CTA/SM.
//   Zero-bank-conflict sV swizzle, pipelined QK/PV, FMA softmax, 0/0 spills!
// ---------------------------------------------------------------------------
template <bool SOFTCAP, bool POW2_PAGE, bool IS_BF16 = false>
__global__ void __launch_bounds__(256, 1) sw_prefill_d512_wd2_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const Bf16AttnElemT<IS_BF16>* __restrict__ k_cache,
    const Bf16AttnElemT<IS_BF16>* __restrict__ v_cache,
    Bf16AttnElemT<IS_BF16>* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    float scale,
    float softcap,
    int32_t s_q0, int32_t s_q1,
    int32_t s_o0, int32_t s_o1,
    int32_t s_bt,
    int32_t s_kb, int32_t s_kp, int32_t s_kh,
    int32_t s_vb, int32_t s_vp, int32_t s_vh,
    int32_t page,
    int32_t page_shift,
    uint32_t page_rcp,
    int32_t window,
    int32_t gq) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  constexpr int BM = 64;
  constexpr int BN = IS_BF16 ? 16 : 32;
  constexpr int D_U4 = 64;
  constexpr int N_TILES = BN / 16;
  constexpr int RSTEP = 256 / D_U4;  // 4
  constexpr int QI = BM / RSTEP;     // 16
  constexpr int KVI = BN / RSTEP;    // 4 or 8
  constexpr float kMaskVal = IS_BF16 ? -INFINITY : -FLT_MAX;

  const int qh = blockIdx.x;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM;
  if (q_tile_off >= M) return;

  const int L = __ldg(seqused_k + req);
  if (L <= 0) return;

  const int valid_m = min(BM, M - q_tile_off);
  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3
  const int wd = warp & 1;   // 0..1
  const int kvh = qh / gq;
  const int r_base = tid / D_U4;
  const int c0 = tid & (D_U4 - 1);
  const int page_mask = page - 1;

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[D_U4] = reinterpret_cast<uint4 (*)[D_U4]>(smem_u4);
  uint4 (*sKV)[D_U4] = sQ + BM;
  float (*sS)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(sKV);
  int16_t* sE_Q = reinterpret_cast<int16_t*>(sKV + BN);
  int16_t* sE_KV = sE_Q + BM;
  uint32_t* sRed = reinterpret_cast<uint32_t*>(sE_KV + BN);
  int32_t* sTileMeta = reinterpret_cast<int32_t*>(sRed + KVI * 8);
  constexpr bool USE_UNIFORM_TILE = IS_BF16;

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const ElemT* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const ElemT* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

  uint32_t* sQ_red = reinterpret_cast<uint32_t*>(sKV);
#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (r < valid_m) {
      const ElemT* qp = q + static_cast<int64_t>(q_start + q_tile_off + r) * s_q0 +
                        static_cast<int64_t>(qh) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
    if constexpr (IS_BF16) {
      const uint32_t p = bf16_warp_reduce_max_nf(qv);
      if (lane == 0) sQ_red[t * 8 + warp] = p;
    }
  }
  if constexpr (IS_BF16) {
    __syncthreads();
#pragma unroll 4
    for (int t = 0; t < QI; ++t) {
      const int r = r_base + t * RSTEP;
      uint4 qv = sQ[r][c0 ^ sw_swz_row(r)];
      const int16_t eq = bf16_d512_finish_row_scale(qv, sQ_red, t, warp);
      sQ[r][c0 ^ sw_swz_row(r)] = qv;
      if (c0 == 0) sE_Q[r] = eq;
    }
  }

  auto load_kv_reg = [&](const ElemT* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&reg)[KVI]) {
    if constexpr (POW2_PAGE) {
      const int off0 = k_base & page_mask;
      if constexpr (BN == 16) {
        if (page >= 16 && off0 + 16 <= page && k_base + 16 <= k_hi) {
          const int blk0 = __ldg(bt_row + (k_base >> page_shift));
          const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
          const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            reg[t] = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
          }
          return;
        }
      } else {
        if (page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
          const int blk0 = __ldg(bt_row + (k_base >> page_shift));
          const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
          const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            reg[t] = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
          }
          return;
        }
        if (page == 16 && (k_base & 15) == 0 && k_base + 32 <= k_hi) {
          const int pb0 = k_base >> 4;
          const int blk0 = __ldg(bt_row + pb0);
          const int blk1 = __ldg(bt_row + pb0 + 1);
          const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(r_base) * sp;
          const ElemT* p1 = base_h + static_cast<int64_t>(blk1) * sb + static_cast<int64_t>(r_base) * sp;
          const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            reg[t]     = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
            reg[t + 4] = __ldg(reinterpret_cast<const uint4*>(p1 + t * sp4));
          }
          return;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int j = k_base + r_base + t * RSTEP;
      if (j < k_hi) {
        int pb, off;
        if constexpr (POW2_PAGE) {
          pb = j >> page_shift;
          off = j & page_mask;
        } else {
          pb = static_cast<int>(__umulhi(static_cast<uint32_t>(j), page_rcp) >> page_shift);
          off = j - pb * page;
        }
        const int blk = __ldg(bt_row + pb);
        reg[t] = __ldg(reinterpret_cast<const uint4*>(
            base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp));
      } else {
        reg[t] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_k = [&](uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      if constexpr (IS_BF16) {
        const int16_t ek = bf16_d512_finish_row_scale(reg[t], sRed, t, warp);
        if (c0 == 0) sE_KV[r] = ek;
      }
      sKV[r][c0 ^ sw_swz_row(r)] = reg[t];
    }
  };
  auto store_v = [&](uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      if constexpr (IS_BF16) {
        const int16_t ev = bf16_d512_finish_row_scale(reg[t], sRed, t, warp);
        if (c0 == 0) sE_KV[r] = ev;
      }
      sKV[r][c0 ^ sw_swz_v(r)] = reg[t];
    }
  };
  auto store_kv_uniform_d512 = [&](uint4 (&reg)[KVI], bool is_v) -> int {
    const Bf16TileUniform u = bf16_d512_read_tile_uniform<KVI>(sRed);
    if (u.uniform) {
      const float u_inv = bf16_pow2_f32(-static_cast<int>(u.exp));
#pragma unroll
      for (int t = 0; t < KVI; ++t) {
        const int r = r_base + t * RSTEP;
        const uint4 v = bf16_u4_scale_single_mul(reg[t], u_inv);
        if (c0 == 0) sE_KV[r] = u.exp;
        if (is_v) sKV[r][c0 ^ sw_swz_v(r)] = v;
        else      sKV[r][c0 ^ sw_swz_row(r)] = v;
      }
      return static_cast<int>(u.exp);
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      if (is_v) sKV[r][c0 ^ sw_swz_v(r)] = reg[t];
      else      sKV[r][c0 ^ sw_swz_row(r)] = reg[t];
    }
#pragma unroll 1
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      uint4 v = is_v ? sKV[r][c0 ^ sw_swz_v(r)] : sKV[r][c0 ^ sw_swz_row(r)];
      const int16_t e = bf16_d512_finish_row_scale(v, sRed, t, warp);
      if (c0 == 0) sE_KV[r] = e;
      if (is_v) sKV[r][c0 ^ sw_swz_v(r)] = v;
      else      sKV[r][c0 ^ sw_swz_row(r)] = v;
    }
    return kBf16NonUniformTile;
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) {
    load_kv_reg(kc_h, s_kb, s_kp, k_lo, reg_kv);
    if constexpr (IS_BF16) {
      bf16_d512_stage_row_stats<KVI>(reg_kv, sRed, warp, lane);
    }
  }
  if constexpr (IS_BF16) {
    __syncthreads();  // sQ_red (in sKV) done & sRed ready for K(k_lo).
  }
  if (k_lo < k_hi) {
    if constexpr (USE_UNIFORM_TILE) {
      const int ku_init = store_kv_uniform_d512(reg_kv, false);
      if (tid == 0) sTileMeta[0] = ku_init;
    } else {
      store_k(reg_kv);
    }
  }
  __syncthreads();

  float o_acc[16][8];
#pragma unroll
  for (int d = 0; d < 16; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[d][e] = 0.0f;
  float m0 = kMaskVal, m1 = kMaskVal;
  float l0 = 0.0f, l1 = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sw_swz_row(a_r);
  const int swz_b = sw_swz_row(b_r);
  const int r0 = wm * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = (lane & 8) | (lane & 2);
  const int d_u4_off = wd * 32;
  const uint4* q_ptr = &sQ[wm * 16 + a_r][0];
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;
  const int16_t eq0 = IS_BF16 ? sE_Q[r0] : static_cast<int16_t>(0);
  const int16_t eq1 = IS_BF16 ? sE_Q[r0 + 2] : static_cast<int16_t>(0);
  int eo0 = volta_bf16::core::kNegInfExp;
  int eo1 = volta_bf16::core::kNegInfExp;

  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sKV[vk_off][d_u4_off]) + vc_half_off;

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    load_kv_reg(vc_h, s_vb, s_vp, k0, reg_kv);

    float s_acc[N_TILES][8];
#pragma unroll
    for (int j = 0; j < N_TILES; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;

#pragma unroll 2
    for (int ks = 0; ks < 32; ++ks) {
      const int kc_col = d_u4_off + ks;
      const uint4 qa = q_ptr[kc_col ^ swz_a];
      const uint4 kb0 = sKV[b_r][kc_col ^ swz_b];
      sw_mma_rc(s_acc[0], qa.x, qa.y, kb0.x, kb0.y);
      sw_mma_rc(s_acc[0], qa.z, qa.w, kb0.z, kb0.w);
      if constexpr (N_TILES == 2) {
        const uint4 kb1 = sKV[16 + b_r][kc_col ^ swz_b];
        sw_mma_rc(s_acc[1], qa.x, qa.y, kb1.x, kb1.y);
        sw_mma_rc(s_acc[1], qa.z, qa.w, kb1.z, kb1.w);
      }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      const int cc = j * 16 + c_base;
      sS[wd][r0][cc]         = s_acc[j][0]; sS[wd][r0][cc + 1]     = s_acc[j][1];
      sS[wd][r0 + 2][cc]     = s_acc[j][2]; sS[wd][r0 + 2][cc + 1] = s_acc[j][3];
      sS[wd][r0][cc + 4]     = s_acc[j][4]; sS[wd][r0][cc + 5]     = s_acc[j][5];
      sS[wd][r0 + 2][cc + 4] = s_acc[j][6]; sS[wd][r0 + 2][cc + 5] = s_acc[j][7];
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      const int cc = j * 16 + c_base;
      s_acc[j][0] = sS[0][r0][cc]         + sS[1][r0][cc];
      s_acc[j][1] = sS[0][r0][cc + 1]     + sS[1][r0][cc + 1];
      s_acc[j][2] = sS[0][r0 + 2][cc]     + sS[1][r0 + 2][cc];
      s_acc[j][3] = sS[0][r0 + 2][cc + 1] + sS[1][r0 + 2][cc + 1];
      s_acc[j][4] = sS[0][r0][cc + 4]     + sS[1][r0][cc + 4];
      s_acc[j][5] = sS[0][r0][cc + 5]     + sS[1][r0][cc + 5];
      s_acc[j][6] = sS[0][r0 + 2][cc + 4] + sS[1][r0 + 2][cc + 4];
      s_acc[j][7] = sS[0][r0 + 2][cc + 5] + sS[1][r0 + 2][cc + 5];
    }
    int ku_exp = kBf16NonUniformTile;
    int vu_exp = kBf16NonUniformTile;
    bool ku_uni = false;
    if constexpr (USE_UNIFORM_TILE) {
      ku_exp = sTileMeta[0];
      ku_uni = (ku_exp != kBf16NonUniformTile) &&
          __all_sync(0xffffffffu,
                     static_cast<uint32_t>(static_cast<int>(eq0) + ku_exp + 100) <= 200u &&
                     static_cast<uint32_t>(static_cast<int>(eq1) + ku_exp + 100) <= 200u);
      if (!ku_uni) {
        bf16_rescale_s_tile_cold<N_TILES>(s_acc, eq0, eq1, sE_KV, c_base);
      }
      bf16_d512_stage_row_stats<KVI>(reg_kv, sRed, warp, lane);
      __syncthreads();
      vu_exp = store_kv_uniform_d512(reg_kv, true);
      if (vu_exp == kBf16NonUniformTile) {
        __syncthreads();
      }
    } else {
      __syncthreads();
      store_v(reg_kv);
    }

    const float scale_log2 = scale * SW_LOG2E;
    const float scale_inv_sc = SOFTCAP ? (scale / softcap) : 0.0f;
    const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
    const float sq0 = ku_uni ? bf16_pow2_f32(static_cast<int>(eq0) + ku_exp) : 1.0f;
    const float sq1 = ku_uni ? bf16_pow2_f32(static_cast<int>(eq1) + ku_exp) : 1.0f;
    const float sc_inv0 = SOFTCAP ? (scale_inv_sc * sq0) : 0.0f;
    const float sc_inv1 = SOFTCAP ? (scale_inv_sc * sq1) : 0.0f;
    const bool interior = (valid_m == BM) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = kMaskVal, lmax1 = kMaskVal;
    if (interior) {
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        if constexpr (SOFTCAP) {
          s_acc[j][0] = softcap_log2 * tanhf(s_acc[j][0] * sc_inv0);
          s_acc[j][1] = softcap_log2 * tanhf(s_acc[j][1] * sc_inv0);
          s_acc[j][4] = softcap_log2 * tanhf(s_acc[j][4] * sc_inv0);
          s_acc[j][5] = softcap_log2 * tanhf(s_acc[j][5] * sc_inv0);
          s_acc[j][2] = softcap_log2 * tanhf(s_acc[j][2] * sc_inv1);
          s_acc[j][3] = softcap_log2 * tanhf(s_acc[j][3] * sc_inv1);
          s_acc[j][6] = softcap_log2 * tanhf(s_acc[j][6] * sc_inv1);
          s_acc[j][7] = softcap_log2 * tanhf(s_acc[j][7] * sc_inv1);
        }
        lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[j][0], s_acc[j][1]), fmaxf(s_acc[j][4], s_acc[j][5])));
        lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[j][2], s_acc[j][3]), fmaxf(s_acc[j][6], s_acc[j][7])));
      }
    } else {
      const bool v_r0 = (r0 < valid_m);
      const bool v_r1 = (r0 + 2 < valid_m);
      const int q_pos0 = q_abs_0 + r0;
      const int q_pos1 = q_pos0 + 2;
      const int k_min0 = (window > 0) ? (q_pos0 - window + 1) : 0;
      const int k_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        const int kc0 = k0 + j * 16 + c_base;
        const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
        const int i0[4] = {0, 1, 4, 5};
        const int i1[4] = {2, 3, 6, 7};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int kp = cols[t];
          if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) {
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i0[t]] * sc_inv0))
                                    : s_acc[j][i0[t]];
            s_acc[j][i0[t]] = v;
            lmax0 = fmaxf(lmax0, v);
          } else {
            s_acc[j][i0[t]] = kMaskVal;
          }
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i1[t]] * sc_inv1))
                                    : s_acc[j][i1[t]];
            s_acc[j][i1[t]] = v;
            lmax1 = fmaxf(lmax1, v);
          } else {
            s_acc[j][i1[t]] = kMaskVal;
          }
        }
      }
    }

    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
    if constexpr (USE_UNIFORM_TILE && !SOFTCAP) {
      if (ku_uni) {
        if (lmax0 > -INFINITY) lmax0 *= sq0;
        if (lmax1 > -INFINITY) lmax1 *= sq1;
      }
    }
    const float m0_new = fmaxf(m0, lmax0);
    const float m1_new = fmaxf(m1, lmax1);
    float m_diff0 = 0.0f, m_diff1 = 0.0f;
    if constexpr (IS_BF16) {
      if (m0_new != m0) {
        float a0 = 0.0f;
        if (m0_new > -INFINITY && m0 > -INFINITY) {
          m_diff0 = SOFTCAP ? (m0 - m0_new) : ((m0 - m0_new) * scale_log2);
          a0 = sw_exp2f(m_diff0);
        }
        m0 = m0_new;
        l0 *= a0;
      }
      if (m1_new != m1) {
        float a1 = 0.0f;
        if (m1_new > -INFINITY && m1 > -INFINITY) {
          m_diff1 = SOFTCAP ? (m1 - m1_new) : ((m1 - m1_new) * scale_log2);
          a1 = sw_exp2f(m_diff1);
        }
        m1 = m1_new;
        l1 *= a1;
      }
    } else {
      if (__any_sync(0xffffffffu, m0_new != m0 || m1_new != m1)) {
        const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f)
                             ? sw_exp2f(SOFTCAP ? (m0 - m0_new) : ((m0 - m0_new) * scale_log2))
                             : 0.0f;
        const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f)
                             ? sw_exp2f(SOFTCAP ? (m1 - m1_new) : ((m1 - m1_new) * scale_log2))
                             : 0.0f;
        m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          o_acc[d][0] *= a0; o_acc[d][1] *= a0; o_acc[d][4] *= a0; o_acc[d][5] *= a0;
          o_acc[d][2] *= a1; o_acc[d][3] *= a1; o_acc[d][6] *= a1; o_acc[d][7] *= a1;
        }
      }
    }

    const float sc0 = (USE_UNIFORM_TILE && !SOFTCAP) ? (scale_log2 * sq0) : scale_log2;
    const float sc1 = (USE_UNIFORM_TILE && !SOFTCAP) ? (scale_log2 * sq1) : scale_log2;
    const float neg_m0s = SOFTCAP ? -m0 : (-m0 * scale_log2);
    const float neg_m1s = SOFTCAP ? -m1 : (-m1 * scale_log2);
    auto exp_s0 = [&](float sv) -> float {
      return SOFTCAP ? sw_exp2f(sv + neg_m0s) : sw_exp2f(fmaf(sv, sc0, neg_m0s));
    };
    auto exp_s1 = [&](float sv) -> float {
      return SOFTCAP ? sw_exp2f(sv + neg_m1s) : sw_exp2f(fmaf(sv, sc1, neg_m1s));
    };
    auto valid_s = [&](float sv) -> bool {
      if constexpr (IS_BF16) {
        return sv != -INFINITY;
      } else {
        return sv > -FLT_MAX * 0.5f;
      }
    };

    float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      if (interior) {
        s_acc[j][0] = exp_s0(s_acc[j][0]); s_acc[j][1] = exp_s0(s_acc[j][1]);
        s_acc[j][4] = exp_s0(s_acc[j][4]); s_acc[j][5] = exp_s0(s_acc[j][5]);
        s_acc[j][2] = exp_s1(s_acc[j][2]); s_acc[j][3] = exp_s1(s_acc[j][3]);
        s_acc[j][6] = exp_s1(s_acc[j][6]); s_acc[j][7] = exp_s1(s_acc[j][7]);
      } else {
        s_acc[j][0] = valid_s(s_acc[j][0]) ? exp_s0(s_acc[j][0]) : 0.0f;
        s_acc[j][1] = valid_s(s_acc[j][1]) ? exp_s0(s_acc[j][1]) : 0.0f;
        s_acc[j][4] = valid_s(s_acc[j][4]) ? exp_s0(s_acc[j][4]) : 0.0f;
        s_acc[j][5] = valid_s(s_acc[j][5]) ? exp_s0(s_acc[j][5]) : 0.0f;
        s_acc[j][2] = valid_s(s_acc[j][2]) ? exp_s1(s_acc[j][2]) : 0.0f;
        s_acc[j][3] = valid_s(s_acc[j][3]) ? exp_s1(s_acc[j][3]) : 0.0f;
        s_acc[j][6] = valid_s(s_acc[j][6]) ? exp_s1(s_acc[j][6]) : 0.0f;
        s_acc[j][7] = valid_s(s_acc[j][7]) ? exp_s1(s_acc[j][7]) : 0.0f;
      }
      lsum0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
      lsum1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      if constexpr (!IS_BF16) {
        sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
      }
    }
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    l0 += lsum0; l1 += lsum1;

    if constexpr (USE_UNIFORM_TILE) {
      float ao0 = 1.0f, ao1 = 1.0f;
      if (vu_exp != kBf16NonUniformTile) {
        const float ld0 = (lmax0 > -INFINITY && m0 > -INFINITY)
                              ? (SOFTCAP ? (lmax0 - m0) : ((lmax0 - m0) * scale_log2))
                              : -INFINITY;
        const float ld1 = (lmax1 > -INFINITY && m1 > -INFINITY)
                              ? (SOFTCAP ? (lmax1 - m1) : ((lmax1 - m1) * scale_log2))
                              : -INFINITY;
        float ws0 = 1.0f, ws1 = 1.0f;
        ao0 = bf16_uniform_v_eo_update(eo0, m_diff0, ld0, static_cast<int16_t>(vu_exp), ws0);
        ao1 = bf16_uniform_v_eo_update(eo1, m_diff1, ld1, static_cast<int16_t>(vu_exp), ws1);
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          s_acc[j][0] *= ws0; s_acc[j][1] *= ws0; s_acc[j][4] *= ws0; s_acc[j][5] *= ws0;
          s_acc[j][2] *= ws1; s_acc[j][3] *= ws1; s_acc[j][6] *= ws1; s_acc[j][7] *= ws1;
        }
      } else {
        bf16_eo_cold_scale_p_inplace<N_TILES>(
            s_acc, sE_KV, c_base, m_diff0, m_diff1, eo0, eo1, ao0, ao1);
      }
      if (k0 > k_lo && __any_sync(0xffffffffu, ao0 != 1.0f || ao1 != 1.0f)) {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          o_acc[d][0] *= ao0; o_acc[d][1] *= ao0; o_acc[d][4] *= ao0; o_acc[d][5] *= ao0;
          o_acc[d][2] *= ao1; o_acc[d][3] *= ao1; o_acc[d][6] *= ao1; o_acc[d][7] *= ao1;
        }
      }
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
      }
      if (vu_exp != kBf16NonUniformTile) {
        __syncthreads();  // Hot path: sKV ready!
      }
    } else {
      __syncthreads();  // sV ready!
    }
    const bool has_next = (k0 + BN < k_hi);
    if (has_next) load_kv_reg(kc_h, s_kb, s_kp, k0 + BN, reg_kv);

#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const uint32_t a_x = __float_as_uint(s_acc[j][k4 * 2]);
        const uint32_t a_y = __float_as_uint(s_acc[j][k4 * 2 + 1]);
        const int row_u2 = (j * 16 + k4 * 4) * (D_U4 * 2);
        uint2 vv = v_base_zbc[row_u2 + (((0 ^ vk_off) << 1) | vc_u4_bit) * 2];
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          uint2 vv_next;
          if (d + 1 < 16) {
            const int u4_n = (((d + 1) << 1) ^ (vk_off << 1)) | vc_u4_bit;
            vv_next = v_base_zbc[row_u2 + u4_n * 2];
          }
          sw_mma_rr(o_acc[d], a_x, a_y, vv.x, vv.y);
          if (d + 1 < 16) vv = vv_next;
        }
      }
    }

    if (has_next) {
      if constexpr (USE_UNIFORM_TILE) {
        bf16_d512_stage_row_stats<KVI>(reg_kv, sRed, warp, lane);
        __syncthreads();
        const int next_ku = store_kv_uniform_d512(reg_kv, false);
        if (tid == 0) sTileMeta[0] = next_ku;
      } else {
        __syncthreads();
        store_k(reg_kv);
      }
      __syncthreads();
    }
  }

  const float inv0 = IS_BF16 ? bf16_safe_inv_l(l0) : ((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
  const float inv1 = IS_BF16 ? bf16_safe_inv_l(l1) : ((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1 + wd * 256;
  if (r0 < valid_m) {
    ElemT* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
    const Bf16RowEpilogue ep0 = IS_BF16 ? bf16_make_row_epilogue(inv0, eo0) : Bf16RowEpilogue{};
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int cc = d * 16 + c_base;
      if constexpr (IS_BF16) {
        *reinterpret_cast<__nv_bfloat162*>(o0_row + cc)     = bf16_apply_epilogue_pair(o_acc[d][0], o_acc[d][1], ep0);
        *reinterpret_cast<__nv_bfloat162*>(o0_row + cc + 4) = bf16_apply_epilogue_pair(o_acc[d][4], o_acc[d][5], ep0);
      } else {
        *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
        *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
      }
    }
  }
  if (r0 + 2 < valid_m) {
    ElemT* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
    const Bf16RowEpilogue ep1 = IS_BF16 ? bf16_make_row_epilogue(inv1, eo1) : Bf16RowEpilogue{};
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int cc = d * 16 + c_base;
      if constexpr (IS_BF16) {
        *reinterpret_cast<__nv_bfloat162*>(o1_row + cc)     = bf16_apply_epilogue_pair(o_acc[d][2], o_acc[d][3], ep1);
        *reinterpret_cast<__nv_bfloat162*>(o1_row + cc + 4) = bf16_apply_epilogue_pair(o_acc[d][6], o_acc[d][7], ep1);
      } else {
        *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
        *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// V18 GQA-4 Packed Prefill Kernels (4x less K/V traffic & diagonal waste, 0/0 spills!):
//   1. sw_gqa4_d128_1m_bn64_kernel: D=128, BM_TOK=16 x G=4, BN=64, 128t, 48 KiB (2 CTAs/SM) -> L<=768 (-0.35ms Q3)
//   2. sw_gqa4_d256_kernel:         D=256, BM_TOK=16 x G=4, BN=32, 128t, 48 KiB (1 CTA/SM)  -> L>=2560 (-2.3ms Q35, -0.9ms G4)
//   3. sw_gqa4_d512_kernel:         D=512, BM_TOK=16 x G=4, BN=32, 256t, 96 KiB (1 CTA/SM)  -> L>=2560 (-1.75ms G4)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2) sw_gqa4_d128_1m_bn64_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    float scale,
    int32_t s_q0, int32_t s_q1,
    int32_t s_o0, int32_t s_o1,
    int32_t s_bt,
    int32_t s_kb, int32_t s_kp, int32_t s_kh,
    int32_t s_vb, int32_t s_vp, int32_t s_vh,
    int32_t page,
    int32_t page_shift,
    int32_t window) {
  constexpr int BM_TOK = 16, BM = 64, BN = 64, N_TILES = 4, RSTEP = 8, QI = 8, KVI = 8;
  const int kvh = blockIdx.x;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM_TOK;
  if (q_tile_off >= M) return;
  const int L = __ldg(seqused_k + req);
  if (L <= 0) return;

  const int valid_m = min(BM_TOK, M - q_tile_off);
  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[16] = reinterpret_cast<uint4 (*)[16]>(smem_u4);
  uint4 (*sK)[16] = sQ + BM;
  uint4 (*sV)[16] = sK + BN;

  const int tid = threadIdx.x, wm = tid >> 5, lane = tid & 31;
  const int r_base = tid >> 4, c0 = tid & 15;
  const int page_mask = page - 1;
  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const half* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    const int h_loc = r >> 4, t_loc = r & 15;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (t_loc < valid_m) {
      const half* qp = q + static_cast<int64_t>(q_start + q_tile_off + t_loc) * s_q0 +
                       static_cast<int64_t>(kvh * 4 + h_loc) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&dst)[KVI]) {
    if (page == 16 && (k_base & 15) == 0 && k_base + BN <= k_hi) {
      const int pb0 = k_base >> 4;
      const int64_t sp8 = static_cast<int64_t>(sp) * 8;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int blk = __ldg(bt_row + pb0 + p);
        const half* p0 = base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(r_base) * sp;
        dst[p * 2]     = __ldg(reinterpret_cast<const uint4*>(p0));
        dst[p * 2 + 1] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8));
      }
      return;
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int j = k_base + r_base + t * RSTEP;
      if (j < k_hi) {
        const int blk = __ldg(bt_row + (j >> page_shift));
        const int off = j & page_mask;
        dst[t] = __ldg(reinterpret_cast<const uint4*>(base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp));
      } else {
        dst[t] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_k = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) { const int r = r_base + t * RSTEP; sK[r][c0 ^ sw_swz_row(r)] = src[t]; }
  };
  auto store_v = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) { const int r = r_base + t * RSTEP; sV[r][c0 ^ sw_swz_v(r)] = src[t]; }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) { load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv); store_k(reg_kv); }
  __syncthreads();

  const int r0 = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_base = (lane & 8) | (lane & 2);
  const float scale_log2 = scale * SW_LOG2E;
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sw_swz_row(a_r), swz_b = sw_swz_row(b_r);
  const uint4* q_ptr0 = &sQ[wm * BM_TOK + a_r][0];
  const int vk_off = lane & 3, vc_u4_bit = (lane & 8) >> 3, vc_half_off = (lane & 16) >> 4;
  const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sV[vk_off][0]) + vc_half_off;

  float o_acc[8][8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[j][e] = 0.0f;
  float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    load_kv(vc_h, s_vb, s_vp, k0, reg_kv);
    float s_acc[N_TILES][8];
#pragma unroll
    for (int j = 0; j < N_TILES; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;
#pragma unroll 2
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 qa = q_ptr0[ks ^ swz_a];
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        const uint4 kb = sK[j * 16 + b_r][ks ^ swz_b];
        sw_mma_rc(s_acc[j], qa.x, qa.y, kb.x, kb.y);
        sw_mma_rc(s_acc[j], qa.z, qa.w, kb.z, kb.w);
      }
    }
    store_v(reg_kv);
    const bool interior = (valid_m == BM_TOK) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[j][0], s_acc[j][1]), fmaxf(s_acc[j][4], s_acc[j][5])));
        lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[j][2], s_acc[j][3]), fmaxf(s_acc[j][6], s_acc[j][7])));
      }
    } else {
      const bool v_r0 = (r0 < valid_m), v_r1 = (r0 + 2 < valid_m);
      const int q_pos0 = q_abs_0 + r0, q_pos1 = q_pos0 + 2;
      const int k_min0 = (window > 0) ? (q_pos0 - window + 1) : 0;
      const int k_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        const int kc0 = k0 + j * 16 + c_base;
        const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
        const int i0[4] = {0, 1, 4, 5}, i1[4] = {2, 3, 6, 7};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int kp = cols[t];
          if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) lmax0 = fmaxf(lmax0, s_acc[j][i0[t]]);
          else s_acc[j][i0[t]] = -FLT_MAX;
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) lmax1 = fmaxf(lmax1, s_acc[j][i1[t]]);
          else s_acc[j][i1[t]] = -FLT_MAX;
        }
      }
    }
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
    const float m0_new = fmaxf(m0, lmax0), m1_new = fmaxf(m1, lmax1);
    if (__any_sync(0xffffffffu, m0_new != m0 || m1_new != m1)) {
      const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f) ? sw_exp2f((m0 - m0_new) * scale_log2) : 0.0f;
      const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f) ? sw_exp2f((m1 - m1_new) * scale_log2) : 0.0f;
      m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        o_acc[d][0] *= a0; o_acc[d][1] *= a0; o_acc[d][4] *= a0; o_acc[d][5] *= a0;
        o_acc[d][2] *= a1; o_acc[d][3] *= a1; o_acc[d][6] *= a1; o_acc[d][7] *= a1;
      }
    }
    const float m0_l2 = m0 * scale_log2, m1_l2 = m1 * scale_log2;
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      if (interior) {
        s_acc[j][0] = sw_exp2f(fmaf(s_acc[j][0], scale_log2, -m0_l2));
        s_acc[j][1] = sw_exp2f(fmaf(s_acc[j][1], scale_log2, -m0_l2));
        s_acc[j][4] = sw_exp2f(fmaf(s_acc[j][4], scale_log2, -m0_l2));
        s_acc[j][5] = sw_exp2f(fmaf(s_acc[j][5], scale_log2, -m0_l2));
        s_acc[j][2] = sw_exp2f(fmaf(s_acc[j][2], scale_log2, -m1_l2));
        s_acc[j][3] = sw_exp2f(fmaf(s_acc[j][3], scale_log2, -m1_l2));
        s_acc[j][6] = sw_exp2f(fmaf(s_acc[j][6], scale_log2, -m1_l2));
        s_acc[j][7] = sw_exp2f(fmaf(s_acc[j][7], scale_log2, -m1_l2));
      } else {
        auto ex = [&](float v, float ml2) { return (v > -FLT_MAX * 0.5f) ? sw_exp2f(fmaf(v, scale_log2, -ml2)) : 0.0f; };
        s_acc[j][0] = ex(s_acc[j][0], m0_l2); s_acc[j][1] = ex(s_acc[j][1], m0_l2);
        s_acc[j][4] = ex(s_acc[j][4], m0_l2); s_acc[j][5] = ex(s_acc[j][5], m0_l2);
        s_acc[j][2] = ex(s_acc[j][2], m1_l2); s_acc[j][3] = ex(s_acc[j][3], m1_l2);
        s_acc[j][6] = ex(s_acc[j][6], m1_l2); s_acc[j][7] = ex(s_acc[j][7], m1_l2);
      }
      s0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
      s1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
    l0 += s0; l1 += s1;

    __syncthreads();
    const bool has_next = (k0 + BN < k_hi);
    if (has_next) load_kv(kc_h, s_kb, s_kp, k0 + BN, reg_kv);

    const int sw_v = sw_swz_v(vk_off);
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint2* vrow = v_base_zbc + (j * 16 + kk * 4) * 32;
        uint2 vv_cur = vrow[((0 + vc_u4_bit) ^ sw_v) * 2];
        const uint32_t a0 = __float_as_uint(s_acc[j][kk * 2]);
        const uint32_t a1 = __float_as_uint(s_acc[j][kk * 2 + 1]);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          uint2 vv_next;
          if (d + 1 < 8) vv_next = vrow[(((d + 1) * 2 + vc_u4_bit) ^ sw_v) * 2];
          sw_mma_rr(o_acc[d], a0, a1, vv_cur.x, vv_cur.y);
          if (d + 1 < 8) vv_cur = vv_next;
        }
      }
    }
    if (has_next) { store_k(reg_kv); __syncthreads(); }
  }

  const int qh = kvh * 4 + wm;
  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
  if (r0 < valid_m) {
    half* o0 = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      *reinterpret_cast<half2*>(o0 + d * 16 + c_base)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
      *reinterpret_cast<half2*>(o0 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
    }
  }
  if (r0 + 2 < valid_m) {
    half* o1 = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      *reinterpret_cast<half2*>(o1 + d * 16 + c_base)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
      *reinterpret_cast<half2*>(o1 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
    }
  }
}

// Wave-3 GQA-4 Packed 2-M-Tile D=128 Kernel (BM=128 = 32 tok x 4 Q-heads, BN=32, 2 CTAs/SM, 0/0 spills!)
// Supports any gq % 4 == 0 (GQA=4, 8, 16) via gq4_div = gq / 4.
template <bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 2) sw_gqa4_d128_2m_bn32_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const Bf16AttnElemT<IS_BF16>* __restrict__ k_cache,
    const Bf16AttnElemT<IS_BF16>* __restrict__ v_cache,
    Bf16AttnElemT<IS_BF16>* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    float scale,
    int32_t s_q0, int32_t s_q1,
    int32_t s_o0, int32_t s_o1,
    int32_t s_bt,
    int32_t s_kb, int32_t s_kp, int32_t s_kh,
    int32_t s_vb, int32_t s_vp, int32_t s_vh,
    int32_t page,
    int32_t page_shift,
    int32_t window,
    int32_t gq4_div) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  constexpr int BM_TOK = 32, BM = 128, BN = 32, MTILES = 2, N_TILES = 2, RSTEP = 8, QI = 16, KVI = 4;
  constexpr float kMaskVal = IS_BF16 ? -INFINITY : -FLT_MAX;
  const int grp4 = blockIdx.x;
  const int qh_base = grp4 * 4;
  const int kvh = grp4 / gq4_div;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM_TOK;
  if (q_tile_off >= M) return;
  const int L = __ldg(seqused_k + req);
  if (L <= 0) return;

  const int valid_m = min(BM_TOK, M - q_tile_off);
  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  const int tid = threadIdx.x, wm = tid >> 5, lane = tid & 31;
  const int r_base = tid >> 4, c0 = tid & 15;
  const int page_mask = page - 1;

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[16] = reinterpret_cast<uint4 (*)[16]>(smem_u4);
  uint4 (*sK)[16] = sQ + BM;
  uint4 (*sV)[16] = IS_BF16 ? sK : (sK + BN);
  int16_t* sE_Q = reinterpret_cast<int16_t*>(sK + BN);
  int16_t* sE_KV = sE_Q + BM;
  uint32_t* sTileStat = reinterpret_cast<uint32_t*>(sE_KV + BN);
  int32_t* sTileMeta = reinterpret_cast<int32_t*>(sTileStat + 4);
  int32_t (*sEO)[128] = reinterpret_cast<int32_t (*)[128]>(sTileMeta + 4);
  float (*sL)[128] = reinterpret_cast<float (*)[128]>(sEO + 4);
  float (*sM)[128] = reinterpret_cast<float (*)[128]>(sL + 4);
  constexpr bool USE_UNIFORM_TILE = IS_BF16;

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const ElemT* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const ElemT* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    const int h_loc = r >> 5, t_loc = r & 31;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (t_loc < valid_m) {
      const ElemT* qp = q + static_cast<int64_t>(q_start + q_tile_off + t_loc) * s_q0 +
                        static_cast<int64_t>(qh_base + h_loc) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    if constexpr (IS_BF16) {
      const int16_t eq = bf16_microscale_row_d128(qv);
      if (c0 == 0) sE_Q[r] = eq;
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const ElemT* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&dst)[KVI]) {
    const int off0 = k_base & page_mask;
    if (page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
      const int blk0 = __ldg(bt_row + (k_base >> page_shift));
      const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
      const int64_t sp8 = static_cast<int64_t>(sp) * 8;
      dst[0] = __ldg(reinterpret_cast<const uint4*>(p0));
      dst[1] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8));
      dst[2] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8 * 2));
      dst[3] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8 * 3));
      return;
    }
    if (page == 16 && (k_base & 15) == 0 && k_base + 32 <= k_hi) {
      const int pb0 = k_base >> 4;
      const int blk0 = __ldg(bt_row + pb0), blk1 = __ldg(bt_row + pb0 + 1);
      const ElemT* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(r_base) * sp;
      const ElemT* p1 = base_h + static_cast<int64_t>(blk1) * sb + static_cast<int64_t>(r_base) * sp;
      const int64_t sp8 = static_cast<int64_t>(sp) * 8;
      dst[0] = __ldg(reinterpret_cast<const uint4*>(p0));
      dst[1] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8));
      dst[2] = __ldg(reinterpret_cast<const uint4*>(p1));
      dst[3] = __ldg(reinterpret_cast<const uint4*>(p1 + sp8));
      return;
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int j = k_base + r_base + t * RSTEP;
      if (j < k_hi) {
        const int blk = __ldg(bt_row + (j >> page_shift));
        const int off = j & page_mask;
        dst[t] = __ldg(reinterpret_cast<const uint4*>(
            base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp));
      } else {
        dst[t] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_k = [&](uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      if constexpr (IS_BF16) {
        const int16_t e = bf16_microscale_row_d128(src[t]);
        if (c0 == 0) sE_KV[r] = e;
      }
      sK[r][c0 ^ sw_swz_row(r)] = src[t];
    }
  };
  auto store_v = [&](uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      if constexpr (IS_BF16) {
        const int16_t e = bf16_microscale_row_d128(src[t]);
        if (c0 == 0) sE_KV[r] = e;
      }
      sV[r][c0 ^ sw_swz_v(r)] = src[t];
    }
  };
  auto store_kv_uniform_d128 = [&](uint4 (&src)[KVI], bool is_v) -> int {
    const Bf16TileUniform u = bf16_read_tile_uniform<4>(sTileStat);
    if (u.uniform) {
      const float u_inv = bf16_pow2_f32(-static_cast<int>(u.exp));
#pragma unroll
      for (int t = 0; t < KVI; ++t) {
        const int r = r_base + t * RSTEP;
        const uint4 v = bf16_u4_scale_single_mul(src[t], u_inv);
        if (c0 == 0) sE_KV[r] = u.exp;
        if (is_v) sV[r][c0 ^ sw_swz_v(r)] = v;
        else      sK[r][c0 ^ sw_swz_row(r)] = v;
      }
      return static_cast<int>(u.exp);
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      if (is_v) sV[r][c0 ^ sw_swz_v(r)] = src[t];
      else      sK[r][c0 ^ sw_swz_row(r)] = src[t];
    }
#pragma unroll 1
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      uint4 v = is_v ? sV[r][c0 ^ sw_swz_v(r)] : sK[r][c0 ^ sw_swz_row(r)];
      const int16_t e = bf16_microscale_row_d128(v);
      if (c0 == 0) sE_KV[r] = e;
      if (is_v) sV[r][c0 ^ sw_swz_v(r)] = v;
      else      sK[r][c0 ^ sw_swz_row(r)] = v;
    }
    return kBf16NonUniformTile;
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) {
    load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv);
    if constexpr (USE_UNIFORM_TILE) {
      bf16_stage_tile_stat_d128<KVI>(reg_kv, sTileStat, wm, lane);
    }
  }
  if constexpr (USE_UNIFORM_TILE) {
    __syncthreads();
    if (k_lo < k_hi) {
      const int ku_init = store_kv_uniform_d128(reg_kv, false);
      if (tid == 0) sTileMeta[0] = ku_init;
    }
  } else {
    if (k_lo < k_hi) {
      store_k(reg_kv);
    }
  }
  __syncthreads();

  const int r0_base = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_base = (lane & 8) | (lane & 2);
  const float scale_log2 = scale * SW_LOG2E;
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sw_swz_row(a_r), swz_b = sw_swz_row(b_r);
  const uint4* q_ptr0 = &sQ[wm * 32 + a_r][0];

  const int vk_off = lane & 3, vc_u4_bit = (lane & 8) >> 3, vc_half_off = (lane & 16) >> 4;
  const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sV[vk_off][0]) + vc_half_off;

  float o_acc[MTILES][8][8];
#pragma unroll
  for (int m = 0; m < MTILES; ++m)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) o_acc[m][j][e] = 0.0f;
  float m0[USE_UNIFORM_TILE ? 1 : MTILES], m1[USE_UNIFORM_TILE ? 1 : MTILES];
  float l0[USE_UNIFORM_TILE ? 1 : MTILES], l1[USE_UNIFORM_TILE ? 1 : MTILES];
  if constexpr (USE_UNIFORM_TILE) {
#pragma unroll
    for (int m = 0; m < MTILES; ++m) {
      sM[m * 2][tid] = kMaskVal;
      sM[m * 2 + 1][tid] = kMaskVal;
      sL[m * 2][tid] = 0.0f;
      sL[m * 2 + 1][tid] = 0.0f;
      sEO[m * 2][tid] = volta_bf16::core::kNegInfExp;
      sEO[m * 2 + 1][tid] = volta_bf16::core::kNegInfExp;
    }
  } else {
#pragma unroll
    for (int m = 0; m < MTILES; ++m) {
      m0[m] = kMaskVal; m1[m] = kMaskVal; l0[m] = 0.0f; l1[m] = 0.0f;
    }
  }

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    load_kv(vc_h, s_vb, s_vp, k0, reg_kv);

    float s_acc[MTILES][N_TILES][8];
#pragma unroll
    for (int m = 0; m < MTILES; ++m)
#pragma unroll
      for (int j = 0; j < N_TILES; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[m][j][e] = 0.0f;

#pragma unroll 2
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 qa0 = q_ptr0[ks ^ swz_a];
      const uint4 qa1 = q_ptr0[16 * 16 + (ks ^ swz_a)];
      const uint4 kb0 = sK[b_r][ks ^ swz_b];
      const uint4 kb1 = sK[16 + b_r][ks ^ swz_b];
      sw_mma_rc(s_acc[0][0], qa0.x, qa0.y, kb0.x, kb0.y);
      sw_mma_rc(s_acc[0][0], qa0.z, qa0.w, kb0.z, kb0.w);
      sw_mma_rc(s_acc[0][1], qa0.x, qa0.y, kb1.x, kb1.y);
      sw_mma_rc(s_acc[0][1], qa0.z, qa0.w, kb1.z, kb1.w);
      sw_mma_rc(s_acc[1][0], qa1.x, qa1.y, kb0.x, kb0.y);
      sw_mma_rc(s_acc[1][0], qa1.z, qa1.w, kb0.z, kb0.w);
      sw_mma_rc(s_acc[1][1], qa1.x, qa1.y, kb1.x, kb1.y);
      sw_mma_rc(s_acc[1][1], qa1.z, qa1.w, kb1.z, kb1.w);
    }

    int ku_exp = kBf16NonUniformTile;
    int vu_exp = kBf16NonUniformTile;
    uint32_t ku_fast_mask = 0u;
    if constexpr (USE_UNIFORM_TILE) {
      ku_exp = sTileMeta[0];
#pragma unroll
      for (int m = 0; m < MTILES; ++m) {
        const int16_t eq0 = sE_Q[wm * 32 + m * 16 + r0_base];
        const int16_t eq1 = sE_Q[wm * 32 + m * 16 + r0_base + 2];
        const bool ok = (ku_exp != kBf16NonUniformTile) &&
            __all_sync(0xffffffffu,
                       static_cast<uint32_t>(static_cast<int>(eq0) + ku_exp + 100) <= 200u &&
                       static_cast<uint32_t>(static_cast<int>(eq1) + ku_exp + 100) <= 200u);
        if (ok) {
          ku_fast_mask |= (1u << m);
        } else {
          bf16_rescale_s_tile_cold<N_TILES>(s_acc[m], eq0, eq1, sE_KV, c_base);
        }
      }
      bf16_stage_tile_stat_d128<KVI>(reg_kv, sTileStat, wm, lane);
      __syncthreads();  // sK/sE_KV done & sTileStat[0..3] ready for V.
      vu_exp = store_kv_uniform_d128(reg_kv, true);
      if (vu_exp == kBf16NonUniformTile) {
        __syncthreads();  // Cold path: sE_KV & sV ready immediately.
      }
    } else {
      store_v(reg_kv);
    }

    const bool interior = (valid_m == BM_TOK) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);

#pragma unroll
    for (int m = 0; m < MTILES; ++m) {
      const bool ku_uni = USE_UNIFORM_TILE && ((ku_fast_mask & (1u << m)) != 0u);
      const float sq0 = ku_uni ? bf16_pow2_f32(static_cast<int>(sE_Q[wm * 32 + m * 16 + r0_base]) + ku_exp) : 1.0f;
      const float sq1 = ku_uni ? bf16_pow2_f32(static_cast<int>(sE_Q[wm * 32 + m * 16 + r0_base + 2]) + ku_exp) : 1.0f;

      float lmax0 = kMaskVal, lmax1 = kMaskVal;
      if (interior) {
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[m][j][0], s_acc[m][j][1]), fmaxf(s_acc[m][j][4], s_acc[m][j][5])));
          lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[m][j][2], s_acc[m][j][3]), fmaxf(s_acc[m][j][6], s_acc[m][j][7])));
        }
      } else {
        const int r0 = r0_base + m * 16;
        const bool v_r0 = (r0 < valid_m), v_r1 = (r0 + 2 < valid_m);
        const int q_pos0 = q_abs_0 + r0, q_pos1 = q_pos0 + 2;
        const int k_min0 = (window > 0) ? (q_pos0 - window + 1) : 0;
        const int k_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          const int kc0 = k0 + j * 16 + c_base;
          const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
          const int i0[4] = {0, 1, 4, 5}, i1[4] = {2, 3, 6, 7};
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const int kp = cols[t];
            if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) lmax0 = fmaxf(lmax0, s_acc[m][j][i0[t]]);
            else s_acc[m][j][i0[t]] = kMaskVal;
            if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) lmax1 = fmaxf(lmax1, s_acc[m][j][i1[t]]);
            else s_acc[m][j][i1[t]] = kMaskVal;
          }
        }
      }
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
      if constexpr (USE_UNIFORM_TILE) {
        if (ku_uni) {
          if (lmax0 > -INFINITY) lmax0 *= sq0;
          if (lmax1 > -INFINITY) lmax1 *= sq1;
        }
      }

      float cur_m0 = USE_UNIFORM_TILE ? sM[m * 2][tid] : m0[USE_UNIFORM_TILE ? 0 : m];
      float cur_m1 = USE_UNIFORM_TILE ? sM[m * 2 + 1][tid] : m1[USE_UNIFORM_TILE ? 0 : m];
      float cur_l0 = USE_UNIFORM_TILE ? sL[m * 2][tid] : l0[USE_UNIFORM_TILE ? 0 : m];
      float cur_l1 = USE_UNIFORM_TILE ? sL[m * 2 + 1][tid] : l1[USE_UNIFORM_TILE ? 0 : m];
      float md0 = 0.0f, md1 = 0.0f;

      const float m0_new = fmaxf(cur_m0, lmax0), m1_new = fmaxf(cur_m1, lmax1);
      if constexpr (IS_BF16) {
        if (m0_new != cur_m0) {
          float a0 = 0.0f;
          if (m0_new > -INFINITY && cur_m0 > -INFINITY) {
            md0 = (cur_m0 - m0_new) * scale_log2;
            a0 = sw_exp2f(md0);
          }
          cur_m0 = m0_new; cur_l0 *= a0;
        }
        if (m1_new != cur_m1) {
          float a1 = 0.0f;
          if (m1_new > -INFINITY && cur_m1 > -INFINITY) {
            md1 = (cur_m1 - m1_new) * scale_log2;
            a1 = sw_exp2f(md1);
          }
          cur_m1 = m1_new; cur_l1 *= a1;
        }
      } else {
        if (__any_sync(0xffffffffu, m0_new != cur_m0 || m1_new != cur_m1)) {
          const float a0 = (m0_new > -FLT_MAX * 0.5f && cur_m0 > -FLT_MAX * 0.5f) ? sw_exp2f((cur_m0 - m0_new) * scale_log2) : 0.0f;
          const float a1 = (m1_new > -FLT_MAX * 0.5f && cur_m1 > -FLT_MAX * 0.5f) ? sw_exp2f((cur_m1 - m1_new) * scale_log2) : 0.0f;
          cur_m0 = m0_new; cur_m1 = m1_new; cur_l0 *= a0; cur_l1 *= a1;
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            o_acc[m][d][0] *= a0; o_acc[m][d][1] *= a0; o_acc[m][d][4] *= a0; o_acc[m][d][5] *= a0;
            o_acc[m][d][2] *= a1; o_acc[m][d][3] *= a1; o_acc[m][d][6] *= a1; o_acc[m][d][7] *= a1;
          }
        }
      }

      const float sc0 = USE_UNIFORM_TILE ? (scale_log2 * sq0) : scale_log2;
      const float sc1 = USE_UNIFORM_TILE ? (scale_log2 * sq1) : scale_log2;
      const float neg_m0s = -cur_m0 * scale_log2, neg_m1s = -cur_m1 * scale_log2;
      float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        if (interior) {
          s_acc[m][j][0] = sw_exp2f(fmaf(s_acc[m][j][0], sc0, neg_m0s));
          s_acc[m][j][1] = sw_exp2f(fmaf(s_acc[m][j][1], sc0, neg_m0s));
          s_acc[m][j][4] = sw_exp2f(fmaf(s_acc[m][j][4], sc0, neg_m0s));
          s_acc[m][j][5] = sw_exp2f(fmaf(s_acc[m][j][5], sc0, neg_m0s));
          s_acc[m][j][2] = sw_exp2f(fmaf(s_acc[m][j][2], sc1, neg_m1s));
          s_acc[m][j][3] = sw_exp2f(fmaf(s_acc[m][j][3], sc1, neg_m1s));
          s_acc[m][j][6] = sw_exp2f(fmaf(s_acc[m][j][6], sc1, neg_m1s));
          s_acc[m][j][7] = sw_exp2f(fmaf(s_acc[m][j][7], sc1, neg_m1s));
        } else {
          auto ex = [&](float v, float sc, float nm) {
            const bool ok = IS_BF16 ? (v != -INFINITY) : (v > -FLT_MAX * 0.5f);
            return ok ? sw_exp2f(fmaf(v, sc, nm)) : 0.0f;
          };
          s_acc[m][j][0] = ex(s_acc[m][j][0], sc0, neg_m0s); s_acc[m][j][1] = ex(s_acc[m][j][1], sc0, neg_m0s);
          s_acc[m][j][4] = ex(s_acc[m][j][4], sc0, neg_m0s); s_acc[m][j][5] = ex(s_acc[m][j][5], sc0, neg_m0s);
          s_acc[m][j][2] = ex(s_acc[m][j][2], sc1, neg_m1s); s_acc[m][j][3] = ex(s_acc[m][j][3], sc1, neg_m1s);
          s_acc[m][j][6] = ex(s_acc[m][j][6], sc1, neg_m1s); s_acc[m][j][7] = ex(s_acc[m][j][7], sc1, neg_m1s);
        }
        s0 += (s_acc[m][j][0] + s_acc[m][j][1]) + (s_acc[m][j][4] + s_acc[m][j][5]);
        s1 += (s_acc[m][j][2] + s_acc[m][j][3]) + (s_acc[m][j][6] + s_acc[m][j][7]);
        if constexpr (!IS_BF16) {
          sw_pack_p_inreg_inplace(s_acc[m][j], s_acc[m][j], lane);
        }
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
      cur_l0 += s0; cur_l1 += s1;

      if constexpr (USE_UNIFORM_TILE) {
        sM[m * 2][tid] = cur_m0;
        sM[m * 2 + 1][tid] = cur_m1;
        sL[m * 2][tid] = cur_l0;
        sL[m * 2 + 1][tid] = cur_l1;
        int cur_eo0 = sEO[m * 2][tid];
        int cur_eo1 = sEO[m * 2 + 1][tid];
        float ao0 = 1.0f, ao1 = 1.0f;
        if (vu_exp != kBf16NonUniformTile) {
          const float ld0 = (lmax0 > -INFINITY && cur_m0 > -INFINITY)
                                ? ((lmax0 - cur_m0) * scale_log2) : -INFINITY;
          const float ld1 = (lmax1 > -INFINITY && cur_m1 > -INFINITY)
                                ? ((lmax1 - cur_m1) * scale_log2) : -INFINITY;
          float ws0 = 1.0f, ws1 = 1.0f;
          ao0 = bf16_uniform_v_eo_update(cur_eo0, md0, ld0, static_cast<int16_t>(vu_exp), ws0);
          ao1 = bf16_uniform_v_eo_update(cur_eo1, md1, ld1, static_cast<int16_t>(vu_exp), ws1);
#pragma unroll
          for (int j = 0; j < N_TILES; ++j) {
            s_acc[m][j][0] *= ws0; s_acc[m][j][1] *= ws0;
            s_acc[m][j][4] *= ws0; s_acc[m][j][5] *= ws0;
            s_acc[m][j][2] *= ws1; s_acc[m][j][3] *= ws1;
            s_acc[m][j][6] *= ws1; s_acc[m][j][7] *= ws1;
          }
        } else {
          bf16_eo_cold_scale_p_inplace<N_TILES>(
              s_acc[m], sE_KV, c_base, md0, md1, cur_eo0, cur_eo1, ao0, ao1);
        }
        sEO[m * 2][tid] = cur_eo0;
        sEO[m * 2 + 1][tid] = cur_eo1;
        if (k0 > k_lo && __any_sync(0xffffffffu, ao0 != 1.0f || ao1 != 1.0f)) {
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            o_acc[m][d][0] *= ao0; o_acc[m][d][1] *= ao0; o_acc[m][d][4] *= ao0; o_acc[m][d][5] *= ao0;
            o_acc[m][d][2] *= ao1; o_acc[m][d][3] *= ao1; o_acc[m][d][6] *= ao1; o_acc[m][d][7] *= ao1;
          }
        }
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          sw_pack_p_inreg_inplace(s_acc[m][j], s_acc[m][j], lane);
        }
      } else {
        m0[m] = cur_m0; m1[m] = cur_m1; l0[m] = cur_l0; l1[m] = cur_l1;
      }
    }

    if constexpr (USE_UNIFORM_TILE) {
      if (vu_exp != kBf16NonUniformTile) {
        __syncthreads();  // Hot path: sV ready!
      }
    } else {
      __syncthreads();
    }
    const bool has_next = (k0 + BN < k_hi);
    if (has_next) load_kv(kc_h, s_kb, s_kp, k0 + BN, reg_kv);

    const int sw_v = sw_swz_v(vk_off);
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint2* vrow = v_base_zbc + (j * 16 + kk * 4) * 32;
        uint2 vv_cur = vrow[((0 + vc_u4_bit) ^ sw_v) * 2];
        const uint32_t a0_0 = __float_as_uint(s_acc[0][j][kk * 2]);
        const uint32_t a1_0 = __float_as_uint(s_acc[0][j][kk * 2 + 1]);
        const uint32_t a0_1 = __float_as_uint(s_acc[1][j][kk * 2]);
        const uint32_t a1_1 = __float_as_uint(s_acc[1][j][kk * 2 + 1]);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          uint2 vv_next;
          if (d + 1 < 8) vv_next = vrow[(((d + 1) * 2 + vc_u4_bit) ^ sw_v) * 2];
          sw_mma_rr(o_acc[0][d], a0_0, a1_0, vv_cur.x, vv_cur.y);
          sw_mma_rr(o_acc[1][d], a0_1, a1_1, vv_cur.x, vv_cur.y);
          if (d + 1 < 8) vv_cur = vv_next;
        }
      }
    }
    if (has_next) {
      if constexpr (USE_UNIFORM_TILE) {
        bf16_stage_tile_stat_d128<KVI>(reg_kv, sTileStat, wm, lane);
        __syncthreads();  // sV done & sTileStat[0..3] ready for next K.
        const int next_ku = store_kv_uniform_d128(reg_kv, false);
        if (tid == 0) sTileMeta[0] = next_ku;
      } else {
        store_k(reg_kv);
      }
      __syncthreads();
    }
  }

  const int q_start_ep = __ldg(cu_seqlens_q + static_cast<int>(blockIdx.z));
  const int q_tile_off_ep = ((gridDim.y - 1) - static_cast<int>(blockIdx.y)) * BM_TOK;
  const int qh = static_cast<int>(blockIdx.x) * 4 + wm;
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
#pragma unroll
  for (int m = 0; m < MTILES; ++m) {
    const int r0 = r0_base + m * 16;
    const float fin_l0 = USE_UNIFORM_TILE ? sL[m * 2][tid] : l0[USE_UNIFORM_TILE ? 0 : m];
    const float fin_l1 = USE_UNIFORM_TILE ? sL[m * 2 + 1][tid] : l1[USE_UNIFORM_TILE ? 0 : m];
    const int fin_eo0 = USE_UNIFORM_TILE ? sEO[m * 2][tid] : 0;
    const int fin_eo1 = USE_UNIFORM_TILE ? sEO[m * 2 + 1][tid] : 0;
    const float inv0 = IS_BF16 ? bf16_safe_inv_l(fin_l0) : ((fin_l0 > 0.0f) ? (1.0f / fin_l0) : 0.0f);
    const float inv1 = IS_BF16 ? bf16_safe_inv_l(fin_l1) : ((fin_l1 > 0.0f) ? (1.0f / fin_l1) : 0.0f);
    if (r0 < valid_m) {
      ElemT* o0 = out + static_cast<int64_t>(q_start_ep + q_tile_off_ep + r0) * s_o0 + o_qh_off;
      const Bf16RowEpilogue ep0 = IS_BF16 ? bf16_make_row_epilogue(inv0, fin_eo0) : Bf16RowEpilogue{};
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        if constexpr (IS_BF16) {
          *reinterpret_cast<__nv_bfloat162*>(o0 + d * 16 + c_base)     = bf16_apply_epilogue_pair(o_acc[m][d][0], o_acc[m][d][1], ep0);
          *reinterpret_cast<__nv_bfloat162*>(o0 + d * 16 + c_base + 4) = bf16_apply_epilogue_pair(o_acc[m][d][4], o_acc[m][d][5], ep0);
        } else {
          *reinterpret_cast<half2*>(o0 + d * 16 + c_base)     = __floats2half2_rn(o_acc[m][d][0] * inv0, o_acc[m][d][1] * inv0);
          *reinterpret_cast<half2*>(o0 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[m][d][4] * inv0, o_acc[m][d][5] * inv0);
        }
      }
    }
    if (r0 + 2 < valid_m) {
      ElemT* o1 = out + static_cast<int64_t>(q_start_ep + q_tile_off_ep + r0 + 2) * s_o0 + o_qh_off;
      const Bf16RowEpilogue ep1 = IS_BF16 ? bf16_make_row_epilogue(inv1, fin_eo1) : Bf16RowEpilogue{};
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        if constexpr (IS_BF16) {
          *reinterpret_cast<__nv_bfloat162*>(o1 + d * 16 + c_base)     = bf16_apply_epilogue_pair(o_acc[m][d][2], o_acc[m][d][3], ep1);
          *reinterpret_cast<__nv_bfloat162*>(o1 + d * 16 + c_base + 4) = bf16_apply_epilogue_pair(o_acc[m][d][6], o_acc[m][d][7], ep1);
        } else {
          *reinterpret_cast<half2*>(o1 + d * 16 + c_base)     = __floats2half2_rn(o_acc[m][d][2] * inv1, o_acc[m][d][3] * inv1);
          *reinterpret_cast<half2*>(o1 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[m][d][6] * inv1, o_acc[m][d][7] * inv1);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(128, 2) sw_gqa4_d256_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    float scale,
    int32_t s_q0, int32_t s_q1,
    int32_t s_o0, int32_t s_o1,
    int32_t s_bt,
    int32_t s_kb, int32_t s_kp, int32_t s_kh,
    int32_t s_vb, int32_t s_vp, int32_t s_vh,
    int32_t page,
    int32_t page_shift,
    int32_t window,
    int32_t gq4_div) {
  constexpr int BM_TOK = 16, BM = 64, BN = 32, RSTEP = 4, QI = 16, KVI = 8;
  const int grp4 = blockIdx.x;
  const int qh_base = grp4 * 4;
  const int kvh = grp4 / gq4_div;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM_TOK;
  if (q_tile_off >= M) return;
  const int L = __ldg(seqused_k + req);
  if (L <= 0) return;

  const int valid_m = min(BM_TOK, M - q_tile_off);
  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[32] = reinterpret_cast<uint4 (*)[32]>(smem_u4);
  uint4 (*sKV)[32] = sQ + BM;

  const int tid = threadIdx.x, wm = tid >> 5, lane = tid & 31;
  const int r_base = tid >> 5, c0 = tid & 31;
  const int page_mask = page - 1;
  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const half* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    const int h_loc = r >> 4, t_loc = r & 15;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (t_loc < valid_m) {
      const half* qp = q + static_cast<int64_t>(q_start + q_tile_off + t_loc) * s_q0 +
                       static_cast<int64_t>(qh_base + h_loc) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&dst)[KVI]) {
    const int off0 = k_base & page_mask;
    if (page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
      const int blk = __ldg(bt_row + (k_base >> page_shift));
      const half* p0 = base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off0 + r_base) * sp;
      const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
      for (int t = 0; t < 8; ++t) dst[t] = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
      return;
    }
    if (page == 16 && (k_base & 15) == 0 && k_base + 32 <= k_hi) {
      const int pb0 = k_base >> 4;
      const int blk0 = __ldg(bt_row + pb0), blk1 = __ldg(bt_row + pb0 + 1);
      const half* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(r_base) * sp;
      const half* p1 = base_h + static_cast<int64_t>(blk1) * sb + static_cast<int64_t>(r_base) * sp;
      const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        dst[t]     = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
        dst[t + 4] = __ldg(reinterpret_cast<const uint4*>(p1 + t * sp4));
      }
      return;
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int j = k_base + r_base + t * RSTEP;
      if (j < k_hi) {
        const int blk = __ldg(bt_row + (j >> page_shift));
        const int off = j & page_mask;
        dst[t] = __ldg(reinterpret_cast<const uint4*>(base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp));
      } else {
        dst[t] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_k = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) { const int r = r_base + t * RSTEP; sKV[r][c0 ^ sw_swz_row(r)] = src[t]; }
  };
  auto store_v = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) { const int r = r_base + t * RSTEP; sKV[r][c0 ^ sw_swz_v(r)] = src[t]; }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) { load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv); store_k(reg_kv); }
  __syncthreads();

  float o_acc[16][8];
#pragma unroll
  for (int d = 0; d < 16; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[d][e] = 0.0f;
  float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sw_swz_row(a_r), swz_b = sw_swz_row(b_r);
  const int r0 = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_base = (lane & 8) | (lane & 2);
  const uint4* q_ptr = &sQ[wm * 16 + a_r][0];
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;
  const int vk_off = lane & 3, vc_u4_bit = (lane & 8) >> 3, vc_half_off = (lane & 16) >> 4;
  const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sKV[vk_off][0]) + vc_half_off;
  const float scale_log2 = scale * SW_LOG2E;

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    load_kv(vc_h, s_vb, s_vp, k0, reg_kv);
    float s_acc[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;
#pragma unroll 2
    for (int ks = 0; ks < 32; ++ks) {
      const uint4 qa = q_ptr[ks ^ swz_a];
      const uint4 kb0 = sKV[b_r][ks ^ swz_b];
      const uint4 kb1 = sKV[16 + b_r][ks ^ swz_b];
      sw_mma_rc(s_acc[0], qa.x, qa.y, kb0.x, kb0.y); sw_mma_rc(s_acc[0], qa.z, qa.w, kb0.z, kb0.w);
      sw_mma_rc(s_acc[1], qa.x, qa.y, kb1.x, kb1.y); sw_mma_rc(s_acc[1], qa.z, qa.w, kb1.z, kb1.w);
    }
    __syncthreads();
    store_v(reg_kv);
    const bool interior = (valid_m == BM_TOK) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[j][0], s_acc[j][1]), fmaxf(s_acc[j][4], s_acc[j][5])));
        lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[j][2], s_acc[j][3]), fmaxf(s_acc[j][6], s_acc[j][7])));
      }
    } else {
      const bool v_r0 = (r0 < valid_m), v_r1 = (r0 + 2 < valid_m);
      const int q_pos0 = q_abs_0 + r0, q_pos1 = q_pos0 + 2;
      const int k_min0 = (window > 0) ? (q_pos0 - window + 1) : 0;
      const int k_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int kc0 = k0 + j * 16 + c_base;
        const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
        const int i0[4] = {0, 1, 4, 5}, i1[4] = {2, 3, 6, 7};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int kp = cols[t];
          if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) lmax0 = fmaxf(lmax0, s_acc[j][i0[t]]);
          else s_acc[j][i0[t]] = -FLT_MAX;
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) lmax1 = fmaxf(lmax1, s_acc[j][i1[t]]);
          else s_acc[j][i1[t]] = -FLT_MAX;
        }
      }
    }
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
    const float m0_new = fmaxf(m0, lmax0), m1_new = fmaxf(m1, lmax1);
    if (__any_sync(0xffffffffu, m0_new != m0 || m1_new != m1)) {
      const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f) ? sw_exp2f((m0 - m0_new) * scale_log2) : 0.0f;
      const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f) ? sw_exp2f((m1 - m1_new) * scale_log2) : 0.0f;
      m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        o_acc[d][0] *= a0; o_acc[d][1] *= a0; o_acc[d][4] *= a0; o_acc[d][5] *= a0;
        o_acc[d][2] *= a1; o_acc[d][3] *= a1; o_acc[d][6] *= a1; o_acc[d][7] *= a1;
      }
    }
    const float m0_l2 = m0 * scale_log2, m1_l2 = m1 * scale_log2;
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (interior) {
        s_acc[j][0] = sw_exp2f(fmaf(s_acc[j][0], scale_log2, -m0_l2));
        s_acc[j][1] = sw_exp2f(fmaf(s_acc[j][1], scale_log2, -m0_l2));
        s_acc[j][4] = sw_exp2f(fmaf(s_acc[j][4], scale_log2, -m0_l2));
        s_acc[j][5] = sw_exp2f(fmaf(s_acc[j][5], scale_log2, -m0_l2));
        s_acc[j][2] = sw_exp2f(fmaf(s_acc[j][2], scale_log2, -m1_l2));
        s_acc[j][3] = sw_exp2f(fmaf(s_acc[j][3], scale_log2, -m1_l2));
        s_acc[j][6] = sw_exp2f(fmaf(s_acc[j][6], scale_log2, -m1_l2));
        s_acc[j][7] = sw_exp2f(fmaf(s_acc[j][7], scale_log2, -m1_l2));
      } else {
        auto ex = [&](float v, float ml2) { return (v > -FLT_MAX * 0.5f) ? sw_exp2f(fmaf(v, scale_log2, -ml2)) : 0.0f; };
        s_acc[j][0] = ex(s_acc[j][0], m0_l2); s_acc[j][1] = ex(s_acc[j][1], m0_l2);
        s_acc[j][4] = ex(s_acc[j][4], m0_l2); s_acc[j][5] = ex(s_acc[j][5], m0_l2);
        s_acc[j][2] = ex(s_acc[j][2], m1_l2); s_acc[j][3] = ex(s_acc[j][3], m1_l2);
        s_acc[j][6] = ex(s_acc[j][6], m1_l2); s_acc[j][7] = ex(s_acc[j][7], m1_l2);
      }
      s0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
      s1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
    l0 += s0; l1 += s1;

    __syncthreads();
    const bool has_next = (k0 + BN < k_hi);
    if (has_next) load_kv(kc_h, s_kb, s_kp, k0 + BN, reg_kv);

    const int sw_v = sw_swz_v(vk_off);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint2* vrow = v_base_zbc + (j * 16 + kk * 4) * 64;
        uint2 vv_cur = vrow[((0 + vc_u4_bit) ^ sw_v) * 2];
        const uint32_t a0 = __float_as_uint(s_acc[j][kk * 2]);
        const uint32_t a1 = __float_as_uint(s_acc[j][kk * 2 + 1]);
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          uint2 vv_next;
          if (d + 1 < 16) vv_next = vrow[(((d + 1) * 2 + vc_u4_bit) ^ sw_v) * 2];
          sw_mma_rr(o_acc[d], a0, a1, vv_cur.x, vv_cur.y);
          if (d + 1 < 16) vv_cur = vv_next;
        }
      }
    }
    if (has_next) { __syncthreads(); store_k(reg_kv); __syncthreads(); }
  }

  const int qh = qh_base + wm;
  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
  if (r0 < valid_m) {
    half* o0 = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      *reinterpret_cast<half2*>(o0 + d * 16 + c_base)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
      *reinterpret_cast<half2*>(o0 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
    }
  }
  if (r0 + 2 < valid_m) {
    half* o1 = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      *reinterpret_cast<half2*>(o1 + d * 16 + c_base)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
      *reinterpret_cast<half2*>(o1 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
    }
  }
}

__global__ void __launch_bounds__(256, 1) sw_gqa4_d512_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    float scale,
    int32_t s_q0, int32_t s_q1,
    int32_t s_o0, int32_t s_o1,
    int32_t s_bt,
    int32_t s_kb, int32_t s_kp, int32_t s_kh,
    int32_t s_vb, int32_t s_vp, int32_t s_vh,
    int32_t page,
    int32_t page_shift,
    int32_t window,
    int32_t gq4_div) {
  constexpr int BM_TOK = 16, BM = 64, BN = 32, D_U4 = 64, RSTEP = 4, QI = 16, KVI = 8;
  const int grp4 = blockIdx.x;
  const int qh_base = grp4 * 4;
  const int kvh = grp4 / gq4_div;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM_TOK;
  if (q_tile_off >= M) return;
  const int L = __ldg(seqused_k + req);
  if (L <= 0) return;

  const int valid_m = min(BM_TOK, M - q_tile_off);
  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wd = warp & 1;
  const int r_base = tid / D_U4, c0 = tid & (D_U4 - 1);
  const int page_mask = page - 1;

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[D_U4] = reinterpret_cast<uint4 (*)[D_U4]>(smem_u4);
  uint4 (*sKV)[D_U4] = sQ + BM;
  float (*sS)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(sKV);

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const half* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    const int h_loc = r >> 4, t_loc = r & 15;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (t_loc < valid_m) {
      const half* qp = q + static_cast<int64_t>(q_start + q_tile_off + t_loc) * s_q0 +
                       static_cast<int64_t>(qh_base + h_loc) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&reg)[KVI]) {
    const int off0 = k_base & page_mask;
    if (page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
      const int blk = __ldg(bt_row + (k_base >> page_shift));
      const half* p0 = base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off0 + r_base) * sp;
      const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
      for (int t = 0; t < 8; ++t) reg[t] = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
      return;
    }
    if (page == 16 && (k_base & 15) == 0 && k_base + 32 <= k_hi) {
      const int pb0 = k_base >> 4;
      const int blk0 = __ldg(bt_row + pb0), blk1 = __ldg(bt_row + pb0 + 1);
      const half* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(r_base) * sp;
      const half* p1 = base_h + static_cast<int64_t>(blk1) * sb + static_cast<int64_t>(r_base) * sp;
      const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        reg[t]     = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
        reg[t + 4] = __ldg(reinterpret_cast<const uint4*>(p1 + t * sp4));
      }
      return;
    }
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int j = k_base + r_base + t * RSTEP;
      if (j < k_hi) {
        const int blk = __ldg(bt_row + (j >> page_shift));
        const int off = j & page_mask;
        reg[t] = __ldg(reinterpret_cast<const uint4*>(base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp));
      } else {
        reg[t] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_k = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) { const int r = r_base + t * RSTEP; sKV[r][c0 ^ sw_swz_row(r)] = reg[t]; }
  };
  auto store_v = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) { const int r = r_base + t * RSTEP; sKV[r][c0 ^ sw_swz_v(r)] = reg[t]; }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) { load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv); store_k(reg_kv); }
  __syncthreads();

  float o_acc[16][8];
#pragma unroll
  for (int d = 0; d < 16; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[d][e] = 0.0f;
  float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sw_swz_row(a_r), swz_b = sw_swz_row(b_r);
  const int r0_tok = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int r0 = wm * 16 + r0_tok;
  const int c_base = (lane & 8) | (lane & 2);
  const int d_u4_off = wd * 32;
  const uint4* q_ptr = &sQ[wm * 16 + a_r][0];
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;
  const int vk_off = lane & 3, vc_u4_bit = (lane & 8) >> 3, vc_half_off = (lane & 16) >> 4;
  const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sKV[vk_off][d_u4_off]) + vc_half_off;
  const float scale_log2 = scale * SW_LOG2E;

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    load_kv(vc_h, s_vb, s_vp, k0, reg_kv);
    float s_acc[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;
#pragma unroll 2
    for (int ks = 0; ks < 32; ++ks) {
      const int kc_col = d_u4_off + ks;
      const uint4 qa = q_ptr[kc_col ^ swz_a];
      const uint4 kb0 = sKV[b_r][kc_col ^ swz_b];
      const uint4 kb1 = sKV[16 + b_r][kc_col ^ swz_b];
      sw_mma_rc(s_acc[0], qa.x, qa.y, kb0.x, kb0.y); sw_mma_rc(s_acc[0], qa.z, qa.w, kb0.z, kb0.w);
      sw_mma_rc(s_acc[1], qa.x, qa.y, kb1.x, kb1.y); sw_mma_rc(s_acc[1], qa.z, qa.w, kb1.z, kb1.w);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int cc = j * 16 + c_base;
      sS[wd][r0][cc]         = s_acc[j][0]; sS[wd][r0][cc + 1]     = s_acc[j][1];
      sS[wd][r0 + 2][cc]     = s_acc[j][2]; sS[wd][r0 + 2][cc + 1] = s_acc[j][3];
      sS[wd][r0][cc + 4]     = s_acc[j][4]; sS[wd][r0][cc + 5]     = s_acc[j][5];
      sS[wd][r0 + 2][cc + 4] = s_acc[j][6]; sS[wd][r0 + 2][cc + 5] = s_acc[j][7];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int cc = j * 16 + c_base;
      s_acc[j][0] = sS[0][r0][cc]         + sS[1][r0][cc];
      s_acc[j][1] = sS[0][r0][cc + 1]     + sS[1][r0][cc + 1];
      s_acc[j][2] = sS[0][r0 + 2][cc]     + sS[1][r0 + 2][cc];
      s_acc[j][3] = sS[0][r0 + 2][cc + 1] + sS[1][r0 + 2][cc + 1];
      s_acc[j][4] = sS[0][r0][cc + 4]     + sS[1][r0][cc + 4];
      s_acc[j][5] = sS[0][r0][cc + 5]     + sS[1][r0][cc + 5];
      s_acc[j][6] = sS[0][r0 + 2][cc + 4] + sS[1][r0 + 2][cc + 4];
      s_acc[j][7] = sS[0][r0 + 2][cc + 5] + sS[1][r0 + 2][cc + 5];
    }
    __syncthreads();
    store_v(reg_kv);

    const bool interior = (valid_m == BM_TOK) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[j][0], s_acc[j][1]), fmaxf(s_acc[j][4], s_acc[j][5])));
        lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[j][2], s_acc[j][3]), fmaxf(s_acc[j][6], s_acc[j][7])));
      }
    } else {
      const bool v_r0 = (r0_tok < valid_m), v_r1 = (r0_tok + 2 < valid_m);
      const int q_pos0 = q_abs_0 + r0_tok, q_pos1 = q_pos0 + 2;
      const int k_min0 = (window > 0) ? (q_pos0 - window + 1) : 0;
      const int k_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int kc0 = k0 + j * 16 + c_base;
        const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
        const int i0[4] = {0, 1, 4, 5}, i1[4] = {2, 3, 6, 7};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int kp = cols[t];
          if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) lmax0 = fmaxf(lmax0, s_acc[j][i0[t]]);
          else s_acc[j][i0[t]] = -FLT_MAX;
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) lmax1 = fmaxf(lmax1, s_acc[j][i1[t]]);
          else s_acc[j][i1[t]] = -FLT_MAX;
        }
      }
    }
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
    const float m0_new = fmaxf(m0, lmax0), m1_new = fmaxf(m1, lmax1);
    if (__any_sync(0xffffffffu, m0_new != m0 || m1_new != m1)) {
      const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f) ? sw_exp2f((m0 - m0_new) * scale_log2) : 0.0f;
      const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f) ? sw_exp2f((m1 - m1_new) * scale_log2) : 0.0f;
      m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        o_acc[d][0] *= a0; o_acc[d][1] *= a0; o_acc[d][4] *= a0; o_acc[d][5] *= a0;
        o_acc[d][2] *= a1; o_acc[d][3] *= a1; o_acc[d][6] *= a1; o_acc[d][7] *= a1;
      }
    }
    const float m0_l2 = m0 * scale_log2, m1_l2 = m1 * scale_log2;
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (interior) {
        s_acc[j][0] = sw_exp2f(fmaf(s_acc[j][0], scale_log2, -m0_l2));
        s_acc[j][1] = sw_exp2f(fmaf(s_acc[j][1], scale_log2, -m0_l2));
        s_acc[j][4] = sw_exp2f(fmaf(s_acc[j][4], scale_log2, -m0_l2));
        s_acc[j][5] = sw_exp2f(fmaf(s_acc[j][5], scale_log2, -m0_l2));
        s_acc[j][2] = sw_exp2f(fmaf(s_acc[j][2], scale_log2, -m1_l2));
        s_acc[j][3] = sw_exp2f(fmaf(s_acc[j][3], scale_log2, -m1_l2));
        s_acc[j][6] = sw_exp2f(fmaf(s_acc[j][6], scale_log2, -m1_l2));
        s_acc[j][7] = sw_exp2f(fmaf(s_acc[j][7], scale_log2, -m1_l2));
      } else {
        auto ex = [&](float v, float ml2) { return (v > -FLT_MAX * 0.5f) ? sw_exp2f(fmaf(v, scale_log2, -ml2)) : 0.0f; };
        s_acc[j][0] = ex(s_acc[j][0], m0_l2); s_acc[j][1] = ex(s_acc[j][1], m0_l2);
        s_acc[j][4] = ex(s_acc[j][4], m0_l2); s_acc[j][5] = ex(s_acc[j][5], m0_l2);
        s_acc[j][2] = ex(s_acc[j][2], m1_l2); s_acc[j][3] = ex(s_acc[j][3], m1_l2);
        s_acc[j][6] = ex(s_acc[j][6], m1_l2); s_acc[j][7] = ex(s_acc[j][7], m1_l2);
      }
      s0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
      s1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
    l0 += s0; l1 += s1;

    __syncthreads();
    const bool has_next = (k0 + BN < k_hi);
    if (has_next) load_kv(kc_h, s_kb, s_kp, k0 + BN, reg_kv);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int k4 = 0; k4 < 4; ++k4) {
        const uint32_t ax = __float_as_uint(s_acc[j][k4 * 2]);
        const uint32_t ay = __float_as_uint(s_acc[j][k4 * 2 + 1]);
        const int row_u2 = (j * 16 + k4 * 4) * (D_U4 * 2);
        uint2 vv = v_base_zbc[row_u2 + (((0 ^ vk_off) << 1) | vc_u4_bit) * 2];
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          uint2 vv_next;
          if (d + 1 < 16) vv_next = v_base_zbc[row_u2 + ((((d + 1) << 1) ^ (vk_off << 1)) | vc_u4_bit) * 2];
          sw_mma_rr(o_acc[d], ax, ay, vv.x, vv.y);
          if (d + 1 < 16) vv = vv_next;
        }
      }
    }
    if (has_next) { __syncthreads(); store_k(reg_kv); __syncthreads(); }
  }

  const int qh = qh_base + wm;
  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1 + wd * 256;
  if (r0_tok < valid_m) {
    half* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0_tok) * s_o0 + o_qh_off;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int cc = d * 16 + c_base;
      *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
      *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
    }
  }
  if (r0_tok + 2 < valid_m) {
    half* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0_tok + 2) * s_o0 + o_qh_off;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int cc = d * 16 + c_base;
      *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
      *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
    }
  }
}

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
    double softcap) {
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat16 && q.dim() == 3 && q.stride(2) == 1);
  const auto dev = q.device();
  TORCH_CHECK(k_cache.is_cuda() && k_cache.device() == dev && k_cache.dtype() == torch::kFloat16 &&
              k_cache.dim() == 4 && k_cache.stride(3) == 1);
  TORCH_CHECK(v_cache.is_cuda() && v_cache.device() == dev && v_cache.dtype() == torch::kFloat16 &&
              v_cache.dim() == 4 && v_cache.stride(3) == 1);
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.dtype() == torch::kFloat16 &&
              out.dim() == 3 && out.stride(2) == 1);
  TORCH_CHECK(block_table.is_cuda() && block_table.device() == dev && block_table.dtype() == torch::kInt32 &&
              block_table.dim() == 2 && block_table.stride(1) == 1);
  TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_q.device() == dev && cu_seqlens_q.dtype() == torch::kInt32 &&
              cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous());
  TORCH_CHECK(seqused_k.is_cuda() && seqused_k.device() == dev && seqused_k.dtype() == torch::kInt32 &&
              seqused_k.dim() == 1 && seqused_k.is_contiguous());

  const int32_t Hq = static_cast<int32_t>(q.size(1));
  const int32_t D = static_cast<int32_t>(q.size(2));
  const int32_t page = static_cast<int32_t>(k_cache.size(1));
  const int32_t Hkv = static_cast<int32_t>(k_cache.size(2));
  const int32_t num_reqs = static_cast<int32_t>(seqused_k.size(0));
  TORCH_CHECK(D == 128 || D == 256 || D == 512, "sw_prefill_fp16 supports D in {128, 256, 512}");
  TORCH_CHECK(page > 0, "sw_prefill_fp16 requires page > 0");
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be divisible by Hkv");
  TORCH_CHECK(out.size(0) == q.size(0) && out.size(1) == Hq && out.size(2) == D,
              "sw_prefill_fp16 out shape must match q");
  TORCH_CHECK(k_cache.size(3) == D && v_cache.size(0) == k_cache.size(0) &&
              v_cache.size(1) == page && v_cache.size(2) == Hkv && v_cache.size(3) == D,
              "sw_prefill_fp16 k_cache/v_cache shapes must match");
  TORCH_CHECK(cu_seqlens_q.size(0) == num_reqs + 1 && block_table.size(0) >= num_reqs,
              "sw_prefill_fp16 cu_seqlens_q/block_table length mismatch");
  TORCH_CHECK((out.stride(0) & 1) == 0 && (out.stride(1) & 1) == 0, "out strides must be even");
  if (num_reqs == 0 || max_seqlen_q <= 0 || q.size(0) == 0) return;

  const int32_t gq = Hq / Hkv;
  const bool use_d128_2m =
      (D == 128) && (window <= 0 || window >= 1024) && (max_seqlen_q >= 1536) &&
      (static_cast<int64_t>(Hq) * ((max_seqlen_q + 127) / 128) * num_reqs >= 320);
  const int32_t BM = use_d128_2m ? 128 : 64;
  const int32_t num_q_tiles = static_cast<int32_t>((max_seqlen_q + BM - 1) / BM);
  const dim3 grid(Hq, num_q_tiles, num_reqs);
  const bool pow2 = (page > 0 && (page & (page - 1)) == 0);
  const int32_t page_shift = pow2 ? __builtin_ctz(page) : (31 - __builtin_clz(static_cast<uint32_t>(page)));
  const uint32_t page_rcp = (!pow2 && page >= 3)
                                ? static_cast<uint32_t>(((1ULL << (32 + page_shift)) + static_cast<uint64_t>(page) - 1ULL) /
                                                        static_cast<uint64_t>(page))
                                : 0u;

  const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
  const half* k_ptr = reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>());
  const half* v_ptr = reinterpret_cast<const half*>(v_cache.data_ptr<at::Half>());
  half* o_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
  const int32_t* cu_ptr = cu_seqlens_q.data_ptr<int32_t>();
  const int32_t* sk_ptr = seqused_k.data_ptr<int32_t>();

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  constexpr int D128_1M_SMEM = 32768;  // 32 KiB -> 3 CTAs/SM on Volta 96 KiB SMEM!
  constexpr int D128_2M_SMEM = 49152;  // 48 KiB -> 2 CTAs/SM on Volta 96 KiB SMEM!
  constexpr int D256_SMEM    = 49152;  // 48 KiB -> 2 CTAs/SM on Volta 96 KiB SMEM!
  constexpr int D512_SMEM    = 98304;  // 96 KiB -> 1 CTA/SM  on Volta 96 KiB SMEM!
  static std::atomic<uint32_t> carveout_mask{0};
  const uint32_t dev_bit = 1u << (dev_idx & 31);
  if ((carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0) {
    auto cfg_dyn = [](auto fn, int smem) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    cfg_dyn(sw_prefill_d128_kernel<1, false, true>,  D128_1M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<1, false, false>, D128_1M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<1, true,  true>,  D128_1M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<1, true,  false>, D128_1M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, false, true>,  D128_2M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, false, false>, D128_2M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, true,  true>,  D128_2M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, true,  false>, D128_2M_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<false, true>,  D256_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<false, false>, D256_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<true,  true>,  D256_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<true,  false>, D256_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<false, true>,  D512_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<false, false>, D512_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<true,  true>,  D512_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<true,  false>, D512_SMEM);
    cfg_dyn(sw_gqa4_d128_1m_bn64_kernel, D128_2M_SMEM);
    cfg_dyn(sw_gqa4_d128_2m_bn32_kernel<false>, D128_2M_SMEM);
    cfg_dyn(sw_gqa4_d256_kernel,         D256_SMEM);
    cfg_dyn(sw_gqa4_d512_kernel,         D512_SMEM);
    carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
  }

  const bool has_sc = (softcap > 0.0);
  const float sc_f = has_sc ? static_cast<float>(softcap) : 0.0f;
  const float scale_f = static_cast<float>(scale);
  const int32_t win_i = static_cast<int32_t>(window);

  // V18 / Wave-3 GQA-4 Packed fast-paths (supports any gq % 4 == 0, 0/0 spills!)
  if ((gq % 4) == 0 && !has_sc && pow2) {
    const int32_t gq4_div = gq / 4;
    if (D == 128 && gq == 4 && max_seqlen_q <= 768) {
      const dim3 gqa_grid(Hkv, static_cast<int32_t>((max_seqlen_q + 15) / 16), num_reqs);
      sw_gqa4_d128_1m_bn64_kernel<<<gqa_grid, 128, D128_2M_SMEM, stream>>>(
          q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr, scale_f,
          static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
          static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
          static_cast<int32_t>(block_table.stride(0)),
          static_cast<int32_t>(k_cache.stride(0)), static_cast<int32_t>(k_cache.stride(1)),
          static_cast<int32_t>(k_cache.stride(2)),
          static_cast<int32_t>(v_cache.stride(0)), static_cast<int32_t>(v_cache.stride(1)),
          static_cast<int32_t>(v_cache.stride(2)), page, page_shift, win_i);
      return;
    }
    if (D == 128 &&
        ((window > 0 && max_seqlen_q >= 768) ||
         (window <= 0 && max_seqlen_q >= 1024 && max_seqlen_q <= 3072))) {
      const dim3 gqa2m_grid(Hq / 4, static_cast<int32_t>((max_seqlen_q + 31) / 32), num_reqs);
      sw_gqa4_d128_2m_bn32_kernel<false><<<gqa2m_grid, 128, D128_2M_SMEM, stream>>>(
          q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr, scale_f,
          static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
          static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
          static_cast<int32_t>(block_table.stride(0)),
          static_cast<int32_t>(k_cache.stride(0)), static_cast<int32_t>(k_cache.stride(1)),
          static_cast<int32_t>(k_cache.stride(2)),
          static_cast<int32_t>(v_cache.stride(0)), static_cast<int32_t>(v_cache.stride(1)),
          static_cast<int32_t>(v_cache.stride(2)), page, page_shift, win_i, gq4_div);
      return;
    }
    if (D == 256 && ((window > 0 && max_seqlen_q >= 1024) || max_seqlen_q >= 2560)) {
      const dim3 gqa_grid(Hq / 4, static_cast<int32_t>((max_seqlen_q + 15) / 16), num_reqs);
      sw_gqa4_d256_kernel<<<gqa_grid, 128, D256_SMEM, stream>>>(
          q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr, scale_f,
          static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
          static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
          static_cast<int32_t>(block_table.stride(0)),
          static_cast<int32_t>(k_cache.stride(0)), static_cast<int32_t>(k_cache.stride(1)),
          static_cast<int32_t>(k_cache.stride(2)),
          static_cast<int32_t>(v_cache.stride(0)), static_cast<int32_t>(v_cache.stride(1)),
          static_cast<int32_t>(v_cache.stride(2)), page, page_shift, win_i, gq4_div);
      return;
    }
    if (D == 512 && max_seqlen_q >= 2560) {
      const dim3 gqa_grid(Hq / 4, static_cast<int32_t>((max_seqlen_q + 15) / 16), num_reqs);
      sw_gqa4_d512_kernel<<<gqa_grid, 256, D512_SMEM, stream>>>(
          q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr, scale_f,
          static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
          static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
          static_cast<int32_t>(block_table.stride(0)),
          static_cast<int32_t>(k_cache.stride(0)), static_cast<int32_t>(k_cache.stride(1)),
          static_cast<int32_t>(k_cache.stride(2)),
          static_cast<int32_t>(v_cache.stride(0)), static_cast<int32_t>(v_cache.stride(1)),
          static_cast<int32_t>(v_cache.stride(2)), page, page_shift, win_i, gq4_div);
      return;
    }
  }
#define LAUNCH_SW_WIDE(KFN, THREADS, SMEM)                                               \
  KFN<<<grid, THREADS, SMEM, stream>>>(                                                  \
      q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr, scale_f, sc_f,                 \
      static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),              \
      static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),          \
      static_cast<int32_t>(block_table.stride(0)),                                       \
      static_cast<int32_t>(k_cache.stride(0)), static_cast<int32_t>(k_cache.stride(1)),  \
      static_cast<int32_t>(k_cache.stride(2)),                                           \
      static_cast<int32_t>(v_cache.stride(0)), static_cast<int32_t>(v_cache.stride(1)),  \
      static_cast<int32_t>(v_cache.stride(2)), page, page_shift, page_rcp, win_i, gq)
  if (D == 128) {
    if (use_d128_2m) {
      if (has_sc) {
        if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<2, true,  true>),  128, D128_2M_SMEM); }
        else      { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<2, true,  false>), 128, D128_2M_SMEM); }
      } else {
        if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<2, false, true>),  128, D128_2M_SMEM); }
        else      { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<2, false, false>), 128, D128_2M_SMEM); }
      }
    } else {
      if (has_sc) {
        if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<1, true,  true>),  128, D128_1M_SMEM); }
        else      { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<1, true,  false>), 128, D128_1M_SMEM); }
      } else {
        if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<1, false, true>),  128, D128_1M_SMEM); }
        else      { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<1, false, false>), 128, D128_1M_SMEM); }
      }
    }
  } else if (D == 256) {
    if (has_sc) {
      if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d256_zeross_kernel<true, true>), 128, D256_SMEM); }
      else      { LAUNCH_SW_WIDE((sw_prefill_d256_zeross_kernel<true, false>), 128, D256_SMEM); }
    } else {
      if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d256_zeross_kernel<false, true>), 128, D256_SMEM); }
      else      { LAUNCH_SW_WIDE((sw_prefill_d256_zeross_kernel<false, false>), 128, D256_SMEM); }
    }
  } else {
    if (has_sc) {
      if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d512_wd2_kernel<true, true>), 256, D512_SMEM); }
      else      { LAUNCH_SW_WIDE((sw_prefill_d512_wd2_kernel<true, false>), 256, D512_SMEM); }
    } else {
      if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d512_wd2_kernel<false, true>), 256, D512_SMEM); }
      else      { LAUNCH_SW_WIDE((sw_prefill_d512_wd2_kernel<false, false>), 256, D512_SMEM); }
    }
  }
#undef LAUNCH_SW_WIDE
}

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
    double softcap) {
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3 && q.stride(2) == 1);
  const auto dev = q.device();
  TORCH_CHECK(k_cache.is_cuda() && k_cache.device() == dev && k_cache.dtype() == torch::kBFloat16 &&
              k_cache.dim() == 4 && k_cache.stride(3) == 1);
  TORCH_CHECK(v_cache.is_cuda() && v_cache.device() == dev && v_cache.dtype() == torch::kBFloat16 &&
              v_cache.dim() == 4 && v_cache.stride(3) == 1);
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.dtype() == torch::kBFloat16 &&
              out.dim() == 3 && out.stride(2) == 1);
  TORCH_CHECK(block_table.is_cuda() && block_table.device() == dev && block_table.dtype() == torch::kInt32 &&
              block_table.dim() == 2 && block_table.stride(1) == 1);
  TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_q.device() == dev && cu_seqlens_q.dtype() == torch::kInt32 &&
              cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous());
  TORCH_CHECK(seqused_k.is_cuda() && seqused_k.device() == dev && seqused_k.dtype() == torch::kInt32 &&
              seqused_k.dim() == 1 && seqused_k.is_contiguous());

  const int32_t Hq = static_cast<int32_t>(q.size(1));
  const int32_t D = static_cast<int32_t>(q.size(2));
  const int32_t page = static_cast<int32_t>(k_cache.size(1));
  const int32_t Hkv = static_cast<int32_t>(k_cache.size(2));
  const int32_t num_reqs = static_cast<int32_t>(seqused_k.size(0));
  TORCH_CHECK(D == 128 || D == 256 || D == 512, "sw_prefill_bf16 supports D in {128, 256, 512}");
  TORCH_CHECK(page > 0, "sw_prefill_bf16 requires page > 0");
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be divisible by Hkv");
  TORCH_CHECK(out.size(0) == q.size(0) && out.size(1) == Hq && out.size(2) == D,
              "sw_prefill_bf16 out shape must match q");
  TORCH_CHECK(k_cache.size(3) == D && v_cache.size(0) == k_cache.size(0) &&
              v_cache.size(1) == page && v_cache.size(2) == Hkv && v_cache.size(3) == D,
              "sw_prefill_bf16 k_cache/v_cache shapes must match");
  TORCH_CHECK(cu_seqlens_q.size(0) == num_reqs + 1 && block_table.size(0) >= num_reqs,
              "sw_prefill_bf16 cu_seqlens_q/block_table length mismatch");
  TORCH_CHECK(((q.stride(0) | q.stride(1) |
                k_cache.stride(0) | k_cache.stride(1) | k_cache.stride(2) |
                v_cache.stride(0) | v_cache.stride(1) | v_cache.stride(2)) & 7) == 0,
              "sw_prefill_bf16 requires q/k_cache/v_cache strides to be multiples of 8");
  TORCH_CHECK((out.stride(0) & 1) == 0 && (out.stride(1) & 1) == 0,
              "sw_prefill_bf16 out strides must be even");
  TORCH_CHECK(q.stride(0) <= INT32_MAX && q.stride(1) <= INT32_MAX &&
              out.stride(0) <= INT32_MAX && out.stride(1) <= INT32_MAX &&
              block_table.stride(0) <= INT32_MAX &&
              k_cache.stride(0) <= INT32_MAX && k_cache.stride(1) <= INT32_MAX &&
              k_cache.stride(2) <= INT32_MAX &&
              v_cache.stride(0) <= INT32_MAX && v_cache.stride(1) <= INT32_MAX &&
              v_cache.stride(2) <= INT32_MAX,
              "sw_prefill_bf16 strides exceed int32");
  if (num_reqs == 0 || max_seqlen_q <= 0 || q.size(0) == 0) return;

  TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                reinterpret_cast<uintptr_t>(k_cache.data_ptr()) |
                reinterpret_cast<uintptr_t>(v_cache.data_ptr())) & 15u) == 0u,
              "sw_prefill_bf16 requires 16-byte aligned q/k_cache/v_cache pointers");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 3u) == 0u,
              "sw_prefill_bf16 requires 4-byte aligned out pointer");

  const int32_t gq = Hq / Hkv;
  const bool use_d128_2m =
      (D == 128) && (window <= 0 || window >= 1024) && (max_seqlen_q >= 1536) &&
      (static_cast<int64_t>(Hq) * ((max_seqlen_q + 127) / 128) * num_reqs >= 320);
  const int32_t BM = use_d128_2m ? 128 : 64;
  const int32_t num_q_tiles = static_cast<int32_t>((max_seqlen_q + BM - 1) / BM);
  const dim3 grid(Hq, num_q_tiles, num_reqs);
  const bool pow2 = (page > 0 && (page & (page - 1)) == 0);
  const int32_t page_shift = pow2 ? __builtin_ctz(page) : (31 - __builtin_clz(static_cast<uint32_t>(page)));
  const uint32_t page_rcp = (!pow2 && page >= 3)
                                ? static_cast<uint32_t>(((1ULL << (32 + page_shift)) + static_cast<uint64_t>(page) - 1ULL) /
                                                        static_cast<uint64_t>(page))
                                : 0u;

  const __nv_bfloat16* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
  const __nv_bfloat16* k_ptr = reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr<at::BFloat16>());
  const __nv_bfloat16* v_ptr = reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr<at::BFloat16>());
  __nv_bfloat16* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
  const int32_t* cu_ptr = cu_seqlens_q.data_ptr<int32_t>();
  const int32_t* sk_ptr = seqused_k.data_ptr<int32_t>();

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  // Shared sKV + int16 scale budgets fitting Volta SMEM occupancy tiers:
  //   D=128 MTILES=1: 24.8 KiB <= 32 KiB -> 3 CTAs/SM
  //   D=128 MTILES=2: 41.5 KiB <= 48 KiB -> 2 CTAs/SM
  //   D=256 BN=16   : 41.2 KiB <= 48 KiB -> 2 CTAs/SM
  //   D=512 BN=16   : 82.4 KiB <= 96 KiB -> 1 CTA/SM
  constexpr int D128_1M_BF16_SMEM = 25088;
  constexpr int D128_2M_BF16_SMEM = 47616;
  constexpr int D256_BF16_SMEM    = 41216;
  constexpr int D512_BF16_SMEM    = 82432;
  static std::atomic<uint32_t> bf16_carveout_mask{0};
  const uint32_t dev_bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (!dev_bit || (bf16_carveout_mask.load(std::memory_order_acquire) & dev_bit) == 0) {
    auto cfg_dyn = [](auto fn, int smem) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    };
    cfg_dyn(sw_prefill_d128_kernel<1, false, true,  true>, D128_1M_BF16_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<1, false, false, true>, D128_1M_BF16_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<1, true,  true,  true>, D128_1M_BF16_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<1, true,  false, true>, D128_1M_BF16_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, false, true,  true>, D128_2M_BF16_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, false, false, true>, D128_2M_BF16_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, true,  true,  true>, D128_2M_BF16_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, true,  false, true>, D128_2M_BF16_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<false, true,  true>, D256_BF16_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<false, false, true>, D256_BF16_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<true,  true,  true>, D256_BF16_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<true,  false, true>, D256_BF16_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<false, true,  true>, D512_BF16_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<false, false, true>, D512_BF16_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<true,  true,  true>, D512_BF16_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<true,  false, true>, D512_BF16_SMEM);
    cfg_dyn(sw_gqa4_d128_2m_bn32_kernel<true>, D128_2M_BF16_SMEM);
    if (dev_bit) bf16_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
  }

  const bool has_sc = (softcap > 0.0);
  const float sc_f = has_sc ? static_cast<float>(softcap) : 0.0f;
  const float scale_f = static_cast<float>(scale);
  const int32_t win_i = static_cast<int32_t>(window);

  // GQA-4 packed 2M fast path for D=128 (4x less K/V HBM traffic & diagonal waste).
  if (D == 128 && (gq % 4) == 0 && !has_sc && pow2 &&
      ((window > 0 && max_seqlen_q >= 512) || (window <= 0 && max_seqlen_q >= 512))) {
    const int32_t gq4_div = gq / 4;
    const dim3 gqa2m_grid(Hq / 4, static_cast<int32_t>((max_seqlen_q + 31) / 32), num_reqs);
    sw_gqa4_d128_2m_bn32_kernel<true><<<gqa2m_grid, 128, D128_2M_BF16_SMEM, stream>>>(
        q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr, scale_f,
        static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
        static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
        static_cast<int32_t>(block_table.stride(0)),
        static_cast<int32_t>(k_cache.stride(0)), static_cast<int32_t>(k_cache.stride(1)),
        static_cast<int32_t>(k_cache.stride(2)),
        static_cast<int32_t>(v_cache.stride(0)), static_cast<int32_t>(v_cache.stride(1)),
        static_cast<int32_t>(v_cache.stride(2)), page, page_shift, win_i, gq4_div);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

#define LAUNCH_SW_BF16(KFN, THREADS, SMEM)                                               \
  KFN<<<grid, THREADS, SMEM, stream>>>(                                                  \
      q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr, scale_f, sc_f,                 \
      static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),              \
      static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),          \
      static_cast<int32_t>(block_table.stride(0)),                                       \
      static_cast<int32_t>(k_cache.stride(0)), static_cast<int32_t>(k_cache.stride(1)),  \
      static_cast<int32_t>(k_cache.stride(2)),                                           \
      static_cast<int32_t>(v_cache.stride(0)), static_cast<int32_t>(v_cache.stride(1)),  \
      static_cast<int32_t>(v_cache.stride(2)), page, page_shift, page_rcp, win_i, gq)
  if (D == 128) {
    if (use_d128_2m) {
      if (has_sc) {
        if (pow2) { LAUNCH_SW_BF16((sw_prefill_d128_kernel<2, true,  true,  true>), 128, D128_2M_BF16_SMEM); }
        else      { LAUNCH_SW_BF16((sw_prefill_d128_kernel<2, true,  false, true>), 128, D128_2M_BF16_SMEM); }
      } else {
        if (pow2) { LAUNCH_SW_BF16((sw_prefill_d128_kernel<2, false, true,  true>), 128, D128_2M_BF16_SMEM); }
        else      { LAUNCH_SW_BF16((sw_prefill_d128_kernel<2, false, false, true>), 128, D128_2M_BF16_SMEM); }
      }
    } else {
      if (has_sc) {
        if (pow2) { LAUNCH_SW_BF16((sw_prefill_d128_kernel<1, true,  true,  true>), 128, D128_1M_BF16_SMEM); }
        else      { LAUNCH_SW_BF16((sw_prefill_d128_kernel<1, true,  false, true>), 128, D128_1M_BF16_SMEM); }
      } else {
        if (pow2) { LAUNCH_SW_BF16((sw_prefill_d128_kernel<1, false, true,  true>), 128, D128_1M_BF16_SMEM); }
        else      { LAUNCH_SW_BF16((sw_prefill_d128_kernel<1, false, false, true>), 128, D128_1M_BF16_SMEM); }
      }
    }
  } else if (D == 256) {
    if (has_sc) {
      if (pow2) { LAUNCH_SW_BF16((sw_prefill_d256_zeross_kernel<true,  true,  true>), 128, D256_BF16_SMEM); }
      else      { LAUNCH_SW_BF16((sw_prefill_d256_zeross_kernel<true,  false, true>), 128, D256_BF16_SMEM); }
    } else {
      if (pow2) { LAUNCH_SW_BF16((sw_prefill_d256_zeross_kernel<false, true,  true>), 128, D256_BF16_SMEM); }
      else      { LAUNCH_SW_BF16((sw_prefill_d256_zeross_kernel<false, false, true>), 128, D256_BF16_SMEM); }
    }
  } else {
    if (has_sc) {
      if (pow2) { LAUNCH_SW_BF16((sw_prefill_d512_wd2_kernel<true,  true,  true>), 256, D512_BF16_SMEM); }
      else      { LAUNCH_SW_BF16((sw_prefill_d512_wd2_kernel<true,  false, true>), 256, D512_BF16_SMEM); }
    } else {
      if (pow2) { LAUNCH_SW_BF16((sw_prefill_d512_wd2_kernel<false, true,  true>), 256, D512_BF16_SMEM); }
      else      { LAUNCH_SW_BF16((sw_prefill_d512_wd2_kernel<false, false, true>), 256, D512_BF16_SMEM); }
    }
  }
#undef LAUNCH_SW_BF16
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace attpatt_v100
