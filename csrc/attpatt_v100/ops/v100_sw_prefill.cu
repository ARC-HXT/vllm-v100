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
#include <mutex>
#include <stdint.h>
#include <unordered_set>

namespace attpatt_v100 {

static constexpr float SW_LOG2E = 1.4426950408889634074f;

__device__ __forceinline__ float sw_exp2f(float x) {
  return bf16_exp2f_ftz(x);
}

// Zero-bank-conflict swizzle for Q/K LDS.128 & STS.128.
__device__ __forceinline__ int sw_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
}

// Zero-bank-conflict swizzle for V LDS.64 & STS.128: maps (vk_off, vc_u4_bit) -> 8 distinct u4 cols.
__device__ __forceinline__ int sw_swz_v(int r) {
  return (r & 3) << 1;
}

template <int BN, int RSTEP, int KVI>
__device__ __forceinline__ void sw_load_kv_flat(
    const half* base_h, int32_t sp, int k_base, int k_hi, int r_base, uint4 (&dst)[KVI]) {
  if (k_base + BN <= k_hi) {
    const half* p0 = base_h + static_cast<int64_t>(k_base + r_base) * sp;
    const int64_t sstep = static_cast<int64_t>(sp) * RSTEP;
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      dst[t] = __ldg(reinterpret_cast<const uint4*>(p0 + t * sstep));
    }
  } else {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int j = k_base + r_base + t * RSTEP;
      dst[t] = (j < k_hi)
                   ? __ldg(reinterpret_cast<const uint4*>(base_h + static_cast<int64_t>(j) * sp))
                   : make_uint4(0, 0, 0, 0);
    }
  }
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

// In-place bit-reuse P-pack delegated to shared helper in v100_bf16_attn_common.cuh.
__device__ __forceinline__ void sw_pack_p_inreg_inplace(
    const float (&p)[8], float (&dst_f)[8], int lane) {
  bf16_pack_p_inreg_inplace(p, dst_f, lane);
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
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    int32_t gq,
    const int32_t* __restrict__ kv_cold_flag = nullptr,
    int32_t* __restrict__ q_cold_flag = nullptr) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  if constexpr (IS_BF16) {
    if (__ldg(kv_cold_flag) != 0) return;
  }
  constexpr int BM = 64 * MTILES;
  constexpr int BN = 32;
  constexpr int N_TILES = 2;
  constexpr int RSTEP = 8;        // 128 threads / 16 uint4 per row
  constexpr int QI = BM / RSTEP;  // 8 or 16
  constexpr int KVI = BN / RSTEP; // 4

  const int qh = blockIdx.x;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM;
  if (q_tile_off >= M) return;

  const int L = __ldg(seqused_k + req);
  const int valid_m = min(BM, M - q_tile_off);
  if (L <= 0) {
    const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
    for (int idx = threadIdx.x; idx < valid_m * 64; idx += 128) {
      const int r = idx >> 6;
      const int c2 = (idx & 63) << 1;
      *reinterpret_cast<uint32_t*>(
          out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 + o_qh_off + c2) = 0u;
    }
    return;
  }

  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[16] = reinterpret_cast<uint4 (*)[16]>(smem_u4);
  uint4 (*sK)[16] = sQ + BM;
  uint4 (*sV)[16] = sK + BN;

  const int tid = threadIdx.x;
  const int wm = tid >> 5;
  const int lane = tid & 31;
  const int kvh = qh / gq;
  const int r_base = tid >> 4;
  const int c0 = tid & 15;
  const int page_mask = page - 1;

  constexpr bool FLAT_KV = IS_BF16 && POW2_PAGE;
  const int32_t* bt_row = FLAT_KV ? nullptr : (block_table + static_cast<int64_t>(req) * s_bt);
  const half* kc_h = k_cache + (FLAT_KV ? (static_cast<int64_t>(req) * s_kb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + (FLAT_KV ? (static_cast<int64_t>(req) * s_vb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_vh + c0 * 8;

  bool q_cold = false;
  const bool strict_tiny = IS_BF16 && (fabsf(scale) > 16.0f);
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
      Bf16RangeFlags fq{};
      qv = bf16_u4_to_h8_track(qv, fq);
      q_cold |= bf16_row_cold_16t(fq, lane, strict_tiny);
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&dst)[KVI]) {
    if constexpr (FLAT_KV) {
      sw_load_kv_flat<BN, RSTEP, KVI>(base_h, sp, k_base, k_hi, r_base, dst);
      return;
    } else {
      if constexpr (POW2_PAGE || IS_BF16) {
        const bool is_pow2 = POW2_PAGE || (page_rcp == 0u);
        const int off0 = k_base & page_mask;
        if (is_pow2 && page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
          const int blk0 = __ldg(bt_row + (k_base >> page_shift));
          const half* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
          const int64_t sp8 = static_cast<int64_t>(sp) * 8;
          dst[0] = __ldg(reinterpret_cast<const uint4*>(p0));
          dst[1] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8));
          dst[2] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8 * 2));
          dst[3] = __ldg(reinterpret_cast<const uint4*>(p0 + sp8 * 3));
          return;
        }
        if (is_pow2 && page == 16 && (k_base & 15) == 0 && k_base + 32 <= k_hi) {
          const int pb0 = k_base >> 4;
          const int blk0 = __ldg(bt_row + pb0);
          const int blk1 = __ldg(bt_row + pb0 + 1);
          const half* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(r_base) * sp;
          const half* p1 = base_h + static_cast<int64_t>(blk1) * sb + static_cast<int64_t>(r_base) * sp;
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
          } else if constexpr (IS_BF16) {
            if (page_rcp == 0u) {
              pb = j >> page_shift;
              off = j & page_mask;
            } else {
              pb = static_cast<int>(__umulhi(static_cast<uint32_t>(j), page_rcp) >> page_shift);
              off = j - pb * page;
            }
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
    }
  };
  auto store_k = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sK[r][c0 ^ sw_swz_row(r)] = src[t];
    }
  };
  auto store_v = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sV[r][c0 ^ sw_swz_v(r)] = src[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) {
    load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv);
    store_k(reg_kv);
  }
  if constexpr (IS_BF16) {
    if (__syncthreads_or(q_cold)) {
      if (tid == 0) atomicExch(q_cold_flag, 1);
      return;
    }
  } else {
    __syncthreads();
  }

  const int r0_base = wm * (16 * MTILES) + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = (lane & 8) | (lane & 2);
  const float scale_log2 = scale * SW_LOG2E;
  const float scale_inv_sc = SOFTCAP ? (scale / softcap) : 0.0f;
  const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;

  float o_acc[MTILES][8][8];
#pragma unroll
  for (int m = 0; m < MTILES; ++m)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) o_acc[m][j][e] = 0.0f;
  float m0[MTILES], m1[MTILES], l0[MTILES], l1[MTILES];
#pragma unroll
  for (int m = 0; m < MTILES; ++m) {
    m0[m] = -FLT_MAX; m1[m] = -FLT_MAX;
    l0[m] = 0.0f; l1[m] = 0.0f;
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

    {
      const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
      const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
      const int swz_a = sw_swz_row(a_r);
      const int swz_b = sw_swz_row(b_r);
      const uint4* q_ptr0 = &sQ[wm * (16 * MTILES) + a_r][0];
      if constexpr (IS_BF16 && MTILES == 2) {
        const uint4* q_ptr1 = q_ptr0 + 16 * 16;
        uint4 qa0 = q_ptr0[0 ^ swz_a], qa1 = q_ptr1[0 ^ swz_a];
        uint4 kb0 = sK[b_r][0 ^ swz_b], kb1 = sK[16 + b_r][0 ^ swz_b];
#pragma unroll 4
        for (int ks = 0; ks < 16; ++ks) {
          uint4 nqa0, nqa1, nkb0, nkb1;
          const int nx = ks + 1;
          sw_mma_rc(s_acc[0][0], qa0.x, qa0.y, kb0.x, kb0.y); if (nx < 16) nqa0 = q_ptr0[nx ^ swz_a];
          sw_mma_rc(s_acc[1][0], qa1.x, qa1.y, kb0.x, kb0.y); if (nx < 16) nkb0 = sK[b_r][nx ^ swz_b];
          sw_mma_rc(s_acc[0][1], qa0.x, qa0.y, kb1.x, kb1.y); if (nx < 16) nqa1 = q_ptr1[nx ^ swz_a];
          sw_mma_rc(s_acc[1][1], qa1.x, qa1.y, kb1.x, kb1.y); if (nx < 16) nkb1 = sK[16 + b_r][nx ^ swz_b];
          sw_mma_rc(s_acc[0][0], qa0.z, qa0.w, kb0.z, kb0.w);
          sw_mma_rc(s_acc[1][0], qa1.z, qa1.w, kb0.z, kb0.w);
          sw_mma_rc(s_acc[0][1], qa0.z, qa0.w, kb1.z, kb1.w);
          sw_mma_rc(s_acc[1][1], qa1.z, qa1.w, kb1.z, kb1.w);
          if (nx < 16) { qa0 = nqa0; qa1 = nqa1; kb0 = nkb0; kb1 = nkb1; }
        }
      } else {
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
      }
    }

    store_v(reg_kv);

    const bool interior = (valid_m == BM) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);

#pragma unroll
    for (int m = 0; m < MTILES; ++m) {
      float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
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
              s_acc[m][j][i0[t]] = -FLT_MAX;
            }
            if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
              const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[m][j][i1[t]] * scale_inv_sc))
                                      : s_acc[m][j][i1[t]];
              s_acc[m][j][i1[t]] = v;
              lmax1 = fmaxf(lmax1, v);
            } else {
              s_acc[m][j][i1[t]] = -FLT_MAX;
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

      const float neg_m0s = SOFTCAP ? -m0[m] : (-m0[m] * scale_log2);
      const float neg_m1s = SOFTCAP ? -m1[m] : (-m1[m] * scale_log2);
      auto exp_s0 = [&](float sv) -> float {
        if constexpr (SOFTCAP) return sw_exp2f(sv + neg_m0s);
        else if constexpr (IS_BF16) return sw_exp2f((sv - m0[m]) * scale_log2);
        else return sw_exp2f(fmaf(sv, scale_log2, neg_m0s));
      };
      auto exp_s1 = [&](float sv) -> float {
        if constexpr (SOFTCAP) return sw_exp2f(sv + neg_m1s);
        else if constexpr (IS_BF16) return sw_exp2f((sv - m1[m]) * scale_log2);
        else return sw_exp2f(fmaf(sv, scale_log2, neg_m1s));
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
          s_acc[m][j][0] = (s_acc[m][j][0] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[m][j][0]) : 0.0f;
          s_acc[m][j][1] = (s_acc[m][j][1] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[m][j][1]) : 0.0f;
          s_acc[m][j][4] = (s_acc[m][j][4] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[m][j][4]) : 0.0f;
          s_acc[m][j][5] = (s_acc[m][j][5] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[m][j][5]) : 0.0f;
          s_acc[m][j][2] = (s_acc[m][j][2] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[m][j][2]) : 0.0f;
          s_acc[m][j][3] = (s_acc[m][j][3] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[m][j][3]) : 0.0f;
          s_acc[m][j][6] = (s_acc[m][j][6] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[m][j][6]) : 0.0f;
          s_acc[m][j][7] = (s_acc[m][j][7] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[m][j][7]) : 0.0f;
        }
        lsum0 += (s_acc[m][j][0] + s_acc[m][j][1]) + (s_acc[m][j][4] + s_acc[m][j][5]);
        lsum1 += (s_acc[m][j][2] + s_acc[m][j][3]) + (s_acc[m][j][6] + s_acc[m][j][7]);
        sw_pack_p_inreg_inplace(s_acc[m][j], s_acc[m][j], lane);
      }
      lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
      lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
      lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
      lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
      l0[m] += lsum0;
      l1[m] += lsum1;
    }

    __syncthreads();  // sV ready!

    const bool has_next = (k0 + BN < k_hi);
    if (has_next) load_kv(kc_h, s_kb, s_kp, k0 + BN, reg_kv);

    {
      const int vk_off = lane & 3;
      const int vc_u4_bit = (lane & 8) >> 3;
      const int vc_half_off = (lane & 16) >> 4;
      const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sV[vk_off][0]) + vc_half_off;
      if constexpr (IS_BF16 && MTILES == 2) {
        constexpr int PV_STEPS = N_TILES * 4 * 8;
        auto load_v_step = [&](int s) -> uint2 {
          const int sj = s >> 5;
          const int sk4 = (s >> 3) & 3;
          const int sd = s & 7;
          return v_base_zbc[(sj * 16 + sk4 * 4) * 32 + (((sd << 1) ^ (vk_off << 1)) | vc_u4_bit) * 2];
        };
        uint2 vv0 = load_v_step(0);
        uint2 vv1 = load_v_step(1);
#pragma unroll
        for (int s = 0; s < PV_STEPS; ++s) {
          uint2 vv2;
          if (s + 2 < PV_STEPS) vv2 = load_v_step(s + 2);
          const int sj = s >> 5;
          const int sk4 = (s >> 3) & 3;
          const int sd = s & 7;
          sw_mma_rr(o_acc[0][sd], __float_as_uint(s_acc[0][sj][sk4 * 2]),
                    __float_as_uint(s_acc[0][sj][sk4 * 2 + 1]), vv0.x, vv0.y);
          sw_mma_rr(o_acc[1][sd], __float_as_uint(s_acc[1][sj][sk4 * 2]),
                    __float_as_uint(s_acc[1][sj][sk4 * 2 + 1]), vv0.x, vv0.y);
          vv0 = vv1;
          if (s + 2 < PV_STEPS) vv1 = vv2;
        }
      } else {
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
      }
    }

    if (has_next) {
      store_k(reg_kv);
      __syncthreads();
    }
  }

  const int q_base_ep = __ldg(cu_seqlens_q + blockIdx.z) + ((gridDim.y - 1) - blockIdx.y) * BM;
  const int64_t o_qh_ep = static_cast<int64_t>(blockIdx.x) * s_o1;
#pragma unroll
  for (int m = 0; m < MTILES; ++m) {
    const int r0 = r0_base + m * 16;
    if (r0 < valid_m) {
      ElemT* o0_row = out + static_cast<int64_t>(q_base_ep + r0) * s_o0 + o_qh_ep;
      if constexpr (IS_BF16) {
        bf16_store_o_row_hot<8, false>(o0_row, o_acc[m], l0[m], c_base);
      } else {
        const float inv0 = (l0[m] > 0.0f) ? (1.0f / l0[m]) : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const int cc = d * 16 + c_base;
          *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[m][d][0] * inv0, o_acc[m][d][1] * inv0);
          *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[m][d][4] * inv0, o_acc[m][d][5] * inv0);
        }
      }
    }
    if (r0 + 2 < valid_m) {
      ElemT* o1_row = out + static_cast<int64_t>(q_base_ep + r0 + 2) * s_o0 + o_qh_ep;
      if constexpr (IS_BF16) {
        bf16_store_o_row_hot<8, true>(o1_row, o_acc[m], l1[m], c_base);
      } else {
        const float inv1 = (l1[m] > 0.0f) ? (1.0f / l1[m]) : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const int cc = d * 16 + c_base;
          *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[m][d][2] * inv1, o_acc[m][d][3] * inv1);
          *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[m][d][6] * inv1, o_acc[m][d][7] * inv1);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// D=256 Zero-sS Overlapped Specialization V9 (BM=64, BN=32, 128t = 4 M-warps):
//   Both FP16 & BF16: BN=32, 48 KiB SMEM -> 2 CTAs/SM, zero-bank-conflict sV, 0/0 spills!
// ---------------------------------------------------------------------------
template <bool SOFTCAP, bool POW2_PAGE, bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 2) sw_prefill_d256_zeross_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    int32_t gq,
    const int32_t* __restrict__ kv_cold_flag = nullptr,
    int32_t* __restrict__ q_cold_flag = nullptr) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  if constexpr (IS_BF16) {
    if (__ldg(kv_cold_flag) != 0) return;
  }
  constexpr int BM = 64;
  constexpr int BN = 32;
  constexpr int D_U4 = 32;
  constexpr int N_TILES = 2;
  constexpr int RSTEP = 128 / D_U4;  // 4
  constexpr int QI = BM / RSTEP;     // 16
  constexpr int KVI = BN / RSTEP;    // 8

  const int qh = blockIdx.x;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM;
  if (q_tile_off >= M) return;

  const int L = __ldg(seqused_k + req);
  const int valid_m = min(BM, M - q_tile_off);
  if (L <= 0) {
    const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
    for (int idx = threadIdx.x; idx < valid_m * 128; idx += 128) {
      const int r = idx >> 7;
      const int c2 = (idx & 127) << 1;
      *reinterpret_cast<uint32_t*>(
          out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 + o_qh_off + c2) = 0u;
    }
    return;
  }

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

  constexpr bool FLAT_KV = IS_BF16 && POW2_PAGE;
  const int32_t* bt_row = FLAT_KV ? nullptr : (block_table + static_cast<int64_t>(req) * s_bt);
  const half* kc_h = k_cache + (FLAT_KV ? (static_cast<int64_t>(req) * s_kb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + (FLAT_KV ? (static_cast<int64_t>(req) * s_vb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_vh + c0 * 8;

  bool q_cold = false;
  const bool strict_tiny = IS_BF16 && (fabsf(scale) > 16.0f);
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
      Bf16RangeFlags fq{};
      qv = bf16_u4_to_h8_track(qv, fq);
      q_cold |= bf16_row_cold_32t(fq, strict_tiny);
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv_reg = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&reg)[KVI]) {
    if constexpr (FLAT_KV) {
      sw_load_kv_flat<BN, RSTEP, KVI>(base_h, sp, k_base, k_hi, r_base, reg);
      return;
    } else {
      if constexpr (POW2_PAGE || IS_BF16) {
        const bool is_pow2 = POW2_PAGE || (page_rcp == 0u);
        const int off0 = k_base & page_mask;
        if (is_pow2 && page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
          const int blk0 = __ldg(bt_row + (k_base >> page_shift));
          const half* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
          const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            reg[t] = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
          }
          return;
        }
        if (is_pow2 && page == 16 && (k_base & 15) == 0 && k_base + 32 <= k_hi) {
          const int pb0 = k_base >> 4;
          const int blk0 = __ldg(bt_row + pb0);
          const int blk1 = __ldg(bt_row + pb0 + 1);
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
      }
#pragma unroll
      for (int t = 0; t < KVI; ++t) {
        const int j = k_base + r_base + t * RSTEP;
        if (j < k_hi) {
          int pb, off;
          if constexpr (POW2_PAGE) {
            pb = j >> page_shift;
            off = j & page_mask;
          } else if constexpr (IS_BF16) {
            if (page_rcp == 0u) {
              pb = j >> page_shift;
              off = j & page_mask;
            } else {
              pb = static_cast<int>(__umulhi(static_cast<uint32_t>(j), page_rcp) >> page_shift);
              off = j - pb * page;
            }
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
    }
  };
  auto store_k = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_row(r)] = reg[t];
    }
  };
  auto store_v = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_v(r)] = reg[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) {
    load_kv_reg(kc_h, s_kb, s_kp, k_lo, reg_kv);
    store_k(reg_kv);
  }
  if constexpr (IS_BF16) {
    if (__syncthreads_or(q_cold)) {
      if (tid == 0) atomicExch(q_cold_flag, 1);
      return;
    }
  } else {
    __syncthreads();
  }

  float o_acc[16][8];
#pragma unroll
  for (int d = 0; d < 16; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[d][e] = 0.0f;
  float m0 = -FLT_MAX, m1 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sw_swz_row(a_r);
  const int swz_b = sw_swz_row(b_r);
  const int r0 = wm * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = (lane & 8) | (lane & 2);
  const uint4* q_ptr = &sQ[wm * 16 + a_r][0];
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;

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
      const uint4 kb1 = sKV[16 + b_r][ks ^ swz_b];
      sw_mma_rc(s_acc[0], qa.x, qa.y, kb0.x, kb0.y);
      sw_mma_rc(s_acc[0], qa.z, qa.w, kb0.z, kb0.w);
      sw_mma_rc(s_acc[1], qa.x, qa.y, kb1.x, kb1.y);
      sw_mma_rc(s_acc[1], qa.z, qa.w, kb1.z, kb1.w);
    }
    __syncthreads();
    store_v(reg_kv);

    const float scale_log2 = scale * SW_LOG2E;
    const float scale_inv_sc = SOFTCAP ? (scale / softcap) : 0.0f;
    const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
    const bool interior = (valid_m == BM) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        if constexpr (SOFTCAP) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            s_acc[j][e] = softcap_log2 * tanhf(s_acc[j][e] * scale_inv_sc);
          }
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
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i0[t]] * scale_inv_sc))
                                    : s_acc[j][i0[t]];
            s_acc[j][i0[t]] = v;
            lmax0 = fmaxf(lmax0, v);
          } else {
            s_acc[j][i0[t]] = -FLT_MAX;
          }
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i1[t]] * scale_inv_sc))
                                    : s_acc[j][i1[t]];
            s_acc[j][i1[t]] = v;
            lmax1 = fmaxf(lmax1, v);
          } else {
            s_acc[j][i1[t]] = -FLT_MAX;
          }
        }
      }
    }

    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
    const float m0_new = fmaxf(m0, lmax0);
    const float m1_new = fmaxf(m1, lmax1);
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

    const float neg_m0s = SOFTCAP ? -m0 : (-m0 * scale_log2);
    const float neg_m1s = SOFTCAP ? -m1 : (-m1 * scale_log2);
    auto exp_s0 = [&](float sv) -> float {
      if constexpr (SOFTCAP) return sw_exp2f(sv + neg_m0s);
      else if constexpr (IS_BF16) return sw_exp2f((sv - m0) * scale_log2);
      else return sw_exp2f(fmaf(sv, scale_log2, neg_m0s));
    };
    auto exp_s1 = [&](float sv) -> float {
      if constexpr (SOFTCAP) return sw_exp2f(sv + neg_m1s);
      else if constexpr (IS_BF16) return sw_exp2f((sv - m1) * scale_log2);
      else return sw_exp2f(fmaf(sv, scale_log2, neg_m1s));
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
        s_acc[j][0] = (s_acc[j][0] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[j][0]) : 0.0f;
        s_acc[j][1] = (s_acc[j][1] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[j][1]) : 0.0f;
        s_acc[j][4] = (s_acc[j][4] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[j][4]) : 0.0f;
        s_acc[j][5] = (s_acc[j][5] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[j][5]) : 0.0f;
        s_acc[j][2] = (s_acc[j][2] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[j][2]) : 0.0f;
        s_acc[j][3] = (s_acc[j][3] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[j][3]) : 0.0f;
        s_acc[j][6] = (s_acc[j][6] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[j][6]) : 0.0f;
        s_acc[j][7] = (s_acc[j][7] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[j][7]) : 0.0f;
      }
      lsum0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
      lsum1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
    }
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    l0 += lsum0; l1 += lsum1;

    __syncthreads();  // sV ready!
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
      __syncthreads();
      store_k(reg_kv);
      __syncthreads();
    }
  }

  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
  if (r0 < valid_m) {
    ElemT* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<16, false>(o0_row, o_acc, l0, c_base);
    } else {
      const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const int cc = d * 16 + c_base;
        *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
        *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
      }
    }
  }
  if (r0 + 2 < valid_m) {
    ElemT* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<16, true>(o1_row, o_acc, l1, c_base);
    } else {
      const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const int cc = d * 16 + c_base;
        *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
        *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// D=512 BM=64 2-Way D-Split Overlapped Specialization V9 (256t = 4 M x 2 D):
//   Both FP16 & BF16: BN=32, 96 KiB SMEM -> 1 CTA/SM, zero-bank-conflict sV, 0/0 spills!
// ---------------------------------------------------------------------------
template <bool SOFTCAP, bool POW2_PAGE, bool IS_BF16 = false>
__global__ void __launch_bounds__(256, 1) sw_prefill_d512_wd2_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    int32_t gq,
    const int32_t* __restrict__ kv_cold_flag = nullptr,
    int32_t* __restrict__ q_cold_flag = nullptr) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  if constexpr (IS_BF16) {
    if (__ldg(kv_cold_flag) != 0) return;
  }
  constexpr int BM = 64;
  constexpr int BN = 32;
  constexpr int D_U4 = 64;
  constexpr int N_TILES = 2;
  constexpr int RSTEP = 256 / D_U4;  // 4
  constexpr int QI = BM / RSTEP;     // 16
  constexpr int KVI = BN / RSTEP;    // 8

  const int qh = blockIdx.x;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM;
  if (q_tile_off >= M) return;

  const int L = __ldg(seqused_k + req);
  const int valid_m = min(BM, M - q_tile_off);
  if (L <= 0) {
    const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
    for (int idx = threadIdx.x; idx < valid_m * 256; idx += 256) {
      const int r = idx >> 8;
      const int c2 = (idx & 255) << 1;
      *reinterpret_cast<uint32_t*>(
          out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 + o_qh_off + c2) = 0u;
    }
    return;
  }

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

  constexpr bool FLAT_KV = IS_BF16 && POW2_PAGE;
  const int32_t* bt_row = FLAT_KV ? nullptr : (block_table + static_cast<int64_t>(req) * s_bt);
  const half* kc_h = k_cache + (FLAT_KV ? (static_cast<int64_t>(req) * s_kb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + (FLAT_KV ? (static_cast<int64_t>(req) * s_vb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_vh + c0 * 8;

  uint32_t* s_qstat = reinterpret_cast<uint32_t*>(sKV);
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
      Bf16RangeFlags fq{};
      qv = bf16_u4_to_h8_track(qv, fq);
      const uint32_t st = bf16_pack_warp_row_stat(fq);
      if (lane == 0) s_qstat[t * 8 + warp] = st;
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv_reg = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&reg)[KVI]) {
    if constexpr (FLAT_KV) {
      sw_load_kv_flat<BN, RSTEP, KVI>(base_h, sp, k_base, k_hi, r_base, reg);
      return;
    } else {
      if constexpr (POW2_PAGE || IS_BF16) {
        const bool is_pow2 = POW2_PAGE || (page_rcp == 0u);
        const int off0 = k_base & page_mask;
        if (is_pow2 && page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
          const int blk0 = __ldg(bt_row + (k_base >> page_shift));
          const half* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
          const int64_t sp4 = static_cast<int64_t>(sp) * 4;
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            reg[t] = __ldg(reinterpret_cast<const uint4*>(p0 + t * sp4));
          }
          return;
        }
        if (is_pow2 && page == 16 && (k_base & 15) == 0 && k_base + 32 <= k_hi) {
          const int pb0 = k_base >> 4;
          const int blk0 = __ldg(bt_row + pb0);
          const int blk1 = __ldg(bt_row + pb0 + 1);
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
      }
#pragma unroll
      for (int t = 0; t < KVI; ++t) {
        const int j = k_base + r_base + t * RSTEP;
        if (j < k_hi) {
          int pb, off;
          if constexpr (POW2_PAGE) {
            pb = j >> page_shift;
            off = j & page_mask;
          } else if constexpr (IS_BF16) {
            if (page_rcp == 0u) {
              pb = j >> page_shift;
              off = j & page_mask;
            } else {
              pb = static_cast<int>(__umulhi(static_cast<uint32_t>(j), page_rcp) >> page_shift);
              off = j - pb * page;
            }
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
    }
  };
  auto store_k = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_row(r)] = reg[t];
    }
  };
  auto store_v = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_v(r)] = reg[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) {
    load_kv_reg(kc_h, s_kb, s_kp, k_lo, reg_kv);
  }
  if constexpr (IS_BF16) {
    __syncthreads();
    const bool strict_tiny = (fabsf(scale) > 16.0f);
    bool q_cold = false;
#pragma unroll
    for (int t = 0; t < QI; ++t) {
      q_cold |= bf16_row_cold_64t_from_stats(
          s_qstat[t * 8 + (warp & ~1)], s_qstat[t * 8 + (warp | 1)], strict_tiny);
    }
    if (__syncthreads_or(q_cold)) {
      if (tid == 0) atomicExch(q_cold_flag, 1);
      return;
    }
  }
  if (k_lo < k_hi) {
    store_k(reg_kv);
  }
  __syncthreads();

  float o_acc[16][8];
#pragma unroll
  for (int d = 0; d < 16; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[d][e] = 0.0f;
  float m0 = -FLT_MAX, m1 = -FLT_MAX;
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
      const uint4 kb1 = sKV[16 + b_r][kc_col ^ swz_b];
      sw_mma_rc(s_acc[0], qa.x, qa.y, kb0.x, kb0.y);
      sw_mma_rc(s_acc[0], qa.z, qa.w, kb0.z, kb0.w);
      sw_mma_rc(s_acc[1], qa.x, qa.y, kb1.x, kb1.y);
      sw_mma_rc(s_acc[1], qa.z, qa.w, kb1.z, kb1.w);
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
    __syncthreads();
    store_v(reg_kv);

    const float scale_log2 = scale * SW_LOG2E;
    const float scale_inv_sc = SOFTCAP ? (scale / softcap) : 0.0f;
    const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
    const bool interior = (valid_m == BM) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        if constexpr (SOFTCAP) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            s_acc[j][e] = softcap_log2 * tanhf(s_acc[j][e] * scale_inv_sc);
          }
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
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i0[t]] * scale_inv_sc))
                                    : s_acc[j][i0[t]];
            s_acc[j][i0[t]] = v;
            lmax0 = fmaxf(lmax0, v);
          } else {
            s_acc[j][i0[t]] = -FLT_MAX;
          }
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i1[t]] * scale_inv_sc))
                                    : s_acc[j][i1[t]];
            s_acc[j][i1[t]] = v;
            lmax1 = fmaxf(lmax1, v);
          } else {
            s_acc[j][i1[t]] = -FLT_MAX;
          }
        }
      }
    }

    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
    const float m0_new = fmaxf(m0, lmax0);
    const float m1_new = fmaxf(m1, lmax1);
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

    const float neg_m0s = SOFTCAP ? -m0 : (-m0 * scale_log2);
    const float neg_m1s = SOFTCAP ? -m1 : (-m1 * scale_log2);
    auto exp_s0 = [&](float sv) -> float {
      if constexpr (SOFTCAP) return sw_exp2f(sv + neg_m0s);
      else if constexpr (IS_BF16) return sw_exp2f((sv - m0) * scale_log2);
      else return sw_exp2f(fmaf(sv, scale_log2, neg_m0s));
    };
    auto exp_s1 = [&](float sv) -> float {
      if constexpr (SOFTCAP) return sw_exp2f(sv + neg_m1s);
      else if constexpr (IS_BF16) return sw_exp2f((sv - m1) * scale_log2);
      else return sw_exp2f(fmaf(sv, scale_log2, neg_m1s));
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
        s_acc[j][0] = (s_acc[j][0] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[j][0]) : 0.0f;
        s_acc[j][1] = (s_acc[j][1] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[j][1]) : 0.0f;
        s_acc[j][4] = (s_acc[j][4] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[j][4]) : 0.0f;
        s_acc[j][5] = (s_acc[j][5] > -FLT_MAX * 0.5f) ? exp_s0(s_acc[j][5]) : 0.0f;
        s_acc[j][2] = (s_acc[j][2] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[j][2]) : 0.0f;
        s_acc[j][3] = (s_acc[j][3] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[j][3]) : 0.0f;
        s_acc[j][6] = (s_acc[j][6] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[j][6]) : 0.0f;
        s_acc[j][7] = (s_acc[j][7] > -FLT_MAX * 0.5f) ? exp_s1(s_acc[j][7]) : 0.0f;
      }
      lsum0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
      lsum1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
    }
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    l0 += lsum0; l1 += lsum1;

    __syncthreads();  // sV ready!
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
      __syncthreads();
      store_k(reg_kv);
      __syncthreads();
    }
  }

  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1 + wd * 256;
  if (r0 < valid_m) {
    ElemT* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<16, false>(o0_row, o_acc, l0, c_base);
    } else {
      const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const int cc = d * 16 + c_base;
        *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
        *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
      }
    }
  }
  if (r0 + 2 < valid_m) {
    ElemT* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<16, true>(o1_row, o_acc, l1, c_base);
    } else {
      const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const int cc = d * 16 + c_base;
        *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
        *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// V18 GQA-4 Packed Prefill Kernels (4x less K/V traffic & diagonal waste, 0/0 spills!):
//   1. sw_gqa4_d128_1m_bn64_kernel: D=128, BM_TOK=16 x G=4, BN=64, 128t, 48 KiB (2 CTAs/SM) -> L<=768 (-0.35ms Q3)
//   2. sw_gqa4_d256_kernel:         D=256, BM_TOK=16 x G=4, BN=32, 128t, 48 KiB (2 CTAs/SM) -> SW/L>=2560
//   3. sw_gqa4_d512_kernel:         D=512, BM_TOK=16 x G=4, BN=32, 256t, 96 KiB (1 CTA/SM)  -> L>=2560
// ---------------------------------------------------------------------------
template <bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 2) sw_gqa4_d128_1m_bn64_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    const int32_t* __restrict__ kv_cold_flag = nullptr,
    int32_t* __restrict__ q_cold_flag = nullptr) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  if constexpr (IS_BF16) {
    if (__ldg(kv_cold_flag) != 0) return;
  }
  constexpr int BM_TOK = 16, BM = 64, BN = 64, N_TILES = 4, RSTEP = 8, QI = 8, KVI = 8;
  const int kvh = blockIdx.x;
  const int q_tile = (gridDim.y - 1) - blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
  const int q_tile_off = q_tile * BM_TOK;
  if (q_tile_off >= M) return;
  const int L = __ldg(seqused_k + req);
  const int valid_m = min(BM_TOK, M - q_tile_off);
  if (L <= 0) {
    const int wm = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t o_qh_off = static_cast<int64_t>(kvh * 4 + wm) * s_o1;
    for (int idx = lane; idx < valid_m * 64; idx += 32) {
      const int r = idx >> 6;
      const int c2 = (idx & 63) << 1;
      *reinterpret_cast<uint32_t*>(
          out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 + o_qh_off + c2) = 0u;
    }
    return;
  }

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
  const int32_t* bt_row = IS_BF16 ? nullptr : (block_table + static_cast<int64_t>(req) * s_bt);
  const half* kc_h = k_cache + (IS_BF16 ? (static_cast<int64_t>(req) * s_kb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + (IS_BF16 ? (static_cast<int64_t>(req) * s_vb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_vh + c0 * 8;

  bool q_cold = false;
  const bool strict_tiny = IS_BF16 && (fabsf(scale) > 16.0f);
#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    const int h_loc = r >> 4, t_loc = r & 15;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (t_loc < valid_m) {
      const ElemT* qp = q + static_cast<int64_t>(q_start + q_tile_off + t_loc) * s_q0 +
                        static_cast<int64_t>(kvh * 4 + h_loc) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    if constexpr (IS_BF16) {
      Bf16RangeFlags fq{};
      qv = bf16_u4_to_h8_track(qv, fq);
      q_cold |= bf16_row_cold_16t(fq, lane, strict_tiny);
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&dst)[KVI]) {
    if constexpr (IS_BF16) {
      sw_load_kv_flat<BN, RSTEP, KVI>(base_h, sp, k_base, k_hi, r_base, dst);
      return;
    } else {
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
    }
  };
  auto store_k = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sK[r][c0 ^ sw_swz_row(r)] = src[t];
    }
  };
  auto store_v = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sV[r][c0 ^ sw_swz_v(r)] = src[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) { load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv); store_k(reg_kv); }
  if constexpr (IS_BF16) {
    if (__syncthreads_or(q_cold)) {
      if (tid == 0) atomicExch(q_cold_flag, 1);
      return;
    }
  } else {
    __syncthreads();
  }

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
    auto exp_s = [&](float v, float m_cur, float ml2) -> float {
      if constexpr (IS_BF16) {
        (void)ml2;
        return sw_exp2f((v - m_cur) * scale_log2);
      } else {
        (void)m_cur;
        return sw_exp2f(fmaf(v, scale_log2, -ml2));
      }
    };
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      if (interior) {
        s_acc[j][0] = exp_s(s_acc[j][0], m0, m0_l2); s_acc[j][1] = exp_s(s_acc[j][1], m0, m0_l2);
        s_acc[j][4] = exp_s(s_acc[j][4], m0, m0_l2); s_acc[j][5] = exp_s(s_acc[j][5], m0, m0_l2);
        s_acc[j][2] = exp_s(s_acc[j][2], m1, m1_l2); s_acc[j][3] = exp_s(s_acc[j][3], m1, m1_l2);
        s_acc[j][6] = exp_s(s_acc[j][6], m1, m1_l2); s_acc[j][7] = exp_s(s_acc[j][7], m1, m1_l2);
      } else {
        auto ex = [&](float v, float m_cur, float ml2) {
          return (v > -FLT_MAX * 0.5f) ? exp_s(v, m_cur, ml2) : 0.0f;
        };
        s_acc[j][0] = ex(s_acc[j][0], m0, m0_l2); s_acc[j][1] = ex(s_acc[j][1], m0, m0_l2);
        s_acc[j][4] = ex(s_acc[j][4], m0, m0_l2); s_acc[j][5] = ex(s_acc[j][5], m0, m0_l2);
        s_acc[j][2] = ex(s_acc[j][2], m1, m1_l2); s_acc[j][3] = ex(s_acc[j][3], m1, m1_l2);
        s_acc[j][6] = ex(s_acc[j][6], m1, m1_l2); s_acc[j][7] = ex(s_acc[j][7], m1, m1_l2);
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
    if (has_next) {
      store_k(reg_kv);
      __syncthreads();
    }
  }

  const int qh = kvh * 4 + wm;
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
  if (r0 < valid_m) {
    ElemT* o0 = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<8, false>(o0, o_acc, l0, c_base);
    } else {
      const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        *reinterpret_cast<half2*>(o0 + d * 16 + c_base)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
        *reinterpret_cast<half2*>(o0 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
      }
    }
  }
  if (r0 + 2 < valid_m) {
    ElemT* o1 = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<8, true>(o1, o_acc, l1, c_base);
    } else {
      const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        *reinterpret_cast<half2*>(o1 + d * 16 + c_base)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
        *reinterpret_cast<half2*>(o1 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
      }
    }
  }
}

// Wave-3 GQA-4 Packed 2-M-Tile D=128 Kernel (BM=128 = 32 tok x 4 Q-heads, BN=32, 2 CTAs/SM, 0/0 spills!)
// Supports any gq % 4 == 0 (GQA=4, 8, 16) via gq4_div = gq / 4.
template <bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 2) sw_gqa4_d128_2m_bn32_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    int32_t gq4_div,
    const int32_t* __restrict__ kv_cold_flag = nullptr,
    int32_t* __restrict__ q_cold_flag = nullptr) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  if constexpr (IS_BF16) {
    if (__ldg(kv_cold_flag) != 0) return;
  }
  constexpr int BM_TOK = 32, BM = 128, BN = 32, MTILES = 2, N_TILES = 2, RSTEP = 8, QI = 16, KVI = 4;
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
  const int valid_m = min(BM_TOK, M - q_tile_off);
  if (L <= 0) {
    const int wm = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t o_qh_off = static_cast<int64_t>(qh_base + wm) * s_o1;
    for (int idx = lane; idx < valid_m * 64; idx += 32) {
      const int r = idx >> 6;
      const int c2 = (idx & 63) << 1;
      *reinterpret_cast<uint32_t*>(
          out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 + o_qh_off + c2) = 0u;
    }
    return;
  }

  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  const int tid = threadIdx.x, wm = tid >> 5, lane = tid & 31;
  const int r_base = tid >> 4, c0 = tid & 15;
  const int page_mask = page - 1;

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[16] = reinterpret_cast<uint4 (*)[16]>(smem_u4);
  uint4 (*sK)[16] = sQ + BM;
  uint4 (*sV)[16] = sK + BN;

  const int32_t* bt_row = IS_BF16 ? nullptr : (block_table + static_cast<int64_t>(req) * s_bt);
  const half* kc_h = k_cache + (IS_BF16 ? (static_cast<int64_t>(req) * s_kb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + (IS_BF16 ? (static_cast<int64_t>(req) * s_vb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_vh + c0 * 8;

  bool q_cold = false;
  const bool strict_tiny = IS_BF16 && (fabsf(scale) > 16.0f);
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
      Bf16RangeFlags fq{};
      qv = bf16_u4_to_h8_track(qv, fq);
      q_cold |= bf16_row_cold_16t(fq, lane, strict_tiny);
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&dst)[KVI]) {
    if constexpr (IS_BF16) {
      sw_load_kv_flat<BN, RSTEP, KVI>(base_h, sp, k_base, k_hi, r_base, dst);
      return;
    } else {
      const int off0 = k_base & page_mask;
      if (page >= 32 && off0 + 32 <= page && k_base + 32 <= k_hi) {
        const int blk0 = __ldg(bt_row + (k_base >> page_shift));
        const half* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(off0 + r_base) * sp;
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
        const half* p0 = base_h + static_cast<int64_t>(blk0) * sb + static_cast<int64_t>(r_base) * sp;
        const half* p1 = base_h + static_cast<int64_t>(blk1) * sb + static_cast<int64_t>(r_base) * sp;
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
    }
  };
  auto store_k = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sK[r][c0 ^ sw_swz_row(r)] = src[t];
    }
  };
  auto store_v = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sV[r][c0 ^ sw_swz_v(r)] = src[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) {
    load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv);
    store_k(reg_kv);
  }
  if constexpr (IS_BF16) {
    if (__syncthreads_or(q_cold)) {
      if (tid == 0) atomicExch(q_cold_flag, 1);
      return;
    }
  } else {
    __syncthreads();
  }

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
  float m0[MTILES], m1[MTILES], l0[MTILES], l1[MTILES];
#pragma unroll
  for (int m = 0; m < MTILES; ++m) {
    m0[m] = -FLT_MAX; m1[m] = -FLT_MAX; l0[m] = 0.0f; l1[m] = 0.0f;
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

    store_v(reg_kv);

    const bool interior = (valid_m == BM_TOK) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);

#pragma unroll
    for (int m = 0; m < MTILES; ++m) {
      float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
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
            else s_acc[m][j][i0[t]] = -FLT_MAX;
            if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) lmax1 = fmaxf(lmax1, s_acc[m][j][i1[t]]);
            else s_acc[m][j][i1[t]] = -FLT_MAX;
          }
        }
      }
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));

      float cur_m0 = m0[m], cur_m1 = m1[m];
      float cur_l0 = l0[m], cur_l1 = l1[m];
      const float m0_new = fmaxf(cur_m0, lmax0), m1_new = fmaxf(cur_m1, lmax1);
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

      const float neg_m0s = -cur_m0 * scale_log2, neg_m1s = -cur_m1 * scale_log2;
      auto exp_s = [&](float v, float m_cur, float nm) -> float {
        if constexpr (IS_BF16) {
          (void)nm;
          return sw_exp2f((v - m_cur) * scale_log2);
        } else {
          (void)m_cur;
          return sw_exp2f(fmaf(v, scale_log2, nm));
        }
      };
      float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        if (interior) {
          s_acc[m][j][0] = exp_s(s_acc[m][j][0], cur_m0, neg_m0s);
          s_acc[m][j][1] = exp_s(s_acc[m][j][1], cur_m0, neg_m0s);
          s_acc[m][j][4] = exp_s(s_acc[m][j][4], cur_m0, neg_m0s);
          s_acc[m][j][5] = exp_s(s_acc[m][j][5], cur_m0, neg_m0s);
          s_acc[m][j][2] = exp_s(s_acc[m][j][2], cur_m1, neg_m1s);
          s_acc[m][j][3] = exp_s(s_acc[m][j][3], cur_m1, neg_m1s);
          s_acc[m][j][6] = exp_s(s_acc[m][j][6], cur_m1, neg_m1s);
          s_acc[m][j][7] = exp_s(s_acc[m][j][7], cur_m1, neg_m1s);
        } else {
          auto ex = [&](float v, float m_cur, float nm) {
            return (v > -FLT_MAX * 0.5f) ? exp_s(v, m_cur, nm) : 0.0f;
          };
          s_acc[m][j][0] = ex(s_acc[m][j][0], cur_m0, neg_m0s);
          s_acc[m][j][1] = ex(s_acc[m][j][1], cur_m0, neg_m0s);
          s_acc[m][j][4] = ex(s_acc[m][j][4], cur_m0, neg_m0s);
          s_acc[m][j][5] = ex(s_acc[m][j][5], cur_m0, neg_m0s);
          s_acc[m][j][2] = ex(s_acc[m][j][2], cur_m1, neg_m1s);
          s_acc[m][j][3] = ex(s_acc[m][j][3], cur_m1, neg_m1s);
          s_acc[m][j][6] = ex(s_acc[m][j][6], cur_m1, neg_m1s);
          s_acc[m][j][7] = ex(s_acc[m][j][7], cur_m1, neg_m1s);
        }
        s0 += (s_acc[m][j][0] + s_acc[m][j][1]) + (s_acc[m][j][4] + s_acc[m][j][5]);
        s1 += (s_acc[m][j][2] + s_acc[m][j][3]) + (s_acc[m][j][6] + s_acc[m][j][7]);
        sw_pack_p_inreg_inplace(s_acc[m][j], s_acc[m][j], lane);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 2); s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 2); s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
      cur_l0 += s0; cur_l1 += s1;
      m0[m] = cur_m0; m1[m] = cur_m1; l0[m] = cur_l0; l1[m] = cur_l1;
    }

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
      store_k(reg_kv);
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
    if (r0 < valid_m) {
      ElemT* o0 = out + static_cast<int64_t>(q_start_ep + q_tile_off_ep + r0) * s_o0 + o_qh_off;
      if constexpr (IS_BF16) {
        bf16_store_o_row_hot<8, false>(o0, o_acc[m], l0[m], c_base);
      } else {
        const float inv0 = (l0[m] > 0.0f) ? (1.0f / l0[m]) : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          *reinterpret_cast<half2*>(o0 + d * 16 + c_base)     = __floats2half2_rn(o_acc[m][d][0] * inv0, o_acc[m][d][1] * inv0);
          *reinterpret_cast<half2*>(o0 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[m][d][4] * inv0, o_acc[m][d][5] * inv0);
        }
      }
    }
    if (r0 + 2 < valid_m) {
      ElemT* o1 = out + static_cast<int64_t>(q_start_ep + q_tile_off_ep + r0 + 2) * s_o0 + o_qh_off;
      if constexpr (IS_BF16) {
        bf16_store_o_row_hot<8, true>(o1, o_acc[m], l1[m], c_base);
      } else {
        const float inv1 = (l1[m] > 0.0f) ? (1.0f / l1[m]) : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          *reinterpret_cast<half2*>(o1 + d * 16 + c_base)     = __floats2half2_rn(o_acc[m][d][2] * inv1, o_acc[m][d][3] * inv1);
          *reinterpret_cast<half2*>(o1 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[m][d][6] * inv1, o_acc[m][d][7] * inv1);
        }
      }
    }
  }
}

template <bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 2) sw_gqa4_d256_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    int32_t gq4_div,
    const int32_t* __restrict__ kv_cold_flag = nullptr,
    int32_t* __restrict__ q_cold_flag = nullptr) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  if constexpr (IS_BF16) {
    if (__ldg(kv_cold_flag) != 0) return;
  }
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
  const int valid_m = min(BM_TOK, M - q_tile_off);
  if (L <= 0) {
    const int wm = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t o_qh_off = static_cast<int64_t>(qh_base + wm) * s_o1;
    for (int idx = lane; idx < valid_m * 128; idx += 32) {
      const int r = idx >> 7;
      const int c2 = (idx & 127) << 1;
      *reinterpret_cast<uint32_t*>(
          out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 + o_qh_off + c2) = 0u;
    }
    return;
  }

  const int q_abs_0 = (L - M) + q_tile_off;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_0 + valid_m);

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[32] = reinterpret_cast<uint4 (*)[32]>(smem_u4);
  uint4 (*sKV)[32] = sQ + BM;

  const int tid = threadIdx.x, wm = tid >> 5, lane = tid & 31;
  const int r_base = tid >> 5, c0 = tid & 31;
  const int page_mask = page - 1;
  const int32_t* bt_row = IS_BF16 ? nullptr : (block_table + static_cast<int64_t>(req) * s_bt);
  const half* kc_h = k_cache + (IS_BF16 ? (static_cast<int64_t>(req) * s_kb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + (IS_BF16 ? (static_cast<int64_t>(req) * s_vb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_vh + c0 * 8;

  bool q_cold = false;
  const bool strict_tiny = IS_BF16 && (fabsf(scale) > 16.0f);
#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    const int h_loc = r >> 4, t_loc = r & 15;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (t_loc < valid_m) {
      const ElemT* qp = q + static_cast<int64_t>(q_start + q_tile_off + t_loc) * s_q0 +
                        static_cast<int64_t>(qh_base + h_loc) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    if constexpr (IS_BF16) {
      Bf16RangeFlags fq{};
      qv = bf16_u4_to_h8_track(qv, fq);
      q_cold |= bf16_row_cold_32t(fq, strict_tiny);
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&dst)[KVI]) {
    if constexpr (IS_BF16) {
      sw_load_kv_flat<BN, RSTEP, KVI>(base_h, sp, k_base, k_hi, r_base, dst);
      return;
    } else {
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
    }
  };
  auto store_k = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_row(r)] = src[t];
    }
  };
  auto store_v = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_v(r)] = src[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) { load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv); store_k(reg_kv); }
  if constexpr (IS_BF16) {
    if (__syncthreads_or(q_cold)) {
      if (tid == 0) atomicExch(q_cold_flag, 1);
      return;
    }
  } else {
    __syncthreads();
  }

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
    auto exp_s = [&](float v, float m_cur, float ml2) -> float {
      if constexpr (IS_BF16) {
        (void)ml2;
        return sw_exp2f((v - m_cur) * scale_log2);
      } else {
        (void)m_cur;
        return sw_exp2f(fmaf(v, scale_log2, -ml2));
      }
    };
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (interior) {
        s_acc[j][0] = exp_s(s_acc[j][0], m0, m0_l2); s_acc[j][1] = exp_s(s_acc[j][1], m0, m0_l2);
        s_acc[j][4] = exp_s(s_acc[j][4], m0, m0_l2); s_acc[j][5] = exp_s(s_acc[j][5], m0, m0_l2);
        s_acc[j][2] = exp_s(s_acc[j][2], m1, m1_l2); s_acc[j][3] = exp_s(s_acc[j][3], m1, m1_l2);
        s_acc[j][6] = exp_s(s_acc[j][6], m1, m1_l2); s_acc[j][7] = exp_s(s_acc[j][7], m1, m1_l2);
      } else {
        auto ex = [&](float v, float m_cur, float ml2) {
          return (v > -FLT_MAX * 0.5f) ? exp_s(v, m_cur, ml2) : 0.0f;
        };
        s_acc[j][0] = ex(s_acc[j][0], m0, m0_l2); s_acc[j][1] = ex(s_acc[j][1], m0, m0_l2);
        s_acc[j][4] = ex(s_acc[j][4], m0, m0_l2); s_acc[j][5] = ex(s_acc[j][5], m0, m0_l2);
        s_acc[j][2] = ex(s_acc[j][2], m1, m1_l2); s_acc[j][3] = ex(s_acc[j][3], m1, m1_l2);
        s_acc[j][6] = ex(s_acc[j][6], m1, m1_l2); s_acc[j][7] = ex(s_acc[j][7], m1, m1_l2);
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
    if (has_next) {
      __syncthreads();
      store_k(reg_kv);
      __syncthreads();
    }
  }

  const int qh = qh_base + wm;
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
  if (r0 < valid_m) {
    ElemT* o0 = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<16, false>(o0, o_acc, l0, c_base);
    } else {
      const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        *reinterpret_cast<half2*>(o0 + d * 16 + c_base)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
        *reinterpret_cast<half2*>(o0 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
      }
    }
  }
  if (r0 + 2 < valid_m) {
    ElemT* o1 = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<16, true>(o1, o_acc, l1, c_base);
    } else {
      const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        *reinterpret_cast<half2*>(o1 + d * 16 + c_base)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
        *reinterpret_cast<half2*>(o1 + d * 16 + c_base + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
      }
    }
  }
}

template <bool IS_BF16 = false>
__global__ void __launch_bounds__(256, 1) sw_gqa4_d512_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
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
    int32_t gq4_div,
    const int32_t* __restrict__ kv_cold_flag = nullptr,
    int32_t* __restrict__ q_cold_flag = nullptr) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  if constexpr (IS_BF16) {
    if (__ldg(kv_cold_flag) != 0) return;
  }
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
  const int valid_m = min(BM_TOK, M - q_tile_off);
  if (L <= 0) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wm = warp >> 1;
    const int wd = warp & 1;
    const int64_t o_qh_off = static_cast<int64_t>(qh_base + wm) * s_o1 + wd * 256;
    for (int idx = lane; idx < valid_m * 128; idx += 32) {
      const int r = idx >> 7;
      const int c2 = (idx & 127) << 1;
      *reinterpret_cast<uint32_t*>(
          out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 + o_qh_off + c2) = 0u;
    }
    return;
  }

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

  const int32_t* bt_row = IS_BF16 ? nullptr : (block_table + static_cast<int64_t>(req) * s_bt);
  const half* kc_h = k_cache + (IS_BF16 ? (static_cast<int64_t>(req) * s_kb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + (IS_BF16 ? (static_cast<int64_t>(req) * s_vb) : 0LL) +
                     static_cast<int64_t>(kvh) * s_vh + c0 * 8;

  uint32_t* s_qstat = reinterpret_cast<uint32_t*>(sKV);
#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    const int h_loc = r >> 4, t_loc = r & 15;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (t_loc < valid_m) {
      const ElemT* qp = q + static_cast<int64_t>(q_start + q_tile_off + t_loc) * s_q0 +
                        static_cast<int64_t>(qh_base + h_loc) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    if constexpr (IS_BF16) {
      Bf16RangeFlags fq{};
      qv = bf16_u4_to_h8_track(qv, fq);
      const uint32_t st = bf16_pack_warp_row_stat(fq);
      if (lane == 0) s_qstat[t * 8 + warp] = st;
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&reg)[KVI]) {
    if constexpr (IS_BF16) {
      sw_load_kv_flat<BN, RSTEP, KVI>(base_h, sp, k_base, k_hi, r_base, reg);
      return;
    } else {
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
    }
  };
  auto store_k = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_row(r)] = reg[t];
    }
  };
  auto store_v = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_v(r)] = reg[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) { load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv); }
  if constexpr (IS_BF16) {
    __syncthreads();
    const bool strict_tiny = (fabsf(scale) > 16.0f);
    bool q_cold = false;
#pragma unroll
    for (int t = 0; t < QI; ++t) {
      q_cold |= bf16_row_cold_64t_from_stats(
          s_qstat[t * 8 + (warp & ~1)], s_qstat[t * 8 + (warp | 1)], strict_tiny);
    }
    if (__syncthreads_or(q_cold)) {
      if (tid == 0) atomicExch(q_cold_flag, 1);
      return;
    }
  }
  if (k_lo < k_hi) { store_k(reg_kv); }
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
    auto exp_s = [&](float v, float m_cur, float ml2) -> float {
      if constexpr (IS_BF16) {
        (void)ml2;
        return sw_exp2f((v - m_cur) * scale_log2);
      } else {
        (void)m_cur;
        return sw_exp2f(fmaf(v, scale_log2, -ml2));
      }
    };
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (interior) {
        s_acc[j][0] = exp_s(s_acc[j][0], m0, m0_l2); s_acc[j][1] = exp_s(s_acc[j][1], m0, m0_l2);
        s_acc[j][4] = exp_s(s_acc[j][4], m0, m0_l2); s_acc[j][5] = exp_s(s_acc[j][5], m0, m0_l2);
        s_acc[j][2] = exp_s(s_acc[j][2], m1, m1_l2); s_acc[j][3] = exp_s(s_acc[j][3], m1, m1_l2);
        s_acc[j][6] = exp_s(s_acc[j][6], m1, m1_l2); s_acc[j][7] = exp_s(s_acc[j][7], m1, m1_l2);
      } else {
        auto ex = [&](float v, float m_cur, float ml2) {
          return (v > -FLT_MAX * 0.5f) ? exp_s(v, m_cur, ml2) : 0.0f;
        };
        s_acc[j][0] = ex(s_acc[j][0], m0, m0_l2); s_acc[j][1] = ex(s_acc[j][1], m0, m0_l2);
        s_acc[j][4] = ex(s_acc[j][4], m0, m0_l2); s_acc[j][5] = ex(s_acc[j][5], m0, m0_l2);
        s_acc[j][2] = ex(s_acc[j][2], m1, m1_l2); s_acc[j][3] = ex(s_acc[j][3], m1, m1_l2);
        s_acc[j][6] = ex(s_acc[j][6], m1, m1_l2); s_acc[j][7] = ex(s_acc[j][7], m1, m1_l2);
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
    if (has_next) {
      __syncthreads();
      store_k(reg_kv);
      __syncthreads();
    }
  }

  const int qh = qh_base + wm;
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1 + wd * 256;
  if (r0_tok < valid_m) {
    ElemT* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0_tok) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<16, false>(o0_row, o_acc, l0, c_base);
    } else {
      const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const int cc = d * 16 + c_base;
        *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
        *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
      }
    }
  }
  if (r0_tok + 2 < valid_m) {
    ElemT* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0_tok + 2) * s_o0 + o_qh_off;
    if constexpr (IS_BF16) {
      bf16_store_o_row_hot<16, true>(o1_row, o_acc, l1, c_base);
    } else {
      const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
      for (int d = 0; d < 16; ++d) {
        const int cc = d * 16 + c_base;
        *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
        *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Stage-1 Active-Page BF16 -> Contiguous FP16 KV Converter + Per-Row Range Guard:
//   Converts ONLY active KV pages referenced by (block_table, seqused_k, window)
//   into a bounded contiguous FP16 workspace using forced 128-bit STG.E.128 stores
//   (750+ GB/s on V100 HBM2); zero host sync, CUDA-Graph safe.
//   DIRECT=true writes flat [req, Hkv, max_blocks*page, D] (zero block_table lookup in hot!).
//   DIRECT=false compacts active pages into [ws_blk, Hkv, page, D] capped at 128 MiB.
// ---------------------------------------------------------------------------
template <int D, bool DIRECT>
__global__ void __launch_bounds__(256, 4) bf16_kv_prepare_paged_fp16_kernel(
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    half* __restrict__ k_fp16,
    half* __restrict__ v_fp16,
    const int32_t* __restrict__ block_table,
    int32_t* __restrict__ ws_block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    int32_t* __restrict__ kv_cold_flag,
    int32_t* __restrict__ ws_counter,
    int32_t num_ws_blocks,
    int32_t s_bt,
    int32_t max_blocks,
    int32_t s_kb, int32_t s_kp, int32_t s_kh,
    int32_t s_vb, int32_t s_vp, int32_t s_vh,
    int32_t page,
    int32_t Hkv,
    int32_t window,
    bool strict_tiny_k) {
  const int req = static_cast<int>(DIRECT ? blockIdx.z : blockIdx.y);
  const int seq_k = __ldg(seqused_k + req);
  const int q_len = __ldg(cu_seqlens_q + req + 1) - __ldg(cu_seqlens_q + req);
  if (seq_k <= 0 || q_len <= 0) return;

  constexpr int D_U4 = D / 8;
  const int k_lo_raw = (window > 0) ? max(0, seq_k - q_len - window + 1) : 0;
  const int k_lo_blk = (window > 0) ? (k_lo_raw / page) : 0;
  const int k_hi_blk = min(max_blocks, (seq_k + page - 1) / page);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint4* kf_u4 = reinterpret_cast<uint4*>(k_fp16);
  uint4* vf_u4 = reinterpret_cast<uint4*>(v_fp16);
  const int64_t ws_page_u4 = static_cast<int64_t>(page) * D_U4;
  const int64_t ws_head_u4 = DIRECT ? (static_cast<int64_t>(max_blocks) * ws_page_u4) : ws_page_u4;
  const int64_t ws_blk_u4 = static_cast<int64_t>(Hkv) * ws_head_u4;
  __shared__ int32_t s_ws_blk;

  auto convert_hkv_page = [&](const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
                              uint4* kfh, uint4* vfh, int blk_start, int hkv) {
    const __nv_bfloat16* kh = k_blk + static_cast<int64_t>(hkv) * s_kh;
    const __nv_bfloat16* vh = v_blk + static_cast<int64_t>(hkv) * s_vh;
    const bool full_blk = (blk_start >= k_lo_raw) && (blk_start + page <= seq_k);
    if constexpr (D == 128) {
      const int c0 = lane & 15;
      const int num_w = (page + 1) >> 1;
      for (int w = warp; w < num_w; w += 8) {
        const int tok = (w << 1) + (lane >> 4);
        Bf16RangeFlags fk{}, fv{};
        bool active = false;
        if (tok < page) {
          const int64_t dst_off = static_cast<int64_t>(tok) * D_U4 + c0;
          if (full_blk || (blk_start + tok >= k_lo_raw && blk_start + tok < seq_k)) {
            active = true;
            const uint4 kv = bf16_ldg_cs_u4(reinterpret_cast<const uint4*>(kh + static_cast<int64_t>(tok) * s_kp + c0 * 8));
            const uint4 vv = bf16_ldg_cs_u4(reinterpret_cast<const uint4*>(vh + static_cast<int64_t>(tok) * s_vp + c0 * 8));
            bf16_stg_u4(kfh + dst_off, bf16_u4_to_h8_track(kv, fk));
            bf16_stg_u4(vfh + dst_off, bf16_u4_to_h8_track<kBf16VHiAdd>(vv, fv));
          } else {
            bf16_stg_u4(kfh + dst_off, make_uint4(0, 0, 0, 0));
            bf16_stg_u4(vfh + dst_off, make_uint4(0, 0, 0, 0));
          }
        }
        if (bf16_kv_row_cold_16t(fk, fv, lane, strict_tiny_k) && active && c0 == 0) {
          atomicExch(kv_cold_flag, 1);
        }
      }
    } else {
      constexpr int U4_PER_T = (D == 512) ? 2 : 1;
      for (int tok = warp; tok < page; tok += 8) {
        const int64_t dst_base = static_cast<int64_t>(tok) * D_U4;
        if (full_blk || (blk_start + tok >= k_lo_raw && blk_start + tok < seq_k)) {
          Bf16RangeFlags fk{}, fv{};
          const __nv_bfloat16* kr = kh + static_cast<int64_t>(tok) * s_kp;
          const __nv_bfloat16* vr = vh + static_cast<int64_t>(tok) * s_vp;
#pragma unroll
          for (int u = 0; u < U4_PER_T; ++u) {
            const int c = lane + u * 32;
            const uint4 kv = bf16_ldg_cs_u4(reinterpret_cast<const uint4*>(kr + c * 8));
            const uint4 vv = bf16_ldg_cs_u4(reinterpret_cast<const uint4*>(vr + c * 8));
            bf16_stg_u4(kfh + dst_base + c, bf16_u4_to_h8_track(kv, fk));
            bf16_stg_u4(vfh + dst_base + c, bf16_u4_to_h8_track<kBf16VHiAdd>(vv, fv));
          }
          if (bf16_kv_row_cold_32t(fk, fv, strict_tiny_k) && lane == 0) {
            atomicExch(kv_cold_flag, 1);
          }
        } else {
#pragma unroll
          for (int u = 0; u < U4_PER_T; ++u) {
            const int c = lane + u * 32;
            bf16_stg_u4(kfh + dst_base + c, make_uint4(0, 0, 0, 0));
            bf16_stg_u4(vfh + dst_base + c, make_uint4(0, 0, 0, 0));
          }
        }
      }
    }
  };

  for (int b = k_lo_blk + static_cast<int>(blockIdx.x); b < k_hi_blk; b += static_cast<int>(gridDim.x)) {
    const int32_t phys_blk = __ldg(block_table + static_cast<int64_t>(req) * s_bt + b);
    const int blk_start = b * page;
    const __nv_bfloat16* k_blk = k_cache + static_cast<int64_t>(phys_blk) * s_kb;
    const __nv_bfloat16* v_blk = v_cache + static_cast<int64_t>(phys_blk) * s_vb;
    if constexpr (DIRECT) {
      const int hkv = static_cast<int>(blockIdx.y);
      const int64_t dst_off = static_cast<int64_t>(req) * ws_blk_u4 +
                              static_cast<int64_t>(hkv) * ws_head_u4 +
                              static_cast<int64_t>(b) * ws_page_u4;
      convert_hkv_page(k_blk, v_blk, kf_u4 + dst_off, vf_u4 + dst_off, blk_start, hkv);
    } else {
      if (tid == 0) s_ws_blk = atomicAdd(ws_counter, 1);
      __syncthreads();
      const int32_t ws_blk = s_ws_blk;
      if (ws_blk >= num_ws_blocks) {
        if (tid == 0) atomicExch(kv_cold_flag, 1);
        return;
      }
      if (tid == 0) {
        ws_block_table[static_cast<int64_t>(req) * max_blocks + b] = ws_blk;
      }
      uint4* kf_blk = kf_u4 + static_cast<int64_t>(ws_blk) * ws_blk_u4;
      uint4* vf_blk = vf_u4 + static_cast<int64_t>(ws_blk) * ws_blk_u4;
      for (int hkv = 0; hkv < Hkv; ++hkv) {
        convert_hkv_page(k_blk, v_blk,
                         kf_blk + static_cast<int64_t>(hkv) * ws_page_u4,
                         vf_blk + static_cast<int64_t>(hkv) * ws_page_u4,
                         blk_start, hkv);
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// Unified Guarded 0.01% Exact Per-Row Cold Fallback for sw_prefill_bf16 (D in {128, 256, 512}):
//   Persistent 1-wave (<= 80 CTAs): exits immediately in ~1.5 us when hot.
//   Uses strict per-row int16 scaling (sE_Q[BM], sE_KV[BN]) + non-finite V tile FP32 isolation
//   to eliminate cross-row outlier zeroing (1e15 + 1.0) and masked NaN/+-Inf poisoning!
// ---------------------------------------------------------------------------
template <int D>
__global__ void __launch_bounds__(128, D == 512 ? 1 : 2) sw_prefill_bf16_cold_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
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
    int32_t window,
    int32_t gq,
    int32_t Hq,
    int32_t tiles_cold,
    int32_t num_reqs,
    const int32_t* __restrict__ kv_cold_flag,
    const int32_t* __restrict__ q_cold_flag) {
  if ((__ldg(kv_cold_flag) | __ldg(q_cold_flag)) == 0) return;

  constexpr int D_U4 = D / 8;
  constexpr int WD_CNT = (D == 512) ? 2 : 1;
  constexpr int BM = (D == 512) ? 32 : 64;
  constexpr int BN = (D == 128) ? 32 : 16;
  constexpr int N_TILES = BN / 16;
  constexpr int D_TILES = (D == 128) ? 8 : 16;
  constexpr int RSTEP = 128 / D_U4;  // 8, 4, or 2
  constexpr int QI = BM / RSTEP;
  constexpr int KVI = BN / RSTEP;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = (WD_CNT == 2) ? (warp >> 1) : warp;
  const int wd = (WD_CNT == 2) ? (warp & 1) : 0;
  const int r_base = tid / D_U4;
  const int c0 = tid & (D_U4 - 1);

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[D_U4] = reinterpret_cast<uint4 (*)[D_U4]>(smem_u4);
  uint4 (*sKV)[D_U4] = sQ + BM;
  float (*sS)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(sKV);
  int16_t* sE_Q = reinterpret_cast<int16_t*>(sKV + BN);
  int16_t* sE_KV = sE_Q + BM;
  uint32_t* s_red = reinterpret_cast<uint32_t*>(sE_KV + BN);

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sw_swz_row(a_r), swz_b = sw_swz_row(b_r);
  const int r0 = wm * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = (lane & 8) | (lane & 2);
  const int d_u4_off = wd * 32;
  const uint4* q_ptr = &sQ[wm * 16 + a_r][0];
  const int vk_off = lane & 3, vc_u4_bit = (lane & 8) >> 3, vc_half_off = (lane & 16) >> 4;
  const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sKV[vk_off][d_u4_off]) + vc_half_off;

  const bool has_sc = (softcap > 0.0f);
  const float scale_log2 = scale * SW_LOG2E;
  const float scale_inv_sc = has_sc ? (scale / softcap) : 0.0f;
  const float softcap_log2 = has_sc ? (softcap * SW_LOG2E) : 0.0f;

  const int64_t ht = static_cast<int64_t>(Hq) * tiles_cold;
  const int64_t total_ctas = ht * num_reqs;
  for (int64_t cta = static_cast<int64_t>(blockIdx.x); cta < total_ctas;
       cta += static_cast<int64_t>(gridDim.x)) {
    const int req = static_cast<int>(cta / ht);
    const int64_t rem = cta - static_cast<int64_t>(req) * ht;
    const int q_tile = (tiles_cold - 1) - static_cast<int>(rem / Hq);
    const int qh = static_cast<int>(rem % Hq);

    const int q_start = __ldg(cu_seqlens_q + req);
    const int M = __ldg(cu_seqlens_q + req + 1) - q_start;
    const int q_tile_off = q_tile * BM;
    if (q_tile_off >= M) continue;

    const int L = __ldg(seqused_k + req);
    const int valid_m = min(BM, M - q_tile_off);
    if (L <= 0) {
      const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
      for (int idx = threadIdx.x; idx < valid_m * (D / 2); idx += 128) {
        const int r = idx / (D / 2);
        const int c2 = (idx - r * (D / 2)) * 2;
        *reinterpret_cast<uint32_t*>(
            out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 + o_qh_off + c2) = 0u;
      }
      continue;
    }

    const int q_abs_0 = (L - M) + q_tile_off;
    const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
    const int k_hi = min(L, q_abs_0 + valid_m);
    const int kvh = qh / gq;

    const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
    const __nv_bfloat16* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
    const __nv_bfloat16* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

    auto load_q_u4 = [&](int r) -> uint4 {
      if (r < valid_m) {
        return __ldg(reinterpret_cast<const uint4*>(
            q + static_cast<int64_t>(q_start + q_tile_off + r) * s_q0 +
            static_cast<int64_t>(qh) * s_q1 + c0 * 8));
      }
      return make_uint4(0, 0, 0, 0);
    };
    if constexpr (D == 512) {
#pragma unroll 1
      for (int t = 0; t < QI; ++t) {
        const uint32_t p = bf16_cold_scan_row_32t(load_q_u4(r_base + t * RSTEP));
        if (lane == 0) s_red[t * 4 + warp] = p;
      }
      __syncthreads();
#pragma unroll 1
      for (int t = 0; t < QI; ++t) {
        const int r = r_base + t * RSTEP;
        const uint32_t p = bf16_combine_max_nf(
            s_red[t * 4 + (warp & ~1)], s_red[t * 4 + (warp | 1)]);
        const int16_t e = bf16_packed_to_row_exp(p, kBf16AttnTargetExp);
        if (c0 == 0) sE_Q[r] = e;
        sQ[r][c0 ^ sw_swz_row(r)] = bf16_cold_scale_u4(load_q_u4(r), e);
      }
    } else {
#pragma unroll 1
      for (int t = 0; t < QI; ++t) {
        const int r = r_base + t * RSTEP;
        const uint4 qv = load_q_u4(r);
        const uint32_t p = (D == 128) ? bf16_cold_scan_row_16t(qv) : bf16_cold_scan_row_32t(qv);
        const int16_t e = bf16_packed_to_row_exp(p, kBf16AttnTargetExp);
        if (c0 == 0) sE_Q[r] = e;
        sQ[r][c0 ^ sw_swz_row(r)] = bf16_cold_scale_u4(qv, e);
      }
    }
    __syncthreads();
    const int16_t eq0 = sE_Q[r0];
    const int16_t eq1 = sE_Q[r0 + 2];

    auto load_kv_elem = [&](const __nv_bfloat16* base_h, int32_t sb, int32_t sp, int k_base, int t) -> uint4 {
      const int j = k_base + r_base + t * RSTEP;
      if (j < k_hi) {
        const int pb = j / page;
        const int off = j - pb * page;
        const int blk = __ldg(bt_row + pb);
        return __ldg(reinterpret_cast<const uint4*>(
            base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp));
      }
      return make_uint4(0, 0, 0, 0);
    };
    auto cold_load_k = [&](int k_base) {
      if constexpr (D == 512) {
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const uint32_t p = bf16_cold_scan_row_32t(load_kv_elem(kc_h, s_kb, s_kp, k_base, t));
          if (lane == 0) s_red[t * 4 + warp] = p;
        }
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const int r = r_base + t * RSTEP;
          const uint32_t p = bf16_combine_max_nf(
              s_red[t * 4 + (warp & ~1)], s_red[t * 4 + (warp | 1)]);
          const int16_t e = bf16_packed_to_row_exp(p, kBf16AttnTargetExp);
          if (c0 == 0) sE_KV[r] = e;
          sKV[r][c0 ^ sw_swz_row(r)] = bf16_cold_scale_u4(load_kv_elem(kc_h, s_kb, s_kp, k_base, t), e);
        }
      } else {
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const int r = r_base + t * RSTEP;
          const uint4 kv = load_kv_elem(kc_h, s_kb, s_kp, k_base, t);
          const uint32_t p = (D == 128) ? bf16_cold_scan_row_16t(kv) : bf16_cold_scan_row_32t(kv);
          const int16_t e = bf16_packed_to_row_exp(p, kBf16AttnTargetExp);
          if (c0 == 0) sE_KV[r] = e;
          sKV[r][c0 ^ sw_swz_row(r)] = bf16_cold_scale_u4(kv, e);
        }
      }
      __syncthreads();
    };
    auto cold_load_v = [&](int k_base) -> int {
      uint32_t local_nf = 0u;
      if constexpr (D == 512) {
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const uint32_t p = bf16_cold_scan_row_32t(load_kv_elem(vc_h, s_vb, s_vp, k_base, t));
          if (lane == 0) s_red[t * 4 + warp] = p;
        }
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const int r = r_base + t * RSTEP;
          const uint32_t p = bf16_combine_max_nf(
              s_red[t * 4 + (warp & ~1)], s_red[t * 4 + (warp | 1)]);
          local_nf |= (p >> 16);
          if (c0 == 0) sE_KV[r] = bf16_packed_to_row_exp(p, kBf16AttnTargetExp);
        }
      } else {
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const int r = r_base + t * RSTEP;
          const uint4 vv = load_kv_elem(vc_h, s_vb, s_vp, k_base, t);
          const uint32_t p = (D == 128) ? bf16_cold_scan_row_16t(vv) : bf16_cold_scan_row_32t(vv);
          local_nf |= (p >> 16);
          if (c0 == 0) sE_KV[r] = bf16_packed_to_row_exp(p, kBf16AttnTargetExp);
        }
      }
      const int v_has_nf = __syncthreads_or(local_nf != 0u);
      if (v_has_nf == 0) {
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const int r = r_base + t * RSTEP;
          const uint4 vv = load_kv_elem(vc_h, s_vb, s_vp, k_base, t);
          sKV[r][c0 ^ sw_swz_v(r)] = bf16_cold_scale_u4(vv, sE_KV[r]);
        }
      } else {
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const int r = r_base + t * RSTEP;
          sKV[r][c0] = load_kv_elem(vc_h, s_vb, s_vp, k_base, t);
        }
      }
      __syncthreads();
      return v_has_nf;
    };

    float o_acc[D_TILES][8];
#pragma unroll
    for (int d = 0; d < D_TILES; ++d)
#pragma unroll
      for (int e = 0; e < 8; ++e) o_acc[d][e] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    int eo0 = volta_bf16::core::kNegInfExp, eo1 = volta_bf16::core::kNegInfExp;

    for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
      cold_load_k(k0);
      float s_acc[N_TILES][8];
#pragma unroll
      for (int j = 0; j < N_TILES; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;

      constexpr int KS_ITERS = (D == 128) ? 16 : 32;
#pragma unroll 1
      for (int ks = 0; ks < KS_ITERS; ++ks) {
        const int kc_col = d_u4_off + ks;
        const uint4 qa = q_ptr[kc_col ^ swz_a];
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          const uint4 kb = sKV[j * 16 + b_r][kc_col ^ swz_b];
          sw_mma_rc(s_acc[j], qa.x, qa.y, kb.x, kb.y);
          sw_mma_rc(s_acc[j], qa.z, qa.w, kb.z, kb.w);
        }
      }
      if constexpr (WD_CNT == 2) {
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
      }
      bf16_rescale_s_tile_cold<N_TILES>(s_acc, eq0, eq1, sE_KV, c_base);
      __syncthreads();
      const int v_has_nf = cold_load_v(k0);

      float lmax0 = -INFINITY, lmax1 = -INFINITY;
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
          if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) {
            const float v = has_sc ? (softcap_log2 * tanhf(s_acc[j][i0[t]] * scale_inv_sc)) : s_acc[j][i0[t]];
            s_acc[j][i0[t]] = v;
            lmax0 = fmaxf(lmax0, v);
          } else {
            s_acc[j][i0[t]] = -INFINITY;
          }
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
            const float v = has_sc ? (softcap_log2 * tanhf(s_acc[j][i1[t]] * scale_inv_sc)) : s_acc[j][i1[t]];
            s_acc[j][i1[t]] = v;
            lmax1 = fmaxf(lmax1, v);
          } else {
            s_acc[j][i1[t]] = -INFINITY;
          }
        }
      }
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));

      const float m0_new = fmaxf(m0, lmax0), m1_new = fmaxf(m1, lmax1);
      float md0 = 0.0f, md1 = 0.0f;
      if (m0_new != m0) {
        float a0 = 0.0f;
        if (m0_new > -INFINITY && m0 > -INFINITY) {
          md0 = has_sc ? (m0 - m0_new) : ((m0 - m0_new) * scale_log2);
          a0 = sw_exp2f(md0);
        }
        m0 = m0_new; l0 *= a0;
      }
      if (m1_new != m1) {
        float a1 = 0.0f;
        if (m1_new > -INFINITY && m1 > -INFINITY) {
          md1 = has_sc ? (m1 - m1_new) : ((m1 - m1_new) * scale_log2);
          a1 = sw_exp2f(md1);
        }
        m1 = m1_new; l1 *= a1;
      }

      const bool m0_ok = (m0 != -INFINITY), m1_ok = (m1 != -INFINITY);
      auto exp_c = [&](float v, float m_cur) -> float {
        return sw_exp2f(has_sc ? (v - m_cur) : ((v - m_cur) * scale_log2));
      };
      float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        auto ok0 = [&](float v) { return (m0_ok && v != -INFINITY) || isnan(v); };
        auto ok1 = [&](float v) { return (m1_ok && v != -INFINITY) || isnan(v); };
        s_acc[j][0] = ok0(s_acc[j][0]) ? exp_c(s_acc[j][0], m0) : 0.0f;
        s_acc[j][1] = ok0(s_acc[j][1]) ? exp_c(s_acc[j][1], m0) : 0.0f;
        s_acc[j][4] = ok0(s_acc[j][4]) ? exp_c(s_acc[j][4], m0) : 0.0f;
        s_acc[j][5] = ok0(s_acc[j][5]) ? exp_c(s_acc[j][5], m0) : 0.0f;
        s_acc[j][2] = ok1(s_acc[j][2]) ? exp_c(s_acc[j][2], m1) : 0.0f;
        s_acc[j][3] = ok1(s_acc[j][3]) ? exp_c(s_acc[j][3], m1) : 0.0f;
        s_acc[j][6] = ok1(s_acc[j][6]) ? exp_c(s_acc[j][6], m1) : 0.0f;
        s_acc[j][7] = ok1(s_acc[j][7]) ? exp_c(s_acc[j][7], m1) : 0.0f;
        lsum0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
        lsum1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      }
      lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2); lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
      lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2); lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
      l0 += lsum0; l1 += lsum1;

      if (v_has_nf == 0) {
        bf16_cold_pv_rescale_and_pack_p<N_TILES, D_TILES>(
            s_acc, o_acc, sE_KV, c_base, lane, md0, md1, eo0, eo1, k0 == k_lo);
#pragma unroll
        for (int j = 0; j < N_TILES; ++j)
#pragma unroll
          for (int k4 = 0; k4 < 4; ++k4) {
            const uint32_t a_x = __float_as_uint(s_acc[j][k4 * 2]);
            const uint32_t a_y = __float_as_uint(s_acc[j][k4 * 2 + 1]);
            const int row_u2 = (j * 16 + k4 * 4) * (D_U4 * 2);
#pragma unroll
            for (int d = 0; d < D_TILES; ++d) {
              const int u4_col = ((d << 1) ^ (vk_off << 1)) | vc_u4_bit;
              const uint2 vv = v_base_zbc[row_u2 + u4_col * 2];
              sw_mma_rr(o_acc[d], a_x, a_y, vv.x, vv.y);
            }
          }
      } else {
        bf16_cold_pv_nonfinite<N_TILES, D_TILES, D>(
            s_acc, o_acc, reinterpret_cast<const __nv_bfloat16*>(sKV),
            sE_KV, wd * 256, c_base, lane, md0, md1, eo0, eo1, k0 == k_lo);
      }
      __syncthreads();
    }

    const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1 + wd * 256;
    if (r0 < valid_m) {
      bf16_store_o_row_cold<D_TILES, false>(
          out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off, o_acc, l0, eo0, c_base);
    }
    if (r0 + 2 < valid_m) {
      bf16_store_o_row_cold<D_TILES, true>(
          out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off, o_acc, l1, eo1, c_base);
    }
    __syncthreads();
  }
}

namespace {

// Exact Volta SMEM occupancy budgets (identical for FP16 & BF16 — ZERO extra SMEM for BF16!):
constexpr int kSwD128_1M_SMEM  = 32768;  // 32 KiB -> 3 CTAs/SM
constexpr int kSwD128_2M_SMEM  = 49152;  // 48 KiB -> 2 CTAs/SM
constexpr int kSwD256_SMEM     = 49152;  // 48 KiB -> 2 CTAs/SM
constexpr int kSwD512_SMEM     = 98304;  // 96 KiB -> 1 CTA/SM
constexpr int kSwColdD128_SMEM = 25088;  // sQ+sKV+sE_Q+sE_KV -> 3 CTAs/SM
constexpr int kSwColdD256_SMEM = 41472;  // BM=64 BN=16 + sE -> 2 CTAs/SM
constexpr int kSwColdD512_SMEM = 49664;  // BM=32 BN=16 + sE + s_red -> 1 CTA/SM

std::mutex g_sw_carveout_mu;
std::unordered_set<int> g_sw_carveout_devs;
std::atomic<uint64_t> g_sw_carveout_fast_mask{0};

}  // namespace

void prewarm_bidir_attn_carveouts_for_device(int dev_idx);
void prewarm_decode_attn_carveouts_for_device(int dev_idx);
void prewarm_moe_big_smem_for_device(int dev_idx);
void prewarm_gdn_prefill_carveouts_for_device(int dev_idx);

void prewarm_sw_prefill_carveouts_for_device(int dev_idx) {
  if (dev_idx >= 0 && dev_idx < 64 &&
      (g_sw_carveout_fast_mask.load(std::memory_order_acquire) &
       (1ULL << dev_idx)) != 0ULL) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_sw_carveout_mu);
  if (g_sw_carveout_devs.count(dev_idx) != 0) return;
  c10::DeviceGuard device_guard(
      c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_idx)));
  auto cfg_dyn = [](auto fn, int smem) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  };
  auto cfg_dtype = [&](auto bf16_tag) {
    constexpr bool B = decltype(bf16_tag)::value;
    cfg_dyn(sw_prefill_d128_kernel<1, false, true,  B>, kSwD128_1M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<1, false, false, B>, kSwD128_1M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<1, true,  true,  B>, kSwD128_1M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<1, true,  false, B>, kSwD128_1M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, false, true,  B>, kSwD128_2M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, false, false, B>, kSwD128_2M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, true,  true,  B>, kSwD128_2M_SMEM);
    cfg_dyn(sw_prefill_d128_kernel<2, true,  false, B>, kSwD128_2M_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<false, true,  B>, kSwD256_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<false, false, B>, kSwD256_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<true,  true,  B>, kSwD256_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<true,  false, B>, kSwD256_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<false, true,  B>, kSwD512_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<false, false, B>, kSwD512_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<true,  true,  B>, kSwD512_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<true,  false, B>, kSwD512_SMEM);
    cfg_dyn(sw_gqa4_d128_1m_bn64_kernel<B>, kSwD128_2M_SMEM);
    cfg_dyn(sw_gqa4_d128_2m_bn32_kernel<B>, kSwD128_2M_SMEM);
    cfg_dyn(sw_gqa4_d256_kernel<B>, kSwD256_SMEM);
    cfg_dyn(sw_gqa4_d512_kernel<B>, kSwD512_SMEM);
  };
  cfg_dtype(std::false_type{});
  cfg_dtype(std::true_type{});
  cfg_dyn(sw_prefill_bf16_cold_kernel<128>, kSwColdD128_SMEM);
  cfg_dyn(sw_prefill_bf16_cold_kernel<256>, kSwColdD256_SMEM);
  cfg_dyn(sw_prefill_bf16_cold_kernel<512>, kSwColdD512_SMEM);

  g_sw_carveout_devs.insert(dev_idx);
  if (dev_idx >= 0 && dev_idx < 64) {
    g_sw_carveout_fast_mask.fetch_or(1ULL << dev_idx, std::memory_order_release);
  }
}

void prewarm_cublaslt_for_device(int32_t dev);

void prewarm_attn_carveouts(int64_t device_index) {
  int dev_idx = static_cast<int>(device_index);
  if (dev_idx < 0) {
    C10_CUDA_CHECK(cudaGetDevice(&dev_idx));
  }
  prewarm_sw_prefill_carveouts_for_device(dev_idx);
  prewarm_bidir_attn_carveouts_for_device(dev_idx);
  prewarm_decode_attn_carveouts_for_device(dev_idx);
  prewarm_moe_big_smem_for_device(dev_idx);
  prewarm_gdn_prefill_carveouts_for_device(dev_idx);
  prewarm_cublaslt_for_device(dev_idx);
}

template <bool IS_BF16>
static void sw_prefill_impl(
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
  using ElemT = Bf16AttnElemT<IS_BF16>;
  const auto expect_dtype = IS_BF16 ? torch::kBFloat16 : torch::kFloat16;
  const char* op_name = IS_BF16 ? "sw_prefill_bf16" : "sw_prefill_fp16";

  TORCH_CHECK(q.is_cuda() && q.dtype() == expect_dtype && q.dim() == 3 && q.stride(2) == 1);
  const auto dev = q.device();
  TORCH_CHECK(k_cache.is_cuda() && k_cache.device() == dev && k_cache.dtype() == expect_dtype &&
              k_cache.dim() == 4 && k_cache.stride(3) == 1);
  TORCH_CHECK(v_cache.is_cuda() && v_cache.device() == dev && v_cache.dtype() == expect_dtype &&
              v_cache.dim() == 4 && v_cache.stride(3) == 1);
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.dtype() == expect_dtype &&
              out.dim() == 3 && out.stride(2) == 1);
  TORCH_CHECK(block_table.is_cuda() && block_table.device() == dev && block_table.dtype() == torch::kInt32 &&
              block_table.dim() == 2 && block_table.stride(1) == 1);
  TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_q.device() == dev && cu_seqlens_q.dtype() == torch::kInt32 &&
              cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous());
  TORCH_CHECK(seqused_k.is_cuda() && seqused_k.device() == dev && seqused_k.dtype() == torch::kInt32 &&
              seqused_k.dim() == 1 && seqused_k.is_contiguous());

  const int64_t num_reqs_64 = seqused_k.size(0);
  const int32_t Hq = static_cast<int32_t>(q.size(1));
  const int32_t D = static_cast<int32_t>(q.size(2));
  const int32_t page = static_cast<int32_t>(k_cache.size(1));
  const int32_t Hkv = static_cast<int32_t>(k_cache.size(2));
  TORCH_CHECK(D == 128 || D == 256 || D == 512, op_name, " supports D in {128, 256, 512}");
  TORCH_CHECK(page > 0, op_name, " requires page > 0");
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be divisible by Hkv");
  TORCH_CHECK(out.size(0) == q.size(0) && out.size(1) == Hq && out.size(2) == D,
              op_name, " out shape must match q");
  TORCH_CHECK(k_cache.size(3) == D && v_cache.size(0) == k_cache.size(0) &&
              v_cache.size(1) == page && v_cache.size(2) == Hkv && v_cache.size(3) == D,
              op_name, " k_cache/v_cache shapes must match");
  TORCH_CHECK(cu_seqlens_q.size(0) == num_reqs_64 + 1 && block_table.size(0) >= num_reqs_64,
              op_name, " cu_seqlens_q/block_table length mismatch");
  TORCH_CHECK(((q.stride(0) | q.stride(1) |
                k_cache.stride(0) | k_cache.stride(1) | k_cache.stride(2) |
                v_cache.stride(0) | v_cache.stride(1) | v_cache.stride(2)) & 7) == 0,
              op_name, " requires q/k_cache/v_cache strides to be multiples of 8");
  TORCH_CHECK((out.stride(0) & 1) == 0 && (out.stride(1) & 1) == 0,
              op_name, " out strides must be even");
  TORCH_CHECK(q.stride(0) <= INT32_MAX && q.stride(1) <= INT32_MAX &&
              out.stride(0) <= INT32_MAX && out.stride(1) <= INT32_MAX &&
              block_table.stride(0) <= INT32_MAX &&
              k_cache.stride(0) <= INT32_MAX && k_cache.stride(1) <= INT32_MAX &&
              k_cache.stride(2) <= INT32_MAX &&
              v_cache.stride(0) <= INT32_MAX && v_cache.stride(1) <= INT32_MAX &&
              v_cache.stride(2) <= INT32_MAX,
              op_name, " strides exceed int32");
  if (num_reqs_64 == 0 || max_seqlen_q <= 0 || q.size(0) == 0) return;

  TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                reinterpret_cast<uintptr_t>(k_cache.data_ptr()) |
                reinterpret_cast<uintptr_t>(v_cache.data_ptr())) & 15u) == 0u,
              op_name, " requires 16-byte aligned q/k_cache/v_cache pointers");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 3u) == 0u,
              op_name, " requires 4-byte aligned out pointer");

  const int32_t gq = Hq / Hkv;
  const bool use_d128_2m =
      (D == 128) && (window <= 0 || window >= 1024) && (max_seqlen_q >= 1536) &&
      (static_cast<int64_t>(Hq) * ((max_seqlen_q + 127) / 128) * num_reqs_64 >= 320);
  const int32_t BM = use_d128_2m ? 128 : 64;
  const int64_t num_q_tiles_64 = (max_seqlen_q + BM - 1) / BM;
  TORCH_CHECK(num_q_tiles_64 <= 65535 && num_reqs_64 <= 65535,
              op_name, " hardware grid.y/grid.z limit (65535) exceeded");
  const int32_t num_q_tiles = static_cast<int32_t>(num_q_tiles_64);
  const int32_t num_reqs = static_cast<int32_t>(num_reqs_64);
  const dim3 grid(Hq, num_q_tiles, num_reqs);
  const bool pow2 = (page > 0 && (page & (page - 1)) == 0);
  const int32_t page_shift = pow2 ? __builtin_ctz(page) : (31 - __builtin_clz(static_cast<uint32_t>(page)));
  const uint32_t page_rcp = (!pow2 && page >= 3)
                                ? static_cast<uint32_t>(((1ULL << (32 + page_shift)) + static_cast<uint64_t>(page) - 1ULL) /
                                                        static_cast<uint64_t>(page))
                                : 0u;

  const ElemT* q_ptr = reinterpret_cast<const ElemT*>(q.data_ptr());
  const ElemT* k_ptr = reinterpret_cast<const ElemT*>(k_cache.data_ptr());
  const ElemT* v_ptr = reinterpret_cast<const ElemT*>(v_cache.data_ptr());
  ElemT* o_ptr = reinterpret_cast<ElemT*>(out.data_ptr());
  const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
  const int32_t* cu_ptr = cu_seqlens_q.data_ptr<int32_t>();
  const int32_t* sk_ptr = seqused_k.data_ptr<int32_t>();

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  prewarm_sw_prefill_carveouts_for_device(dev_idx);

  constexpr int D128_1M_SMEM = kSwD128_1M_SMEM;
  constexpr int D128_2M_SMEM = kSwD128_2M_SMEM;
  constexpr int D256_SMEM    = kSwD256_SMEM;
  constexpr int D512_SMEM    = kSwD512_SMEM;

  const bool has_sc = (softcap > 0.0);
  const float sc_f = has_sc ? static_cast<float>(softcap) : 0.0f;
  const float scale_f = static_cast<float>(scale);
  const int32_t win_i = static_cast<int32_t>(window);

  // For IS_BF16=true: Stage-1 prepares active KV pages as contiguous FP16 + per-row range guard.
  // Hot kernels run the identical FP16 HMMA.884 inner loop; 0.01% cold inputs fall back seamlessly
  // (zero host sync, CUDA-Graph safe) to sw_prefill_bf16_cold_kernel<D> on untouched raw BF16.
  at::Tensor ws;
  const half* k_fast_ptr = nullptr;
  const half* v_fast_ptr = nullptr;
  const int32_t* bt_fast_ptr = bt_ptr;
  int32_t s_bt_fast = static_cast<int32_t>(block_table.stride(0));
  int32_t s_kb_fast = static_cast<int32_t>(k_cache.stride(0));
  int32_t s_kp_fast = static_cast<int32_t>(k_cache.stride(1));
  int32_t s_kh_fast = static_cast<int32_t>(k_cache.stride(2));
  int32_t s_vb_fast = static_cast<int32_t>(v_cache.stride(0));
  int32_t s_vp_fast = static_cast<int32_t>(v_cache.stride(1));
  int32_t s_vh_fast = static_cast<int32_t>(v_cache.stride(2));
  int32_t* kv_cold_flag = nullptr;
  int32_t* q_cold_flag = nullptr;

  bool pow2_fast = pow2;
  if constexpr (IS_BF16) {
    const int64_t max_blocks_per_req = block_table.size(1);
    const int64_t bytes_per_blk_pair = 2LL * page * Hkv * D * 2LL;
    const int64_t direct_blks = num_reqs_64 * max_blocks_per_req;
    const int64_t cap_blks = std::max<int64_t>(1, (128LL << 20) / bytes_per_blk_pair);
    const bool use_direct = (direct_blks > 0 && direct_blks <= cap_blks && Hkv <= 65535);
    int64_t num_ws_blocks;
    if (use_direct) {
      num_ws_blocks = direct_blks;
    } else {
      // Do NOT cap by k_cache.size(0): prefix-cached requests can share fewer physical
      // blocks than logical active blocks while still fitting comfortably within cap_blks.
      int64_t upper_blks = std::min<int64_t>(direct_blks, cap_blks);
      if (window > 0) {
        const int64_t win_blks = std::min<int64_t>(
            max_blocks_per_req, ((window + max_seqlen_q + page - 1) / page) + 2);
        upper_blks = std::min<int64_t>(upper_blks, num_reqs_64 * win_blks);
      }
      num_ws_blocks = std::max<int64_t>(1, upper_blks);
    }
    const int64_t kv_half_bytes = num_ws_blocks * page * Hkv * D * 2LL;
    const int64_t kv_bytes_aligned = (kv_half_bytes + 127) & ~127LL;
    const int64_t bt_bytes = use_direct ? 0LL : (num_reqs_64 * max_blocks_per_req * static_cast<int64_t>(sizeof(int32_t)));
    const int64_t bt_bytes_aligned = (bt_bytes + 127) & ~127LL;
    ws = at::empty({kv_bytes_aligned * 2 + bt_bytes_aligned + 128}, k_cache.options().dtype(torch::kByte));
    uint8_t* ws_ptr = ws.data_ptr<uint8_t>();
    half* k_fp16 = reinterpret_cast<half*>(ws_ptr);
    half* v_fp16 = reinterpret_cast<half*>(ws_ptr + kv_bytes_aligned);
    int32_t* ws_bt = use_direct ? nullptr : reinterpret_cast<int32_t*>(ws_ptr + kv_bytes_aligned * 2);
    int32_t* ctrl = reinterpret_cast<int32_t*>(ws_ptr + kv_bytes_aligned * 2 + bt_bytes_aligned);
    kv_cold_flag = ctrl;
    q_cold_flag = ctrl + 1;
    int32_t* ws_counter = ctrl + 2;
    C10_CUDA_CHECK(cudaMemsetAsync(ctrl, 0, 3 * sizeof(int32_t), stream));

    if (max_blocks_per_req > 0) {
      const int32_t max_blk_i32 = static_cast<int32_t>(max_blocks_per_req);
      const int32_t num_ws_i32 = static_cast<int32_t>(num_ws_blocks);
      const int32_t raw_sbt = static_cast<int32_t>(block_table.stride(0));
      const int32_t raw_skb = static_cast<int32_t>(k_cache.stride(0));
      const int32_t raw_skp = static_cast<int32_t>(k_cache.stride(1));
      const int32_t raw_skh = static_cast<int32_t>(k_cache.stride(2));
      const int32_t raw_svb = static_cast<int32_t>(v_cache.stride(0));
      const int32_t raw_svp = static_cast<int32_t>(v_cache.stride(1));
      const int32_t raw_svh = static_cast<int32_t>(v_cache.stride(2));
      const bool strict_tiny_k = (std::fabs(scale) > 16.0);
      auto launch_prep = [&](auto dir_tag) {
        constexpr bool DIR = decltype(dir_tag)::value;
        const dim3 prep_grid = DIR
            ? dim3(static_cast<uint32_t>(std::min<int64_t>(
                       max_blocks_per_req, std::max<int64_t>(1, 320 / (static_cast<int64_t>(Hkv) * num_reqs)))),
                   static_cast<uint32_t>(Hkv), static_cast<uint32_t>(num_reqs))
            : dim3(static_cast<uint32_t>(std::min<int64_t>(
                       max_blocks_per_req, std::max<int64_t>(1, 320 / num_reqs))),
                   static_cast<uint32_t>(num_reqs));
        int32_t* bt_out = DIR ? nullptr : ws_bt;
        auto run_d = [&](auto d_tag) {
          bf16_kv_prepare_paged_fp16_kernel<decltype(d_tag)::value, DIR><<<prep_grid, 256, 0, stream>>>(
              k_ptr, v_ptr, k_fp16, v_fp16, bt_ptr, bt_out, cu_ptr, sk_ptr,
              kv_cold_flag, ws_counter, num_ws_i32, raw_sbt, max_blk_i32,
              raw_skb, raw_skp, raw_skh, raw_svb, raw_svp, raw_svh, page, Hkv, win_i, strict_tiny_k);
        };
        if (D == 128) run_d(std::integral_constant<int, 128>{});
        else if (D == 256) run_d(std::integral_constant<int, 256>{});
        else run_d(std::integral_constant<int, 512>{});
      };
      if (use_direct) launch_prep(std::true_type{});
      else launch_prep(std::false_type{});
    }
    k_fast_ptr = k_fp16;
    v_fast_ptr = v_fp16;
    if (use_direct) {
      // Flat [req, Hkv, max_blocks*page, D]: zero block_table indirection in hot!
      bt_fast_ptr = nullptr;
      s_bt_fast = 0;
      const int32_t head_stride = static_cast<int32_t>(max_blocks_per_req * page * D);
      s_kb_fast = Hkv * head_stride;
      s_kh_fast = head_stride;
      s_kp_fast = D;
      pow2_fast = true;
    } else {
      bt_fast_ptr = ws_bt;
      s_bt_fast = static_cast<int32_t>(max_blocks_per_req);
      s_kb_fast = Hkv * page * D;
      s_kh_fast = page * D;
      s_kp_fast = D;
      pow2_fast = false;
    }
    s_vb_fast = s_kb_fast;
    s_vh_fast = s_kh_fast;
    s_vp_fast = s_kp_fast;
  } else {
    k_fast_ptr = reinterpret_cast<const half*>(k_ptr);
    v_fast_ptr = reinterpret_cast<const half*>(v_ptr);
  }

  auto launch_cold_if_bf16 = [&]() {
    if constexpr (IS_BF16) {
      const int32_t bm_cold = (D == 512) ? 32 : 64;
      const int32_t tiles_cold = static_cast<int32_t>((max_seqlen_q + bm_cold - 1) / bm_cold);
      const int64_t total_cold = static_cast<int64_t>(Hq) * tiles_cold * num_reqs;
      const uint32_t cold_ctas = static_cast<uint32_t>(std::min<int64_t>(total_cold, 80));
      const int32_t raw_sbt = static_cast<int32_t>(block_table.stride(0));
      const int32_t raw_skb = static_cast<int32_t>(k_cache.stride(0));
      const int32_t raw_skp = static_cast<int32_t>(k_cache.stride(1));
      const int32_t raw_skh = static_cast<int32_t>(k_cache.stride(2));
      const int32_t raw_svb = static_cast<int32_t>(v_cache.stride(0));
      const int32_t raw_svp = static_cast<int32_t>(v_cache.stride(1));
      const int32_t raw_svh = static_cast<int32_t>(v_cache.stride(2));
      auto launch_cold_d = [&](auto d_tag, int smem) {
        sw_prefill_bf16_cold_kernel<decltype(d_tag)::value><<<cold_ctas, 128, smem, stream>>>(
            q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr, scale_f, sc_f,
            static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
            static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
            raw_sbt, raw_skb, raw_skp, raw_skh, raw_svb, raw_svp, raw_svh,
            page, win_i, gq, Hq, tiles_cold, num_reqs, kv_cold_flag, q_cold_flag);
      };
      if (D == 128) launch_cold_d(std::integral_constant<int, 128>{}, kSwColdD128_SMEM);
      else if (D == 256) launch_cold_d(std::integral_constant<int, 256>{}, kSwColdD256_SMEM);
      else launch_cold_d(std::integral_constant<int, 512>{}, kSwColdD512_SMEM);
    }
  };

  // V18 / Wave-3 GQA-4 Packed fast-paths (FP16 untouched; BF16 routes full D=128 >= 1536
  // directly to upgraded flat-KV sw_prefill_d128_kernel<2>, which beats gqa4_2m by ~120 us!).
  if ((gq % 4) == 0 && !has_sc && pow2_fast) {
    const int32_t gq4_div = gq / 4;
    const int64_t gqa16_tiles = (max_seqlen_q + 15) / 16;
    const int64_t gqa32_tiles = (max_seqlen_q + 31) / 32;
    if (D == 128 && gq == 4 && max_seqlen_q <= 768 && gqa16_tiles <= 65535) {
      const dim3 gqa_grid(Hkv, static_cast<uint32_t>(gqa16_tiles), num_reqs);
      sw_gqa4_d128_1m_bn64_kernel<IS_BF16><<<gqa_grid, 128, D128_2M_SMEM, stream>>>(
          q_ptr, k_fast_ptr, v_fast_ptr, o_ptr, bt_fast_ptr, cu_ptr, sk_ptr, scale_f,
          static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
          static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
          s_bt_fast, s_kb_fast, s_kp_fast, s_kh_fast,
          s_vb_fast, s_vp_fast, s_vh_fast, page, page_shift, win_i,
          kv_cold_flag, q_cold_flag);
      launch_cold_if_bf16();
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    const bool use_gqa4_d128_2m =
        (D == 128 && ((window > 0 && max_seqlen_q >= 768) ||
                      (window <= 0 && max_seqlen_q >= 1024 &&
                       max_seqlen_q <= (IS_BF16 && use_d128_2m ? 1535 : 3072))));
    if (use_gqa4_d128_2m && gqa32_tiles <= 65535) {
      const dim3 gqa2m_grid(Hq / 4, static_cast<uint32_t>(gqa32_tiles), num_reqs);
      sw_gqa4_d128_2m_bn32_kernel<IS_BF16><<<gqa2m_grid, 128, D128_2M_SMEM, stream>>>(
          q_ptr, k_fast_ptr, v_fast_ptr, o_ptr, bt_fast_ptr, cu_ptr, sk_ptr, scale_f,
          static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
          static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
          s_bt_fast, s_kb_fast, s_kp_fast, s_kh_fast,
          s_vb_fast, s_vp_fast, s_vh_fast, page, page_shift, win_i, gq4_div,
          kv_cold_flag, q_cold_flag);
      launch_cold_if_bf16();
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (D == 256 && ((window > 0 && max_seqlen_q >= 1024) || max_seqlen_q >= 2560) &&
        gqa16_tiles <= 65535) {
      const dim3 gqa_grid(Hq / 4, static_cast<uint32_t>(gqa16_tiles), num_reqs);
      sw_gqa4_d256_kernel<IS_BF16><<<gqa_grid, 128, D256_SMEM, stream>>>(
          q_ptr, k_fast_ptr, v_fast_ptr, o_ptr, bt_fast_ptr, cu_ptr, sk_ptr, scale_f,
          static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
          static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
          s_bt_fast, s_kb_fast, s_kp_fast, s_kh_fast,
          s_vb_fast, s_vp_fast, s_vh_fast, page, page_shift, win_i, gq4_div,
          kv_cold_flag, q_cold_flag);
      launch_cold_if_bf16();
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (D == 512 && max_seqlen_q >= 2560 && gqa16_tiles <= 65535) {
      const dim3 gqa_grid(Hq / 4, static_cast<uint32_t>(gqa16_tiles), num_reqs);
      sw_gqa4_d512_kernel<IS_BF16><<<gqa_grid, 256, D512_SMEM, stream>>>(
          q_ptr, k_fast_ptr, v_fast_ptr, o_ptr, bt_fast_ptr, cu_ptr, sk_ptr, scale_f,
          static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),
          static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),
          s_bt_fast, s_kb_fast, s_kp_fast, s_kh_fast,
          s_vb_fast, s_vp_fast, s_vh_fast, page, page_shift, win_i, gq4_div,
          kv_cold_flag, q_cold_flag);
      launch_cold_if_bf16();
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }

#define LAUNCH_SW_WIDE(KFN, THREADS, SMEM)                                               \
  KFN<<<grid, THREADS, SMEM, stream>>>(                                                  \
      q_ptr, k_fast_ptr, v_fast_ptr, o_ptr, bt_fast_ptr, cu_ptr, sk_ptr, scale_f, sc_f,  \
      static_cast<int32_t>(q.stride(0)), static_cast<int32_t>(q.stride(1)),              \
      static_cast<int32_t>(out.stride(0)), static_cast<int32_t>(out.stride(1)),          \
      s_bt_fast, s_kb_fast, s_kp_fast, s_kh_fast,                                        \
      s_vb_fast, s_vp_fast, s_vh_fast, page, page_shift, page_rcp, win_i, gq,            \
      kv_cold_flag, q_cold_flag)
  if (D == 128) {
    if (use_d128_2m) {
      if (has_sc) {
        if (pow2_fast) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<2, true,  true,  IS_BF16>), 128, D128_2M_SMEM); }
        else           { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<2, true,  false, IS_BF16>), 128, D128_2M_SMEM); }
      } else {
        if (pow2_fast) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<2, false, true,  IS_BF16>), 128, D128_2M_SMEM); }
        else           { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<2, false, false, IS_BF16>), 128, D128_2M_SMEM); }
      }
    } else {
      if (has_sc) {
        if (pow2_fast) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<1, true,  true,  IS_BF16>), 128, D128_1M_SMEM); }
        else           { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<1, true,  false, IS_BF16>), 128, D128_1M_SMEM); }
      } else {
        if (pow2_fast) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<1, false, true,  IS_BF16>), 128, D128_1M_SMEM); }
        else           { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<1, false, false, IS_BF16>), 128, D128_1M_SMEM); }
      }
    }
  } else if (D == 256) {
    if (has_sc) {
      if (pow2_fast) { LAUNCH_SW_WIDE((sw_prefill_d256_zeross_kernel<true,  true,  IS_BF16>), 128, D256_SMEM); }
      else           { LAUNCH_SW_WIDE((sw_prefill_d256_zeross_kernel<true,  false, IS_BF16>), 128, D256_SMEM); }
    } else {
      if (pow2_fast) { LAUNCH_SW_WIDE((sw_prefill_d256_zeross_kernel<false, true,  IS_BF16>), 128, D256_SMEM); }
      else           { LAUNCH_SW_WIDE((sw_prefill_d256_zeross_kernel<false, false, IS_BF16>), 128, D256_SMEM); }
    }
  } else {
    if (has_sc) {
      if (pow2_fast) { LAUNCH_SW_WIDE((sw_prefill_d512_wd2_kernel<true,  true,  IS_BF16>), 256, D512_SMEM); }
      else           { LAUNCH_SW_WIDE((sw_prefill_d512_wd2_kernel<true,  false, IS_BF16>), 256, D512_SMEM); }
    } else {
      if (pow2_fast) { LAUNCH_SW_WIDE((sw_prefill_d512_wd2_kernel<false, true,  IS_BF16>), 256, D512_SMEM); }
      else           { LAUNCH_SW_WIDE((sw_prefill_d512_wd2_kernel<false, false, IS_BF16>), 256, D512_SMEM); }
    }
  }
#undef LAUNCH_SW_WIDE
  launch_cold_if_bf16();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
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
  sw_prefill_impl<false>(
      q, k_cache, v_cache, out, block_table, cu_seqlens_q, seqused_k,
      max_seqlen_q, scale, window, softcap);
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
  sw_prefill_impl<true>(
      q, k_cache, v_cache, out, block_table, cu_seqlens_q, seqused_k,
      max_seqlen_q, scale, window, softcap);
}

}  // namespace attpatt_v100
