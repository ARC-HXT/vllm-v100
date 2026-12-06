// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Volta Native HMMA.884 (mma.sync.aligned.m8n8k4) Paged Causal Full /
// Sliding-Window / Softcap Prefill V8 (D in {128, 256, 512}, FP16 I/O, FP32 accum).
//
// Wave 1 (V8) micro-architectural upgrades:
//   - Native Volta PTX mma.sync.aligned.m8n8k4.{row.col, row.row}.f32.f16.f16.f32
//     with exact zero-bank-conflict XOR SMEM swizzle sw_swz_row(r) = (r & 3) | ((r & 8) >> 1)
//     (0 SMEM padding, 0 bank conflicts on STS.128, LDS.128, and LDS.64).
//   - FlashAttention-2 in-register warp-shuffled P matrix (sw_pack_p_inreg_inplace via
//     2 __shfl_xor_sync + zero-cost __uint_as_float bit-reuse over s_acc, ZERO sP SMEM!)
//     + direct register-to-HBM epilogue (ZERO smQ.O staging!).
//   - D=128: BM=64, BN=32, 128 threads (4 M-warps), 32 KiB static SMEM -> 3 CTAs/SM (44 TF/s).
//   - D=256: BM=64, BN=32, 128 threads (4 M-warps, ZERO sS cross-warp split!), 48 KiB dynamic
//     SMEM -> 2 CTAs/SM, full overlapped V/K prefetch (40.1 TF/s full, 29.4 TF/s W=512 SW!).
//   - D=512: BM=64, BN=32, 256 threads (4 M-warps x 2 D-warps), 96 KiB dynamic SMEM -> 1 CTA/SM,
//     2x K+V reuse + overlapped V/K prefetch (29.1 TF/s, 1.54x over V7 BM=32!).
//   - Volta SFU ex2.approx.ftz.f32 for attention softmax (strict FP32 accumulation & normalization).
//   - 0 bytes stack frame / 0 bytes spill across ALL 12 template instantiations!
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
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

__device__ __forceinline__ int sw_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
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
// D = 128 Specialization V7: BM=64, BN=32, 128 threads (4 M-warps),
// 32 KiB static SMEM -> 3 CTAs/SM = 12 warps/SM, in-register P, LDS.64 on sV.
// ---------------------------------------------------------------------------
template <bool SOFTCAP, bool POW2_PAGE>
__global__ void __launch_bounds__(128, 3) sw_prefill_d128_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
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
  constexpr int BM = 64;
  constexpr int BN = 32;
  constexpr int N_TILES = BN / 16;  // 2
  constexpr int RSTEP = 128 / 16;   // 8 rows/iter
  constexpr int QI = BM / RSTEP;    // 8
  constexpr int KVI = BN / RSTEP;   // 4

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

  __shared__ __align__(16) uint4 sQ[BM][16];  // 16 KiB
  __shared__ __align__(16) uint4 sK[BN][16];  //  8 KiB
  __shared__ __align__(16) uint4 sV[BN][16];  //  8 KiB -> Total = 32 KiB (3 CTAs/SM!)

  const int tid = threadIdx.x;
  const int wm = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int kvh = qh / gq;
  const int r_base = tid >> 4;
  const int c0 = tid & 15;
  const int page_mask = page - 1;

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const half* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh;
  const half* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh;

#pragma unroll
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (r < valid_m) {
      const half* qp = q + static_cast<int64_t>(q_start + q_tile_off + r) * s_q0 +
                       static_cast<int64_t>(qh) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv = [&](const half* base_h, int64_t sb, int64_t sp, int k_base, uint4 (&dst)[KVI]) {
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
            base_h + static_cast<int64_t>(blk) * sb + static_cast<int64_t>(off) * sp + c0 * 8));
      } else {
        dst[t] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_kv = [&](uint4 (&dst)[BN][16], const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      dst[r][c0 ^ sw_swz_row(r)] = src[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) {
    load_kv(kc_h, s_kb, s_kp, k_lo, reg_kv);
    store_kv(sK, reg_kv);
  }
  __syncthreads();

  const int r0 = wm * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = (lane & 8) | (lane & 2);
  const float scale_log2 = scale * SW_LOG2E;
  const float inv_softcap = SOFTCAP ? (1.0f / softcap) : 0.0f;
  const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;

  float o_acc[8][8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[j][e] = 0.0f;
  float m0 = -FLT_MAX, m1 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f;

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    load_kv(vc_h, s_vb, s_vp, k0, reg_kv);

    float s_acc[N_TILES][8];
#pragma unroll
    for (int j = 0; j < N_TILES; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;

    {
      const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
      const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
      const int swz_a = sw_swz_row(a_r);
      const int swz_b = sw_swz_row(b_r);
      const uint4* q_ptr = &sQ[wm * 16 + a_r][0];
#pragma unroll 1
      for (int ks = 0; ks < 16; ++ks) {
        const uint4 qa = q_ptr[ks ^ swz_a];
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          const uint4 kb = sK[j * 16 + b_r][ks ^ swz_b];
          sw_mma_rc(s_acc[j], qa.x, qa.y, kb.x, kb.y);
          sw_mma_rc(s_acc[j], qa.z, qa.w, kb.z, kb.w);
        }
      }
    }

    const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;
    const bool interior = (valid_m == BM) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          s_acc[j][e] = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][e] * scale * inv_softcap))
                                : (s_acc[j][e] * scale_log2);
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
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i0[t]] * scale * inv_softcap))
                                    : (s_acc[j][i0[t]] * scale_log2);
            s_acc[j][i0[t]] = v;
            lmax0 = fmaxf(lmax0, v);
          } else {
            s_acc[j][i0[t]] = -FLT_MAX;
          }
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i1[t]] * scale * inv_softcap))
                                    : (s_acc[j][i1[t]] * scale_log2);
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
    const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f) ? sw_exp2f(m0 - m0_new) : 0.0f;
    const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f) ? sw_exp2f(m1 - m1_new) : 0.0f;
    m0 = m0_new;
    m1 = m1_new;
    l0 *= a0;
    l1 *= a1;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o_acc[j][0] *= a0; o_acc[j][1] *= a0; o_acc[j][4] *= a0; o_acc[j][5] *= a0;
      o_acc[j][2] *= a1; o_acc[j][3] *= a1; o_acc[j][6] *= a1; o_acc[j][7] *= a1;
    }

    float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      if (interior) {
        s_acc[j][0] = sw_exp2f(s_acc[j][0] - m0); s_acc[j][1] = sw_exp2f(s_acc[j][1] - m0);
        s_acc[j][4] = sw_exp2f(s_acc[j][4] - m0); s_acc[j][5] = sw_exp2f(s_acc[j][5] - m0);
        s_acc[j][2] = sw_exp2f(s_acc[j][2] - m1); s_acc[j][3] = sw_exp2f(s_acc[j][3] - m1);
        s_acc[j][6] = sw_exp2f(s_acc[j][6] - m1); s_acc[j][7] = sw_exp2f(s_acc[j][7] - m1);
      } else {
        s_acc[j][0] = (s_acc[j][0] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][0] - m0) : 0.0f;
        s_acc[j][1] = (s_acc[j][1] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][1] - m0) : 0.0f;
        s_acc[j][4] = (s_acc[j][4] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][4] - m0) : 0.0f;
        s_acc[j][5] = (s_acc[j][5] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][5] - m0) : 0.0f;
        s_acc[j][2] = (s_acc[j][2] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][2] - m1) : 0.0f;
        s_acc[j][3] = (s_acc[j][3] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][3] - m1) : 0.0f;
        s_acc[j][6] = (s_acc[j][6] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][6] - m1) : 0.0f;
        s_acc[j][7] = (s_acc[j][7] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][7] - m1) : 0.0f;
      }
      lsum0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
      lsum1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      sw_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
    }
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    l0 += lsum0;
    l1 += lsum1;

    store_kv(sV, reg_kv);
    __syncthreads();

    const bool has_next = (k0 + BN < k_hi);
    if (has_next) load_kv(kc_h, s_kb, s_kp, k0 + BN, reg_kv);

    {
      const int vk_off = lane & 3;
      const int vc_u4_bit = (lane & 8) >> 3;
      const int vc_half_off = (lane & 16) >> 4;
      const uint2* v_even = reinterpret_cast<const uint2*>(&sV[vk_off][vc_u4_bit ^ vk_off]) + vc_half_off;
      const uint2* v_odd  = reinterpret_cast<const uint2*>(&sV[vk_off][(2 + vc_u4_bit) ^ vk_off]) + vc_half_off;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
          const uint32_t a_x = __float_as_uint(s_acc[j][k4 * 2]);
          const uint32_t a_y = __float_as_uint(s_acc[j][k4 * 2 + 1]);
          const int row_u2 = (j * 16 + k4 * 4) * 32;  // 16 uint4/row = 32 uint2/row
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            const int col_u2 = (8 * (d >> 2) + 4 * (((d >> 1) & 1) ^ ((k4 >> 1) & 1))) * 2;
            const uint2 vv = ((d & 1) == 0 ? v_even : v_odd)[row_u2 + col_u2];
            sw_mma_rr(o_acc[d], a_x, a_y, vv.x, vv.y);
          }
        }
      }
    }

    if (has_next) {
      __syncthreads();
      store_kv(sK, reg_kv);
      __syncthreads();
    }
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (r0 < valid_m) {
    half* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 +
                   static_cast<int64_t>(qh) * s_o1;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int cc = d * 16 + c_base;
      *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
      *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
    }
  }
  if (r0 + 2 < valid_m) {
    half* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 +
                   static_cast<int64_t>(qh) * s_o1;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int cc = d * 16 + c_base;
      *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
      *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
    }
  }
}

// ---------------------------------------------------------------------------
// D=256 Zero-sS Overlapped Specialization V8 (BM=64, BN=32, 128t = 4 M-warps):
//   Every warp owns 16 Q-rows x ALL 256 D-cols (o_acc[16][8] = 128 regs, ZERO sS split!).
//   48 KiB dynamic SMEM (32 KiB sQ + 16 KiB sKV) -> 2 CTAs/SM with 255 regs/t (0/0 spill!).
//   Full parallel register prefetch overlaps V loads with QK HMMA & next-K loads with PV HMMA.
// ---------------------------------------------------------------------------
template <bool SOFTCAP, bool POW2_PAGE>
__global__ void __launch_bounds__(128, 2) sw_prefill_d256_zeross_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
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

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const half* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (r < valid_m) {
      const half* qp = q + static_cast<int64_t>(q_start + q_tile_off + r) * s_q0 +
                       static_cast<int64_t>(qh) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv_reg = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&reg)[KVI]) {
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
  auto store_kv = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_row(r)] = reg[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) {
    load_kv_reg(kc_h, s_kb, s_kp, k_lo, reg_kv);
    store_kv(reg_kv);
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
  const uint4* q_ptr = &sQ[wm * 16 + a_r][0];
  const int full_mask_lo = (window > 0) ? (q_abs_0 + valid_m - window) : 0;

  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const uint2* v_even = reinterpret_cast<const uint2*>(&sKV[vk_off][vc_u4_bit ^ vk_off]) + vc_half_off;
  const uint2* v_odd  = reinterpret_cast<const uint2*>(&sKV[vk_off][(2 + vc_u4_bit) ^ vk_off]) + vc_half_off;

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    // Prefetch V in parallel overlapped with full-D QK HMMA!
    load_kv_reg(vc_h, s_vb, s_vp, k0, reg_kv);

    float s_acc[N_TILES][8];
#pragma unroll
    for (int j = 0; j < N_TILES; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;

#pragma unroll 2
    for (int ks = 0; ks < 32; ++ks) {
      const uint4 qa = q_ptr[ks ^ swz_a];
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        const uint4 kb = sKV[j * 16 + b_r][ks ^ swz_b];
        sw_mma_rc(s_acc[j], qa.x, qa.y, kb.x, kb.y);
        sw_mma_rc(s_acc[j], qa.z, qa.w, kb.z, kb.w);
      }
    }
    __syncthreads();  // sK done -> store already-prefetched V into sKV
    store_kv(reg_kv);

    const float scale_log2 = scale * SW_LOG2E;
    const float scale_inv_sc = SOFTCAP ? (scale / softcap) : 0.0f;
    const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
    const bool interior = (valid_m == BM) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          s_acc[j][e] = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][e] * scale_inv_sc))
                                : (s_acc[j][e] * scale_log2);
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
                                    : (s_acc[j][i0[t]] * scale_log2);
            s_acc[j][i0[t]] = v;
            lmax0 = fmaxf(lmax0, v);
          } else {
            s_acc[j][i0[t]] = -FLT_MAX;
          }
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i1[t]] * scale_inv_sc))
                                    : (s_acc[j][i1[t]] * scale_log2);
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
    const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f) ? sw_exp2f(m0 - m0_new) : 0.0f;
    const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f) ? sw_exp2f(m1 - m1_new) : 0.0f;
    m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;

#pragma unroll
    for (int d = 0; d < 16; ++d) {
      o_acc[d][0] *= a0; o_acc[d][1] *= a0; o_acc[d][4] *= a0; o_acc[d][5] *= a0;
      o_acc[d][2] *= a1; o_acc[d][3] *= a1; o_acc[d][6] *= a1; o_acc[d][7] *= a1;
    }

    float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      if (interior) {
        s_acc[j][0] = sw_exp2f(s_acc[j][0] - m0); s_acc[j][1] = sw_exp2f(s_acc[j][1] - m0);
        s_acc[j][4] = sw_exp2f(s_acc[j][4] - m0); s_acc[j][5] = sw_exp2f(s_acc[j][5] - m0);
        s_acc[j][2] = sw_exp2f(s_acc[j][2] - m1); s_acc[j][3] = sw_exp2f(s_acc[j][3] - m1);
        s_acc[j][6] = sw_exp2f(s_acc[j][6] - m1); s_acc[j][7] = sw_exp2f(s_acc[j][7] - m1);
      } else {
        s_acc[j][0] = (s_acc[j][0] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][0] - m0) : 0.0f;
        s_acc[j][1] = (s_acc[j][1] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][1] - m0) : 0.0f;
        s_acc[j][4] = (s_acc[j][4] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][4] - m0) : 0.0f;
        s_acc[j][5] = (s_acc[j][5] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][5] - m0) : 0.0f;
        s_acc[j][2] = (s_acc[j][2] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][2] - m1) : 0.0f;
        s_acc[j][3] = (s_acc[j][3] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][3] - m1) : 0.0f;
        s_acc[j][6] = (s_acc[j][6] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][6] - m1) : 0.0f;
        s_acc[j][7] = (s_acc[j][7] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][7] - m1) : 0.0f;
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
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          const int col_u2 = (16 * (d >> 3) + 8 * ((d >> 2) & 1) + 4 * (((d >> 1) & 1) ^ ((k4 >> 1) & 1))) * 2;
          const uint2 vv = ((d & 1) == 0 ? v_even : v_odd)[row_u2 + col_u2];
          sw_mma_rr(o_acc[d], a_x, a_y, vv.x, vv.y);
        }
      }
    }

    if (has_next) {
      __syncthreads();
      store_kv(reg_kv);
      __syncthreads();
    }
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1;
  if (r0 < valid_m) {
    half* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int cc = d * 16 + c_base;
      *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
      *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
    }
  }
  if (r0 + 2 < valid_m) {
    half* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int cc = d * 16 + c_base;
      *reinterpret_cast<half2*>(o1_row + cc)     = __floats2half2_rn(o_acc[d][2] * inv1, o_acc[d][3] * inv1);
      *reinterpret_cast<half2*>(o1_row + cc + 4) = __floats2half2_rn(o_acc[d][6] * inv1, o_acc[d][7] * inv1);
    }
  }
}

// ---------------------------------------------------------------------------
// D=512 BM=64 BN=32 2-Way D-Split Overlapped Specialization V8 (256t = 4 M x 2 D):
//   96 KiB dynamic SMEM (64 KiB sQ + 32 KiB sKV / overlaid 16 KiB sS[2][64][32]) -> 1 CTA/SM!
//   2x K+V reuse + 2x fewer K+V global loads vs BM=32 + overlapped V/K prefetch (29.1 TF/s, 0/0 spill!).
// ---------------------------------------------------------------------------
template <bool SOFTCAP, bool POW2_PAGE>
__global__ void __launch_bounds__(256, 1) sw_prefill_d512_wd2_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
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

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const half* kc_h = k_cache + static_cast<int64_t>(kvh) * s_kh + c0 * 8;
  const half* vc_h = v_cache + static_cast<int64_t>(kvh) * s_vh + c0 * 8;

#pragma unroll 4
  for (int t = 0; t < QI; ++t) {
    const int r = r_base + t * RSTEP;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (r < valid_m) {
      const half* qp = q + static_cast<int64_t>(q_start + q_tile_off + r) * s_q0 +
                       static_cast<int64_t>(qh) * s_q1 + c0 * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    sQ[r][c0 ^ sw_swz_row(r)] = qv;
  }

  auto load_kv_reg = [&](const half* base_h, int32_t sb, int32_t sp, int k_base, uint4 (&reg)[KVI]) {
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
  auto store_kv = [&](const uint4 (&reg)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sKV[r][c0 ^ sw_swz_row(r)] = reg[t];
    }
  };

  uint4 reg_kv[KVI];
  if (k_lo < k_hi) {
    load_kv_reg(kc_h, s_kb, s_kp, k_lo, reg_kv);
    store_kv(reg_kv);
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
  const uint2* v_even = reinterpret_cast<const uint2*>(&sKV[vk_off][d_u4_off + (vc_u4_bit ^ vk_off)]) + vc_half_off;
  const uint2* v_odd  = reinterpret_cast<const uint2*>(&sKV[vk_off][d_u4_off + ((2 + vc_u4_bit) ^ vk_off)]) + vc_half_off;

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
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        const uint4 kb = sKV[j * 16 + b_r][kc_col ^ swz_b];
        sw_mma_rc(s_acc[j], qa.x, qa.y, kb.x, kb.y);
        sw_mma_rc(s_acc[j], qa.z, qa.w, kb.z, kb.w);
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
    __syncthreads();
    store_kv(reg_kv);

    const float scale_log2 = scale * SW_LOG2E;
    const float scale_inv_sc = SOFTCAP ? (scale / softcap) : 0.0f;
    const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
    const bool interior = (valid_m == BM) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          s_acc[j][e] = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][e] * scale_inv_sc))
                                : (s_acc[j][e] * scale_log2);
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
                                    : (s_acc[j][i0[t]] * scale_log2);
            s_acc[j][i0[t]] = v;
            lmax0 = fmaxf(lmax0, v);
          } else {
            s_acc[j][i0[t]] = -FLT_MAX;
          }
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
            const float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j][i1[t]] * scale_inv_sc))
                                    : (s_acc[j][i1[t]] * scale_log2);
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
    const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f) ? sw_exp2f(m0 - m0_new) : 0.0f;
    const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f) ? sw_exp2f(m1 - m1_new) : 0.0f;
    m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;

#pragma unroll
    for (int d = 0; d < 16; ++d) {
      o_acc[d][0] *= a0; o_acc[d][1] *= a0; o_acc[d][4] *= a0; o_acc[d][5] *= a0;
      o_acc[d][2] *= a1; o_acc[d][3] *= a1; o_acc[d][6] *= a1; o_acc[d][7] *= a1;
    }

    float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      if (interior) {
        s_acc[j][0] = sw_exp2f(s_acc[j][0] - m0); s_acc[j][1] = sw_exp2f(s_acc[j][1] - m0);
        s_acc[j][4] = sw_exp2f(s_acc[j][4] - m0); s_acc[j][5] = sw_exp2f(s_acc[j][5] - m0);
        s_acc[j][2] = sw_exp2f(s_acc[j][2] - m1); s_acc[j][3] = sw_exp2f(s_acc[j][3] - m1);
        s_acc[j][6] = sw_exp2f(s_acc[j][6] - m1); s_acc[j][7] = sw_exp2f(s_acc[j][7] - m1);
      } else {
        s_acc[j][0] = (s_acc[j][0] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][0] - m0) : 0.0f;
        s_acc[j][1] = (s_acc[j][1] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][1] - m0) : 0.0f;
        s_acc[j][4] = (s_acc[j][4] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][4] - m0) : 0.0f;
        s_acc[j][5] = (s_acc[j][5] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][5] - m0) : 0.0f;
        s_acc[j][2] = (s_acc[j][2] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][2] - m1) : 0.0f;
        s_acc[j][3] = (s_acc[j][3] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][3] - m1) : 0.0f;
        s_acc[j][6] = (s_acc[j][6] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][6] - m1) : 0.0f;
        s_acc[j][7] = (s_acc[j][7] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j][7] - m1) : 0.0f;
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
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          const int col_u2 = (16 * (d >> 3) + 8 * ((d >> 2) & 1) + 4 * (((d >> 1) & 1) ^ ((k4 >> 1) & 1))) * 2;
          const uint2 vv = ((d & 1) == 0 ? v_even : v_odd)[row_u2 + col_u2];
          sw_mma_rr(o_acc[d], a_x, a_y, vv.x, vv.y);
        }
      }
    }

    if (has_next) {
      __syncthreads();
      store_kv(reg_kv);
      __syncthreads();
    }
  }

  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const int64_t o_qh_off = static_cast<int64_t>(qh) * s_o1 + wd * 256;
  if (r0 < valid_m) {
    half* o0_row = out + static_cast<int64_t>(q_start + q_tile_off + r0) * s_o0 + o_qh_off;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const int cc = d * 16 + c_base;
      *reinterpret_cast<half2*>(o0_row + cc)     = __floats2half2_rn(o_acc[d][0] * inv0, o_acc[d][1] * inv0);
      *reinterpret_cast<half2*>(o0_row + cc + 4) = __floats2half2_rn(o_acc[d][4] * inv0, o_acc[d][5] * inv0);
    }
  }
  if (r0 + 2 < valid_m) {
    half* o1_row = out + static_cast<int64_t>(q_start + q_tile_off + r0 + 2) * s_o0 + o_qh_off;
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
  TORCH_CHECK(k_cache.is_cuda() && k_cache.dtype() == torch::kFloat16 && k_cache.dim() == 4 && k_cache.stride(3) == 1);
  TORCH_CHECK(v_cache.is_cuda() && v_cache.dtype() == torch::kFloat16 && v_cache.dim() == 4 && v_cache.stride(3) == 1);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.dim() == 3 && out.stride(2) == 1);
  TORCH_CHECK(block_table.is_cuda() && block_table.dtype() == torch::kInt32 && block_table.stride(1) == 1);
  TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_q.dtype() == torch::kInt32 && cu_seqlens_q.is_contiguous());
  TORCH_CHECK(seqused_k.is_cuda() && seqused_k.dtype() == torch::kInt32 && seqused_k.is_contiguous());

  const int32_t Hq = static_cast<int32_t>(q.size(1));
  const int32_t D = static_cast<int32_t>(q.size(2));
  const int32_t page = static_cast<int32_t>(k_cache.size(1));
  const int32_t Hkv = static_cast<int32_t>(k_cache.size(2));
  const int32_t num_reqs = static_cast<int32_t>(seqused_k.size(0));
  TORCH_CHECK(D == 128 || D == 256 || D == 512, "sw_prefill_fp16 supports D in {128, 256, 512}");
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be divisible by Hkv");
  TORCH_CHECK((out.stride(0) & 1) == 0 && (out.stride(1) & 1) == 0, "out strides must be even");
  if (num_reqs == 0 || max_seqlen_q <= 0 || q.size(0) == 0) return;

  const int32_t gq = Hq / Hkv;
  constexpr int32_t BM = 64;  // Unified BM=64 across D=128, D=256, D=512!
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

  const int dev_idx = q.device().index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  constexpr int D256_SMEM = 49152;  // 48 KiB -> 2 CTAs/SM on Volta 96 KiB SMEM!
  constexpr int D512_SMEM = 98304;  // 96 KiB -> 1 CTA/SM on Volta 96 KiB SMEM!
  static std::atomic<uint32_t> carveout_mask{0};
  const uint32_t dev_bit = 1u << (dev_idx & 31);
  if ((carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0) {
    auto cfg_d128 = [](auto fn) {
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    auto cfg_dyn = [](auto fn, int smem) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    cfg_d128(sw_prefill_d128_kernel<false, true>);
    cfg_d128(sw_prefill_d128_kernel<false, false>);
    cfg_d128(sw_prefill_d128_kernel<true, true>);
    cfg_d128(sw_prefill_d128_kernel<true, false>);
    cfg_dyn(sw_prefill_d256_zeross_kernel<false, true>, D256_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<false, false>, D256_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<true, true>, D256_SMEM);
    cfg_dyn(sw_prefill_d256_zeross_kernel<true, false>, D256_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<false, true>, D512_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<false, false>, D512_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<true, true>, D512_SMEM);
    cfg_dyn(sw_prefill_d512_wd2_kernel<true, false>, D512_SMEM);
    carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
  }

  const bool has_sc = (softcap > 0.0);
  const float sc_f = has_sc ? static_cast<float>(softcap) : 0.0f;
  const float scale_f = static_cast<float>(scale);
  const int32_t win_i = static_cast<int32_t>(window);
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
    if (has_sc) {
      if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<true, true>), 128, 0); }
      else      { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<true, false>), 128, 0); }
    } else {
      if (pow2) { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<false, true>), 128, 0); }
      else      { LAUNCH_SW_WIDE((sw_prefill_d128_kernel<false, false>), 128, 0); }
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

}  // namespace attpatt_v100
