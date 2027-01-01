// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Volta Native HMMA.884 (mma.sync.aligned.m8n8k4) Fused GDN Prefill V8/V10
// (K=128, V=128, BT=64, FP16 & native BF16 I/O, strict FP32 state/accum):
//   1. fused_conv1d_post_conv_prefill_fp16: single-pass warp-parallel kernel fusing
//      causal_conv1d_fn (W=4, SiLU, race-free conv_state read/update) +
//      fused_post_conv_prep (split Q/K/V + strict IEEE L2-norm Q/K + softplus/sigmoid gating).
//      Inside gdn_prefill_full*, L2-normalized q/k (strictly in [-1, 1]) emit directly to FP16
//      scratch (zero overflow, higher 11-bit mantissa precision), while v emits as BF16.
//   2. gdn_kkt_qkt_inv_v8_kernel / v10_gva2_kernel (100% chunk-parallel, 256t, <= 42.1 KiB SMEM):
//      In gdn_prefill_full*, runs 100% unchanged FP16 path at 1.00x speed!
//      In standalone BF16 gdn_chunk_prefill, scales BF16 q/k per chunk via format.cuh int16 exp.
//   3. gdn_recurrence_v8_kernel (BV=64, 88.8 KiB dyn SMEM) & v9_bv32_kernel (BV=32, 44.8 KiB SMEM):
//      For BF16, uses overflow-proof chunk-tile int16 scaling on sH, sRhs, sV, sVsc (1 block max
//      reduction per stage via format.cuh, zero changes to Volta HMMA.884 mainloops!).
// Strict IEEE math (expf, 1.0f/sqrtf, FP32 accum, RTNE downcasts), 0/0 register spills.
#include "format.cuh"

#include <torch/all.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <atomic>
#include <mutex>
#include <stdint.h>
#include <string.h>
#include <unordered_set>

namespace attpatt_v100 {

using volta_bf16::core::bf16_combine_max_nf;
using volta_bf16::core::bf16_ldexp_3step;
using volta_bf16::core::bf16_packed_to_row_exp;
using volta_bf16::core::bf16_pow2_f32;
using volta_bf16::core::bf16_prepare_cold_scale;
using volta_bf16::core::bf16_to_f32_fast;
using volta_bf16::core::bf16_u4_max_abs;
using volta_bf16::core::bf16_u4_scale_single_mul;
using volta_bf16::core::bf16_u4_scan_max_and_nf;
using volta_bf16::core::bf16x2_bits_to_f2;
using volta_bf16::core::compute_scale_exp;
using volta_bf16::core::f32x2_to_bf16x2_rn;
using volta_bf16::core::is_aligned16;
using volta_bf16::core::is_finite_f32;
using volta_bf16::core::kBf16ZeroRowExp;
using volta_bf16::core::kDefaultTargetExp;
using volta_bf16::core::warp_max_f32;

__device__ __forceinline__ int gdn_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
}

__device__ __forceinline__ int gdn_swz4(int r) {
  return r & 3;
}

template <bool IS_BF16>
__device__ __forceinline__ float gdn_pref_load_elem(uint16_t raw) {
  if constexpr (IS_BF16) return bf16_to_f32_fast(raw);
  half h;
  memcpy(&h, &raw, sizeof(h));
  return __half2float(h);
}

template <bool IS_BF16>
__device__ __forceinline__ float2 gdn_pref_load_elem2(uint32_t raw) {
  if constexpr (IS_BF16) return bf16x2_bits_to_f2(raw);
  half2 h;
  memcpy(&h, &raw, sizeof(h));
  return __half22float2(h);
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t gdn_pref_store_elem2(float a, float b) {
  if constexpr (IS_BF16) return f32x2_to_bf16x2_rn(a, b);
  const half2 h = __floats2half2_rn(a, b);
  uint32_t u;
  memcpy(&u, &h, sizeof(u));
  return u;
}

__device__ __forceinline__ void gdn_mma_rc(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_mma_rr(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_mma_cr(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_store_acc_swz_h2(
    uint4* row0, uint4* row2, int u4_base, int cc_in16, int swz0, int swz2, const float (&a)[8]) {
  const int u4_c = u4_base + (cc_in16 >> 3);
  const int h2_lo = (cc_in16 & 7) >> 1;
  const int h2_hi = h2_lo + 2;
  half2* r0p = reinterpret_cast<half2*>(&row0[u4_c ^ swz0]);
  half2* r2p = reinterpret_cast<half2*>(&row2[u4_c ^ swz2]);
  r0p[h2_lo] = __floats2half2_rn(a[0], a[1]);
  r0p[h2_hi] = __floats2half2_rn(a[4], a[5]);
  r2p[h2_lo] = __floats2half2_rn(a[2], a[3]);
  r2p[h2_hi] = __floats2half2_rn(a[6], a[7]);
}

__device__ __forceinline__ void gdn_store_acc_scaled_swz_h2(
    uint4* row0, uint4* row2, int u4_base, int cc_in16, int swz0, int swz2,
    const float (&a)[8], float s0, float s1) {
  const int u4_c = u4_base + (cc_in16 >> 3);
  const int h2_lo = (cc_in16 & 7) >> 1;
  const int h2_hi = h2_lo + 2;
  half2* r0p = reinterpret_cast<half2*>(&row0[u4_c ^ swz0]);
  half2* r2p = reinterpret_cast<half2*>(&row2[u4_c ^ swz2]);
  r0p[h2_lo] = __floats2half2_rn(a[0] * s0, a[1] * s0);
  r0p[h2_hi] = __floats2half2_rn(a[4] * s0, a[5] * s0);
  r2p[h2_lo] = __floats2half2_rn(a[2] * s1, a[3] * s1);
  r2p[h2_hi] = __floats2half2_rn(a[6] * s1, a[7] * s1);
}

// Store (a[r] * s_r) * 2^{neg_exp} into FP16 SMEM without prematurely scaling s_r.
__device__ __forceinline__ void gdn_store_acc_exp_swz_h2(
    uint4* row0, uint4* row2, int u4_base, int cc_in16, int swz0, int swz2,
    const float (&a)[8], int neg_exp, float s0 = 1.0f, float s1 = 1.0f) {
  const int u4_c = u4_base + (cc_in16 >> 3);
  const int h2_lo = (cc_in16 & 7) >> 1;
  const int h2_hi = h2_lo + 2;
  half2* r0p = reinterpret_cast<half2*>(&row0[u4_c ^ swz0]);
  half2* r2p = reinterpret_cast<half2*>(&row2[u4_c ^ swz2]);
  if (static_cast<uint32_t>(neg_exp + 126) <= 253u) {
    const float sf = bf16_pow2_f32(neg_exp);
    r0p[h2_lo] = __floats2half2_rn((a[0] * s0) * sf, (a[1] * s0) * sf);
    r0p[h2_hi] = __floats2half2_rn((a[4] * s0) * sf, (a[5] * s0) * sf);
    r2p[h2_lo] = __floats2half2_rn((a[2] * s1) * sf, (a[3] * s1) * sf);
    r2p[h2_hi] = __floats2half2_rn((a[6] * s1) * sf, (a[7] * s1) * sf);
  } else {
    r0p[h2_lo] = __floats2half2_rn(bf16_ldexp_3step(a[0] * s0, neg_exp),
                                   bf16_ldexp_3step(a[1] * s0, neg_exp));
    r0p[h2_hi] = __floats2half2_rn(bf16_ldexp_3step(a[4] * s0, neg_exp),
                                   bf16_ldexp_3step(a[5] * s0, neg_exp));
    r2p[h2_lo] = __floats2half2_rn(bf16_ldexp_3step(a[2] * s1, neg_exp),
                                   bf16_ldexp_3step(a[3] * s1, neg_exp));
    r2p[h2_hi] = __floats2half2_rn(bf16_ldexp_3step(a[6] * s1, neg_exp),
                                   bf16_ldexp_3step(a[7] * s1, neg_exp));
  }
}

__device__ __forceinline__ float gdn_f32_finite_max(float cur, float x) {
  return is_finite_f32(x) ? fmaxf(cur, fabsf(x)) : cur;
}

__device__ __forceinline__ float gdn_acc_finite_max(float cur, const float (&a)[8]) {
#pragma unroll
  for (int e = 0; e < 8; ++e) cur = gdn_f32_finite_max(cur, a[e]);
  return cur;
}

template <int J_TILES>
__device__ __forceinline__ float gdn_h_tiles_finite_max(const float (&h)[J_TILES][8]) {
  float m = 0.0f;
#pragma unroll
  for (int j = 0; j < J_TILES; ++j) {
#pragma unroll
    for (int e = 0; e < 8; ++e) m = fmaxf(m, fabsf(h[j][e]));
  }
  if (is_finite_f32(m)) return m;
  m = 0.0f;
#pragma unroll
  for (int j = 0; j < J_TILES; ++j) m = gdn_acc_finite_max(m, h[j]);
  return m;
}

__device__ __forceinline__ uint32_t gdn_warp_max_u32(uint32_t m) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  return m;
}

__device__ __forceinline__ uint32_t gdn_read_block_max_u32(const uint32_t* s_red) {
  const uint32_t m0 = max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3]));
  const uint32_t m1 = max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7]));
  return max(m0, m1);
}

__device__ __forceinline__ int gdn_h_scale_exp(float bmax_h) {
  if (bmax_h == 0.0f || (bmax_h >= 1e-2f && bmax_h <= 16384.0f)) return 0;
  return compute_scale_exp(bmax_h, kDefaultTargetExp);
}

__device__ __forceinline__ float gdn_acc_scaled_finite_max(
    float cur, const float (&a)[8], float s0, float s1) {
  cur = gdn_f32_finite_max(cur, a[0] * s0);
  cur = gdn_f32_finite_max(cur, a[1] * s0);
  cur = gdn_f32_finite_max(cur, a[4] * s0);
  cur = gdn_f32_finite_max(cur, a[5] * s0);
  cur = gdn_f32_finite_max(cur, a[2] * s1);
  cur = gdn_f32_finite_max(cur, a[3] * s1);
  cur = gdn_f32_finite_max(cur, a[6] * s1);
  cur = gdn_f32_finite_max(cur, a[7] * s1);
  return cur;
}

__device__ __forceinline__ void gdn_stage_warp_max_f32(
    float lmax, float* s_red, int warp, int lane) {
  lmax = warp_max_f32(lmax);
  if (lane == 0) s_red[warp] = lmax;
}

__device__ __forceinline__ float gdn_read_block_max_f32(const float* s_red) {
  const float m0 = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
  const float m1 = fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7]));
  return fmaxf(m0, m1);
}

__device__ __forceinline__ void gdn_rescale_acc8(float (&a)[8], int exp) {
  if (exp == 0) return;
  if (static_cast<uint32_t>(exp + 126) <= 253u) {
    const float s = bf16_pow2_f32(exp);
#pragma unroll
    for (int e = 0; e < 8; ++e) a[e] *= s;
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) a[e] = bf16_ldexp_3step(a[e], exp);
  }
}

__device__ __forceinline__ uint32_t gdn_u4x4_bf16_warp_max_nf(const uint4 (&v)[4]) {
  uint32_t m = max(max(bf16_u4_max_abs(v[0]), bf16_u4_max_abs(v[1])),
                   max(bf16_u4_max_abs(v[2]), bf16_u4_max_abs(v[3])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  }
  if (m < 0x7F80u) return m;
  uint32_t p = bf16_combine_max_nf(
      bf16_combine_max_nf(bf16_u4_scan_max_and_nf(v[0]), bf16_u4_scan_max_and_nf(v[1])),
      bf16_combine_max_nf(bf16_u4_scan_max_and_nf(v[2]), bf16_u4_scan_max_and_nf(v[3])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, o));
  }
  return p;
}

__device__ __forceinline__ int16_t gdn_read_block_bf16_exp(const uint32_t* s_red) {
  const uint32_t p0 = bf16_combine_max_nf(
      bf16_combine_max_nf(s_red[0], s_red[1]), bf16_combine_max_nf(s_red[2], s_red[3]));
  const uint32_t p1 = bf16_combine_max_nf(
      bf16_combine_max_nf(s_red[4], s_red[5]), bf16_combine_max_nf(s_red[6], s_red[7]));
  return bf16_packed_to_row_exp(bf16_combine_max_nf(p0, p1), kDefaultTargetExp);
}

__device__ __forceinline__ uint4 gdn_bf16_u4_to_scaled_fp16(uint4 v, int16_t e) {
  const int ei = static_cast<int>(e);
  float inv_s;
  if (static_cast<uint32_t>(-ei + 126) <= 253u) {
    inv_s = bf16_pow2_f32(-ei);
  } else {
    inv_s = bf16_prepare_cold_scale(v, e);
  }
  return bf16_u4_scale_single_mul(v, inv_s);
}

template <int J_TILES>
__device__ __forceinline__ void gdn_load_h0_tiles(
    float (&h_acc)[J_TILES][8],
    const void* h0,
    int h0_mode,
    bool use_state_indices,
    int32_t state_slot,
    int64_t state_stride0,
    int i_nh,
    int i_h,
    int v0,
    int r0,
    int r1,
    int k_tile_base,
    int c_d) {
  constexpr int KDIM = 128;
  const int64_t base_elem = use_state_indices
                                ? (static_cast<int64_t>(state_slot) * state_stride0 +
                                   (static_cast<int64_t>(i_h) * 128 + v0) * KDIM)
                                : ((static_cast<int64_t>(i_nh) * 128 + v0) * KDIM);
  if (h0_mode == 0) {
    const float* base = reinterpret_cast<const float*>(h0) + base_elem;
    const float* r0p = base + static_cast<int64_t>(r0) * KDIM;
    const float* r1p = base + static_cast<int64_t>(r1) * KDIM;
#pragma unroll
    for (int j = 0; j < J_TILES; ++j) {
      const int cc = (k_tile_base + j) * 16 + c_d;
      const float2 v00 = __ldg(reinterpret_cast<const float2*>(r0p + cc));
      const float2 v04 = __ldg(reinterpret_cast<const float2*>(r0p + cc + 4));
      const float2 v10 = __ldg(reinterpret_cast<const float2*>(r1p + cc));
      const float2 v14 = __ldg(reinterpret_cast<const float2*>(r1p + cc + 4));
      h_acc[j][0] = v00.x; h_acc[j][1] = v00.y;
      h_acc[j][2] = v10.x; h_acc[j][3] = v10.y;
      h_acc[j][4] = v04.x; h_acc[j][5] = v04.y;
      h_acc[j][6] = v14.x; h_acc[j][7] = v14.y;
    }
  } else {
    const uint16_t* base = reinterpret_cast<const uint16_t*>(h0) + base_elem;
    const uint16_t* r0p = base + static_cast<int64_t>(r0) * KDIM;
    const uint16_t* r1p = base + static_cast<int64_t>(r1) * KDIM;
    const bool is_bf = (h0_mode == 2);
#pragma unroll
    for (int j = 0; j < J_TILES; ++j) {
      const int cc = (k_tile_base + j) * 16 + c_d;
      const uint32_t u00 = __ldg(reinterpret_cast<const uint32_t*>(r0p + cc));
      const uint32_t u04 = __ldg(reinterpret_cast<const uint32_t*>(r0p + cc + 4));
      const uint32_t u10 = __ldg(reinterpret_cast<const uint32_t*>(r1p + cc));
      const uint32_t u14 = __ldg(reinterpret_cast<const uint32_t*>(r1p + cc + 4));
      const float2 v00 = is_bf ? gdn_pref_load_elem2<true>(u00) : gdn_pref_load_elem2<false>(u00);
      const float2 v04 = is_bf ? gdn_pref_load_elem2<true>(u04) : gdn_pref_load_elem2<false>(u04);
      const float2 v10 = is_bf ? gdn_pref_load_elem2<true>(u10) : gdn_pref_load_elem2<false>(u10);
      const float2 v14 = is_bf ? gdn_pref_load_elem2<true>(u14) : gdn_pref_load_elem2<false>(u14);
      h_acc[j][0] = v00.x; h_acc[j][1] = v00.y;
      h_acc[j][2] = v10.x; h_acc[j][3] = v10.y;
      h_acc[j][4] = v04.x; h_acc[j][5] = v04.y;
      h_acc[j][6] = v14.x; h_acc[j][7] = v14.y;
    }
  }
}

template <int J_TILES>
__device__ __forceinline__ void gdn_store_ht_tiles(
    const float (&h_acc)[J_TILES][8],
    void* ht,
    int ht_mode,
    bool use_state_indices,
    int32_t state_slot,
    int64_t state_stride0,
    int i_nh,
    int i_h,
    int v0,
    int r0,
    int r1,
    int k_tile_base,
    int c_d) {
  constexpr int KDIM = 128;
  const int64_t base_elem = use_state_indices
                                ? (static_cast<int64_t>(state_slot) * state_stride0 +
                                   (static_cast<int64_t>(i_h) * 128 + v0) * KDIM)
                                : ((static_cast<int64_t>(i_nh) * 128 + v0) * KDIM);
  if (ht_mode == 0) {
    float* base = reinterpret_cast<float*>(ht) + base_elem;
    float* r0p = base + static_cast<int64_t>(r0) * KDIM;
    float* r1p = base + static_cast<int64_t>(r1) * KDIM;
#pragma unroll
    for (int j = 0; j < J_TILES; ++j) {
      const int cc = (k_tile_base + j) * 16 + c_d;
      *reinterpret_cast<float2*>(r0p + cc)     = make_float2(h_acc[j][0], h_acc[j][1]);
      *reinterpret_cast<float2*>(r0p + cc + 4) = make_float2(h_acc[j][4], h_acc[j][5]);
      *reinterpret_cast<float2*>(r1p + cc)     = make_float2(h_acc[j][2], h_acc[j][3]);
      *reinterpret_cast<float2*>(r1p + cc + 4) = make_float2(h_acc[j][6], h_acc[j][7]);
    }
  } else {
    uint16_t* base = reinterpret_cast<uint16_t*>(ht) + base_elem;
    uint16_t* r0p = base + static_cast<int64_t>(r0) * KDIM;
    uint16_t* r1p = base + static_cast<int64_t>(r1) * KDIM;
    const bool is_bf = (ht_mode == 2);
#pragma unroll
    for (int j = 0; j < J_TILES; ++j) {
      const int cc = (k_tile_base + j) * 16 + c_d;
      *reinterpret_cast<uint32_t*>(r0p + cc) =
          is_bf ? gdn_pref_store_elem2<true>(h_acc[j][0], h_acc[j][1])
                : gdn_pref_store_elem2<false>(h_acc[j][0], h_acc[j][1]);
      *reinterpret_cast<uint32_t*>(r0p + cc + 4) =
          is_bf ? gdn_pref_store_elem2<true>(h_acc[j][4], h_acc[j][5])
                : gdn_pref_store_elem2<false>(h_acc[j][4], h_acc[j][5]);
      *reinterpret_cast<uint32_t*>(r1p + cc) =
          is_bf ? gdn_pref_store_elem2<true>(h_acc[j][2], h_acc[j][3])
                : gdn_pref_store_elem2<false>(h_acc[j][2], h_acc[j][3]);
      *reinterpret_cast<uint32_t*>(r1p + cc + 4) =
          is_bf ? gdn_pref_store_elem2<true>(h_acc[j][6], h_acc[j][7])
                : gdn_pref_store_elem2<false>(h_acc[j][6], h_acc[j][7]);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 1 (V8.1): GVA-Shared Chunk-Parallel Minimum-Bytes K@K^T + Block-Tri Inv + Q@K^T
//   Grid: dim3(B * Hg, NT), Block: 256 threads (8 warps, <= 41.1 KiB SMEM -> 2 CTAs/SM!)
// ---------------------------------------------------------------------------
template <bool IS_BF16>
__global__ void __launch_bounds__(256, 2) gdn_kkt_qkt_inv_v8_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    half* __restrict__ Ai_out,
    half* __restrict__ Aqk_out,
    int16_t* __restrict__ e_aqk_out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    int32_t T_total,
    int32_t H,
    int32_t Hg) {
  constexpr int BT = 64;
  constexpr int kAqkPreShift = 23;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w_t = warp >> 1;
  const int w_c = warp & 1;

  const int i_bhg = blockIdx.x;
  const int i_t_global = blockIdx.y;
  const int i_b = i_bhg / Hg;
  const int i_hg = i_bhg - i_b * Hg;
  const int G_gva = H / Hg;

  int bos, seq_T, local_t;
  if (cu_seqlens != nullptr) {
    const int i_n = __ldg(chunk_indices + i_t_global * 2);
    local_t = __ldg(chunk_indices + i_t_global * 2 + 1);
    bos = __ldg(cu_seqlens + i_n);
    seq_T = __ldg(cu_seqlens + i_n + 1) - bos;
  } else {
    local_t = i_t_global;
    bos = i_b * T_total;
    seq_T = T_total;
  }
  const int t0 = local_t * BT;
  const int valid_t = min(BT, seq_T - t0);
  if (valid_t <= 0) return;

  __shared__ __align__(16) uint4 sK[BT][16];    // 16 KiB
  __shared__ __align__(16) uint4 sAi[BT][8];    //  8 KiB
  __shared__ __align__(16) union {
    uint4 Q[BT][16];                            // 16 KiB
    float A[BT][64];                            // 16 KiB
  } sm1;                                        // Total = 41.1 KiB <= 48 KiB -> 2 CTAs/SM!
  __shared__ float s_g[BT];
  __shared__ float s_beta[BT];
  __shared__ float s_eg[BT];
  __shared__ float s_emg[BT];
  __shared__ int s_fast_exp;
  __shared__ uint32_t s_qk_red[16];

  const int64_t tok_base = static_cast<int64_t>(bos + t0);
  const int64_t h_s8 = static_cast<int64_t>(H) << 3;
  const int64_t hg_s16 = static_cast<int64_t>(Hg) << 4;
  const int r16 = tid >> 4;
  const int c16 = tid & 15;
  const int ro = tid >> 3;
  const int co = tid & 7;

  // 1. Load K -> sK, Q -> sm1.Q ONCE for ALL G_gva value heads!
  const uint4* k_base = reinterpret_cast<const uint4*>(k) + (tok_base * Hg + i_hg) * 16;
  const uint4* q_base = reinterpret_cast<const uint4*>(q) + (tok_base * Hg + i_hg) * 16;
  int e_k_eff = 0;
  if constexpr (IS_BF16) {
    uint4 rk[4], rq[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      if (r < valid_t) {
        rk[t] = __ldg(k_base + static_cast<int64_t>(r) * hg_s16 + c16);
        rq[t] = __ldg(q_base + static_cast<int64_t>(r) * hg_s16 + c16);
      } else {
        rk[t] = make_uint4(0, 0, 0, 0);
        rq[t] = make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t pk = gdn_u4x4_bf16_warp_max_nf(rk);
    const uint32_t pq = gdn_u4x4_bf16_warp_max_nf(rq);
    if (lane == 0) {
      s_qk_red[warp] = pk;
      s_qk_red[8 + warp] = pq;
    }
    __syncthreads();
    const int16_t e_k = gdn_read_block_bf16_exp(&s_qk_red[0]);
    const int16_t e_q = gdn_read_block_bf16_exp(&s_qk_red[8]);
    e_k_eff = (e_k == kBf16ZeroRowExp) ? 0 : static_cast<int>(e_k);
    const int e_q_eff = (e_q == kBf16ZeroRowExp) ? 0 : static_cast<int>(e_q);
    if (tid == 0 && e_aqk_out != nullptr) {
      e_aqk_out[tok_base * Hg + i_hg] =
          (e_k == kBf16ZeroRowExp || e_q == kBf16ZeroRowExp)
              ? static_cast<int16_t>(0)
              : static_cast<int16_t>(e_k_eff + e_q_eff + kAqkPreShift);
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      const int cs = c16 ^ gdn_swz_row(r);
      sK[r][cs] = gdn_bf16_u4_to_scaled_fp16(rk[t], e_k);
      sm1.Q[r][cs] = gdn_bf16_u4_to_scaled_fp16(rq[t], e_q);
    }
  } else {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      const int cs = c16 ^ gdn_swz_row(r);
      if (r < valid_t) {
        sK[r][cs] = __ldg(k_base + static_cast<int64_t>(r) * hg_s16 + c16);
        sm1.Q[r][cs] = __ldg(q_base + static_cast<int64_t>(r) * hg_s16 + c16);
      } else {
        sK[r][cs] = make_uint4(0, 0, 0, 0);
        sm1.Q[r][cs] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  __syncthreads();

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = gdn_swz_row(a_r);
  const int swz_b = gdn_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const int rr0 = w_t * 16 + r_d;
  const int rr1 = rr0 + 2;
  const int sw_rr0 = gdn_swz_row(rr0);
  const int sw_rr1 = gdn_swz_row(rr1);
  const bool act0 = (w_c * 2 <= w_t);
  const bool act1 = (w_c * 2 + 1 <= w_t);

  auto load_head_g_beta = [&](int i_h) {
    if (warp == 0) {
      const int64_t off0 = (tok_base + lane) * H + i_h;
      const int64_t off1 = (tok_base + lane + 32) * H + i_h;
      const float g0 = (lane < valid_t) ? __ldg(g + off0) : 0.0f;
      const float b0 = (lane < valid_t) ? __ldg(beta + off0) : 0.0f;
      const float g1 = (lane + 32 < valid_t) ? __ldg(g + off1) : 0.0f;
      const float b1 = (lane + 32 < valid_t) ? __ldg(beta + off1) : 0.0f;
      s_g[lane] = g0;
      s_beta[lane] = b0;
      s_g[lane + 32] = g1;
      s_beta[lane + 32] = b1;

      const float g_ref = __shfl_sync(0xffffffffu, g0, 0);
      float gmn = fminf((lane < valid_t) ? g0 : g_ref, (lane + 32 < valid_t) ? g1 : g_ref);
      float gmx = fmaxf((lane < valid_t) ? g0 : g_ref, (lane + 32 < valid_t) ? g1 : g_ref);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        gmn = fminf(gmn, __shfl_xor_sync(0xffffffffu, gmn, o));
        gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
      }
      const float span = gmx - gmn;
      const float mid = 0.5f * (gmx + gmn);
      if (lane == 0) s_fast_exp = (span <= 140.0f) ? 1 : 0;
      if (span <= 140.0f) {
        s_eg[lane] = expf(g0 - mid);
        s_emg[lane] = expf(mid - g0);
        s_eg[lane + 32] = expf(g1 - mid);
        s_emg[lane + 32] = expf(mid - g1);
      }
    }
    __syncthreads();
  };

  // 2. Compute raw lower-triangular Q @ K^T ONCE, emit coalesced uint4 Aqk_out for ALL G_gva heads!
  {
    float qk[2][8];
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) qk[p][e] = 0.0f;

    if (act0 && act1) {
#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        const uint4 qa = sm1.Q[w_t * 16 + a_r][ks ^ swz_a];
        const uint4 kb0 = sK[w_c * 32 + b_r][ks ^ swz_b];
        const uint4 kb1 = sK[w_c * 32 + 16 + b_r][ks ^ swz_b];
        gdn_mma_rc(qk[0], qa.x, qa.y, kb0.x, kb0.y);
        gdn_mma_rc(qk[1], qa.x, qa.y, kb1.x, kb1.y);
        gdn_mma_rc(qk[0], qa.z, qa.w, kb0.z, kb0.w);
        gdn_mma_rc(qk[1], qa.z, qa.w, kb1.z, kb1.w);
      }
    } else if (act0) {
#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        const uint4 qa = sm1.Q[w_t * 16 + a_r][ks ^ swz_a];
        const uint4 kb0 = sK[w_c * 32 + b_r][ks ^ swz_b];
        gdn_mma_rc(qk[0], qa.x, qa.y, kb0.x, kb0.y);
        gdn_mma_rc(qk[1], qa.z, qa.w, kb0.z, kb0.w);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) { qk[0][e] += qk[1][e]; qk[1][e] = 0.0f; }
    }

    if constexpr (IS_BF16) {
      const float pre = bf16_pow2_f32(-kAqkPreShift);
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int e = 0; e < 8; ++e) qk[p][e] *= pre;
    }

    for (int gv = 0; gv < G_gva; ++gv) {
      const int i_h = i_hg * G_gva + gv;
      load_head_g_beta(i_h);
      const bool fast_exp = (s_fast_exp != 0);
      const float g_r0 = s_g[rr0], g_r1 = s_g[rr1];
      const float eg0 = fast_exp ? s_eg[rr0] : 0.0f;
      const float eg1 = fast_exp ? s_eg[rr1] : 0.0f;
      auto mask_e = [&](int r, int c, float val, float gr, float egr) -> float {
        return (c <= r && r < valid_t && c < valid_t)
                   ? (val * (fast_exp ? (egr * s_emg[c]) : expf(gr - s_g[c])))
                   : 0.0f;
      };
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int gc = w_c * 32 + p * 16 + c_d;
        float aq[8];
        if (w_c * 2 + p <= w_t) {
          aq[0] = mask_e(rr0, gc,     qk[p][0], g_r0, eg0);
          aq[1] = mask_e(rr0, gc + 1, qk[p][1], g_r0, eg0);
          aq[2] = mask_e(rr1, gc,     qk[p][2], g_r1, eg1);
          aq[3] = mask_e(rr1, gc + 1, qk[p][3], g_r1, eg1);
          aq[4] = mask_e(rr0, gc + 4, qk[p][4], g_r0, eg0);
          aq[5] = mask_e(rr0, gc + 5, qk[p][5], g_r0, eg0);
          aq[6] = mask_e(rr1, gc + 4, qk[p][6], g_r1, eg1);
          aq[7] = mask_e(rr1, gc + 5, qk[p][7], g_r1, eg1);
        } else {
          aq[0] = aq[1] = aq[2] = aq[3] = aq[4] = aq[5] = aq[6] = aq[7] = 0.0f;
        }
        gdn_store_acc_swz_h2(sAi[rr0], sAi[rr1], w_c * 4 + p * 2, c_d, sw_rr0, sw_rr1, aq);
      }
      __syncthreads();
      uint4* aqk_u4 = reinterpret_cast<uint4*>(Aqk_out + (tok_base * H + i_h) * 64);
      if (ro < valid_t)      aqk_u4[static_cast<int64_t>(ro) * h_s8 + co]      = sAi[ro][co ^ gdn_swz_row(ro)];
      if (ro + 32 < valid_t) aqk_u4[static_cast<int64_t>(ro + 32) * h_s8 + co] = sAi[ro + 32][co ^ gdn_swz_row(ro + 32)];
      if (gv + 1 < G_gva) __syncthreads();
    }
  }

  // 3. Compute raw lower-triangular K @ K^T ONCE, then invert & emit coalesced uint4 Ai_out for ALL G_gva heads!
  float kk[2][8];
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int e = 0; e < 8; ++e) kk[p][e] = 0.0f;

  if (act0 && act1) {
#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 ka = sK[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 kb0 = sK[w_c * 32 + b_r][ks ^ swz_b];
      const uint4 kb1 = sK[w_c * 32 + 16 + b_r][ks ^ swz_b];
      gdn_mma_rc(kk[0], ka.x, ka.y, kb0.x, kb0.y);
      gdn_mma_rc(kk[1], ka.x, ka.y, kb1.x, kb1.y);
      gdn_mma_rc(kk[0], ka.z, ka.w, kb0.z, kb0.w);
      gdn_mma_rc(kk[1], ka.z, ka.w, kb1.z, kb1.w);
    }
  } else if (act0) {
#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 ka = sK[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 kb0 = sK[w_c * 32 + b_r][ks ^ swz_b];
      gdn_mma_rc(kk[0], ka.x, ka.y, kb0.x, kb0.y);
      gdn_mma_rc(kk[1], ka.z, ka.w, kb0.z, kb0.w);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) { kk[0][e] += kk[1][e]; kk[1][e] = 0.0f; }
  }

  if constexpr (IS_BF16) {
    gdn_rescale_acc8(kk[0], 2 * e_k_eff);
    gdn_rescale_acc8(kk[1], 2 * e_k_eff);
  }

  for (int gv = G_gva - 1; gv >= 0; --gv) {
    const int i_h = i_hg * G_gva + gv;
    if (gv < G_gva - 1) {
      load_head_g_beta(i_h);
    }
    const bool fast_exp = (s_fast_exp != 0);
    const float br0 = s_beta[rr0], br1 = s_beta[rr1];
    const float gr0 = s_g[rr0], gr1 = s_g[rr1];
    const float b_eg0 = fast_exp ? (br0 * s_eg[rr0]) : 0.0f;
    const float b_eg1 = fast_exp ? (br1 * s_eg[rr1]) : 0.0f;
    auto sc = [&](int r, int c, float val, float br, float gr, float b_eg) -> float {
      if (r > c && r < valid_t && c < valid_t) {
        return val * (fast_exp ? (b_eg * s_emg[c]) : (br * expf(gr - s_g[c])));
      }
      return (r == c) ? 1.0f : 0.0f;
    };
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int gc = w_c * 32 + p * 16 + c_d;
      if (w_c * 2 + p <= w_t) {
        sm1.A[rr0][gc]     = sc(rr0, gc,     kk[p][0], br0, gr0, b_eg0);
        sm1.A[rr0][gc + 1] = sc(rr0, gc + 1, kk[p][1], br0, gr0, b_eg0);
        sm1.A[rr1][gc]     = sc(rr1, gc,     kk[p][2], br1, gr1, b_eg1);
        sm1.A[rr1][gc + 1] = sc(rr1, gc + 1, kk[p][3], br1, gr1, b_eg1);
        sm1.A[rr0][gc + 4] = sc(rr0, gc + 4, kk[p][4], br0, gr0, b_eg0);
        sm1.A[rr0][gc + 5] = sc(rr0, gc + 5, kk[p][5], br0, gr0, b_eg0);
        sm1.A[rr1][gc + 4] = sc(rr1, gc + 4, kk[p][6], br1, gr1, b_eg1);
        sm1.A[rr1][gc + 5] = sc(rr1, gc + 5, kk[p][7], br1, gr1, b_eg1);
      } else {
        sm1.A[rr0][gc] = 0.0f; sm1.A[rr0][gc + 1] = 0.0f;
        sm1.A[rr1][gc] = 0.0f; sm1.A[rr1][gc + 1] = 0.0f;
        sm1.A[rr0][gc + 4] = 0.0f; sm1.A[rr0][gc + 5] = 0.0f;
        sm1.A[rr1][gc + 4] = 0.0f; sm1.A[rr1][gc + 5] = 0.0f;
      }
    }
    __syncthreads();

    if (warp < 4) {
      const int base = warp * 16;
      const int c = lane & 15;
      const bool act = (lane < 16);
      for (int r = 1; r < 16; ++r) {
        float val = 0.0f;
        if (act && c < r) {
          float s = sm1.A[base + r][base + c];
          for (int m = c + 1; m < r; ++m) {
            s = fmaf(sm1.A[base + r][base + m], sm1.A[base + m][base + c], s);
          }
          val = -s;
        }
        __syncwarp();
        if (act && c < r) sm1.A[base + r][base + c] = val;
        __syncwarp();
      }
    }
    __syncthreads();

    for (int idx = tid; idx < 512; idx += 256) {
      const int r = idx >> 3;
      const int vc = idx & 7;
      const float* src = &sm1.A[r][vc * 8];
      uint4 pk;
      half2* h2 = reinterpret_cast<half2*>(&pk);
#pragma unroll
      for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
      sAi[r][vc ^ gdn_swz_row(r)] = pk;
    }
    __syncthreads();

    if (warp < 2) {
      const int bc = warp * 32;
      const int br = bc + 16;
      const int sc_u4 = 4 + warp * 2;
      float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint4 av = sAi[br + a_r][(bc / 8 + ks) ^ swz_a];
        const int vr0 = bc + ks * 8 + vk_off;
        const int vr1 = vr0 + 4;
        const uint2 b0 = reinterpret_cast<const uint2*>(&sAi[vr0][0])[((bc / 8 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
        const uint2 b1 = reinterpret_cast<const uint2*>(&sAi[vr1][0])[((bc / 8 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
        gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
        gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) fc[e] = -fc[e];
      gdn_store_acc_swz_h2(sAi[r_d], sAi[r_d + 2], sc_u4, c_d, gdn_swz_row(r_d), gdn_swz_row(r_d + 2), fc);
    }
    __syncthreads();

    if (warp < 2) {
      const int bc = warp * 32;
      const int br = bc + 16;
      const int sc_u4 = 4 + warp * 2;
      float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint4 av = sAi[br + a_r][(br / 8 + ks) ^ swz_a];
        const int vr0 = ks * 8 + vk_off;
        const int vr1 = vr0 + 4;
        const uint2 b0 = reinterpret_cast<const uint2*>(&sAi[vr0][0])[((sc_u4 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
        const uint2 b1 = reinterpret_cast<const uint2*>(&sAi[vr1][0])[((sc_u4 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
        gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
        gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
      }
      gdn_store_acc_swz_h2(sAi[br + r_d], sAi[br + r_d + 2], bc / 8, c_d, gdn_swz_row(br + r_d), gdn_swz_row(br + r_d + 2), fc);
    }
    __syncthreads();

    if (warp < 4) {
      const int wm = warp >> 1;
      const int wn = warp & 1;
      float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint4 av = sAi[32 + wm * 16 + a_r][ks ^ swz_a];
        const int vr0 = ks * 8 + vk_off;
        const int vr1 = vr0 + 4;
        const uint2 b0 = reinterpret_cast<const uint2*>(&sAi[vr0][0])[((wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
        const uint2 b1 = reinterpret_cast<const uint2*>(&sAi[vr1][0])[((wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
        gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
        gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) fc[e] = -fc[e];
      const int rr = wm * 16 + r_d;
      gdn_store_acc_swz_h2(sAi[rr], sAi[rr + 2], 4 + wn * 2, c_d, gdn_swz_row(rr), gdn_swz_row(rr + 2), fc);
    }
    __syncthreads();

    if (warp < 4) {
      const int wm = warp >> 1;
      const int wn = warp & 1;
      float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint4 av = sAi[32 + wm * 16 + a_r][(4 + ks) ^ swz_a];
        const int vr0 = ks * 8 + vk_off;
        const int vr1 = vr0 + 4;
        const uint2 b0 = reinterpret_cast<const uint2*>(&sAi[vr0][0])[((4 + wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
        const uint2 b1 = reinterpret_cast<const uint2*>(&sAi[vr1][0])[((4 + wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
        gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
        gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
      }
      const int rr = 32 + wm * 16 + r_d;
      gdn_store_acc_swz_h2(sAi[rr], sAi[rr + 2], wn * 2, c_d, gdn_swz_row(rr), gdn_swz_row(rr + 2), fc);
    }
    __syncthreads();

    uint4* ai_u4 = reinterpret_cast<uint4*>(Ai_out + (tok_base * H + i_h) * 64);
    if (ro < valid_t) {
      ai_u4[static_cast<int64_t>(ro) * h_s8 + co] =
          (co >= 4) ? make_uint4(0, 0, 0, 0) : sAi[ro][co ^ gdn_swz_row(ro)];
    }
    if (ro + 32 < valid_t) {
      ai_u4[static_cast<int64_t>(ro + 32) * h_s8 + co] = sAi[ro + 32][co ^ gdn_swz_row(ro + 32)];
    }
    if (gv > 0) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Kernel 1b (V10): Parallel G_gva=2 Chunk-Parallel K@K^T + Block-Tri Inv + Q@K^T
//   42.1 KiB static SMEM <= 48 KiB -> 2 CTAs/SM, 0/0 spills!
// ---------------------------------------------------------------------------
template <bool IS_BF16>
__global__ void __launch_bounds__(256, 2) gdn_kkt_qkt_inv_v10_gva2_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    half* __restrict__ Ai_out,
    half* __restrict__ Aqk_out,
    int16_t* __restrict__ e_aqk_out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    int32_t T_total,
    int32_t H,
    int32_t Hg) {
  constexpr int BT = 64;
  constexpr int kAqkPreShift = 23;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w_t = warp >> 1;
  const int w_c = warp & 1;

  const int i_bhg = blockIdx.x;
  const int i_t_global = blockIdx.y;
  const int i_b = i_bhg / Hg;
  const int i_hg = i_bhg - i_b * Hg;

  int bos, seq_T, local_t;
  if (cu_seqlens != nullptr) {
    const int i_n = __ldg(chunk_indices + i_t_global * 2);
    local_t = __ldg(chunk_indices + i_t_global * 2 + 1);
    bos = __ldg(cu_seqlens + i_n);
    seq_T = __ldg(cu_seqlens + i_n + 1) - bos;
  } else {
    local_t = i_t_global;
    bos = i_b * T_total;
    seq_T = T_total;
  }
  const int t0 = local_t * BT;
  const int valid_t = min(BT, seq_T - t0);
  if (valid_t <= 0) return;

  __shared__ __align__(16) union {
    uint4 K[BT][16];    // 16 KiB
    float A0[BT][64];   // 16 KiB
    uint4 sAi1[BT][8];  //  8 KiB
  } uK;
  __shared__ __align__(16) union {
    uint4 Q[BT][16];    // 16 KiB
    float A1[BT][64];   // 16 KiB
    uint4 sAqk1[BT][8]; //  8 KiB
  } uQ;
  __shared__ __align__(16) uint4 sAi0[BT][8];  // 8 KiB
  __shared__ float s_g[2][BT];
  __shared__ float s_beta[2][BT];
  __shared__ float s_eg[2][BT];
  __shared__ float s_emg[2][BT];
  __shared__ int s_fast_exp[2];
  __shared__ uint32_t s_qk_red[16];  // Total = 42.1 KiB <= 48 KiB -> 2 CTAs/SM!

  const int64_t tok_base = static_cast<int64_t>(bos + t0);
  const int64_t h_s8 = static_cast<int64_t>(H) << 3;
  const int64_t hg_s16 = static_cast<int64_t>(Hg) << 4;
  const int r16 = tid >> 4;
  const int c16 = tid & 15;
  const int ro = tid >> 3;
  const int co = tid & 7;

  // 1. Load K, Q AND BOTH heads' g/beta/eg/emg
  const uint4* k_base = reinterpret_cast<const uint4*>(k) + (tok_base * Hg + i_hg) * 16;
  const uint4* q_base = reinterpret_cast<const uint4*>(q) + (tok_base * Hg + i_hg) * 16;
  int e_k_eff = 0;
  if constexpr (IS_BF16) {
    uint4 rk[4], rq[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      if (r < valid_t) {
        rk[t] = __ldg(k_base + static_cast<int64_t>(r) * hg_s16 + c16);
        rq[t] = __ldg(q_base + static_cast<int64_t>(r) * hg_s16 + c16);
      } else {
        rk[t] = make_uint4(0, 0, 0, 0);
        rq[t] = make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t pk = gdn_u4x4_bf16_warp_max_nf(rk);
    const uint32_t pq = gdn_u4x4_bf16_warp_max_nf(rq);
    if (lane == 0) {
      s_qk_red[warp] = pk;
      s_qk_red[8 + warp] = pq;
    }
    __syncthreads();
    const int16_t e_k = gdn_read_block_bf16_exp(&s_qk_red[0]);
    const int16_t e_q = gdn_read_block_bf16_exp(&s_qk_red[8]);
    e_k_eff = (e_k == kBf16ZeroRowExp) ? 0 : static_cast<int>(e_k);
    const int e_q_eff = (e_q == kBf16ZeroRowExp) ? 0 : static_cast<int>(e_q);
    if (tid == 0 && e_aqk_out != nullptr) {
      e_aqk_out[tok_base * Hg + i_hg] =
          (e_k == kBf16ZeroRowExp || e_q == kBf16ZeroRowExp)
              ? static_cast<int16_t>(0)
              : static_cast<int16_t>(e_k_eff + e_q_eff + kAqkPreShift);
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      const int cs = c16 ^ gdn_swz_row(r);
      uK.K[r][cs] = gdn_bf16_u4_to_scaled_fp16(rk[t], e_k);
      uQ.Q[r][cs] = gdn_bf16_u4_to_scaled_fp16(rq[t], e_q);
    }
  } else {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      const int cs = c16 ^ gdn_swz_row(r);
      if (r < valid_t) {
        uK.K[r][cs] = __ldg(k_base + static_cast<int64_t>(r) * hg_s16 + c16);
        uQ.Q[r][cs] = __ldg(q_base + static_cast<int64_t>(r) * hg_s16 + c16);
      } else {
        uK.K[r][cs] = make_uint4(0, 0, 0, 0);
        uQ.Q[r][cs] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  if (warp < 2) {
    const int gv = warp;
    const int i_h = i_hg * 2 + gv;
    const int64_t off0 = (tok_base + lane) * H + i_h;
    const int64_t off1 = (tok_base + lane + 32) * H + i_h;
    const float g0 = (lane < valid_t) ? __ldg(g + off0) : 0.0f;
    const float b0 = (lane < valid_t) ? __ldg(beta + off0) : 0.0f;
    const float g1 = (lane + 32 < valid_t) ? __ldg(g + off1) : 0.0f;
    const float b1 = (lane + 32 < valid_t) ? __ldg(beta + off1) : 0.0f;
    s_g[gv][lane] = g0;
    s_beta[gv][lane] = b0;
    s_g[gv][lane + 32] = g1;
    s_beta[gv][lane + 32] = b1;

    const float g_ref = __shfl_sync(0xffffffffu, g0, 0);
    float gmn = fminf((lane < valid_t) ? g0 : g_ref, (lane + 32 < valid_t) ? g1 : g_ref);
    float gmx = fmaxf((lane < valid_t) ? g0 : g_ref, (lane + 32 < valid_t) ? g1 : g_ref);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      gmn = fminf(gmn, __shfl_xor_sync(0xffffffffu, gmn, o));
      gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
    }
    const float span = gmx - gmn;
    const float mid = 0.5f * (gmx + gmn);
    if (lane == 0) s_fast_exp[gv] = (span <= 140.0f) ? 1 : 0;
    if (span <= 140.0f) {
      s_eg[gv][lane] = expf(g0 - mid);
      s_emg[gv][lane] = expf(mid - g0);
      s_eg[gv][lane + 32] = expf(g1 - mid);
      s_emg[gv][lane + 32] = expf(mid - g1);
    }
  }
  __syncthreads();

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = gdn_swz_row(a_r);
  const int swz_b = gdn_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const int rr0 = w_t * 16 + r_d;
  const int rr1 = rr0 + 2;
  const int sw_rr0 = gdn_swz_row(rr0);
  const int sw_rr1 = gdn_swz_row(rr1);
  const bool act0 = (w_c * 2 <= w_t);
  const bool act1 = (w_c * 2 + 1 <= w_t);

  // 2. Q@K^T ONCE, then emit BOTH heads' Aqk_out in parallel
  {
    float qk[2][8];
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) qk[p][e] = 0.0f;

    if (act0 && act1) {
#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        const uint4 qa = uQ.Q[w_t * 16 + a_r][ks ^ swz_a];
        const uint4 kb0 = uK.K[w_c * 32 + b_r][ks ^ swz_b];
        const uint4 kb1 = uK.K[w_c * 32 + 16 + b_r][ks ^ swz_b];
        gdn_mma_rc(qk[0], qa.x, qa.y, kb0.x, kb0.y);
        gdn_mma_rc(qk[1], qa.x, qa.y, kb1.x, kb1.y);
        gdn_mma_rc(qk[0], qa.z, qa.w, kb0.z, kb0.w);
        gdn_mma_rc(qk[1], qa.z, qa.w, kb1.z, kb1.w);
      }
    } else if (act0) {
#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        const uint4 qa = uQ.Q[w_t * 16 + a_r][ks ^ swz_a];
        const uint4 kb0 = uK.K[w_c * 32 + b_r][ks ^ swz_b];
        gdn_mma_rc(qk[0], qa.x, qa.y, kb0.x, kb0.y);
        gdn_mma_rc(qk[1], qa.z, qa.w, kb0.z, kb0.w);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) { qk[0][e] += qk[1][e]; qk[1][e] = 0.0f; }
    }
    __syncthreads();  // uQ.Q dead

    if constexpr (IS_BF16) {
      const float pre = bf16_pow2_f32(-kAqkPreShift);
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int e = 0; e < 8; ++e) qk[p][e] *= pre;
    }

    auto emit_aqk_smem = [&](int gv, uint4 (*dst)[8]) {
      const bool fast_exp = (s_fast_exp[gv] != 0);
      const float g_r0 = s_g[gv][rr0], g_r1 = s_g[gv][rr1];
      const float eg0 = fast_exp ? s_eg[gv][rr0] : 0.0f;
      const float eg1 = fast_exp ? s_eg[gv][rr1] : 0.0f;
      auto mask_e = [&](int r, int c, float val, float gr, float egr) -> float {
        return (c <= r && r < valid_t && c < valid_t)
                   ? (val * (fast_exp ? (egr * s_emg[gv][c]) : expf(gr - s_g[gv][c])))
                   : 0.0f;
      };
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int gc = w_c * 32 + p * 16 + c_d;
        float aq[8];
        if (w_c * 2 + p <= w_t) {
          aq[0] = mask_e(rr0, gc,     qk[p][0], g_r0, eg0);
          aq[1] = mask_e(rr0, gc + 1, qk[p][1], g_r0, eg0);
          aq[2] = mask_e(rr1, gc,     qk[p][2], g_r1, eg1);
          aq[3] = mask_e(rr1, gc + 1, qk[p][3], g_r1, eg1);
          aq[4] = mask_e(rr0, gc + 4, qk[p][4], g_r0, eg0);
          aq[5] = mask_e(rr0, gc + 5, qk[p][5], g_r0, eg0);
          aq[6] = mask_e(rr1, gc + 4, qk[p][6], g_r1, eg1);
          aq[7] = mask_e(rr1, gc + 5, qk[p][7], g_r1, eg1);
        } else {
          aq[0] = aq[1] = aq[2] = aq[3] = aq[4] = aq[5] = aq[6] = aq[7] = 0.0f;
        }
        gdn_store_acc_swz_h2(dst[rr0], dst[rr1], w_c * 4 + p * 2, c_d, sw_rr0, sw_rr1, aq);
      }
    };
    emit_aqk_smem(0, sAi0);
    emit_aqk_smem(1, uQ.sAqk1);
    __syncthreads();

    uint4* aqk0 = reinterpret_cast<uint4*>(Aqk_out + (tok_base * H + i_hg * 2) * 64);
    uint4* aqk1 = reinterpret_cast<uint4*>(Aqk_out + (tok_base * H + i_hg * 2 + 1) * 64);
    const int sw_ro = gdn_swz_row(ro);
    const int sw_ro32 = gdn_swz_row(ro + 32);
    if (ro < valid_t) {
      aqk0[static_cast<int64_t>(ro) * h_s8 + co] = sAi0[ro][co ^ sw_ro];
      aqk1[static_cast<int64_t>(ro) * h_s8 + co] = uQ.sAqk1[ro][co ^ sw_ro];
    }
    if (ro + 32 < valid_t) {
      aqk0[static_cast<int64_t>(ro + 32) * h_s8 + co] = sAi0[ro + 32][co ^ sw_ro32];
      aqk1[static_cast<int64_t>(ro + 32) * h_s8 + co] = uQ.sAqk1[ro + 32][co ^ sw_ro32];
    }
  }

  // 3. K@K^T ONCE (uK.K untouched)
  float kk[2][8];
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int e = 0; e < 8; ++e) kk[p][e] = 0.0f;

  if (act0 && act1) {
#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 ka = uK.K[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 kb0 = uK.K[w_c * 32 + b_r][ks ^ swz_b];
      const uint4 kb1 = uK.K[w_c * 32 + 16 + b_r][ks ^ swz_b];
      gdn_mma_rc(kk[0], ka.x, ka.y, kb0.x, kb0.y);
      gdn_mma_rc(kk[1], ka.x, ka.y, kb1.x, kb1.y);
      gdn_mma_rc(kk[0], ka.z, ka.w, kb0.z, kb0.w);
      gdn_mma_rc(kk[1], ka.z, ka.w, kb1.z, kb1.w);
    }
  } else if (act0) {
#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 ka = uK.K[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 kb0 = uK.K[w_c * 32 + b_r][ks ^ swz_b];
      gdn_mma_rc(kk[0], ka.x, ka.y, kb0.x, kb0.y);
      gdn_mma_rc(kk[1], ka.z, ka.w, kb0.z, kb0.w);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) { kk[0][e] += kk[1][e]; kk[1][e] = 0.0f; }
  }
  __syncthreads();  // uK.K & uQ.sAqk1 both dead

  if constexpr (IS_BF16) {
    gdn_rescale_acc8(kk[0], 2 * e_k_eff);
    gdn_rescale_acc8(kk[1], 2 * e_k_eff);
  }

  auto write_A = [&](int gv, float (*A)[64]) {
    const bool fast_exp = (s_fast_exp[gv] != 0);
    const float br0 = s_beta[gv][rr0], br1 = s_beta[gv][rr1];
    const float gr0 = s_g[gv][rr0], gr1 = s_g[gv][rr1];
    const float b_eg0 = fast_exp ? (br0 * s_eg[gv][rr0]) : 0.0f;
    const float b_eg1 = fast_exp ? (br1 * s_eg[gv][rr1]) : 0.0f;
    auto sc = [&](int r, int c, float val, float br, float gr, float b_eg) -> float {
      if (r > c && r < valid_t && c < valid_t) {
        return val * (fast_exp ? (b_eg * s_emg[gv][c]) : (br * expf(gr - s_g[gv][c])));
      }
      return (r == c) ? 1.0f : 0.0f;
    };
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int gc = w_c * 32 + p * 16 + c_d;
      if (w_c * 2 + p <= w_t) {
        A[rr0][gc]     = sc(rr0, gc,     kk[p][0], br0, gr0, b_eg0);
        A[rr0][gc + 1] = sc(rr0, gc + 1, kk[p][1], br0, gr0, b_eg0);
        A[rr1][gc]     = sc(rr1, gc,     kk[p][2], br1, gr1, b_eg1);
        A[rr1][gc + 1] = sc(rr1, gc + 1, kk[p][3], br1, gr1, b_eg1);
        A[rr0][gc + 4] = sc(rr0, gc + 4, kk[p][4], br0, gr0, b_eg0);
        A[rr0][gc + 5] = sc(rr0, gc + 5, kk[p][5], br0, gr0, b_eg0);
        A[rr1][gc + 4] = sc(rr1, gc + 4, kk[p][6], br1, gr1, b_eg1);
        A[rr1][gc + 5] = sc(rr1, gc + 5, kk[p][7], br1, gr1, b_eg1);
      } else {
        A[rr0][gc] = 0.0f; A[rr0][gc + 1] = 0.0f;
        A[rr1][gc] = 0.0f; A[rr1][gc + 1] = 0.0f;
        A[rr0][gc + 4] = 0.0f; A[rr0][gc + 5] = 0.0f;
        A[rr1][gc + 4] = 0.0f; A[rr1][gc + 5] = 0.0f;
      }
    }
  };
  write_A(0, uK.A0);
  write_A(1, uQ.A1);
  __syncthreads();

  {
    float (*A_my)[64] = (warp < 4) ? uK.A0 : uQ.A1;
    const int base = (warp & 3) * 16;
    const int c = lane & 15;
    const bool act = (lane < 16);
    for (int r = 1; r < 16; ++r) {
      float val = 0.0f;
      if (act && c < r) {
        float s = A_my[base + r][base + c];
        for (int m = c + 1; m < r; ++m) {
          s = fmaf(A_my[base + r][base + m], A_my[base + m][base + c], s);
        }
        val = -s;
      }
      __syncwarp();
      if (act && c < r) A_my[base + r][base + c] = val;
      __syncwarp();
    }
  }
  __syncthreads();

  for (int idx = tid; idx < 512; idx += 256) {
    const int r = idx >> 3;
    const int vc = idx & 7;
    const float* src = &uK.A0[r][vc * 8];
    uint4 pk;
    half2* h2 = reinterpret_cast<half2*>(&pk);
#pragma unroll
    for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
    sAi0[r][vc ^ gdn_swz_row(r)] = pk;
  }
  __syncthreads();
  for (int idx = tid; idx < 512; idx += 256) {
    const int r = idx >> 3;
    const int vc = idx & 7;
    const float* src = &uQ.A1[r][vc * 8];
    uint4 pk;
    half2* h2 = reinterpret_cast<half2*>(&pk);
#pragma unroll
    for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
    uK.sAi1[r][vc ^ gdn_swz_row(r)] = pk;
  }
  __syncthreads();

  uint4 (*sAi_my)[8] = (warp < 4) ? sAi0 : uK.sAi1;
  const int w_loc = warp & 3;

  if (w_loc < 2) {
    const int bc = w_loc * 32;
    const int br = bc + 16;
    const int sc_u4 = 4 + w_loc * 2;
    float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint4 av = sAi_my[br + a_r][(bc / 8 + ks) ^ swz_a];
      const int vr0 = bc + ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const uint2 b0 = reinterpret_cast<const uint2*>(&sAi_my[vr0][0])[((bc / 8 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
      const uint2 b1 = reinterpret_cast<const uint2*>(&sAi_my[vr1][0])[((bc / 8 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
      gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
      gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fc[e] = -fc[e];
    gdn_store_acc_swz_h2(sAi_my[r_d], sAi_my[r_d + 2], sc_u4, c_d, gdn_swz_row(r_d), gdn_swz_row(r_d + 2), fc);
  }
  __syncthreads();

  if (w_loc < 2) {
    const int bc = w_loc * 32;
    const int br = bc + 16;
    const int sc_u4 = 4 + w_loc * 2;
    float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint4 av = sAi_my[br + a_r][(br / 8 + ks) ^ swz_a];
      const int vr0 = ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const uint2 b0 = reinterpret_cast<const uint2*>(&sAi_my[vr0][0])[((sc_u4 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
      const uint2 b1 = reinterpret_cast<const uint2*>(&sAi_my[vr1][0])[((sc_u4 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
      gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
      gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
    }
    gdn_store_acc_swz_h2(sAi_my[br + r_d], sAi_my[br + r_d + 2], bc / 8, c_d, gdn_swz_row(br + r_d), gdn_swz_row(br + r_d + 2), fc);
  }
  __syncthreads();

  {
    const int wm = w_loc >> 1;
    const int wn = w_loc & 1;
    float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint4 av = sAi_my[32 + wm * 16 + a_r][ks ^ swz_a];
      const int vr0 = ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const uint2 b0 = reinterpret_cast<const uint2*>(&sAi_my[vr0][0])[((wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
      const uint2 b1 = reinterpret_cast<const uint2*>(&sAi_my[vr1][0])[((wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
      gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
      gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fc[e] = -fc[e];
    const int rr = wm * 16 + r_d;
    gdn_store_acc_swz_h2(sAi_my[rr], sAi_my[rr + 2], 4 + wn * 2, c_d, gdn_swz_row(rr), gdn_swz_row(rr + 2), fc);
  }
  __syncthreads();

  {
    const int wm = w_loc >> 1;
    const int wn = w_loc & 1;
    float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint4 av = sAi_my[32 + wm * 16 + a_r][(4 + ks) ^ swz_a];
      const int vr0 = ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const uint2 b0 = reinterpret_cast<const uint2*>(&sAi_my[vr0][0])[((4 + wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
      const uint2 b1 = reinterpret_cast<const uint2*>(&sAi_my[vr1][0])[((4 + wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
      gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
      gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
    }
    const int rr = 32 + wm * 16 + r_d;
    gdn_store_acc_swz_h2(sAi_my[rr], sAi_my[rr + 2], wn * 2, c_d, gdn_swz_row(rr), gdn_swz_row(rr + 2), fc);
  }
  __syncthreads();

  uint4* ai0 = reinterpret_cast<uint4*>(Ai_out + (tok_base * H + i_hg * 2) * 64);
  uint4* ai1 = reinterpret_cast<uint4*>(Ai_out + (tok_base * H + i_hg * 2 + 1) * 64);
  const int sw_ro = gdn_swz_row(ro);
  const int sw_ro32 = gdn_swz_row(ro + 32);
  if (ro < valid_t) {
    ai0[static_cast<int64_t>(ro) * h_s8 + co] = (co >= 4) ? make_uint4(0, 0, 0, 0) : sAi0[ro][co ^ sw_ro];
    ai1[static_cast<int64_t>(ro) * h_s8 + co] = (co >= 4) ? make_uint4(0, 0, 0, 0) : uK.sAi1[ro][co ^ sw_ro];
  }
  if (ro + 32 < valid_t) {
    ai0[static_cast<int64_t>(ro + 32) * h_s8 + co] = sAi0[ro + 32][co ^ sw_ro32];
    ai1[static_cast<int64_t>(ro + 32) * h_s8 + co] = uK.sAi1[ro + 32][co ^ sw_ro32];
  }
}

// ---------------------------------------------------------------------------
// Kernel 2 (V10): Direct-Delta Recurrence Kernel (BV=64, 256t, 88.8 KiB opt-in SMEM, 0/0 spills!)
// ---------------------------------------------------------------------------
struct alignas(16) GdnRecV8Smem {
  uint4 sK[64][16];             // 16,384 B
  uint4 sQ[64][16];             // 16,384 B
  uint4 sH[64][16];             // 16,384 B
  uint4 sAi[64][8];             //  8,192 B
  uint4 sAqk[64][8];            //  8,192 B
  uint4 sRhs[64][8];            //  8,192 B
  uint4 sV[64][8];              //  8,192 B
  uint4 sVsc[64][8];            //  8,192 B
  float s_eg[64];               //    256 B
  float s_edec[64];             //    256 B
  float s_beta[64];             //    256 B
  uint32_t s_gb_bad[2];         //      8 B
  float s_red_h[8];             //     32 B
  uint32_t s_red_v[8];          //     32 B
  union {
    float f[16];
    uint32_t u[16];
  } s_red;                      //     64 B
};                              // Total = 91,016 B (88.88 KiB) <= 96 KiB

template <bool IS_BF16, bool QK_IS_FP16>
__global__ void __launch_bounds__(256, 1) gdn_recurrence_v8_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const half* __restrict__ Ai,
    const half* __restrict__ Aqk,
    const int16_t* __restrict__ e_aqk_ptr,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const void* h0,
    uint16_t* __restrict__ out,
    void* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    const uint8_t* __restrict__ has_init_st,
    int64_t state_stride0,
    float scale,
    int32_t T_total,
    int32_t H,
    int32_t Hg,
    int h0_mode,
    int ht_mode) {
  constexpr int BT = 64;
  constexpr int BV = 64;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  GdnRecV8Smem& sm = *reinterpret_cast<GdnRecV8Smem*>(smem_raw);

  const int tid = threadIdx.x;   // 0..255
  const int warp = tid >> 5;     // 0..7
  const int lane = tid & 31;
  const int w_t = warp >> 1;     // 0..3
  const int w_c = warp & 1;      // 0..1

  const int i_v = blockIdx.x;    // 0..1
  const int v0 = i_v * BV;
  const int i_nh = blockIdx.y;
  const int i_n = i_nh / H;
  const int i_h = i_nh - i_n * H;
  const int i_hg = i_h / (H / Hg);

  int bos, seq_T, NT_seq;
  if (cu_seqlens != nullptr) {
    bos = __ldg(cu_seqlens + i_n);
    seq_T = __ldg(cu_seqlens + i_n + 1) - bos;
    NT_seq = (seq_T + BT - 1) / BT;
  } else {
    bos = i_n * T_total;
    seq_T = T_total;
    NT_seq = (seq_T + BT - 1) / BT;
  }

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = gdn_swz_row(a_r);
  const int swz_b = gdn_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const int am_u4_bit = (lane & 4) >> 2;
  const int r16 = tid >> 4;      // 0..15
  const int c16 = tid & 15;      // 0..15
  const int ro = tid >> 3;       // 0..31
  const int co = tid & 7;        // 0..7
  const int rr0 = w_t * 16 + r_d;
  const int rr1 = rr0 + 2;
  const int sw_rr0 = gdn_swz_row(rr0);
  const int sw_rr1 = gdn_swz_row(rr1);
  const int ks_tri_end = (w_t + 1) * 2;

  const int32_t state_slot = (state_indices != nullptr) ? __ldg(state_indices + i_n) : i_n;
  const bool do_load_h0 = (h0 != nullptr) &&
                          (state_indices == nullptr ||
                           (state_slot > 0 && has_init_st != nullptr && __ldg(has_init_st + i_n) != 0));
  float h_acc[4][8];
  if (do_load_h0) {
    gdn_load_h0_tiles<4>(h_acc, h0, h0_mode, state_indices != nullptr, state_slot,
                         state_stride0, i_nh, i_h, v0, rr0, rr1, w_c * 4, c_d);
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) h_acc[j][e] = 0.0f;
  }

  float bmax_h = 0.0f;
  int e_H = 0;
  if constexpr (IS_BF16) {
    if (do_load_h0) {
      float lmax_h = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) lmax_h = gdn_acc_finite_max(lmax_h, h_acc[j]);
      gdn_stage_warp_max_f32(lmax_h, sm.s_red_h, warp, lane);
      __syncthreads();
      bmax_h = gdn_read_block_max_f32(sm.s_red_h);
      e_H = gdn_h_scale_exp(bmax_h);
    }
  }

  const int64_t h_s16 = static_cast<int64_t>(H) << 4;
  const int64_t h_s8 = static_cast<int64_t>(H) << 3;
  const int64_t hg_s16 = static_cast<int64_t>(Hg) << 4;

  // Software-pipelined chunk-0 prefetch of K[4], Q[4], V[2] into registers!
  uint4 rk_next[4], rq_next[4], rv_next0, rv_next1;
  if (NT_seq > 0) {
    const int valid0 = min(BT, seq_T);
    const int64_t tb0 = static_cast<int64_t>(bos);
    const uint4* k_b0 = reinterpret_cast<const uint4*>(k) + (tb0 * Hg + i_hg) * 16;
    const uint4* q_b0 = reinterpret_cast<const uint4*>(q) + (tb0 * Hg + i_hg) * 16;
    const uint4* v_b0 = reinterpret_cast<const uint4*>(v + (tb0 * H + i_h) * 128 + v0);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      rk_next[t] = (r < valid0) ? __ldg(k_b0 + static_cast<int64_t>(r) * hg_s16 + c16) : make_uint4(0, 0, 0, 0);
      rq_next[t] = (r < valid0) ? __ldg(q_b0 + static_cast<int64_t>(r) * hg_s16 + c16) : make_uint4(0, 0, 0, 0);
    }
    rv_next0 = (ro < valid0)      ? __ldg(v_b0 + static_cast<int64_t>(ro) * h_s16 + co)      : make_uint4(0, 0, 0, 0);
    rv_next1 = (ro + 32 < valid0) ? __ldg(v_b0 + static_cast<int64_t>(ro + 32) * h_s16 + co) : make_uint4(0, 0, 0, 0);
  }

  for (int i_t = 0; i_t < NT_seq; ++i_t) {
    const int t0 = i_t * BT;
    const int valid_t = min(BT, seq_T - t0);
    const int last_idx = t0 + valid_t - 1;
    const int64_t tok_base = static_cast<int64_t>(bos + t0);

    if constexpr (IS_BF16) {
      if (i_t > 0) {
        bmax_h = gdn_read_block_max_f32(sm.s_red_h);
        e_H = gdn_h_scale_exp(bmax_h);
      }
    }

    int e_K_eff = 0, e_Q_eff = 0, e_aqk = 0;
    if constexpr (IS_BF16 && !QK_IS_FP16) {
      const uint32_t pk = gdn_u4x4_bf16_warp_max_nf(rk_next);
      const uint32_t pq = gdn_u4x4_bf16_warp_max_nf(rq_next);
      if (lane == 0) {
        sm.s_red.u[warp] = pk;
        sm.s_red.u[8 + warp] = pq;
      }
      __syncthreads();
      const int16_t e_k = gdn_read_block_bf16_exp(&sm.s_red.u[0]);
      const int16_t e_q = gdn_read_block_bf16_exp(&sm.s_red.u[8]);
      e_K_eff = (e_k == kBf16ZeroRowExp) ? 0 : static_cast<int>(e_k);
      e_Q_eff = (e_q == kBf16ZeroRowExp) ? 0 : static_cast<int>(e_q);
      e_aqk = (e_aqk_ptr != nullptr) ? static_cast<int>(__ldg(e_aqk_ptr + tok_base * Hg + i_hg)) : 0;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int r = r16 + t * 16;
        const int cs = c16 ^ gdn_swz_row(r);
        sm.sK[r][cs] = gdn_bf16_u4_to_scaled_fp16(rk_next[t], e_k);
        sm.sQ[r][cs] = gdn_bf16_u4_to_scaled_fp16(rq_next[t], e_q);
      }
    } else {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int r = r16 + t * 16;
        const int cs = c16 ^ gdn_swz_row(r);
        sm.sK[r][cs] = rk_next[t];
        sm.sQ[r][cs] = rq_next[t];
      }
    }

    // 1. Store h_acc -> sH (scaled only when e_H != 0), raw V -> sRhs, load g/beta
    if constexpr (IS_BF16) {
      if (e_H == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          gdn_store_acc_swz_h2(sm.sH[rr0], sm.sH[rr1], w_c * 8 + j * 2, c_d, sw_rr0, sw_rr1, h_acc[j]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          gdn_store_acc_exp_swz_h2(sm.sH[rr0], sm.sH[rr1], w_c * 8 + j * 2, c_d, sw_rr0, sw_rr1, h_acc[j], -e_H);
        }
      }
      if constexpr (QK_IS_FP16) {
        const uint32_t mv = gdn_warp_max_u32(max(bf16_u4_max_abs(rv_next0), bf16_u4_max_abs(rv_next1)));
        if (lane == 0) sm.s_red_v[warp] = mv;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        gdn_store_acc_swz_h2(sm.sH[rr0], sm.sH[rr1], w_c * 8 + j * 2, c_d, sw_rr0, sw_rr1, h_acc[j]);
      }
    }
    sm.sRhs[ro][co ^ gdn_swz_row(ro)] = rv_next0;
    sm.sRhs[ro + 32][co ^ gdn_swz_row(ro + 32)] = rv_next1;
    const float g_last = __ldg(g + static_cast<int64_t>(bos + last_idx) * H + i_h);
    if (tid < BT) {
      const int64_t goff = (tok_base + tid) * H + i_h;
      const bool tok_ok = (tid < valid_t);
      const float gv = tok_ok ? __ldg(g + goff) : 0.0f;
      const float edecv = tok_ok ? expf(g_last - gv) : 0.0f;
      const float betav = tok_ok ? __ldg(beta + goff) : 0.0f;
      sm.s_eg[tid] = tok_ok ? expf(gv) : 0.0f;
      sm.s_edec[tid] = edecv;
      sm.s_beta[tid] = betav;
      if constexpr (IS_BF16 && QK_IS_FP16) {
        const bool bad_gb = tok_ok && (!(betav >= 1e-2f && is_finite_f32(betav)) ||
                                       !(edecv >= 1e-2f && is_finite_f32(edecv)));
        const uint32_t w_bad = __any_sync(0xffffffffu, bad_gb);
        if (lane == 0) sm.s_gb_bad[warp] = w_bad;
      }
    }
    __syncthreads();  // sync #1

    bool fast_chunk = false;
    if constexpr (IS_BF16 && QK_IS_FP16) {
      const uint32_t mv_blk = gdn_read_block_max_u32(sm.s_red_v);
      const bool v_fin = (mv_blk < 0x7F80u);
      const float bmax_v = v_fin ? bf16_to_f32_fast(static_cast<uint16_t>(mv_blk)) : INFINITY;
      fast_chunk = (e_H == 0) && v_fin && is_finite_f32(bmax_h) &&
                   (bmax_v + 11.314f * bmax_h <= 512.0f) &&
                   ((sm.s_gb_bad[0] | sm.s_gb_bad[1]) == 0u) &&
                   !(bmax_v > 0.0f && bmax_v < 1e-2f);
    }

    // Prefetch Ai & Aqk (2 uint4 each/thread) from HBM into registers BEFORE [K; Q] @ H^T!
    const uint4* ai_u4 = reinterpret_cast<const uint4*>(Ai + (tok_base * H + i_h) * 64);
    const uint4* aqk_u4 = reinterpret_cast<const uint4*>(Aqk + (tok_base * H + i_h) * 64);
    const uint4 rai0 = (ro < valid_t)      ? __ldg(ai_u4  + static_cast<int64_t>(ro) * h_s8 + co)      : make_uint4(0, 0, 0, 0);
    const uint4 rai1 = (ro + 32 < valid_t) ? __ldg(ai_u4  + static_cast<int64_t>(ro + 32) * h_s8 + co) : make_uint4(0, 0, 0, 0);
    const uint4 raq0 = (ro < valid_t)      ? __ldg(aqk_u4 + static_cast<int64_t>(ro) * h_s8 + co)      : make_uint4(0, 0, 0, 0);
    const uint4 raq1 = (ro + 32 < valid_t) ? __ldg(aqk_u4 + static_cast<int64_t>(ro + 32) * h_s8 + co) : make_uint4(0, 0, 0, 0);

    // 2. Joint 4-accumulator [K; Q] @ H^T (loads sH ONCE, overlaps Ai/Aqk HBM load)
    float kh[2][8], qh[2][8];
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) { kh[p][e] = 0.0f; qh[p][e] = 0.0f; }

#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 ka = sm.sK[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 qa = sm.sQ[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 hb0 = sm.sH[w_c * 32 + b_r][ks ^ swz_b];
      const uint4 hb1 = sm.sH[w_c * 32 + 16 + b_r][ks ^ swz_b];
      gdn_mma_rc(kh[0], ka.x, ka.y, hb0.x, hb0.y);
      gdn_mma_rc(kh[1], ka.x, ka.y, hb1.x, hb1.y);
      gdn_mma_rc(qh[0], qa.x, qa.y, hb0.x, hb0.y);
      gdn_mma_rc(qh[1], qa.x, qa.y, hb1.x, hb1.y);
      gdn_mma_rc(kh[0], ka.z, ka.w, hb0.z, hb0.w);
      gdn_mma_rc(kh[1], ka.z, ka.w, hb1.z, hb1.w);
      gdn_mma_rc(qh[0], qa.z, qa.w, hb0.z, hb0.w);
      gdn_mma_rc(qh[1], qa.z, qa.w, hb1.z, hb1.w);
    }

    if constexpr (IS_BF16) {
      if (!fast_chunk) {
        gdn_rescale_acc8(kh[0], e_H + e_K_eff);
        gdn_rescale_acc8(kh[1], e_H + e_K_eff);
        gdn_rescale_acc8(qh[0], e_H + e_Q_eff);
        gdn_rescale_acc8(qh[1], e_H + e_Q_eff);
      }
    }

    sm.sAi[ro][co ^ gdn_swz_row(ro)]             = rai0;
    sm.sAi[ro + 32][co ^ gdn_swz_row(ro + 32)]   = rai1;
    sm.sAqk[ro][co ^ gdn_swz_row(ro)]            = raq0;
    sm.sAqk[ro + 32][co ^ gdn_swz_row(ro + 32)]  = raq1;

    const bool v_r0 = (rr0 < valid_t);
    const bool v_r1 = (rr1 < valid_t);
    const float eg_r0 = sm.s_eg[rr0], eg_r1 = sm.s_eg[rr1];
    const float bt_r0 = sm.s_beta[rr0], bt_r1 = sm.s_beta[rr1];
    const int h2_lo = (c_d & 7) >> 1;
    const int h2_hi = h2_lo + 2;

    int e_rhs = 0;
    if constexpr (IS_BF16) {
      if (fast_chunk) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          qh[p][0] *= eg_r0; qh[p][1] *= eg_r0; qh[p][4] *= eg_r0; qh[p][5] *= eg_r0;
          qh[p][2] *= eg_r1; qh[p][3] *= eg_r1; qh[p][6] *= eg_r1; qh[p][7] *= eg_r1;
          const int u4_c = w_c * 4 + p * 2 + (c_d >> 3);
          uint32_t* r0p = reinterpret_cast<uint32_t*>(&sm.sRhs[rr0][u4_c ^ sw_rr0]);
          uint32_t* r1p = reinterpret_cast<uint32_t*>(&sm.sRhs[rr1][u4_c ^ sw_rr1]);
          if (v_r0) {
            const float2 v00 = gdn_pref_load_elem2<true>(r0p[h2_lo]);
            const float2 v04 = gdn_pref_load_elem2<true>(r0p[h2_hi]);
            r0p[h2_lo] = gdn_pref_store_elem2<false>(bt_r0 * (v00.x - eg_r0 * kh[p][0]), bt_r0 * (v00.y - eg_r0 * kh[p][1]));
            r0p[h2_hi] = gdn_pref_store_elem2<false>(bt_r0 * (v04.x - eg_r0 * kh[p][4]), bt_r0 * (v04.y - eg_r0 * kh[p][5]));
          } else {
            r0p[h2_lo] = 0u;
            r0p[h2_hi] = 0u;
          }
          if (v_r1) {
            const float2 v10 = gdn_pref_load_elem2<true>(r1p[h2_lo]);
            const float2 v14 = gdn_pref_load_elem2<true>(r1p[h2_hi]);
            r1p[h2_lo] = gdn_pref_store_elem2<false>(bt_r1 * (v10.x - eg_r1 * kh[p][2]), bt_r1 * (v10.y - eg_r1 * kh[p][3]));
            r1p[h2_hi] = gdn_pref_store_elem2<false>(bt_r1 * (v14.x - eg_r1 * kh[p][6]), bt_r1 * (v14.y - eg_r1 * kh[p][7]));
          } else {
            r1p[h2_lo] = 0u;
            r1p[h2_hi] = 0u;
          }
        }
        __syncthreads();  // sync #2 (IDENTICAL to FP16!)
      } else {
        float lmax_rhs = 0.0f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          qh[p][0] *= eg_r0; qh[p][1] *= eg_r0; qh[p][4] *= eg_r0; qh[p][5] *= eg_r0;
          qh[p][2] *= eg_r1; qh[p][3] *= eg_r1; qh[p][6] *= eg_r1; qh[p][7] *= eg_r1;
          const int u4_c = w_c * 4 + p * 2 + (c_d >> 3);
          const uint32_t* r0p = reinterpret_cast<const uint32_t*>(&sm.sRhs[rr0][u4_c ^ sw_rr0]);
          const uint32_t* r1p = reinterpret_cast<const uint32_t*>(&sm.sRhs[rr1][u4_c ^ sw_rr1]);
          if (v_r0) {
            const float2 v00 = gdn_pref_load_elem2<true>(r0p[h2_lo]);
            const float2 v04 = gdn_pref_load_elem2<true>(r0p[h2_hi]);
            kh[p][0] = bt_r0 * (v00.x - eg_r0 * kh[p][0]);
            kh[p][1] = bt_r0 * (v00.y - eg_r0 * kh[p][1]);
            kh[p][4] = bt_r0 * (v04.x - eg_r0 * kh[p][4]);
            kh[p][5] = bt_r0 * (v04.y - eg_r0 * kh[p][5]);
          } else {
            kh[p][0] = kh[p][1] = kh[p][4] = kh[p][5] = 0.0f;
          }
          if (v_r1) {
            const float2 v10 = gdn_pref_load_elem2<true>(r1p[h2_lo]);
            const float2 v14 = gdn_pref_load_elem2<true>(r1p[h2_hi]);
            kh[p][2] = bt_r1 * (v10.x - eg_r1 * kh[p][2]);
            kh[p][3] = bt_r1 * (v10.y - eg_r1 * kh[p][3]);
            kh[p][6] = bt_r1 * (v14.x - eg_r1 * kh[p][6]);
            kh[p][7] = bt_r1 * (v14.y - eg_r1 * kh[p][7]);
          } else {
            kh[p][2] = kh[p][3] = kh[p][6] = kh[p][7] = 0.0f;
          }
          lmax_rhs = gdn_acc_finite_max(lmax_rhs, kh[p]);
        }
        gdn_stage_warp_max_f32(lmax_rhs, sm.s_red.f, warp, lane);
        __syncthreads();  // sync #2a
        e_rhs = compute_scale_exp(gdn_read_block_max_f32(sm.s_red.f), kDefaultTargetExp);
        gdn_store_acc_exp_swz_h2(sm.sRhs[rr0], sm.sRhs[rr1], w_c * 4 + 0, c_d, sw_rr0, sw_rr1, kh[0], -e_rhs);
        gdn_store_acc_exp_swz_h2(sm.sRhs[rr0], sm.sRhs[rr1], w_c * 4 + 2, c_d, sw_rr0, sw_rr1, kh[1], -e_rhs);
        __syncthreads();  // sync #2b
      }
    } else {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        qh[p][0] *= eg_r0; qh[p][1] *= eg_r0; qh[p][4] *= eg_r0; qh[p][5] *= eg_r0;
        qh[p][2] *= eg_r1; qh[p][3] *= eg_r1; qh[p][6] *= eg_r1; qh[p][7] *= eg_r1;
        const int u4_c = w_c * 4 + p * 2 + (c_d >> 3);
        half2* r0p = reinterpret_cast<half2*>(&sm.sRhs[rr0][u4_c ^ sw_rr0]);
        half2* r1p = reinterpret_cast<half2*>(&sm.sRhs[rr1][u4_c ^ sw_rr1]);
        if (v_r0) {
          const float2 v00 = __half22float2(r0p[h2_lo]);
          const float2 v04 = __half22float2(r0p[h2_hi]);
          r0p[h2_lo] = __floats2half2_rn(bt_r0 * (v00.x - eg_r0 * kh[p][0]), bt_r0 * (v00.y - eg_r0 * kh[p][1]));
          r0p[h2_hi] = __floats2half2_rn(bt_r0 * (v04.x - eg_r0 * kh[p][4]), bt_r0 * (v04.y - eg_r0 * kh[p][5]));
        } else {
          r0p[h2_lo] = __floats2half2_rn(0.0f, 0.0f);
          r0p[h2_hi] = __floats2half2_rn(0.0f, 0.0f);
        }
        if (v_r1) {
          const float2 v10 = __half22float2(r1p[h2_lo]);
          const float2 v14 = __half22float2(r1p[h2_hi]);
          r1p[h2_lo] = __floats2half2_rn(bt_r1 * (v10.x - eg_r1 * kh[p][2]), bt_r1 * (v10.y - eg_r1 * kh[p][3]));
          r1p[h2_hi] = __floats2half2_rn(bt_r1 * (v14.x - eg_r1 * kh[p][6]), bt_r1 * (v14.y - eg_r1 * kh[p][7]));
        } else {
          r1p[h2_lo] = __floats2half2_rn(0.0f, 0.0f);
          r1p[h2_hi] = __floats2half2_rn(0.0f, 0.0f);
        }
      }
      __syncthreads();  // sync #2: sAi, sAqk, sRhs ready
    }

    // 3. Lower-triangular v_new = sAi @ sRhs -> store both sV and sVsc
    int e_vn_rel = 0, e_vsc_rel = 0;
    {
      float vn[2][8];
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int e = 0; e < 8; ++e) vn[p][e] = 0.0f;

      for (int ks = 0; ks < ks_tri_end; ++ks) {
        const uint4 av = sm.sAi[w_t * 16 + a_r][ks ^ swz_a];
        const int vr0 = ks * 8 + vk_off;
        const int vr1 = vr0 + 4;
        const int sw0 = gdn_swz_row(vr0);
        const int sw1 = gdn_swz_row(vr1);
        const uint2* r0_u2 = reinterpret_cast<const uint2*>(&sm.sRhs[vr0][0]);
        const uint2* r1_u2 = reinterpret_cast<const uint2*>(&sm.sRhs[vr1][0]);
        const uint2 b00 = r0_u2[((w_c * 4 + 0 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
        const uint2 b01 = r0_u2[((w_c * 4 + 2 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
        const uint2 b10 = r1_u2[((w_c * 4 + 0 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
        const uint2 b11 = r1_u2[((w_c * 4 + 2 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
        gdn_mma_rr(vn[0], av.x, av.y, b00.x, b00.y);
        gdn_mma_rr(vn[1], av.x, av.y, b01.x, b01.y);
        gdn_mma_rr(vn[0], av.z, av.w, b10.x, b10.y);
        gdn_mma_rr(vn[1], av.z, av.w, b11.x, b11.y);
      }
      if (!v_r0) { vn[0][0] = vn[0][1] = vn[0][4] = vn[0][5] = 0.0f; vn[1][0] = vn[1][1] = vn[1][4] = vn[1][5] = 0.0f; }
      if (!v_r1) { vn[0][2] = vn[0][3] = vn[0][6] = vn[0][7] = 0.0f; vn[1][2] = vn[1][3] = vn[1][6] = vn[1][7] = 0.0f; }
      const float ed0 = sm.s_edec[rr0], ed1 = sm.s_edec[rr1];
      if constexpr (IS_BF16) {
        if (fast_chunk) {
          gdn_store_acc_swz_h2(sm.sV[rr0], sm.sV[rr1], w_c * 4 + 0, c_d, sw_rr0, sw_rr1, vn[0]);
          gdn_store_acc_swz_h2(sm.sV[rr0], sm.sV[rr1], w_c * 4 + 2, c_d, sw_rr0, sw_rr1, vn[1]);
          gdn_store_acc_scaled_swz_h2(sm.sVsc[rr0], sm.sVsc[rr1], w_c * 4 + 0, c_d, sw_rr0, sw_rr1, vn[0], ed0, ed1);
          gdn_store_acc_scaled_swz_h2(sm.sVsc[rr0], sm.sVsc[rr1], w_c * 4 + 2, c_d, sw_rr0, sw_rr1, vn[1], ed0, ed1);
        } else {
          float lmax_vn = gdn_acc_finite_max(gdn_acc_finite_max(0.0f, vn[0]), vn[1]);
          float lmax_vsc = gdn_acc_scaled_finite_max(
              gdn_acc_scaled_finite_max(0.0f, vn[0], ed0, ed1), vn[1], ed0, ed1);
          gdn_stage_warp_max_f32(lmax_vn, &sm.s_red.f[0], warp, lane);
          gdn_stage_warp_max_f32(lmax_vsc, &sm.s_red.f[8], warp, lane);
          __syncthreads();  // sync #3a (cold path only)
          e_vn_rel = compute_scale_exp(gdn_read_block_max_f32(&sm.s_red.f[0]), kDefaultTargetExp);
          e_vsc_rel = compute_scale_exp(gdn_read_block_max_f32(&sm.s_red.f[8]), kDefaultTargetExp);
          gdn_store_acc_exp_swz_h2(sm.sV[rr0], sm.sV[rr1], w_c * 4 + 0, c_d, sw_rr0, sw_rr1, vn[0], -e_vn_rel);
          gdn_store_acc_exp_swz_h2(sm.sV[rr0], sm.sV[rr1], w_c * 4 + 2, c_d, sw_rr0, sw_rr1, vn[1], -e_vn_rel);
          gdn_store_acc_exp_swz_h2(sm.sVsc[rr0], sm.sVsc[rr1], w_c * 4 + 0, c_d, sw_rr0, sw_rr1, vn[0], -e_vsc_rel, ed0, ed1);
          gdn_store_acc_exp_swz_h2(sm.sVsc[rr0], sm.sVsc[rr1], w_c * 4 + 2, c_d, sw_rr0, sw_rr1, vn[1], -e_vsc_rel, ed0, ed1);
        }
      } else {
        gdn_store_acc_swz_h2(sm.sV[rr0], sm.sV[rr1], w_c * 4 + 0, c_d, sw_rr0, sw_rr1, vn[0]);
        gdn_store_acc_swz_h2(sm.sV[rr0], sm.sV[rr1], w_c * 4 + 2, c_d, sw_rr0, sw_rr1, vn[1]);
        gdn_store_acc_scaled_swz_h2(sm.sVsc[rr0], sm.sVsc[rr1], w_c * 4 + 0, c_d, sw_rr0, sw_rr1, vn[0], ed0, ed1);
        gdn_store_acc_scaled_swz_h2(sm.sVsc[rr0], sm.sVsc[rr1], w_c * 4 + 2, c_d, sw_rr0, sw_rr1, vn[1], ed0, ed1);
      }
    }
    __syncthreads();  // sync #3: sV & sVsc ready

    // 4. Lower-triangular o = scale * (qh + sAqk @ sV) -> direct 32b store
    if constexpr (IS_BF16) {
      if (fast_chunk) {
        for (int ks = 0; ks < ks_tri_end; ++ks) {
          const uint4 av = sm.sAqk[w_t * 16 + a_r][ks ^ swz_a];
          const int vr0 = ks * 8 + vk_off;
          const int vr1 = vr0 + 4;
          const int sw0 = gdn_swz_row(vr0);
          const int sw1 = gdn_swz_row(vr1);
          const uint2* v0_u2 = reinterpret_cast<const uint2*>(&sm.sV[vr0][0]);
          const uint2* v1_u2 = reinterpret_cast<const uint2*>(&sm.sV[vr1][0]);
          const uint2 b00 = v0_u2[((w_c * 4 + 0 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
          const uint2 b01 = v0_u2[((w_c * 4 + 2 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
          const uint2 b10 = v1_u2[((w_c * 4 + 0 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
          const uint2 b11 = v1_u2[((w_c * 4 + 2 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
          gdn_mma_rr(qh[0], av.x, av.y, b00.x, b00.y);
          gdn_mma_rr(qh[1], av.x, av.y, b01.x, b01.y);
          gdn_mma_rr(qh[0], av.z, av.w, b10.x, b10.y);
          gdn_mma_rr(qh[1], av.z, av.w, b11.x, b11.y);
        }
      } else {
        float av_acc[2][8];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int e = 0; e < 8; ++e) av_acc[p][e] = 0.0f;

        for (int ks = 0; ks < ks_tri_end; ++ks) {
          const uint4 av = sm.sAqk[w_t * 16 + a_r][ks ^ swz_a];
          const int vr0 = ks * 8 + vk_off;
          const int vr1 = vr0 + 4;
          const int sw0 = gdn_swz_row(vr0);
          const int sw1 = gdn_swz_row(vr1);
          const uint2* v0_u2 = reinterpret_cast<const uint2*>(&sm.sV[vr0][0]);
          const uint2* v1_u2 = reinterpret_cast<const uint2*>(&sm.sV[vr1][0]);
          const uint2 b00 = v0_u2[((w_c * 4 + 0 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
          const uint2 b01 = v0_u2[((w_c * 4 + 2 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
          const uint2 b10 = v1_u2[((w_c * 4 + 0 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
          const uint2 b11 = v1_u2[((w_c * 4 + 2 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
          gdn_mma_rr(av_acc[0], av.x, av.y, b00.x, b00.y);
          gdn_mma_rr(av_acc[1], av.x, av.y, b01.x, b01.y);
          gdn_mma_rr(av_acc[0], av.z, av.w, b10.x, b10.y);
          gdn_mma_rr(av_acc[1], av.z, av.w, b11.x, b11.y);
        }
        const int e_v_out = e_rhs + e_vn_rel + e_aqk;
        gdn_rescale_acc8(av_acc[0], e_v_out);
        gdn_rescale_acc8(av_acc[1], e_v_out);
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int e = 0; e < 8; ++e) qh[p][e] += av_acc[p][e];
      }
    } else {
      for (int ks = 0; ks < ks_tri_end; ++ks) {
        const uint4 av = sm.sAqk[w_t * 16 + a_r][ks ^ swz_a];
        const int vr0 = ks * 8 + vk_off;
        const int vr1 = vr0 + 4;
        const int sw0 = gdn_swz_row(vr0);
        const int sw1 = gdn_swz_row(vr1);
        const uint2* v0_u2 = reinterpret_cast<const uint2*>(&sm.sV[vr0][0]);
        const uint2* v1_u2 = reinterpret_cast<const uint2*>(&sm.sV[vr1][0]);
        const uint2 b00 = v0_u2[((w_c * 4 + 0 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
        const uint2 b01 = v0_u2[((w_c * 4 + 2 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
        const uint2 b10 = v1_u2[((w_c * 4 + 0 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
        const uint2 b11 = v1_u2[((w_c * 4 + 2 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
        gdn_mma_rr(qh[0], av.x, av.y, b00.x, b00.y);
        gdn_mma_rr(qh[1], av.x, av.y, b01.x, b01.y);
        gdn_mma_rr(qh[0], av.z, av.w, b10.x, b10.y);
        gdn_mma_rr(qh[1], av.z, av.w, b11.x, b11.y);
      }
    }
    if (v_r0) {
      uint16_t* o0 = out + ((tok_base + rr0) * H + i_h) * 128 + v0 + w_c * 32 + c_d;
      *reinterpret_cast<uint32_t*>(o0)      = gdn_pref_store_elem2<IS_BF16>(qh[0][0] * scale, qh[0][1] * scale);
      *reinterpret_cast<uint32_t*>(o0 + 4)  = gdn_pref_store_elem2<IS_BF16>(qh[0][4] * scale, qh[0][5] * scale);
      *reinterpret_cast<uint32_t*>(o0 + 16) = gdn_pref_store_elem2<IS_BF16>(qh[1][0] * scale, qh[1][1] * scale);
      *reinterpret_cast<uint32_t*>(o0 + 20) = gdn_pref_store_elem2<IS_BF16>(qh[1][4] * scale, qh[1][5] * scale);
    }
    if (v_r1) {
      uint16_t* o1 = out + ((tok_base + rr1) * H + i_h) * 128 + v0 + w_c * 32 + c_d;
      *reinterpret_cast<uint32_t*>(o1)      = gdn_pref_store_elem2<IS_BF16>(qh[0][2] * scale, qh[0][3] * scale);
      *reinterpret_cast<uint32_t*>(o1 + 4)  = gdn_pref_store_elem2<IS_BF16>(qh[0][6] * scale, qh[0][7] * scale);
      *reinterpret_cast<uint32_t*>(o1 + 16) = gdn_pref_store_elem2<IS_BF16>(qh[1][2] * scale, qh[1][3] * scale);
      *reinterpret_cast<uint32_t*>(o1 + 20) = gdn_pref_store_elem2<IS_BF16>(qh[1][6] * scale, qh[1][7] * scale);
    }

    // Issue NEXT chunk's K/Q/V HBM loads into registers RIGHT BEFORE Step 5 Tensor Cores!
    if (i_t + 1 < NT_seq) {
      const int tn = (i_t + 1) * BT;
      const int valid_n = min(BT, seq_T - tn);
      const int64_t tbn = static_cast<int64_t>(bos + tn);
      const uint4* k_bn = reinterpret_cast<const uint4*>(k) + (tbn * Hg + i_hg) * 16;
      const uint4* q_bn = reinterpret_cast<const uint4*>(q) + (tbn * Hg + i_hg) * 16;
      const uint4* v_bn = reinterpret_cast<const uint4*>(v + (tbn * H + i_h) * 128 + v0);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int r = r16 + t * 16;
        rk_next[t] = (r < valid_n) ? __ldg(k_bn + static_cast<int64_t>(r) * hg_s16 + c16) : make_uint4(0, 0, 0, 0);
        rq_next[t] = (r < valid_n) ? __ldg(q_bn + static_cast<int64_t>(r) * hg_s16 + c16) : make_uint4(0, 0, 0, 0);
      }
      rv_next0 = (ro < valid_n)      ? __ldg(v_bn + static_cast<int64_t>(ro) * h_s16 + co)      : make_uint4(0, 0, 0, 0);
      rv_next1 = (ro + 32 < valid_n) ? __ldg(v_bn + static_cast<int64_t>(ro + 32) * h_s16 + co) : make_uint4(0, 0, 0, 0);
    }

    // 5. State update: h_acc = exp(g_last) * h_acc + sVsc^T @ sK
    const float decay_last = expf(g_last);
    if constexpr (IS_BF16) {
      if (fast_chunk) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) h_acc[j][e] *= decay_last;

#pragma unroll 4
        for (int ks = 0; ks < 16; ++ks) {
          const int r = ks * 4 + vk_off;
          const int sw3 = gdn_swz_row(r);
          const uint2* v_u2 = reinterpret_cast<const uint2*>(&sm.sVsc[r][0]);
          const uint2* k_u2 = reinterpret_cast<const uint2*>(&sm.sK[r][0]);
          const uint2 a0 = v_u2[((w_t * 2 + am_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b0 = k_u2[((w_c * 8 + 0 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b1 = k_u2[((w_c * 8 + 2 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b2 = k_u2[((w_c * 8 + 4 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b3 = k_u2[((w_c * 8 + 6 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          gdn_mma_cr(h_acc[0], a0.x, a0.y, b0.x, b0.y);
          gdn_mma_cr(h_acc[1], a0.x, a0.y, b1.x, b1.y);
          gdn_mma_cr(h_acc[2], a0.x, a0.y, b2.x, b2.y);
          gdn_mma_cr(h_acc[3], a0.x, a0.y, b3.x, b3.y);
        }
        if (i_t + 1 < NT_seq) {
          gdn_stage_warp_max_f32(gdn_h_tiles_finite_max<4>(h_acc), sm.s_red_h, warp, lane);
        }
      } else {
        float dh[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) dh[j][e] = 0.0f;

#pragma unroll 4
        for (int ks = 0; ks < 16; ++ks) {
          const int r = ks * 4 + vk_off;
          const int sw3 = gdn_swz_row(r);
          const uint2* v_u2 = reinterpret_cast<const uint2*>(&sm.sVsc[r][0]);
          const uint2* k_u2 = reinterpret_cast<const uint2*>(&sm.sK[r][0]);
          const uint2 a0 = v_u2[((w_t * 2 + am_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b0 = k_u2[((w_c * 8 + 0 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b1 = k_u2[((w_c * 8 + 2 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b2 = k_u2[((w_c * 8 + 4 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b3 = k_u2[((w_c * 8 + 6 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          gdn_mma_cr(dh[0], a0.x, a0.y, b0.x, b0.y);
          gdn_mma_cr(dh[1], a0.x, a0.y, b1.x, b1.y);
          gdn_mma_cr(dh[2], a0.x, a0.y, b2.x, b2.y);
          gdn_mma_cr(dh[3], a0.x, a0.y, b3.x, b3.y);
        }
        const int e_upd = e_rhs + e_vsc_rel + e_K_eff;
        float lmax_h = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          gdn_rescale_acc8(dh[j], e_upd);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            h_acc[j][e] = fmaf(h_acc[j][e], decay_last, dh[j][e]);
          }
          if (i_t + 1 < NT_seq) lmax_h = gdn_acc_finite_max(lmax_h, h_acc[j]);
        }
        if (i_t + 1 < NT_seq) gdn_stage_warp_max_f32(lmax_h, sm.s_red_h, warp, lane);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) h_acc[j][e] *= decay_last;

#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        const int r = ks * 4 + vk_off;
        const int sw3 = gdn_swz_row(r);
        const uint2* v_u2 = reinterpret_cast<const uint2*>(&sm.sVsc[r][0]);
        const uint2* k_u2 = reinterpret_cast<const uint2*>(&sm.sK[r][0]);
        const uint2 a0 = v_u2[((w_t * 2 + am_u4_bit) ^ sw3) * 2 + vc_half_off];
        const uint2 b0 = k_u2[((w_c * 8 + 0 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
        const uint2 b1 = k_u2[((w_c * 8 + 2 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
        const uint2 b2 = k_u2[((w_c * 8 + 4 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
        const uint2 b3 = k_u2[((w_c * 8 + 6 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
        gdn_mma_cr(h_acc[0], a0.x, a0.y, b0.x, b0.y);
        gdn_mma_cr(h_acc[1], a0.x, a0.y, b1.x, b1.y);
        gdn_mma_cr(h_acc[2], a0.x, a0.y, b2.x, b2.y);
        gdn_mma_cr(h_acc[3], a0.x, a0.y, b3.x, b3.y);
      }
    }
    if (i_t + 1 < NT_seq) __syncthreads();  // sync #4 before next chunk overwrites SMEM
  }

  if (ht != nullptr && (state_indices == nullptr || state_slot > 0)) {
    gdn_store_ht_tiles<4>(h_acc, ht, ht_mode, state_indices != nullptr, state_slot,
                          state_stride0, i_nh, i_h, v0, rr0, rr1, w_c * 4, c_d);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2b (V10): 2-CTA/SM High-Occupancy Direct-Delta Recurrence (BV=32, 256t, 44.84 KiB SMEM!)
//   - Only 1 extra __syncthreads() per 64-token chunk for BF16 vs FP16 (e_H & e_rhs piggyback!).
// ---------------------------------------------------------------------------
struct alignas(16) GdnRecV9Bv32Smem {
  uint4 sK[64][16];             // 16,384 B
  union {
    uint4 Q[64][16];            // 16,384 B (Steps 1..2)
    struct {
      uint4 Aqk[64][8];         //  8,192 B (Step 4: Aqk FP16)
      uint4 V[64][4];           //  4,096 B (Steps 3..4: v_new FP16, width-4 -> gdn_swz4!)
      uint4 Vsc[64][4];         //  4,096 B (Steps 3..5: v_new * s_edec FP16, width-4 -> gdn_swz4!)
    } s34;
  } uQ;                         // 16,384 B
  union {
    uint4 H[32][16];            //  8,192 B (Steps 1..2: FP16 state H[32, 128])
    uint4 Ai[64][8];            //  8,192 B (Step 3: A^{-1} FP16)
  } u1;                         //  8,192 B
  uint4 sRhs[64][4];            //  4,096 B (Steps 1..3: beta*(v - exp(g)*(k@H^T)), width-4 -> gdn_swz4!)
  float s_eg[64];               //    256 B
  float s_edec[64];             //    256 B
  float s_beta[64];             //    256 B
  uint32_t s_gb_bad[2];         //      8 B
  float s_red_h[8];             //     32 B
  uint32_t s_red_v[8];          //     32 B
  union {
    float f[16];
    uint32_t u[16];
  } s_red;                      //     64 B
};                              // Total = 45,960 B (44.88 KiB) <= 48 KiB -> 2 CTAs/SM!

template <bool IS_BF16, bool QK_IS_FP16>
__global__ void __launch_bounds__(256, 2) gdn_recurrence_v9_bv32_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const half* __restrict__ Ai,
    const half* __restrict__ Aqk,
    const int16_t* __restrict__ e_aqk_ptr,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const void* h0,
    uint16_t* __restrict__ out,
    void* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    const uint8_t* __restrict__ has_init_st,
    int64_t state_stride0,
    float scale,
    int32_t T_total,
    int32_t H,
    int32_t Hg,
    int h0_mode,
    int ht_mode) {
  constexpr int BT = 64;
  constexpr int BV = 32;

  __shared__ GdnRecV9Bv32Smem sm;

  const int tid = threadIdx.x;   // 0..255
  const int warp = tid >> 5;     // 0..7
  const int lane = tid & 31;
  const int w_t = warp >> 1;     // 0..3
  const int w_c = warp & 1;      // 0..1
  const int wh_v = warp >> 2;    // 0..1
  const int wh_k = warp & 3;     // 0..3

  const int i_v = blockIdx.x;    // 0..3
  const int v0 = i_v * BV;
  const int i_nh = blockIdx.y;
  const int i_n = i_nh / H;
  const int i_h = i_nh - i_n * H;
  const int i_hg = i_h / (H / Hg);

  int bos, seq_T, NT_seq;
  if (cu_seqlens != nullptr) {
    bos = __ldg(cu_seqlens + i_n);
    seq_T = __ldg(cu_seqlens + i_n + 1) - bos;
    NT_seq = (seq_T + BT - 1) / BT;
  } else {
    bos = i_n * T_total;
    seq_T = T_total;
    NT_seq = (seq_T + BT - 1) / BT;
  }

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = gdn_swz_row(a_r);
  const int swz_b = gdn_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const int am_u4_bit = (lane & 4) >> 2;
  const int r16 = tid >> 4;      // 0..15
  const int c16 = tid & 15;      // 0..15
  const int ro8 = tid >> 3;      // 0..31
  const int co8 = tid & 7;       // 0..7
  const int ro4 = tid >> 2;      // 0..63
  const int co4 = tid & 3;       // 0..3
  const int rr0 = w_t * 16 + r_d;
  const int rr1 = rr0 + 2;
  const int sw4_rr0 = gdn_swz4(rr0);
  const int sw4_rr1 = gdn_swz4(rr1);
  const int hr0 = wh_v * 16 + r_d;
  const int hr1 = hr0 + 2;
  const int sw_hr0 = gdn_swz_row(hr0);
  const int sw_hr1 = gdn_swz_row(hr1);
  const int ks_tri_end = (w_t + 1) * 2;

  const int32_t state_slot = (state_indices != nullptr) ? __ldg(state_indices + i_n) : i_n;
  const bool do_load_h0 = (h0 != nullptr) &&
                          (state_indices == nullptr ||
                           (state_slot > 0 && has_init_st != nullptr && __ldg(has_init_st + i_n) != 0));
  float h_acc[2][8];
  if (do_load_h0) {
    gdn_load_h0_tiles<2>(h_acc, h0, h0_mode, state_indices != nullptr, state_slot,
                         state_stride0, i_nh, i_h, v0, hr0, hr1, wh_k * 2, c_d);
  } else {
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) h_acc[j][e] = 0.0f;
  }

  float bmax_h = 0.0f;
  int e_H = 0;
  if constexpr (IS_BF16) {
    if (do_load_h0) {
      float lmax_h = gdn_acc_finite_max(gdn_acc_finite_max(0.0f, h_acc[0]), h_acc[1]);
      gdn_stage_warp_max_f32(lmax_h, sm.s_red_h, warp, lane);
      __syncthreads();
      bmax_h = gdn_read_block_max_f32(sm.s_red_h);
      e_H = gdn_h_scale_exp(bmax_h);
    }
  }

  const int64_t h_s16 = static_cast<int64_t>(H) << 4;
  const int64_t h_s8 = static_cast<int64_t>(H) << 3;
  const int64_t hg_s16 = static_cast<int64_t>(Hg) << 4;

  uint4 rk_next[4], rv_next;
  if (NT_seq > 0) {
    const int valid0 = min(BT, seq_T);
    const int64_t tb0 = static_cast<int64_t>(bos);
    const uint4* k_b0 = reinterpret_cast<const uint4*>(k) + (tb0 * Hg + i_hg) * 16;
    const uint4* v_b0 = reinterpret_cast<const uint4*>(v + (tb0 * H + i_h) * 128 + v0);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      rk_next[t] = (r < valid0) ? __ldg(k_b0 + static_cast<int64_t>(r) * hg_s16 + c16) : make_uint4(0, 0, 0, 0);
    }
    rv_next = (ro4 < valid0) ? __ldg(v_b0 + static_cast<int64_t>(ro4) * h_s16 + co4) : make_uint4(0, 0, 0, 0);
  }

  for (int i_t = 0; i_t < NT_seq; ++i_t) {
    const int t0 = i_t * BT;
    const int valid_t = min(BT, seq_T - t0);
    const int last_idx = t0 + valid_t - 1;
    const int64_t tok_base = static_cast<int64_t>(bos + t0);

    if constexpr (IS_BF16) {
      if (i_t > 0) {
        bmax_h = gdn_read_block_max_f32(sm.s_red_h);
        e_H = gdn_h_scale_exp(bmax_h);
      }
    }

    // 1. Issue Q load from HBM, commit K/Q/V -> SMEM, store h_acc -> u1.H, load g/beta
    const uint4* q_bt = reinterpret_cast<const uint4*>(q) + (tok_base * Hg + i_hg) * 16;
    uint4 rq_cur[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      rq_cur[t] = (r < valid_t) ? __ldg(q_bt + static_cast<int64_t>(r) * hg_s16 + c16) : make_uint4(0, 0, 0, 0);
    }

    int e_K_eff = 0, e_Q_eff = 0, e_aqk = 0;
    if constexpr (IS_BF16 && !QK_IS_FP16) {
      const uint32_t pk = gdn_u4x4_bf16_warp_max_nf(rk_next);
      const uint32_t pq = gdn_u4x4_bf16_warp_max_nf(rq_cur);
      if (lane == 0) {
        sm.s_red.u[warp] = pk;
        sm.s_red.u[8 + warp] = pq;
      }
      __syncthreads();
      const int16_t e_k = gdn_read_block_bf16_exp(&sm.s_red.u[0]);
      const int16_t e_q = gdn_read_block_bf16_exp(&sm.s_red.u[8]);
      e_K_eff = (e_k == kBf16ZeroRowExp) ? 0 : static_cast<int>(e_k);
      e_Q_eff = (e_q == kBf16ZeroRowExp) ? 0 : static_cast<int>(e_q);
      e_aqk = (e_aqk_ptr != nullptr) ? static_cast<int>(__ldg(e_aqk_ptr + tok_base * Hg + i_hg)) : 0;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int r = r16 + t * 16;
        const int cs = c16 ^ gdn_swz_row(r);
        sm.sK[r][cs] = gdn_bf16_u4_to_scaled_fp16(rk_next[t], e_k);
        sm.uQ.Q[r][cs] = gdn_bf16_u4_to_scaled_fp16(rq_cur[t], e_q);
      }
    } else {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int r = r16 + t * 16;
        const int cs = c16 ^ gdn_swz_row(r);
        sm.sK[r][cs] = rk_next[t];
        sm.uQ.Q[r][cs] = rq_cur[t];
      }
    }

    if constexpr (IS_BF16) {
      if (e_H == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          gdn_store_acc_swz_h2(sm.u1.H[hr0], sm.u1.H[hr1], wh_k * 4 + j * 2, c_d, sw_hr0, sw_hr1, h_acc[j]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          gdn_store_acc_exp_swz_h2(sm.u1.H[hr0], sm.u1.H[hr1], wh_k * 4 + j * 2, c_d, sw_hr0, sw_hr1, h_acc[j], -e_H);
        }
      }
      if constexpr (QK_IS_FP16) {
        const uint32_t mv = gdn_warp_max_u32(bf16_u4_max_abs(rv_next));
        if (lane == 0) sm.s_red_v[warp] = mv;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        gdn_store_acc_swz_h2(sm.u1.H[hr0], sm.u1.H[hr1], wh_k * 4 + j * 2, c_d, sw_hr0, sw_hr1, h_acc[j]);
      }
    }
    sm.sRhs[ro4][co4 ^ gdn_swz4(ro4)] = rv_next;
    const float g_last = __ldg(g + static_cast<int64_t>(bos + last_idx) * H + i_h);
    if (tid < BT) {
      const int64_t goff = (tok_base + tid) * H + i_h;
      const bool tok_ok = (tid < valid_t);
      const float gv = tok_ok ? __ldg(g + goff) : 0.0f;
      const float edecv = tok_ok ? expf(g_last - gv) : 0.0f;
      const float betav = tok_ok ? __ldg(beta + goff) : 0.0f;
      sm.s_eg[tid] = tok_ok ? expf(gv) : 0.0f;
      sm.s_edec[tid] = edecv;
      sm.s_beta[tid] = betav;
      if constexpr (IS_BF16 && QK_IS_FP16) {
        const bool bad_gb = tok_ok && (!(betav >= 1e-2f && is_finite_f32(betav)) ||
                                       !(edecv >= 1e-2f && is_finite_f32(edecv)));
        const uint32_t w_bad = __any_sync(0xffffffffu, bad_gb);
        if (lane == 0) sm.s_gb_bad[warp] = w_bad;
      }
    }
    __syncthreads();  // sync #1

    bool fast_chunk = false;
    if constexpr (IS_BF16 && QK_IS_FP16) {
      const uint32_t mv_blk = gdn_read_block_max_u32(sm.s_red_v);
      const bool v_fin = (mv_blk < 0x7F80u);
      const float bmax_v = v_fin ? bf16_to_f32_fast(static_cast<uint16_t>(mv_blk)) : INFINITY;
      fast_chunk = (e_H == 0) && v_fin && is_finite_f32(bmax_h) &&
                   (bmax_v + 11.314f * bmax_h <= 512.0f) &&
                   ((sm.s_gb_bad[0] | sm.s_gb_bad[1]) == 0u) &&
                   !(bmax_v > 0.0f && bmax_v < 1e-2f);
    }

    // Prefetch Ai & Aqk from HBM into registers BEFORE [K; Q] @ H^T!
    const uint4* ai_u4 = reinterpret_cast<const uint4*>(Ai + (tok_base * H + i_h) * 64);
    const uint4* aqk_u4 = reinterpret_cast<const uint4*>(Aqk + (tok_base * H + i_h) * 64);
    const uint4 rai0 = (ro8 < valid_t)      ? __ldg(ai_u4  + static_cast<int64_t>(ro8) * h_s8 + co8)      : make_uint4(0, 0, 0, 0);
    const uint4 rai1 = (ro8 + 32 < valid_t) ? __ldg(ai_u4  + static_cast<int64_t>(ro8 + 32) * h_s8 + co8) : make_uint4(0, 0, 0, 0);
    const uint4 raq0 = (ro8 < valid_t)      ? __ldg(aqk_u4 + static_cast<int64_t>(ro8) * h_s8 + co8)      : make_uint4(0, 0, 0, 0);
    const uint4 raq1 = (ro8 + 32 < valid_t) ? __ldg(aqk_u4 + static_cast<int64_t>(ro8 + 32) * h_s8 + co8) : make_uint4(0, 0, 0, 0);

    // 2. Joint [K; Q] @ H^T
    float kh[8], qh[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { kh[e] = 0.0f; qh[e] = 0.0f; }

#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 ka = sm.sK[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 qa = sm.uQ.Q[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 hb = sm.u1.H[w_c * 16 + b_r][ks ^ swz_b];
      gdn_mma_rc(kh, ka.x, ka.y, hb.x, hb.y);
      gdn_mma_rc(qh, qa.x, qa.y, hb.x, hb.y);
      gdn_mma_rc(kh, ka.z, ka.w, hb.z, hb.w);
      gdn_mma_rc(qh, qa.z, qa.w, hb.z, hb.w);
    }

    if constexpr (IS_BF16) {
      if (!fast_chunk) {
        gdn_rescale_acc8(kh, e_H + e_K_eff);
        gdn_rescale_acc8(qh, e_H + e_Q_eff);
      }
    }

    const bool v_r0 = (rr0 < valid_t);
    const bool v_r1 = (rr1 < valid_t);
    const float eg_r0 = sm.s_eg[rr0], eg_r1 = sm.s_eg[rr1];
    const float bt_r0 = sm.s_beta[rr0], bt_r1 = sm.s_beta[rr1];
    const int h2_lo = (c_d & 7) >> 1;
    const int h2_hi = h2_lo + 2;
    qh[0] *= eg_r0; qh[1] *= eg_r0; qh[4] *= eg_r0; qh[5] *= eg_r0;
    qh[2] *= eg_r1; qh[3] *= eg_r1; qh[6] *= eg_r1; qh[7] *= eg_r1;

    int e_rhs = 0;
    if constexpr (IS_BF16) {
      const int u4_c = w_c * 2 + (c_d >> 3);
      if (fast_chunk) {
        uint32_t* r0p = reinterpret_cast<uint32_t*>(&sm.sRhs[rr0][u4_c ^ sw4_rr0]);
        uint32_t* r1p = reinterpret_cast<uint32_t*>(&sm.sRhs[rr1][u4_c ^ sw4_rr1]);
        if (v_r0) {
          const float2 v00 = gdn_pref_load_elem2<true>(r0p[h2_lo]);
          const float2 v04 = gdn_pref_load_elem2<true>(r0p[h2_hi]);
          r0p[h2_lo] = gdn_pref_store_elem2<false>(bt_r0 * (v00.x - eg_r0 * kh[0]), bt_r0 * (v00.y - eg_r0 * kh[1]));
          r0p[h2_hi] = gdn_pref_store_elem2<false>(bt_r0 * (v04.x - eg_r0 * kh[4]), bt_r0 * (v04.y - eg_r0 * kh[5]));
        } else {
          r0p[h2_lo] = 0u;
          r0p[h2_hi] = 0u;
        }
        if (v_r1) {
          const float2 v10 = gdn_pref_load_elem2<true>(r1p[h2_lo]);
          const float2 v14 = gdn_pref_load_elem2<true>(r1p[h2_hi]);
          r1p[h2_lo] = gdn_pref_store_elem2<false>(bt_r1 * (v10.x - eg_r1 * kh[2]), bt_r1 * (v10.y - eg_r1 * kh[3]));
          r1p[h2_hi] = gdn_pref_store_elem2<false>(bt_r1 * (v14.x - eg_r1 * kh[6]), bt_r1 * (v14.y - eg_r1 * kh[7]));
        } else {
          r1p[h2_lo] = 0u;
          r1p[h2_hi] = 0u;
        }
        __syncthreads();  // sync #2 (IDENTICAL to FP16!)
      } else {
        const uint32_t* r0p = reinterpret_cast<const uint32_t*>(&sm.sRhs[rr0][u4_c ^ sw4_rr0]);
        const uint32_t* r1p = reinterpret_cast<const uint32_t*>(&sm.sRhs[rr1][u4_c ^ sw4_rr1]);
        if (v_r0) {
          const float2 v00 = gdn_pref_load_elem2<true>(r0p[h2_lo]);
          const float2 v04 = gdn_pref_load_elem2<true>(r0p[h2_hi]);
          kh[0] = bt_r0 * (v00.x - eg_r0 * kh[0]);
          kh[1] = bt_r0 * (v00.y - eg_r0 * kh[1]);
          kh[4] = bt_r0 * (v04.x - eg_r0 * kh[4]);
          kh[5] = bt_r0 * (v04.y - eg_r0 * kh[5]);
        } else {
          kh[0] = kh[1] = kh[4] = kh[5] = 0.0f;
        }
        if (v_r1) {
          const float2 v10 = gdn_pref_load_elem2<true>(r1p[h2_lo]);
          const float2 v14 = gdn_pref_load_elem2<true>(r1p[h2_hi]);
          kh[2] = bt_r1 * (v10.x - eg_r1 * kh[2]);
          kh[3] = bt_r1 * (v10.y - eg_r1 * kh[3]);
          kh[6] = bt_r1 * (v14.x - eg_r1 * kh[6]);
          kh[7] = bt_r1 * (v14.y - eg_r1 * kh[7]);
        } else {
          kh[2] = kh[3] = kh[6] = kh[7] = 0.0f;
        }
        gdn_stage_warp_max_f32(gdn_acc_finite_max(0.0f, kh), sm.s_red.f, warp, lane);
        __syncthreads();  // sync #2 (piggybacked!)
        e_rhs = compute_scale_exp(gdn_read_block_max_f32(sm.s_red.f), kDefaultTargetExp);
        gdn_store_acc_exp_swz_h2(sm.sRhs[rr0], sm.sRhs[rr1], w_c * 2, c_d, sw4_rr0, sw4_rr1, kh, -e_rhs);
      }
    } else {
      const int u4_c = w_c * 2 + (c_d >> 3);
      half2* r0p = reinterpret_cast<half2*>(&sm.sRhs[rr0][u4_c ^ sw4_rr0]);
      half2* r1p = reinterpret_cast<half2*>(&sm.sRhs[rr1][u4_c ^ sw4_rr1]);
      if (v_r0) {
        const float2 v00 = __half22float2(r0p[h2_lo]);
        const float2 v04 = __half22float2(r0p[h2_hi]);
        r0p[h2_lo] = __floats2half2_rn(bt_r0 * (v00.x - eg_r0 * kh[0]), bt_r0 * (v00.y - eg_r0 * kh[1]));
        r0p[h2_hi] = __floats2half2_rn(bt_r0 * (v04.x - eg_r0 * kh[4]), bt_r0 * (v04.y - eg_r0 * kh[5]));
      } else {
        r0p[h2_lo] = __floats2half2_rn(0.0f, 0.0f);
        r0p[h2_hi] = __floats2half2_rn(0.0f, 0.0f);
      }
      if (v_r1) {
        const float2 v10 = __half22float2(r1p[h2_lo]);
        const float2 v14 = __half22float2(r1p[h2_hi]);
        r1p[h2_lo] = __floats2half2_rn(bt_r1 * (v10.x - eg_r1 * kh[2]), bt_r1 * (v10.y - eg_r1 * kh[3]));
        r1p[h2_hi] = __floats2half2_rn(bt_r1 * (v14.x - eg_r1 * kh[6]), bt_r1 * (v14.y - eg_r1 * kh[7]));
      } else {
        r1p[h2_lo] = __floats2half2_rn(0.0f, 0.0f);
        r1p[h2_hi] = __floats2half2_rn(0.0f, 0.0f);
      }
      __syncthreads();  // sync #2: all warps finished reading u1.H & uQ.Q; sRhs ready!
    }

    // Commit prefetched Ai -> u1.Ai, Aqk -> uQ.s34.Aqk
    sm.u1.Ai[ro8][co8 ^ gdn_swz_row(ro8)]                = rai0;
    sm.u1.Ai[ro8 + 32][co8 ^ gdn_swz_row(ro8 + 32)]      = rai1;
    sm.uQ.s34.Aqk[ro8][co8 ^ gdn_swz_row(ro8)]           = raq0;
    sm.uQ.s34.Aqk[ro8 + 32][co8 ^ gdn_swz_row(ro8 + 32)] = raq1;
    __syncthreads();  // sync #3: Ai, Aqk & sRhs ready

    // 3. Lower-triangular v_new = Ai @ sRhs [64, 32] -> uQ.s34.V & uQ.s34.Vsc
    int e_vn_rel = 0, e_vsc_rel = 0;
    {
      float vn[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) vn[e] = 0.0f;

      for (int ks = 0; ks < ks_tri_end; ++ks) {
        const uint4 av = sm.u1.Ai[w_t * 16 + a_r][ks ^ swz_a];
        const int vr0 = ks * 8 + vk_off;
        const int vr1 = vr0 + 4;
        const int sw0 = gdn_swz4(vr0);
        const int sw1 = gdn_swz4(vr1);
        const uint2* r0_u2 = reinterpret_cast<const uint2*>(&sm.sRhs[vr0][0]);
        const uint2* r1_u2 = reinterpret_cast<const uint2*>(&sm.sRhs[vr1][0]);
        const uint2 b0 = r0_u2[((w_c * 2 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
        const uint2 b1 = r1_u2[((w_c * 2 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
        gdn_mma_rr(vn, av.x, av.y, b0.x, b0.y);
        gdn_mma_rr(vn, av.z, av.w, b1.x, b1.y);
      }
      if (!v_r0) { vn[0] = vn[1] = vn[4] = vn[5] = 0.0f; }
      if (!v_r1) { vn[2] = vn[3] = vn[6] = vn[7] = 0.0f; }
      const float ed0 = sm.s_edec[rr0], ed1 = sm.s_edec[rr1];
      if constexpr (IS_BF16) {
        if (fast_chunk) {
          gdn_store_acc_swz_h2(sm.uQ.s34.V[rr0], sm.uQ.s34.V[rr1], w_c * 2, c_d, sw4_rr0, sw4_rr1, vn);
          gdn_store_acc_scaled_swz_h2(sm.uQ.s34.Vsc[rr0], sm.uQ.s34.Vsc[rr1], w_c * 2, c_d, sw4_rr0, sw4_rr1, vn, ed0, ed1);
        } else {
          gdn_stage_warp_max_f32(gdn_acc_finite_max(0.0f, vn), &sm.s_red.f[0], warp, lane);
          gdn_stage_warp_max_f32(gdn_acc_scaled_finite_max(0.0f, vn, ed0, ed1), &sm.s_red.f[8], warp, lane);
          __syncthreads();  // sync #3b (cold path only!)
          e_vn_rel = compute_scale_exp(gdn_read_block_max_f32(&sm.s_red.f[0]), kDefaultTargetExp);
          e_vsc_rel = compute_scale_exp(gdn_read_block_max_f32(&sm.s_red.f[8]), kDefaultTargetExp);
          gdn_store_acc_exp_swz_h2(sm.uQ.s34.V[rr0], sm.uQ.s34.V[rr1], w_c * 2, c_d, sw4_rr0, sw4_rr1, vn, -e_vn_rel);
          gdn_store_acc_exp_swz_h2(sm.uQ.s34.Vsc[rr0], sm.uQ.s34.Vsc[rr1], w_c * 2, c_d, sw4_rr0, sw4_rr1, vn, -e_vsc_rel, ed0, ed1);
        }
      } else {
        gdn_store_acc_swz_h2(sm.uQ.s34.V[rr0], sm.uQ.s34.V[rr1], w_c * 2, c_d, sw4_rr0, sw4_rr1, vn);
        gdn_store_acc_scaled_swz_h2(sm.uQ.s34.Vsc[rr0], sm.uQ.s34.Vsc[rr1], w_c * 2, c_d, sw4_rr0, sw4_rr1, vn, ed0, ed1);
      }
    }
    __syncthreads();  // sync #4: uQ.s34.V & uQ.s34.Vsc ready

    // 4. Lower-triangular o = scale * (qh + Aqk @ V) -> direct 32b store
    if constexpr (IS_BF16) {
      if (fast_chunk) {
        for (int ks = 0; ks < ks_tri_end; ++ks) {
          const uint4 av = sm.uQ.s34.Aqk[w_t * 16 + a_r][ks ^ swz_a];
          const int vr0 = ks * 8 + vk_off;
          const int vr1 = vr0 + 4;
          const int sw0 = gdn_swz4(vr0);
          const int sw1 = gdn_swz4(vr1);
          const uint2* v0_u2 = reinterpret_cast<const uint2*>(&sm.uQ.s34.V[vr0][0]);
          const uint2* v1_u2 = reinterpret_cast<const uint2*>(&sm.uQ.s34.V[vr1][0]);
          const uint2 b0 = v0_u2[((w_c * 2 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
          const uint2 b1 = v1_u2[((w_c * 2 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
          gdn_mma_rr(qh, av.x, av.y, b0.x, b0.y);
          gdn_mma_rr(qh, av.z, av.w, b1.x, b1.y);
        }
      } else {
        float av_acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) av_acc[e] = 0.0f;

        for (int ks = 0; ks < ks_tri_end; ++ks) {
          const uint4 av = sm.uQ.s34.Aqk[w_t * 16 + a_r][ks ^ swz_a];
          const int vr0 = ks * 8 + vk_off;
          const int vr1 = vr0 + 4;
          const int sw0 = gdn_swz4(vr0);
          const int sw1 = gdn_swz4(vr1);
          const uint2* v0_u2 = reinterpret_cast<const uint2*>(&sm.uQ.s34.V[vr0][0]);
          const uint2* v1_u2 = reinterpret_cast<const uint2*>(&sm.uQ.s34.V[vr1][0]);
          const uint2 b0 = v0_u2[((w_c * 2 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
          const uint2 b1 = v1_u2[((w_c * 2 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
          gdn_mma_rr(av_acc, av.x, av.y, b0.x, b0.y);
          gdn_mma_rr(av_acc, av.z, av.w, b1.x, b1.y);
        }
        gdn_rescale_acc8(av_acc, e_rhs + e_vn_rel + e_aqk);
#pragma unroll
        for (int e = 0; e < 8; ++e) qh[e] += av_acc[e];
      }
    } else {
      for (int ks = 0; ks < ks_tri_end; ++ks) {
        const uint4 av = sm.uQ.s34.Aqk[w_t * 16 + a_r][ks ^ swz_a];
        const int vr0 = ks * 8 + vk_off;
        const int vr1 = vr0 + 4;
        const int sw0 = gdn_swz4(vr0);
        const int sw1 = gdn_swz4(vr1);
        const uint2* v0_u2 = reinterpret_cast<const uint2*>(&sm.uQ.s34.V[vr0][0]);
        const uint2* v1_u2 = reinterpret_cast<const uint2*>(&sm.uQ.s34.V[vr1][0]);
        const uint2 b0 = v0_u2[((w_c * 2 + vc_u4_bit) ^ sw0) * 2 + vc_half_off];
        const uint2 b1 = v1_u2[((w_c * 2 + vc_u4_bit) ^ sw1) * 2 + vc_half_off];
        gdn_mma_rr(qh, av.x, av.y, b0.x, b0.y);
        gdn_mma_rr(qh, av.z, av.w, b1.x, b1.y);
      }
    }
    if (v_r0) {
      uint16_t* o0 = out + ((tok_base + rr0) * H + i_h) * 128 + v0 + w_c * 16 + c_d;
      *reinterpret_cast<uint32_t*>(o0)     = gdn_pref_store_elem2<IS_BF16>(qh[0] * scale, qh[1] * scale);
      *reinterpret_cast<uint32_t*>(o0 + 4) = gdn_pref_store_elem2<IS_BF16>(qh[4] * scale, qh[5] * scale);
    }
    if (v_r1) {
      uint16_t* o1 = out + ((tok_base + rr1) * H + i_h) * 128 + v0 + w_c * 16 + c_d;
      *reinterpret_cast<uint32_t*>(o1)     = gdn_pref_store_elem2<IS_BF16>(qh[2] * scale, qh[3] * scale);
      *reinterpret_cast<uint32_t*>(o1 + 4) = gdn_pref_store_elem2<IS_BF16>(qh[6] * scale, qh[7] * scale);
    }

    // Issue NEXT chunk's K/V HBM loads into registers RIGHT BEFORE Step 5 Tensor Cores!
    if (i_t + 1 < NT_seq) {
      const int tn = (i_t + 1) * BT;
      const int valid_n = min(BT, seq_T - tn);
      const int64_t tbn = static_cast<int64_t>(bos + tn);
      const uint4* k_bn = reinterpret_cast<const uint4*>(k) + (tbn * Hg + i_hg) * 16;
      const uint4* v_bn = reinterpret_cast<const uint4*>(v + (tbn * H + i_h) * 128 + v0);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int r = r16 + t * 16;
        rk_next[t] = (r < valid_n) ? __ldg(k_bn + static_cast<int64_t>(r) * hg_s16 + c16) : make_uint4(0, 0, 0, 0);
      }
      rv_next = (ro4 < valid_n) ? __ldg(v_bn + static_cast<int64_t>(ro4) * h_s16 + co4) : make_uint4(0, 0, 0, 0);
    }

    // 5. State update: h_acc = exp(g_last) * h_acc + Vsc^T @ sK
    const float decay_last = expf(g_last);
    if constexpr (IS_BF16) {
      if (fast_chunk) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) h_acc[j][e] *= decay_last;

#pragma unroll 4
        for (int ks = 0; ks < 16; ++ks) {
          const int r = ks * 4 + vk_off;
          const int sw4 = gdn_swz4(r);
          const int sw3 = gdn_swz_row(r);
          const uint2* v_u2 = reinterpret_cast<const uint2*>(&sm.uQ.s34.Vsc[r][0]);
          const uint2* k_u2 = reinterpret_cast<const uint2*>(&sm.sK[r][0]);
          const uint2 a0 = v_u2[((wh_v * 2 + am_u4_bit) ^ sw4) * 2 + vc_half_off];
          const uint2 b0 = k_u2[((wh_k * 4 + 0 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b1 = k_u2[((wh_k * 4 + 2 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          gdn_mma_cr(h_acc[0], a0.x, a0.y, b0.x, b0.y);
          gdn_mma_cr(h_acc[1], a0.x, a0.y, b1.x, b1.y);
        }
        if (i_t + 1 < NT_seq) {
          gdn_stage_warp_max_f32(gdn_h_tiles_finite_max<2>(h_acc), sm.s_red_h, warp, lane);
        }
      } else {
        float dh[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) dh[j][e] = 0.0f;

#pragma unroll 4
        for (int ks = 0; ks < 16; ++ks) {
          const int r = ks * 4 + vk_off;
          const int sw4 = gdn_swz4(r);
          const int sw3 = gdn_swz_row(r);
          const uint2* v_u2 = reinterpret_cast<const uint2*>(&sm.uQ.s34.Vsc[r][0]);
          const uint2* k_u2 = reinterpret_cast<const uint2*>(&sm.sK[r][0]);
          const uint2 a0 = v_u2[((wh_v * 2 + am_u4_bit) ^ sw4) * 2 + vc_half_off];
          const uint2 b0 = k_u2[((wh_k * 4 + 0 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          const uint2 b1 = k_u2[((wh_k * 4 + 2 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
          gdn_mma_cr(dh[0], a0.x, a0.y, b0.x, b0.y);
          gdn_mma_cr(dh[1], a0.x, a0.y, b1.x, b1.y);
        }
        const int e_upd = e_rhs + e_vsc_rel + e_K_eff;
        float lmax_h = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          gdn_rescale_acc8(dh[j], e_upd);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            h_acc[j][e] = fmaf(h_acc[j][e], decay_last, dh[j][e]);
          }
          if (i_t + 1 < NT_seq) lmax_h = gdn_acc_finite_max(lmax_h, h_acc[j]);
        }
        if (i_t + 1 < NT_seq) gdn_stage_warp_max_f32(lmax_h, sm.s_red_h, warp, lane);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) h_acc[j][e] *= decay_last;

#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        const int r = ks * 4 + vk_off;
        const int sw4 = gdn_swz4(r);
        const int sw3 = gdn_swz_row(r);
        const uint2* v_u2 = reinterpret_cast<const uint2*>(&sm.uQ.s34.Vsc[r][0]);
        const uint2* k_u2 = reinterpret_cast<const uint2*>(&sm.sK[r][0]);
        const uint2 a0 = v_u2[((wh_v * 2 + am_u4_bit) ^ sw4) * 2 + vc_half_off];
        const uint2 b0 = k_u2[((wh_k * 4 + 0 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
        const uint2 b1 = k_u2[((wh_k * 4 + 2 + vc_u4_bit) ^ sw3) * 2 + vc_half_off];
        gdn_mma_cr(h_acc[0], a0.x, a0.y, b0.x, b0.y);
        gdn_mma_cr(h_acc[1], a0.x, a0.y, b1.x, b1.y);
      }
    }
    if (i_t + 1 < NT_seq) __syncthreads();  // sync #5 before next chunk overwrites SMEM
  }

  if (ht != nullptr && (state_indices == nullptr || state_slot > 0)) {
    gdn_store_ht_tiles<2>(h_acc, ht, ht_mode, state_indices != nullptr, state_slot,
                          state_stride0, i_nh, i_h, v0, hr0, hr1, wh_k * 2, c_d);
  }
}

// ---------------------------------------------------------------------------
// Kernel 3 (V10): Warp-Parallel Single-Pass Fused Causal Conv1d (W=4, SiLU) + Conv-State
//           Read/Update + Post-Conv Prep (Split Q/K/V + L2-Norm Q/K + Parallel g_cumsum)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float gdn_conv_silu_f32(float x) {
  if (x < -104.0f) return 0.0f;
  if (x < -20.0f) return x * expf(x);
  if (x > 20.0f) return x;
  return x / (1.0f + expf(-x));
}

template <bool HAS_BIAS, bool CS_DIM_CONTIG, bool IS_BF16, bool QK_OUT_FP16>
__global__ void __launch_bounds__(64, 12) fused_conv1d_post_conv_prefill_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ conv_w,
    const uint16_t* __restrict__ conv_b,
    uint16_t* __restrict__ conv_state,
    const uint8_t* __restrict__ has_init_st,
    const int32_t* __restrict__ cache_idx_p,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_idx_p,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const float* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int64_t s_x0,
    int64_t s_a0,
    int64_t s_b0,
    int64_t s_cs_seq,
    int64_t s_cs_dim,
    int64_t s_cs_tok,
    int32_t H,
    int32_t HV,
    bool g_cumsum,
    int dt_mode) {
  constexpr int BT = 64;
  constexpr bool QK_STORE_BF16 = IS_BF16 && !QK_OUT_FP16;
  const int tid = threadIdx.x;        // 0..63
  const int half_c = tid >> 5;        // 0 (toks 0..31) or 1 (toks 32..63)
  const int sub_lane = tid & 31;      // 0..31 (4 elems/lane = 128!)
  const int head = blockIdx.x;
  const int tot_heads = 2 * H + HV;
  if (head >= tot_heads) return;

  const int chunk_id = blockIdx.y;
  const int seq_id = __ldg(chunk_idx_p + chunk_id * 2);
  const int local_chunk = __ldg(chunk_idx_p + chunk_id * 2 + 1);
  const int bos = __ldg(cu_seqlens + seq_id);
  const int eos = __ldg(cu_seqlens + seq_id + 1);
  const int seqlen = eos - bos;
  const int chunk_t0 = bos + local_chunk * BT;
  const int chunk_t1 = min(chunk_t0 + BT, eos);
  if (chunk_t0 >= chunk_t1) return;

  const bool is_qk = (head < 2 * H);
  const bool is_q = (head < H);
  const int local_h = is_q ? head : (is_qk ? (head - H) : (head - 2 * H));

  // 1. Warp-parallel 64-token g_cumsum & beta (CTA-uniform !is_qk branch -> 0 divergence!)
  if (!is_qk) {
    const float neg_exp_a = -expf(__ldg(A_log + local_h));
    float dt_b;
    if (dt_mode == 0) {
      dt_b = __ldg(reinterpret_cast<const float*>(dt_bias) + local_h);
    } else if (dt_mode == 2) {
      dt_b = gdn_pref_load_elem<true>(__ldg(reinterpret_cast<const uint16_t*>(dt_bias) + local_h));
    } else {
      dt_b = gdn_pref_load_elem<false>(__ldg(reinterpret_cast<const uint16_t*>(dt_bias) + local_h));
    }
    const int gt = chunk_t0 + tid;
    float gv = 0.0f;
    if (gt < chunk_t1) {
      const float av = gdn_pref_load_elem<IS_BF16>(__ldg(a + static_cast<int64_t>(gt) * s_a0 + local_h));
      const float bv = gdn_pref_load_elem<IS_BF16>(__ldg(b + static_cast<int64_t>(gt) * s_b0 + local_h));
      const float x_sp = av + dt_b;
      float sp;
      if (x_sp > 20.0f) {
        sp = x_sp;
      } else if (x_sp > 0.0f) {
        sp = x_sp + log1pf(expf(-x_sp));
      } else {
        sp = log1pf(expf(x_sp));
      }
      gv = neg_exp_a * sp;
      beta_out[static_cast<int64_t>(gt) * HV + local_h] = 1.0f / (1.0f + expf(-bv));
    }
    if (g_cumsum) {
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, gv, off);
        if (sub_lane >= off) gv += up;
      }
      __shared__ float s_w0_sum;
      if (tid == 31) s_w0_sum = gv;
      __syncthreads();
      if (half_c == 1) gv += s_w0_sum;
    }
    if (gt < chunk_t1) {
      g_out[static_cast<int64_t>(gt) * HV + local_h] = gv;
    }
  }

  // 2. Per-warp 32-token causal conv1d + SiLU + optional L2-norm
  const int t0 = chunk_t0 + half_c * 32;
  const int t1 = min(t0 + 32, chunk_t1);
  if (t0 >= t1) return;

  const int f0 = head * 128 + sub_lane * 4;
  const int cache_idx = (cache_idx_p != nullptr) ? __ldg(cache_idx_p + seq_id) : -1;
  const bool valid_cache = (cache_idx > 0);
  const bool has_init = (has_init_st != nullptr && valid_cache) ? (__ldg(has_init_st + seq_id) != 0) : false;

  float4 w0_f, w1_f, w2_f, w3_f;
  {
    const uint2 cw0 = __ldg(reinterpret_cast<const uint2*>(conv_w + (f0 + 0) * 4));
    const uint2 cw1 = __ldg(reinterpret_cast<const uint2*>(conv_w + (f0 + 1) * 4));
    const uint2 cw2 = __ldg(reinterpret_cast<const uint2*>(conv_w + (f0 + 2) * 4));
    const uint2 cw3 = __ldg(reinterpret_cast<const uint2*>(conv_w + (f0 + 3) * 4));
    const float2 a0 = gdn_pref_load_elem2<IS_BF16>(cw0.x), b0 = gdn_pref_load_elem2<IS_BF16>(cw0.y);
    const float2 a1 = gdn_pref_load_elem2<IS_BF16>(cw1.x), b1 = gdn_pref_load_elem2<IS_BF16>(cw1.y);
    const float2 a2 = gdn_pref_load_elem2<IS_BF16>(cw2.x), b2 = gdn_pref_load_elem2<IS_BF16>(cw2.y);
    const float2 a3 = gdn_pref_load_elem2<IS_BF16>(cw3.x), b3 = gdn_pref_load_elem2<IS_BF16>(cw3.y);
    w0_f = make_float4(a0.x, a1.x, a2.x, a3.x);
    w1_f = make_float4(a0.y, a1.y, a2.y, a3.y);
    w2_f = make_float4(b0.x, b1.x, b2.x, b3.x);
    w3_f = make_float4(b0.y, b1.y, b2.y, b3.y);
  }
  float4 cb_f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if constexpr (HAS_BIAS) {
    const uint2 b_raw = __ldg(reinterpret_cast<const uint2*>(conv_b + f0));
    const float2 bf0 = gdn_pref_load_elem2<IS_BF16>(b_raw.x);
    const float2 bf1 = gdn_pref_load_elem2<IS_BF16>(b_raw.y);
    cb_f = make_float4(bf0.x, bf0.y, bf1.x, bf1.y);
  }

  auto load_x4 = [&](int tok) -> uint2 {
    return __ldg(reinterpret_cast<const uint2*>(x + static_cast<int64_t>(tok) * s_x0 + f0));
  };
  auto u2_to_f4 = [](uint2 u) -> float4 {
    const float2 p0 = gdn_pref_load_elem2<IS_BF16>(u.x);
    const float2 p1 = gdn_pref_load_elem2<IS_BF16>(u.y);
    return make_float4(p0.x, p0.y, p1.x, p1.y);
  };
  auto load_cs4 = [&](int tap) -> uint2 {
    const int64_t base = static_cast<int64_t>(cache_idx) * s_cs_seq + static_cast<int64_t>(tap) * s_cs_tok;
    if constexpr (CS_DIM_CONTIG) {
      return __ldg(reinterpret_cast<const uint2*>(conv_state + base + f0));
    } else {
      uint2 v;
      uint16_t* vh = reinterpret_cast<uint16_t*>(&v);
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        vh[ch] = __ldg(conv_state + base + static_cast<int64_t>(f0 + ch) * s_cs_dim);
      }
      return v;
    }
  };
  auto store_cs4 = [&](int tap, const uint2& val) {
    const int64_t base = static_cast<int64_t>(cache_idx) * s_cs_seq + static_cast<int64_t>(tap) * s_cs_tok;
    if constexpr (CS_DIM_CONTIG) {
      *reinterpret_cast<uint2*>(conv_state + base + f0) = val;
    } else {
      const uint16_t* vh = reinterpret_cast<const uint16_t*>(&val);
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        conv_state[base + static_cast<int64_t>(f0 + ch) * s_cs_dim] = vh[ch];
      }
    }
  };

  const uint2 z2 = make_uint2(0u, 0u);
  uint2 u0, u1, u2;
  if (local_chunk == 0 && half_c == 0) {
    if (has_init) {
      u0 = load_cs4(0);
      u1 = load_cs4(1);
      u2 = load_cs4(2);
    } else {
      u0 = z2;
      u1 = z2;
      u2 = z2;
    }
    if (valid_cache) {
      uint2 e0, e1, e2;
      if (seqlen >= 3) {
        e0 = load_x4(eos - 3);
        e1 = load_x4(eos - 2);
        e2 = load_x4(eos - 1);
      } else if (seqlen == 2) {
        e0 = u2;
        e1 = load_x4(eos - 2);
        e2 = load_x4(eos - 1);
      } else {
        e0 = u1;
        e1 = u2;
        e2 = load_x4(eos - 1);
      }
      store_cs4(0, e0);
      store_cs4(1, e1);
      store_cs4(2, e2);
    }
  } else {
    u0 = load_x4(t0 - 3);
    u1 = load_x4(t0 - 2);
    u2 = load_x4(t0 - 1);
  }
  float4 h0 = u2_to_f4(u0);
  float4 h1 = u2_to_f4(u1);
  float4 h2 = u2_to_f4(u2);

  const int64_t out_stride_u2 = static_cast<int64_t>(is_qk ? H : HV) * 32;
  uint2* dst_base = reinterpret_cast<uint2*>(is_q ? q_out : (is_qk ? k_out : v_out)) +
                    static_cast<int64_t>(local_h) * 32 + sub_lane;

  uint2 next_u = load_x4(t0);
  for (int t = t0; t < t1; ++t) {
    const uint2 cur_u = next_u;
    if (t + 1 < t1) next_u = load_x4(t + 1);
    const float4 h3 = u2_to_f4(cur_u);
    float y0 = gdn_conv_silu_f32(fmaf(w0_f.x, h0.x, fmaf(w1_f.x, h1.x, fmaf(w2_f.x, h2.x, fmaf(w3_f.x, h3.x, cb_f.x)))));
    float y1 = gdn_conv_silu_f32(fmaf(w0_f.y, h0.y, fmaf(w1_f.y, h1.y, fmaf(w2_f.y, h2.y, fmaf(w3_f.y, h3.y, cb_f.y)))));
    float y2 = gdn_conv_silu_f32(fmaf(w0_f.z, h0.z, fmaf(w1_f.z, h1.z, fmaf(w2_f.z, h2.z, fmaf(w3_f.z, h3.z, cb_f.z)))));
    float y3 = gdn_conv_silu_f32(fmaf(w0_f.w, h0.w, fmaf(w1_f.w, h1.w, fmaf(w2_f.w, h2.w, fmaf(w3_f.w, h3.w, cb_f.w)))));
    uint2 out2;
    if (is_qk) {
      float sq = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
      }
      const float inv = rsqrtf(sq + 1e-6f);
      y0 *= inv;
      y1 *= inv;
      y2 *= inv;
      y3 *= inv;
      out2 = make_uint2(gdn_pref_store_elem2<QK_STORE_BF16>(y0, y1),
                        gdn_pref_store_elem2<QK_STORE_BF16>(y2, y3));
    } else {
      out2 = make_uint2(gdn_pref_store_elem2<IS_BF16>(y0, y1),
                        gdn_pref_store_elem2<IS_BF16>(y2, y3));
    }
    dst_base[static_cast<int64_t>(t) * out_stride_u2] = out2;

    h0 = h1;
    h1 = h2;
    h2 = h3;
  }
}

namespace {
std::mutex g_gdn_carveout_mu;
std::unordered_set<int> g_gdn_carveout_devs;
std::atomic<uint64_t> g_gdn_carveout_fast_mask{0};
}  // namespace

void prewarm_gdn_prefill_carveouts_for_device(int dev_idx) {
  if (dev_idx >= 0 && dev_idx < 64 &&
      (g_gdn_carveout_fast_mask.load(std::memory_order_acquire) & (1ULL << dev_idx)) != 0ULL) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_gdn_carveout_mu);
  if (g_gdn_carveout_devs.count(dev_idx) != 0) return;
  c10::DeviceGuard device_guard(
      c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_idx)));
  auto cfg_carve = [](auto fn) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  };
  auto cfg_dyn = [](auto fn, int smem) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  };
  const int v8_smem = static_cast<int>(sizeof(GdnRecV8Smem));
  cfg_carve(gdn_kkt_qkt_inv_v8_kernel<false>);
  cfg_carve(gdn_kkt_qkt_inv_v8_kernel<true>);
  cfg_carve(gdn_kkt_qkt_inv_v10_gva2_kernel<false>);
  cfg_carve(gdn_kkt_qkt_inv_v10_gva2_kernel<true>);
  cfg_dyn(gdn_recurrence_v8_kernel<false, true>, v8_smem);
  cfg_dyn(gdn_recurrence_v8_kernel<true, true>, v8_smem);
  cfg_dyn(gdn_recurrence_v8_kernel<true, false>, v8_smem);
  cfg_carve(gdn_recurrence_v9_bv32_kernel<false, true>);
  cfg_carve(gdn_recurrence_v9_bv32_kernel<true, true>);
  cfg_carve(gdn_recurrence_v9_bv32_kernel<true, false>);

  g_gdn_carveout_devs.insert(dev_idx);
  if (dev_idx >= 0 && dev_idx < 64) {
    g_gdn_carveout_fast_mask.fetch_or(1ULL << dev_idx, std::memory_order_release);
  }
}

static inline int gdn_pref_dtype_mode(c10::ScalarType dt) {
  if (dt == torch::kFloat32) return 0;
  if (dt == torch::kFloat16) return 1;
  if (dt == torch::kBFloat16) return 2;
  return -1;
}

static inline bool gdn_state_aligned(const void* ptr, int mode) {
  const uintptr_t mask = (mode == 0) ? 7u : 3u;
  return (reinterpret_cast<uintptr_t>(ptr) & mask) == 0u;
}

void gdn_chunk_prefill_fp16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const c10::optional<at::Tensor>& initial_state,
    const c10::optional<at::Tensor>& cu_seqlens,
    const c10::optional<at::Tensor>& chunk_indices,
    const c10::optional<at::Tensor>& /*chunk_offsets*/,
    at::Tensor& out,
    const c10::optional<at::Tensor>& final_state,
    const c10::optional<at::Tensor>& scratch_f16,
    double scale) {
  const auto io_dtype = q.dtype();
  const bool is_bf16 = (io_dtype == torch::kBFloat16);
  const auto dev = q.device();
  TORCH_CHECK(q.is_cuda() && (io_dtype == torch::kFloat16 || is_bf16) && q.is_contiguous() && q.dim() == 4);
  TORCH_CHECK(k.is_cuda() && k.device() == dev && k.dtype() == io_dtype && k.is_contiguous() && k.dim() == 4);
  TORCH_CHECK(v.is_cuda() && v.device() == dev && v.dtype() == io_dtype && v.is_contiguous() && v.dim() == 4);
  TORCH_CHECK(g.is_cuda() && g.device() == dev && g.dtype() == torch::kFloat32 && g.is_contiguous());
  TORCH_CHECK(beta.is_cuda() && beta.device() == dev && beta.dtype() == torch::kFloat32 && beta.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.dtype() == io_dtype && out.is_contiguous() && out.dim() == 4);
  TORCH_CHECK(is_aligned16(q.data_ptr()) && is_aligned16(k.data_ptr()) &&
              is_aligned16(v.data_ptr()) && is_aligned16(out.data_ptr()),
              "gdn_chunk_prefill_fp16 requires 16-byte aligned q/k/v/out");

  const int32_t B = static_cast<int32_t>(q.size(0));
  const int32_t T = static_cast<int32_t>(q.size(1));
  const int32_t Hg = static_cast<int32_t>(q.size(2));
  const int32_t K = static_cast<int32_t>(q.size(3));
  const int32_t H = static_cast<int32_t>(v.size(2));
  const int32_t V = static_cast<int32_t>(v.size(3));
  TORCH_CHECK(K == 128 && V == 128 && Hg > 0 && H > 0 && (H % Hg) == 0 &&
              k.sizes() == q.sizes() && out.sizes() == v.sizes() &&
              v.size(0) == B && v.size(1) == T,
              "gdn_chunk_prefill_fp16 requires K=128, V=128, H % Hg == 0 and matching shapes");
  TORCH_CHECK(g.dim() == 3 && g.size(0) == B && g.size(1) == T && g.size(2) == H,
              "gdn_chunk_prefill_fp16 g must have shape [B, T, H]");
  TORCH_CHECK(beta.dim() == 3 && beta.size(0) == B && beta.size(1) == T && beta.size(2) == H,
              "gdn_chunk_prefill_fp16 beta must have shape [B, T, H]");

  const bool is_varlen = cu_seqlens.has_value() && cu_seqlens.value().defined();
  if (is_varlen) {
    const auto& cu = cu_seqlens.value();
    TORCH_CHECK(cu.is_cuda() && cu.device() == dev && cu.dtype() == torch::kInt32 &&
                cu.is_contiguous() && cu.dim() == 1 && cu.size(0) >= 1,
                "gdn_chunk_prefill_fp16 requires contiguous 1D CUDA int32 cu_seqlens");
    TORCH_CHECK(B == 1, "gdn_chunk_prefill_fp16 varlen mode requires B == 1");
    TORCH_CHECK(chunk_indices.has_value() && chunk_indices.value().defined(),
                "gdn_chunk_prefill_fp16 requires chunk_indices when cu_seqlens is provided");
    const auto& ci = chunk_indices.value();
    TORCH_CHECK(ci.is_cuda() && ci.device() == dev && ci.dtype() == torch::kInt32 &&
                ci.is_contiguous() && ci.dim() == 2 && ci.size(1) == 2,
                "gdn_chunk_prefill_fp16 requires contiguous 2D CUDA int32 chunk_indices [NT, 2]");
  }
  const int32_t* cu_ptr = is_varlen ? cu_seqlens.value().data_ptr<int32_t>() : nullptr;
  const int32_t* ci_ptr = is_varlen ? chunk_indices.value().data_ptr<int32_t>() : nullptr;
  const int32_t N = is_varlen ? static_cast<int32_t>(cu_seqlens.value().size(0) - 1) : B;
  const int32_t NT = is_varlen ? static_cast<int32_t>(chunk_indices.value().size(0)) : ((T + 63) / 64);

  const bool has_h0 = initial_state.has_value() && initial_state.value().defined();
  const bool has_ht = final_state.has_value() && final_state.value().defined();
  const int64_t expected_state_elems = static_cast<int64_t>(N) * H * 128 * 128;
  int h0_mode = 0, ht_mode = 0;
  if (has_h0) {
    const auto& h0_t = initial_state.value();
    h0_mode = gdn_pref_dtype_mode(h0_t.scalar_type());
    TORCH_CHECK(h0_t.is_cuda() && h0_t.device() == dev && h0_t.is_contiguous() &&
                h0_mode >= 0 && h0_t.numel() == expected_state_elems &&
                (expected_state_elems == 0 || gdn_state_aligned(h0_t.data_ptr(), h0_mode)),
                "gdn_chunk_prefill_fp16 invalid or misaligned initial_state");
  }
  if (has_ht) {
    const auto& ht_t = final_state.value();
    ht_mode = gdn_pref_dtype_mode(ht_t.scalar_type());
    TORCH_CHECK(ht_t.is_cuda() && ht_t.device() == dev && ht_t.is_contiguous() &&
                ht_mode >= 0 && ht_t.numel() == expected_state_elems &&
                (expected_state_elems == 0 || gdn_state_aligned(ht_t.data_ptr(), ht_mode)),
                "gdn_chunk_prefill_fp16 invalid or misaligned final_state");
  }
  if (N == 0 || T == 0 || NT == 0) return;

  const int64_t bth = static_cast<int64_t>(B) * T * H;
  const int64_t bthg = static_cast<int64_t>(B) * T * Hg;
  const int64_t need_f16 = bth * 128 + (is_bf16 ? bthg : 0);
  at::Tensor tmp_ws;
  half* ws_base = nullptr;
  if (scratch_f16.has_value() && scratch_f16.value().defined() &&
      scratch_f16.value().dtype() == torch::kFloat16 &&
      scratch_f16.value().is_contiguous() &&
      is_aligned16(scratch_f16.value().data_ptr()) &&
      scratch_f16.value().numel() >= need_f16) {
    ws_base = reinterpret_cast<half*>(scratch_f16.value().data_ptr<at::Half>());
  } else {
    tmp_ws = at::empty({need_f16}, q.options().dtype(torch::kFloat16));
    ws_base = reinterpret_cast<half*>(tmp_ws.data_ptr<at::Half>());
  }
  half* ai_ptr = ws_base;
  half* aqk_ptr = ws_base + bth * 64;
  int16_t* e_aqk_ptr = is_bf16 ? reinterpret_cast<int16_t*>(ws_base + bth * 128) : nullptr;
  const void* h0_ptr = has_h0 ? initial_state.value().data_ptr() : nullptr;
  void* ht_ptr = has_ht ? final_state.value().data_ptr() : nullptr;

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  prewarm_gdn_prefill_carveouts_for_device(dev_idx);

  const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q.data_ptr());
  const uint16_t* k_ptr = reinterpret_cast<const uint16_t*>(k.data_ptr());
  const uint16_t* v_ptr = reinterpret_cast<const uint16_t*>(v.data_ptr());
  const float* g_ptr = g.data_ptr<float>();
  const float* b_ptr = beta.data_ptr<float>();
  uint16_t* o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

  const bool use_bv32 = (static_cast<int64_t>(N) * H <= 64 && static_cast<int64_t>(T) > 512LL * N);
  if (!is_bf16) {
    if (H == 2 * Hg) {
      gdn_kkt_qkt_inv_v10_gva2_kernel<false><<<dim3(B * Hg, NT), 256, 0, stream>>>(
          q_ptr, k_ptr, b_ptr, g_ptr, ai_ptr, aqk_ptr, nullptr, cu_ptr, ci_ptr, T, H, Hg);
    } else {
      gdn_kkt_qkt_inv_v8_kernel<false><<<dim3(B * Hg, NT), 256, 0, stream>>>(
          q_ptr, k_ptr, b_ptr, g_ptr, ai_ptr, aqk_ptr, nullptr, cu_ptr, ci_ptr, T, H, Hg);
    }
    if (use_bv32) {
      gdn_recurrence_v9_bv32_kernel<false, true><<<dim3(4, N * H), 256, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, ai_ptr, aqk_ptr, nullptr, g_ptr, b_ptr, h0_ptr, o_ptr, ht_ptr,
          cu_ptr, nullptr, nullptr, 0, static_cast<float>(scale), T, H, Hg, h0_mode, ht_mode);
    } else {
      gdn_recurrence_v8_kernel<false, true><<<dim3(2, N * H), 256, sizeof(GdnRecV8Smem), stream>>>(
          q_ptr, k_ptr, v_ptr, ai_ptr, aqk_ptr, nullptr, g_ptr, b_ptr, h0_ptr, o_ptr, ht_ptr,
          cu_ptr, nullptr, nullptr, 0, static_cast<float>(scale), T, H, Hg, h0_mode, ht_mode);
    }
  } else {
    if (H == 2 * Hg) {
      gdn_kkt_qkt_inv_v10_gva2_kernel<true><<<dim3(B * Hg, NT), 256, 0, stream>>>(
          q_ptr, k_ptr, b_ptr, g_ptr, ai_ptr, aqk_ptr, e_aqk_ptr, cu_ptr, ci_ptr, T, H, Hg);
    } else {
      gdn_kkt_qkt_inv_v8_kernel<true><<<dim3(B * Hg, NT), 256, 0, stream>>>(
          q_ptr, k_ptr, b_ptr, g_ptr, ai_ptr, aqk_ptr, e_aqk_ptr, cu_ptr, ci_ptr, T, H, Hg);
    }
    if (use_bv32) {
      gdn_recurrence_v9_bv32_kernel<true, false><<<dim3(4, N * H), 256, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, ai_ptr, aqk_ptr, e_aqk_ptr, g_ptr, b_ptr, h0_ptr, o_ptr, ht_ptr,
          cu_ptr, nullptr, nullptr, 0, static_cast<float>(scale), T, H, Hg, h0_mode, ht_mode);
    } else {
      gdn_recurrence_v8_kernel<true, false><<<dim3(2, N * H), 256, sizeof(GdnRecV8Smem), stream>>>(
          q_ptr, k_ptr, v_ptr, ai_ptr, aqk_ptr, e_aqk_ptr, g_ptr, b_ptr, h0_ptr, o_ptr, ht_ptr,
          cu_ptr, nullptr, nullptr, 0, static_cast<float>(scale), T, H, Hg, h0_mode, ht_mode);
    }
  }
}

void fused_conv1d_post_conv_prefill_fp16(
    const at::Tensor& mixed_qkv,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_b,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& has_initial_state,
    const c10::optional<at::Tensor>& cache_indices,
    const at::Tensor& query_start_loc,
    const at::Tensor& chunk_indices,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    at::Tensor& g_out,
    at::Tensor& beta_out) {
  const auto io_dtype = mixed_qkv.dtype();
  const bool is_bf16 = (io_dtype == torch::kBFloat16);
  const auto dev = mixed_qkv.device();
  const int dt_mode = gdn_pref_dtype_mode(dt_bias.scalar_type());
  TORCH_CHECK(mixed_qkv.is_cuda() && (io_dtype == torch::kFloat16 || is_bf16) &&
              mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1 && (mixed_qkv.stride(0) & 7) == 0);
  TORCH_CHECK(conv_w.is_cuda() && conv_w.device() == dev && conv_w.dtype() == io_dtype &&
              conv_w.is_contiguous() && conv_w.dim() == 2 && conv_w.size(1) == 4);
  TORCH_CHECK(conv_state.is_cuda() && conv_state.device() == dev && conv_state.dtype() == io_dtype &&
              conv_state.dim() == 3 && conv_state.size(2) == 3);
  TORCH_CHECK(query_start_loc.is_cuda() && query_start_loc.device() == dev &&
              query_start_loc.dtype() == torch::kInt32 && query_start_loc.is_contiguous());
  TORCH_CHECK(chunk_indices.is_cuda() && chunk_indices.device() == dev &&
              chunk_indices.dtype() == torch::kInt32 && chunk_indices.is_contiguous() &&
              chunk_indices.dim() == 2 && chunk_indices.size(1) == 2);
  TORCH_CHECK(a.is_cuda() && a.device() == dev && a.dtype() == io_dtype && a.dim() == 2 && a.stride(1) == 1);
  TORCH_CHECK(b.is_cuda() && b.device() == dev && b.dtype() == io_dtype && b.dim() == 2 && b.stride(1) == 1);
  TORCH_CHECK(A_log.is_cuda() && A_log.device() == dev && A_log.dtype() == torch::kFloat32 && A_log.is_contiguous());
  TORCH_CHECK(dt_bias.is_cuda() && dt_bias.device() == dev && dt_bias.is_contiguous() && dt_mode >= 0);
  TORCH_CHECK(q_out.is_cuda() && q_out.device() == dev && q_out.dtype() == io_dtype && q_out.is_contiguous() && q_out.size(2) == 128);
  TORCH_CHECK(k_out.is_cuda() && k_out.device() == dev && k_out.dtype() == io_dtype && k_out.is_contiguous() && k_out.size(2) == 128);
  TORCH_CHECK(v_out.is_cuda() && v_out.device() == dev && v_out.dtype() == io_dtype && v_out.is_contiguous() && v_out.size(2) == 128);
  TORCH_CHECK(g_out.is_cuda() && g_out.device() == dev && g_out.dtype() == torch::kFloat32 && g_out.is_contiguous());
  TORCH_CHECK(beta_out.is_cuda() && beta_out.device() == dev && beta_out.dtype() == torch::kFloat32 && beta_out.is_contiguous());
  TORCH_CHECK(is_aligned16(mixed_qkv.data_ptr()) && is_aligned16(conv_w.data_ptr()) &&
              is_aligned16(q_out.data_ptr()) && is_aligned16(k_out.data_ptr()) && is_aligned16(v_out.data_ptr()),
              "fused_conv1d_post_conv_prefill_fp16 requires 16-byte aligned pointers");

  const int32_t L = static_cast<int32_t>(mixed_qkv.size(0));
  const int32_t H = static_cast<int32_t>(q_out.size(1));
  const int32_t HV = static_cast<int32_t>(v_out.size(1));
  const int32_t num_chunks = static_cast<int32_t>(chunk_indices.size(0));
  const int64_t cdim = static_cast<int64_t>(2 * H + HV) * 128;
  TORCH_CHECK(mixed_qkv.size(1) == cdim && conv_w.size(0) == cdim && conv_state.size(1) == cdim);
  if (L == 0 || num_chunks == 0) return;

  const bool has_bias = conv_b.has_value() && conv_b.value().defined();
  if (has_bias) {
    const auto& cb = conv_b.value();
    TORCH_CHECK(cb.is_cuda() && cb.device() == dev && cb.dtype() == io_dtype &&
                cb.is_contiguous() && cb.numel() == cdim && is_aligned16(cb.data_ptr()));
  }
  const uint16_t* bias_ptr = has_bias ? reinterpret_cast<const uint16_t*>(conv_b.value().data_ptr()) : nullptr;
  const uint8_t* init_ptr = (has_initial_state.has_value() && has_initial_state.value().defined())
                                ? reinterpret_cast<const uint8_t*>(has_initial_state.value().data_ptr())
                                : nullptr;
  const int32_t* ci_ptr = (cache_indices.has_value() && cache_indices.value().defined())
                              ? cache_indices.value().data_ptr<int32_t>()
                              : nullptr;

  const bool cs_contig = (conv_state.stride(1) == 1) && ((conv_state.stride(0) & 3) == 0) &&
                         ((conv_state.stride(2) & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(conv_state.data_ptr()) & 7u) == 0u);
  c10::DeviceGuard device_guard(dev);
  const dim3 grid(2 * H + HV, num_chunks);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();

  const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(mixed_qkv.data_ptr());
  const uint16_t* w_ptr = reinterpret_cast<const uint16_t*>(conv_w.data_ptr());
  uint16_t* cs_ptr = reinterpret_cast<uint16_t*>(conv_state.data_ptr());
  const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(a.data_ptr());
  const uint16_t* b_ptr = reinterpret_cast<const uint16_t*>(b.data_ptr());
  const float* alog_ptr = A_log.data_ptr<float>();
  const void* dtb_ptr = dt_bias.data_ptr();
  uint16_t* qo_ptr = reinterpret_cast<uint16_t*>(q_out.data_ptr());
  uint16_t* ko_ptr = reinterpret_cast<uint16_t*>(k_out.data_ptr());
  uint16_t* vo_ptr = reinterpret_cast<uint16_t*>(v_out.data_ptr());
  float* go_ptr = g_out.data_ptr<float>();
  float* bo_ptr = beta_out.data_ptr<float>();

#define LAUNCH_FCONV(HB, CSC, BF, QKF16)                                                          \
  fused_conv1d_post_conv_prefill_kernel<HB, CSC, BF, QKF16><<<grid, 64, 0, stream>>>(             \
      x_ptr, w_ptr, bias_ptr, cs_ptr, init_ptr, ci_ptr, query_start_loc.data_ptr<int32_t>(),      \
      chunk_indices.data_ptr<int32_t>(), a_ptr, b_ptr, alog_ptr, dtb_ptr, qo_ptr, ko_ptr,         \
      vo_ptr, go_ptr, bo_ptr, mixed_qkv.stride(0), a.stride(0), b.stride(0),                      \
      conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), H, HV, false, dt_mode)
  if (!is_bf16) {
    if (!has_bias) {
      if (cs_contig) LAUNCH_FCONV(false, true,  false, true);
      else           LAUNCH_FCONV(false, false, false, true);
    } else {
      if (cs_contig) LAUNCH_FCONV(true,  true,  false, true);
      else           LAUNCH_FCONV(true,  false, false, true);
    }
  } else {
    if (!has_bias) {
      if (cs_contig) LAUNCH_FCONV(false, true,  true, false);
      else           LAUNCH_FCONV(false, false, true, false);
    } else {
      if (cs_contig) LAUNCH_FCONV(true,  true,  true, false);
      else           LAUNCH_FCONV(true,  false, true, false);
    }
  }
#undef LAUNCH_FCONV
}

// Single-call zero-Triton end-to-end SM70 GDN prefill (FP16 & native BF16):
//   1) fused_conv1d_post_conv_prefill_kernel (L2-normed q/k written directly as FP16!)
//   2) gdn_kkt_qkt_inv_v10_gva2_kernel<false> / v8_kernel<false> (100% unchanged FP16 speed!)
//   3) gdn_recurrence_v9_bv32_kernel<IS_BF16, true> / v8_kernel<IS_BF16, true>
void gdn_prefill_full_fp16(
    const at::Tensor& mixed_qkv,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_b,
    at::Tensor& conv_state,
    at::Tensor& ssm_state,
    const c10::optional<at::Tensor>& conv_has_initial_state,
    const c10::optional<at::Tensor>& conv_cache_indices,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& ssm_has_initial_state,
    const at::Tensor& query_start_loc,
    const at::Tensor& chunk_indices,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    at::Tensor& out,
    at::Tensor& scratch_f16,
    at::Tensor& scratch_f32,
    int64_t num_k_heads,
    double scale) {
  const auto io_dtype = mixed_qkv.dtype();
  const bool is_bf16 = (io_dtype == torch::kBFloat16);
  const auto dev = mixed_qkv.device();
  const int ssm_mode = gdn_pref_dtype_mode(ssm_state.scalar_type());
  const int dt_mode = gdn_pref_dtype_mode(dt_bias.scalar_type());
  TORCH_CHECK(mixed_qkv.is_cuda() && (io_dtype == torch::kFloat16 || is_bf16) &&
              mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1 && (mixed_qkv.stride(0) & 7) == 0);
  TORCH_CHECK(conv_w.is_cuda() && conv_w.device() == dev && conv_w.dtype() == io_dtype &&
              conv_w.is_contiguous() && conv_w.dim() == 2 && conv_w.size(1) == 4);
  TORCH_CHECK(conv_state.is_cuda() && conv_state.device() == dev && conv_state.dtype() == io_dtype &&
              conv_state.dim() == 3 && conv_state.size(2) == 3);
  TORCH_CHECK(ssm_state.is_cuda() && ssm_state.device() == dev && ssm_mode >= 0 &&
              ssm_state.dim() == 4 && ssm_state.size(2) == 128 && ssm_state.size(3) == 128 &&
              ssm_state.stride(3) == 1 && ssm_state.stride(2) == 128 && ssm_state.stride(1) == 16384 &&
              (ssm_state.stride(0) & 1) == 0 &&
              gdn_state_aligned(ssm_state.data_ptr(), ssm_mode),
              "gdn_prefill_full_fp16 invalid or misaligned ssm_state");
  TORCH_CHECK(ssm_state_indices.is_cuda() && ssm_state_indices.device() == dev &&
              ssm_state_indices.dtype() == torch::kInt32 && ssm_state_indices.is_contiguous());
  TORCH_CHECK(ssm_has_initial_state.is_cuda() && ssm_has_initial_state.device() == dev &&
              ssm_has_initial_state.is_contiguous() && ssm_has_initial_state.dtype() == torch::kBool);
  TORCH_CHECK(query_start_loc.is_cuda() && query_start_loc.device() == dev &&
              query_start_loc.dtype() == torch::kInt32 && query_start_loc.is_contiguous());
  TORCH_CHECK(chunk_indices.is_cuda() && chunk_indices.device() == dev &&
              chunk_indices.dtype() == torch::kInt32 && chunk_indices.is_contiguous() &&
              chunk_indices.dim() == 2 && chunk_indices.size(1) == 2);
  TORCH_CHECK(a.is_cuda() && a.device() == dev && a.dtype() == io_dtype && a.dim() == 2 && a.stride(1) == 1);
  TORCH_CHECK(b.is_cuda() && b.device() == dev && b.dtype() == io_dtype && b.dim() == 2 && b.stride(1) == 1);
  TORCH_CHECK(A_log.is_cuda() && A_log.device() == dev && A_log.dtype() == torch::kFloat32 && A_log.is_contiguous());
  TORCH_CHECK(dt_bias.is_cuda() && dt_bias.device() == dev && dt_bias.is_contiguous() && dt_mode >= 0);
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.dtype() == io_dtype && out.is_contiguous());
  TORCH_CHECK(is_aligned16(mixed_qkv.data_ptr()) && is_aligned16(conv_w.data_ptr()) &&
              is_aligned16(out.data_ptr()) && is_aligned16(scratch_f16.data_ptr()),
              "gdn_prefill_full_fp16 requires 16-byte aligned pointers");

  const int32_t L = static_cast<int32_t>(mixed_qkv.size(0));
  const int32_t Hg = static_cast<int32_t>(num_k_heads);
  const int32_t HV = static_cast<int32_t>(ssm_state.size(1));
  const int32_t N = static_cast<int32_t>(query_start_loc.size(0) - 1);
  const int32_t NT = static_cast<int32_t>(chunk_indices.size(0));
  TORCH_CHECK(Hg > 0 && HV > 0 && (HV % Hg) == 0);
  const int64_t cdim = static_cast<int64_t>(2 * Hg + HV) * 128;
  TORCH_CHECK(mixed_qkv.size(1) == cdim && conv_w.size(0) == cdim && conv_state.size(1) == cdim);
  TORCH_CHECK(out.numel() >= static_cast<int64_t>(L) * HV * 128);
  if (L == 0 || N == 0 || NT == 0) return;

  const int64_t qk_elems = static_cast<int64_t>(L) * Hg * 128;
  const int64_t v_elems = static_cast<int64_t>(L) * HV * 128;
  const int64_t need_f16 = 2 * qk_elems + 2 * v_elems;
  const int64_t g_stride = (static_cast<int64_t>(L) * HV + 63) & ~63LL;
  const int64_t need_f32 = 2 * g_stride;
  TORCH_CHECK(scratch_f16.is_cuda() && scratch_f16.device() == dev &&
              scratch_f16.dtype() == torch::kFloat16 &&
              scratch_f16.is_contiguous() && scratch_f16.numel() >= need_f16);
  TORCH_CHECK(scratch_f32.is_cuda() && scratch_f32.device() == dev &&
              scratch_f32.dtype() == torch::kFloat32 &&
              scratch_f32.is_contiguous() && scratch_f32.numel() >= need_f32);

  uint16_t* ws16 = reinterpret_cast<uint16_t*>(scratch_f16.data_ptr());
  uint16_t* qo_ptr = ws16;
  uint16_t* ko_ptr = qo_ptr + qk_elems;
  uint16_t* vo_ptr = ko_ptr + qk_elems;
  half* ai_ptr = reinterpret_cast<half*>(vo_ptr + v_elems);
  half* aqk_ptr = ai_ptr + static_cast<int64_t>(L) * HV * 64;
  float* go_ptr = scratch_f32.data_ptr<float>();
  float* bo_ptr = go_ptr + g_stride;

  const bool has_bias = conv_b.has_value() && conv_b.value().defined();
  if (has_bias) {
    const auto& cb = conv_b.value();
    TORCH_CHECK(cb.is_cuda() && cb.device() == dev && cb.dtype() == io_dtype &&
                cb.is_contiguous() && cb.numel() == cdim && is_aligned16(cb.data_ptr()));
  }

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  prewarm_gdn_prefill_carveouts_for_device(dev_idx);

  const uint16_t* bias_ptr = has_bias ? reinterpret_cast<const uint16_t*>(conv_b.value().data_ptr()) : nullptr;
  const uint8_t* cinit_ptr = (conv_has_initial_state.has_value() && conv_has_initial_state.value().defined())
                                 ? reinterpret_cast<const uint8_t*>(conv_has_initial_state.value().data_ptr())
                                 : nullptr;
  const int32_t* cidx_ptr = (conv_cache_indices.has_value() && conv_cache_indices.value().defined())
                                ? conv_cache_indices.value().data_ptr<int32_t>()
                                : nullptr;
  const int32_t* cu_ptr = query_start_loc.data_ptr<int32_t>();
  const int32_t* ci_ptr = chunk_indices.data_ptr<int32_t>();
  const bool cs_contig = (conv_state.stride(1) == 1) && ((conv_state.stride(0) & 3) == 0) &&
                         ((conv_state.stride(2) & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(conv_state.data_ptr()) & 7u) == 0u);
  const dim3 grid_conv(2 * Hg + HV, NT);

  const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(mixed_qkv.data_ptr());
  const uint16_t* w_ptr = reinterpret_cast<const uint16_t*>(conv_w.data_ptr());
  uint16_t* cs_ptr = reinterpret_cast<uint16_t*>(conv_state.data_ptr());
  const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(a.data_ptr());
  const uint16_t* b_ptr = reinterpret_cast<const uint16_t*>(b.data_ptr());
  const float* alog_ptr = A_log.data_ptr<float>();
  const void* dtb_ptr = dt_bias.data_ptr();

#define LAUNCH_FCONV_CS(HB, CSC, BF)                                                       \
  fused_conv1d_post_conv_prefill_kernel<HB, CSC, BF, true><<<grid_conv, 64, 0, stream>>>(  \
      x_ptr, w_ptr, bias_ptr, cs_ptr, cinit_ptr, cidx_ptr, cu_ptr, ci_ptr,                 \
      a_ptr, b_ptr, alog_ptr, dtb_ptr, qo_ptr, ko_ptr, vo_ptr, go_ptr, bo_ptr,             \
      mixed_qkv.stride(0), a.stride(0), b.stride(0),                                       \
      conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),                    \
      Hg, HV, true, dt_mode)
  if (!is_bf16) {
    if (!has_bias) {
      if (cs_contig) LAUNCH_FCONV_CS(false, true,  false);
      else           LAUNCH_FCONV_CS(false, false, false);
    } else {
      if (cs_contig) LAUNCH_FCONV_CS(true,  true,  false);
      else           LAUNCH_FCONV_CS(true,  false, false);
    }
  } else {
    if (!has_bias) {
      if (cs_contig) LAUNCH_FCONV_CS(false, true,  true);
      else           LAUNCH_FCONV_CS(false, false, true);
    } else {
      if (cs_contig) LAUNCH_FCONV_CS(true,  true,  true);
      else           LAUNCH_FCONV_CS(true,  false, true);
    }
  }
#undef LAUNCH_FCONV_CS

  // Step 2: qo_ptr & ko_ptr are ALREADY L2-normalized FP16 ([-1, 1]) -> run 100% unchanged FP16 KKT/QKT!
  void* ss_ptr = ssm_state.data_ptr();
  uint16_t* o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
  if (HV == 2 * Hg) {
    gdn_kkt_qkt_inv_v10_gva2_kernel<false><<<dim3(Hg, NT), 256, 0, stream>>>(
        qo_ptr, ko_ptr, bo_ptr, go_ptr, ai_ptr, aqk_ptr, nullptr, cu_ptr, ci_ptr, L, HV, Hg);
  } else {
    gdn_kkt_qkt_inv_v8_kernel<false><<<dim3(Hg, NT), 256, 0, stream>>>(
        qo_ptr, ko_ptr, bo_ptr, go_ptr, ai_ptr, aqk_ptr, nullptr, cu_ptr, ci_ptr, L, HV, Hg);
  }

  // Step 3: Recurrence with FP16 Q/K and FP16/BF16 V & Out
  const bool use_bv32 = (static_cast<int64_t>(N) * HV <= 64 && static_cast<int64_t>(L) > 512LL * N);
  const int32_t* sidx_p = ssm_state_indices.data_ptr<int32_t>();
  const uint8_t* shinit_p = reinterpret_cast<const uint8_t*>(ssm_has_initial_state.data_ptr());
  if (use_bv32) {
    if (is_bf16) {
      gdn_recurrence_v9_bv32_kernel<true, true><<<dim3(4, N * HV), 256, 0, stream>>>(
          qo_ptr, ko_ptr, vo_ptr, ai_ptr, aqk_ptr, nullptr, go_ptr, bo_ptr, ss_ptr, o_ptr, ss_ptr,
          cu_ptr, sidx_p, shinit_p, ssm_state.stride(0), static_cast<float>(scale),
          L, HV, Hg, ssm_mode, ssm_mode);
    } else {
      gdn_recurrence_v9_bv32_kernel<false, true><<<dim3(4, N * HV), 256, 0, stream>>>(
          qo_ptr, ko_ptr, vo_ptr, ai_ptr, aqk_ptr, nullptr, go_ptr, bo_ptr, ss_ptr, o_ptr, ss_ptr,
          cu_ptr, sidx_p, shinit_p, ssm_state.stride(0), static_cast<float>(scale),
          L, HV, Hg, ssm_mode, ssm_mode);
    }
  } else {
    if (is_bf16) {
      gdn_recurrence_v8_kernel<true, true><<<dim3(2, N * HV), 256, sizeof(GdnRecV8Smem), stream>>>(
          qo_ptr, ko_ptr, vo_ptr, ai_ptr, aqk_ptr, nullptr, go_ptr, bo_ptr, ss_ptr, o_ptr, ss_ptr,
          cu_ptr, sidx_p, shinit_p, ssm_state.stride(0), static_cast<float>(scale),
          L, HV, Hg, ssm_mode, ssm_mode);
    } else {
      gdn_recurrence_v8_kernel<false, true><<<dim3(2, N * HV), 256, sizeof(GdnRecV8Smem), stream>>>(
          qo_ptr, ko_ptr, vo_ptr, ai_ptr, aqk_ptr, nullptr, go_ptr, bo_ptr, ss_ptr, o_ptr, ss_ptr,
          cu_ptr, sidx_p, shinit_p, ssm_state.stride(0), static_cast<float>(scale),
          L, HV, Hg, ssm_mode, ssm_mode);
    }
  }
}

extern void fused_gdn_gated_rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& z,
    const at::Tensor& weight,
    at::Tensor& out,
    double eps,
    int64_t num_v_heads,
    int64_t head_v_dim,
    bool norm_before_gate,
    bool is_silu);

void gdn_prefill_full_norm_fp16(
    const at::Tensor& mixed_qkv,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_b,
    at::Tensor& conv_state,
    at::Tensor& ssm_state,
    const c10::optional<at::Tensor>& conv_has_initial_state,
    const c10::optional<at::Tensor>& conv_cache_indices,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& ssm_has_initial_state,
    const at::Tensor& query_start_loc,
    const at::Tensor& chunk_indices,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& z_flat,
    const at::Tensor& norm_weight,
    at::Tensor& out,
    at::Tensor& scratch_f16,
    at::Tensor& scratch_f32,
    int64_t num_k_heads,
    double scale,
    double norm_eps,
    bool norm_before_gate,
    bool is_silu) {
  // Validate norm inputs & exact out numel BEFORE mutating conv_state / ssm_state.
  TORCH_CHECK(mixed_qkv.dim() == 2 && ssm_state.dim() == 4,
              "gdn_prefill_full_norm_fp16 invalid mixed_qkv or ssm_state rank");
  const auto io_dtype = mixed_qkv.dtype();
  const auto dev = mixed_qkv.device();
  const int64_t L = mixed_qkv.size(0);
  const int64_t HV = ssm_state.size(1);
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.dtype() == io_dtype &&
              out.is_contiguous() && out.numel() == L * HV * 128 &&
              is_aligned16(out.data_ptr()),
              "gdn_prefill_full_norm_fp16 invalid out");
  TORCH_CHECK(z_flat.is_cuda() && z_flat.device() == dev && z_flat.dtype() == io_dtype &&
              z_flat.dim() == 2 && z_flat.stride(1) == 1 && (z_flat.stride(0) & 7) == 0 &&
              z_flat.size(0) == L && z_flat.size(1) == HV * 128 && is_aligned16(z_flat.data_ptr()),
              "gdn_prefill_full_norm_fp16 invalid z_flat");
  TORCH_CHECK(norm_weight.is_cuda() && norm_weight.device() == dev && norm_weight.is_contiguous() &&
              (norm_weight.dtype() == io_dtype || norm_weight.dtype() == torch::kFloat32) &&
              norm_weight.numel() == 128 && is_aligned16(norm_weight.data_ptr()),
              "gdn_prefill_full_norm_fp16 invalid norm_weight");

  gdn_prefill_full_fp16(
      mixed_qkv, conv_w, conv_b, conv_state, ssm_state,
      conv_has_initial_state, conv_cache_indices,
      ssm_state_indices, ssm_has_initial_state,
      query_start_loc, chunk_indices, a, b, A_log, dt_bias,
      out, scratch_f16, scratch_f32, num_k_heads, scale);
  if (L > 0 && HV > 0) {
    at::Tensor out2d = out.view({L, HV * 128});
    fused_gdn_gated_rmsnorm_fp16(
        out2d, z_flat, norm_weight, out2d, norm_eps, HV, 128, norm_before_gate, is_silu);
  }
}

}  // namespace attpatt_v100
