// SPDX-License-Identifier: Apache-2.0
#pragma once

// Shared V100 (sm_70) native BF16 attention fast direct-cast + guarded cold per-tile int16 scaling.
// Strictly zero PyTorch/ATen/Python headers; builds directly on volta_bf16/core/format.cuh
// (single numerical source of truth for exact signed int16 exponents and IEEE ldexp).

#include "format.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace attpatt_v100 {

// Pure-numeric BF16 helpers imported directly from volta-bf16 core
// (single numerical source of truth — zero duplicated math in vllm-v100).
using volta_bf16::core::bf16_combine_max_nf;
using volta_bf16::core::bf16_ldexp_3step;
using volta_bf16::core::bf16_packed_to_row_exp;
using volta_bf16::core::bf16_pow2_f32;
using volta_bf16::core::bf16_prepare_cold_scale;
using volta_bf16::core::bf16_u4_scale_single_mul;
using volta_bf16::core::bf16_u4_scan_max_and_nf;
using volta_bf16::core::f32x2_to_bf16x2_rn;
using volta_bf16::core::fast_ldexp_bf16;
using volta_bf16::core::kBf16ZeroRowExp;

// Scaled Q/K/V cold-tile amax lands in [2^14, 2^15) = [16384, 32768) (< 65504 FP16 max).
constexpr int kBf16AttnTargetExp = volta_bf16::core::kDefaultTargetExp;
// Scaled softmax*2^ev weight W_hat lands strictly < 2^15 = 32768 (< 65504),
// preventing 23-bit FP32-to-FP16 rounding from overflowing 65536 -> +Inf.
constexpr int kBf16WeightTargetExp = 14;

template <bool IS_BF16>
using Bf16AttnElemT = typename std::conditional<IS_BF16, __nv_bfloat16, half>::type;

__device__ __forceinline__ float bf16_exp2f_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Per-thread bitwise range accumulator for hot/cold classification.
// Hot range: Q/K |x| < 512.0 (0x4400, finite), V |x| < 16384.0 (0x4680, finite), and non-zero
// rows/tiles have max |x| >= 2^-14 (0x3880). Every BF16 value in [2^-14, 16384.0) converts to FP16
// via __floats2half2_rn with 0 ULP error; |Q|, |K| < 512.0 keeps real LLM massive-activation layers
// (e.g. Qwen3-4B L0 kmax~314) on the hot path while routing mag>=1e3 dot-product stress tests cold.
constexpr uint32_t kBf16QKHiAdd = 0x3C003C00u;  // 0x4400 (512.0) + 0x3C00 = 0x8000; max 0xBBFF (0 carry)
constexpr uint32_t kBf16VHiAdd  = 0x39803980u;  // 0x4680 (16384.0) + 0x3980 = 0x8000; max 0xB97F (0 carry)

struct Bf16RangeFlags {
  uint32_t hi = 0u;    // bit 15/31 set iff any lane >= threshold (512 Q/K, 16384 V), +-Inf, or NaN
  uint32_t norm = 0u;  // bit 15/31 set iff any lane |x| >= 2^-14 (0x3880)
  uint32_t nz = 0u;    // non-zero iff any lane |x| != 0
};

// Exact IEEE BF16x2 -> FP16x2 direct cast + fused 3-flag range tracking.
template <uint32_t HI_ADD = kBf16QKHiAdd>
__device__ __forceinline__ uint32_t bf16x2_to_h2_track(
    uint32_t w, Bf16RangeFlags& f) {
  const uint32_t m = w & 0x7FFF7FFFu;
  f.nz   |= m;
  f.hi   |= (m + HI_ADD);
  f.norm |= (m + 0x47804780u);  // 0x3880 + 0x4780 = 0x8000; max 0x7FFF + 0x4780 = 0xC77F (0 carry)
  half2 h = __floats2half2_rn(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
  return *reinterpret_cast<uint32_t*>(&h);
}

template <uint32_t HI_ADD = kBf16QKHiAdd>
__device__ __forceinline__ uint4 bf16_u4_to_h8_track(
    const uint4& raw, Bf16RangeFlags& f) {
  return make_uint4(
      bf16x2_to_h2_track<HI_ADD>(raw.x, f), bf16x2_to_h2_track<HI_ADD>(raw.y, f),
      bf16x2_to_h2_track<HI_ADD>(raw.z, f), bf16x2_to_h2_track<HI_ADD>(raw.w, f));
}

// Force 128-bit coalesced global store so ptxas never splits uint4 into 4x STG.E.32.
__device__ __forceinline__ void bf16_stg_u4(uint4* ptr, const uint4& v) {
  asm volatile(
      "st.global.v4.u32 [%0], {%1, %2, %3, %4};"
      :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
      : "memory");
}

// Ultra-low-overhead BF16x2 -> FP16x2 cast with 2-op monotonic high/Inf/NaN tracking.
// In IEEE FP16, |h| >= 512.0, +-Inf, or NaN <=> bits 14 and 13 are both 1 <=> ((h & (h << 1)) & 0x40004000u) != 0.
__device__ __forceinline__ uint32_t bf16x2_to_h2_fast_hi(
    uint32_t w, uint32_t& f_hi) {
  half2 hh = __floats2half2_rn(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
  const uint32_t h = *reinterpret_cast<uint32_t*>(&hh);
  f_hi |= (h & (h << 1));
  return h;
}

__device__ __forceinline__ uint4 bf16_u4_to_h8_fast_hi(
    const uint4& raw, uint32_t& f_hi) {
  return make_uint4(
      bf16x2_to_h2_fast_hi(raw.x, f_hi), bf16x2_to_h2_fast_hi(raw.y, f_hi),
      bf16x2_to_h2_fast_hi(raw.z, f_hi), bf16x2_to_h2_fast_hi(raw.w, f_hi));
}

__device__ __forceinline__ uint4 bf16_u4_to_h8_fast_hinz(
    const uint4& raw, uint32_t& f_hi, uint32_t& f_nz) {
  f_nz |= (raw.x | raw.y) | (raw.z | raw.w);
  return bf16_u4_to_h8_fast_hi(raw, f_hi);
}

// Combined K+V per-row cold check for 16-thread half-warp (D=128).
// All 32 lanes execute every ballot unconditionally (zero divergence/short-circuit risk).
__device__ __forceinline__ bool bf16_kv_row_cold_16t(
    const Bf16RangeFlags& fk, const Bf16RangeFlags& fv, int lane) {
  const uint32_t hi_b  = __ballot_sync(0xffffffffu, ((fk.hi | fv.hi) & 0x80008000u) != 0u);
  const uint32_t kn_b  = __ballot_sync(0xffffffffu, (fk.norm & 0x80008000u) != 0u);
  const uint32_t kz_b  = __ballot_sync(0xffffffffu, fk.nz != 0u);
  const uint32_t vn_b  = __ballot_sync(0xffffffffu, (fv.norm & 0x80008000u) != 0u);
  const uint32_t vz_b  = __ballot_sync(0xffffffffu, fv.nz != 0u);
  const uint32_t hm = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
  return ((hi_b & hm) != 0u) ||
         ((kz_b & hm) != 0u && (kn_b & hm) == 0u) ||
         ((vz_b & hm) != 0u && (vn_b & hm) == 0u);
}

// Combined K+V per-row cold check for 32-thread warp (D=256/512).
// All 32 lanes execute unconditionally.
__device__ __forceinline__ bool bf16_kv_row_cold_32t(
    const Bf16RangeFlags& fk, const Bf16RangeFlags& fv) {
  const int any_hi = __any_sync(0xffffffffu, ((fk.hi | fv.hi) & 0x80008000u) != 0u);
  const int kn     = __any_sync(0xffffffffu, (fk.norm & 0x80008000u) != 0u);
  const int kz     = __any_sync(0xffffffffu, fk.nz != 0u);
  const int vn     = __any_sync(0xffffffffu, (fv.norm & 0x80008000u) != 0u);
  const int vz     = __any_sync(0xffffffffu, fv.nz != 0u);
  return (any_hi != 0) || (kz != 0 && kn == 0) || (vz != 0 && vn == 0);
}

// Zero-SMEM CTA tile cold classification fused into prologue barrier.
// Returns CTA-uniform true iff any element is >= 1024/Inf/NaN OR tile is non-zero with max < 2^-14.
// All-zero tiles return false (0.0 is bit-exact in FP16).
template <int NWARPS>
__device__ __forceinline__ bool bf16_sync_tile_cold(const Bf16RangeFlags& f, int lane) {
  static_assert(NWARPS == 4 || NWARPS == 8, "Only 4-warp (128t) and 8-warp (256t) CTAs supported");
  if constexpr (NWARPS == 4) {
    const int w_hi   = __any_sync(0xffffffffu, (f.hi   & 0x80008000u) != 0u);
    const int w_norm = __any_sync(0xffffffffu, (f.norm & 0x80008000u) != 0u);
    const int w_nz   = __any_sync(0xffffffffu, f.nz != 0u);
    // Exact 4-warp partition: hi=25, norm=5, nz_only=1, zero=0.
    // Max without hi is 4*5=20 < 25; max all-tiny is 4*1=4 < 5; zero is 0.
    const int vote = w_hi   ? (lane < 25)
                   : w_norm ? (lane < 5)
                            : (w_nz & (lane == 0));
    const int cnt = __syncthreads_count(vote);
    return (cnt != 0) && (cnt >= 25 || cnt <= 4);
  } else {
    const int any_hi   = __syncthreads_or((f.hi   & 0x80008000u) != 0u);
    const int any_norm = __syncthreads_or((f.norm & 0x80008000u) != 0u);
    const int any_nz   = __syncthreads_or(f.nz != 0u);
    return (any_hi != 0) || (any_nz != 0 && any_norm == 0);
  }
}

__device__ __forceinline__ float bf16_safe_inv_l(float l) {
  if (l != l) return l;  // Preserve NaN.
  return (l > 0.0f) ? (1.0f / l) : 0.0f;
}

// Compact hot-path BF16 epilogue row write (e_o == 0, zero power-of-2 scaling overhead).
template <int D_TILES, bool IS_R1>
__device__ __forceinline__ void bf16_store_o_row_hot(
    __nv_bfloat16* o_row,
    const float (&o_acc_m)[D_TILES][8],
    float l,
    int c_base) {
  const float inv_l = bf16_safe_inv_l(l);
  constexpr int i0 = IS_R1 ? 2 : 0;
  constexpr int i1 = IS_R1 ? 3 : 1;
  constexpr int i4 = IS_R1 ? 6 : 4;
  constexpr int i5 = IS_R1 ? 7 : 5;
#pragma unroll
  for (int d = 0; d < D_TILES; ++d) {
    const int cc = d * 16 + c_base;
    *reinterpret_cast<uint32_t*>(o_row + cc) =
        f32x2_to_bf16x2_rn(o_acc_m[d][i0] * inv_l, o_acc_m[d][i1] * inv_l);
    *reinterpret_cast<uint32_t*>(o_row + cc + 4) =
        f32x2_to_bf16x2_rn(o_acc_m[d][i4] * inv_l, o_acc_m[d][i5] * inv_l);
  }
}

// ---------------- Cold-Path Exact Per-Tile int16 Scaling Helpers ----------------

// Cold-path CTA-wide finite amax + non-finite scan using 16/32 B of scratch inside the dead
// target SMEM tile (ZERO extra SMEM bytes). Caller enters uniformly after a barrier;
// returns CTA-uniform int16 exponent after synchronizing so caller may immediately overwrite scratch.
template <int NWARPS>
__device__ __forceinline__ int bf16_cold_tile_exp(
    uint32_t local_packed, uint32_t* scratch_u32, int warp, int lane) {
  uint32_t p = local_packed;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, o));
  }
  if (lane == 0) {
    scratch_u32[warp] = p;
  }
  __syncthreads();
  uint32_t all_p = scratch_u32[0];
#pragma unroll
  for (int w = 1; w < NWARPS; ++w) {
    all_p = bf16_combine_max_nf(all_p, scratch_u32[w]);
  }
  __syncthreads();
  return static_cast<int>(bf16_packed_to_row_exp(all_p, kBf16AttnTargetExp));
}

// Precomputed 3-step exact power-of-2 scaling factors (handles |e| <= 378 branchlessly).
struct Bf16RowEpilogue {
  float inv_l;
  float s1;
  float s2;
  float s3;
};

__device__ __forceinline__ Bf16RowEpilogue bf16_make_row_epilogue(float inv_l, int eo) {
  Bf16RowEpilogue ep;
  ep.inv_l = inv_l;
  if (eo <= volta_bf16::core::kNegInfExp) {
    ep.s1 = 0.0f;
    ep.s2 = 1.0f;
    ep.s3 = 1.0f;
    return ep;
  }
  const int e = max(-378, min(378, eo));
  const int e1 = max(-126, min(126, e >> 1));
  const int r1 = e - e1;
  const int e2 = r1 >> 1;
  const int e3 = r1 - e2;
  ep.s1 = bf16_pow2_f32(e1);
  ep.s2 = bf16_pow2_f32(e2);
  ep.s3 = bf16_pow2_f32(e3);
  return ep;
}

// Cold-path QK score rescaling by CTA-uniform 2^(e_q + e_k).
template <int N_TILES>
__device__ __forceinline__ void bf16_rescale_s_tile_exp(
    float (&s_acc_m)[N_TILES][8], int e_qk) {
  if (e_qk == 0) return;
  const Bf16RowEpilogue sc = bf16_make_row_epilogue(1.0f, e_qk);
#pragma unroll
  for (int j = 0; j < N_TILES; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      s_acc_m[j][e] = ((s_acc_m[j][e] * sc.s1) * sc.s2) * sc.s3;
    }
}

// Core running e_o state machine (cold path only).
__device__ __forceinline__ float bf16_eo_step(
    int& e_o, float m_diff_log2, int w_max_exp, int min_ew = volta_bf16::core::kNegInfExp) {
  constexpr int kNegInf = volta_bf16::core::kNegInfExp;
  if (w_max_exp == kNegInf) {
    if (e_o > kNegInf) {
      if (m_diff_log2 == 0.0f) return 1.0f;
      if (m_diff_log2 <= -126.0f && m_diff_log2 > -400.0f) {
        const int dm = static_cast<int>(ceilf(m_diff_log2));
        e_o += dm;
        return bf16_exp2f_ftz(m_diff_log2 - static_cast<float>(dm));
      }
      return (m_diff_log2 > -INFINITY) ? bf16_exp2f_ftz(m_diff_log2) : 0.0f;
    }
    return 1.0f;
  }
  const int e_w = max(min_ew, w_max_exp - kBf16WeightTargetExp);
  if (e_o == kNegInf) {
    e_o = e_w;
    return 0.0f;
  }
  const float delta_o = m_diff_log2 + static_cast<float>(e_o - e_w);
  if (delta_o <= 0.0f) {
    e_o = e_w;
    return (delta_o <= -126.0f) ? 0.0f : bf16_exp2f_ftz(delta_o);
  }
  if (m_diff_log2 == 0.0f) {
    return 1.0f;
  }
  if (m_diff_log2 <= -126.0f && m_diff_log2 > -400.0f) {
    const int dm = static_cast<int>(ceilf(m_diff_log2));
    e_o += dm;
    return bf16_exp2f_ftz(m_diff_log2 - static_cast<float>(dm));
  }
  return (m_diff_log2 > -INFINITY) ? bf16_exp2f_ftz(m_diff_log2) : 0.0f;
}

// Per-tile-V cold running e_o update: mathematically guaranteed ev_tile - e_o <= 126.
__device__ __forceinline__ float bf16_tile_v_eo_update(
    int& e_o,
    float m_diff_log2,
    float lmax_diff_log2,
    int16_t ev_tile,
    float& w_scale) {
  constexpr int kNegInf = volta_bf16::core::kNegInfExp;
  const int ev_i = static_cast<int>(ev_tile);
  const int w_max_exp = (lmax_diff_log2 > -126.0f)
                            ? (static_cast<int>(floorf(lmax_diff_log2)) + 1 + ev_i)
                            : kNegInf;
  const float a_o = bf16_eo_step(e_o, m_diff_log2, w_max_exp, ev_i - 126);
  if (w_max_exp == kNegInf) {
    w_scale = 0.0f;
    return a_o;
  }
  const int d = ev_i - e_o;
  w_scale = (d >= -25) ? bf16_pow2_f32(d) : 0.0f;
  return a_o;
}

// In-place bit-reuse P-pack matching HMMA.884 m8n8k4.row.row A-operand layout.
__device__ __forceinline__ void bf16_pack_p_inreg_inplace(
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

// Cold-path per-tile-V running-e_o rescale + P-pack.
template <int N_TILES, int D_TILES>
__device__ __forceinline__ void bf16_cold_pv_rescale_and_pack_p(
    float (&s_acc_m)[N_TILES][8],
    float (&o_acc_m)[D_TILES][8],
    int lane,
    int e_v,
    float lmax0,
    float lmax1,
    float m0,
    float m1,
    float scale_log2,
    bool has_softcap,
    float m_diff0,
    float m_diff1,
    int& eo0,
    int& eo1,
    bool skip_o_rescale) {
  constexpr int kNegInf = volta_bf16::core::kNegInfExp;
  float ao0 = 1.0f, ao1 = 1.0f, ws0 = 0.0f, ws1 = 0.0f;
  if (e_v == kBf16ZeroRowExp) {
    ao0 = bf16_eo_step(eo0, m_diff0, kNegInf);
    ao1 = bf16_eo_step(eo1, m_diff1, kNegInf);
  } else {
    const float ld0 = (lmax0 > -INFINITY && m0 > -INFINITY)
                          ? (has_softcap ? (lmax0 - m0) : ((lmax0 - m0) * scale_log2))
                          : -INFINITY;
    const float ld1 = (lmax1 > -INFINITY && m1 > -INFINITY)
                          ? (has_softcap ? (lmax1 - m1) : ((lmax1 - m1) * scale_log2))
                          : -INFINITY;
    ao0 = bf16_tile_v_eo_update(eo0, m_diff0, ld0, static_cast<int16_t>(e_v), ws0);
    ao1 = bf16_tile_v_eo_update(eo1, m_diff1, ld1, static_cast<int16_t>(e_v), ws1);
  }
  if (!skip_o_rescale && __any_sync(0xffffffffu, ao0 != 1.0f || ao1 != 1.0f)) {
#pragma unroll
    for (int d = 0; d < D_TILES; ++d) {
      o_acc_m[d][0] *= ao0; o_acc_m[d][1] *= ao0;
      o_acc_m[d][4] *= ao0; o_acc_m[d][5] *= ao0;
      o_acc_m[d][2] *= ao1; o_acc_m[d][3] *= ao1;
      o_acc_m[d][6] *= ao1; o_acc_m[d][7] *= ao1;
    }
  }
#pragma unroll
  for (int j = 0; j < N_TILES; ++j) {
    s_acc_m[j][0] *= ws0; s_acc_m[j][1] *= ws0;
    s_acc_m[j][4] *= ws0; s_acc_m[j][5] *= ws0;
    s_acc_m[j][2] *= ws1; s_acc_m[j][3] *= ws1;
    s_acc_m[j][6] *= ws1; s_acc_m[j][7] *= ws1;
    bf16_pack_p_inreg_inplace(s_acc_m[j], s_acc_m[j], lane);
  }
}

__device__ __forceinline__ uint32_t bf16_apply_epilogue_pair_u32(
    float o0, float o1, const Bf16RowEpilogue& ep) {
  const float v0 = (((o0 * ep.inv_l) * ep.s1) * ep.s2) * ep.s3;
  const float v1 = (((o1 * ep.inv_l) * ep.s1) * ep.s2) * ep.s3;
  return f32x2_to_bf16x2_rn(v0, v1);
}

// Cold-path BF16 epilogue row write (applies 3-step exact power-of-2 scaling 2^eo).
template <int D_TILES, bool IS_R1>
__device__ __forceinline__ void bf16_store_o_row_cold(
    __nv_bfloat16* o_row,
    const float (&o_acc_m)[D_TILES][8],
    float l,
    int eo,
    int c_base) {
  const Bf16RowEpilogue ep = bf16_make_row_epilogue(bf16_safe_inv_l(l), eo);
  constexpr int i0 = IS_R1 ? 2 : 0;
  constexpr int i1 = IS_R1 ? 3 : 1;
  constexpr int i4 = IS_R1 ? 6 : 4;
  constexpr int i5 = IS_R1 ? 7 : 5;
#pragma unroll
  for (int d = 0; d < D_TILES; ++d) {
    const int cc = d * 16 + c_base;
    *reinterpret_cast<uint32_t*>(o_row + cc) =
        bf16_apply_epilogue_pair_u32(o_acc_m[d][i0], o_acc_m[d][i1], ep);
    *reinterpret_cast<uint32_t*>(o_row + cc + 4) =
        bf16_apply_epilogue_pair_u32(o_acc_m[d][i4], o_acc_m[d][i5], ep);
  }
}

}  // namespace attpatt_v100
