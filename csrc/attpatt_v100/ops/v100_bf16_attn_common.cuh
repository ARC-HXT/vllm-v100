// SPDX-License-Identifier: Apache-2.0
#pragma once

// Shared V100 (sm_70) native BF16 attention fast direct-cast + guarded cold per-row int16 scaling.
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
using volta_bf16::core::kBf16ZeroRowExp;

// Scaled Q/K/V cold-row amax lands in [2^14, 2^15) = [16384, 32768) (< 65504 FP16 max).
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

// In-place bit-reuse P-pack matching HMMA.884 m8n8k4.row.row A-operand layout.
// Shared across FP16 & BF16 sw_prefill, bidir, and cold kernels (ZERO extra P registers).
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

// Per-thread bitwise range accumulator for hot/cold per-row classification.
// Hot range: Q/K |x| < 512.0 (0x4400, finite), V |x| < 16384.0 (0x4680, finite), every non-zero
// row has max |x| >= 2^-14 (0x3880), and rows do not exhibit systematic FP16 flush-to-zero
// underflow (0 < |x| < 2^-24 = 0x3380). Every BF16 value in [2^-14, 16384.0) converts to FP16
// via __floats2half2_rn with 0 ULP error; |Q|, |K| < 512.0 keeps real LLM massive-activation layers
// (e.g. Qwen3-4B L0 kmax~314, Dream-7B kmax~328) on the hot path while routing >= 512 cold.
constexpr uint32_t kBf16QKHiAdd   = 0x3C003C00u;  // 0x4400 (512.0) + 0x3C00 = 0x8000; max 0xBBFF (0 carry)
constexpr uint32_t kBf16VHiAdd    = 0x39803980u;  // 0x4680 (16384.0) + 0x3980 = 0x8000; max 0xB97F (0 carry)
constexpr uint32_t kBf16NormAdd   = 0x47804780u;  // 0x3880 (2^-14) + 0x4780 = 0x8000; max 0xC77F (0 carry)
constexpr uint32_t kBf16Tiny24Add = 0x4C804C80u;  // 0x3380 (2^-24) + 0x4C80 = 0x8000; max 0xCC7F (0 carry)

struct Bf16RangeFlags {
  uint32_t hi   = 0u;  // bit 15/31 set iff any lane >= threshold (512 Q/K, 16384 V), +-Inf, or NaN
  uint32_t norm = 0u;  // bit 15/31 set iff any lane |x| >= 2^-14 (0x3880)
  uint32_t nz   = 0u;  // non-zero iff any lane |x| != 0
  uint32_t tiny = 0u;  // bit 15/31 set iff any lane 0 < |x| < 2^-24 (0x3380, FP16 flush-to-zero)
};

// Exact IEEE BF16x2 -> FP16x2 direct cast + fused 4-flag SWAR range tracking (0 cross-lane carry).
template <uint32_t HI_ADD = kBf16QKHiAdd>
__device__ __forceinline__ uint32_t bf16x2_to_h2_track(
    uint32_t w, Bf16RangeFlags& f) {
  const uint32_t m = w & 0x7FFF7FFFu;
  f.nz   |= m;
  f.hi   |= (m + HI_ADD);
  f.norm |= (m + kBf16NormAdd);
  f.tiny |= (m + 0x7FFF7FFFu) & ~(m + kBf16Tiny24Add);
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

// Ultra-low-overhead inline BF16x2 -> FP16x2 converter for zero-branch k0 loops (bidir 8w):
//   - f_hi:  bit 14/30 set iff |h| >= 512.0, +-Inf, or NaN (2 ops/word).
//   - f_sub: set iff any non-zero 8-element uint4 chunk has all 8 elements < 2^-14
//            (catches Blindspot A/B tiny K/V rows & Blindspot C multi-channel mixed V/K
//            with zero branches, zero ballots, and zero extra live registers across k0).
__device__ __forceinline__ uint32_t bf16x2_to_h2_fast_hi_sub(
    uint32_t w, uint32_t& f_hi, uint32_t& u_norm, uint32_t& u_nz) {
  u_nz |= w;
  half2 hh = __floats2half2_rn(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
  const uint32_t h = *reinterpret_cast<uint32_t*>(&hh);
  f_hi |= (h & (h << 1));
  u_norm |= h;
  return h;
}

__device__ __forceinline__ uint4 bf16_u4_to_h8_fast_hi_sub(
    const uint4& raw, uint32_t& f_hi, uint32_t& f_sub) {
  uint32_t u_norm = 0u, u_nz = 0u;
  uint4 out = make_uint4(
      bf16x2_to_h2_fast_hi_sub(raw.x, f_hi, u_norm, u_nz),
      bf16x2_to_h2_fast_hi_sub(raw.y, f_hi, u_norm, u_nz),
      bf16x2_to_h2_fast_hi_sub(raw.z, f_hi, u_norm, u_nz),
      bf16x2_to_h2_fast_hi_sub(raw.w, f_hi, u_norm, u_nz));
  f_sub |= static_cast<uint32_t>(((u_nz & 0x7FFF7FFFu) != 0u) && ((u_norm & 0x7C007C00u) == 0u));
  return out;
}

// Force 128-bit coalesced global store so ptxas never splits uint4 into 4x STG.E.32.
__device__ __forceinline__ void bf16_stg_u4(uint4* ptr, const uint4& v) {
  asm volatile(
      "st.global.v4.u32 [%0], {%1, %2, %3, %4};"
      :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
      : "memory");
}

// 128-bit cache-streaming global load (evict-first in L2) for one-shot BF16 KV prepare
// so source BF16 reads do not evict freshly written FP16 KV outputs from V100's 6 MiB L2.
__device__ __forceinline__ uint4 bf16_ldg_cs_u4(const uint4* ptr) {
  uint4 v;
  asm volatile(
      "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

// Per-row cold predicate: triggers cold iff
//   (1) any lane >= hi bound (512 Q/K, 16384 V) / +-Inf / NaN, OR
//   (2) non-zero row with max |x| < 2^-14, OR
//   (3) intra-row mixed underflow: >= 4 threads in the row hit (0, 2^-24), OR
//       sparse mixed row (>= 1 thread hits (0, 2^-24) with <= 2 normal threads), OR
//       strict_tiny (e.g. Q/K under custom |scale| > 16.0) with >= 1 tiny thread.
// Empirically verified 0.0% cold-trigger rate across all 114 layers of Qwen3-4B,
// gemma-4-E4B-it, Qwen3.5-9B, and Dream-7B (where Gaussian zero-crossings hit <= 2
// threads/row with all 16/32 threads normal), while catching 100% of mixed-magnitude rows.
__device__ __forceinline__ bool bf16_row_cold_eval(
    uint32_t any_hi, uint32_t any_nz, int n_norm, int n_tiny, bool strict_tiny) {
  return (any_hi != 0u) ||
         (any_nz != 0u && n_norm == 0) ||
         (n_tiny >= 4) ||
         (n_tiny >= 1 && (n_norm <= 2 || strict_tiny));
}

__device__ __forceinline__ bool bf16_flags_suspect(const Bf16RangeFlags& f) {
  return (((f.hi | f.tiny) & 0x80008000u) != 0u) || ((f.norm & 0x80008000u) == 0u);
}

// Per-row cold check for 16-thread half-warp (D=128). All 32 lanes execute unconditionally.
__device__ __forceinline__ bool bf16_row_cold_16t(
    const Bf16RangeFlags& f, int lane, bool strict_tiny = false) {
  if (!__any_sync(0xffffffffu, bf16_flags_suspect(f))) return false;
  const uint32_t hm = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
  const uint32_t hi_b   = __ballot_sync(0xffffffffu, (f.hi   & 0x80008000u) != 0u) & hm;
  const uint32_t norm_b = __ballot_sync(0xffffffffu, (f.norm & 0x80008000u) != 0u) & hm;
  const uint32_t nz_b   = __ballot_sync(0xffffffffu, f.nz != 0u) & hm;
  const uint32_t tiny_b = __ballot_sync(0xffffffffu, (f.tiny & 0x80008000u) != 0u) & hm;
  return bf16_row_cold_eval(hi_b, nz_b, __popc(norm_b), __popc(tiny_b), strict_tiny);
}

// Per-row cold check for 32-thread warp (D=256, and D=512 kv_prepare). Unconditional.
__device__ __forceinline__ bool bf16_row_cold_32t(
    const Bf16RangeFlags& f, bool strict_tiny = false) {
  if (!__any_sync(0xffffffffu, bf16_flags_suspect(f))) return false;
  const uint32_t hi_b   = __ballot_sync(0xffffffffu, (f.hi   & 0x80008000u) != 0u);
  const uint32_t norm_b = __ballot_sync(0xffffffffu, (f.norm & 0x80008000u) != 0u);
  const uint32_t nz_b   = __ballot_sync(0xffffffffu, f.nz != 0u);
  const uint32_t tiny_b = __ballot_sync(0xffffffffu, (f.tiny & 0x80008000u) != 0u);
  return bf16_row_cold_eval(hi_b, nz_b, __popc(norm_b), __popc(tiny_b), strict_tiny);
}

// Pack 32-thread half-row flags for 64-thread (2-warp) D=512 per-row Q check.
__device__ __forceinline__ uint32_t bf16_pack_warp_row_stat(const Bf16RangeFlags& f) {
  const uint32_t any_hi = (__ballot_sync(0xffffffffu, (f.hi & 0x80008000u) != 0u) != 0u) ? 1u : 0u;
  const uint32_t any_nz = (__ballot_sync(0xffffffffu, f.nz != 0u) != 0u) ? 1u : 0u;
  const uint32_t n_norm = static_cast<uint32_t>(__popc(
      __ballot_sync(0xffffffffu, (f.norm & 0x80008000u) != 0u)));
  const uint32_t n_tiny = static_cast<uint32_t>(__popc(
      __ballot_sync(0xffffffffu, (f.tiny & 0x80008000u) != 0u)));
  return (any_hi << 16) | (any_nz << 15) | (n_norm << 8) | n_tiny;
}

__device__ __forceinline__ bool bf16_row_cold_64t_from_stats(
    uint32_t p0, uint32_t p1, bool strict_tiny = false) {
  const uint32_t any_hi = ((p0 | p1) >> 16) & 1u;
  const uint32_t any_nz = ((p0 | p1) >> 15) & 1u;
  const int n_norm = static_cast<int>(((p0 >> 8) & 0x3Fu) + ((p1 >> 8) & 0x3Fu));
  const int n_tiny = static_cast<int>((p0 & 0x3Fu) + (p1 & 0x3Fu));
  return bf16_row_cold_eval(any_hi, any_nz, n_norm, n_tiny, strict_tiny);
}

// Combined K+V per-row cold checks (1-vote fast path; non-short-circuiting slow path).
__device__ __forceinline__ bool bf16_kv_row_cold_16t(
    const Bf16RangeFlags& fk, const Bf16RangeFlags& fv, int lane, bool strict_tiny_k = false) {
  if (!__any_sync(0xffffffffu, bf16_flags_suspect(fk) || bf16_flags_suspect(fv))) return false;
  const bool kc = bf16_row_cold_16t(fk, lane, strict_tiny_k);
  const bool vc = bf16_row_cold_16t(fv, lane, false);
  return kc | vc;
}

__device__ __forceinline__ bool bf16_kv_row_cold_32t(
    const Bf16RangeFlags& fk, const Bf16RangeFlags& fv, bool strict_tiny_k = false) {
  if (!__any_sync(0xffffffffu, bf16_flags_suspect(fk) || bf16_flags_suspect(fv))) return false;
  const bool kc = bf16_row_cold_32t(fk, strict_tiny_k);
  const bool vc = bf16_row_cold_32t(fv, false);
  return kc | vc;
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

// ---------------- Cold-Path Exact Per-Row int16 Scaling Helpers ----------------

// Per-row finite amax + non-finite scan reductions (16t half-warp for D=128, 32t warp for D=256/512).
__device__ __forceinline__ uint32_t bf16_cold_scan_row_16t(const uint4& v) {
  uint32_t p = bf16_u4_scan_max_and_nf(v);
  p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 8));
  p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 4));
  p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 2));
  p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 1));
  return p;
}

__device__ __forceinline__ uint32_t bf16_cold_scan_row_32t(const uint4& v) {
  uint32_t p = bf16_cold_scan_row_16t(v);
  return bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 16));
}

__device__ __forceinline__ uint4 bf16_cold_scale_u4(uint4 v, int16_t e) {
  const float inv_s = bf16_prepare_cold_scale(v, e);
  return bf16_u4_scale_single_mul(v, inv_s);
}

// Branchless cold-path exact per-row score rescaling (zero rows & arbitrary int16 exponents).
__device__ __forceinline__ float bf16_rescale_score_cold(
    float acc, int16_t eq, int16_t ek) {
  const bool z = (eq == kBf16ZeroRowExp) || (ek == kBf16ZeroRowExp);
  const float z_out = (acc == 0.0f) ? 0.0f : acc;
  return z ? z_out : bf16_ldexp_3step(acc, static_cast<int>(eq) + static_cast<int>(ek));
}

// Per-row QK score rescaling for cold kernels (zero cross-row interference).
template <int N_TILES>
__device__ __forceinline__ void bf16_rescale_s_tile_cold(
    float (&s_acc_m)[N_TILES][8],
    int16_t eq0,
    int16_t eq1,
    const int16_t* sE_KV,
    int c_base) {
#pragma unroll
  for (int j = 0; j < N_TILES; ++j) {
    const int c0 = j * 16 + c_base;
    const int16_t ek0 = sE_KV[c0];
    const int16_t ek1 = sE_KV[c0 + 1];
    const int16_t ek4 = sE_KV[c0 + 4];
    const int16_t ek5 = sE_KV[c0 + 5];
    s_acc_m[j][0] = bf16_rescale_score_cold(s_acc_m[j][0], eq0, ek0);
    s_acc_m[j][1] = bf16_rescale_score_cold(s_acc_m[j][1], eq0, ek1);
    s_acc_m[j][4] = bf16_rescale_score_cold(s_acc_m[j][4], eq0, ek4);
    s_acc_m[j][5] = bf16_rescale_score_cold(s_acc_m[j][5], eq0, ek5);
    s_acc_m[j][2] = bf16_rescale_score_cold(s_acc_m[j][2], eq1, ek0);
    s_acc_m[j][3] = bf16_rescale_score_cold(s_acc_m[j][3], eq1, ek1);
    s_acc_m[j][6] = bf16_rescale_score_cold(s_acc_m[j][6], eq1, ek4);
    s_acc_m[j][7] = bf16_rescale_score_cold(s_acc_m[j][7], eq1, ek5);
  }
}

// Branchless exponent term for ex2.approx.ftz.f32 output p in {0} U [2^-126, 1].
__device__ __forceinline__ int bf16_w_exp_term(float p, int16_t ev) {
  const uint32_t u = __float_as_uint(p);
  const bool ok = ((u - 0x00800000u) < 0x7F000000u) && (ev != kBf16ZeroRowExp);
  return ok ? (static_cast<int>(u >> 23) - 126 + static_cast<int>(ev))
            : volta_bf16::core::kNegInfExp;
}

// Core running e_o state machine (cold path only).
__device__ __forceinline__ float bf16_eo_step(
    int& e_o, float m_diff_log2, int w_max_exp) {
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
  const int e_w = w_max_exp - kBf16WeightTargetExp;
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

__device__ __forceinline__ float bf16_compute_eo_update(
    int& e_o, float m_diff_log2, int w_max_exp) {
  w_max_exp = max(w_max_exp, __shfl_xor_sync(0xffffffffu, w_max_exp, 2));
  w_max_exp = max(w_max_exp, __shfl_xor_sync(0xffffffffu, w_max_exp, 8));
  return bf16_eo_step(e_o, m_diff_log2, w_max_exp);
}

__device__ __forceinline__ float bf16_scale_p_to_what_cold(
    float p, int16_t ev, int e_o) {
  const uint32_t u = __float_as_uint(p);
  const bool ok = ((u - 0x00800000u) < 0x7F000000u) && (ev != kBf16ZeroRowExp);
  return ok ? bf16_ldexp_3step(p, static_cast<int>(ev) - e_o) : 0.0f;
}

// Rescale running o_acc while preserving +-Inf under positive-weight underflow (a_o == 0).
template <int D_TILES>
__device__ __forceinline__ void bf16_rescale_o_acc_safe(
    float (&o_acc_m)[D_TILES][8], float ao0, float ao1) {
  auto mul_ao = [](float x, float a) -> float {
    return (a == 0.0f && isinf(x)) ? x : (x * a);
  };
#pragma unroll
  for (int d = 0; d < D_TILES; ++d) {
    o_acc_m[d][0] = mul_ao(o_acc_m[d][0], ao0); o_acc_m[d][1] = mul_ao(o_acc_m[d][1], ao0);
    o_acc_m[d][4] = mul_ao(o_acc_m[d][4], ao0); o_acc_m[d][5] = mul_ao(o_acc_m[d][5], ao0);
    o_acc_m[d][2] = mul_ao(o_acc_m[d][2], ao1); o_acc_m[d][3] = mul_ao(o_acc_m[d][3], ao1);
    o_acc_m[d][6] = mul_ao(o_acc_m[d][6], ao1); o_acc_m[d][7] = mul_ao(o_acc_m[d][7], ao1);
  }
}

// Compute per-row running e_o update from (s_acc, sE_KV) and rescale o_acc in-place.
template <int N_TILES, int D_TILES>
__device__ __forceinline__ void bf16_eo_update_and_rescale_o(
    const float (&s_acc_m)[N_TILES][8],
    float (&o_acc_m)[D_TILES][8],
    const int16_t* sE_KV,
    int c_base,
    float m_diff0,
    float m_diff1,
    int& eo0,
    int& eo1,
    bool skip_o_rescale) {
  int wmax0 = volta_bf16::core::kNegInfExp;
  int wmax1 = volta_bf16::core::kNegInfExp;
#pragma unroll
  for (int j = 0; j < N_TILES; ++j) {
    const int c0 = j * 16 + c_base;
    const int16_t ev0 = sE_KV[c0];
    const int16_t ev1 = sE_KV[c0 + 1];
    const int16_t ev4 = sE_KV[c0 + 4];
    const int16_t ev5 = sE_KV[c0 + 5];
    wmax0 = max(wmax0, bf16_w_exp_term(s_acc_m[j][0], ev0));
    wmax0 = max(wmax0, bf16_w_exp_term(s_acc_m[j][1], ev1));
    wmax0 = max(wmax0, bf16_w_exp_term(s_acc_m[j][4], ev4));
    wmax0 = max(wmax0, bf16_w_exp_term(s_acc_m[j][5], ev5));
    wmax1 = max(wmax1, bf16_w_exp_term(s_acc_m[j][2], ev0));
    wmax1 = max(wmax1, bf16_w_exp_term(s_acc_m[j][3], ev1));
    wmax1 = max(wmax1, bf16_w_exp_term(s_acc_m[j][6], ev4));
    wmax1 = max(wmax1, bf16_w_exp_term(s_acc_m[j][7], ev5));
  }
  const float ao0 = bf16_compute_eo_update(eo0, m_diff0, wmax0);
  const float ao1 = bf16_compute_eo_update(eo1, m_diff1, wmax1);
  if (!skip_o_rescale && __any_sync(0xffffffffu, ao0 != 1.0f || ao1 != 1.0f)) {
    bf16_rescale_o_acc_safe<D_TILES>(o_acc_m, ao0, ao1);
  }
}

// Cold-path per-row-V running-e_o rescale + W_hat (< 32768) + HMMA.884 P-pack.
template <int N_TILES, int D_TILES>
__device__ __forceinline__ void bf16_cold_pv_rescale_and_pack_p(
    float (&s_acc_m)[N_TILES][8],
    float (&o_acc_m)[D_TILES][8],
    const int16_t* sE_KV,
    int c_base,
    int lane,
    float m_diff0,
    float m_diff1,
    int& eo0,
    int& eo1,
    bool skip_o_rescale) {
  bf16_eo_update_and_rescale_o<N_TILES, D_TILES>(
      s_acc_m, o_acc_m, sE_KV, c_base, m_diff0, m_diff1, eo0, eo1, skip_o_rescale);
#pragma unroll
  for (int j = 0; j < N_TILES; ++j) {
    const int c0 = j * 16 + c_base;
    const int16_t ev0 = sE_KV[c0];
    const int16_t ev1 = sE_KV[c0 + 1];
    const int16_t ev4 = sE_KV[c0 + 4];
    const int16_t ev5 = sE_KV[c0 + 5];
    s_acc_m[j][0] = bf16_scale_p_to_what_cold(s_acc_m[j][0], ev0, eo0);
    s_acc_m[j][1] = bf16_scale_p_to_what_cold(s_acc_m[j][1], ev1, eo0);
    s_acc_m[j][4] = bf16_scale_p_to_what_cold(s_acc_m[j][4], ev4, eo0);
    s_acc_m[j][5] = bf16_scale_p_to_what_cold(s_acc_m[j][5], ev5, eo0);
    s_acc_m[j][2] = bf16_scale_p_to_what_cold(s_acc_m[j][2], ev0, eo1);
    s_acc_m[j][3] = bf16_scale_p_to_what_cold(s_acc_m[j][3], ev1, eo1);
    s_acc_m[j][6] = bf16_scale_p_to_what_cold(s_acc_m[j][6], ev4, eo1);
    s_acc_m[j][7] = bf16_scale_p_to_what_cold(s_acc_m[j][7], ev5, eo1);
    bf16_pack_p_inreg_inplace(s_acc_m[j], s_acc_m[j], lane);
  }
}

// Cold-path exact FP32 PV accumulation when the current V tile contains any NaN / +-Inf.
// Skips keys with p == 0.0f so masked/out-of-window non-finite V rows never poison visible
// rows via HMMA 0.0 * NaN/Inf, while preserving exact +-Inf/NaN semantics where p != 0.0f.
template <int N_TILES, int D_TILES, int D>
__device__ __forceinline__ void bf16_cold_pv_nonfinite(
    const float (&s_acc_m)[N_TILES][8],
    float (&o_acc_m)[D_TILES][8],
    const __nv_bfloat16* sV_raw,
    const int16_t* sE_KV,
    int wd_d_off,
    int c_base,
    int lane,
    float m_diff0,
    float m_diff1,
    int& eo0,
    int& eo1,
    bool skip_o_rescale) {
  bf16_eo_update_and_rescale_o<N_TILES, D_TILES>(
      s_acc_m, o_acc_m, sE_KV, c_base, m_diff0, m_diff1, eo0, eo1, skip_o_rescale);
  // Keep every array index (j, d) compile-time constant so o_acc_m / s_acc_m stay
  // 100% in registers (0 bytes stack frame, 0 STL / 0 LDL).
  auto process_tile = [&](float a0, float a1, float a2, float a3,
                          float a4, float a5, float a6, float a7, int j) {
#pragma unroll 1
    for (int pi = 0; pi < 4; ++pi) {
      const int mask = ((pi & 1) << 1) | ((pi & 2) << 2);  // 0, 2, 8, 10
      const int p_lane = lane ^ mask;
      const int k_base = j * 16 + ((p_lane & 8) | (p_lane & 2));
      const float q0 = __shfl_xor_sync(0xffffffffu, a0, mask);
      const float q1 = __shfl_xor_sync(0xffffffffu, a1, mask);
      const float q4 = __shfl_xor_sync(0xffffffffu, a4, mask);
      const float q5 = __shfl_xor_sync(0xffffffffu, a5, mask);
      const float r0 = __shfl_xor_sync(0xffffffffu, a2, mask);
      const float r1 = __shfl_xor_sync(0xffffffffu, a3, mask);
      const float r4 = __shfl_xor_sync(0xffffffffu, a6, mask);
      const float r5 = __shfl_xor_sync(0xffffffffu, a7, mask);
#pragma unroll 1
      for (int t = 0; t < 4; ++t) {
        const int k_col = k_base + ((t & 2) << 1) + (t & 1);  // +0, +1, +4, +5
        const float pv0 = (t == 0) ? q0 : (t == 1) ? q1 : (t == 2) ? q4 : q5;
        const float pv1 = (t == 0) ? r0 : (t == 1) ? r1 : (t == 2) ? r4 : r5;
        if (pv0 == 0.0f && pv1 == 0.0f) continue;
        const int16_t ev_k = sE_KV[k_col];
        const __nv_bfloat16* vr = sV_raw + k_col * D + wd_d_off;
        const float ps0 =
            (pv0 != 0.0f && ev_k != kBf16ZeroRowExp && eo0 > volta_bf16::core::kNegInfExp)
                ? bf16_ldexp_3step(pv0, static_cast<int>(ev_k) - eo0)
                : pv0;
        const float ps1 =
            (pv1 != 0.0f && ev_k != kBf16ZeroRowExp && eo1 > volta_bf16::core::kNegInfExp)
                ? bf16_ldexp_3step(pv1, static_cast<int>(ev_k) - eo1)
                : pv1;
        auto acc_one = [&](float p_orig, float p_sc, float vf) -> float {
          if (p_orig == 0.0f) return 0.0f;
          if (!isfinite(vf) || ev_k == kBf16ZeroRowExp) return p_orig * vf;
          return p_sc * bf16_ldexp_3step(vf, -static_cast<int>(ev_k));
        };
#pragma unroll
        for (int d = 0; d < D_TILES; ++d) {
          const int cc = d * 16 + c_base;
          const float v0 = __bfloat162float(vr[cc]);
          const float v1 = __bfloat162float(vr[cc + 1]);
          const float v4 = __bfloat162float(vr[cc + 4]);
          const float v5 = __bfloat162float(vr[cc + 5]);
          if (pv0 != 0.0f) {
            o_acc_m[d][0] += acc_one(pv0, ps0, v0);
            o_acc_m[d][1] += acc_one(pv0, ps0, v1);
            o_acc_m[d][4] += acc_one(pv0, ps0, v4);
            o_acc_m[d][5] += acc_one(pv0, ps0, v5);
          }
          if (pv1 != 0.0f) {
            o_acc_m[d][2] += acc_one(pv1, ps1, v0);
            o_acc_m[d][3] += acc_one(pv1, ps1, v1);
            o_acc_m[d][6] += acc_one(pv1, ps1, v4);
            o_acc_m[d][7] += acc_one(pv1, ps1, v5);
          }
        }
      }
    }
  };
#pragma unroll
  for (int j = 0; j < N_TILES; ++j) {
    process_tile(s_acc_m[j][0], s_acc_m[j][1], s_acc_m[j][2], s_acc_m[j][3],
                 s_acc_m[j][4], s_acc_m[j][5], s_acc_m[j][6], s_acc_m[j][7], j);
  }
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
