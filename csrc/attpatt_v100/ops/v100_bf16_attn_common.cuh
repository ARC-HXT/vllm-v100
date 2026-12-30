// SPDX-License-Identifier: Apache-2.0
#pragma once

// Shared V100 (sm_70) native BF16 attention micro-scaling & running-e_o helpers.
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

// Sentinel exponent for strictly all-zero rows (never truncate kNegInfExp into int16_t).
constexpr int16_t kBf16ZeroRowExp = static_cast<int16_t>(-32768);
// Sentinel indicating a tile is not uniform and must use per-row scales in sE_KV.
constexpr int kBf16NonUniformTile = volta_bf16::core::kNegInfExp;
// Scaled Q/K/V amax lands in [2^14, 2^15) = [16384, 32768) (< 65504 FP16 max).
constexpr int kBf16AttnTargetExp = volta_bf16::core::kDefaultTargetExp;
// Scaled softmax*2^ev weight W_hat lands strictly < 2^15 = 32768 (< 65504),
// preventing 23-bit FP32-to-FP16 rounding from overflowing 65536 -> +Inf.
constexpr int kBf16WeightTargetExp = 14;

template <bool IS_BF16>
using Bf16AttnElemT = typename std::conditional<IS_BF16, __nv_bfloat16, half>::type;

__device__ __forceinline__ float bf16_pow2_f32(int e) {
  return __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
}

__device__ __forceinline__ float bf16_exp2f_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Branchless 3-step power-of-2 scaling (zero branches, zero integer division,
// zero stack frame). Exact (bit-identical to ldexpf with --ftz=false) for all
// normal FP32 results; at most 1 FP32 ULP double-rounding in the FP32 subnormal
// range (0 ULP deviation after rounding to BF16 output).
__device__ __forceinline__ float bf16_ldexp_3step(float x, int exp) {
  const int e = max(-378, min(378, exp));
  const int e1 = max(-126, min(126, e >> 1));
  const int r1 = e - e1;
  const int e2 = r1 >> 1;
  const int e3 = r1 - e2;
  return ((x * bf16_pow2_f32(e1)) * bf16_pow2_f32(e2)) * bf16_pow2_f32(e3);
}

// Branchless 8xBF16 magnitude max in a uint4 (bits [14:0] = max |bf16| bits).
__device__ __forceinline__ uint32_t bf16_u4_max_abs(const uint4& v) {
  uint32_t m = max(v.x & 0x7FFFu, (v.x >> 16) & 0x7FFFu);
  m = max(m, max(v.y & 0x7FFFu, (v.y >> 16) & 0x7FFFu));
  m = max(m, max(v.z & 0x7FFFu, (v.z >> 16) & 0x7FFFu));
  m = max(m, max(v.w & 0x7FFFu, (v.w >> 16) & 0x7FFFu));
  return m;
}

// Cold-path scan separating finite magnitude max [15:0] and non-finite bit [16].
__device__ __forceinline__ uint32_t bf16_u4_scan_max_and_nf(const uint4& v) {
  const uint32_t words[4] = {v.x, v.y, v.z, v.w};
  uint32_t max_u = 0u;
  uint32_t nf = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t a0 = words[i] & 0x7FFFu;
    const uint32_t a1 = (words[i] >> 16) & 0x7FFFu;
    max_u = (a0 < 0x7F80u) ? max(max_u, a0) : max_u;
    nf |= static_cast<uint32_t>(a0 >= 0x7F80u);
    max_u = (a1 < 0x7F80u) ? max(max_u, a1) : max_u;
    nf |= static_cast<uint32_t>(a1 >= 0x7F80u);
  }
  return max_u | (nf << 16);
}

__device__ __forceinline__ uint32_t bf16_combine_max_nf(uint32_t a, uint32_t b) {
  return max(a & 0xFFFFu, b & 0xFFFFu) | ((a | b) & 0x10000u);
}

__device__ __forceinline__ int16_t bf16_packed_to_row_exp(uint32_t packed) {
  const uint32_t max_u = packed & 0xFFFFu;
  if (max_u == 0u) {
    return ((packed & 0x10000u) != 0u) ? static_cast<int16_t>(0) : kBf16ZeroRowExp;
  }
  const float amax = volta_bf16::core::bf16_to_f32_fast(static_cast<uint16_t>(max_u));
  return static_cast<int16_t>(
      volta_bf16::core::compute_scale_exp(amax, kBf16AttnTargetExp));
}

// Single shared 8xBF16 -> 8xFP16 converter (emitted ONCE per row, zero duplicate F2F).
__device__ __forceinline__ uint4 bf16_u4_scale_single_mul(const uint4& raw, float inv_s) {
  const __half2 h0 = __floats2half2_rn(
      __uint_as_float((raw.x & 0xFFFFu) << 16) * inv_s,
      __uint_as_float(raw.x & 0xFFFF0000u) * inv_s);
  const __half2 h1 = __floats2half2_rn(
      __uint_as_float((raw.y & 0xFFFFu) << 16) * inv_s,
      __uint_as_float(raw.y & 0xFFFF0000u) * inv_s);
  const __half2 h2 = __floats2half2_rn(
      __uint_as_float((raw.z & 0xFFFFu) << 16) * inv_s,
      __uint_as_float(raw.z & 0xFFFF0000u) * inv_s);
  const __half2 h3 = __floats2half2_rn(
      __uint_as_float((raw.w & 0xFFFFu) << 16) * inv_s,
      __uint_as_float(raw.w & 0xFFFF0000u) * inv_s);
  return make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2),
      *reinterpret_cast<const uint32_t*>(&h3));
}

// Cold-path preparation for zero, tiny subnormal (shift > 126), or non-finite rows.
// Exact for |x| < 2^-111: x * 2^64 is an exact normal BF16 (lower 16 FP32 bits == 0).
__device__ __forceinline__ float bf16_prepare_cold_scale(uint4& v, int16_t e) {
  if (e == kBf16ZeroRowExp) {
    return 0.0f;
  }
  int shift = -static_cast<int>(e);
  if (shift > 126) {
    const float s64 = bf16_pow2_f32(64);
    auto sh64 = [&](uint32_t w) -> uint32_t {
      const float f0 = __uint_as_float((w & 0xFFFFu) << 16) * s64;
      const float f1 = __uint_as_float(w & 0xFFFF0000u) * s64;
      return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
    };
    v.x = sh64(v.x);
    v.y = sh64(v.y);
    v.z = sh64(v.z);
    v.w = sh64(v.w);
    shift -= 64;
  }
  return bf16_pow2_f32(shift);
}

// Uniform-tile metadata: when all rows in a K/V tile are normal finite and span
// <= 3 exponent bits (<= 8x norm ratio), scaling the entire tile by ONE exponent
// preserves all 8 bits of BF16 precision inside FP16's 11-bit mantissa, folding
// QK rescale into scale_log2 and PV W_hat scaling into 1 FMUL/elem in softmax!
struct Bf16TileUniform {
  bool uniform;
  int16_t exp;
};

template <int KVI>
__device__ __forceinline__ void bf16_stage_tile_stat_d128(
    const uint4 (&reg)[KVI], uint32_t* s_stat, int warp, int lane) {
  uint32_t emax = 0u;
  uint32_t emin = 255u;
  uint32_t bad = 0u;
#pragma unroll
  for (int t = 0; t < KVI; ++t) {
    uint32_t m = bf16_u4_max_abs(reg[t]);
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 8));
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 4));
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
    const bool ok = (m - 0x0800u) < (0x7F80u - 0x0800u);
    // e = (m >> 7) - 141 in [-125, +113] -> biased eb = e + 128 = (m >> 7) - 13 in [3, 241].
    const uint32_t eb = (m >> 7) - 13u;
    bad |= static_cast<uint32_t>(!ok);
    emax = max(emax, eb);
    emin = min(emin, eb);
  }
  emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 16));
  emin = min(emin, __shfl_xor_sync(0xffffffffu, emin, 16));
  bad |= __shfl_xor_sync(0xffffffffu, bad, 16);
  if (lane == 0) {
    s_stat[warp] = (emax & 0xFFu) | ((emin & 0xFFu) << 8) | (bad << 16);
  }
}

template <int KVI>
__device__ __forceinline__ void bf16_stage_tile_stat_d256(
    const uint4 (&reg)[KVI], uint32_t* s_stat, int warp, int lane) {
  uint32_t emax = 0u;
  uint32_t emin = 255u;
  uint32_t bad = 0u;
#pragma unroll
  for (int t = 0; t < KVI; ++t) {
    uint32_t m = bf16_u4_max_abs(reg[t]);
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 16));
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 8));
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 4));
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
    const bool ok = (m - 0x0800u) < (0x7F80u - 0x0800u);
    const uint32_t eb = (m >> 7) - 13u;
    bad |= static_cast<uint32_t>(!ok);
    emax = max(emax, eb);
    emin = min(emin, eb);
  }
  if (lane == 0) {
    s_stat[warp] = (emax & 0xFFu) | ((emin & 0xFFu) << 8) | (bad << 16);
  }
}

template <int KVI>
__device__ __forceinline__ Bf16TileUniform bf16_d512_read_tile_uniform(
    const uint32_t* s_red) {
  uint32_t emax = 0u;
  uint32_t emin = 255u;
  uint32_t bad = 0u;
#pragma unroll
  for (int t = 0; t < KVI; ++t) {
#pragma unroll
    for (int wp = 0; wp < 4; ++wp) {
      const uint32_t p = bf16_combine_max_nf(
          s_red[t * 8 + wp * 2], s_red[t * 8 + wp * 2 + 1]);
      const uint32_t max_u = p & 0xFFFFu;
      const bool ok = ((p & 0x10000u) == 0u) && ((max_u - 0x0800u) < (0x7F80u - 0x0800u));
      const uint32_t eb = (max_u >> 7) - 13u;
      bad |= static_cast<uint32_t>(!ok);
      emax = max(emax, eb);
      emin = min(emin, eb);
    }
  }
  Bf16TileUniform r;
  r.uniform = (bad == 0u) && (emax - emin <= 3u);
  r.exp = static_cast<int16_t>(static_cast<int>(emax) - 128);
  return r;
}

template <int NUM_WARPS>
__device__ __forceinline__ Bf16TileUniform bf16_read_tile_uniform(
    const uint32_t* s_stat) {
  uint32_t emax = 0u;
  uint32_t emin = 255u;
  uint32_t bad = 0u;
#pragma unroll
  for (int w = 0; w < NUM_WARPS; ++w) {
    const uint32_t v = s_stat[w];
    emax = max(emax, v & 0xFFu);
    emin = min(emin, (v >> 8) & 0xFFu);
    bad |= (v >> 16);
  }
  Bf16TileUniform r;
  r.uniform = (bad == 0u) && (emax - emin <= 3u);
  r.exp = static_cast<int16_t>(static_cast<int>(emax) - 128);
  return r;
}

// D=128 load-stage micro-scaling (16 threads/row, warp-uniform fast path, single F2F).
__device__ __forceinline__ int16_t bf16_microscale_row_d128(uint4& v) {
  uint32_t m = bf16_u4_max_abs(v);
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 8));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 4));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
  int16_t e;
  float inv_s;
  if (__all_sync(0xffffffffu, (m - 0x0800u) < (0x7F80u - 0x0800u))) {
    const int ei = static_cast<int>(m >> 7) - (126 + kBf16AttnTargetExp);
    e = static_cast<int16_t>(ei);
    inv_s = bf16_pow2_f32(-ei);
  } else {
    uint32_t p = bf16_u4_scan_max_and_nf(v);
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 8));
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 4));
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 2));
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 1));
    e = bf16_packed_to_row_exp(p);
    inv_s = bf16_prepare_cold_scale(v, e);
  }
  v = bf16_u4_scale_single_mul(v, inv_s);
  return e;
}

// D=256 load-stage micro-scaling (32 threads/row, warp-uniform fast path, single F2F).
__device__ __forceinline__ int16_t bf16_microscale_row_d256(uint4& v) {
  uint32_t m = bf16_u4_max_abs(v);
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 16));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 8));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 4));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
  int16_t e;
  float inv_s;
  if ((m - 0x0800u) < (0x7F80u - 0x0800u)) {
    const int ei = static_cast<int>(m >> 7) - (126 + kBf16AttnTargetExp);
    e = static_cast<int16_t>(ei);
    inv_s = bf16_pow2_f32(-ei);
  } else {
    uint32_t p = bf16_u4_scan_max_and_nf(v);
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 16));
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 8));
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 4));
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 2));
    p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 1));
    e = bf16_packed_to_row_exp(p);
    inv_s = bf16_prepare_cold_scale(v, e);
  }
  v = bf16_u4_scale_single_mul(v, inv_s);
  return e;
}

// D=512 2-phase load-stage micro-scaling (64 threads/row = 2 consecutive warps).
__device__ __forceinline__ uint32_t bf16_warp_reduce_max_nf(const uint4& v) {
  uint32_t m = bf16_u4_max_abs(v);
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 16));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 8));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 4));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
  m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
  if (m < 0x7F80u) {
    return m;
  }
  uint32_t p = bf16_u4_scan_max_and_nf(v);
  p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 16));
  p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 8));
  p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 4));
  p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 2));
  p = bf16_combine_max_nf(p, __shfl_xor_sync(0xffffffffu, p, 1));
  return p;
}

template <int KVI>
__device__ __forceinline__ void bf16_d512_stage_row_stats(
    const uint4 (&reg)[KVI], uint32_t* s_red, int warp, int lane) {
#pragma unroll
  for (int t = 0; t < KVI; ++t) {
    const uint32_t p = bf16_warp_reduce_max_nf(reg[t]);
    if (lane == 0) {
      s_red[t * 8 + warp] = p;
    }
  }
}

__device__ __forceinline__ int16_t bf16_d512_finish_row_scale(
    uint4& v, const uint32_t* s_red, int t, int warp) {
  const uint32_t p = bf16_combine_max_nf(
      s_red[t * 8 + (warp & ~1)], s_red[t * 8 + (warp | 1)]);
  const uint32_t max_u = p & 0xFFFFu;
  int16_t e;
  float inv_s;
  if ((max_u - 0x0800u) < (0x7F80u - 0x0800u)) {
    const int ei = static_cast<int>(max_u >> 7) - (126 + kBf16AttnTargetExp);
    e = static_cast<int16_t>(ei);
    inv_s = bf16_pow2_f32(-ei);
  } else {
    e = bf16_packed_to_row_exp(p);
    inv_s = bf16_prepare_cold_scale(v, e);
  }
  v = bf16_u4_scale_single_mul(v, inv_s);
  return e;
}

// Branchless cold-path exact score rescaling (zero rows & |eq|/|ek| > 63).
__device__ __forceinline__ float bf16_rescale_score_cold(
    float acc, int16_t eq, int16_t ek) {
  const bool z = (eq == kBf16ZeroRowExp) || (ek == kBf16ZeroRowExp);
  const float z_out = (acc == 0.0f) ? 0.0f : acc;
  return z ? z_out : bf16_ldexp_3step(acc, static_cast<int>(eq) + static_cast<int>(ek));
}

// Compact cold-only per-row QK score rescaling (no duplicate fast branch).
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

// Per-row QK score rescaling (warp-uniform fast path + compact branchless cold path).
template <int N_TILES>
__device__ __forceinline__ void bf16_rescale_s_tile(
    float (&s_acc_m)[N_TILES][8],
    int16_t eq0,
    int16_t eq1,
    const int16_t* sE_KV,
    int c_base) {
  bool fast = (static_cast<uint32_t>(static_cast<int>(eq0) + 63) <= 126u) &&
              (static_cast<uint32_t>(static_cast<int>(eq1) + 63) <= 126u);
#pragma unroll
  for (int j = 0; j < N_TILES; ++j) {
    const int c0 = j * 16 + c_base;
    fast = fast &&
           (static_cast<uint32_t>(static_cast<int>(sE_KV[c0]) + 63) <= 126u) &&
           (static_cast<uint32_t>(static_cast<int>(sE_KV[c0 + 1]) + 63) <= 126u) &&
           (static_cast<uint32_t>(static_cast<int>(sE_KV[c0 + 4]) + 63) <= 126u) &&
           (static_cast<uint32_t>(static_cast<int>(sE_KV[c0 + 5]) + 63) <= 126u);
  }
  if (__all_sync(0xffffffffu, fast)) {
    const float sq0 = bf16_pow2_f32(static_cast<int>(eq0));
    const float sq1 = bf16_pow2_f32(static_cast<int>(eq1));
#pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
      const int c0 = j * 16 + c_base;
      const float sk0 = bf16_pow2_f32(static_cast<int>(sE_KV[c0]));
      const float sk1 = bf16_pow2_f32(static_cast<int>(sE_KV[c0 + 1]));
      const float sk4 = bf16_pow2_f32(static_cast<int>(sE_KV[c0 + 4]));
      const float sk5 = bf16_pow2_f32(static_cast<int>(sE_KV[c0 + 5]));
      s_acc_m[j][0] *= (sq0 * sk0);
      s_acc_m[j][1] *= (sq0 * sk1);
      s_acc_m[j][4] *= (sq0 * sk4);
      s_acc_m[j][5] *= (sq0 * sk5);
      s_acc_m[j][2] *= (sq1 * sk0);
      s_acc_m[j][3] *= (sq1 * sk1);
      s_acc_m[j][6] *= (sq1 * sk4);
      s_acc_m[j][7] *= (sq1 * sk5);
    }
    return;
  }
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

// Core running e_o state machine (does NOT take a_l; recomputes only when m_diff < 0).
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
      return bf16_exp2f_ftz(m_diff_log2);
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
  return bf16_exp2f_ftz(m_diff_log2);
}

// Uniform-V fast running e_o update: zero shuffles, zero per-element scan,
// mathematically guaranteed ev_tile - e_o <= 126 via min_ew = ev_tile - 126!
__device__ __forceinline__ float bf16_uniform_v_eo_update(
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

// Cold per-row e_o update + in-place P -> W_hat scaling (zero extra w[8] regs,
// caller shares ONE o_acc rescale + ONE pack_p with the uniform-V fast path!).
template <int N_TILES>
__device__ __forceinline__ void bf16_eo_cold_scale_p_inplace(
    float (&s_acc_m)[N_TILES][8],
    const int16_t* sE_KV,
    int c_base,
    float m_diff0,
    float m_diff1,
    int& eo0,
    int& eo1,
    float& a_o0,
    float& a_o1) {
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
  a_o0 = bf16_compute_eo_update(eo0, m_diff0, wmax0);
  a_o1 = bf16_compute_eo_update(eo1, m_diff1, wmax1);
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
  }
}

// Per-row fallback: compute running e_o update, rescale o_acc in-place (ZERO pv_tmp),
// scale P -> W_hat (< 32768), and pack W_hat into HMMA.884 FP16 operand registers.
template <int N_TILES, int D_TILES>
__device__ __forceinline__ void bf16_eo_rescale_and_pack_p(
    float (&s_acc_m)[N_TILES][8],
    float (&o_acc_m)[D_TILES][8],
    const int16_t* sE_KV,
    int c_base,
    int lane,
    float m_diff0,
    float m_diff1,
    int& eo0,
    int& eo1,
    bool skip_o_rescale = false) {
  float a_o0, a_o1;
  bf16_eo_cold_scale_p_inplace<N_TILES>(
      s_acc_m, sE_KV, c_base, m_diff0, m_diff1, eo0, eo1, a_o0, a_o1);

  if (!skip_o_rescale && __any_sync(0xffffffffu, a_o0 != 1.0f || a_o1 != 1.0f)) {
#pragma unroll
    for (int d = 0; d < D_TILES; ++d) {
      o_acc_m[d][0] *= a_o0; o_acc_m[d][1] *= a_o0;
      o_acc_m[d][4] *= a_o0; o_acc_m[d][5] *= a_o0;
      o_acc_m[d][2] *= a_o1; o_acc_m[d][3] *= a_o1;
      o_acc_m[d][6] *= a_o1; o_acc_m[d][7] *= a_o1;
    }
  }

#pragma unroll
  for (int j = 0; j < N_TILES; ++j) {
    bf16_pack_p_inreg_inplace(s_acc_m[j], s_acc_m[j], lane);
  }
}

// Shared uniform-V / cold per-row e_o update + in-place o_acc rescale + W_hat + P-pack.
template <int N_TILES, int D_TILES, bool SOFTCAP>
__device__ __forceinline__ void bf16_eo_uniform_or_cold_rescale_and_pack_p(
    float (&s_acc_m)[N_TILES][8],
    float (&o_acc_m)[D_TILES][8],
    const int16_t* sE_KV,
    int c_base,
    int lane,
    int vu_exp,
    float lmax0,
    float lmax1,
    float m0,
    float m1,
    float scale_log2,
    float m_diff0,
    float m_diff1,
    int& eo0,
    int& eo1,
    bool skip_o_rescale) {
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
      s_acc_m[j][0] *= ws0; s_acc_m[j][1] *= ws0;
      s_acc_m[j][4] *= ws0; s_acc_m[j][5] *= ws0;
      s_acc_m[j][2] *= ws1; s_acc_m[j][3] *= ws1;
      s_acc_m[j][6] *= ws1; s_acc_m[j][7] *= ws1;
    }
  } else {
    bf16_eo_cold_scale_p_inplace<N_TILES>(
        s_acc_m, sE_KV, c_base, m_diff0, m_diff1, eo0, eo1, ao0, ao1);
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
    bf16_pack_p_inreg_inplace(s_acc_m[j], s_acc_m[j], lane);
  }
}

__device__ __forceinline__ float bf16_safe_inv_l(float l) {
  if (l != l) return l;  // Preserve NaN.
  return (l > 0.0f) ? (1.0f / l) : 0.0f;
}

// Precomputed per-Q-row epilogue scale factors (computed ONCE per row, branchless apply).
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

__device__ __forceinline__ __nv_bfloat162 bf16_apply_epilogue_pair(
    float o0, float o1, const Bf16RowEpilogue& ep) {
  const float v0 = (((o0 * ep.inv_l) * ep.s1) * ep.s2) * ep.s3;
  const float v1 = (((o1 * ep.inv_l) * ep.s1) * ep.s2) * ep.s3;
  return __floats2bfloat162_rn(v0, v1);
}

}  // namespace attpatt_v100
