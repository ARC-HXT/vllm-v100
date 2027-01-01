// SPDX-License-Identifier: Apache-2.0
#pragma once

// Shared V100 (sm_70) native BF16 attention fast direct-cast + pure-FP32 exact cold path.
// Strictly zero PyTorch/ATen/Python headers; builds directly on volta_bf16/core/format.cuh
// (single numerical source of truth for exact IEEE exponents, ldexp, and canonical RNE BF16).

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
using volta_bf16::core::bf16_pow2_f32;
using volta_bf16::core::bf16_to_f32_fast;
using volta_bf16::core::f32x2_to_bf16x2_rn;
using volta_bf16::core::frexp_exp_pos_finite;
using volta_bf16::core::warp_sum_f32;

template <bool IS_BF16>
using Bf16AttnElemT = typename std::conditional<IS_BF16, __nv_bfloat16, half>::type;

__device__ __forceinline__ float bf16_exp2f_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// In-place bit-reuse P-pack matching HMMA.884 m8n8k4.row.row A-operand layout.
// Shared across FP16 & BF16 sw_prefill and bidir hot kernels (ZERO extra P registers).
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
// row has max |x| >= 2^-14 (0x3880), V rejects ANY element in (0, 2^-24 = 0x3380) (zero silent
// per-channel flush), and Q/K rejects systematic FP16 flush-to-zero (or ANY tiny element when
// |scale| > 16.0). Every BF16 value in [2^-14, 16384.0) converts to FP16 with 0 ULP error.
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

// Per-channel V tiny tracker across a thread's 8 fixed channels (bits [7:0] = norm >= 2^-14,
// bits [15:8] = nz != 0). Inspects BF16 raw bits directly so converted FP16 output registers
// never overlap in lifetime. Skips all work after the first 1-2 normal tokens (v_ch_stat & 0xFF == 0xFF).
__device__ __forceinline__ void bf16_v_ch_update_raw_u4(
    const uint4& raw, uint32_t& v_ch_stat) {
  if ((v_ch_stat & 0xFFu) == 0xFFu) return;
  uint32_t m_norm = 0u, m_nz = 0u;
  auto upd = [&](uint32_t w, int shift) {
    const uint32_t a = w & 0x7FFFu;
    const uint32_t b = (w >> 16) & 0x7FFFu;
    m_nz   |= (static_cast<uint32_t>(a != 0u) | (static_cast<uint32_t>(b != 0u) << 1)) << shift;
    m_norm |= (static_cast<uint32_t>(a >= 0x3880u) | (static_cast<uint32_t>(b >= 0x3880u) << 1)) << shift;
  };
  upd(raw.x, 0);
  upd(raw.y, 2);
  upd(raw.z, 4);
  upd(raw.w, 6);
  v_ch_stat |= m_norm | (m_nz << 8);
}

__device__ __forceinline__ void bf16_v_ch_update_u4(
    const uint4& raw, const uint4& /*h8*/, uint32_t& v_ch_stat) {
  bf16_v_ch_update_raw_u4(raw, v_ch_stat);
}

__device__ __forceinline__ bool bf16_v_ch_has_tiny(uint32_t v_ch_stat) {
  return ((((v_ch_stat >> 8) & ~v_ch_stat) & 0xFFu) != 0u);
}

// Zero-branch inline BF16x2 -> FP16x2 converters for k0 loops (bidir 8w & sw_prefill INLINE_KV).
// Single live state word kv_state across k0 (ZERO extra live regs):
//   - bits [7:0]:  per-channel V norm (>= 2^-14) mask for this thread's 8 channels
//   - bits [15:8]: per-channel V non-zero mask for this thread's 8 channels
//   - bit 16:      any non-zero 8-element K/V chunk with all 8 elements < 2^-14
//   - bit 17:      any |K| >= 512.0, |V| >= 16384.0, +-Inf, NaN, or K in (0, 2^-24) under strict_tiny
template <bool CHECK_TINY24>
__device__ __forceinline__ uint32_t bf16x2_to_h2_inline_k(
    uint32_t w, uint32_t& local_hi, uint32_t& u_norm, uint32_t& u_nz) {
  u_nz |= w;
  half2 hh = __floats2half2_rn(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
  const uint32_t h = *reinterpret_cast<uint32_t*>(&hh);
  if constexpr (CHECK_TINY24) {
    const uint32_t m = w & 0x7FFF7FFFu;
    local_hi |= (m + kBf16QKHiAdd) | ((m + 0x7FFF7FFFu) & ~(m + kBf16Tiny24Add));
  } else {
    // Exact FP16 |h| >= 512.0 (0x6000), +-Inf, NaN: 0x6000 + 0x2000 = 0x8000 (0 carry).
    local_hi |= ((h & 0x7FFF7FFFu) + 0x20002000u);
  }
  u_norm |= h;
  return h;
}

template <bool CHECK_TINY24>
__device__ __forceinline__ uint4 bf16_u4_to_h8_inline_k_t(
    const uint4& raw, uint32_t& kv_state) {
  uint32_t local_hi = 0u, u_norm = 0u, u_nz = 0u;
  uint4 out = make_uint4(
      bf16x2_to_h2_inline_k<CHECK_TINY24>(raw.x, local_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_k<CHECK_TINY24>(raw.y, local_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_k<CHECK_TINY24>(raw.z, local_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_k<CHECK_TINY24>(raw.w, local_hi, u_norm, u_nz));
  if (((u_nz & 0x7FFF7FFFu) != 0u) && ((u_norm & 0x7C007C00u) == 0u)) {
    kv_state |= 0x10000u;
  }
  if ((local_hi & 0x80008000u) != 0u) {
    kv_state |= 0x20000u;
  }
  return out;
}

__device__ __forceinline__ uint4 bf16_u4_to_h8_inline_k(
    const uint4& raw, uint32_t& kv_state, bool strict_tiny_k) {
  return strict_tiny_k
             ? bf16_u4_to_h8_inline_k_t<true>(raw, kv_state)
             : bf16_u4_to_h8_inline_k_t<false>(raw, kv_state);
}

__device__ __forceinline__ uint32_t bf16x2_to_h2_inline_v(
    uint32_t w, uint32_t& local_hi, uint32_t& u_norm, uint32_t& u_nz) {
  u_nz |= w;
  half2 hh = __floats2half2_rn(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
  const uint32_t h = *reinterpret_cast<uint32_t*>(&hh);
  // Exact FP16 |h| >= 16384.0 (0x7400), +-Inf, NaN: 0x7400 + 0x0C00 = 0x8000 (0 carry).
  local_hi |= ((h & 0x7FFF7FFFu) + 0x0C000C00u);
  u_norm |= h;
  return h;
}

__device__ __forceinline__ uint4 bf16_u4_to_h8_inline_v(
    const uint4& raw, uint32_t& kv_state) {
  bf16_v_ch_update_raw_u4(raw, kv_state);
  uint32_t local_hi = 0u, u_norm = 0u, u_nz = 0u;
  uint4 out = make_uint4(
      bf16x2_to_h2_inline_v(raw.x, local_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_v(raw.y, local_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_v(raw.z, local_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_v(raw.w, local_hi, u_norm, u_nz));
  if (((u_nz & 0x7FFF7FFFu) != 0u) && ((u_norm & 0x7C007C00u) == 0u)) {
    kv_state |= 0x10000u;
  }
  if ((local_hi & 0x80008000u) != 0u) {
    kv_state |= 0x20000u;
  }
  return out;
}

// Branchless 2-register (f_hi, f_sub) inline BF16x2 -> FP16x2 converters for bidir_8w:
//   - f_hi bits 14/30 (0x40004000): exact |K| >= 512.0, |V| >= 8192.0, +-Inf, NaN, or
//     strict_tiny K in (0, 2^-24). Zero mask/add/branch in the steady-state k0 loop!
//   - f_sub bits [15:0]: per-channel V (nz/norm) mask; bit 16: any 8-elem chunk all < 2^-14.
template <bool CHECK_TINY24>
__device__ __forceinline__ uint32_t bf16x2_to_h2_inline_k_fast(
    uint32_t w, uint32_t& f_hi, uint32_t& u_norm, uint32_t& u_nz) {
  u_nz |= w;
  half2 hh = __floats2half2_rn(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
  const uint32_t h = *reinterpret_cast<uint32_t*>(&hh);
  f_hi |= (h & (h << 1));
  if constexpr (CHECK_TINY24) {
    const uint32_t m = w & 0x7FFF7FFFu;
    f_hi |= (((m + 0x7FFF7FFFu) & ~(m + kBf16Tiny24Add) & 0x80008000u) >> 1);
  }
  u_norm |= h;
  return h;
}

template <bool CHECK_TINY24>
__device__ __forceinline__ uint4 bf16_u4_to_h8_inline_k_fast(
    const uint4& raw, uint32_t& f_hi, uint32_t& f_sub) {
  uint32_t u_norm = 0u, u_nz = 0u;
  uint4 out = make_uint4(
      bf16x2_to_h2_inline_k_fast<CHECK_TINY24>(raw.x, f_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_k_fast<CHECK_TINY24>(raw.y, f_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_k_fast<CHECK_TINY24>(raw.z, f_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_k_fast<CHECK_TINY24>(raw.w, f_hi, u_norm, u_nz));
  f_sub |= static_cast<uint32_t>(
      ((u_nz & 0x7FFF7FFFu) != 0u) && ((u_norm & 0x7C007C00u) == 0u)) << 16;
  return out;
}

__device__ __forceinline__ uint32_t bf16x2_to_h2_inline_v_fast(
    uint32_t w, uint32_t& f_hi, uint32_t& u_norm, uint32_t& u_nz) {
  u_nz |= w;
  half2 hh = __floats2half2_rn(__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
  const uint32_t h = *reinterpret_cast<uint32_t*>(&hh);
  // Bit 14/30 of (h & (h << 1)) is set iff FP16 exp >= 24 (|h| >= 512.0, +-Inf, NaN).
  f_hi |= (h & (h << 1));
  u_norm |= h;
  return h;
}

__device__ __forceinline__ uint4 bf16_u4_to_h8_inline_v_fast(
    const uint4& raw, uint32_t& f_hi, uint32_t& f_sub) {
  uint32_t u_norm = 0u, u_nz = 0u;
  uint4 out = make_uint4(
      bf16x2_to_h2_inline_v_fast(raw.x, f_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_v_fast(raw.y, f_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_v_fast(raw.z, f_hi, u_norm, u_nz),
      bf16x2_to_h2_inline_v_fast(raw.w, f_hi, u_norm, u_nz));
  f_sub |= static_cast<uint32_t>(
      ((u_nz & 0x7FFF7FFFu) != 0u) && ((u_norm & 0x7C007C00u) == 0u)) << 16;
  return out;
}

// Block-wide epilogue guard for inline KV kernels (bidir 8w & sw_prefill INLINE_KV):
//   - Fast path (99.99%): 1 __syncthreads_or, zero SMEM traffic when all V channels saw >= 2^-14.
//   - Slow path: merges per-channel V (nz/norm) across all r_base threads sharing c0 via s_ch[c0].
__device__ __forceinline__ bool bf16_inline_kv_epilogue_cold(
    uint32_t kv_state, uint32_t* s_ch, int r_base, int c0) {
  const bool hard_cold = (kv_state & 0x30000u) != 0u;
  const bool ch_suspect = bf16_v_ch_has_tiny(kv_state);
  if (!__syncthreads_or(hard_cold || ch_suspect)) return false;
  if (__syncthreads_or(hard_cold)) return true;
  if (r_base == 0) s_ch[c0] = 0u;
  __syncthreads();
  atomicOr(&s_ch[c0], kv_state & 0xFFFFu);
  __syncthreads();
  return __syncthreads_or(bf16_v_ch_has_tiny(s_ch[c0])) != 0;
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
//       strict_tiny (ALWAYS true for V; true for Q/K under |scale| > 16.0) with >= 1 tiny thread.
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
// Per-channel V tiny (1..3 channels) is tracked separately via bf16_v_ch_update_u4 so
// single-element Gaussian zero-crossings on real LLMs never false-trigger cold!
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

// ---------------- Cold-Path Pure-FP32 Exact Attention Helpers ----------------
// 1 warp (32 lanes) per query row, D/32 floats per lane (4/8/16 for D=128/256/512):
//   - Exact lossless BF16 -> FP32 via (u << 16); zero FP16 PV, zero e_o cross-key flushing.
//   - Normalized online softmax matches decode_attn_bf16 (immune to V=1e37 overflow and
//     V0=[1e15,0]+V1=[0,1.0] flushing) with exact exponent splitting for |diff| > 87.
//   - Zero shared memory, zero __syncthreads(), canonical 0x7FC0 NaN output.

template <int D>
__device__ __forceinline__ void bf16_cold_load_f32(
    const __nv_bfloat16* row_ptr, int lane, float (&out_f)[D / 32]) {
  auto unpack = [](uint32_t w, float& f0, float& f1) {
    f0 = __uint_as_float(w << 16);
    f1 = __uint_as_float(w & 0xFFFF0000u);
  };
  if constexpr (D == 128) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(row_ptr) + lane);
    unpack(v.x, out_f[0], out_f[1]);
    unpack(v.y, out_f[2], out_f[3]);
  } else if constexpr (D == 256) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + lane);
    unpack(v.x, out_f[0], out_f[1]);
    unpack(v.y, out_f[2], out_f[3]);
    unpack(v.z, out_f[4], out_f[5]);
    unpack(v.w, out_f[6], out_f[7]);
  } else {
    static_assert(D == 512, "bf16_cold_load_f32 supports D in {128, 256, 512}");
    const uint4* p4 = reinterpret_cast<const uint4*>(row_ptr);
    const uint4 v0 = __ldg(p4 + lane);
    const uint4 v1 = __ldg(p4 + 32 + lane);
    unpack(v0.x, out_f[0], out_f[1]);
    unpack(v0.y, out_f[2], out_f[3]);
    unpack(v0.z, out_f[4], out_f[5]);
    unpack(v0.w, out_f[6], out_f[7]);
    unpack(v1.x, out_f[8], out_f[9]);
    unpack(v1.y, out_f[10], out_f[11]);
    unpack(v1.z, out_f[12], out_f[13]);
    unpack(v1.w, out_f[14], out_f[15]);
  }
}

template <int D>
__device__ __forceinline__ void bf16_cold_load_f32_and_scan(
    const __nv_bfloat16* row_ptr,
    int lane,
    float (&out_f)[D / 32],
    uint32_t& max_u_out,
    bool& has_nf_out) {
  uint32_t local_max_u = 0u;
  uint32_t local_nf = 0u;
  auto unpack_scan = [&](uint32_t w, float& f0, float& f1) {
    const uint32_t a0 = w & 0x7FFFu;
    const uint32_t a1 = (w >> 16) & 0x7FFFu;
    local_max_u = (a0 < 0x7F80u) ? max(local_max_u, a0) : local_max_u;
    local_nf |= static_cast<uint32_t>(a0 >= 0x7F80u);
    local_max_u = (a1 < 0x7F80u) ? max(local_max_u, a1) : local_max_u;
    local_nf |= static_cast<uint32_t>(a1 >= 0x7F80u);
    f0 = __uint_as_float(w << 16);
    f1 = __uint_as_float(w & 0xFFFF0000u);
  };
  if constexpr (D == 128) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(row_ptr) + lane);
    unpack_scan(v.x, out_f[0], out_f[1]);
    unpack_scan(v.y, out_f[2], out_f[3]);
  } else if constexpr (D == 256) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr) + lane);
    unpack_scan(v.x, out_f[0], out_f[1]);
    unpack_scan(v.y, out_f[2], out_f[3]);
    unpack_scan(v.z, out_f[4], out_f[5]);
    unpack_scan(v.w, out_f[6], out_f[7]);
  } else {
    static_assert(D == 512, "bf16_cold_load_f32_and_scan supports D in {128, 256, 512}");
    const uint4* p4 = reinterpret_cast<const uint4*>(row_ptr);
    const uint4 v0 = __ldg(p4 + lane);
    const uint4 v1 = __ldg(p4 + 32 + lane);
    unpack_scan(v0.x, out_f[0], out_f[1]);
    unpack_scan(v0.y, out_f[2], out_f[3]);
    unpack_scan(v0.z, out_f[4], out_f[5]);
    unpack_scan(v0.w, out_f[6], out_f[7]);
    unpack_scan(v1.x, out_f[8], out_f[9]);
    unpack_scan(v1.y, out_f[10], out_f[11]);
    unpack_scan(v1.z, out_f[12], out_f[13]);
    unpack_scan(v1.w, out_f[14], out_f[15]);
  }
  uint32_t packed = local_max_u | (local_nf << 16);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    packed = bf16_combine_max_nf(packed, __shfl_xor_sync(0xffffffffu, packed, off));
  }
  max_u_out = packed & 0xFFFFu;
  has_nf_out = ((packed & 0x10000u) != 0u);
}

// Exact FP32 Q*K dot product * scale with exponent-guarded overflow/underflow avoidance.
template <int D>
__device__ __forceinline__ float bf16_cold_score_f32(
    const float (&q_f)[D / 32],
    int eq, bool q_zero, bool q_nf,
    const float (&k_f)[D / 32],
    int ek, bool k_zero, bool k_nf,
    float scale) {
  constexpr int EPT = D / 32;
  if (q_nf || k_nf) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) acc += q_f[i] * k_f[i];
    return warp_sum_f32(acc) * scale;
  }
  if (q_zero || k_zero) {
    return 0.0f;
  }
  const int e_sum = eq + ek;
  if (e_sum >= -100 && e_sum <= 100) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) acc = fmaf(q_f[i], k_f[i], acc);
    return warp_sum_f32(acc) * scale;
  }
  auto scale_pow2 = [](float x, int neg_e) -> float {
    return ((static_cast<uint32_t>(neg_e) + 126u) <= 253u)
               ? (x * bf16_pow2_f32(neg_e))
               : bf16_ldexp_3step(x, neg_e);
  };
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < EPT; ++i) {
    acc = fmaf(scale_pow2(q_f[i], -eq), scale_pow2(k_f[i], -ek), acc);
  }
  acc = warp_sum_f32(acc);
  if (e_sum > 100) {
    return bf16_ldexp_3step(acc, e_sum) * scale;
  }
  return bf16_ldexp_3step(acc * scale, e_sum);
}

// Normalized online softmax + exact per-channel FP32 PV update for one visible key.
template <int D>
__device__ __forceinline__ void bf16_cold_softmax_pv_step(
    float sv,
    const __nv_bfloat16* v_row,
    int lane,
    float& m,
    float& l,
    float (&o)[D / 32],
    bool& score_nan) {
  constexpr int EPT = D / 32;
  if (isnan(sv)) {
    score_nan = true;
    return;
  }
  if (sv == -INFINITY) {
    return;
  }
  if (isinf(sv)) {
    score_nan = true;
    return;
  }
  float v_f[EPT];
  bf16_cold_load_f32<D>(v_row, lane, v_f);
  if (m == -INFINITY) {
    m = sv;
    l = 1.0f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) o[i] = v_f[i];
    return;
  }
  constexpr float kLog2E = 1.4426950408889634074f;
  if (sv > m) {
    const float diff = m - sv;  // < 0
    m = sv;
    if (diff >= -87.0f) {
      const float corr = expf(diff);
      const float l_old_scaled = l * corr;
      const float l_new = l_old_scaled + 1.0f;
      const float inv_l = 1.0f / l_new;
      const float alpha = l_old_scaled * inv_l;
      l = l_new;
#pragma unroll
      for (int i = 0; i < EPT; ++i) {
        const float oi = (alpha == 0.0f && isinf(o[i])) ? o[i] : (o[i] * alpha);
        o[i] = fmaf(inv_l, v_f[i], oi);
      }
    } else {
      const float d_l2 = diff * kLog2E;
      const float l_old_copy = l;
      l = 1.0f;
      if (d_l2 > -378.0f) {
        const int e_shift = static_cast<int>(ceilf(d_l2));
        const float rem = d_l2 - static_cast<float>(e_shift);
        const float mul_rem = l_old_copy * exp2f(rem);
#pragma unroll
        for (int i = 0; i < EPT; ++i) {
          o[i] = bf16_ldexp_3step(o[i], e_shift) * mul_rem + v_f[i];
        }
      } else {
#pragma unroll
        for (int i = 0; i < EPT; ++i) {
          const float oi = isfinite(o[i]) ? 0.0f : o[i];
          o[i] = oi + v_f[i];
        }
      }
    }
  } else {
    const float diff = sv - m;  // <= 0
    if (diff >= -87.0f) {
      const float p = expf(diff);
      const float l_new = l + p;
      const float inv_l = 1.0f / l_new;
      const float alpha = l * inv_l;
      const float w = p * inv_l;
      l = l_new;
#pragma unroll
      for (int i = 0; i < EPT; ++i) {
        const float oi = o[i] * alpha;
        o[i] = (w == 0.0f && !isfinite(v_f[i])) ? (oi + v_f[i]) : fmaf(w, v_f[i], oi);
      }
    } else {
      const float d_l2 = diff * kLog2E;
      if (d_l2 > -378.0f) {
        const int e_shift = static_cast<int>(ceilf(d_l2));
        const float rem = d_l2 - static_cast<float>(e_shift);
        const float inv_l_rem = exp2f(rem) / l;
#pragma unroll
        for (int i = 0; i < EPT; ++i) {
          o[i] += bf16_ldexp_3step(v_f[i], e_shift) * inv_l_rem;
        }
      } else {
#pragma unroll
        for (int i = 0; i < EPT; ++i) {
          if (!isfinite(v_f[i])) o[i] += v_f[i];
        }
      }
    }
  }
}

template <int D>
__device__ __forceinline__ void bf16_cold_store_o_f32(
    __nv_bfloat16* o_row, int lane, const float (&o)[D / 32], bool score_nan) {
  auto store_pair = [&](int col, float a, float b) {
    *reinterpret_cast<uint32_t*>(o_row + col) =
        score_nan ? 0x7FC07FC0u : f32x2_to_bf16x2_rn(a, b);
  };
  if constexpr (D == 128) {
    const int c = lane * 4;
    store_pair(c,     o[0], o[1]);
    store_pair(c + 2, o[2], o[3]);
  } else if constexpr (D == 256) {
    const int c = lane * 8;
    store_pair(c,     o[0], o[1]);
    store_pair(c + 2, o[2], o[3]);
    store_pair(c + 4, o[4], o[5]);
    store_pair(c + 6, o[6], o[7]);
  } else {
    static_assert(D == 512, "bf16_cold_store_o_f32 supports D in {128, 256, 512}");
    const int c0 = lane * 8;
    const int c1 = 256 + lane * 8;
    store_pair(c0,     o[0],  o[1]);
    store_pair(c0 + 2, o[2],  o[3]);
    store_pair(c0 + 4, o[4],  o[5]);
    store_pair(c0 + 6, o[6],  o[7]);
    store_pair(c1,     o[8],  o[9]);
    store_pair(c1 + 2, o[10], o[11]);
    store_pair(c1 + 4, o[12], o[13]);
    store_pair(c1 + 6, o[14], o[15]);
  }
}

}  // namespace attpatt_v100
