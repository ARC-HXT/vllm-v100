// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) V6 Native Volta HMMA.884 2-Bucket Zero-Padding FP16 & Native BF16 Fused MoE + EP Kernels
// (Decode + Prefill M=1..32768, native expert_map, strict FP32 accumulation, bitwise deterministic).
//
// Iteration 6 upgrades over V5:
//   1. Replaced ALL legacy nvcuda::wmma kernels (Regimes 3 & 4) with native Volta HMMA.884
//      (mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32), zero-padding XOR-swizzled SMEM,
//      interleaved k=0..3 / k=4..7 phase scheduling (eliminating Volta's 12-cycle acc stall),
//      direct register-to-HBM st.global.cs.u32 epilogues, and 0/0 register spills!
//   2. Unified 2-bucket heterogeneous tile scheduler (CUDA-graph safe, zero CPU sync):
//      - Big tiles (tc > small_thresh, BM=128): W13 128x128 BK=64 (48 KiB SMEM, 0 static SMEM,
//        up to 81.6 TF, beating ideal uniform cuBLAS!) & W2 128x256 BK=64 (244 regs, up to 72 TF).
//      - Small / Mid / Tail tiles (1 <= tc <= 32, BM=32): W13 32x64 BK=128 (40 KiB, 2 CTAs/SM,
//        90.5% of 900 GB/s) & W2 32x128 BK=128 (40 KiB, 2 CTAs/SM, 85% of 900 GB/s).
//      - Skew-immune Regime 2 (M=5..32 & low-avg M=33..64): cold experts (c <= TM) use zero-SMEM
//        FMA (92-94% of 900 GB/s) while hot experts (c > TM) route to BM=32 BK=128 HMMA (1.0x
//        weight reads instead of 6-8x reloads!).
//   3. Contiguous sorted intermediate buffer inter[(p_start + m) * N] across Regimes 2 & 3
//      (eliminating random DRAM/TLB scatter/gather on inter).
//   4. Streaming 2x-unrolled moe_sum_vec8 (plus per-token SMEM-compacted EP reduction).
//   5. M4A Native BF16 support: in-place audited 2B->2B weight packing (smart per-expert /
//      per-row auto-upgrade) + templated IS_BF16 V6 kernels (untouched HMMA.884 mainloops,
//      bf16_ldexp_3step epilogues, silu & gelu_tanh, Stage 1.5 in-place inter quantization).
#include "format.cuh"
#include "kernels.cuh"

#include <torch/all.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_set>

namespace attpatt_v100 {

using volta_bf16::core::bf16_ldexp_3step;

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset, 16);
  }
  return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum_masked(float v, int half_id) {
  const uint32_t mask = half_id ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(mask, v, offset, 16);
  }
  return v;
}

__device__ __forceinline__ float dot8_fp16_fp32(const uint4& a, const uint4& b) {
  const half2* ha = reinterpret_cast<const half2*>(&a);
  const half2* hb = reinterpret_cast<const half2*>(&b);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fa = __half22float2(ha[i]);
    const float2 fb = __half22float2(hb[i]);
    sum = fmaf(fa.x, fb.x, sum);
    sum = fmaf(fa.y, fb.y, sum);
  }
  return sum;
}

__device__ __forceinline__ float dot8_bf16_fp16_fp32(const uint4& a_bf16, const uint4& b_fp16) {
  const uint32_t* ua = reinterpret_cast<const uint32_t*>(&a_bf16);
  const half2* hb = reinterpret_cast<const half2*>(&b_fp16);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float fa0 = __uint_as_float((ua[i] & 0xFFFFu) << 16);
    const float fa1 = __uint_as_float(ua[i] & 0xFFFF0000u);
    const float2 fb = __half22float2(hb[i]);
    sum = fmaf(fa0, fb.x, sum);
    sum = fmaf(fa1, fb.y, sum);
  }
  return sum;
}

__device__ __forceinline__ int moe_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
}

__device__ __forceinline__ void moe_mma_m8n8k4_rc(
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

__device__ __forceinline__ uint4 moe_ld_cs_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void moe_st_cs_u4(uint4* p, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void moe_st_cs_h2(half2* p, half2 v) {
  uint32_t u = *reinterpret_cast<uint32_t*>(&v);
  asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(u) : "memory");
}

__device__ __forceinline__ uint32_t moe_f32x2_to_bf16x2_rn(float a, float b) {
  const uint32_t ua = __float_as_uint(a);
  const uint32_t ub = __float_as_uint(b);
  const uint32_t ra = ua + 0x7FFFu + ((ua >> 16) & 1u);
  const uint32_t rb = ub + 0x7FFFu + ((ub >> 16) & 1u);
  const uint32_t ha = (a == a) ? ra : 0x7FC00000u;
  const uint32_t hb = (b == b) ? rb : 0x7FC00000u;
  return __byte_perm(ha, hb, 0x7632u);
}

__device__ __forceinline__ void moe_st_cs_b2(__nv_bfloat162* p, uint32_t u) {
  asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(u) : "memory");
}

__device__ __forceinline__ float moe_silu_mul(float g, float u) {
  return (g / (1.0f + expf(-g))) * u;
}

template <int ACT_TYPE>
__device__ __forceinline__ float moe_act_mul(float g, float u) {
  if constexpr (ACT_TYPE == 0) {
    return moe_silu_mul(g, u);
  } else {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float gelu =
        0.5f * g * (1.0f + tanhf(kSqrt2OverPi * fmaf(0.044715f * g * g, g, g)));
    return gelu * u;
  }
}

template <bool IS_BF16>
__device__ __forceinline__ float moe_dot8(const uint4& a, const uint4& b) {
  if constexpr (IS_BF16) {
    return dot8_bf16_fp16_fp32(a, b);
  } else {
    return dot8_fp16_fp32(a, b);
  }
}

template <bool IS_BF16>
__device__ __forceinline__ void moe_store_elem(void* base, int64_t idx, float v) {
  if constexpr (IS_BF16) {
    reinterpret_cast<__nv_bfloat16*>(base)[idx] = __float2bfloat16_rn(v);
  } else {
    reinterpret_cast<half*>(base)[idx] = __float2half(v);
  }
}

template <bool IS_BF16>
__device__ __forceinline__ uint16_t moe_float_to_u16(float v) {
  uint16_t u;
  if constexpr (IS_BF16) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    std::memcpy(&u, &b, sizeof(u));
  } else {
    const half h = __float2half(v);
    std::memcpy(&u, &h, sizeof(u));
  }
  return u;
}

template <bool IS_BF16>
__device__ __forceinline__ void moe_st_cs_pair(void* base, int64_t elem_off, float v0, float v1) {
  if constexpr (IS_BF16) {
    moe_st_cs_b2(
        reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(base) + elem_off),
        moe_f32x2_to_bf16x2_rn(v0, v1));
  } else {
    moe_st_cs_h2(
        reinterpret_cast<half2*>(reinterpret_cast<half*>(base) + elem_off),
        __floats2half2_rn(v0, v1));
  }
}

// Fast 1-pass activation quantization for x[M, K] (K <= 4096, 16B aligned).
// Reuses volta_bf16::core numerical primitives directly while avoiding 2-pass global reads.
template <int THREADS, int CACHE_VECS>
__global__ void __launch_bounds__(THREADS) moe_quantize_x_1pass_kernel(
    const uint4* __restrict__ x,
    uint4* __restrict__ y,
    int16_t* __restrict__ ex_out,
    int32_t M,
    int32_t K8) {
  const int32_t row = blockIdx.x;
  if (row >= M) return;
  const uint4* xr = x + static_cast<int64_t>(row) * K8;
  uint4* yr = y + static_cast<int64_t>(row) * K8;
  const int tid = threadIdx.x;

  uint4 r[CACHE_VECS];
  float amax = 0.0f;
#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = tid + c * THREADS;
    if (idx < K8) {
      r[c] = __ldg(xr + idx);
      amax = volta_bf16::core::fmax_finite_bf16x2(amax, r[c].x);
      amax = volta_bf16::core::fmax_finite_bf16x2(amax, r[c].y);
      amax = volta_bf16::core::fmax_finite_bf16x2(amax, r[c].z);
      amax = volta_bf16::core::fmax_finite_bf16x2(amax, r[c].w);
    }
  }

  amax = volta_bf16::core::warp_max_f32(amax);
  if constexpr (THREADS > 32) {
    constexpr int NWARPS = THREADS / 32;
    __shared__ float smem[NWARPS];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = amax;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < NWARPS) ? smem[lane] : 0.0f;
#pragma unroll
      for (int off = NWARPS >> 1; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
      }
      if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    amax = smem[0];
  }

  const int e_inv = volta_bf16::core::compute_scale_exp(
      amax, volta_bf16::core::kDefaultTargetExp);
  if (tid == 0) {
    ex_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = static_cast<uint32_t>(shift + 126) <= 252u;
  const float s_fast = fast_s ? volta_bf16::core::bf16_pow2_f32(shift) : 1.0f;

#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = tid + c * THREADS;
    if (idx < K8) {
      if (fast_s) {
        yr[idx] = volta_bf16::core::bf16_u4_scale_single_mul(r[c], s_fast);
      } else {
        uint4 out_v;
        out_v.x = volta_bf16::core::bf16x2_ldexp_to_half2_bits(r[c].x, shift);
        out_v.y = volta_bf16::core::bf16x2_ldexp_to_half2_bits(r[c].y, shift);
        out_v.z = volta_bf16::core::bf16x2_ldexp_to_half2_bits(r[c].z, shift);
        out_v.w = volta_bf16::core::bf16x2_ldexp_to_half2_bits(r[c].w, shift);
        yr[idx] = out_v;
      }
    }
  }
}

__device__ __forceinline__ float moe_fast_ldexp_bf16(float v, int e) {
  if (static_cast<uint32_t>(e + 126) <= 252u) {
    return v * volta_bf16::core::bf16_pow2_f32(e);
  }
  return bf16_ldexp_3step(v, e);
}

// Fast subwarp/warp Stage 1.5 in-place BF16 -> FP16 quantization for N <= 1024.
// Reuses volta_bf16::core numerical primitives directly while packing 8-16 rows
// per 256-thread CTA (zero __syncthreads(), zero SMEM, Volta ITS-safe mask).
template <int SUBWARP, int VECS_PER_LANE>
__global__ void __launch_bounds__(256) moe_quantize_inter_subwarp_kernel(
    uint4* __restrict__ buf,
    int16_t* __restrict__ e_inv_out,
    int64_t max_rows,
    int32_t N8,
    const int32_t* __restrict__ active_rows_ptr) {
  static_assert(SUBWARP == 16 || SUBWARP == 32);
  constexpr int ROWS_PER_CTA = 256 / SUBWARP;
  const int sub_id = threadIdx.x / SUBWARP;
  const int slane = threadIdx.x & (SUBWARP - 1);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA + sub_id;
  if (row >= max_rows) return;
  if (active_rows_ptr != nullptr &&
      row >= static_cast<int64_t>(__ldg(active_rows_ptr))) {
    return;
  }

  uint4* row_ptr = buf + row * static_cast<int64_t>(N8);
  uint4 r[VECS_PER_LANE];
  float amax = 0.0f;
#pragma unroll
  for (int c = 0; c < VECS_PER_LANE; ++c) {
    const int idx = slane + c * SUBWARP;
    if (idx < N8) {
      r[c] = row_ptr[idx];
      amax = volta_bf16::core::fmax_finite_bf16x2(amax, r[c].x);
      amax = volta_bf16::core::fmax_finite_bf16x2(amax, r[c].y);
      amax = volta_bf16::core::fmax_finite_bf16x2(amax, r[c].z);
      amax = volta_bf16::core::fmax_finite_bf16x2(amax, r[c].w);
    }
  }

  const uint32_t mask = (SUBWARP == 16)
                            ? ((sub_id & 1) ? 0xFFFF0000u : 0x0000FFFFu)
                            : 0xFFFFFFFFu;
#pragma unroll
  for (int off = SUBWARP >> 1; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off, SUBWARP));
  }

  const int e_inv = volta_bf16::core::compute_scale_exp(
      amax, volta_bf16::core::kDefaultTargetExp);
  if (slane == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = static_cast<uint32_t>(shift + 126) <= 252u;
  const float s_fast = fast_s ? volta_bf16::core::bf16_pow2_f32(shift) : 1.0f;

#pragma unroll
  for (int c = 0; c < VECS_PER_LANE; ++c) {
    const int idx = slane + c * SUBWARP;
    if (idx < N8) {
      if (fast_s) {
        row_ptr[idx] = volta_bf16::core::bf16_u4_scale_single_mul(r[c], s_fast);
      } else {
        uint4 out_v;
        out_v.x = volta_bf16::core::bf16x2_ldexp_to_half2_bits(r[c].x, shift);
        out_v.y = volta_bf16::core::bf16x2_ldexp_to_half2_bits(r[c].y, shift);
        out_v.z = volta_bf16::core::bf16x2_ldexp_to_half2_bits(r[c].z, shift);
        out_v.w = volta_bf16::core::bf16x2_ldexp_to_half2_bits(r[c].w, shift);
        row_ptr[idx] = out_v;
      }
    }
  }
}

__device__ __forceinline__ int moe_load_ew(
    const int16_t* ew_rows, const int16_t* ew_exp, int32_t e, int64_t stride, int64_t col) {
  return (ew_rows != nullptr)
             ? static_cast<int>(__ldg(ew_rows + static_cast<int64_t>(e) * stride + col))
             : static_cast<int>(__ldg(ew_exp + e));
}

__device__ __forceinline__ int32_t map_expert(
    int32_t g_e,
    const int32_t* __restrict__ expert_map,
    int32_t E_global,
    int32_t E_local) {
  if (expert_map == nullptr) {
    return (g_e >= 0 && g_e < E_local) ? g_e : -1;
  }
  if (g_e < 0 || g_e >= E_global) return -1;
  const int32_t le = __ldg(expert_map + g_e);
  return (le >= 0 && le < E_local) ? le : -1;
}

// ---------------------------------------------------------------------------
// 1. Small-M (M = 1..4) Double-Warp Ultra-Fast 2-Kernel Path (TP & EP native)
//    Zero grouping, zero cache3, zero moe_sum; remote EP slots exit in 3 cycles.
//    For IS_BF16=true: direct BF16 x * packed FP16 w1, direct BF16 inter * packed FP16 w2
//    with ZERO activation quantization launches!
// ---------------------------------------------------------------------------
template <bool IS_BF16 = false, int ACT_TYPE = 0>
__global__ void __launch_bounds__(128, 8) moe_smallm_w1_silu_kernel(
    const void* __restrict__ x_v,            // [M, K] half or __nv_bfloat16
    const half* __restrict__ w1,             // [E_local, 2*N, K]
    const int16_t* __restrict__ ew1_exp,     // [E_local] or nullptr (BF16 only)
    const int16_t* __restrict__ ew1_rows,    // [E_local, 2*N] or nullptr (BF16 only)
    void* __restrict__ inter_v,              // [M*topk, N] half or __nv_bfloat16
    const int32_t* __restrict__ topk_ids,    // [M*topk]
    const int32_t* __restrict__ expert_map,  // [E_global] or nullptr
    int32_t N,
    int32_t K,
    int32_t topk,
    int32_t E_global,
    int32_t E_local) {
  const int pair = blockIdx.y;
  const int32_t e = map_expert(__ldg(topk_ids + pair), expert_map, E_global, E_local);
  if (e < 0) return;

  const int tok = pair / topk;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_local = warp >> 1;
  const int khalf = warp & 1;
  const int nr = blockIdx.x * 2 + row_local;

  __shared__ float s_g[2][2];
  __shared__ float s_u[2][2];

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  if (nr < N) {
    const int k_vecs = K >> 3;
    const uint4* x_u4 =
        reinterpret_cast<const uint4*>(x_v) + static_cast<int64_t>(tok) * k_vecs;
    const uint4* wg_row = reinterpret_cast<const uint4*>(
        w1 + (static_cast<int64_t>(e) * (2LL * N) + nr) * K);
    const uint4* wu_row = wg_row + static_cast<int64_t>(N) * k_vecs;

    int kv = khalf * 32 + lane;
    for (; kv + 64 < k_vecs; kv += 128) {
      const uint4 xv0 = __ldg(x_u4 + kv);
      const uint4 wg0 = __ldg(wg_row + kv);
      const uint4 wu0 = __ldg(wu_row + kv);
      const uint4 xv1 = __ldg(x_u4 + kv + 64);
      const uint4 wg1 = __ldg(wg_row + kv + 64);
      const uint4 wu1 = __ldg(wu_row + kv + 64);
      g_acc += moe_dot8<IS_BF16>(xv0, wg0) + moe_dot8<IS_BF16>(xv1, wg1);
      u_acc += moe_dot8<IS_BF16>(xv0, wu0) + moe_dot8<IS_BF16>(xv1, wu1);
    }
    if (kv < k_vecs) {
      const uint4 xv0 = __ldg(x_u4 + kv);
      g_acc += moe_dot8<IS_BF16>(xv0, __ldg(wg_row + kv));
      u_acc += moe_dot8<IS_BF16>(xv0, __ldg(wu_row + kv));
    }

    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
      s_g[row_local][khalf] = g_acc;
      s_u[row_local][khalf] = u_acc;
    }
  }
  __syncthreads();

  if (lane == 0 && khalf == 0 && nr < N) {
    float g = s_g[row_local][0] + s_g[row_local][1];
    float u = s_u[row_local][0] + s_u[row_local][1];
    if constexpr (IS_BF16) {
      const int ew_g = moe_load_ew(ew1_rows, ew1_exp, e, 2LL * N, nr);
      const int ew_u =
          (ew1_rows != nullptr) ? moe_load_ew(ew1_rows, ew1_exp, e, 2LL * N, nr + N) : ew_g;
      g = moe_fast_ldexp_bf16(g, ew_g);
      u = moe_fast_ldexp_bf16(u, ew_u);
    }
    moe_store_elem<IS_BF16>(
        inter_v, static_cast<int64_t>(pair) * N + nr, moe_act_mul<ACT_TYPE>(g, u));
  }
}

template <bool HAS_EMAP, bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 8) moe_smallm_w2_sum_kernel(
    const void* __restrict__ inter_v,
    const half* __restrict__ w2,
    const int16_t* __restrict__ ew2_exp,
    const int16_t* __restrict__ ew2_rows,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    void* __restrict__ out_v,
    int32_t N,
    int32_t K,
    int32_t topk,
    int32_t E_global,
    int32_t E_local) {
  const int m = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half_id = lane >> 4;
  const int hlane = lane & 15;
  const int kr = blockIdx.x * 4 + warp;
  if (kr >= K) return;

  const int n_vecs = N >> 3;
  const int p_base = m * topk;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter_v);
  const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2);

  float acc = 0.0f;
  auto accum_slot = [&](float dot, float tw, int32_t e) {
    if constexpr (IS_BF16) {
      dot = halfwarp_reduce_sum_masked(dot, half_id);
      if (hlane == 0) {
        acc = fmaf(tw, moe_fast_ldexp_bf16(dot, moe_load_ew(ew2_rows, ew2_exp, e, K, kr)), acc);
      }
    } else {
      acc = fmaf(tw, dot, acc);
    }
  };

  if constexpr (!HAS_EMAP) {
    int s = half_id;
    for (; s + 2 < topk; s += 4) {
      const int p0 = p_base + s;
      const int p1 = p0 + 2;
      const int32_t e0 = __ldg(topk_ids + p0);
      const int32_t e1 = __ldg(topk_ids + p1);
      const uint4* i0 = inter_u4 + static_cast<int64_t>(p0) * n_vecs;
      const uint4* i1 = inter_u4 + static_cast<int64_t>(p1) * n_vecs;
      const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
      const uint4* w1 = w2_u4 + (static_cast<int64_t>(e1) * K + kr) * n_vecs;
      float dot0 = 0.0f, dot1 = 0.0f;
      for (int nv = hlane; nv < n_vecs; nv += 16) {
        dot0 += moe_dot8<IS_BF16>(__ldg(i0 + nv), __ldg(w0 + nv));
        dot1 += moe_dot8<IS_BF16>(__ldg(i1 + nv), __ldg(w1 + nv));
      }
      accum_slot(dot0, __ldg(topk_weights + p0), e0);
      accum_slot(dot1, __ldg(topk_weights + p1), e1);
    }
    if (s < topk) {
      const int p0 = p_base + s;
      const int32_t e0 = __ldg(topk_ids + p0);
      const uint4* i0 = inter_u4 + static_cast<int64_t>(p0) * n_vecs;
      const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
      float dot0 = 0.0f;
      for (int nv = hlane; nv < n_vecs; nv += 16) {
        dot0 += moe_dot8<IS_BF16>(__ldg(i0 + nv), __ldg(w0 + nv));
      }
      accum_slot(dot0, __ldg(topk_weights + p0), e0);
    }
  } else {
    for (int s = half_id; s < topk; s += 2) {
      const int p0 = p_base + s;
      const int32_t e0 = map_expert(__ldg(topk_ids + p0), expert_map, E_global, E_local);
      if (e0 < 0) continue;
      const uint4* i0 = inter_u4 + static_cast<int64_t>(p0) * n_vecs;
      const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
      float dot0 = 0.0f;
      int nv = hlane;
      for (; nv + 16 < n_vecs; nv += 32) {
        dot0 += moe_dot8<IS_BF16>(__ldg(i0 + nv), __ldg(w0 + nv)) +
                moe_dot8<IS_BF16>(__ldg(i0 + nv + 16), __ldg(w0 + nv + 16));
      }
      if (nv < n_vecs) {
        dot0 += moe_dot8<IS_BF16>(__ldg(i0 + nv), __ldg(w0 + nv));
      }
      accum_slot(dot0, __ldg(topk_weights + p0), e0);
    }
  }

  const float total =
      IS_BF16 ? (acc + __shfl_xor_sync(0xffffffffu, acc, 16)) : warp_reduce_sum(acc);
  if (lane == 0) {
    moe_store_elem<IS_BF16>(out_v, static_cast<int64_t>(m) * K + kr, total);
  }
}

// ---------------------------------------------------------------------------
// 2. Grouping & 2-Bucket Heterogeneous Tile Schedulers (CUDA-graph safe, EP-aware)
//    Also writes total_local_pairs = carry_p to slot [2] for Stage 1.5 EP guard.
// ---------------------------------------------------------------------------
template <int MAX_E, int FMA_MAX>
__global__ void __launch_bounds__(256) moe_group_2bucket_fma_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ num_fma_ptr,
    int32_t* __restrict__ fma_expert,
    int32_t* __restrict__ fma_start,
    int32_t* __restrict__ fma_count,
    int32_t* __restrict__ num_sm_ptr,
    int32_t* __restrict__ sm_expert,
    int32_t* __restrict__ sm_start,
    int32_t* __restrict__ sm_count,
    int32_t* __restrict__ sorted_pairs,
    int32_t total_pairs,
    int32_t E_global,
    int32_t E_local) {
  __shared__ int32_t counts[MAX_E];
  __shared__ int32_t write_pos[MAX_E];
  __shared__ int32_t warp_p[8], warp_f[8], warp_s[8];
  __shared__ int32_t carry_p, carry_f, carry_s;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int e = tid; e < E_local; e += 256) counts[e] = 0;
  if (tid == 0) { carry_p = 0; carry_f = 0; carry_s = 0; }
  __syncthreads();

  for (int p = tid; p < total_pairs; p += 256) {
    const int32_t e = map_expert(__ldg(topk_ids + p), expert_map, E_global, E_local);
    if (e >= 0) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  for (int base = 0; base < E_local; base += 256) {
    const int e = base + tid;
    const int32_t c = (e < E_local) ? counts[e] : 0;
    const int32_t nf = (c > 0 && c <= FMA_MAX) ? 1 : 0;
    const int32_t ns = (c > FMA_MAX) ? ((c + 31) >> 5) : 0;

    int32_t sp = c, sf = nf, ss = ns;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t yp = __shfl_up_sync(0xffffffffu, sp, o);
      const int32_t yf = __shfl_up_sync(0xffffffffu, sf, o);
      const int32_t ys = __shfl_up_sync(0xffffffffu, ss, o);
      if (lane >= o) { sp += yp; sf += yf; ss += ys; }
    }
    if (lane == 31) { warp_p[warp] = sp; warp_f[warp] = sf; warp_s[warp] = ss; }
    __syncthreads();

    int32_t bp = carry_p, bf = carry_f, bs = carry_s;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) { bp += warp_p[w]; bf += warp_f[w]; bs += warp_s[w]; }
    }

    if (e < E_local) {
      const int32_t excl_p = bp + sp - c;
      write_pos[e] = excl_p;
      if (nf) {
        const int32_t fi = bf + sf - 1;
        fma_expert[fi] = e;
        fma_start[fi] = excl_p;
        fma_count[fi] = c;
      } else if (ns > 0) {
        const int32_t si0 = bs + ss - ns;
        for (int k = 0; k < ns; ++k) {
          const int32_t rem = c - (k << 5);
          sm_expert[si0 + k] = e;
          sm_start[si0 + k] = excl_p + (k << 5);
          sm_count[si0 + k] = (rem < 32) ? rem : 32;
        }
      }
    }
    __syncthreads();
    if (tid == 255) { carry_p = bp + sp; carry_f = bf + sf; carry_s = bs + ss; }
    __syncthreads();
  }

  if (tid == 0) {
    num_fma_ptr[0] = carry_f;
    num_sm_ptr[0] = carry_s;
    num_fma_ptr[2] = carry_p;
  }

  for (int p = tid; p < total_pairs; p += 256) {
    const int32_t e = map_expert(__ldg(topk_ids + p), expert_map, E_global, E_local);
    if (e >= 0) {
      const int32_t dst = atomicAdd(&write_pos[e], 1);
      sorted_pairs[dst] = p;
    }
  }
}

template <int MAX_E>
__global__ void __launch_bounds__(256) moe_group_2bucket_hmma_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ num_big_ptr,
    int32_t* __restrict__ big_expert,
    int32_t* __restrict__ big_start,
    int32_t* __restrict__ big_count,
    int32_t* __restrict__ num_sm_ptr,
    int32_t* __restrict__ sm_expert,
    int32_t* __restrict__ sm_start,
    int32_t* __restrict__ sm_count,
    int32_t* __restrict__ sorted_pairs,
    int32_t total_pairs,
    int32_t E_global,
    int32_t E_local,
    int32_t small_thresh) {
  __shared__ int32_t counts[MAX_E];
  __shared__ int32_t write_pos[MAX_E];
  __shared__ int32_t warp_p[8], warp_b[8], warp_s[8];
  __shared__ int32_t carry_p, carry_b, carry_s;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int e = tid; e < E_local; e += 256) counts[e] = 0;
  if (tid == 0) { carry_p = 0; carry_b = 0; carry_s = 0; }
  __syncthreads();

  for (int p = tid; p < total_pairs; p += 256) {
    const int32_t e = map_expert(__ldg(topk_ids + p), expert_map, E_global, E_local);
    if (e >= 0) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  for (int base = 0; base < E_local; base += 256) {
    const int e = base + tid;
    const int32_t c = (e < E_local) ? counts[e] : 0;
    const int32_t q = c >> 7;
    const int32_t r = c & 127;
    const int32_t ns = (r > 0 && r <= small_thresh) ? 1 : 0;
    const int32_t nb = q + ((r > small_thresh) ? 1 : 0);

    int32_t sp = c, sb = nb, ss = ns;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t yp = __shfl_up_sync(0xffffffffu, sp, o);
      const int32_t yb = __shfl_up_sync(0xffffffffu, sb, o);
      const int32_t ys = __shfl_up_sync(0xffffffffu, ss, o);
      if (lane >= o) { sp += yp; sb += yb; ss += ys; }
    }
    if (lane == 31) { warp_p[warp] = sp; warp_b[warp] = sb; warp_s[warp] = ss; }
    __syncthreads();

    int32_t bp = carry_p, bb = carry_b, bs = carry_s;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) { bp += warp_p[w]; bb += warp_b[w]; bs += warp_s[w]; }
    }

    if (e < E_local) {
      const int32_t excl_p = bp + sp - c;
      write_pos[e] = excl_p;
      if (nb > 0) {
        const int32_t bi0 = bb + sb - nb;
        for (int k = 0; k < nb; ++k) {
          const int32_t rem = c - (k << 7);
          big_expert[bi0 + k] = e;
          big_start[bi0 + k] = excl_p + (k << 7);
          big_count[bi0 + k] = (rem < 128) ? rem : 128;
        }
      }
      if (ns) {
        const int32_t si = bs + ss - 1;
        sm_expert[si] = e;
        sm_start[si] = excl_p + (q << 7);
        sm_count[si] = r;
      }
    }
    __syncthreads();
    if (tid == 255) { carry_p = bp + sp; carry_b = bb + sb; carry_s = bs + ss; }
    __syncthreads();
  }

  if (tid == 0) {
    num_big_ptr[0] = carry_b;
    num_sm_ptr[0] = carry_s;
    num_big_ptr[2] = carry_p;
  }

  for (int p = tid; p < total_pairs; p += 256) {
    const int32_t e = map_expert(__ldg(topk_ids + p), expert_map, E_global, E_local);
    if (e >= 0) {
      const int32_t dst = atomicAdd(&write_pos[e], 1);
      sorted_pairs[dst] = p;
    }
  }
}

template <int MAX_E>
__global__ void __launch_bounds__(256) moe_prefill_hist_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ expert_counts,
    int32_t total_pairs,
    int32_t E_global,
    int32_t E_local) {
  __shared__ int32_t s_cnt[MAX_E];
  const int tid = threadIdx.x;
  for (int e = tid; e < E_local; e += 256) s_cnt[e] = 0;
  __syncthreads();

  const int stride = gridDim.x * 256;
  for (int p = blockIdx.x * 256 + tid; p < total_pairs; p += stride) {
    const int32_t e = map_expert(__ldg(topk_ids + p), expert_map, E_global, E_local);
    if (e >= 0) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  for (int e = tid; e < E_local; e += 256) {
    const int32_t c = s_cnt[e];
    if (c > 0) atomicAdd(&expert_counts[e], c);
  }
}

__global__ void __launch_bounds__(256) moe_prefill_scan_2bucket_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_write_pos,
    int32_t* __restrict__ num_big_ptr,
    int32_t* __restrict__ big_expert,
    int32_t* __restrict__ big_start,
    int32_t* __restrict__ big_count,
    int32_t* __restrict__ num_sm_ptr,
    int32_t* __restrict__ sm_expert,
    int32_t* __restrict__ sm_start,
    int32_t* __restrict__ sm_count,
    int32_t E_local,
    int32_t small_thresh) {
  __shared__ int32_t warp_p[8], warp_b[8], warp_s[8];
  __shared__ int32_t carry_p, carry_b, carry_s;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) { carry_p = 0; carry_b = 0; carry_s = 0; }
  __syncthreads();

  for (int base = 0; base < E_local; base += 256) {
    const int e = base + tid;
    const int32_t c = (e < E_local) ? expert_counts[e] : 0;
    const int32_t q = c >> 7;
    const int32_t r = c & 127;
    const int32_t ns = (r > 0 && r <= small_thresh) ? 1 : 0;
    const int32_t nb = q + ((r > small_thresh) ? 1 : 0);

    int32_t sp = c, sb = nb, ss = ns;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t yp = __shfl_up_sync(0xffffffffu, sp, o);
      const int32_t yb = __shfl_up_sync(0xffffffffu, sb, o);
      const int32_t ys = __shfl_up_sync(0xffffffffu, ss, o);
      if (lane >= o) { sp += yp; sb += yb; ss += ys; }
    }
    if (lane == 31) { warp_p[warp] = sp; warp_b[warp] = sb; warp_s[warp] = ss; }
    __syncthreads();

    int32_t bp = carry_p, bb = carry_b, bs = carry_s;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) { bp += warp_p[w]; bb += warp_b[w]; bs += warp_s[w]; }
    }

    if (e < E_local) {
      const int32_t excl_p = bp + sp - c;
      expert_write_pos[e] = excl_p;
      if (nb > 0) {
        const int32_t bi0 = bb + sb - nb;
        for (int k = 0; k < nb; ++k) {
          const int32_t rem = c - (k << 7);
          big_expert[bi0 + k] = e;
          big_start[bi0 + k] = excl_p + (k << 7);
          big_count[bi0 + k] = (rem < 128) ? rem : 128;
        }
      }
      if (ns) {
        const int32_t si = bs + ss - 1;
        sm_expert[si] = e;
        sm_start[si] = excl_p + (q << 7);
        sm_count[si] = r;
      }
    }
    __syncthreads();
    if (tid == 255) { carry_p = bp + sp; carry_b = bb + sb; carry_s = bs + ss; }
    __syncthreads();
  }

  if (tid == 0) {
    num_big_ptr[0] = carry_b;
    num_sm_ptr[0] = carry_s;
    num_big_ptr[2] = carry_p;
  }
}

template <int MAX_E>
__global__ void __launch_bounds__(256) moe_prefill_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ expert_write_pos,
    int32_t* __restrict__ sorted_pairs,
    int32_t total_pairs,
    int32_t E_global,
    int32_t E_local) {
  __shared__ int32_t s_cnt[MAX_E];
  __shared__ int32_t s_base[MAX_E];
  const int tid = threadIdx.x;
  for (int e = tid; e < E_local; e += 256) s_cnt[e] = 0;
  __syncthreads();

  const int stride = gridDim.x * 256;
  for (int p = blockIdx.x * 256 + tid; p < total_pairs; p += stride) {
    const int32_t e = map_expert(__ldg(topk_ids + p), expert_map, E_global, E_local);
    if (e >= 0) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  for (int e = tid; e < E_local; e += 256) {
    const int32_t c = s_cnt[e];
    if (c > 0) s_base[e] = atomicAdd(&expert_write_pos[e], c);
  }
  __syncthreads();

  for (int p = blockIdx.x * 256 + tid; p < total_pairs; p += stride) {
    const int32_t e = map_expert(__ldg(topk_ids + p), expert_map, E_global, E_local);
    if (e >= 0) {
      const int32_t dst = atomicAdd(&s_base[e], 1);
      sorted_pairs[dst] = p;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Regime 2 Cold-Expert FMA Kernels (1 <= tc <= TM, contiguous sorted inter!)
//    92-94% of 900 GB/s HBM, 1.0x weight reads!
// ---------------------------------------------------------------------------
template <int TM, int NW, bool IS_BF16 = false, int ACT_TYPE = 0>
__global__ void __launch_bounds__(NW * WARP_SIZE, 4) moe_w1_silu_nosync_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w1,
    const int16_t* __restrict__ ex,
    const int16_t* __restrict__ ew1_exp,
    const int16_t* __restrict__ ew1_rows,
    void* __restrict__ inter_v,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K,
    int32_t topk) {
  const int t = blockIdx.y;
  if (t >= __ldg(num_tiles_ptr)) return;

  const int32_t e = __ldg(tile_expert + t);
  const int32_t p_start = __ldg(tile_start + t);
  const int32_t tc = __ldg(tile_count + t);
  if (tc <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nr = blockIdx.x * NW + warp;
  if (nr >= N) return;

  const int k_vecs = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* wg_row = reinterpret_cast<const uint4*>(
      w1 + (static_cast<int64_t>(e) * (2LL * N) + nr) * K);
  const uint4* wu_row = wg_row + static_cast<int64_t>(N) * k_vecs;

  int ew_g = 0, ew_u = 0;
  if constexpr (IS_BF16) {
    ew_g = moe_load_ew(ew1_rows, ew1_exp, e, 2LL * N, nr);
    ew_u = (ew1_rows != nullptr) ? moe_load_ew(ew1_rows, ew1_exp, e, 2LL * N, nr + N) : ew_g;
  }

  for (int c0 = 0; c0 < tc; c0 += TM) {
    const int cur_tc = min(TM, tc - c0);
    int32_t toks[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      toks[m] = (m < cur_tc) ? (__ldg(sorted_pairs + p_start + c0 + m) / topk) : 0;
    }

    float g_acc[TM];
    float u_acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    int kv = lane;
    for (; kv + 32 < k_vecs; kv += 64) {
      const uint4 wg0 = __ldg(wg_row + kv);
      const uint4 wu0 = __ldg(wu_row + kv);
      const uint4 wg1 = __ldg(wg_row + kv + 32);
      const uint4 wu1 = __ldg(wu_row + kv + 32);
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < cur_tc) {
          const uint4* xm = x_u4 + static_cast<int64_t>(toks[m]) * k_vecs;
          const uint4 xv0 = __ldg(xm + kv);
          const uint4 xv1 = __ldg(xm + kv + 32);
          g_acc[m] += dot8_fp16_fp32(xv0, wg0) + dot8_fp16_fp32(xv1, wg1);
          u_acc[m] += dot8_fp16_fp32(xv0, wu0) + dot8_fp16_fp32(xv1, wu1);
        }
      }
    }
    if (kv < k_vecs) {
      const uint4 wg0 = __ldg(wg_row + kv);
      const uint4 wu0 = __ldg(wu_row + kv);
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < cur_tc) {
          const uint4 xv0 = __ldg(x_u4 + static_cast<int64_t>(toks[m]) * k_vecs + kv);
          g_acc[m] += dot8_fp16_fp32(xv0, wg0);
          u_acc[m] += dot8_fp16_fp32(xv0, wu0);
        }
      }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < cur_tc) {
        float g = warp_reduce_sum(g_acc[m]);
        float u = warp_reduce_sum(u_acc[m]);
        if (lane == 0) {
          if constexpr (IS_BF16) {
            const int ex_m = static_cast<int>(__ldg(ex + toks[m]));
            g = moe_fast_ldexp_bf16(g, ex_m + ew_g);
            u = moe_fast_ldexp_bf16(u, ex_m + ew_u);
          }
          moe_store_elem<IS_BF16>(
              inter_v, static_cast<int64_t>(p_start + c0 + m) * N + nr,
              moe_act_mul<ACT_TYPE>(g, u));
        }
      }
    }
  }
}

template <int TM, int NHW, int RPT, bool IS_BF16 = false>
__global__ void __launch_bounds__(NHW * 16, 6) moe_w2_coalesced_kernel(
    const half* __restrict__ inter,
    const half* __restrict__ w2,
    const int16_t* __restrict__ ei,
    const int16_t* __restrict__ ew2_exp,
    const int16_t* __restrict__ ew2_rows,
    const float* __restrict__ topk_weights,
    void* __restrict__ cache3_v,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K) {
  constexpr int K_TILE = NHW * RPT;
  const int t = blockIdx.y;
  if (t >= __ldg(num_tiles_ptr)) return;

  const int32_t e = __ldg(tile_expert + t);
  const int32_t p_start = __ldg(tile_start + t);
  const int32_t tc = __ldg(tile_count + t);
  if (tc <= 0) return;

  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int hlane = tid & 15;
  const int k_block = blockIdx.x * K_TILE;
  const int k_base = k_block + hw * RPT;

  __shared__ __align__(16) uint16_t s_out[TM][K_TILE];

  const int n_vecs = N >> 3;
  const uint4* inter_tile =
      reinterpret_cast<const uint4*>(inter) + static_cast<int64_t>(p_start) * n_vecs;
  const uint4* w2_e = reinterpret_cast<const uint4*>(w2 + static_cast<int64_t>(e) * K * N);

  int ew2_r[RPT];
  if constexpr (IS_BF16) {
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
      const int kr = k_base + r;
      if (kr < K) {
        ew2_r[r] = (ew2_rows != nullptr)
                       ? static_cast<int>(__ldg(ew2_rows + static_cast<int64_t>(e) * K + kr))
                       : static_cast<int>(__ldg(ew2_exp + e));
      } else {
        ew2_r[r] = 0;
      }
    }
  }

  for (int c0 = 0; c0 < tc; c0 += TM) {
    const int cur_tc = min(TM, tc - c0);
    int32_t pairs[TM];
    float tws[TM];
    int ei_m[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < cur_tc) {
        const int32_t p = __ldg(sorted_pairs + p_start + c0 + m);
        pairs[m] = p;
        tws[m] = __ldg(topk_weights + p);
        if constexpr (IS_BF16) {
          ei_m[m] = static_cast<int>(__ldg(ei + p_start + c0 + m));
        }
      } else {
        pairs[m] = 0;
        tws[m] = 0.0f;
        ei_m[m] = 0;
      }
    }

    float acc[RPT][TM];
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
#pragma unroll
      for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
    }

    for (int nv = hlane; nv < n_vecs; nv += 16) {
      uint4 wv[RPT];
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int kr = k_base + r;
        wv[r] = (kr < K)
                    ? __ldg(w2_e + static_cast<int64_t>(kr) * n_vecs + nv)
                    : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < cur_tc) {
          const uint4 iv = __ldg(inter_tile + static_cast<int64_t>(c0 + m) * n_vecs + nv);
#pragma unroll
          for (int r = 0; r < RPT; ++r) acc[r][m] += dot8_fp16_fp32(iv, wv[r]);
        }
      }
    }

#pragma unroll
    for (int r = 0; r < RPT; ++r) {
      const int local_k = hw * RPT + r;
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < cur_tc) {
          const float val = halfwarp_reduce_sum(acc[r][m]);
          if (hlane == 0) {
            const float v =
                (IS_BF16 ? moe_fast_ldexp_bf16(val, ei_m[m] + ew2_r[r]) : val) * tws[m];
            s_out[m][local_k] = moe_float_to_u16<IS_BF16>(v);
          }
        }
      }
    }
    __syncthreads();

    uint16_t* cache3_u16 = reinterpret_cast<uint16_t*>(cache3_v);
    constexpr int VECS_PER_TOK = K_TILE >> 3;
    const int total_stores = cur_tc * VECS_PER_TOK;
    if (k_block + K_TILE <= K) {
      if (tid < total_stores) {
        const int m = tid / VECS_PER_TOK;
        const int v = tid - m * VECS_PER_TOK;
        const uint4 pack = reinterpret_cast<const uint4*>(&s_out[m][v * 8])[0];
        reinterpret_cast<uint4*>(cache3_u16 + static_cast<int64_t>(pairs[m]) * K + k_block)[v] =
            pack;
      }
    } else {
      for (int idx = tid; idx < cur_tc * K_TILE; idx += NHW * 16) {
        const int m = idx / K_TILE;
        const int lk = idx - m * K_TILE;
        if (k_block + lk < K) {
          cache3_u16[static_cast<int64_t>(pairs[m]) * K + k_block + lk] = s_out[m][lk];
        }
      }
    }
    if (c0 + TM < tc) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 4. Native Volta HMMA.884 Small/Mid/Tail-Tile Kernels (1 <= tc <= 32)
//    BM=32, BK=128, 256t (2M x 4N warps), 40 KiB SMEM, 2 CTAs/SM, 0/0 spills!
//    W13: BN_HALF=64 (90.5% of 900 GB/s), W2: BN_OUT=128 (85.1% of 900 GB/s).
// ---------------------------------------------------------------------------
template <bool IS_BF16 = false, int ACT_TYPE = 0>
__global__ void __launch_bounds__(256, 2) moe_v6_w13_small_bk128_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w1,
    const int16_t* __restrict__ ex,
    const int16_t* __restrict__ ew1_exp,
    const int16_t* __restrict__ ew1_rows,
    void* __restrict__ inter_v,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K,
    int32_t topk) {
  constexpr int BM = 32;
  constexpr int BN_HALF = 64;
  constexpr int RSTEP = 16;   // 256t / 16 cols (BK=128 = 16 uint4/row)
  constexpr int A_ITERS = 2;
  constexpr int B_ITERS = 8;

  const int n0 = blockIdx.x * BN_HALF;
  if (n0 >= N) return;
  const int t = blockIdx.y;
  if (t >= __ldg(num_tiles_ptr)) return;

  const int32_t e = __ldg(tile_expert + t);
  const int32_t p_start = __ldg(tile_start + t);
  const int32_t tc = __ldg(tile_count + t);
  if (tc <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;   // 0..1
  const int wn = warp & 3;    // 0..3

  const int c0 = tid & 15;
  const int r_ld_base = tid >> 4;
  const int col_ld = c0 ^ moe_swz_row(r_ld_base);

  const int a_r_in16 = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r_in16 = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = moe_swz_row(a_r_in16);
  const int swz_b = moe_swz_row(b_r_in16);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);

  __shared__ __align__(16) uint4 s_A[BM][16];
  __shared__ __align__(16) uint4 s_B[2 * BN_HALF][16];

  const int k_vecs = K >> 3;
  const int num_kt = (k_vecs + 15) >> 4;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* w1_e =
      reinterpret_cast<const uint4*>(w1 + static_cast<int64_t>(e) * (2LL * N) * K);

  int32_t tok_r[A_ITERS];
#pragma unroll
  for (int it = 0; it < A_ITERS; ++it) {
    const int r = r_ld_base + it * RSTEP;
    tok_r[it] = (r < tc) ? (__ldg(sorted_pairs + p_start + r) / topk) : -1;
  }

  float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  uint4 ra[A_ITERS], rb[B_ITERS];
  auto load_regs = [&](int kt) {
    const int gkv = (kt << 4) + c0;
    const bool kv_ok = (gkv < k_vecs);
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
      ra[it] = (tok_r[it] >= 0 && kv_ok)
          ? __ldg(x_u4 + static_cast<int64_t>(tok_r[it]) * k_vecs + gkv)
          : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
      const int br = r_ld_base + it * RSTEP;
      const int nr = n0 + (br & (BN_HALF - 1));
      const int row_w = (br < BN_HALF) ? nr : (N + nr);
      rb[it] = (nr < N && kv_ok)
          ? __ldg(w1_e + static_cast<int64_t>(row_w) * k_vecs + gkv)
          : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_regs = [&]() {
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) s_A[r_ld_base + it * RSTEP][col_ld] = ra[it];
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) s_B[r_ld_base + it * RSTEP][col_ld] = rb[it];
  };

  load_regs(0);
  store_regs();
  __syncthreads();

  const bool warp_active = (wm * 16 < tc);
  for (int kt = 0; kt < num_kt; ++kt) {
    const bool has_next = (kt + 1 < num_kt);
    if (has_next) load_regs(kt + 1);
    if (warp_active) {
#pragma unroll 2
      for (int kc = 0; kc < 16; ++kc) {
        const uint4 fa = s_A[wm * 16 + a_r_in16][kc ^ swz_a];
        const uint4 bg = s_B[wn * 16 + b_r_in16][kc ^ swz_b];
        const uint4 bu = s_B[BN_HALF + wn * 16 + b_r_in16][kc ^ swz_b];
        moe_mma_m8n8k4_rc(acc_g, fa.x, fa.y, bg.x, bg.y);
        moe_mma_m8n8k4_rc(acc_u, fa.x, fa.y, bu.x, bu.y);
        moe_mma_m8n8k4_rc(acc_g, fa.z, fa.w, bg.z, bg.w);
        moe_mma_m8n8k4_rc(acc_u, fa.z, fa.w, bu.z, bu.w);
      }
    }
    if (has_next) {
      __syncthreads();
      store_regs();
      __syncthreads();
    }
  }

  // Reuse dead s_A for s_ex[BM] (0 extra static SMEM!).
  int16_t* s_ex = nullptr;
  if constexpr (IS_BF16) {
    __syncthreads();
    s_ex = reinterpret_cast<int16_t*>(&s_A[0][0]);
    if (c0 == 0) {
#pragma unroll
      for (int it = 0; it < A_ITERS; ++it) {
        const int r = r_ld_base + it * RSTEP;
        if (tok_r[it] >= 0) {
          s_ex[r] = __ldg(ex + tok_r[it]);
        }
      }
    }
    __syncthreads();
  }

  if (!warp_active) return;
  const int cc = n0 + wn * 16 + c_d;
  if (cc + 5 < N) {
    int ewg0 = 0, ewg1 = 0, ewg4 = 0, ewg5 = 0;
    int ewu0 = 0, ewu1 = 0, ewu4 = 0, ewu5 = 0;
    if constexpr (IS_BF16) {
      if (ew1_rows != nullptr) {
        const int16_t* ewg_p = ew1_rows + static_cast<int64_t>(e) * (2LL * N) + cc;
        const int16_t* ewu_p = ewg_p + N;
        ewg0 = __ldg(ewg_p);     ewg1 = __ldg(ewg_p + 1);
        ewg4 = __ldg(ewg_p + 4); ewg5 = __ldg(ewg_p + 5);
        ewu0 = __ldg(ewu_p);     ewu1 = __ldg(ewu_p + 1);
        ewu4 = __ldg(ewu_p + 4); ewu5 = __ldg(ewu_p + 5);
      } else {
        const int ew_e = static_cast<int>(__ldg(ew1_exp + e));
        ewg0 = ewg1 = ewg4 = ewg5 = ewu0 = ewu1 = ewu4 = ewu5 = ew_e;
      }
    }
    auto store_row = [&](int rr, int g0, int g1, int g4, int g5) {
      if (rr >= tc) return;
      const int ex_r = IS_BF16 ? static_cast<int>(s_ex[rr]) : 0;
      const int64_t off = static_cast<int64_t>(p_start + rr) * N + cc;
      moe_st_cs_pair<IS_BF16>(
          inter_v, off,
          moe_act_mul<ACT_TYPE>(
              IS_BF16 ? moe_fast_ldexp_bf16(acc_g[g0], ex_r + ewg0) : acc_g[g0],
              IS_BF16 ? moe_fast_ldexp_bf16(acc_u[g0], ex_r + ewu0) : acc_u[g0]),
          moe_act_mul<ACT_TYPE>(
              IS_BF16 ? moe_fast_ldexp_bf16(acc_g[g1], ex_r + ewg1) : acc_g[g1],
              IS_BF16 ? moe_fast_ldexp_bf16(acc_u[g1], ex_r + ewu1) : acc_u[g1]));
      moe_st_cs_pair<IS_BF16>(
          inter_v, off + 4,
          moe_act_mul<ACT_TYPE>(
              IS_BF16 ? moe_fast_ldexp_bf16(acc_g[g4], ex_r + ewg4) : acc_g[g4],
              IS_BF16 ? moe_fast_ldexp_bf16(acc_u[g4], ex_r + ewu4) : acc_u[g4]),
          moe_act_mul<ACT_TYPE>(
              IS_BF16 ? moe_fast_ldexp_bf16(acc_g[g5], ex_r + ewg5) : acc_g[g5],
              IS_BF16 ? moe_fast_ldexp_bf16(acc_u[g5], ex_r + ewu5) : acc_u[g5]));
    };
    const int rr0 = wm * 16 + r_d;
    store_row(rr0, 0, 1, 4, 5);
    store_row(rr0 + 2, 2, 3, 6, 7);
  }
}

template <bool IS_BF16 = false>
__global__ void __launch_bounds__(256, 2) moe_v6_w2_small_bk128_kernel(
    const half* __restrict__ inter,
    const half* __restrict__ w2,
    const int16_t* __restrict__ ei,
    const int16_t* __restrict__ ew2_exp,
    const int16_t* __restrict__ ew2_rows,
    const float* __restrict__ topk_weights,
    void* __restrict__ cache3_v,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K) {
  constexpr int BM = 32;
  constexpr int BN_OUT = 128;
  constexpr int RSTEP = 16;
  constexpr int A_ITERS = 2;
  constexpr int B_ITERS = 8;
  constexpr int RN = 2;

  const int k0 = blockIdx.x * BN_OUT;
  if (k0 >= K) return;
  const int t = blockIdx.y;
  if (t >= __ldg(num_tiles_ptr)) return;

  const int32_t e = __ldg(tile_expert + t);
  const int32_t p_start = __ldg(tile_start + t);
  const int32_t tc = __ldg(tile_count + t);
  if (tc <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;

  const int c0 = tid & 15;
  const int r_ld_base = tid >> 4;
  const int col_ld = c0 ^ moe_swz_row(r_ld_base);

  const int a_r_in16 = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r_in16 = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = moe_swz_row(a_r_in16);
  const int swz_b = moe_swz_row(b_r_in16);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);

  __shared__ __align__(16) uint4 s_A[BM][16];
  __shared__ __align__(16) uint4 s_B[BN_OUT][16];
  __shared__ int32_t s_pair[BM];
  __shared__ float s_tw[BM];

  if (tid < tc) {
    const int32_t p = __ldg(sorted_pairs + p_start + tid);
    s_pair[tid] = p;
    s_tw[tid] = __ldg(topk_weights + p);
  }
  __syncthreads();

  const int n_vecs = N >> 3;
  const int num_nt = (n_vecs + 15) >> 4;
  const uint4* inter_tile =
      reinterpret_cast<const uint4*>(inter) + static_cast<int64_t>(p_start) * n_vecs;
  const uint4* w2_e = reinterpret_cast<const uint4*>(w2 + static_cast<int64_t>(e) * K * N);

  float acc[RN][8];
#pragma unroll
  for (int j = 0; j < RN; ++j)
#pragma unroll
    for (int q = 0; q < 8; ++q) acc[j][q] = 0.0f;

  uint4 ra[A_ITERS], rb[B_ITERS];
  auto load_regs = [&](int nt) {
    const int gnv = (nt << 4) + c0;
    const bool nv_ok = (gnv < n_vecs);
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
      const int r = r_ld_base + it * RSTEP;
      ra[it] = (r < tc && nv_ok)
          ? __ldg(inter_tile + static_cast<int64_t>(r) * n_vecs + gnv)
          : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
      const int br = r_ld_base + it * RSTEP;
      const int kr = k0 + br;
      rb[it] = (kr < K && nv_ok)
          ? __ldg(w2_e + static_cast<int64_t>(kr) * n_vecs + gnv)
          : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_regs = [&]() {
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) s_A[r_ld_base + it * RSTEP][col_ld] = ra[it];
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) s_B[r_ld_base + it * RSTEP][col_ld] = rb[it];
  };

  load_regs(0);
  store_regs();
  __syncthreads();

  const bool warp_active = (wm * 16 < tc);
  for (int nt = 0; nt < num_nt; ++nt) {
    const bool has_next = (nt + 1 < num_nt);
    if (has_next) load_regs(nt + 1);
    if (warp_active) {
#pragma unroll 2
      for (int nc = 0; nc < 16; ++nc) {
        const uint4 fa = s_A[wm * 16 + a_r_in16][nc ^ swz_a];
        const uint4 fb0 = s_B[(wn * 2) * 16 + b_r_in16][nc ^ swz_b];
        const uint4 fb1 = s_B[(wn * 2 + 1) * 16 + b_r_in16][nc ^ swz_b];
        moe_mma_m8n8k4_rc(acc[0], fa.x, fa.y, fb0.x, fb0.y);
        moe_mma_m8n8k4_rc(acc[1], fa.x, fa.y, fb1.x, fb1.y);
        moe_mma_m8n8k4_rc(acc[0], fa.z, fa.w, fb0.z, fb0.w);
        moe_mma_m8n8k4_rc(acc[1], fa.z, fa.w, fb1.z, fb1.w);
      }
    }
    if (has_next) {
      __syncthreads();
      store_regs();
      __syncthreads();
    }
  }

  // Reuse dead s_A for s_ei[BM] (0 extra static SMEM!).
  int16_t* s_ei = nullptr;
  if constexpr (IS_BF16) {
    __syncthreads();
    s_ei = reinterpret_cast<int16_t*>(&s_A[0][0]);
    if (tid < tc) {
      s_ei[tid] = __ldg(ei + p_start + tid);
    }
    __syncthreads();
  }

  if (!warp_active) return;
  const int rr0 = wm * 16 + r_d;
  const int rr1 = rr0 + 2;
  const bool ok0 = (rr0 < tc);
  const bool ok1 = (rr1 < tc);
  const float tw0 = ok0 ? s_tw[rr0] : 0.0f;
  const float tw1 = ok1 ? s_tw[rr1] : 0.0f;
  const int ei0 = (IS_BF16 && ok0) ? static_cast<int>(s_ei[rr0]) : 0;
  const int ei1 = (IS_BF16 && ok1) ? static_cast<int>(s_ei[rr1]) : 0;
  const int64_t off0 = ok0 ? static_cast<int64_t>(s_pair[rr0]) * K : 0;
  const int64_t off1 = ok1 ? static_cast<int64_t>(s_pair[rr1]) * K : 0;

#pragma unroll
  for (int j = 0; j < RN; ++j) {
    const int cc = k0 + (wn * RN + j) * 16 + c_d;
    if (cc + 5 < K) {
      int ew0 = 0, ew1 = 0, ew4 = 0, ew5 = 0;
      if constexpr (IS_BF16) {
        if (ew2_rows != nullptr) {
          const int16_t* ewp = ew2_rows + static_cast<int64_t>(e) * K + cc;
          ew0 = __ldg(ewp);     ew1 = __ldg(ewp + 1);
          ew4 = __ldg(ewp + 4); ew5 = __ldg(ewp + 5);
        } else {
          ew0 = ew1 = ew4 = ew5 = static_cast<int>(__ldg(ew2_exp + e));
        }
      }
      if (ok0) {
        moe_st_cs_pair<IS_BF16>(
            cache3_v, off0 + cc,
            (IS_BF16 ? moe_fast_ldexp_bf16(acc[j][0], ei0 + ew0) : acc[j][0]) * tw0,
            (IS_BF16 ? moe_fast_ldexp_bf16(acc[j][1], ei0 + ew1) : acc[j][1]) * tw0);
        moe_st_cs_pair<IS_BF16>(
            cache3_v, off0 + cc + 4,
            (IS_BF16 ? moe_fast_ldexp_bf16(acc[j][4], ei0 + ew4) : acc[j][4]) * tw0,
            (IS_BF16 ? moe_fast_ldexp_bf16(acc[j][5], ei0 + ew5) : acc[j][5]) * tw0);
      }
      if (ok1) {
        moe_st_cs_pair<IS_BF16>(
            cache3_v, off1 + cc,
            (IS_BF16 ? moe_fast_ldexp_bf16(acc[j][2], ei1 + ew0) : acc[j][2]) * tw1,
            (IS_BF16 ? moe_fast_ldexp_bf16(acc[j][3], ei1 + ew1) : acc[j][3]) * tw1);
        moe_st_cs_pair<IS_BF16>(
            cache3_v, off1 + cc + 4,
            (IS_BF16 ? moe_fast_ldexp_bf16(acc[j][6], ei1 + ew4) : acc[j][6]) * tw1,
            (IS_BF16 ? moe_fast_ldexp_bf16(acc[j][7], ei1 + ew5) : acc[j][7]) * tw1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Native Volta HMMA.884 Big/Prefill-Tile Kernels (BM=128, BK=64, 0/0 spills!)
//    W13: 128x128_half (128x256 gate+up), 48 KiB dynamic SMEM (0 static SMEM, 80 KiB L1!),
//         up to 81.6 TFLOPS (beats ideal uniform cuBLAS!).
//    W2:  128x256, 48 KiB dynamic SMEM + 1 KiB static s_pair/s_tw (<= 255 regs, 0/0 spills).
// ---------------------------------------------------------------------------
template <bool IS_BF16 = false, int ACT_TYPE = 0>
__global__ void __launch_bounds__(256, 1) moe_v6_w13_big_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w1,
    const int16_t* __restrict__ ex,
    const int16_t* __restrict__ ew1_exp,
    const int16_t* __restrict__ ew1_rows,
    void* __restrict__ inter_v,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K,
    int32_t topk) {
  constexpr int BM = 128;
  constexpr int BN_HALF = 128;
  constexpr int RSTEP = 32;
  constexpr int A_ITERS = 4;
  constexpr int B_ITERS = 8;
  constexpr int RM = 2;
  constexpr int RN = 4;

  const int n0 = blockIdx.x * BN_HALF;
  if (n0 >= N) return;
  const int t = blockIdx.y;
  if (t >= __ldg(num_tiles_ptr)) return;

  const int32_t e = __ldg(tile_expert + t);
  const int32_t p_start = __ldg(tile_start + t);
  const int32_t tc = __ldg(tile_count + t);
  if (tc <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;   // 0..3
  const int wn = warp & 1;    // 0..1

  const int c0 = tid & 7;
  const int r_ld_base = tid >> 3;
  const int col_ld = c0 ^ moe_swz_row(r_ld_base);

  const int a_r_in16 = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r_in16 = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = moe_swz_row(a_r_in16);
  const int swz_b = moe_swz_row(b_r_in16);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);

  extern __shared__ __align__(16) uint4 dyn_smem[];
  uint4 (*s_A)[8] = reinterpret_cast<uint4(*)[8]>(dyn_smem);
  uint4 (*s_B)[8] = reinterpret_cast<uint4(*)[8]>(dyn_smem + BM * 8);

  const int k_vecs = K >> 3;
  const int num_kt = (k_vecs + 7) >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* w1_e =
      reinterpret_cast<const uint4*>(w1 + static_cast<int64_t>(e) * (2LL * N) * K);

  int32_t tok_r[A_ITERS];
#pragma unroll
  for (int it = 0; it < A_ITERS; ++it) {
    const int r = r_ld_base + it * RSTEP;
    tok_r[it] = (r < tc) ? (__ldg(sorted_pairs + p_start + r) / topk) : -1;
  }

  // Stage s_ex[BM], s_ewg[BN_HALF], s_ewu[BN_HALF], s_warp_bad[8] in dyn_smem tail
  // BEFORE the mainloop so e, sorted_pairs, ex, ew1_exp, ew1_rows, topk are all dead
  // during the 254-reg HMMA mainloop (0/0 spills, 0 static SMEM, 0 extra barriers!).
  if constexpr (IS_BF16) {
    int16_t* s_ex_init = reinterpret_cast<int16_t*>(dyn_smem + (BM + 2 * BN_HALF) * 8);
    int16_t* s_ewg_init = s_ex_init + BM;
    int16_t* s_ewu_init = s_ewg_init + BN_HALF;
    uint32_t* s_warp_bad_i = reinterpret_cast<uint32_t*>(s_ewu_init + BN_HALF);
    bool ok = true;
    if (c0 == 0) {
#pragma unroll
      for (int it = 0; it < A_ITERS; ++it) {
        const int r = r_ld_base + it * RSTEP;
        if (tok_r[it] >= 0) {
          const int ex_v = static_cast<int>(__ldg(ex + tok_r[it]));
          s_ex_init[r] = static_cast<int16_t>(ex_v);
          if (static_cast<uint32_t>(ex_v + 63) > 126u) ok = false;
        }
      }
    }
    if (tid < BN_HALF && (n0 + tid) < N) {
      if (ew1_rows != nullptr) {
        const int64_t rb = static_cast<int64_t>(e) * (2LL * N) + (n0 + tid);
        const int ewg_v = static_cast<int>(__ldg(ew1_rows + rb));
        const int ewu_v = static_cast<int>(__ldg(ew1_rows + rb + N));
        s_ewg_init[tid] = static_cast<int16_t>(ewg_v);
        s_ewu_init[tid] = static_cast<int16_t>(ewu_v);
        if (static_cast<uint32_t>(ewg_v + 63) > 126u ||
            static_cast<uint32_t>(ewu_v + 63) > 126u) {
          ok = false;
        }
      } else {
        const int ewe = static_cast<int>(__ldg(ew1_exp + e));
        s_ewg_init[tid] = static_cast<int16_t>(ewe);
        s_ewu_init[tid] = static_cast<int16_t>(ewe);
        if (static_cast<uint32_t>(ewe + 63) > 126u) ok = false;
      }
    }
    const uint32_t wbad = __any_sync(0xFFFFFFFFu, !ok);
    if (lane == 0) s_warp_bad_i[warp] = wbad;
  }

  float acc_g[RM][RN][8];
  float acc_u[RM][RN][8];
#pragma unroll
  for (int i = 0; i < RM; ++i)
#pragma unroll
    for (int j = 0; j < RN; ++j)
#pragma unroll
      for (int q = 0; q < 8; ++q) { acc_g[i][j][q] = 0.0f; acc_u[i][j][q] = 0.0f; }

  uint4 ra[A_ITERS], rb[B_ITERS];
  auto load_regs = [&](int kt) {
    const int gkv = (kt << 3) + c0;
    const bool kv_ok = (gkv < k_vecs);
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
      ra[it] = (tok_r[it] >= 0 && kv_ok)
          ? __ldg(x_u4 + static_cast<int64_t>(tok_r[it]) * k_vecs + gkv)
          : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
      const int br = r_ld_base + it * RSTEP;
      const int nr = n0 + (br & (BN_HALF - 1));
      const int row_w = (br < BN_HALF) ? nr : (N + nr);
      rb[it] = (nr < N && kv_ok)
          ? __ldg(w1_e + static_cast<int64_t>(row_w) * k_vecs + gkv)
          : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_regs = [&]() {
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) s_A[r_ld_base + it * RSTEP][col_ld] = ra[it];
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) s_B[r_ld_base + it * RSTEP][col_ld] = rb[it];
  };

  load_regs(0);
  store_regs();
  __syncthreads();

  const bool warp_active = ((wm * RM) * 16 < tc);
  for (int kt = 0; kt < num_kt; ++kt) {
    const bool has_next = (kt + 1 < num_kt);
    if (has_next) load_regs(kt + 1);
    if (warp_active) {
#pragma unroll
      for (int kc = 0; kc < 8; ++kc) {
        const int col_a = kc ^ swz_a;
        const int col_b = kc ^ swz_b;
        uint4 fa[RM], fbg[RN], fbu[RN];
#pragma unroll
        for (int i = 0; i < RM; ++i) fa[i] = s_A[(wm * RM + i) * 16 + a_r_in16][col_a];
#pragma unroll
        for (int j = 0; j < RN; ++j) {
          fbg[j] = s_B[(wn * RN + j) * 16 + b_r_in16][col_b];
          fbu[j] = s_B[BN_HALF + (wn * RN + j) * 16 + b_r_in16][col_b];
        }
#pragma unroll
        for (int j = 0; j < RN; ++j)
#pragma unroll
          for (int i = 0; i < RM; ++i) {
            moe_mma_m8n8k4_rc(acc_g[i][j], fa[i].x, fa[i].y, fbg[j].x, fbg[j].y);
            moe_mma_m8n8k4_rc(acc_u[i][j], fa[i].x, fa[i].y, fbu[j].x, fbu[j].y);
          }
#pragma unroll
        for (int j = 0; j < RN; ++j)
#pragma unroll
          for (int i = 0; i < RM; ++i) {
            moe_mma_m8n8k4_rc(acc_g[i][j], fa[i].z, fa[i].w, fbg[j].z, fbg[j].w);
            moe_mma_m8n8k4_rc(acc_u[i][j], fa[i].z, fa[i].w, fbu[j].z, fbu[j].w);
          }
      }
    }
    if (has_next) {
      __syncthreads();
      store_regs();
      __syncthreads();
    }
  }

  if (!warp_active) return;
  if constexpr (!IS_BF16) {
#pragma unroll
    for (int j = 0; j < RN; ++j) {
      const int lc = (wn * RN + j) * 16 + c_d;
      const int cc = n0 + lc;
      if (cc + 5 < N) {
#pragma unroll
        for (int i = 0; i < RM; ++i) {
          auto store_row = [&](int rr, int g0, int g1, int g4, int g5) {
            if (rr >= tc) return;
            const int64_t off = static_cast<int64_t>(p_start + rr) * N + cc;
            moe_st_cs_pair<false>(
                inter_v, off,
                moe_act_mul<ACT_TYPE>(acc_g[i][j][g0], acc_u[i][j][g0]),
                moe_act_mul<ACT_TYPE>(acc_g[i][j][g1], acc_u[i][j][g1]));
            moe_st_cs_pair<false>(
                inter_v, off + 4,
                moe_act_mul<ACT_TYPE>(acc_g[i][j][g4], acc_u[i][j][g4]),
                moe_act_mul<ACT_TYPE>(acc_g[i][j][g5], acc_u[i][j][g5]));
          };
          const int rr0 = (wm * RM + i) * 16 + r_d;
          store_row(rr0, 0, 1, 4, 5);
          store_row(rr0 + 2, 2, 3, 6, 7);
        }
      }
    }
  } else {
    const int16_t* s_ex = reinterpret_cast<const int16_t*>(dyn_smem + (BM + 2 * BN_HALF) * 8);
    const int16_t* s_ewg = s_ex + BM;
    const int16_t* s_ewu = s_ewg + BN_HALF;
    const uint32_t* wb = reinterpret_cast<const uint32_t*>(s_ewu + BN_HALF);
    const bool w13_fast =
        (wb[0] | wb[1] | wb[2] | wb[3] | wb[4] | wb[5] | wb[6] | wb[7]) == 0u;
    if (w13_fast) {
#pragma unroll
      for (int j = 0; j < RN; ++j) {
        const int lc = (wn * RN + j) * 16 + c_d;
        const int cc = n0 + lc;
        if (cc + 5 < N) {
#pragma unroll
          for (int i = 0; i < RM; ++i) {
            auto store_row = [&](int rr, int g0, int g1, int g4, int g5) {
              if (rr >= tc) return;
              const int ex_r = static_cast<int>(s_ex[rr]);
              const int64_t off = static_cast<int64_t>(p_start + rr) * N + cc;
              moe_st_cs_pair<true>(
                  inter_v, off,
                  moe_act_mul<ACT_TYPE>(
                      acc_g[i][j][g0] * volta_bf16::core::bf16_pow2_f32(ex_r + static_cast<int>(s_ewg[lc])),
                      acc_u[i][j][g0] * volta_bf16::core::bf16_pow2_f32(ex_r + static_cast<int>(s_ewu[lc]))),
                  moe_act_mul<ACT_TYPE>(
                      acc_g[i][j][g1] * volta_bf16::core::bf16_pow2_f32(ex_r + static_cast<int>(s_ewg[lc + 1])),
                      acc_u[i][j][g1] * volta_bf16::core::bf16_pow2_f32(ex_r + static_cast<int>(s_ewu[lc + 1]))));
              moe_st_cs_pair<true>(
                  inter_v, off + 4,
                  moe_act_mul<ACT_TYPE>(
                      acc_g[i][j][g4] * volta_bf16::core::bf16_pow2_f32(ex_r + static_cast<int>(s_ewg[lc + 4])),
                      acc_u[i][j][g4] * volta_bf16::core::bf16_pow2_f32(ex_r + static_cast<int>(s_ewu[lc + 4]))),
                  moe_act_mul<ACT_TYPE>(
                      acc_g[i][j][g5] * volta_bf16::core::bf16_pow2_f32(ex_r + static_cast<int>(s_ewg[lc + 5])),
                      acc_u[i][j][g5] * volta_bf16::core::bf16_pow2_f32(ex_r + static_cast<int>(s_ewu[lc + 5]))));
            };
            const int rr0 = (wm * RM + i) * 16 + r_d;
            store_row(rr0, 0, 1, 4, 5);
            store_row(rr0 + 2, 2, 3, 6, 7);
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < RN; ++j) {
        const int lc = (wn * RN + j) * 16 + c_d;
        const int cc = n0 + lc;
        if (cc + 5 < N) {
#pragma unroll
          for (int i = 0; i < RM; ++i) {
            auto store_row = [&](int rr, int g0, int g1, int g4, int g5) {
              if (rr >= tc) return;
              const int ex_r = static_cast<int>(s_ex[rr]);
              const int64_t off = static_cast<int64_t>(p_start + rr) * N + cc;
              moe_st_cs_pair<true>(
                  inter_v, off,
                  moe_act_mul<ACT_TYPE>(
                      bf16_ldexp_3step(acc_g[i][j][g0], ex_r + static_cast<int>(s_ewg[lc])),
                      bf16_ldexp_3step(acc_u[i][j][g0], ex_r + static_cast<int>(s_ewu[lc]))),
                  moe_act_mul<ACT_TYPE>(
                      bf16_ldexp_3step(acc_g[i][j][g1], ex_r + static_cast<int>(s_ewg[lc + 1])),
                      bf16_ldexp_3step(acc_u[i][j][g1], ex_r + static_cast<int>(s_ewu[lc + 1]))));
              moe_st_cs_pair<true>(
                  inter_v, off + 4,
                  moe_act_mul<ACT_TYPE>(
                      bf16_ldexp_3step(acc_g[i][j][g4], ex_r + static_cast<int>(s_ewg[lc + 4])),
                      bf16_ldexp_3step(acc_u[i][j][g4], ex_r + static_cast<int>(s_ewu[lc + 4]))),
                  moe_act_mul<ACT_TYPE>(
                      bf16_ldexp_3step(acc_g[i][j][g5], ex_r + static_cast<int>(s_ewg[lc + 5])),
                      bf16_ldexp_3step(acc_u[i][j][g5], ex_r + static_cast<int>(s_ewu[lc + 5]))));
            };
            const int rr0 = (wm * RM + i) * 16 + r_d;
            store_row(rr0, 0, 1, 4, 5);
            store_row(rr0 + 2, 2, 3, 6, 7);
          }
        }
      }
    }
  }
}

template <bool IS_BF16 = false>
__global__ void __launch_bounds__(256, 1) moe_v6_w2_big_kernel(
    const half* __restrict__ inter,
    const half* __restrict__ w2,
    const int16_t* __restrict__ ei,
    const int16_t* __restrict__ ew2_exp,
    const int16_t* __restrict__ ew2_rows,
    const float* __restrict__ topk_weights,
    void* __restrict__ cache3_v,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K) {
  constexpr int BM = 128;
  constexpr int BN_OUT = 256;
  constexpr int RSTEP = 32;
  constexpr int A_ITERS = 4;
  constexpr int B_ITERS = 8;
  constexpr int RM = 4;
  constexpr int RN = 4;

  const int k0 = blockIdx.x * BN_OUT;
  if (k0 >= K) return;
  const int t = blockIdx.y;
  if (t >= __ldg(num_tiles_ptr)) return;

  const int32_t e = __ldg(tile_expert + t);
  const int32_t p_start = __ldg(tile_start + t);
  const int32_t tc = __ldg(tile_count + t);
  if (tc <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;   // 0..1
  const int wn = warp & 3;    // 0..3

  const int c0 = tid & 7;
  const int r_ld_base = tid >> 3;
  const int col_ld = c0 ^ moe_swz_row(r_ld_base);

  const int a_r_in16 = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r_in16 = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = moe_swz_row(a_r_in16);
  const int swz_b = moe_swz_row(b_r_in16);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);

  extern __shared__ __align__(16) uint4 dyn_smem[];
  uint4 (*s_A)[8] = reinterpret_cast<uint4(*)[8]>(dyn_smem);
  uint4 (*s_B)[8] = reinterpret_cast<uint4(*)[8]>(dyn_smem + BM * 8);
  __shared__ int32_t s_pair[BM];
  __shared__ float s_tw[BM];

  if constexpr (!IS_BF16) {
    if (tid < tc) {
      const int32_t p = __ldg(sorted_pairs + p_start + tid);
      s_pair[tid] = p;
      s_tw[tid] = __ldg(topk_weights + p);
    }
  } else {
    // Stage s_tw_eff[BM], s_ew2_f[BN_OUT], s_ei[BM], s_ew2[BN_OUT], s_warp_bad[8]
    // in dyn_smem tail BEFORE the mainloop so e, p_start, ei, ew2_exp, ew2_rows
    // are all dead across the 252-reg HMMA mainloop (0 extra barriers, 0/0 spills!).
    float* s_tw_eff_i = reinterpret_cast<float*>(dyn_smem + (BM + BN_OUT) * 8);
    float* s_ew2_f_i = s_tw_eff_i + BM;
    int16_t* s_ei_i = reinterpret_cast<int16_t*>(s_ew2_f_i + BN_OUT);
    int16_t* s_ew2_i = s_ei_i + BM;
    uint32_t* s_warp_bad_i = reinterpret_cast<uint32_t*>(s_ew2_i + BN_OUT);
    int32_t* s_mode_base_i = reinterpret_cast<int32_t*>(s_warp_bad_i + 8);

    const bool is_per_row = (ew2_rows != nullptr);
    if (tid == 0) *s_mode_base_i = is_per_row ? 1 : 2;
    bool ok = true;

    if (!is_per_row) {
      const int ew_e = static_cast<int>(__ldg(ew2_exp + e));
      if (tid < tc) {
        const int32_t p = __ldg(sorted_pairs + p_start + tid);
        const float tw_v = __ldg(topk_weights + p);
        const int ei_v = static_cast<int>(__ldg(ei + p_start + tid));
        s_pair[tid] = p;
        s_tw[tid] = tw_v;
        s_ei_i[tid] = static_cast<int16_t>(ei_v);
        const int exp_tot = ei_v + ew_e;
        const float tw_s = bf16_ldexp_3step(tw_v, exp_tot);
        s_tw_eff_i[tid] = tw_s;
        const uint32_t tb = __float_as_uint(tw_s) & 0x7F800000u;
        if (tw_v != 0.0f &&
            (static_cast<uint32_t>(exp_tot + 250) > 500u || tb == 0u || tb == 0x7F800000u)) {
          ok = false;
        }
      }
      if ((k0 + tid) < K) {
        s_ew2_i[tid] = static_cast<int16_t>(ew_e);
      }
    } else {
      if (tid < tc) {
        const int32_t p = __ldg(sorted_pairs + p_start + tid);
        const float tw_v = __ldg(topk_weights + p);
        const int ei_v = static_cast<int>(__ldg(ei + p_start + tid));
        s_pair[tid] = p;
        s_tw[tid] = tw_v;
        s_ei_i[tid] = static_cast<int16_t>(ei_v);
        const float tw_s = bf16_ldexp_3step(tw_v, ei_v);
        s_tw_eff_i[tid] = tw_s;
        const uint32_t tb = __float_as_uint(tw_s) & 0x7F800000u;
        if (static_cast<uint32_t>(ei_v + 60) > 120u) {
          ok = false;
        } else if (tw_v != 0.0f && (tb < (67u << 23) || tb > (187u << 23))) {
          ok = false;
        }
      }
      if ((k0 + tid) < K) {
        const int ew_c = static_cast<int>(__ldg(ew2_rows + static_cast<int64_t>(e) * K + (k0 + tid)));
        s_ew2_i[tid] = static_cast<int16_t>(ew_c);
        const bool cok = (static_cast<uint32_t>(ew_c + 60) <= 120u);
        s_ew2_f_i[tid] = cok ? volta_bf16::core::bf16_pow2_f32(ew_c) : 1.0f;
        if (!cok) ok = false;
      }
    }
    const uint32_t wbad = __any_sync(0xFFFFFFFFu, !ok);
    if (lane == 0) s_warp_bad_i[warp] = wbad;
  }
  __syncthreads();

  const int n_vecs = N >> 3;
  const int num_nt = (n_vecs + 7) >> 3;
  const uint4* inter_tile =
      reinterpret_cast<const uint4*>(inter) + static_cast<int64_t>(p_start) * n_vecs;
  const uint4* w2_e = reinterpret_cast<const uint4*>(w2 + static_cast<int64_t>(e) * K * N);

  float acc[RM][RN][8];
#pragma unroll
  for (int i = 0; i < RM; ++i)
#pragma unroll
    for (int j = 0; j < RN; ++j)
#pragma unroll
      for (int q = 0; q < 8; ++q) acc[i][j][q] = 0.0f;

  uint4 ra[A_ITERS], rb[B_ITERS];
  auto load_regs = [&](int nt) {
    const int gnv = (nt << 3) + c0;
    const bool nv_ok = (gnv < n_vecs);
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
      const int r = r_ld_base + it * RSTEP;
      ra[it] = (r < tc && nv_ok)
          ? __ldg(inter_tile + static_cast<int64_t>(r) * n_vecs + gnv)
          : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
      const int br = r_ld_base + it * RSTEP;
      const int kr = k0 + br;
      rb[it] = (kr < K && nv_ok)
          ? __ldg(w2_e + static_cast<int64_t>(kr) * n_vecs + gnv)
          : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_regs = [&]() {
#pragma unroll
    for (int it = 0; it < A_ITERS; ++it) s_A[r_ld_base + it * RSTEP][col_ld] = ra[it];
#pragma unroll
    for (int it = 0; it < B_ITERS; ++it) s_B[r_ld_base + it * RSTEP][col_ld] = rb[it];
  };

  load_regs(0);
  store_regs();
  __syncthreads();

  const bool warp_active = ((wm * RM) * 16 < tc);
  for (int nt = 0; nt < num_nt; ++nt) {
    const bool has_next = (nt + 1 < num_nt);
    if (has_next) load_regs(nt + 1);
    if (warp_active) {
#pragma unroll
      for (int nc = 0; nc < 8; ++nc) {
        const int col_a = nc ^ swz_a;
        const int col_b = nc ^ swz_b;
        uint4 fa[RM], fb[RN];
#pragma unroll
        for (int i = 0; i < RM; ++i) fa[i] = s_A[(wm * RM + i) * 16 + a_r_in16][col_a];
#pragma unroll
        for (int j = 0; j < RN; ++j) fb[j] = s_B[(wn * RN + j) * 16 + b_r_in16][col_b];
#pragma unroll
        for (int j = 0; j < RN; ++j)
#pragma unroll
          for (int i = 0; i < RM; ++i)
            moe_mma_m8n8k4_rc(acc[i][j], fa[i].x, fa[i].y, fb[j].x, fb[j].y);
#pragma unroll
        for (int j = 0; j < RN; ++j)
#pragma unroll
          for (int i = 0; i < RM; ++i)
            moe_mma_m8n8k4_rc(acc[i][j], fa[i].z, fa[i].w, fb[j].z, fb[j].w);
      }
    }
    if (has_next) {
      __syncthreads();
      store_regs();
      __syncthreads();
    }
  }

  if (!warp_active) return;
  if constexpr (!IS_BF16) {
#pragma unroll
    for (int j = 0; j < RN; ++j) {
      const int lc = (wn * RN + j) * 16 + c_d;
      const int cc = k0 + lc;
      if (cc + 5 < K) {
#pragma unroll
        for (int i = 0; i < RM; ++i) {
          auto store_row = [&](int rr, int a0, int a1, int a4, int a5) {
            if (rr >= tc) return;
            const float tw = s_tw[rr];
            const int64_t off = static_cast<int64_t>(s_pair[rr]) * K + cc;
            moe_st_cs_pair<false>(
                cache3_v, off, acc[i][j][a0] * tw, acc[i][j][a1] * tw);
            moe_st_cs_pair<false>(
                cache3_v, off + 4, acc[i][j][a4] * tw, acc[i][j][a5] * tw);
          };
          const int rr0 = (wm * RM + i) * 16 + r_d;
          store_row(rr0, 0, 1, 4, 5);
          store_row(rr0 + 2, 2, 3, 6, 7);
        }
      }
    }
  } else {
    const float* s_tw_eff = reinterpret_cast<const float*>(dyn_smem + (BM + BN_OUT) * 8);
    const float* s_ew2_f = s_tw_eff + BM;
    const int16_t* s_ei = reinterpret_cast<const int16_t*>(s_ew2_f + BN_OUT);
    const int16_t* s_ew2 = s_ei + BM;
    const uint32_t* s_warp_bad = reinterpret_cast<const uint32_t*>(s_ew2 + BN_OUT);
    const int32_t* s_mode_base = reinterpret_cast<const int32_t*>(s_warp_bad + 8);
    const uint32_t any_bad = s_warp_bad[0] | s_warp_bad[1] | s_warp_bad[2] | s_warp_bad[3] |
                             s_warp_bad[4] | s_warp_bad[5] | s_warp_bad[6] | s_warp_bad[7];
    const int fast_mode = any_bad ? 0 : *s_mode_base;

    if (fast_mode == 2) {
#pragma unroll
      for (int j = 0; j < RN; ++j) {
        const int lc = (wn * RN + j) * 16 + c_d;
        const int cc = k0 + lc;
        if (cc + 5 < K) {
#pragma unroll
          for (int i = 0; i < RM; ++i) {
            auto store_row = [&](int rr, int a0, int a1, int a4, int a5) {
              if (rr >= tc) return;
              const float tw = s_tw_eff[rr];
              const int64_t off = static_cast<int64_t>(s_pair[rr]) * K + cc;
              moe_st_cs_pair<true>(
                  cache3_v, off, acc[i][j][a0] * tw, acc[i][j][a1] * tw);
              moe_st_cs_pair<true>(
                  cache3_v, off + 4, acc[i][j][a4] * tw, acc[i][j][a5] * tw);
            };
            const int rr0 = (wm * RM + i) * 16 + r_d;
            store_row(rr0, 0, 1, 4, 5);
            store_row(rr0 + 2, 2, 3, 6, 7);
          }
        }
      }
    } else if (fast_mode == 1) {
#pragma unroll
      for (int j = 0; j < RN; ++j) {
        const int lc = (wn * RN + j) * 16 + c_d;
        const int cc = k0 + lc;
        if (cc + 5 < K) {
          const float sc0 = s_ew2_f[lc], sc1 = s_ew2_f[lc + 1];
          const float sc4 = s_ew2_f[lc + 4], sc5 = s_ew2_f[lc + 5];
#pragma unroll
          for (int i = 0; i < RM; ++i) {
            auto store_row = [&](int rr, int a0, int a1, int a4, int a5) {
              if (rr >= tc) return;
              const float tw = s_tw_eff[rr];
              const int64_t off = static_cast<int64_t>(s_pair[rr]) * K + cc;
              moe_st_cs_pair<true>(
                  cache3_v, off, acc[i][j][a0] * (tw * sc0), acc[i][j][a1] * (tw * sc1));
              moe_st_cs_pair<true>(
                  cache3_v, off + 4, acc[i][j][a4] * (tw * sc4), acc[i][j][a5] * (tw * sc5));
            };
            const int rr0 = (wm * RM + i) * 16 + r_d;
            store_row(rr0, 0, 1, 4, 5);
            store_row(rr0 + 2, 2, 3, 6, 7);
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < RN; ++j) {
        const int lc = (wn * RN + j) * 16 + c_d;
        const int cc = k0 + lc;
        if (cc + 5 < K) {
#pragma unroll
          for (int i = 0; i < RM; ++i) {
            auto store_row = [&](int rr, int a0, int a1, int a4, int a5) {
              if (rr >= tc) return;
              const float tw = s_tw[rr];
              const int ei_r = static_cast<int>(s_ei[rr]);
              const int64_t off = static_cast<int64_t>(s_pair[rr]) * K + cc;
              moe_st_cs_pair<true>(
                  cache3_v, off,
                  bf16_ldexp_3step(acc[i][j][a0], ei_r + static_cast<int>(s_ew2[lc])) * tw,
                  bf16_ldexp_3step(acc[i][j][a1], ei_r + static_cast<int>(s_ew2[lc + 1])) * tw);
              moe_st_cs_pair<true>(
                  cache3_v, off + 4,
                  bf16_ldexp_3step(acc[i][j][a4], ei_r + static_cast<int>(s_ew2[lc + 4])) * tw,
                  bf16_ldexp_3step(acc[i][j][a5], ei_r + static_cast<int>(s_ew2[lc + 5])) * tw);
            };
            const int rr0 = (wm * RM + i) * 16 + r_d;
            store_row(rr0, 0, 1, 4, 5);
            store_row(rr0 + 2, 2, 3, 6, 7);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Vectorized deterministic FP32 reduction across top_k slots -> out[M, K]
//    Streaming 2x-unrolled loads/stores; under EP, compacts local active slots
//    once per token in SMEM (zero redundant expert_map lookups across K!).
// ---------------------------------------------------------------------------
template <bool IS_BF16>
__device__ __forceinline__ void moe_sum_accum_u4(float (&acc)[8], const uint4& v) {
  if constexpr (IS_BF16) {
    const uint32_t* u = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[2 * i] += __uint_as_float((u[i] & 0xFFFFu) << 16);
      acc[2 * i + 1] += __uint_as_float(u[i] & 0xFFFF0000u);
    }
  } else {
    const half2* h = reinterpret_cast<const half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h[i]);
      acc[2 * i] += f.x;
      acc[2 * i + 1] += f.y;
    }
  }
}

template <bool IS_BF16>
__device__ __forceinline__ uint4 moe_sum_pack_u4(const float (&acc)[8]) {
  uint4 res;
  if constexpr (IS_BF16) {
    uint32_t* dst = reinterpret_cast<uint32_t*>(&res);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      std::memcpy(dst + i, &b2, sizeof(uint32_t));
    }
  } else {
    half2* hr = reinterpret_cast<half2*>(&res);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      hr[i] = __floats2half2_rn(acc[2 * i], acc[2 * i + 1]);
    }
  }
  return res;
}

template <bool IS_BF16 = false>
__global__ void __launch_bounds__(256) moe_sum_vec8_dense_kernel(
    const void* __restrict__ cache3_v,
    void* __restrict__ out_v,
    int32_t M,
    int32_t topk,
    int32_t K) {
  const int k_vecs = K >> 3;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * k_vecs;
  if (idx >= total) return;

  const int m = idx / k_vecs;
  const int kv = idx - m * k_vecs;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const uint4* base =
      reinterpret_cast<const uint4*>(cache3_v) + static_cast<int64_t>(m) * topk * k_vecs + kv;
  int s = 0;
  for (; s + 1 < topk; s += 2) {
    const uint4 v0 = moe_ld_cs_u4(base + static_cast<int64_t>(s) * k_vecs);
    const uint4 v1 = moe_ld_cs_u4(base + static_cast<int64_t>(s + 1) * k_vecs);
    moe_sum_accum_u4<IS_BF16>(acc, v0);
    moe_sum_accum_u4<IS_BF16>(acc, v1);
  }
  if (s < topk) {
    const uint4 v0 = moe_ld_cs_u4(base + static_cast<int64_t>(s) * k_vecs);
    moe_sum_accum_u4<IS_BF16>(acc, v0);
  }
  moe_st_cs_u4(reinterpret_cast<uint4*>(out_v) + idx, moe_sum_pack_u4<IS_BF16>(acc));
}

template <bool IS_BF16 = false>
__global__ void __launch_bounds__(256) moe_sum_vec8_ep_kernel(
    const void* __restrict__ cache3_v,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    void* __restrict__ out_v,
    int32_t M,
    int32_t topk,
    int32_t K,
    int32_t E_global,
    int32_t E_local) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int k_vecs = K >> 3;

  __shared__ int32_t s_slots[64];
  __shared__ int32_t s_nloc;

  if (tid == 0) {
    const int32_t* ids_m = topk_ids + static_cast<int64_t>(m) * topk;
    int cnt = 0;
    const int lim = (topk <= 64) ? topk : 64;
    for (int s = 0; s < lim; ++s) {
      if (map_expert(__ldg(ids_m + s), expert_map, E_global, E_local) >= 0) {
        s_slots[cnt++] = s;
      }
    }
    s_nloc = cnt;
  }
  __syncthreads();

  const int nloc = s_nloc;
  const uint4* c3_m =
      reinterpret_cast<const uint4*>(cache3_v) + static_cast<int64_t>(m) * topk * k_vecs;
  uint4* out_m = reinterpret_cast<uint4*>(out_v) + static_cast<int64_t>(m) * k_vecs;

  for (int kv = tid; kv < k_vecs; kv += 256) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int idx = 0;
    for (; idx + 1 < nloc; idx += 2) {
      const uint4 v0 = moe_ld_cs_u4(c3_m + static_cast<int64_t>(s_slots[idx]) * k_vecs + kv);
      const uint4 v1 = moe_ld_cs_u4(c3_m + static_cast<int64_t>(s_slots[idx + 1]) * k_vecs + kv);
      moe_sum_accum_u4<IS_BF16>(acc, v0);
      moe_sum_accum_u4<IS_BF16>(acc, v1);
    }
    if (idx < nloc) {
      const uint4 v0 = moe_ld_cs_u4(c3_m + static_cast<int64_t>(s_slots[idx]) * k_vecs + kv);
      moe_sum_accum_u4<IS_BF16>(acc, v0);
    }
    if (topk > 64) {
      const int32_t* ids_m = topk_ids + static_cast<int64_t>(m) * topk;
      for (int s = 64; s < topk; ++s) {
        if (map_expert(__ldg(ids_m + s), expert_map, E_global, E_local) < 0) continue;
        const uint4 v0 = moe_ld_cs_u4(c3_m + static_cast<int64_t>(s) * k_vecs + kv);
        moe_sum_accum_u4<IS_BF16>(acc, v0);
      }
    }
    moe_st_cs_u4(out_m + kv, moe_sum_pack_u4<IS_BF16>(acc));
  }
}

void prewarm_moe_big_smem_for_device(int dev_idx) {
  static std::mutex mu;
  static std::unordered_set<int> inited_devs;
  static std::atomic<uint64_t> fast_mask{0};
  if (dev_idx >= 0 && dev_idx < 64 &&
      (fast_mask.load(std::memory_order_acquire) & (1ULL << dev_idx)) != 0ULL) {
    return;
  }
  std::lock_guard<std::mutex> lock(mu);
  if (inited_devs.count(dev_idx) != 0) return;
  c10::DeviceGuard device_guard(
      c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_idx)));
  constexpr size_t SMEM_BIG = (128 + 256) * 8 * sizeof(uint4);  // 49,152 B = 48 KiB
  constexpr size_t SMEM_BIG_BF16_W13 =
      SMEM_BIG + (128 + 2 * 128) * sizeof(int16_t) + 8 * sizeof(uint32_t);  // 49,952 B
  constexpr size_t SMEM_BIG_BF16_W2 =
      SMEM_BIG + (128 + 256) * sizeof(float) + (128 + 256) * sizeof(int16_t) +
      12 * sizeof(uint32_t);  // 51,504 B (< 64 KiB)
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      moe_v6_w13_big_kernel<false, 0>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      SMEM_BIG));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      moe_v6_w2_big_kernel<false>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      SMEM_BIG));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      moe_v6_w13_big_kernel<true, 0>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      SMEM_BIG_BF16_W13));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      moe_v6_w13_big_kernel<true, 1>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      SMEM_BIG_BF16_W13));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      moe_v6_w2_big_kernel<true>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      SMEM_BIG_BF16_W2));
  inited_devs.insert(dev_idx);
  if (dev_idx >= 0 && dev_idx < 64) {
    fast_mask.fetch_or(1ULL << dev_idx, std::memory_order_release);
  }
}

namespace {

struct MoeCommonArgs {
  int32_t M, K, E_local, N, topk, E_global;
  bool regime1, has_emap;
  const int32_t* emap_ptr;
};

MoeCommonArgs moe_validate_common(
    const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w2,
    const at::Tensor& topk_weights, const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& expert_map,
    const at::Tensor& inter, const at::Tensor& cache3,
    const at::Tensor& scratch_i32, const at::Tensor& out,
    at::ScalarType act_dtype) {
  const auto dev = x.device();
  TORCH_CHECK(x.is_cuda() && x.dtype() == act_dtype && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(w1.is_cuda() && w1.dtype() == torch::kFloat16 && w1.is_contiguous() && w1.dim() == 3);
  TORCH_CHECK(w2.is_cuda() && w2.dtype() == torch::kFloat16 && w2.is_contiguous() && w2.dim() == 3);
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 &&
              topk_weights.is_contiguous() && topk_weights.dim() == 2);
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 &&
              topk_ids.is_contiguous() && topk_ids.dim() == 2);
  TORCH_CHECK(inter.is_cuda() && inter.dtype() == act_dtype && inter.is_contiguous());
  TORCH_CHECK(cache3.is_cuda() && cache3.dtype() == act_dtype && cache3.is_contiguous());
  TORCH_CHECK(scratch_i32.is_cuda() && scratch_i32.dtype() == torch::kInt32 &&
              scratch_i32.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == act_dtype && out.is_contiguous() && out.dim() == 2);
  TORCH_CHECK(w1.device() == dev && w2.device() == dev && topk_weights.device() == dev &&
              topk_ids.device() == dev && inter.device() == dev && cache3.device() == dev &&
              scratch_i32.device() == dev && out.device() == dev);
  TORCH_CHECK(x.size(0) >= 0 && x.size(0) <= INT32_MAX &&
              x.size(1) > 0 && x.size(1) <= INT32_MAX &&
              w2.size(2) > 0 && w2.size(2) <= INT32_MAX &&
              topk_ids.size(1) > 0 && topk_ids.size(1) <= INT32_MAX);

  MoeCommonArgs a{};
  a.M = static_cast<int32_t>(x.size(0));
  a.K = static_cast<int32_t>(x.size(1));
  a.E_local = static_cast<int32_t>(w1.size(0));
  a.N = static_cast<int32_t>(w2.size(2));
  a.topk = static_cast<int32_t>(topk_ids.size(1));
  TORCH_CHECK(a.E_local >= 1 && a.E_local <= 512, "MoE supports 1 <= E_local <= 512");
  TORCH_CHECK(a.K % 8 == 0 && a.N % 8 == 0, "K and N must be multiples of 8");
  TORCH_CHECK(w1.size(1) == 2 * static_cast<int64_t>(a.N) && w1.size(2) == a.K &&
              w2.size(0) == a.E_local && w2.size(1) == a.K &&
              topk_ids.size(0) == a.M && topk_weights.size(0) == a.M &&
              topk_weights.size(1) == a.topk && out.size(0) == a.M && out.size(1) == a.K);

  const int64_t total_pairs_i64 = static_cast<int64_t>(a.M) * a.topk;
  TORCH_CHECK(total_pairs_i64 <= INT32_MAX && inter.numel() >= total_pairs_i64 * a.N);
  a.regime1 = (a.M == 1 || (a.M <= 4 && a.E_local >= 32));
  if (!a.regime1) {
    const int64_t max_tiles = total_pairs_i64 / 32 + 2 * static_cast<int64_t>(a.E_local) + 4;
    const int64_t need_i32 =
        3 * static_cast<int64_t>(a.E_local) + 8 + total_pairs_i64 + 3 * max_tiles;
    TORCH_CHECK(cache3.numel() >= total_pairs_i64 * a.K && scratch_i32.numel() >= need_i32);
  }
  a.has_emap = expert_map.has_value() && expert_map->defined();
  a.emap_ptr = nullptr;
  a.E_global = a.E_local;
  if (a.has_emap) {
    TORCH_CHECK(expert_map->is_cuda() && expert_map->device() == dev &&
                expert_map->dtype() == torch::kInt32 && expert_map->is_contiguous() &&
                expert_map->dim() == 1 && expert_map->size(0) > 0 &&
                expert_map->size(0) <= INT32_MAX);
    a.emap_ptr = expert_map->data_ptr<int32_t>();
    a.E_global = static_cast<int32_t>(expert_map->size(0));
  }
  return a;
}

template <bool IS_BF16, int ACT_TYPE>
void dispatch_moe_impl(
    const void* x_orig_ptr,
    const half* w1_ptr,
    const half* w2_ptr,
    const int16_t* ew1_exp_ptr,
    const int16_t* ew1_rows_ptr,
    const int16_t* ew2_exp_ptr,
    const int16_t* ew2_rows_ptr,
    const float* tw_ptr,
    const int32_t* ids_ptr,
    void* inter_ptr,
    void* cache3_ptr,
    int32_t* scratch_ptr,
    int64_t scratch_numel,
    half* x16_ptr,
    int16_t* ex_ptr,
    int16_t* ei_ptr,
    void* out_ptr,
    const MoeCommonArgs& a,
    int dev_idx,
    cudaStream_t stream) {
  if (a.regime1) {
    dim3 g1((a.N + 1) / 2, a.M * a.topk);
    moe_smallm_w1_silu_kernel<IS_BF16, ACT_TYPE><<<g1, 128, 0, stream>>>(
        x_orig_ptr, w1_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
        ids_ptr, a.emap_ptr, a.N, a.K, a.topk, a.E_global, a.E_local);
    dim3 g2((a.K + 3) / 4, a.M);
    if (a.has_emap) {
      moe_smallm_w2_sum_kernel<true, IS_BF16><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, ew2_exp_ptr, ew2_rows_ptr, tw_ptr, ids_ptr,
          a.emap_ptr, out_ptr, a.N, a.K, a.topk, a.E_global, a.E_local);
    } else {
      moe_smallm_w2_sum_kernel<false, IS_BF16><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, ew2_exp_ptr, ew2_rows_ptr, tw_ptr, ids_ptr,
          nullptr, out_ptr, a.N, a.K, a.topk, a.E_global, a.E_local);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const half* x_gemm_ptr = reinterpret_cast<const half*>(x_orig_ptr);
  if constexpr (IS_BF16) {
    const bool x_vec_ok =
        (reinterpret_cast<uintptr_t>(x_orig_ptr) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(x16_ptr) & 15u) == 0u &&
        (a.K & 7) == 0 && a.K <= 4096;
    if (x_vec_ok) {
      const int32_t k8 = a.K >> 3;
      if (k8 <= 256) {
        moe_quantize_x_1pass_kernel<64, 4><<<a.M, 64, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_orig_ptr),
            reinterpret_cast<uint4*>(x16_ptr), ex_ptr, a.M, k8);
      } else {
        moe_quantize_x_1pass_kernel<128, 4><<<a.M, 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_orig_ptr),
            reinterpret_cast<uint4*>(x16_ptr), ex_ptr, a.M, k8);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      C10_CUDA_CHECK(volta_bf16::core::quantize_rows(
          reinterpret_cast<const __nv_bfloat16*>(x_orig_ptr),
          reinterpret_cast<__half*>(x16_ptr), ex_ptr,
          a.M, a.K, a.K, 1, a.K, volta_bf16::core::kDefaultTargetExp, stream));
    }
    x_gemm_ptr = x16_ptr;
  }

  const int32_t total_pairs = a.M * a.topk;
  const int32_t avg_tok_per_expert = total_pairs / (a.E_global > 0 ? a.E_global : 1);

  auto maybe_quantize_inter = [&](const int32_t* total_local_pairs_ptr) {
    if constexpr (IS_BF16) {
      const bool aligned16 = (reinterpret_cast<uintptr_t>(inter_ptr) & 15u) == 0u;
      if (aligned16 && a.N <= 1024 && (a.N & 7) == 0) {
        const int32_t n8 = a.N >> 3;
        uint4* inter_u4 = reinterpret_cast<uint4*>(inter_ptr);
        if (n8 <= 16) {
          moe_quantize_inter_subwarp_kernel<16, 1>
              <<<(total_pairs + 15) / 16, 256, 0, stream>>>(
                  inter_u4, ei_ptr, total_pairs, n8, total_local_pairs_ptr);
        } else if (n8 <= 32) {
          moe_quantize_inter_subwarp_kernel<32, 1>
              <<<(total_pairs + 7) / 8, 256, 0, stream>>>(
                  inter_u4, ei_ptr, total_pairs, n8, total_local_pairs_ptr);
        } else if (n8 <= 64) {
          moe_quantize_inter_subwarp_kernel<32, 2>
              <<<(total_pairs + 7) / 8, 256, 0, stream>>>(
                  inter_u4, ei_ptr, total_pairs, n8, total_local_pairs_ptr);
        } else {
          moe_quantize_inter_subwarp_kernel<32, 4>
              <<<(total_pairs + 7) / 8, 256, 0, stream>>>(
                  inter_u4, ei_ptr, total_pairs, n8, total_local_pairs_ptr);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      } else {
        C10_CUDA_CHECK(volta_bf16::core::quantize_rows_inplace(
            reinterpret_cast<__nv_bfloat16*>(inter_ptr), ei_ptr,
            total_pairs, a.N, a.N, total_local_pairs_ptr,
            volta_bf16::core::kDefaultTargetExp, stream));
      }
    }
  };

  if (a.M <= 32 || (a.M <= 64 && avg_tok_per_expert <= 3)) {
    constexpr int FMA_MAX = 4;
    const int32_t max_fma = (a.E_local < total_pairs) ? a.E_local : total_pairs;
    const int32_t sm_b1 = total_pairs / 32 + a.E_local;
    const int32_t sm_b2 = total_pairs / (FMA_MAX + 1);
    const int32_t max_sm = ((sm_b1 < sm_b2) ? sm_b1 : sm_b2) + 1;
    TORCH_CHECK(scratch_numel >= static_cast<int64_t>(8) + 3LL * (max_fma + max_sm) + total_pairs);

    int32_t* num_fma_ptr = scratch_ptr;
    int32_t* num_sm_ptr = num_fma_ptr + 1;
    int32_t* total_local_pairs_ptr = num_fma_ptr + 2;
    int32_t* fma_expert = num_fma_ptr + 8;
    int32_t* fma_start = fma_expert + max_fma;
    int32_t* fma_count = fma_start + max_fma;
    int32_t* sm_expert = fma_count + max_fma;
    int32_t* sm_start = sm_expert + max_sm;
    int32_t* sm_count = sm_start + max_sm;
    int32_t* sorted_pairs = sm_count + max_sm;

    moe_group_2bucket_fma_kernel<512, FMA_MAX><<<1, 256, 0, stream>>>(
        ids_ptr, a.emap_ptr, num_fma_ptr, fma_expert, fma_start, fma_count,
        num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs,
        total_pairs, a.E_global, a.E_local);

    auto launch_r2 = [&](auto tag_small) {
      constexpr int TM = decltype(tag_small)::value ? 2 : 4;
      constexpr int NW = decltype(tag_small)::value ? 2 : 4;
      constexpr int NHW = decltype(tag_small)::value ? 4 : 8;
      constexpr int RPT2 = 2;
      moe_w1_silu_nosync_kernel<TM, NW, IS_BF16, ACT_TYPE>
          <<<dim3((a.N + NW - 1) / NW, max_fma), NW * WARP_SIZE, 0, stream>>>(
              x_gemm_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
              num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, a.N, a.K, a.topk);
      moe_v6_w13_small_bk128_kernel<IS_BF16, ACT_TYPE>
          <<<dim3((a.N + 63) / 64, max_sm), 256, 0, stream>>>(
              x_gemm_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, a.N, a.K, a.topk);
      maybe_quantize_inter(total_local_pairs_ptr);
      moe_w2_coalesced_kernel<TM, NHW, RPT2, IS_BF16>
          <<<dim3((a.K + NHW * RPT2 - 1) / (NHW * RPT2), max_fma), NHW * 16, 0, stream>>>(
              reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
              ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
              num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, a.N, a.K);
      moe_v6_w2_small_bk128_kernel<IS_BF16>
          <<<dim3((a.K + 127) / 128, max_sm), 256, 0, stream>>>(
              reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
              ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, a.N, a.K);
    };
    if (a.M <= 8) launch_r2(std::true_type{});
    else launch_r2(std::false_type{});
  } else {
    prewarm_moe_big_smem_for_device(dev_idx);
    constexpr size_t SMEM_BIG = (128 + 256) * 8 * sizeof(uint4);
    constexpr size_t SMEM_W13 =
        IS_BF16 ? (SMEM_BIG + (128 + 2 * 128) * sizeof(int16_t) + 8 * sizeof(uint32_t)) : SMEM_BIG;
    constexpr size_t SMEM_W2 =
        IS_BF16 ? (SMEM_BIG + (128 + 256) * sizeof(float) + (128 + 256) * sizeof(int16_t) +
                   12 * sizeof(uint32_t))
                : SMEM_BIG;

    const int32_t small_thresh = (avg_tok_per_expert >= 200) ? 0 : 32;
    const int32_t bound_by_exp = total_pairs / 128 + a.E_local + 1;
    const int32_t bound_by_cnt = total_pairs / (small_thresh + 1) + 1;
    const int32_t max_big = (bound_by_exp < bound_by_cnt) ? bound_by_exp : bound_by_cnt;
    const int32_t max_sm =
        (small_thresh > 0) ? ((a.E_local < total_pairs) ? a.E_local : total_pairs) : 0;
    TORCH_CHECK(scratch_numel >=
                static_cast<int64_t>(2 * a.E_local + 8) + 3LL * (max_big + max_sm) + total_pairs);

    int32_t* expert_counts = scratch_ptr;
    int32_t* expert_write_pos = expert_counts + a.E_local;
    int32_t* num_big_ptr = expert_write_pos + a.E_local;
    int32_t* num_sm_ptr = num_big_ptr + 1;
    int32_t* total_local_pairs_ptr = num_big_ptr + 2;
    int32_t* big_expert = num_big_ptr + 8;
    int32_t* big_start = big_expert + max_big;
    int32_t* big_count = big_start + max_big;
    int32_t* sm_expert = big_count + max_big;
    int32_t* sm_start = sm_expert + max_sm;
    int32_t* sm_count = sm_start + max_sm;
    int32_t* sorted_pairs = sm_count + max_sm;

    if (total_pairs <= 4096) {
      moe_group_2bucket_hmma_kernel<512><<<1, 256, 0, stream>>>(
          ids_ptr, a.emap_ptr, num_big_ptr, big_expert, big_start, big_count,
          num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs,
          total_pairs, a.E_global, a.E_local, small_thresh);
    } else {
      C10_CUDA_CHECK(cudaMemsetAsync(
          expert_counts, 0, static_cast<size_t>(a.E_local) * sizeof(int32_t), stream));
      const int hist_blocks = std::max(1, std::min(160, (total_pairs + 255) / 256));
      moe_prefill_hist_kernel<512><<<hist_blocks, 256, 0, stream>>>(
          ids_ptr, a.emap_ptr, expert_counts, total_pairs, a.E_global, a.E_local);
      moe_prefill_scan_2bucket_kernel<<<1, 256, 0, stream>>>(
          expert_counts, expert_write_pos, num_big_ptr, big_expert, big_start, big_count,
          num_sm_ptr, sm_expert, sm_start, sm_count, a.E_local, small_thresh);
      moe_prefill_scatter_kernel<512><<<hist_blocks, 256, 0, stream>>>(
          ids_ptr, a.emap_ptr, expert_write_pos, sorted_pairs, total_pairs, a.E_global, a.E_local);
    }

    moe_v6_w13_big_kernel<IS_BF16, ACT_TYPE>
        <<<dim3((a.N + 127) / 128, max_big), 256, SMEM_W13, stream>>>(
            x_gemm_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
            num_big_ptr, big_expert, big_start, big_count, sorted_pairs, a.N, a.K, a.topk);
    if (max_sm > 0) {
      moe_v6_w13_small_bk128_kernel<IS_BF16, ACT_TYPE>
          <<<dim3((a.N + 63) / 64, max_sm), 256, 0, stream>>>(
              x_gemm_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, a.N, a.K, a.topk);
    }
    maybe_quantize_inter(total_local_pairs_ptr);
    moe_v6_w2_big_kernel<IS_BF16>
        <<<dim3((a.K + 255) / 256, max_big), 256, SMEM_W2, stream>>>(
            reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
            ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
            num_big_ptr, big_expert, big_start, big_count, sorted_pairs, a.N, a.K);
    if (max_sm > 0) {
      moe_v6_w2_small_bk128_kernel<IS_BF16>
          <<<dim3((a.K + 127) / 128, max_sm), 256, 0, stream>>>(
              reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
              ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, a.N, a.K);
    }
  }

  if (a.has_emap) {
    moe_sum_vec8_ep_kernel<IS_BF16><<<a.M, 256, 0, stream>>>(
        cache3_ptr, ids_ptr, a.emap_ptr, out_ptr, a.M, a.topk, a.K, a.E_global, a.E_local);
  } else {
    const int total_vecs = a.M * (a.K >> 3);
    moe_sum_vec8_dense_kernel<IS_BF16><<<(total_vecs + 255) / 256, 256, 0, stream>>>(
        cache3_ptr, out_ptr, a.M, a.topk, a.K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

at::Tensor moe_decode_fp16(
    const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w2,
    const at::Tensor& topk_weights, const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& expert_map,
    at::Tensor& inter, at::Tensor& cache3, at::Tensor& scratch_i32, at::Tensor& out) {
  const auto a = moe_validate_common(
      x, w1, w2, topk_weights, topk_ids, expert_map, inter, cache3, scratch_i32, out,
      torch::kFloat16);
  if (a.M == 0) return out;
  const auto dev = x.device();
  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  dispatch_moe_impl<false, 0>(
      x.data_ptr(), reinterpret_cast<const half*>(w1.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(w2.data_ptr<at::Half>()),
      nullptr, nullptr, nullptr, nullptr,
      topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
      inter.data_ptr(), cache3.data_ptr(), scratch_i32.data_ptr<int32_t>(),
      scratch_i32.numel(), nullptr, nullptr, nullptr, out.data_ptr(),
      a, dev.index(), stream);
  return out;
}

at::Tensor moe_decode_bf16_packed(
    const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w2,
    const c10::optional<at::Tensor>& ew1_exp, const c10::optional<at::Tensor>& ew1_rows,
    const c10::optional<at::Tensor>& ew2_exp, const c10::optional<at::Tensor>& ew2_rows,
    const at::Tensor& topk_weights, const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& expert_map,
    at::Tensor& inter, at::Tensor& cache3, at::Tensor& scratch_i32,
    at::Tensor& x16_ws, at::Tensor& ex_ws, at::Tensor& ei_ws,
    at::Tensor& out, int64_t act_type) {
  TORCH_CHECK(act_type == 0 || act_type == 1, "act_type must be 0 (silu) or 1 (gelu_tanh)");
  const auto a = moe_validate_common(
      x, w1, w2, topk_weights, topk_ids, expert_map, inter, cache3, scratch_i32, out,
      torch::kBFloat16);
  const auto dev = x.device();
  TORCH_CHECK(x16_ws.is_cuda() && x16_ws.device() == dev && x16_ws.dtype() == torch::kFloat16 &&
              x16_ws.is_contiguous() && ex_ws.is_cuda() && ex_ws.device() == dev &&
              ex_ws.dtype() == torch::kInt16 && ex_ws.is_contiguous() &&
              ei_ws.is_cuda() && ei_ws.device() == dev && ei_ws.dtype() == torch::kInt16 &&
              ei_ws.is_contiguous());

  auto check_ew = [&](const c10::optional<at::Tensor>& exp_opt,
                      const c10::optional<at::Tensor>& rows_opt,
                      int64_t expected_rows,
                      const int16_t*& exp_p, const int16_t*& rows_p) {
    const bool he = exp_opt.has_value() && exp_opt->defined();
    const bool hr = rows_opt.has_value() && rows_opt->defined();
    TORCH_CHECK(he != hr, "moe_decode_bf16_packed requires exactly one of exp or rows");
    if (he) {
      TORCH_CHECK(exp_opt->is_cuda() && exp_opt->device() == dev &&
                  exp_opt->dtype() == torch::kInt16 && exp_opt->is_contiguous() &&
                  exp_opt->dim() == 1 && exp_opt->size(0) == a.E_local);
      exp_p = exp_opt->data_ptr<int16_t>();
    } else {
      TORCH_CHECK(rows_opt->is_cuda() && rows_opt->device() == dev &&
                  rows_opt->dtype() == torch::kInt16 && rows_opt->is_contiguous() &&
                  rows_opt->dim() == 2 && rows_opt->size(0) == a.E_local &&
                  rows_opt->size(1) == expected_rows);
      rows_p = rows_opt->data_ptr<int16_t>();
    }
  };
  const int16_t *ew1_exp_p = nullptr, *ew1_rows_p = nullptr;
  const int16_t *ew2_exp_p = nullptr, *ew2_rows_p = nullptr;
  check_ew(ew1_exp, ew1_rows, 2 * static_cast<int64_t>(a.N), ew1_exp_p, ew1_rows_p);
  check_ew(ew2_exp, ew2_rows, a.K, ew2_exp_p, ew2_rows_p);

  if (!a.regime1) {
    TORCH_CHECK(x16_ws.numel() >= static_cast<int64_t>(a.M) * a.K &&
                ex_ws.numel() >= a.M &&
                ei_ws.numel() >= static_cast<int64_t>(a.M) * a.topk);
  }
  if (a.M == 0) return out;
  TORCH_CHECK(
      volta_bf16::core::is_aligned16(x.data_ptr()) &&
      volta_bf16::core::is_aligned16(w1.data_ptr()) &&
      volta_bf16::core::is_aligned16(w2.data_ptr()) &&
      volta_bf16::core::is_aligned16(inter.data_ptr()) &&
      volta_bf16::core::is_aligned16(out.data_ptr()) &&
      (a.regime1 || (volta_bf16::core::is_aligned16(cache3.data_ptr()) &&
                     volta_bf16::core::is_aligned16(x16_ws.data_ptr()))));

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  const half* w1_p = reinterpret_cast<const half*>(w1.data_ptr<at::Half>());
  const half* w2_p = reinterpret_cast<const half*>(w2.data_ptr<at::Half>());
  half* x16_p = reinterpret_cast<half*>(x16_ws.data_ptr<at::Half>());
  if (act_type == 0) {
    dispatch_moe_impl<true, 0>(
        x.data_ptr(), w1_p, w2_p, ew1_exp_p, ew1_rows_p, ew2_exp_p, ew2_rows_p,
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
        inter.data_ptr(), cache3.data_ptr(), scratch_i32.data_ptr<int32_t>(),
        scratch_i32.numel(), x16_p, ex_ws.data_ptr<int16_t>(), ei_ws.data_ptr<int16_t>(),
        out.data_ptr(), a, dev.index(), stream);
  } else {
    dispatch_moe_impl<true, 1>(
        x.data_ptr(), w1_p, w2_p, ew1_exp_p, ew1_rows_p, ew2_exp_p, ew2_rows_p,
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
        inter.data_ptr(), cache3.data_ptr(), scratch_i32.data_ptr<int32_t>(),
        scratch_i32.numel(), x16_p, ex_ws.data_ptr<int16_t>(), ei_ws.data_ptr<int16_t>(),
        out.data_ptr(), a, dev.index(), stream);
  }
  return out;
}

}  // namespace attpatt_v100
