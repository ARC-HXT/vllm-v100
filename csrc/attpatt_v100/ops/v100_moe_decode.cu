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
#include "v100_bf16_attn_common.cuh"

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
#include <tuple>
#include <unordered_set>

namespace attpatt_v100 {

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

__device__ __forceinline__ void moe_st_cs_b2(__nv_bfloat162* p, __nv_bfloat162 v) {
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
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

__device__ __forceinline__ uint32_t moe_bf16x2_ldexp_to_half2_bits(
    uint32_t b2_bits, int shift) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  const float f0 = volta_bf16::core::bf16_to_f32_fast(u0);
  const float f1 = volta_bf16::core::bf16_to_f32_fast(u1);
  const __half2 h2 = __floats2half2_rn(ldexpf(f0, shift), ldexpf(f1, shift));
  uint32_t out_bits;
  std::memcpy(&out_bits, &h2, sizeof(out_bits));
  return out_bits;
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
// 0. Load-Time Audited In-Place 3D MoE BF16->FP16 Weight Packing
//    Read-only NaN/Inf check -> per-expert audit -> smart per-row upgrade
//    (ONLY when per-row strictly reduces loss_count or max_abs_err) -> in-place pack.
// ---------------------------------------------------------------------------
namespace {

static_assert(
    sizeof(unsigned long long) == sizeof(uint64_t),
    "uint64_t atomicAdd size mismatch");

__device__ __forceinline__ float moe_ro_fmax_and_nf_bf16x2(
    float amax, uint32_t b2_bits, uint32_t& nonfinite) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  if ((u0 & 0x7F80u) == 0x7F80u) {
    nonfinite = 1u;
  } else {
    amax = fmaxf(amax, fabsf(volta_bf16::core::bf16_to_f32_fast(u0)));
  }
  if ((u1 & 0x7F80u) == 0x7F80u) {
    nonfinite = 1u;
  } else {
    amax = fmaxf(amax, fabsf(volta_bf16::core::bf16_to_f32_fast(u1)));
  }
  return amax;
}

__device__ __forceinline__ uint64_t moe_ro_audit_bf16_elem(
    uint16_t u, int shift, float& max_err) {
  if ((u & 0x7F80u) == 0x7F80u) {
    return 1ULL;
  }
  const float f = volta_bf16::core::bf16_to_f32_fast(u);
  const __half h = __float2half_rn(ldexpf(f, shift));
  const __nv_bfloat16 r = __float2bfloat16_rn(ldexpf(__half2float(h), -shift));
  const uint16_t r_bits = volta_bf16::core::bf16_to_u16(r);
  if (r_bits != u) {
    max_err = fmaxf(max_err, fabsf(f - __bfloat162float(r)));
    return 1ULL;
  }
  return 0ULL;
}

__device__ __forceinline__ uint64_t moe_ro_audit_bf16x2(
    uint32_t b2_bits, int shift, float& max_err) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  return moe_ro_audit_bf16_elem(u0, shift, max_err) +
         moe_ro_audit_bf16_elem(u1, shift, max_err);
}

__global__ void __launch_bounds__(256) bf16_moe_ro_exp_amax_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ exp_max_bits,
    uint32_t* __restrict__ nonfinite_flag,
    int64_t elems_per_exp8) {
  const int64_t e = static_cast<int64_t>(blockIdx.y);
  const uint4* xv = reinterpret_cast<const uint4*>(x) + e * elems_per_exp8;
  float amax = 0.0f;
  uint32_t nonfinite = 0u;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elems_per_exp8;
       i += stride) {
    const uint4 v = __ldg(xv + i);
    amax = moe_ro_fmax_and_nf_bf16x2(amax, v.x, nonfinite);
    amax = moe_ro_fmax_and_nf_bf16x2(amax, v.y, nonfinite);
    amax = moe_ro_fmax_and_nf_bf16x2(amax, v.z, nonfinite);
    amax = moe_ro_fmax_and_nf_bf16x2(amax, v.w, nonfinite);
  }
  if (__any_sync(0xFFFFFFFFu, nonfinite != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(nonfinite_flag, 1u);
  }
  __shared__ float smem[32];
  amax = volta_bf16::core::block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.0f) {
    atomicMax(exp_max_bits + e, __float_as_uint(amax));
  }
}

__global__ void __launch_bounds__(256) bf16_moe_ro_exp_amax_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ exp_max_bits,
    uint32_t* __restrict__ nonfinite_flag,
    int64_t elems_per_exp) {
  const int64_t e = static_cast<int64_t>(blockIdx.y);
  const __nv_bfloat16* xe = x + e * elems_per_exp;
  float amax = 0.0f;
  uint32_t nonfinite = 0u;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elems_per_exp;
       i += stride) {
    const uint16_t u = volta_bf16::core::bf16_to_u16(__ldg(xe + i));
    if ((u & 0x7F80u) == 0x7F80u) {
      nonfinite = 1u;
    } else {
      amax = fmaxf(amax, fabsf(volta_bf16::core::bf16_to_f32_fast(u)));
    }
  }
  if (__any_sync(0xFFFFFFFFu, nonfinite != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(nonfinite_flag, 1u);
  }
  __shared__ float smem[32];
  amax = volta_bf16::core::block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.0f) {
    atomicMax(exp_max_bits + e, __float_as_uint(amax));
  }
}

__global__ void __launch_bounds__(256) bf16_moe_ro_finalize_exp_kernel(
    const uint32_t* __restrict__ exp_max_bits,
    int16_t* __restrict__ ew_exp,
    int64_t E_local,
    int target_exp) {
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e < E_local) {
    const float amax = __uint_as_float(exp_max_bits[e]);
    ew_exp[e] = static_cast<int16_t>(
        volta_bf16::core::compute_scale_exp(amax, target_exp));
  }
}

__global__ void __launch_bounds__(256) bf16_moe_ro_exp_audit_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ ew_exp,
    uint64_t* __restrict__ loss_out,
    uint32_t* __restrict__ max_err_bits_out,
    int64_t elems_per_exp8) {
  const int64_t e = static_cast<int64_t>(blockIdx.y);
  const int shift = -static_cast<int>(__ldg(ew_exp + e));
  const uint4* xv = reinterpret_cast<const uint4*>(x) + e * elems_per_exp8;
  uint64_t local_loss = 0ULL;
  float local_err = 0.0f;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elems_per_exp8;
       i += stride) {
    const uint4 v = __ldg(xv + i);
    local_loss += moe_ro_audit_bf16x2(v.x, shift, local_err);
    local_loss += moe_ro_audit_bf16x2(v.y, shift, local_err);
    local_loss += moe_ro_audit_bf16x2(v.z, shift, local_err);
    local_loss += moe_ro_audit_bf16x2(v.w, shift, local_err);
  }
  __shared__ uint64_t smem_u64[32];
  __shared__ float smem_f32[32];
  const uint64_t blk_loss = volta_bf16::core::block_sum_u64(local_loss, smem_u64);
  const float blk_err = volta_bf16::core::block_max_f32(local_err, smem_f32);
  if (threadIdx.x == 0) {
    if (blk_loss != 0ULL) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(loss_out),
          static_cast<unsigned long long>(blk_loss));
    }
    if (blk_err > 0.0f) {
      atomicMax(max_err_bits_out, __float_as_uint(blk_err));
    }
  }
}

__global__ void __launch_bounds__(256) bf16_moe_ro_exp_audit_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ ew_exp,
    uint64_t* __restrict__ loss_out,
    uint32_t* __restrict__ max_err_bits_out,
    int64_t elems_per_exp) {
  const int64_t e = static_cast<int64_t>(blockIdx.y);
  const int shift = -static_cast<int>(__ldg(ew_exp + e));
  const __nv_bfloat16* xe = x + e * elems_per_exp;
  uint64_t local_loss = 0ULL;
  float local_err = 0.0f;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elems_per_exp;
       i += stride) {
    const uint16_t u = volta_bf16::core::bf16_to_u16(__ldg(xe + i));
    local_loss += moe_ro_audit_bf16_elem(u, shift, local_err);
  }
  __shared__ uint64_t smem_u64[32];
  __shared__ float smem_f32[32];
  const uint64_t blk_loss = volta_bf16::core::block_sum_u64(local_loss, smem_u64);
  const float blk_err = volta_bf16::core::block_max_f32(local_err, smem_f32);
  if (threadIdx.x == 0) {
    if (blk_loss != 0ULL) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(loss_out),
          static_cast<unsigned long long>(blk_loss));
    }
    if (blk_err > 0.0f) {
      atomicMax(max_err_bits_out, __float_as_uint(blk_err));
    }
  }
}

__global__ void __launch_bounds__(256) bf16_moe_ro_rows_audit_kernel(
    const __nv_bfloat16* __restrict__ x,
    int16_t* __restrict__ ew_rows,
    uint64_t* __restrict__ loss_out,
    uint32_t* __restrict__ max_err_bits_out,
    int64_t total_rows,
    int64_t C,
    int target_exp) {
  __shared__ float smem_f32[32];
  __shared__ uint64_t smem_u64[32];
  uint64_t accum_loss = 0ULL;
  float accum_err = 0.0f;

  for (int64_t row = static_cast<int64_t>(blockIdx.x);
       row < total_rows;
       row += static_cast<int64_t>(gridDim.x)) {
    const __nv_bfloat16* rp = x + row * C;
    float amax = 0.0f;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
      const uint16_t u = volta_bf16::core::bf16_to_u16(__ldg(rp + c));
      if ((u & 0x7F80u) != 0x7F80u) {
        amax = fmaxf(amax, fabsf(volta_bf16::core::bf16_to_f32_fast(u)));
      }
    }
    amax = volta_bf16::core::block_max_f32(amax, smem_f32);
    const int e_row = volta_bf16::core::compute_scale_exp(amax, target_exp);
    if (threadIdx.x == 0) {
      ew_rows[row] = static_cast<int16_t>(e_row);
    }
    const int shift = -e_row;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
      const uint16_t u = volta_bf16::core::bf16_to_u16(__ldg(rp + c));
      accum_loss += moe_ro_audit_bf16_elem(u, shift, accum_err);
    }
  }
  const uint64_t blk_loss = volta_bf16::core::block_sum_u64(accum_loss, smem_u64);
  const float blk_err = volta_bf16::core::block_max_f32(accum_err, smem_f32);
  if (threadIdx.x == 0) {
    if (blk_loss != 0ULL) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(loss_out),
          static_cast<unsigned long long>(blk_loss));
    }
    if (blk_err > 0.0f) {
      atomicMax(max_err_bits_out, __float_as_uint(blk_err));
    }
  }
}

__global__ void __launch_bounds__(256) bf16_moe_convert_exp_inplace_vec_kernel(
    uint4* __restrict__ buf,
    const int16_t* __restrict__ ew_exp,
    int64_t elems_per_exp8) {
  const int64_t e = static_cast<int64_t>(blockIdx.y);
  const int shift = -static_cast<int>(__ldg(ew_exp + e));
  uint4* be = buf + e * elems_per_exp8;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elems_per_exp8;
       i += stride) {
    const uint4 v = be[i];
    uint4 out;
    out.x = moe_bf16x2_ldexp_to_half2_bits(v.x, shift);
    out.y = moe_bf16x2_ldexp_to_half2_bits(v.y, shift);
    out.z = moe_bf16x2_ldexp_to_half2_bits(v.z, shift);
    out.w = moe_bf16x2_ldexp_to_half2_bits(v.w, shift);
    be[i] = out;
  }
}

__global__ void __launch_bounds__(256) bf16_moe_convert_exp_inplace_general_kernel(
    uint16_t* __restrict__ buf,
    const int16_t* __restrict__ ew_exp,
    int64_t elems_per_exp) {
  const int64_t e = static_cast<int64_t>(blockIdx.y);
  const int shift = -static_cast<int>(__ldg(ew_exp + e));
  uint16_t* be = buf + e * elems_per_exp;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < elems_per_exp;
       i += stride) {
    const float f = volta_bf16::core::bf16_to_f32_fast(be[i]);
    const __half h = __float2half_rn(ldexpf(f, shift));
    uint16_t out_bits;
    std::memcpy(&out_bits, &h, sizeof(out_bits));
    be[i] = out_bits;
  }
}

__global__ void __launch_bounds__(256) bf16_moe_convert_rows_inplace_vec_kernel(
    uint4* __restrict__ buf,
    const int16_t* __restrict__ ew_rows,
    int64_t total_rows,
    int64_t C8) {
  for (int64_t row = static_cast<int64_t>(blockIdx.x);
       row < total_rows;
       row += static_cast<int64_t>(gridDim.x)) {
    const int shift = -static_cast<int>(__ldg(ew_rows + row));
    uint4* rp = buf + row * C8;
    for (int64_t c = threadIdx.x; c < C8; c += blockDim.x) {
      const uint4 v = rp[c];
      uint4 out;
      out.x = moe_bf16x2_ldexp_to_half2_bits(v.x, shift);
      out.y = moe_bf16x2_ldexp_to_half2_bits(v.y, shift);
      out.z = moe_bf16x2_ldexp_to_half2_bits(v.z, shift);
      out.w = moe_bf16x2_ldexp_to_half2_bits(v.w, shift);
      rp[c] = out;
    }
  }
}

__global__ void __launch_bounds__(256) bf16_moe_convert_rows_inplace_general_kernel(
    uint16_t* __restrict__ buf,
    const int16_t* __restrict__ ew_rows,
    int64_t total_rows,
    int64_t C) {
  for (int64_t row = static_cast<int64_t>(blockIdx.x);
       row < total_rows;
       row += static_cast<int64_t>(gridDim.x)) {
    const int shift = -static_cast<int>(__ldg(ew_rows + row));
    uint16_t* rp = buf + row * C;
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
      const float f = volta_bf16::core::bf16_to_f32_fast(rp[c]);
      const __half h = __float2half_rn(ldexpf(f, shift));
      uint16_t out_bits;
      std::memcpy(&out_bits, &h, sizeof(out_bits));
      rp[c] = out_bits;
    }
  }
}

}  // namespace

std::tuple<at::Tensor, int64_t, int64_t, double> bf16_pack_moe_weight_inplace_auto(
    at::Tensor& w_buf,
    at::Tensor& ws_buf,
    int64_t target_exp) {
  TORCH_CHECK(
      w_buf.is_cuda() && w_buf.dtype() == torch::kBFloat16 &&
          w_buf.dim() == 3 && w_buf.is_contiguous(),
      "bf16_pack_moe_weight_inplace_auto expects contiguous 3D CUDA bfloat16 tensor");
  const auto dev = w_buf.device();
  TORCH_CHECK(
      ws_buf.is_cuda() && ws_buf.device() == dev &&
          (ws_buf.dtype() == torch::kInt32 || ws_buf.dtype() == torch::kUInt32) &&
          ws_buf.is_contiguous() && ws_buf.numel() >= 1,
      "bf16_pack_moe_weight_inplace_auto expects contiguous CUDA int32/uint32 ws_buf (>=1 elem)");
  TORCH_CHECK(
      target_exp >= -1000 && target_exp <= 1000,
      "bf16_pack_moe_weight_inplace_auto target_exp out of range: ", target_exp);

  const int64_t E_local = w_buf.size(0);
  const int64_t R = w_buf.size(1);
  const int64_t C = w_buf.size(2);
  TORCH_CHECK(
      E_local <= 65535,
      "bf16_pack_moe_weight_inplace_auto supports E_local <= 65535, got ", E_local);

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();

  at::Tensor ew_exp = at::empty({E_local}, w_buf.options().dtype(torch::kInt16));
  const int64_t elems_per_exp = R * C;
  if (E_local == 0 || elems_per_exp == 0) {
    ew_exp.zero_();
    w_buf.unsafeGetTensorImpl()->bump_version();
    return {ew_exp, 0, 0, 0.0};
  }

  at::Tensor exp_max_bits_t =
      (ws_buf.numel() >= E_local)
          ? ws_buf
          : at::empty({E_local}, w_buf.options().dtype(torch::kInt32));
  uint32_t* exp_max_bits = reinterpret_cast<uint32_t*>(exp_max_bits_t.data_ptr());
  C10_CUDA_CHECK(cudaMemsetAsync(
      exp_max_bits, 0, static_cast<size_t>(E_local) * sizeof(uint32_t), stream));

  // [0]: loss_exp_u64, [1]: nonfinite_u32, [2]: max_err_exp_bits_u32,
  // [3]: loss_row_u64, [4]: max_err_row_bits_u32
  at::Tensor audit_dev = at::zeros({5}, w_buf.options().dtype(torch::kInt64));
  uint64_t* audit_u64 = reinterpret_cast<uint64_t*>(audit_dev.data_ptr<int64_t>());
  uint64_t* loss_exp_u64 = audit_u64 + 0;
  uint32_t* nonfinite_u32 = reinterpret_cast<uint32_t*>(audit_u64 + 1);
  uint32_t* max_err_exp_u32 = reinterpret_cast<uint32_t*>(audit_u64 + 2);
  uint64_t* loss_row_u64 = audit_u64 + 3;
  uint32_t* max_err_row_u32 = reinterpret_cast<uint32_t*>(audit_u64 + 4);

  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(w_buf.data_ptr());
  const bool vec_exp_ok =
      ((elems_per_exp & 7) == 0) && volta_bf16::core::is_aligned16(x_ptr);
  const int max_bpe = std::max<int>(1, static_cast<int>(2048 / std::max<int64_t>(1, E_local)));
  const int64_t work_exp = vec_exp_ok ? (elems_per_exp >> 3) : elems_per_exp;
  const int bpe = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>((work_exp + 255) / 256, max_bpe)));
  const dim3 grid_exp(bpe, static_cast<unsigned int>(E_local));

  // Pass 0 + Pass 1 (100% read-only): non-finite guard + per-expert amax & audit.
  if (vec_exp_ok) {
    bf16_moe_ro_exp_amax_vec_kernel<<<grid_exp, 256, 0, stream>>>(
        x_ptr, exp_max_bits, nonfinite_u32, work_exp);
  } else {
    bf16_moe_ro_exp_amax_general_kernel<<<grid_exp, 256, 0, stream>>>(
        x_ptr, exp_max_bits, nonfinite_u32, work_exp);
  }
  bf16_moe_ro_finalize_exp_kernel<<<
      static_cast<int>((E_local + 255) / 256), 256, 0, stream>>>(
      exp_max_bits, ew_exp.data_ptr<int16_t>(), E_local, static_cast<int>(target_exp));
  if (vec_exp_ok) {
    bf16_moe_ro_exp_audit_vec_kernel<<<grid_exp, 256, 0, stream>>>(
        x_ptr, ew_exp.data_ptr<int16_t>(), loss_exp_u64, max_err_exp_u32, work_exp);
  } else {
    bf16_moe_ro_exp_audit_general_kernel<<<grid_exp, 256, 0, stream>>>(
        x_ptr, ew_exp.data_ptr<int16_t>(), loss_exp_u64, max_err_exp_u32, work_exp);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  uint64_t host_audit[5] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
  C10_CUDA_CHECK(cudaMemcpyAsync(
      host_audit, audit_u64, 3 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  const uint64_t loss_exp = host_audit[0];
  const uint32_t nonfinite = static_cast<uint32_t>(host_audit[1] & 0xFFFFFFFFULL);
  const uint32_t max_err_exp_bits = static_cast<uint32_t>(host_audit[2] & 0xFFFFFFFFULL);
  float max_err_exp_f = 0.0f;
  std::memcpy(&max_err_exp_f, &max_err_exp_bits, sizeof(max_err_exp_f));

  TORCH_CHECK(
      nonfinite == 0u,
      "bf16_pack_moe_weight_inplace_auto: non-finite (NaN/Inf) weight detected; "
      "refusing in-place pack so original BF16 tensor remains intact");

  auto launch_pack_per_expert = [&]() {
    if (vec_exp_ok) {
      bf16_moe_convert_exp_inplace_vec_kernel<<<grid_exp, 256, 0, stream>>>(
          reinterpret_cast<uint4*>(w_buf.data_ptr()),
          ew_exp.data_ptr<int16_t>(),
          work_exp);
    } else {
      bf16_moe_convert_exp_inplace_general_kernel<<<grid_exp, 256, 0, stream>>>(
          reinterpret_cast<uint16_t*>(w_buf.data_ptr()),
          ew_exp.data_ptr<int16_t>(),
          work_exp);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };

  if (loss_exp == 0ULL) {
    launch_pack_per_expert();
    w_buf.unsafeGetTensorImpl()->bump_version();
    return {ew_exp, 0, 0, 0.0};
  }

  // Pass 2 (100% read-only): audit per-row; upgrade iff strictly fewer loss OR smaller error.
  const int64_t total_rows = E_local * R;
  at::Tensor ew_rows = at::empty({E_local, R}, w_buf.options().dtype(torch::kInt16));
  const int row_blocks = static_cast<int>(std::min<int64_t>(total_rows, 32768));
  bf16_moe_ro_rows_audit_kernel<<<row_blocks, 256, 0, stream>>>(
      x_ptr,
      ew_rows.data_ptr<int16_t>(),
      loss_row_u64,
      max_err_row_u32,
      total_rows,
      C,
      static_cast<int>(target_exp));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  C10_CUDA_CHECK(cudaMemcpyAsync(
      host_audit + 3, audit_u64 + 3, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));

  const uint64_t loss_row = host_audit[3];
  const uint32_t max_err_row_bits = static_cast<uint32_t>(host_audit[4] & 0xFFFFFFFFULL);
  float max_err_row_f = 0.0f;
  std::memcpy(&max_err_row_f, &max_err_row_bits, sizeof(max_err_row_f));

  const bool use_per_row = (loss_row < loss_exp) || (max_err_row_f < max_err_exp_f);
  if (use_per_row) {
    const bool vec_row_ok = ((C & 7) == 0) && volta_bf16::core::is_aligned16(x_ptr);
    if (vec_row_ok) {
      bf16_moe_convert_rows_inplace_vec_kernel<<<row_blocks, 256, 0, stream>>>(
          reinterpret_cast<uint4*>(w_buf.data_ptr()),
          ew_rows.data_ptr<int16_t>(),
          total_rows,
          C >> 3);
    } else {
      bf16_moe_convert_rows_inplace_general_kernel<<<row_blocks, 256, 0, stream>>>(
          reinterpret_cast<uint16_t*>(w_buf.data_ptr()),
          ew_rows.data_ptr<int16_t>(),
          total_rows,
          C);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    w_buf.unsafeGetTensorImpl()->bump_version();
    return {ew_rows, 1, static_cast<int64_t>(loss_row), static_cast<double>(max_err_row_f)};
  }

  launch_pack_per_expert();
  w_buf.unsafeGetTensorImpl()->bump_version();
  return {ew_exp, 0, static_cast<int64_t>(loss_exp), static_cast<double>(max_err_exp_f)};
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
      if constexpr (IS_BF16) {
        g_acc += dot8_bf16_fp16_fp32(xv0, wg0) + dot8_bf16_fp16_fp32(xv1, wg1);
        u_acc += dot8_bf16_fp16_fp32(xv0, wu0) + dot8_bf16_fp16_fp32(xv1, wu1);
      } else {
        g_acc += dot8_fp16_fp32(xv0, wg0) + dot8_fp16_fp32(xv1, wg1);
        u_acc += dot8_fp16_fp32(xv0, wu0) + dot8_fp16_fp32(xv1, wu1);
      }
    }
    if (kv < k_vecs) {
      const uint4 xv0 = __ldg(x_u4 + kv);
      const uint4 wg0 = __ldg(wg_row + kv);
      const uint4 wu0 = __ldg(wu_row + kv);
      if constexpr (IS_BF16) {
        g_acc += dot8_bf16_fp16_fp32(xv0, wg0);
        u_acc += dot8_bf16_fp16_fp32(xv0, wu0);
      } else {
        g_acc += dot8_fp16_fp32(xv0, wg0);
        u_acc += dot8_fp16_fp32(xv0, wu0);
      }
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
      int ew_g, ew_u;
      if (ew1_rows != nullptr) {
        const int64_t rb = static_cast<int64_t>(e) * (2LL * N) + nr;
        ew_g = static_cast<int>(__ldg(ew1_rows + rb));
        ew_u = static_cast<int>(__ldg(ew1_rows + rb + N));
      } else {
        ew_g = ew_u = static_cast<int>(__ldg(ew1_exp + e));
      }
      g = bf16_ldexp_3step(g, ew_g);
      u = bf16_ldexp_3step(u, ew_u);
      reinterpret_cast<__nv_bfloat16*>(inter_v)[static_cast<int64_t>(pair) * N + nr] =
          __float2bfloat16_rn(moe_act_mul<ACT_TYPE>(g, u));
    } else {
      reinterpret_cast<half*>(inter_v)[static_cast<int64_t>(pair) * N + nr] =
          __float2half(moe_act_mul<ACT_TYPE>(g, u));
    }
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
  if constexpr (!IS_BF16) {
    if constexpr (!HAS_EMAP) {
      int s = half_id;
      for (; s + 2 < topk; s += 4) {
        const int p0 = p_base + s;
        const int p1 = p0 + 2;
        const int32_t e0 = __ldg(topk_ids + p0);
        const int32_t e1 = __ldg(topk_ids + p1);
        const float tw0 = __ldg(topk_weights + p0);
        const float tw1 = __ldg(topk_weights + p1);
        const uint4* i0 = inter_u4 + static_cast<int64_t>(p0) * n_vecs;
        const uint4* i1 = inter_u4 + static_cast<int64_t>(p1) * n_vecs;
        const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
        const uint4* w1 = w2_u4 + (static_cast<int64_t>(e1) * K + kr) * n_vecs;
        for (int nv = hlane; nv < n_vecs; nv += 16) {
          const uint4 iv0 = __ldg(i0 + nv);
          const uint4 wv0 = __ldg(w0 + nv);
          const uint4 iv1 = __ldg(i1 + nv);
          const uint4 wv1 = __ldg(w1 + nv);
          acc = fmaf(tw0, dot8_fp16_fp32(iv0, wv0), acc);
          acc = fmaf(tw1, dot8_fp16_fp32(iv1, wv1), acc);
        }
      }
      if (s < topk) {
        const int p0 = p_base + s;
        const int32_t e0 = __ldg(topk_ids + p0);
        const float tw0 = __ldg(topk_weights + p0);
        const uint4* i0 = inter_u4 + static_cast<int64_t>(p0) * n_vecs;
        const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
        for (int nv = hlane; nv < n_vecs; nv += 16) {
          acc = fmaf(tw0, dot8_fp16_fp32(__ldg(i0 + nv), __ldg(w0 + nv)), acc);
        }
      }
    } else {
      for (int s = half_id; s < topk; s += 2) {
        const int p0 = p_base + s;
        const int32_t e0 = map_expert(__ldg(topk_ids + p0), expert_map, E_global, E_local);
        if (e0 < 0) continue;
        const float tw0 = __ldg(topk_weights + p0);
        const uint4* i0 = inter_u4 + static_cast<int64_t>(p0) * n_vecs;
        const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
        int nv = hlane;
        for (; nv + 16 < n_vecs; nv += 32) {
          const uint4 iv0 = __ldg(i0 + nv);
          const uint4 wv0 = __ldg(w0 + nv);
          const uint4 iv1 = __ldg(i0 + nv + 16);
          const uint4 wv1 = __ldg(w0 + nv + 16);
          acc = fmaf(tw0, dot8_fp16_fp32(iv0, wv0) + dot8_fp16_fp32(iv1, wv1), acc);
        }
        if (nv < n_vecs) {
          acc = fmaf(tw0, dot8_fp16_fp32(__ldg(i0 + nv), __ldg(w0 + nv)), acc);
        }
      }
    }
    const float total = warp_reduce_sum(acc);
    if (lane == 0) {
      reinterpret_cast<half*>(out_v)[static_cast<int64_t>(m) * K + kr] = __float2half(total);
    }
  } else {
    auto get_ew2 = [&](int32_t e) -> int {
      return (ew2_rows != nullptr)
                 ? static_cast<int>(__ldg(ew2_rows + static_cast<int64_t>(e) * K + kr))
                 : static_cast<int>(__ldg(ew2_exp + e));
    };
    if constexpr (!HAS_EMAP) {
      int s = half_id;
      for (; s + 2 < topk; s += 4) {
        const int p0 = p_base + s;
        const int p1 = p0 + 2;
        const int32_t e0 = __ldg(topk_ids + p0);
        const int32_t e1 = __ldg(topk_ids + p1);
        const float tw0 = __ldg(topk_weights + p0);
        const float tw1 = __ldg(topk_weights + p1);
        const uint4* i0 = inter_u4 + static_cast<int64_t>(p0) * n_vecs;
        const uint4* i1 = inter_u4 + static_cast<int64_t>(p1) * n_vecs;
        const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
        const uint4* w1 = w2_u4 + (static_cast<int64_t>(e1) * K + kr) * n_vecs;
        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (int nv = hlane; nv < n_vecs; nv += 16) {
          const uint4 iv0 = __ldg(i0 + nv);
          const uint4 wv0 = __ldg(w0 + nv);
          const uint4 iv1 = __ldg(i1 + nv);
          const uint4 wv1 = __ldg(w1 + nv);
          dot0 += dot8_bf16_fp16_fp32(iv0, wv0);
          dot1 += dot8_bf16_fp16_fp32(iv1, wv1);
        }
        // Reduce within half-warp and rescale each expert's dot by its own ew2 BEFORE summing!
        dot0 = halfwarp_reduce_sum_masked(dot0, half_id);
        dot1 = halfwarp_reduce_sum_masked(dot1, half_id);
        if (hlane == 0) {
          acc = fmaf(tw0, bf16_ldexp_3step(dot0, get_ew2(e0)), acc);
          acc = fmaf(tw1, bf16_ldexp_3step(dot1, get_ew2(e1)), acc);
        }
      }
      if (s < topk) {
        const int p0 = p_base + s;
        const int32_t e0 = __ldg(topk_ids + p0);
        const float tw0 = __ldg(topk_weights + p0);
        const uint4* i0 = inter_u4 + static_cast<int64_t>(p0) * n_vecs;
        const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
        float dot0 = 0.0f;
        for (int nv = hlane; nv < n_vecs; nv += 16) {
          dot0 += dot8_bf16_fp16_fp32(__ldg(i0 + nv), __ldg(w0 + nv));
        }
        dot0 = halfwarp_reduce_sum_masked(dot0, half_id);
        if (hlane == 0) {
          acc = fmaf(tw0, bf16_ldexp_3step(dot0, get_ew2(e0)), acc);
        }
      }
    } else {
      for (int s = half_id; s < topk; s += 2) {
        const int p0 = p_base + s;
        const int32_t e0 = map_expert(__ldg(topk_ids + p0), expert_map, E_global, E_local);
        if (e0 < 0) continue;
        const float tw0 = __ldg(topk_weights + p0);
        const uint4* i0 = inter_u4 + static_cast<int64_t>(p0) * n_vecs;
        const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
        float dot0 = 0.0f;
        int nv = hlane;
        for (; nv + 16 < n_vecs; nv += 32) {
          const uint4 iv0 = __ldg(i0 + nv);
          const uint4 wv0 = __ldg(w0 + nv);
          const uint4 iv1 = __ldg(i0 + nv + 16);
          const uint4 wv1 = __ldg(w0 + nv + 16);
          dot0 += dot8_bf16_fp16_fp32(iv0, wv0) + dot8_bf16_fp16_fp32(iv1, wv1);
        }
        if (nv < n_vecs) {
          dot0 += dot8_bf16_fp16_fp32(__ldg(i0 + nv), __ldg(w0 + nv));
        }
        dot0 = halfwarp_reduce_sum_masked(dot0, half_id);
        if (hlane == 0) {
          acc = fmaf(tw0, bf16_ldexp_3step(dot0, get_ew2(e0)), acc);
        }
      }
    }
    const float total = acc + __shfl_xor_sync(0xffffffffu, acc, 16);
    if (lane == 0) {
      reinterpret_cast<__nv_bfloat16*>(out_v)[static_cast<int64_t>(m) * K + kr] =
          __float2bfloat16_rn(total);
    }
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
// 2.5 Stage 1.5 (BF16 Regimes 2 & 3): In-Place inter BF16 -> (FP16, ei[row])
//     CUDA-graph safe EP guard (row >= *total_local_pairs_ptr -> early exit).
//     Register-cached 1-pass for N <= 4096; 2-pass in-place for N > 4096.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float moe_u4_finite_amax(const uint4& v) {
  const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint16_t u0 = static_cast<uint16_t>(ws[j] & 0xFFFFu);
    const uint16_t u1 = static_cast<uint16_t>(ws[j] >> 16);
    if ((u0 & 0x7F80u) != 0x7F80u) {
      amax = fmaxf(amax, fabsf(volta_bf16::core::bf16_to_f32_fast(u0)));
    }
    if ((u1 & 0x7F80u) != 0x7F80u) {
      amax = fmaxf(amax, fabsf(volta_bf16::core::bf16_to_f32_fast(u1)));
    }
  }
  return amax;
}

__device__ __forceinline__ uint4 moe_u4_bf16_to_fp16_shift(const uint4& v, int shift) {
  if (shift >= -126 && shift <= 126) {
    return bf16_u4_scale_single_mul(v, bf16_pow2_f32(shift));
  }
  uint4 out_v;
  out_v.x = moe_bf16x2_ldexp_to_half2_bits(v.x, shift);
  out_v.y = moe_bf16x2_ldexp_to_half2_bits(v.y, shift);
  out_v.z = moe_bf16x2_ldexp_to_half2_bits(v.z, shift);
  out_v.w = moe_bf16x2_ldexp_to_half2_bits(v.w, shift);
  return out_v;
}

template <int BLOCK_THREADS, int CACHE_VECS>
__global__ void __launch_bounds__(BLOCK_THREADS) moe_quantize_inter_rows_1pass_kernel(
    uint4* __restrict__ inter_u4,
    int16_t* __restrict__ ei_out,
    const int32_t* __restrict__ total_local_pairs_ptr,
    int32_t n_vecs) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= __ldg(total_local_pairs_ptr)) return;

  uint4* row_ptr = inter_u4 + static_cast<int64_t>(row) * n_vecs;
  uint4 reg[CACHE_VECS];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < CACHE_VECS; ++i) {
    const int idx = i * BLOCK_THREADS + static_cast<int>(threadIdx.x);
    if (idx < n_vecs) {
      const uint4 v = row_ptr[idx];
      reg[i] = v;
      amax = fmaxf(amax, moe_u4_finite_amax(v));
    }
  }
  __shared__ float smem[32];
  amax = volta_bf16::core::block_max_f32(amax, smem);
  const int e_inv = volta_bf16::core::compute_scale_exp(
      amax, volta_bf16::core::kDefaultTargetExp);
  if (threadIdx.x == 0) {
    ei_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
#pragma unroll
  for (int i = 0; i < CACHE_VECS; ++i) {
    const int idx = i * BLOCK_THREADS + static_cast<int>(threadIdx.x);
    if (idx < n_vecs) {
      row_ptr[idx] = moe_u4_bf16_to_fp16_shift(reg[i], shift);
    }
  }
}

__global__ void __launch_bounds__(256) moe_quantize_inter_rows_2pass_kernel(
    uint4* __restrict__ inter_u4,
    int16_t* __restrict__ ei_out,
    const int32_t* __restrict__ total_local_pairs_ptr,
    int32_t n_vecs) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= __ldg(total_local_pairs_ptr)) return;

  uint4* row_ptr = inter_u4 + static_cast<int64_t>(row) * n_vecs;
  float amax = 0.0f;
  for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += 256) {
    amax = fmaxf(amax, moe_u4_finite_amax(row_ptr[idx]));
  }
  __shared__ float smem[32];
  amax = volta_bf16::core::block_max_f32(amax, smem);
  const int e_inv = volta_bf16::core::compute_scale_exp(
      amax, volta_bf16::core::kDefaultTargetExp);
  if (threadIdx.x == 0) {
    ei_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  for (int idx = static_cast<int>(threadIdx.x); idx < n_vecs; idx += 256) {
    row_ptr[idx] = moe_u4_bf16_to_fp16_shift(row_ptr[idx], shift);
  }
}

static void launch_moe_quantize_inter_rows_inplace(
    uint4* inter_u4,
    int16_t* ei_out,
    const int32_t* total_local_pairs_ptr,
    int32_t total_pairs,
    int32_t N,
    cudaStream_t stream) {
  if (total_pairs <= 0) return;
  const int32_t n_vecs = N >> 3;
  if (n_vecs <= 64) {
    moe_quantize_inter_rows_1pass_kernel<64, 1><<<total_pairs, 64, 0, stream>>>(
        inter_u4, ei_out, total_local_pairs_ptr, n_vecs);
  } else if (n_vecs <= 256) {
    moe_quantize_inter_rows_1pass_kernel<128, 2><<<total_pairs, 128, 0, stream>>>(
        inter_u4, ei_out, total_local_pairs_ptr, n_vecs);
  } else if (n_vecs <= 512) {
    moe_quantize_inter_rows_1pass_kernel<256, 2><<<total_pairs, 256, 0, stream>>>(
        inter_u4, ei_out, total_local_pairs_ptr, n_vecs);
  } else {
    moe_quantize_inter_rows_2pass_kernel<<<total_pairs, 256, 0, stream>>>(
        inter_u4, ei_out, total_local_pairs_ptr, n_vecs);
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

  int ew_g = 0;
  int ew_u = 0;
  if constexpr (IS_BF16) {
    if (ew1_rows != nullptr) {
      const int64_t rb = static_cast<int64_t>(e) * (2LL * N) + nr;
      ew_g = static_cast<int>(__ldg(ew1_rows + rb));
      ew_u = static_cast<int>(__ldg(ew1_rows + rb + N));
    } else {
      ew_g = ew_u = static_cast<int>(__ldg(ew1_exp + e));
    }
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
            g = bf16_ldexp_3step(g, ex_m + ew_g);
            u = bf16_ldexp_3step(u, ex_m + ew_u);
            reinterpret_cast<__nv_bfloat16*>(inter_v)[
                static_cast<int64_t>(p_start + c0 + m) * N + nr] =
                __float2bfloat16_rn(moe_act_mul<ACT_TYPE>(g, u));
          } else {
            reinterpret_cast<half*>(inter_v)[
                static_cast<int64_t>(p_start + c0 + m) * N + nr] =
                __float2half(moe_act_mul<ACT_TYPE>(g, u));
          }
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
            if constexpr (IS_BF16) {
              const float v = bf16_ldexp_3step(val, ei_m[m] + ew2_r[r]) * tws[m];
              const __nv_bfloat16 b = __float2bfloat16_rn(v);
              uint16_t u;
              std::memcpy(&u, &b, sizeof(u));
              s_out[m][local_k] = u;
            } else {
              const half h = __float2half(val * tws[m]);
              uint16_t u;
              std::memcpy(&u, &h, sizeof(u));
              s_out[m][local_k] = u;
            }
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
    const int rr0 = wm * 16 + r_d;
    const int rr1 = rr0 + 2;
    if constexpr (!IS_BF16) {
      half* inter = reinterpret_cast<half*>(inter_v);
      if (rr0 < tc) {
        half* rowp = inter + static_cast<int64_t>(p_start + rr0) * N + cc;
        moe_st_cs_h2(reinterpret_cast<half2*>(rowp),
                     __floats2half2_rn(moe_act_mul<ACT_TYPE>(acc_g[0], acc_u[0]),
                                       moe_act_mul<ACT_TYPE>(acc_g[1], acc_u[1])));
        moe_st_cs_h2(reinterpret_cast<half2*>(rowp + 4),
                     __floats2half2_rn(moe_act_mul<ACT_TYPE>(acc_g[4], acc_u[4]),
                                       moe_act_mul<ACT_TYPE>(acc_g[5], acc_u[5])));
      }
      if (rr1 < tc) {
        half* rowp = inter + static_cast<int64_t>(p_start + rr1) * N + cc;
        moe_st_cs_h2(reinterpret_cast<half2*>(rowp),
                     __floats2half2_rn(moe_act_mul<ACT_TYPE>(acc_g[2], acc_u[2]),
                                       moe_act_mul<ACT_TYPE>(acc_g[3], acc_u[3])));
        moe_st_cs_h2(reinterpret_cast<half2*>(rowp + 4),
                     __floats2half2_rn(moe_act_mul<ACT_TYPE>(acc_g[6], acc_u[6]),
                                       moe_act_mul<ACT_TYPE>(acc_g[7], acc_u[7])));
      }
    } else {
      int ewg0, ewg1, ewg4, ewg5, ewu0, ewu1, ewu4, ewu5;
      if (ew1_rows != nullptr) {
        const int16_t* ewg_p = ew1_rows + static_cast<int64_t>(e) * (2LL * N) + cc;
        const int16_t* ewu_p = ewg_p + N;
        ewg0 = static_cast<int>(__ldg(ewg_p));
        ewg1 = static_cast<int>(__ldg(ewg_p + 1));
        ewg4 = static_cast<int>(__ldg(ewg_p + 4));
        ewg5 = static_cast<int>(__ldg(ewg_p + 5));
        ewu0 = static_cast<int>(__ldg(ewu_p));
        ewu1 = static_cast<int>(__ldg(ewu_p + 1));
        ewu4 = static_cast<int>(__ldg(ewu_p + 4));
        ewu5 = static_cast<int>(__ldg(ewu_p + 5));
      } else {
        const int ew_e = static_cast<int>(__ldg(ew1_exp + e));
        ewg0 = ewg1 = ewg4 = ewg5 = ewu0 = ewu1 = ewu4 = ewu5 = ew_e;
      }
      __nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(inter_v);
      if (rr0 < tc) {
        const int ex0 = static_cast<int>(s_ex[rr0]);
        __nv_bfloat16* rowp = inter + static_cast<int64_t>(p_start + rr0) * N + cc;
        moe_st_cs_b2(
            reinterpret_cast<__nv_bfloat162*>(rowp),
            __floats2bfloat162_rn(
                moe_act_mul<ACT_TYPE>(
                    bf16_ldexp_3step(acc_g[0], ex0 + ewg0),
                    bf16_ldexp_3step(acc_u[0], ex0 + ewu0)),
                moe_act_mul<ACT_TYPE>(
                    bf16_ldexp_3step(acc_g[1], ex0 + ewg1),
                    bf16_ldexp_3step(acc_u[1], ex0 + ewu1))));
        moe_st_cs_b2(
            reinterpret_cast<__nv_bfloat162*>(rowp + 4),
            __floats2bfloat162_rn(
                moe_act_mul<ACT_TYPE>(
                    bf16_ldexp_3step(acc_g[4], ex0 + ewg4),
                    bf16_ldexp_3step(acc_u[4], ex0 + ewu4)),
                moe_act_mul<ACT_TYPE>(
                    bf16_ldexp_3step(acc_g[5], ex0 + ewg5),
                    bf16_ldexp_3step(acc_u[5], ex0 + ewu5))));
      }
      if (rr1 < tc) {
        const int ex1 = static_cast<int>(s_ex[rr1]);
        __nv_bfloat16* rowp = inter + static_cast<int64_t>(p_start + rr1) * N + cc;
        moe_st_cs_b2(
            reinterpret_cast<__nv_bfloat162*>(rowp),
            __floats2bfloat162_rn(
                moe_act_mul<ACT_TYPE>(
                    bf16_ldexp_3step(acc_g[2], ex1 + ewg0),
                    bf16_ldexp_3step(acc_u[2], ex1 + ewu0)),
                moe_act_mul<ACT_TYPE>(
                    bf16_ldexp_3step(acc_g[3], ex1 + ewg1),
                    bf16_ldexp_3step(acc_u[3], ex1 + ewu1))));
        moe_st_cs_b2(
            reinterpret_cast<__nv_bfloat162*>(rowp + 4),
            __floats2bfloat162_rn(
                moe_act_mul<ACT_TYPE>(
                    bf16_ldexp_3step(acc_g[6], ex1 + ewg4),
                    bf16_ldexp_3step(acc_u[6], ex1 + ewu4)),
                moe_act_mul<ACT_TYPE>(
                    bf16_ldexp_3step(acc_g[7], ex1 + ewg5),
                    bf16_ldexp_3step(acc_u[7], ex1 + ewu5))));
      }
    }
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

  if constexpr (!IS_BF16) {
    half* cache3 = reinterpret_cast<half*>(cache3_v);
    half* row0 = ok0 ? (cache3 + static_cast<int64_t>(s_pair[rr0]) * K) : nullptr;
    half* row1 = ok1 ? (cache3 + static_cast<int64_t>(s_pair[rr1]) * K) : nullptr;
#pragma unroll
    for (int j = 0; j < RN; ++j) {
      const int cc = k0 + (wn * RN + j) * 16 + c_d;
      if (cc + 5 < K) {
        if (ok0) {
          moe_st_cs_h2(reinterpret_cast<half2*>(row0 + cc),
                       __floats2half2_rn(acc[j][0] * tw0, acc[j][1] * tw0));
          moe_st_cs_h2(reinterpret_cast<half2*>(row0 + cc + 4),
                       __floats2half2_rn(acc[j][4] * tw0, acc[j][5] * tw0));
        }
        if (ok1) {
          moe_st_cs_h2(reinterpret_cast<half2*>(row1 + cc),
                       __floats2half2_rn(acc[j][2] * tw1, acc[j][3] * tw1));
          moe_st_cs_h2(reinterpret_cast<half2*>(row1 + cc + 4),
                       __floats2half2_rn(acc[j][6] * tw1, acc[j][7] * tw1));
        }
      }
    }
  } else {
    const int ei0 = ok0 ? static_cast<int>(s_ei[rr0]) : 0;
    const int ei1 = ok1 ? static_cast<int>(s_ei[rr1]) : 0;
    __nv_bfloat16* cache3 = reinterpret_cast<__nv_bfloat16*>(cache3_v);
    __nv_bfloat16* row0 =
        ok0 ? (cache3 + static_cast<int64_t>(s_pair[rr0]) * K) : nullptr;
    __nv_bfloat16* row1 =
        ok1 ? (cache3 + static_cast<int64_t>(s_pair[rr1]) * K) : nullptr;
#pragma unroll
    for (int j = 0; j < RN; ++j) {
      const int cc = k0 + (wn * RN + j) * 16 + c_d;
      if (cc + 5 < K) {
        int ew0, ew1, ew4, ew5;
        if (ew2_rows != nullptr) {
          const int16_t* ewp = ew2_rows + static_cast<int64_t>(e) * K + cc;
          ew0 = static_cast<int>(__ldg(ewp));
          ew1 = static_cast<int>(__ldg(ewp + 1));
          ew4 = static_cast<int>(__ldg(ewp + 4));
          ew5 = static_cast<int>(__ldg(ewp + 5));
        } else {
          const int ew_e = static_cast<int>(__ldg(ew2_exp + e));
          ew0 = ew1 = ew4 = ew5 = ew_e;
        }
        if (ok0) {
          moe_st_cs_b2(
              reinterpret_cast<__nv_bfloat162*>(row0 + cc),
              __floats2bfloat162_rn(
                  bf16_ldexp_3step(acc[j][0], ei0 + ew0) * tw0,
                  bf16_ldexp_3step(acc[j][1], ei0 + ew1) * tw0));
          moe_st_cs_b2(
              reinterpret_cast<__nv_bfloat162*>(row0 + cc + 4),
              __floats2bfloat162_rn(
                  bf16_ldexp_3step(acc[j][4], ei0 + ew4) * tw0,
                  bf16_ldexp_3step(acc[j][5], ei0 + ew5) * tw0));
        }
        if (ok1) {
          moe_st_cs_b2(
              reinterpret_cast<__nv_bfloat162*>(row1 + cc),
              __floats2bfloat162_rn(
                  bf16_ldexp_3step(acc[j][2], ei1 + ew0) * tw1,
                  bf16_ldexp_3step(acc[j][3], ei1 + ew1) * tw1));
          moe_st_cs_b2(
              reinterpret_cast<__nv_bfloat162*>(row1 + cc + 4),
              __floats2bfloat162_rn(
                  bf16_ldexp_3step(acc[j][6], ei1 + ew4) * tw1,
                  bf16_ldexp_3step(acc[j][7], ei1 + ew5) * tw1));
        }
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

  // Stage s_ex[BM], s_ewg[BN_HALF], s_ewu[BN_HALF] in dyn_smem tail BEFORE the
  // mainloop so e, sorted_pairs, ex, ew1_exp, ew1_rows, topk are all dead during
  // the 254-reg HMMA mainloop (0/0 spills, 0 static SMEM, 0 extra barriers!).
  if constexpr (IS_BF16) {
    int16_t* s_ex_init = reinterpret_cast<int16_t*>(dyn_smem + (BM + 2 * BN_HALF) * 8);
    int16_t* s_ewg_init = s_ex_init + BM;
    int16_t* s_ewu_init = s_ewg_init + BN_HALF;
    if (c0 == 0) {
#pragma unroll
      for (int it = 0; it < A_ITERS; ++it) {
        const int r = r_ld_base + it * RSTEP;
        if (tok_r[it] >= 0) {
          s_ex_init[r] = __ldg(ex + tok_r[it]);
        }
      }
    }
    if (tid < BN_HALF && (n0 + tid) < N) {
      if (ew1_rows != nullptr) {
        const int64_t rb = static_cast<int64_t>(e) * (2LL * N) + (n0 + tid);
        s_ewg_init[tid] = __ldg(ew1_rows + rb);
        s_ewu_init[tid] = __ldg(ew1_rows + rb + N);
      } else {
        const int16_t ewe = __ldg(ew1_exp + e);
        s_ewg_init[tid] = ewe;
        s_ewu_init[tid] = ewe;
      }
    }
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
    half* inter = reinterpret_cast<half*>(inter_v);
#pragma unroll
    for (int j = 0; j < RN; ++j) {
      const int cc = n0 + (wn * RN + j) * 16 + c_d;
      if (cc + 5 < N) {
#pragma unroll
        for (int i = 0; i < RM; ++i) {
          const int rr0 = (wm * RM + i) * 16 + r_d;
          const int rr1 = rr0 + 2;
          if (rr0 < tc) {
            half* rowp = inter + static_cast<int64_t>(p_start + rr0) * N + cc;
            moe_st_cs_h2(
                reinterpret_cast<half2*>(rowp),
                __floats2half2_rn(moe_act_mul<ACT_TYPE>(acc_g[i][j][0], acc_u[i][j][0]),
                                  moe_act_mul<ACT_TYPE>(acc_g[i][j][1], acc_u[i][j][1])));
            moe_st_cs_h2(
                reinterpret_cast<half2*>(rowp + 4),
                __floats2half2_rn(moe_act_mul<ACT_TYPE>(acc_g[i][j][4], acc_u[i][j][4]),
                                  moe_act_mul<ACT_TYPE>(acc_g[i][j][5], acc_u[i][j][5])));
          }
          if (rr1 < tc) {
            half* rowp = inter + static_cast<int64_t>(p_start + rr1) * N + cc;
            moe_st_cs_h2(
                reinterpret_cast<half2*>(rowp),
                __floats2half2_rn(moe_act_mul<ACT_TYPE>(acc_g[i][j][2], acc_u[i][j][2]),
                                  moe_act_mul<ACT_TYPE>(acc_g[i][j][3], acc_u[i][j][3])));
            moe_st_cs_h2(
                reinterpret_cast<half2*>(rowp + 4),
                __floats2half2_rn(moe_act_mul<ACT_TYPE>(acc_g[i][j][6], acc_u[i][j][6]),
                                  moe_act_mul<ACT_TYPE>(acc_g[i][j][7], acc_u[i][j][7])));
          }
        }
      }
    }
  } else {
    const int16_t* s_ex = reinterpret_cast<const int16_t*>(dyn_smem + (BM + 2 * BN_HALF) * 8);
    const int16_t* s_ewg = s_ex + BM;
    const int16_t* s_ewu = s_ewg + BN_HALF;
    __nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(inter_v);
#pragma unroll
    for (int j = 0; j < RN; ++j) {
      const int lc = (wn * RN + j) * 16 + c_d;
      const int cc = n0 + lc;
      if (cc + 5 < N) {
#pragma unroll
        for (int i = 0; i < RM; ++i) {
          const int rr0 = (wm * RM + i) * 16 + r_d;
          const int rr1 = rr0 + 2;
          if (rr0 < tc) {
            const int ex0 = static_cast<int>(s_ex[rr0]);
            __nv_bfloat16* rowp = inter + static_cast<int64_t>(p_start + rr0) * N + cc;
            moe_st_cs_b2(
                reinterpret_cast<__nv_bfloat162*>(rowp),
                __floats2bfloat162_rn(
                    moe_act_mul<ACT_TYPE>(
                        bf16_ldexp_3step(acc_g[i][j][0], ex0 + static_cast<int>(s_ewg[lc])),
                        bf16_ldexp_3step(acc_u[i][j][0], ex0 + static_cast<int>(s_ewu[lc]))),
                    moe_act_mul<ACT_TYPE>(
                        bf16_ldexp_3step(acc_g[i][j][1], ex0 + static_cast<int>(s_ewg[lc + 1])),
                        bf16_ldexp_3step(acc_u[i][j][1], ex0 + static_cast<int>(s_ewu[lc + 1])))));
            moe_st_cs_b2(
                reinterpret_cast<__nv_bfloat162*>(rowp + 4),
                __floats2bfloat162_rn(
                    moe_act_mul<ACT_TYPE>(
                        bf16_ldexp_3step(acc_g[i][j][4], ex0 + static_cast<int>(s_ewg[lc + 4])),
                        bf16_ldexp_3step(acc_u[i][j][4], ex0 + static_cast<int>(s_ewu[lc + 4]))),
                    moe_act_mul<ACT_TYPE>(
                        bf16_ldexp_3step(acc_g[i][j][5], ex0 + static_cast<int>(s_ewg[lc + 5])),
                        bf16_ldexp_3step(acc_u[i][j][5], ex0 + static_cast<int>(s_ewu[lc + 5])))));
          }
          if (rr1 < tc) {
            const int ex1 = static_cast<int>(s_ex[rr1]);
            __nv_bfloat16* rowp = inter + static_cast<int64_t>(p_start + rr1) * N + cc;
            moe_st_cs_b2(
                reinterpret_cast<__nv_bfloat162*>(rowp),
                __floats2bfloat162_rn(
                    moe_act_mul<ACT_TYPE>(
                        bf16_ldexp_3step(acc_g[i][j][2], ex1 + static_cast<int>(s_ewg[lc])),
                        bf16_ldexp_3step(acc_u[i][j][2], ex1 + static_cast<int>(s_ewu[lc]))),
                    moe_act_mul<ACT_TYPE>(
                        bf16_ldexp_3step(acc_g[i][j][3], ex1 + static_cast<int>(s_ewg[lc + 1])),
                        bf16_ldexp_3step(acc_u[i][j][3], ex1 + static_cast<int>(s_ewu[lc + 1])))));
            moe_st_cs_b2(
                reinterpret_cast<__nv_bfloat162*>(rowp + 4),
                __floats2bfloat162_rn(
                    moe_act_mul<ACT_TYPE>(
                        bf16_ldexp_3step(acc_g[i][j][6], ex1 + static_cast<int>(s_ewg[lc + 4])),
                        bf16_ldexp_3step(acc_u[i][j][6], ex1 + static_cast<int>(s_ewu[lc + 4]))),
                    moe_act_mul<ACT_TYPE>(
                        bf16_ldexp_3step(acc_g[i][j][7], ex1 + static_cast<int>(s_ewg[lc + 5])),
                        bf16_ldexp_3step(acc_u[i][j][7], ex1 + static_cast<int>(s_ewu[lc + 5])))));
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

  if (tid < tc) {
    const int32_t p = __ldg(sorted_pairs + p_start + tid);
    s_pair[tid] = p;
    s_tw[tid] = __ldg(topk_weights + p);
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

  // Reuse dead dyn_smem for s_ei[BM] & s_ew2[BN_OUT] after mainloop (0 extra live regs!).
  int16_t* s_ei = nullptr;
  int16_t* s_ew2 = nullptr;
  if constexpr (IS_BF16) {
    __syncthreads();
    s_ei = reinterpret_cast<int16_t*>(dyn_smem);
    s_ew2 = s_ei + BM;
    if (tid < tc) {
      s_ei[tid] = __ldg(ei + p_start + tid);
    }
    if ((k0 + tid) < K) {
      s_ew2[tid] = (ew2_rows != nullptr)
                       ? __ldg(ew2_rows + static_cast<int64_t>(e) * K + (k0 + tid))
                       : __ldg(ew2_exp + e);
    }
    __syncthreads();
  }

  if (!warp_active) return;
  if constexpr (!IS_BF16) {
    half* cache3 = reinterpret_cast<half*>(cache3_v);
#pragma unroll
    for (int i = 0; i < RM; ++i) {
      const int rr0 = (wm * RM + i) * 16 + r_d;
      const int rr1 = rr0 + 2;
      const bool ok0 = (rr0 < tc);
      const bool ok1 = (rr1 < tc);
      const float tw0 = ok0 ? s_tw[rr0] : 0.0f;
      const float tw1 = ok1 ? s_tw[rr1] : 0.0f;
      half* row0 = ok0 ? (cache3 + static_cast<int64_t>(s_pair[rr0]) * K) : nullptr;
      half* row1 = ok1 ? (cache3 + static_cast<int64_t>(s_pair[rr1]) * K) : nullptr;
#pragma unroll
      for (int j = 0; j < RN; ++j) {
        const int cc = k0 + (wn * RN + j) * 16 + c_d;
        if (cc + 5 < K) {
          if (ok0) {
            moe_st_cs_h2(reinterpret_cast<half2*>(row0 + cc),
                         __floats2half2_rn(acc[i][j][0] * tw0, acc[i][j][1] * tw0));
            moe_st_cs_h2(reinterpret_cast<half2*>(row0 + cc + 4),
                         __floats2half2_rn(acc[i][j][4] * tw0, acc[i][j][5] * tw0));
          }
          if (ok1) {
            moe_st_cs_h2(reinterpret_cast<half2*>(row1 + cc),
                         __floats2half2_rn(acc[i][j][2] * tw1, acc[i][j][3] * tw1));
            moe_st_cs_h2(reinterpret_cast<half2*>(row1 + cc + 4),
                         __floats2half2_rn(acc[i][j][6] * tw1, acc[i][j][7] * tw1));
          }
        }
      }
    }
  } else {
    __nv_bfloat16* cache3 = reinterpret_cast<__nv_bfloat16*>(cache3_v);
#pragma unroll
    for (int j = 0; j < RN; ++j) {
      const int lc = (wn * RN + j) * 16 + c_d;
      const int cc = k0 + lc;
      if (cc + 5 < K) {
#pragma unroll
        for (int i = 0; i < RM; ++i) {
          const int rr0 = (wm * RM + i) * 16 + r_d;
          const int rr1 = rr0 + 2;
          if (rr0 < tc) {
            const float tw0 = s_tw[rr0];
            const int ei0 = static_cast<int>(s_ei[rr0]);
            __nv_bfloat16* row0 = cache3 + static_cast<int64_t>(s_pair[rr0]) * K + cc;
            moe_st_cs_b2(
                reinterpret_cast<__nv_bfloat162*>(row0),
                __floats2bfloat162_rn(
                    bf16_ldexp_3step(acc[i][j][0], ei0 + static_cast<int>(s_ew2[lc])) * tw0,
                    bf16_ldexp_3step(acc[i][j][1], ei0 + static_cast<int>(s_ew2[lc + 1])) * tw0));
            moe_st_cs_b2(
                reinterpret_cast<__nv_bfloat162*>(row0 + 4),
                __floats2bfloat162_rn(
                    bf16_ldexp_3step(acc[i][j][4], ei0 + static_cast<int>(s_ew2[lc + 4])) * tw0,
                    bf16_ldexp_3step(acc[i][j][5], ei0 + static_cast<int>(s_ew2[lc + 5])) * tw0));
          }
          if (rr1 < tc) {
            const float tw1 = s_tw[rr1];
            const int ei1 = static_cast<int>(s_ei[rr1]);
            __nv_bfloat16* row1 = cache3 + static_cast<int64_t>(s_pair[rr1]) * K + cc;
            moe_st_cs_b2(
                reinterpret_cast<__nv_bfloat162*>(row1),
                __floats2bfloat162_rn(
                    bf16_ldexp_3step(acc[i][j][2], ei1 + static_cast<int>(s_ew2[lc])) * tw1,
                    bf16_ldexp_3step(acc[i][j][3], ei1 + static_cast<int>(s_ew2[lc + 1])) * tw1));
            moe_st_cs_b2(
                reinterpret_cast<__nv_bfloat162*>(row1 + 4),
                __floats2bfloat162_rn(
                    bf16_ldexp_3step(acc[i][j][6], ei1 + static_cast<int>(s_ew2[lc + 4])) * tw1,
                    bf16_ldexp_3step(acc[i][j][7], ei1 + static_cast<int>(s_ew2[lc + 5])) * tw1));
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
      SMEM_BIG + (128 + 2 * 128) * sizeof(int16_t);  // 49,920 B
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
      SMEM_BIG));
  inited_devs.insert(dev_idx);
  if (dev_idx >= 0 && dev_idx < 64) {
    fast_mask.fetch_or(1ULL << dev_idx, std::memory_order_release);
  }
}

at::Tensor moe_decode_fp16(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& w2,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& expert_map,
    at::Tensor& inter,
    at::Tensor& cache3,
    at::Tensor& scratch_i32,
    at::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(w1.is_cuda() && w1.dtype() == torch::kFloat16 && w1.is_contiguous() && w1.dim() == 3);
  TORCH_CHECK(w2.is_cuda() && w2.dtype() == torch::kFloat16 && w2.is_contiguous() && w2.dim() == 3);
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 &&
              topk_weights.is_contiguous() && topk_weights.dim() == 2);
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 &&
              topk_ids.is_contiguous() && topk_ids.dim() == 2);
  TORCH_CHECK(inter.is_cuda() && inter.dtype() == torch::kFloat16 && inter.is_contiguous());
  TORCH_CHECK(cache3.is_cuda() && cache3.dtype() == torch::kFloat16 && cache3.is_contiguous());
  TORCH_CHECK(scratch_i32.is_cuda() && scratch_i32.dtype() == torch::kInt32 && scratch_i32.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);
  const auto dev = x.device();
  TORCH_CHECK(w1.device() == dev && w2.device() == dev && topk_weights.device() == dev &&
              topk_ids.device() == dev && inter.device() == dev && cache3.device() == dev &&
              scratch_i32.device() == dev && out.device() == dev,
              "moe_decode_fp16 requires all tensors on the same CUDA device");

  TORCH_CHECK(x.size(0) >= 0 && x.size(0) <= INT32_MAX &&
              x.size(1) > 0 && x.size(1) <= INT32_MAX &&
              w2.size(2) > 0 && w2.size(2) <= INT32_MAX &&
              topk_ids.size(1) > 0 && topk_ids.size(1) <= INT32_MAX);
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t K = static_cast<int32_t>(x.size(1));
  const int32_t E_local = static_cast<int32_t>(w1.size(0));
  const int32_t N = static_cast<int32_t>(w2.size(2));
  const int32_t topk = static_cast<int32_t>(topk_ids.size(1));
  TORCH_CHECK(E_local >= 1 && E_local <= 512, "moe_decode_fp16 supports 1 <= E_local <= 512");
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be multiples of 8");
  TORCH_CHECK(w1.size(1) == 2 * static_cast<int64_t>(N) && w1.size(2) == K,
              "w1 must have shape [E_local, 2*N, K]");
  TORCH_CHECK(w2.size(0) == E_local && w2.size(1) == K,
              "w2 must have shape [E_local, K, N]");
  TORCH_CHECK(topk_ids.size(0) == M && topk_weights.size(0) == M && topk_weights.size(1) == topk,
              "topk_ids and topk_weights must have shape [M, topk]");
  TORCH_CHECK(out.size(0) == M && out.size(1) == K, "out must have shape [M, K]");
  const int64_t total_pairs_i64 = static_cast<int64_t>(M) * topk;
  TORCH_CHECK(total_pairs_i64 <= INT32_MAX, "M * topk exceeds INT32_MAX");
  TORCH_CHECK(inter.numel() >= total_pairs_i64 * N, "inter workspace too small");
  const bool regime1 = (M == 1 || (M <= 4 && E_local >= 32));
  if (!regime1) {
    TORCH_CHECK(cache3.numel() >= total_pairs_i64 * K, "cache3 workspace too small");
    const int64_t max_tiles = total_pairs_i64 / 32 + 2 * static_cast<int64_t>(E_local) + 4;
    const int64_t need_i32 = 3 * static_cast<int64_t>(E_local) + 8 + total_pairs_i64 + 3 * max_tiles;
    TORCH_CHECK(scratch_i32.numel() >= need_i32, "scratch_i32 workspace too small");
  }
  if (M == 0) return out;

  const bool has_emap = expert_map.has_value() && expert_map->defined();
  const int32_t* emap_ptr = nullptr;
  int32_t E_global = E_local;
  if (has_emap) {
    TORCH_CHECK(expert_map->is_cuda() && expert_map->device() == dev &&
                expert_map->dtype() == torch::kInt32 && expert_map->is_contiguous() &&
                expert_map->dim() == 1 && expert_map->size(0) > 0 && expert_map->size(0) <= INT32_MAX);
    emap_ptr = expert_map->data_ptr<int32_t>();
    E_global = static_cast<int32_t>(expert_map->size(0));
  }

  c10::DeviceGuard device_guard(dev);
  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* w1_ptr = reinterpret_cast<const half*>(w1.data_ptr<at::Half>());
  const half* w2_ptr = reinterpret_cast<const half*>(w2.data_ptr<at::Half>());
  half* inter_ptr = reinterpret_cast<half*>(inter.data_ptr<at::Half>());
  half* cache3_ptr = reinterpret_cast<half*>(cache3.data_ptr<at::Half>());
  half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int32_t* ids_ptr = topk_ids.data_ptr<int32_t>();
  const float* tw_ptr = topk_weights.data_ptr<float>();
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  // Regime 1: M = 1..4 double-warp fused 2-kernel path (zero grouping, zero cache3, zero moe_sum!)
  if (regime1) {
    dim3 g1((N + 1) / 2, M * topk);
    moe_smallm_w1_silu_kernel<false, 0><<<g1, 128, 0, stream>>>(
        x_ptr, w1_ptr, nullptr, nullptr, inter_ptr, ids_ptr, emap_ptr, N, K, topk, E_global, E_local);
    dim3 g2((K + 3) / 4, M);
    if (has_emap) {
      moe_smallm_w2_sum_kernel<true, false><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, nullptr, nullptr, tw_ptr, ids_ptr, emap_ptr, out_ptr, N, K, topk, E_global, E_local);
    } else {
      moe_smallm_w2_sum_kernel<false, false><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, nullptr, nullptr, tw_ptr, ids_ptr, nullptr, out_ptr, N, K, topk, E_global, E_local);
    }
    return out;
  }

  const int32_t total_pairs = M * topk;
  const int32_t avg_tok_per_expert = total_pairs / (E_global > 0 ? E_global : 1);

  if (M <= 32 || (M <= 64 && avg_tok_per_expert <= 3)) {
    constexpr int FMA_MAX = 4;
    const int32_t max_fma = (E_local < total_pairs) ? E_local : total_pairs;
    const int32_t sm_b1 = total_pairs / 32 + E_local;
    const int32_t sm_b2 = total_pairs / (FMA_MAX + 1);
    const int32_t max_sm = ((sm_b1 < sm_b2) ? sm_b1 : sm_b2) + 1;
    const int64_t need_i32 =
        static_cast<int64_t>(8) + 3LL * (max_fma + max_sm) + total_pairs;
    TORCH_CHECK(scratch_i32.numel() >= need_i32 && scratch_i32.dtype() == torch::kInt32);

    int32_t* num_fma_ptr = scratch_i32.data_ptr<int32_t>();
    int32_t* num_sm_ptr = num_fma_ptr + 1;
    int32_t* fma_expert = num_fma_ptr + 8;
    int32_t* fma_start = fma_expert + max_fma;
    int32_t* fma_count = fma_start + max_fma;
    int32_t* sm_expert = fma_count + max_fma;
    int32_t* sm_start = sm_expert + max_sm;
    int32_t* sm_count = sm_start + max_sm;
    int32_t* sorted_pairs = sm_count + max_sm;

    moe_group_2bucket_fma_kernel<512, FMA_MAX><<<1, 256, 0, stream>>>(
        ids_ptr, emap_ptr, num_fma_ptr, fma_expert, fma_start, fma_count,
        num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, total_pairs, E_global, E_local);
    if (M <= 8) {
      constexpr int TM = 2, NW = 2, NHW = 4, RPT2 = 2;
      moe_w1_silu_nosync_kernel<TM, NW, false, 0><<<dim3((N + NW - 1) / NW, max_fma), NW * WARP_SIZE, 0, stream>>>(
          x_ptr, w1_ptr, nullptr, nullptr, nullptr, inter_ptr, num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, N, K, topk);
      moe_v6_w13_small_bk128_kernel<false, 0><<<dim3((N + 63) / 64, max_sm), 256, 0, stream>>>(
          x_ptr, w1_ptr, nullptr, nullptr, nullptr, inter_ptr, num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K, topk);
      moe_w2_coalesced_kernel<TM, NHW, RPT2, false><<<dim3((K + NHW * RPT2 - 1) / (NHW * RPT2), max_fma), NHW * 16, 0, stream>>>(
          inter_ptr, w2_ptr, nullptr, nullptr, nullptr, tw_ptr, cache3_ptr, num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, N, K);
      moe_v6_w2_small_bk128_kernel<false><<<dim3((K + 127) / 128, max_sm), 256, 0, stream>>>(
          inter_ptr, w2_ptr, nullptr, nullptr, nullptr, tw_ptr, cache3_ptr, num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K);
    } else {
      constexpr int TM = 4, NW = 4, NHW = 8, RPT2 = 2;
      moe_w1_silu_nosync_kernel<TM, NW, false, 0><<<dim3((N + NW - 1) / NW, max_fma), NW * WARP_SIZE, 0, stream>>>(
          x_ptr, w1_ptr, nullptr, nullptr, nullptr, inter_ptr, num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, N, K, topk);
      moe_v6_w13_small_bk128_kernel<false, 0><<<dim3((N + 63) / 64, max_sm), 256, 0, stream>>>(
          x_ptr, w1_ptr, nullptr, nullptr, nullptr, inter_ptr, num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K, topk);
      moe_w2_coalesced_kernel<TM, NHW, RPT2, false><<<dim3((K + NHW * RPT2 - 1) / (NHW * RPT2), max_fma), NHW * 16, 0, stream>>>(
          inter_ptr, w2_ptr, nullptr, nullptr, nullptr, tw_ptr, cache3_ptr, num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, N, K);
      moe_v6_w2_small_bk128_kernel<false><<<dim3((K + 127) / 128, max_sm), 256, 0, stream>>>(
          inter_ptr, w2_ptr, nullptr, nullptr, nullptr, tw_ptr, cache3_ptr, num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K);
    }
  } else {
    prewarm_moe_big_smem_for_device(dev_idx);
    constexpr size_t SMEM_BIG = (128 + 256) * 8 * sizeof(uint4);  // 49,152 B

    const int32_t small_thresh = (avg_tok_per_expert >= 200) ? 0 : 32;
    const int32_t bound_by_exp = total_pairs / 128 + E_local + 1;
    const int32_t bound_by_cnt = total_pairs / (small_thresh + 1) + 1;
    const int32_t max_big = (bound_by_exp < bound_by_cnt) ? bound_by_exp : bound_by_cnt;
    const int32_t max_sm = (small_thresh > 0) ? ((E_local < total_pairs) ? E_local : total_pairs) : 0;
    const int64_t need_i32 =
        static_cast<int64_t>(2 * E_local + 8) + 3LL * (max_big + max_sm) + total_pairs;
    TORCH_CHECK(scratch_i32.numel() >= need_i32 && scratch_i32.dtype() == torch::kInt32);

    int32_t* expert_counts = scratch_i32.data_ptr<int32_t>();
    int32_t* expert_write_pos = expert_counts + E_local;
    int32_t* num_big_ptr = expert_write_pos + E_local;
    int32_t* num_sm_ptr = num_big_ptr + 1;
    int32_t* big_expert = num_big_ptr + 8;
    int32_t* big_start = big_expert + max_big;
    int32_t* big_count = big_start + max_big;
    int32_t* sm_expert = big_count + max_big;
    int32_t* sm_start = sm_expert + max_sm;
    int32_t* sm_count = sm_start + max_sm;
    int32_t* sorted_pairs = sm_count + max_sm;

    if (total_pairs <= 4096) {
      moe_group_2bucket_hmma_kernel<512><<<1, 256, 0, stream>>>(
          ids_ptr, emap_ptr, num_big_ptr, big_expert, big_start, big_count,
          num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs,
          total_pairs, E_global, E_local, small_thresh);
    } else {
      cudaMemsetAsync(expert_counts, 0, static_cast<size_t>(E_local) * sizeof(int32_t), stream);
      int hist_blocks = (total_pairs + 255) / 256;
      if (hist_blocks > 160) hist_blocks = 160;
      if (hist_blocks < 1) hist_blocks = 1;

      moe_prefill_hist_kernel<512><<<hist_blocks, 256, 0, stream>>>(
          ids_ptr, emap_ptr, expert_counts, total_pairs, E_global, E_local);
      moe_prefill_scan_2bucket_kernel<<<1, 256, 0, stream>>>(
          expert_counts, expert_write_pos, num_big_ptr, big_expert, big_start, big_count,
          num_sm_ptr, sm_expert, sm_start, sm_count, E_local, small_thresh);
      moe_prefill_scatter_kernel<512><<<hist_blocks, 256, 0, stream>>>(
          ids_ptr, emap_ptr, expert_write_pos, sorted_pairs, total_pairs, E_global, E_local);
    }

    moe_v6_w13_big_kernel<false, 0><<<dim3((N + 127) / 128, max_big), 256, SMEM_BIG, stream>>>(
        x_ptr, w1_ptr, nullptr, nullptr, nullptr, inter_ptr, num_big_ptr, big_expert, big_start, big_count, sorted_pairs, N, K, topk);
    if (max_sm > 0) {
      moe_v6_w13_small_bk128_kernel<false, 0><<<dim3((N + 63) / 64, max_sm), 256, 0, stream>>>(
          x_ptr, w1_ptr, nullptr, nullptr, nullptr, inter_ptr, num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K, topk);
    }

    moe_v6_w2_big_kernel<false><<<dim3((K + 255) / 256, max_big), 256, SMEM_BIG, stream>>>(
        inter_ptr, w2_ptr, nullptr, nullptr, nullptr, tw_ptr, cache3_ptr, num_big_ptr, big_expert, big_start, big_count, sorted_pairs, N, K);
    if (max_sm > 0) {
      moe_v6_w2_small_bk128_kernel<false><<<dim3((K + 127) / 128, max_sm), 256, 0, stream>>>(
          inter_ptr, w2_ptr, nullptr, nullptr, nullptr, tw_ptr, cache3_ptr, num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K);
    }
  }

  if (has_emap) {
    moe_sum_vec8_ep_kernel<false><<<M, 256, 0, stream>>>(
        cache3_ptr, ids_ptr, emap_ptr, out_ptr, M, topk, K, E_global, E_local);
  } else {
    const int total_vecs = M * (K >> 3);
    moe_sum_vec8_dense_kernel<false><<<(total_vecs + 255) / 256, 256, 0, stream>>>(
        cache3_ptr, out_ptr, M, topk, K);
  }

  return out;
}

template <int ACT_TYPE>
static void dispatch_moe_bf16_act_impl(
    const __nv_bfloat16* x_bf16_ptr,
    const half* w1_ptr,
    const half* w2_ptr,
    const int16_t* ew1_exp_ptr,
    const int16_t* ew1_rows_ptr,
    const int16_t* ew2_exp_ptr,
    const int16_t* ew2_rows_ptr,
    const float* tw_ptr,
    const int32_t* ids_ptr,
    const int32_t* emap_ptr,
    void* inter_ptr,
    void* cache3_ptr,
    int32_t* scratch_ptr,
    int64_t scratch_numel,
    half* x16_ptr,
    int16_t* ex_ptr,
    int16_t* ei_ptr,
    __nv_bfloat16* out_ptr,
    int32_t M,
    int32_t K,
    int32_t N,
    int32_t topk,
    int32_t E_global,
    int32_t E_local,
    bool has_emap,
    int dev_idx,
    cudaStream_t stream) {
  const bool regime1 = (M == 1 || (M <= 4 && E_local >= 32));
  if (regime1) {
    dim3 g1((N + 1) / 2, M * topk);
    moe_smallm_w1_silu_kernel<true, ACT_TYPE><<<g1, 128, 0, stream>>>(
        x_bf16_ptr, w1_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
        ids_ptr, emap_ptr, N, K, topk, E_global, E_local);
    dim3 g2((K + 3) / 4, M);
    if (has_emap) {
      moe_smallm_w2_sum_kernel<true, true><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, ew2_exp_ptr, ew2_rows_ptr, tw_ptr, ids_ptr,
          emap_ptr, out_ptr, N, K, topk, E_global, E_local);
    } else {
      moe_smallm_w2_sum_kernel<false, true><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, ew2_exp_ptr, ew2_rows_ptr, tw_ptr, ids_ptr,
          nullptr, out_ptr, N, K, topk, E_global, E_local);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Regimes 2 & 3: quantize x [M, K] BF16 -> (x16_ws, ex_ws).
  C10_CUDA_CHECK(volta_bf16::core::quantize_rows(
      x_bf16_ptr,
      reinterpret_cast<__half*>(x16_ptr),
      ex_ptr,
      M, K, K, 1, K,
      volta_bf16::core::kDefaultTargetExp,
      stream));

  const int32_t total_pairs = M * topk;
  const int32_t avg_tok_per_expert = total_pairs / (E_global > 0 ? E_global : 1);

  if (M <= 32 || (M <= 64 && avg_tok_per_expert <= 3)) {
    constexpr int FMA_MAX = 4;
    const int32_t max_fma = (E_local < total_pairs) ? E_local : total_pairs;
    const int32_t sm_b1 = total_pairs / 32 + E_local;
    const int32_t sm_b2 = total_pairs / (FMA_MAX + 1);
    const int32_t max_sm = ((sm_b1 < sm_b2) ? sm_b1 : sm_b2) + 1;
    const int64_t need_i32 =
        static_cast<int64_t>(8) + 3LL * (max_fma + max_sm) + total_pairs;
    TORCH_CHECK(scratch_numel >= need_i32, "moe_decode_bf16_packed scratch_i32 too small");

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
        ids_ptr, emap_ptr, num_fma_ptr, fma_expert, fma_start, fma_count,
        num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs,
        total_pairs, E_global, E_local);
    if (M <= 8) {
      constexpr int TM = 2, NW = 2, NHW = 4, RPT2 = 2;
      moe_w1_silu_nosync_kernel<TM, NW, true, ACT_TYPE>
          <<<dim3((N + NW - 1) / NW, max_fma), NW * WARP_SIZE, 0, stream>>>(
              x16_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
              num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, N, K, topk);
      moe_v6_w13_small_bk128_kernel<true, ACT_TYPE>
          <<<dim3((N + 63) / 64, max_sm), 256, 0, stream>>>(
              x16_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K, topk);
      launch_moe_quantize_inter_rows_inplace(
          reinterpret_cast<uint4*>(inter_ptr), ei_ptr, total_local_pairs_ptr,
          total_pairs, N, stream);
      moe_w2_coalesced_kernel<TM, NHW, RPT2, true>
          <<<dim3((K + NHW * RPT2 - 1) / (NHW * RPT2), max_fma), NHW * 16, 0, stream>>>(
              reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
              ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
              num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, N, K);
      moe_v6_w2_small_bk128_kernel<true>
          <<<dim3((K + 127) / 128, max_sm), 256, 0, stream>>>(
              reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
              ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K);
    } else {
      constexpr int TM = 4, NW = 4, NHW = 8, RPT2 = 2;
      moe_w1_silu_nosync_kernel<TM, NW, true, ACT_TYPE>
          <<<dim3((N + NW - 1) / NW, max_fma), NW * WARP_SIZE, 0, stream>>>(
              x16_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
              num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, N, K, topk);
      moe_v6_w13_small_bk128_kernel<true, ACT_TYPE>
          <<<dim3((N + 63) / 64, max_sm), 256, 0, stream>>>(
              x16_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K, topk);
      launch_moe_quantize_inter_rows_inplace(
          reinterpret_cast<uint4*>(inter_ptr), ei_ptr, total_local_pairs_ptr,
          total_pairs, N, stream);
      moe_w2_coalesced_kernel<TM, NHW, RPT2, true>
          <<<dim3((K + NHW * RPT2 - 1) / (NHW * RPT2), max_fma), NHW * 16, 0, stream>>>(
              reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
              ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
              num_fma_ptr, fma_expert, fma_start, fma_count, sorted_pairs, N, K);
      moe_v6_w2_small_bk128_kernel<true>
          <<<dim3((K + 127) / 128, max_sm), 256, 0, stream>>>(
              reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
              ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K);
    }
  } else {
    prewarm_moe_big_smem_for_device(dev_idx);
    constexpr size_t SMEM_BIG = (128 + 256) * 8 * sizeof(uint4);  // 49,152 B
    constexpr size_t SMEM_BIG_BF16_W13 =
        SMEM_BIG + (128 + 2 * 128) * sizeof(int16_t);  // 49,920 B

    const int32_t small_thresh = (avg_tok_per_expert >= 200) ? 0 : 32;
    const int32_t bound_by_exp = total_pairs / 128 + E_local + 1;
    const int32_t bound_by_cnt = total_pairs / (small_thresh + 1) + 1;
    const int32_t max_big = (bound_by_exp < bound_by_cnt) ? bound_by_exp : bound_by_cnt;
    const int32_t max_sm =
        (small_thresh > 0) ? ((E_local < total_pairs) ? E_local : total_pairs) : 0;
    const int64_t need_i32 =
        static_cast<int64_t>(2 * E_local + 8) + 3LL * (max_big + max_sm) + total_pairs;
    TORCH_CHECK(scratch_numel >= need_i32, "moe_decode_bf16_packed scratch_i32 too small");

    int32_t* expert_counts = scratch_ptr;
    int32_t* expert_write_pos = expert_counts + E_local;
    int32_t* num_big_ptr = expert_write_pos + E_local;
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
          ids_ptr, emap_ptr, num_big_ptr, big_expert, big_start, big_count,
          num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs,
          total_pairs, E_global, E_local, small_thresh);
    } else {
      C10_CUDA_CHECK(cudaMemsetAsync(
          expert_counts, 0, static_cast<size_t>(E_local) * sizeof(int32_t), stream));
      int hist_blocks = (total_pairs + 255) / 256;
      if (hist_blocks > 160) hist_blocks = 160;
      if (hist_blocks < 1) hist_blocks = 1;

      moe_prefill_hist_kernel<512><<<hist_blocks, 256, 0, stream>>>(
          ids_ptr, emap_ptr, expert_counts, total_pairs, E_global, E_local);
      moe_prefill_scan_2bucket_kernel<<<1, 256, 0, stream>>>(
          expert_counts, expert_write_pos, num_big_ptr, big_expert, big_start, big_count,
          num_sm_ptr, sm_expert, sm_start, sm_count, E_local, small_thresh);
      moe_prefill_scatter_kernel<512><<<hist_blocks, 256, 0, stream>>>(
          ids_ptr, emap_ptr, expert_write_pos, sorted_pairs, total_pairs, E_global, E_local);
    }

    // Stage 1: W13 + bf16_ldexp_3step + fused activation -> BF16 sorted inter
    moe_v6_w13_big_kernel<true, ACT_TYPE>
        <<<dim3((N + 127) / 128, max_big), 256, SMEM_BIG_BF16_W13, stream>>>(
            x16_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
            num_big_ptr, big_expert, big_start, big_count, sorted_pairs, N, K, topk);
    if (max_sm > 0) {
      moe_v6_w13_small_bk128_kernel<true, ACT_TYPE>
          <<<dim3((N + 63) / 64, max_sm), 256, 0, stream>>>(
              x16_ptr, w1_ptr, ex_ptr, ew1_exp_ptr, ew1_rows_ptr, inter_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K, topk);
    }

    // Stage 1.5: In-place inter BF16 -> (FP16, ei_ws) guarded by total_local_pairs
    launch_moe_quantize_inter_rows_inplace(
        reinterpret_cast<uint4*>(inter_ptr), ei_ptr, total_local_pairs_ptr,
        total_pairs, N, stream);

    // Stage 2: W2 + bf16_ldexp_3step + fused topk_weight -> BF16 cache3
    moe_v6_w2_big_kernel<true>
        <<<dim3((K + 255) / 256, max_big), 256, SMEM_BIG, stream>>>(
            reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
            ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
            num_big_ptr, big_expert, big_start, big_count, sorted_pairs, N, K);
    if (max_sm > 0) {
      moe_v6_w2_small_bk128_kernel<true>
          <<<dim3((K + 127) / 128, max_sm), 256, 0, stream>>>(
              reinterpret_cast<const half*>(inter_ptr), w2_ptr, ei_ptr,
              ew2_exp_ptr, ew2_rows_ptr, tw_ptr, cache3_ptr,
              num_sm_ptr, sm_expert, sm_start, sm_count, sorted_pairs, N, K);
    }
  }

  // Stage 3: Deterministic vectorized FP32 sum across top_k slots -> BF16 out[M, K]
  if (has_emap) {
    moe_sum_vec8_ep_kernel<true><<<M, 256, 0, stream>>>(
        cache3_ptr, ids_ptr, emap_ptr, out_ptr, M, topk, K, E_global, E_local);
  } else {
    const int total_vecs = M * (K >> 3);
    moe_sum_vec8_dense_kernel<true><<<(total_vecs + 255) / 256, 256, 0, stream>>>(
        cache3_ptr, out_ptr, M, topk, K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor moe_decode_bf16_packed(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& w2,
    const c10::optional<at::Tensor>& ew1_exp,
    const c10::optional<at::Tensor>& ew1_rows,
    const c10::optional<at::Tensor>& ew2_exp,
    const c10::optional<at::Tensor>& ew2_rows,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    const c10::optional<at::Tensor>& expert_map,
    at::Tensor& inter,
    at::Tensor& cache3,
    at::Tensor& scratch_i32,
    at::Tensor& x16_ws,
    at::Tensor& ex_ws,
    at::Tensor& ei_ws,
    at::Tensor& out,
    int64_t act_type) {
  TORCH_CHECK(act_type == 0 || act_type == 1,
              "moe_decode_bf16_packed supports act_type 0 (silu) or 1 (gelu_tanh)");
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(w1.is_cuda() && w1.dtype() == torch::kFloat16 && w1.is_contiguous() && w1.dim() == 3);
  TORCH_CHECK(w2.is_cuda() && w2.dtype() == torch::kFloat16 && w2.is_contiguous() && w2.dim() == 3);
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 &&
              topk_weights.is_contiguous() && topk_weights.dim() == 2);
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 &&
              topk_ids.is_contiguous() && topk_ids.dim() == 2);
  TORCH_CHECK(inter.is_cuda() && inter.dtype() == torch::kBFloat16 && inter.is_contiguous());
  TORCH_CHECK(cache3.is_cuda() && cache3.dtype() == torch::kBFloat16 && cache3.is_contiguous());
  TORCH_CHECK(scratch_i32.is_cuda() && scratch_i32.dtype() == torch::kInt32 &&
              scratch_i32.is_contiguous());
  TORCH_CHECK(x16_ws.is_cuda() && x16_ws.dtype() == torch::kFloat16 && x16_ws.is_contiguous());
  TORCH_CHECK(ex_ws.is_cuda() && ex_ws.dtype() == torch::kInt16 && ex_ws.is_contiguous());
  TORCH_CHECK(ei_ws.is_cuda() && ei_ws.dtype() == torch::kInt16 && ei_ws.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.is_contiguous() &&
              out.dim() == 2);

  const auto dev = x.device();
  TORCH_CHECK(w1.device() == dev && w2.device() == dev && topk_weights.device() == dev &&
              topk_ids.device() == dev && inter.device() == dev && cache3.device() == dev &&
              scratch_i32.device() == dev && x16_ws.device() == dev &&
              ex_ws.device() == dev && ei_ws.device() == dev && out.device() == dev,
              "moe_decode_bf16_packed requires all tensors on the same CUDA device");

  TORCH_CHECK(x.size(0) >= 0 && x.size(0) <= INT32_MAX &&
              x.size(1) > 0 && x.size(1) <= INT32_MAX &&
              w2.size(2) > 0 && w2.size(2) <= INT32_MAX &&
              topk_ids.size(1) > 0 && topk_ids.size(1) <= INT32_MAX);
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t K = static_cast<int32_t>(x.size(1));
  const int32_t E_local = static_cast<int32_t>(w1.size(0));
  const int32_t N = static_cast<int32_t>(w2.size(2));
  const int32_t topk = static_cast<int32_t>(topk_ids.size(1));
  TORCH_CHECK(E_local >= 1 && E_local <= 512,
              "moe_decode_bf16_packed supports 1 <= E_local <= 512");
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be multiples of 8");
  TORCH_CHECK(w1.size(1) == 2 * static_cast<int64_t>(N) && w1.size(2) == K,
              "w1 must have shape [E_local, 2*N, K]");
  TORCH_CHECK(w2.size(0) == E_local && w2.size(1) == K,
              "w2 must have shape [E_local, K, N]");
  TORCH_CHECK(topk_ids.size(0) == M && topk_weights.size(0) == M && topk_weights.size(1) == topk,
              "topk_ids and topk_weights must have shape [M, topk]");
  TORCH_CHECK(out.size(0) == M && out.size(1) == K, "out must have shape [M, K]");

  const bool has_ew1_exp = ew1_exp.has_value() && ew1_exp->defined();
  const bool has_ew1_rows = ew1_rows.has_value() && ew1_rows->defined();
  const bool has_ew2_exp = ew2_exp.has_value() && ew2_exp->defined();
  const bool has_ew2_rows = ew2_rows.has_value() && ew2_rows->defined();
  TORCH_CHECK(has_ew1_exp != has_ew1_rows,
              "moe_decode_bf16_packed requires exactly one of ew1_exp or ew1_rows");
  TORCH_CHECK(has_ew2_exp != has_ew2_rows,
              "moe_decode_bf16_packed requires exactly one of ew2_exp or ew2_rows");

  const int16_t* ew1_exp_ptr = nullptr;
  const int16_t* ew1_rows_ptr = nullptr;
  const int16_t* ew2_exp_ptr = nullptr;
  const int16_t* ew2_rows_ptr = nullptr;
  if (has_ew1_exp) {
    TORCH_CHECK(ew1_exp->is_cuda() && ew1_exp->device() == dev &&
                ew1_exp->dtype() == torch::kInt16 && ew1_exp->is_contiguous() &&
                ew1_exp->dim() == 1 && ew1_exp->size(0) == E_local,
                "ew1_exp must be contiguous CUDA int16 [E_local]");
    ew1_exp_ptr = ew1_exp->data_ptr<int16_t>();
  } else {
    TORCH_CHECK(ew1_rows->is_cuda() && ew1_rows->device() == dev &&
                ew1_rows->dtype() == torch::kInt16 && ew1_rows->is_contiguous() &&
                ew1_rows->dim() == 2 && ew1_rows->size(0) == E_local &&
                ew1_rows->size(1) == 2 * static_cast<int64_t>(N),
                "ew1_rows must be contiguous CUDA int16 [E_local, 2*N]");
    ew1_rows_ptr = ew1_rows->data_ptr<int16_t>();
  }
  if (has_ew2_exp) {
    TORCH_CHECK(ew2_exp->is_cuda() && ew2_exp->device() == dev &&
                ew2_exp->dtype() == torch::kInt16 && ew2_exp->is_contiguous() &&
                ew2_exp->dim() == 1 && ew2_exp->size(0) == E_local,
                "ew2_exp must be contiguous CUDA int16 [E_local]");
    ew2_exp_ptr = ew2_exp->data_ptr<int16_t>();
  } else {
    TORCH_CHECK(ew2_rows->is_cuda() && ew2_rows->device() == dev &&
                ew2_rows->dtype() == torch::kInt16 && ew2_rows->is_contiguous() &&
                ew2_rows->dim() == 2 && ew2_rows->size(0) == E_local &&
                ew2_rows->size(1) == K,
                "ew2_rows must be contiguous CUDA int16 [E_local, K]");
    ew2_rows_ptr = ew2_rows->data_ptr<int16_t>();
  }

  const int64_t total_pairs_i64 = static_cast<int64_t>(M) * topk;
  TORCH_CHECK(total_pairs_i64 <= INT32_MAX, "M * topk exceeds INT32_MAX");
  TORCH_CHECK(inter.numel() >= total_pairs_i64 * N, "inter workspace too small");
  const bool regime1 = (M == 1 || (M <= 4 && E_local >= 32));
  if (!regime1) {
    TORCH_CHECK(cache3.numel() >= total_pairs_i64 * K, "cache3 workspace too small");
    TORCH_CHECK(x16_ws.numel() >= static_cast<int64_t>(M) * K, "x16_ws workspace too small");
    TORCH_CHECK(ex_ws.numel() >= M, "ex_ws workspace too small");
    TORCH_CHECK(ei_ws.numel() >= total_pairs_i64, "ei_ws workspace too small");
    const int64_t max_tiles = total_pairs_i64 / 32 + 2 * static_cast<int64_t>(E_local) + 4;
    const int64_t need_i32 =
        3 * static_cast<int64_t>(E_local) + 8 + total_pairs_i64 + 3 * max_tiles;
    TORCH_CHECK(scratch_i32.numel() >= need_i32, "scratch_i32 workspace too small");
  }
  if (M == 0) return out;

  TORCH_CHECK(
      volta_bf16::core::is_aligned16(x.data_ptr()) &&
          volta_bf16::core::is_aligned16(w1.data_ptr()) &&
          volta_bf16::core::is_aligned16(w2.data_ptr()) &&
          volta_bf16::core::is_aligned16(inter.data_ptr()) &&
          volta_bf16::core::is_aligned16(out.data_ptr()) &&
          (regime1 ||
           (volta_bf16::core::is_aligned16(cache3.data_ptr()) &&
            volta_bf16::core::is_aligned16(x16_ws.data_ptr()))),
      "moe_decode_bf16_packed requires 16-byte aligned CUDA pointers");

  const bool has_emap = expert_map.has_value() && expert_map->defined();
  const int32_t* emap_ptr = nullptr;
  int32_t E_global = E_local;
  if (has_emap) {
    TORCH_CHECK(expert_map->is_cuda() && expert_map->device() == dev &&
                expert_map->dtype() == torch::kInt32 && expert_map->is_contiguous() &&
                expert_map->dim() == 1 && expert_map->size(0) > 0 &&
                expert_map->size(0) <= INT32_MAX);
    emap_ptr = expert_map->data_ptr<int32_t>();
    E_global = static_cast<int32_t>(expert_map->size(0));
  }

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  const __nv_bfloat16* x_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const half* w1_ptr = reinterpret_cast<const half*>(w1.data_ptr<at::Half>());
  const half* w2_ptr = reinterpret_cast<const half*>(w2.data_ptr<at::Half>());
  void* inter_ptr = inter.data_ptr();
  void* cache3_ptr = cache3.data_ptr();
  int32_t* scratch_ptr = scratch_i32.data_ptr<int32_t>();
  half* x16_ptr = reinterpret_cast<half*>(x16_ws.data_ptr<at::Half>());
  int16_t* ex_ptr = ex_ws.data_ptr<int16_t>();
  int16_t* ei_ptr = ei_ws.data_ptr<int16_t>();
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int32_t* ids_ptr = topk_ids.data_ptr<int32_t>();
  const float* tw_ptr = topk_weights.data_ptr<float>();

  if (act_type == 0) {
    dispatch_moe_bf16_act_impl<0>(
        x_bf16_ptr, w1_ptr, w2_ptr, ew1_exp_ptr, ew1_rows_ptr, ew2_exp_ptr, ew2_rows_ptr,
        tw_ptr, ids_ptr, emap_ptr, inter_ptr, cache3_ptr, scratch_ptr, scratch_i32.numel(),
        x16_ptr, ex_ptr, ei_ptr, out_ptr, M, K, N, topk, E_global, E_local, has_emap,
        dev_idx, stream);
  } else {
    dispatch_moe_bf16_act_impl<1>(
        x_bf16_ptr, w1_ptr, w2_ptr, ew1_exp_ptr, ew1_rows_ptr, ew2_exp_ptr, ew2_rows_ptr,
        tw_ptr, ids_ptr, emap_ptr, inter_ptr, cache3_ptr, scratch_ptr, scratch_i32.numel(),
        x16_ptr, ex_ptr, ei_ptr, out_ptr, M, K, N, topk, E_global, E_local, has_emap,
        dev_idx, stream);
  }
  return out;
}

}  // namespace attpatt_v100
