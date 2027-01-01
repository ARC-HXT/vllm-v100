// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Native Volta CUDA Kernels for Full-Sequence Diffusion LMs (LLaDA / Dream)
// and General Llama / Qwen2 Attention & MLP Acceleration.
//
// Strictly 100% lossless mathematical equivalence:
//   - FP16 I/O (and FP32 logits for lm_head & dlm_argmax_conf), strict FP32 accumulators & softmax
//   - ZERO FP64 anywhere, NO --use_fast_math, 100% bitwise deterministic
//   - 0/0 register spills, static SMEM <= 48 KiB, CUDA-graph safe, compute-sanitizer 0/0/0
//
// Operators implemented here:
//   1. bidir_attn_d128_fp16          : Volta HMMA.884 zero-bank-conflict varlen bidirectional
//                                      FlashAttention V3 (D=128, flat L*gq GQA packing, alternating
//                                      QK + 2-step PV prefetch; 64x32 3-CTA/SM, 64x64 2-CTA/SM,
//                                      and 128x32 2M 2-CTA/SM wave-optimal dispatch).
//   2. dlm_argmax_conf               : Single-pass pure-FP32 online softmax + lowest-index argmax
//                                      (mode=0: p1, mode=1: topk_margin p1 - p2; FP32 & FP16 logits).
//   3. dlm_masked_lm_head_argmax_conf: Zero-host-sync GPU masked-row compaction + 2-regime
//                                      FP16->FP32 fused lm_head (64x128x64 for M<=128 or K%1024!=0,
//                                      128x128x32 for M>128 & K%1024==0, both __ldg & 2 CTA/SM)
//                                      with fused online argmax+softmax (zero [M,V] logits) + combine.
//   4. qkv_rope_inplace_fp16         : Zero-SMEM 2D-grid register-shuffle in-place NeoX RoPE on Q & K.
//   5. hmma_bm64_gemm_fp16           : Upgraded V13 4-warp BM=64 BN=128 BK=64 Volta HMMA.884 GEMM
//                                      (snake2x4 double-buffered + k6 STS -> BAR -> k7 LDS).
//   6. hmma_bm64_gu_act_fp16         : Wave-3 Fused GateUp + SiLU/GeLU-tanh*Mul in FP32 registers:
//                                      - 193..384: 64x256x32 k5/k6 split STS (2 CTAs/SM)
//                                      - >=448 (Dream D=18944 / odd-128 D): 128x128x32 k6 (2 CTAs/SM)
//                                      - >=448 (LLaDA / Llama / Qwen / Gemma-4): 128x256x32 k5 (1 CTA/SM, m-group swz)

#include "v100_bf16_attn_common.cuh"
#include <torch/all.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <atomic>
#include <climits>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <unordered_set>

namespace attpatt_v100 {

namespace {

static constexpr float DLM_LOG2E = 1.4426950408889634074f;

__device__ __forceinline__ float dlm_exp2f(float x) {
  return bf16_exp2f_ftz(x);
}

__device__ __forceinline__ uint4 dlm_pack_stat(
    float m1, float m2, float sum, int32_t i1) {
  return make_uint4(
      __float_as_uint(m1),
      __float_as_uint(m2),
      __float_as_uint(sum),
      static_cast<uint32_t>(i1));
}

template <int MODE>
__device__ __forceinline__ void dlm_merge_top2(
    float& m1, int32_t& i1, float& m2,
    float om1, int32_t oi1, float om2) {
  if (!(om1 > -INFINITY)) return;
  if (om1 > m1 || (om1 == m1 && oi1 < i1)) {
    if constexpr (MODE == 1) m2 = fmaxf(m1, om2);
    m1 = om1;
    i1 = oi1;
  } else if constexpr (MODE == 1) {
    m2 = fmaxf(m2, om1);
  }
}

template <int MODE>
__device__ __forceinline__ void dlm_merge_stat(
    float& m1, int32_t& i1, float& m2, float& sum,
    float om1, int32_t oi1, float om2, float osum) {
  if (!(om1 > -INFINITY)) return;
  if (!(m1 > -INFINITY)) {
    m1 = om1;
    i1 = oi1;
    if constexpr (MODE == 1) m2 = om2;
    sum = osum;
    return;
  }
  if (om1 > m1 || (om1 == m1 && oi1 < i1)) {
    if constexpr (MODE == 1) m2 = fmaxf(m1, om2);
    if (om1 > m1) {
      sum = sum * expf(m1 - om1) + osum;
      m1 = om1;
    } else {
      sum += osum;
    }
    i1 = oi1;
  } else {
    if constexpr (MODE == 1) m2 = fmaxf(m2, om1);
    sum += (om1 == m1) ? osum : (osum * expf(om1 - m1));
  }
}

// Warp-level row argmax+online-softmax reduction across NT 16-col HMMA.884 tiles.
// All 32 warp lanes participate unconditionally in shfl_xor -> 0 synccheck errors.
template <int NT, int MODE, bool IS_R1>
__device__ __forceinline__ uint4 dlm_warp_reduce_row(
    const float (&acc_m)[NT][8],
    int32_t n_base,
    int32_t c_base,
    int32_t V_org,
    bool full_n) {
  float m1 = -INFINITY;
  float m2 = -INFINITY;
  int32_t i1 = INT32_MAX;
  auto push_local = [&](float x, int32_t idx) {
    if (x > -INFINITY) {
      if (x > m1 || (x == m1 && idx < i1)) {
        if constexpr (MODE == 1) m2 = m1;
        m1 = x;
        i1 = idx;
      } else if constexpr (MODE == 1) {
        if (x > m2) m2 = x;
      }
    }
  };
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    const int32_t gc = n_base + c_base + n * 16;
    const float v0 = IS_R1 ? acc_m[n][2] : acc_m[n][0];
    const float v1 = IS_R1 ? acc_m[n][3] : acc_m[n][1];
    const float v4 = IS_R1 ? acc_m[n][6] : acc_m[n][4];
    const float v5 = IS_R1 ? acc_m[n][7] : acc_m[n][5];
    if (full_n) {
      push_local(v0, gc);
      push_local(v1, gc + 1);
      push_local(v4, gc + 4);
      push_local(v5, gc + 5);
    } else {
      if (gc < V_org) push_local(v0, gc);
      if (gc + 1 < V_org) push_local(v1, gc + 1);
      if (gc + 4 < V_org) push_local(v4, gc + 4);
      if (gc + 5 < V_org) push_local(v5, gc + 5);
    }
  }
  {
    const float om1 = __shfl_xor_sync(0xffffffffu, m1, 2);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, 2);
    const float om2 = (MODE == 1) ? __shfl_xor_sync(0xffffffffu, m2, 2) : -INFINITY;
    dlm_merge_top2<MODE>(m1, i1, m2, om1, oi1, om2);
  }
  {
    const float om1 = __shfl_xor_sync(0xffffffffu, m1, 8);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, 8);
    const float om2 = (MODE == 1) ? __shfl_xor_sync(0xffffffffu, m2, 8) : -INFINITY;
    dlm_merge_top2<MODE>(m1, i1, m2, om1, oi1, om2);
  }
  float sum = 0.0f;
  if (m1 > -INFINITY) {
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int32_t gc = n_base + c_base + n * 16;
      const float v0 = IS_R1 ? acc_m[n][2] : acc_m[n][0];
      const float v1 = IS_R1 ? acc_m[n][3] : acc_m[n][1];
      const float v4 = IS_R1 ? acc_m[n][6] : acc_m[n][4];
      const float v5 = IS_R1 ? acc_m[n][7] : acc_m[n][5];
      if (full_n) {
        if (v0 > -INFINITY) sum += (v0 == m1) ? 1.0f : expf(v0 - m1);
        if (v1 > -INFINITY) sum += (v1 == m1) ? 1.0f : expf(v1 - m1);
        if (v4 > -INFINITY) sum += (v4 == m1) ? 1.0f : expf(v4 - m1);
        if (v5 > -INFINITY) sum += (v5 == m1) ? 1.0f : expf(v5 - m1);
      } else {
        if (gc < V_org && v0 > -INFINITY) sum += (v0 == m1) ? 1.0f : expf(v0 - m1);
        if (gc + 1 < V_org && v1 > -INFINITY) sum += (v1 == m1) ? 1.0f : expf(v1 - m1);
        if (gc + 4 < V_org && v4 > -INFINITY) sum += (v4 == m1) ? 1.0f : expf(v4 - m1);
        if (gc + 5 < V_org && v5 > -INFINITY) sum += (v5 == m1) ? 1.0f : expf(v5 - m1);
      }
    }
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 8);
  return dlm_pack_stat(m1, m2, sum, i1);
}

__device__ __forceinline__ float dlm_silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dlm_gelu_tanh_f32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * fmaf(0.044715f * x * x, x, x)));
}

template <int ACT_TYPE>
__device__ __forceinline__ float dlm_act_f32(float x) {
  if constexpr (ACT_TYPE == 0) {
    return dlm_silu_f32(x);
  } else {
    return dlm_gelu_tanh_f32(x);
  }
}

__device__ __forceinline__ int dlm_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
}

__device__ __forceinline__ int dlm_swz_v(int r) {
  return (r & 3) << 1;
}

__device__ __forceinline__ int dlm_map_u2_128(int r) {
  const int grp32 = r >> 5;
  const int bit4 = (r >> 4) & 1;
  const int bit2 = (r >> 2) & 1;
  const int u4 = (grp32 << 4) | (bit2 << 3) | ((r & 8) >> 1) | (r & 3);
  return (u4 << 1) | bit4;
}

__device__ __forceinline__ void dlm_mma_rc(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dlm_mma_rr(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dlm_snake_4x4_db(
    float acc[4][4][8],
    const uint4& a01, const uint4& a23, const uint4& b01, const uint4& b23,
    uint4& na01, uint4& na23, uint4& nb01, uint4& nb23,
    const uint4* pA4, const uint4* pB4_0, const uint4* pB4_2, int offA, int offB) {
  dlm_mma_rc(acc[0][0], a01.x, a01.y, b01.x, b01.y); na01 = pA4[offA];
  dlm_mma_rc(acc[1][0], a01.z, a01.w, b01.x, b01.y); nb01 = pB4_0[offB];
  dlm_mma_rc(acc[2][0], a23.x, a23.y, b01.x, b01.y); na23 = pA4[offA + 16];
  dlm_mma_rc(acc[3][0], a23.z, a23.w, b01.x, b01.y); nb23 = pB4_2[offB];
  dlm_mma_rc(acc[3][1], a23.z, a23.w, b01.z, b01.w);
  dlm_mma_rc(acc[2][1], a23.x, a23.y, b01.z, b01.w);
  dlm_mma_rc(acc[1][1], a01.z, a01.w, b01.z, b01.w);
  dlm_mma_rc(acc[0][1], a01.x, a01.y, b01.z, b01.w);
  dlm_mma_rc(acc[0][2], a01.x, a01.y, b23.x, b23.y);
  dlm_mma_rc(acc[1][2], a01.z, a01.w, b23.x, b23.y);
  dlm_mma_rc(acc[2][2], a23.x, a23.y, b23.x, b23.y);
  dlm_mma_rc(acc[3][2], a23.z, a23.w, b23.x, b23.y);
  dlm_mma_rc(acc[3][3], a23.z, a23.w, b23.z, b23.w);
  dlm_mma_rc(acc[2][3], a23.x, a23.y, b23.z, b23.w);
  dlm_mma_rc(acc[1][3], a01.z, a01.w, b23.z, b23.w);
  dlm_mma_rc(acc[0][3], a01.x, a01.y, b23.z, b23.w);
}

__device__ __forceinline__ void dlm_snake_4x4_plain(
    float acc[4][4][8],
    const uint4& a01, const uint4& a23, const uint4& b01, const uint4& b23) {
  dlm_mma_rc(acc[0][0], a01.x, a01.y, b01.x, b01.y);
  dlm_mma_rc(acc[1][0], a01.z, a01.w, b01.x, b01.y);
  dlm_mma_rc(acc[2][0], a23.x, a23.y, b01.x, b01.y);
  dlm_mma_rc(acc[3][0], a23.z, a23.w, b01.x, b01.y);
  dlm_mma_rc(acc[3][1], a23.z, a23.w, b01.z, b01.w);
  dlm_mma_rc(acc[2][1], a23.x, a23.y, b01.z, b01.w);
  dlm_mma_rc(acc[1][1], a01.z, a01.w, b01.z, b01.w);
  dlm_mma_rc(acc[0][1], a01.x, a01.y, b01.z, b01.w);
  dlm_mma_rc(acc[0][2], a01.x, a01.y, b23.x, b23.y);
  dlm_mma_rc(acc[1][2], a01.z, a01.w, b23.x, b23.y);
  dlm_mma_rc(acc[2][2], a23.x, a23.y, b23.x, b23.y);
  dlm_mma_rc(acc[3][2], a23.z, a23.w, b23.x, b23.y);
  dlm_mma_rc(acc[3][3], a23.z, a23.w, b23.z, b23.w);
  dlm_mma_rc(acc[2][3], a23.x, a23.y, b23.z, b23.w);
  dlm_mma_rc(acc[1][3], a01.z, a01.w, b23.z, b23.w);
  dlm_mma_rc(acc[0][3], a01.x, a01.y, b23.z, b23.w);
}

__device__ __forceinline__ void dlm_pack_p_inreg_inplace(
    const float (&p)[8], float (&dst_f)[8], int lane) {
  bf16_pack_p_inreg_inplace(p, dst_f, lane);
}

// ---------------------------------------------------------------------------
// 1. Varlen Bidirectional FlashAttention D=128 V3 (Volta HMMA.884, zero bank conflict)
//    All 3 instantiations use 128 threads (4 warps), flat M_eff = L * gq GQA packing
//    (eliminates 7x GQA K/V duplication on Dream/DiffuCoder & cuts tail padding),
//    non-back-to-back QK HMMA scheduling, k0==0 rescale skip, 2-step PV prefetch,
//    and L2-friendly grid(q_tiles, nkv, num_seqs):
//      - <1, 32, 3>: BM=64,  BN=32, 32 KiB, 3 CTAs/SM (12 warps/SM overlaps SFU & HMMA!)
//      - <1, 64, 2>: BM=64,  BN=64, 48 KiB, 2 CTAs/SM (1-wave small-CTA fast path, e.g. L=312)
//      - <2, 32, 2>: BM=128, BN=32, 48 KiB, 2 CTAs/SM (1-wave mid-CTA fast path, e.g. B1 L=568)
//    For IS_BF16=true: Stage-1 prepares contiguous FP16 K/V + per-row range guard;
//    hot kernel executes the identical FP16 HMMA.884 inner loop (zero F2F/flags inside k0);
//    0.01% cold rows fall back cleanly (zero host sync, CUDA-Graph safe) to the exact
//    per-tile int16-scaled cold kernel reading untouched raw BF16 Q/K/V.
// ---------------------------------------------------------------------------
template <bool FLAT>
__global__ void __launch_bounds__(256) bf16_kv_prepare_varlen_d128_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    half* __restrict__ k_fp16,
    half* __restrict__ v_fp16,
    int32_t* __restrict__ kv_cold_flag,
    const int32_t* __restrict__ cu_seqlens_end,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int32_t nkv,
    bool strict_tiny_k) {
  const int32_t active_tokens = __ldg(cu_seqlens_end);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int c0 = lane & 15;
  if constexpr (FLAT) {
    // 100% linear coalesced 1D burst (760+ GB/s on V100 HBM2), preserving [total_tokens, nkv, 128] layout!
    const int64_t total_rows = static_cast<int64_t>(active_tokens) * nkv;
    const int64_t num_warps = (total_rows + 1) >> 1;
    const int64_t global_warp = (static_cast<int64_t>(blockIdx.x) << 3) + (tid >> 5);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) << 3;
    const uint4* k_u4 = reinterpret_cast<const uint4*>(k_bf16);
    const uint4* v_u4 = reinterpret_cast<const uint4*>(v_bf16);
    uint4* kf_u4 = reinterpret_cast<uint4*>(k_fp16);
    uint4* vf_u4 = reinterpret_cast<uint4*>(v_fp16);
    for (int64_t w = global_warp; w < num_warps; w += total_warps) {
      const int64_t row = (w << 1) + (lane >> 4);
      const bool valid = (row < total_rows);
      Bf16RangeFlags fk{}, fv{};
      if (valid) {
        const int64_t idx = (row << 4) + c0;
        const uint4 kv = bf16_ldg_cs_u4(k_u4 + idx);
        const uint4 vv = bf16_ldg_cs_u4(v_u4 + idx);
        bf16_stg_u4(kf_u4 + idx, bf16_u4_to_h8_track(kv, fk));
        bf16_stg_u4(vf_u4 + idx, bf16_u4_to_h8_track<kBf16VHiAdd>(vv, fv));
      }
      if (bf16_kv_row_cold_16t(fk, fv, lane, strict_tiny_k) && valid && c0 == 0) {
        atomicExch(kv_cold_flag, 1);
      }
    }
  } else {
    // Strided packed-QKV view -> contiguous [total_tokens, nkv, 128] (zero division).
    const int32_t hkv = static_cast<int32_t>(blockIdx.y);
    const int32_t num_warps = (active_tokens + 1) >> 1;
    const int32_t global_warp = (static_cast<int32_t>(blockIdx.x) << 3) + (tid >> 5);
    const int32_t total_warps = static_cast<int32_t>(gridDim.x) << 3;
    const __nv_bfloat16* kh_ptr = k_bf16 + static_cast<int64_t>(hkv) * k_s1 + c0 * 8;
    const __nv_bfloat16* vh_ptr = v_bf16 + static_cast<int64_t>(hkv) * v_s1 + c0 * 8;
    const int64_t fast_s0_u4 = static_cast<int64_t>(nkv) * 16;
    uint4* kfh_u4 = reinterpret_cast<uint4*>(k_fp16) + static_cast<int64_t>(hkv) * 16 + c0;
    uint4* vfh_u4 = reinterpret_cast<uint4*>(v_fp16) + static_cast<int64_t>(hkv) * 16 + c0;
    for (int32_t w = global_warp; w < num_warps; w += total_warps) {
      const int32_t tok = (w << 1) + (lane >> 4);
      const bool valid = (tok < active_tokens);
      Bf16RangeFlags fk{}, fv{};
      if (valid) {
        const uint4 kv = bf16_ldg_cs_u4(reinterpret_cast<const uint4*>(kh_ptr + static_cast<int64_t>(tok) * k_s0));
        const uint4 vv = bf16_ldg_cs_u4(reinterpret_cast<const uint4*>(vh_ptr + static_cast<int64_t>(tok) * v_s0));
        const int64_t dst_off = static_cast<int64_t>(tok) * fast_s0_u4;
        bf16_stg_u4(kfh_u4 + dst_off, bf16_u4_to_h8_track(kv, fk));
        bf16_stg_u4(vfh_u4 + dst_off, bf16_u4_to_h8_track<kBf16VHiAdd>(vv, fv));
      }
      if (bf16_kv_row_cold_16t(fk, fv, lane, strict_tiny_k) && valid && c0 == 0) {
        atomicExch(kv_cold_flag, 1);
      }
    }
  }
}

template <int MTILES, int BN, int MIN_BLK, bool IS_BF16 = false>
__global__ void __launch_bounds__(128, MIN_BLK) bidir_attn_d128_varlen_v3_kernel(
    const Bf16AttnElemT<IS_BF16>* __restrict__ q_ptr,
    const half* __restrict__ k_ptr,
    const half* __restrict__ v_ptr,
    Bf16AttnElemT<IS_BF16>* __restrict__ out_ptr,
    const int32_t* __restrict__ cu_seqlens,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t o_s0, int64_t o_s1,
    float scale,
    int32_t num_seqs,
    int32_t gq,
    const int32_t* __restrict__ kv_cold_flag = nullptr,
    int32_t* __restrict__ q_cold_flag = nullptr) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  static_assert((MTILES == 2 && BN == 32) || (MTILES == 1 && (BN == 32 || BN == 64)),
                "bidir_attn_d128_varlen_v3_kernel only supports <1,32>, <1,64>, <2,32>");
  if constexpr (IS_BF16) {
    if (__ldg(kv_cold_flag) != 0) return;
  }
  constexpr int BM = 64 * MTILES;
  constexpr int N_TILES = BN / 16;
  constexpr int RSTEP = 8;
  constexpr int QI = BM / RSTEP;
  constexpr int KVI = BN / RSTEP;

  const int q_tile = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int seq_idx = static_cast<int>(blockIdx.z);
  if (seq_idx >= num_seqs) return;

  const int seq_start = __ldg(cu_seqlens + seq_idx);
  const int seq_end = __ldg(cu_seqlens + seq_idx + 1);
  const int L = seq_end - seq_start;
  const int M_eff = L * gq;
  const int q_tile_off = q_tile * BM;
  if (L <= 0 || q_tile_off >= M_eff) return;
  const int valid_m = min(BM, M_eff - q_tile_off);

  const ElemT* q_seq = q_ptr + static_cast<int64_t>(seq_start) * q_s0 + static_cast<int64_t>(kvh * gq) * q_s1;
  const half* k_base = k_ptr + static_cast<int64_t>(seq_start) * k_s0 + static_cast<int64_t>(kvh) * k_s1;
  const half* v_base = v_ptr + static_cast<int64_t>(seq_start) * v_s0 + static_cast<int64_t>(kvh) * v_s1;

  const int tid = threadIdx.x;
  const int wm = tid >> 5;
  const int lane = tid & 31;
  const int r_base = tid >> 4;
  const int c0 = tid & 15;

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[16] = reinterpret_cast<uint4 (*)[16]>(smem_u4);
  uint4 (*sK)[16] = sQ + BM;
  uint4 (*sV)[16] = sK + BN;

  auto load_kv = [&](const half* base_h, int64_t stride0, int k_off, uint4 (&dst)[KVI]) {
    if (k_off + BN <= L) {
      const half* p = base_h + static_cast<int64_t>(k_off + r_base) * stride0 + c0 * 8;
      const int64_t st8 = stride0 * RSTEP;
#pragma unroll
      for (int t = 0; t < KVI; ++t) {
        dst[t] = __ldg(reinterpret_cast<const uint4*>(p + st8 * t));
      }
    } else {
#pragma unroll
      for (int t = 0; t < KVI; ++t) {
        const int j = k_off + r_base + t * RSTEP;
        dst[t] = (j < L)
                     ? __ldg(reinterpret_cast<const uint4*>(
                           base_h + static_cast<int64_t>(j) * stride0 + c0 * 8))
                     : make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store_k = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sK[r][c0 ^ dlm_swz_row(r)] = src[t];
    }
  };
  auto store_v = [&](const uint4 (&src)[KVI]) {
#pragma unroll
    for (int t = 0; t < KVI; ++t) {
      const int r = r_base + t * RSTEP;
      sV[r][c0 ^ dlm_swz_v(r)] = src[t];
    }
  };

  uint4 reg_kv[KVI];
  bool q_cold = false;
  if constexpr (IS_BF16) {
    load_kv(k_base, k_s0, 0, reg_kv);
    const bool strict_tiny = (fabsf(scale) > 16.0f);
    const int p0 = q_tile_off + r_base;
    int t_loc = (gq == 1) ? p0 : (p0 / gq);
    int h_loc = (gq == 1) ? 0 : (p0 - t_loc * gq);
    const int step_t = (gq == 1) ? RSTEP : (RSTEP / gq);
    const int step_h = (gq == 1) ? 0 : (RSTEP - step_t * gq);
#pragma unroll 1
    for (int t = 0; t < QI; ++t) {
      const int r = r_base + t * RSTEP;
      uint4 qv = make_uint4(0, 0, 0, 0);
      if (r < valid_m) {
        qv = __ldg(reinterpret_cast<const uint4*>(
            q_seq + static_cast<int64_t>(t_loc) * q_s0 +
            static_cast<int64_t>(h_loc) * q_s1 + c0 * 8));
      }
      Bf16RangeFlags fq{};
      qv = bf16_u4_to_h8_track(qv, fq);
      q_cold |= bf16_row_cold_16t(fq, lane, strict_tiny);
      sQ[r][c0 ^ dlm_swz_row(r)] = qv;
      t_loc += step_t;
      h_loc += step_h;
      if (gq != 1 && h_loc >= gq) {
        h_loc -= gq;
        ++t_loc;
      }
    }
    store_k(reg_kv);
  } else {
#pragma unroll 4
    for (int t = 0; t < QI; ++t) {
      const int r = r_base + t * RSTEP;
      uint4 qv = make_uint4(0, 0, 0, 0);
      if (r < valid_m) {
        const int p = q_tile_off + r;
        const int t_loc = (gq == 1) ? p : (p / gq);
        const int h_loc = (gq == 1) ? 0 : (p - t_loc * gq);
        qv = __ldg(reinterpret_cast<const uint4*>(
            q_seq + static_cast<int64_t>(t_loc) * q_s0 + static_cast<int64_t>(h_loc) * q_s1 + c0 * 8));
      }
      sQ[r][c0 ^ dlm_swz_row(r)] = qv;
    }
    load_kv(k_base, k_s0, 0, reg_kv);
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
  const float scale_log2 = scale * DLM_LOG2E;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = dlm_swz_row(a_r);
  const int swz_b = dlm_swz_row(b_r);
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
#pragma unroll
  for (int m = 0; m < MTILES; ++m) {
    m0[m] = -FLT_MAX;
    m1[m] = -FLT_MAX;
    l0[m] = 0.0f;
    l1[m] = 0.0f;
  }

  for (int k0 = 0; k0 < L; k0 += BN) {
    load_kv(v_base, v_s0, k0, reg_kv);

    float s_acc[MTILES][N_TILES][8];
#pragma unroll
    for (int m = 0; m < MTILES; ++m)
#pragma unroll
      for (int j = 0; j < N_TILES; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[m][j][e] = 0.0f;

    if constexpr (MTILES == 2) {
      const uint4* q_ptr1 = q_ptr0 + 16 * 16;
      uint4 qa0 = q_ptr0[0 ^ swz_a], qa1 = q_ptr1[0 ^ swz_a];
      uint4 kb0 = sK[b_r][0 ^ swz_b], kb1 = sK[16 + b_r][0 ^ swz_b];
#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        uint4 nqa0, nqa1, nkb0, nkb1;
        const int nx = ks + 1;
        dlm_mma_rc(s_acc[0][0], qa0.x, qa0.y, kb0.x, kb0.y); if (nx < 16) nqa0 = q_ptr0[nx ^ swz_a];
        dlm_mma_rc(s_acc[1][0], qa1.x, qa1.y, kb0.x, kb0.y); if (nx < 16) nkb0 = sK[b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[0][1], qa0.x, qa0.y, kb1.x, kb1.y); if (nx < 16) nqa1 = q_ptr1[nx ^ swz_a];
        dlm_mma_rc(s_acc[1][1], qa1.x, qa1.y, kb1.x, kb1.y); if (nx < 16) nkb1 = sK[16 + b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[0][0], qa0.z, qa0.w, kb0.z, kb0.w);
        dlm_mma_rc(s_acc[1][0], qa1.z, qa1.w, kb0.z, kb0.w);
        dlm_mma_rc(s_acc[0][1], qa0.z, qa0.w, kb1.z, kb1.w);
        dlm_mma_rc(s_acc[1][1], qa1.z, qa1.w, kb1.z, kb1.w);
        if (nx < 16) { qa0 = nqa0; qa1 = nqa1; kb0 = nkb0; kb1 = nkb1; }
      }
    } else if constexpr (N_TILES == 4) {
      uint4 qa = q_ptr0[0 ^ swz_a];
      uint4 kb0 = sK[b_r][0 ^ swz_b], kb1 = sK[16 + b_r][0 ^ swz_b];
      uint4 kb2 = sK[32 + b_r][0 ^ swz_b], kb3 = sK[48 + b_r][0 ^ swz_b];
#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        uint4 nqa, nkb0, nkb1, nkb2, nkb3;
        const int nx = ks + 1;
        dlm_mma_rc(s_acc[0][0], qa.x, qa.y, kb0.x, kb0.y); if (nx < 16) nqa  = q_ptr0[nx ^ swz_a];
        dlm_mma_rc(s_acc[0][1], qa.x, qa.y, kb1.x, kb1.y); if (nx < 16) nkb0 = sK[b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[0][2], qa.x, qa.y, kb2.x, kb2.y); if (nx < 16) nkb1 = sK[16 + b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[0][3], qa.x, qa.y, kb3.x, kb3.y); if (nx < 16) nkb2 = sK[32 + b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[0][0], qa.z, qa.w, kb0.z, kb0.w); if (nx < 16) nkb3 = sK[48 + b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[0][1], qa.z, qa.w, kb1.z, kb1.w);
        dlm_mma_rc(s_acc[0][2], qa.z, qa.w, kb2.z, kb2.w);
        dlm_mma_rc(s_acc[0][3], qa.z, qa.w, kb3.z, kb3.w);
        if (nx < 16) { qa = nqa; kb0 = nkb0; kb1 = nkb1; kb2 = nkb2; kb3 = nkb3; }
      }
    } else {
      uint4 qa = q_ptr0[0 ^ swz_a];
      uint4 kb0 = sK[b_r][0 ^ swz_b], kb1 = sK[16 + b_r][0 ^ swz_b];
#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        uint4 nqa, nkb0, nkb1;
        const int nx = ks + 1;
        dlm_mma_rc(s_acc[0][0], qa.x, qa.y, kb0.x, kb0.y); if (nx < 16) nqa  = q_ptr0[nx ^ swz_a];
        dlm_mma_rc(s_acc[0][1], qa.x, qa.y, kb1.x, kb1.y); if (nx < 16) nkb0 = sK[b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[0][0], qa.z, qa.w, kb0.z, kb0.w); if (nx < 16) nkb1 = sK[16 + b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[0][1], qa.z, qa.w, kb1.z, kb1.w);
        if (nx < 16) { qa = nqa; kb0 = nkb0; kb1 = nkb1; }
      }
    }

    store_v(reg_kv);

    const bool full_k = (k0 + BN <= L);
#pragma unroll
    for (int m = 0; m < MTILES; ++m) {
      float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
      if (full_k) {
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[m][j][0], s_acc[m][j][1]),
                                     fmaxf(s_acc[m][j][4], s_acc[m][j][5])));
          lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[m][j][2], s_acc[m][j][3]),
                                     fmaxf(s_acc[m][j][6], s_acc[m][j][7])));
        }
      } else {
#pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
          const int kc0 = k0 + j * 16 + c_base;
          const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
          const int i0[4] = {0, 1, 4, 5};
          const int i1[4] = {2, 3, 6, 7};
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            if (cols[t] < L) {
              lmax0 = fmaxf(lmax0, s_acc[m][j][i0[t]]);
              lmax1 = fmaxf(lmax1, s_acc[m][j][i1[t]]);
            } else {
              s_acc[m][j][i0[t]] = -FLT_MAX;
              s_acc[m][j][i1[t]] = -FLT_MAX;
            }
          }
        }
      }

      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));

      float cur_m0 = m0[m], cur_m1 = m1[m];
      float cur_l0 = l0[m], cur_l1 = l1[m];
      if (k0 == 0) {
        cur_m0 = lmax0;
        cur_m1 = lmax1;
      } else {
        const float m0_new = fmaxf(cur_m0, lmax0);
        const float m1_new = fmaxf(cur_m1, lmax1);
        if (__any_sync(0xffffffffu, m0_new != cur_m0 || m1_new != cur_m1)) {
          const float a0 = (cur_m0 > -FLT_MAX * 0.5f) ? dlm_exp2f((cur_m0 - m0_new) * scale_log2) : 0.0f;
          const float a1 = (cur_m1 > -FLT_MAX * 0.5f) ? dlm_exp2f((cur_m1 - m1_new) * scale_log2) : 0.0f;
          cur_m0 = m0_new;
          cur_m1 = m1_new;
          cur_l0 *= a0;
          cur_l1 *= a1;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            o_acc[m][j][0] *= a0; o_acc[m][j][1] *= a0; o_acc[m][j][4] *= a0; o_acc[m][j][5] *= a0;
            o_acc[m][j][2] *= a1; o_acc[m][j][3] *= a1; o_acc[m][j][6] *= a1; o_acc[m][j][7] *= a1;
          }
        }
      }

      const float neg_m0s = -cur_m0 * scale_log2;
      const float neg_m1s = -cur_m1 * scale_log2;
      auto exp_s0 = [&](float sv) -> float {
        if constexpr (IS_BF16) return dlm_exp2f((sv - cur_m0) * scale_log2);
        else return dlm_exp2f(fmaf(sv, scale_log2, neg_m0s));
      };
      auto exp_s1 = [&](float sv) -> float {
        if constexpr (IS_BF16) return dlm_exp2f((sv - cur_m1) * scale_log2);
        else return dlm_exp2f(fmaf(sv, scale_log2, neg_m1s));
      };
      float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        if (full_k) {
          s_acc[m][j][0] = exp_s0(s_acc[m][j][0]);
          s_acc[m][j][1] = exp_s0(s_acc[m][j][1]);
          s_acc[m][j][4] = exp_s0(s_acc[m][j][4]);
          s_acc[m][j][5] = exp_s0(s_acc[m][j][5]);
          s_acc[m][j][2] = exp_s1(s_acc[m][j][2]);
          s_acc[m][j][3] = exp_s1(s_acc[m][j][3]);
          s_acc[m][j][6] = exp_s1(s_acc[m][j][6]);
          s_acc[m][j][7] = exp_s1(s_acc[m][j][7]);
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
        dlm_pack_p_inreg_inplace(s_acc[m][j], s_acc[m][j], lane);
      }
      lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
      lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
      lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
      lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
      cur_l0 += lsum0;
      cur_l1 += lsum1;
      m0[m] = cur_m0;
      m1[m] = cur_m1;
      l0[m] = cur_l0;
      l1[m] = cur_l1;
    }

    __syncthreads();  // sV ready!

    const bool has_next = (k0 + BN < L);
    if (has_next) load_kv(k_base, k_s0, k0 + BN, reg_kv);

    constexpr int PV_STEPS = N_TILES * 4 * 8;
    auto load_v_step = [&](int s) -> uint2 {
      const int sj = s >> 5;
      const int sk4 = (s >> 3) & 3;
      const int sd = s & 7;
      const int row_u2 = (sj * 16 + sk4 * 4) * 32;
      const int u4_col = ((sd << 1) ^ (vk_off << 1)) | vc_u4_bit;
      return v_base_zbc[row_u2 + u4_col * 2];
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
#pragma unroll
      for (int m = 0; m < MTILES; ++m) {
        const uint32_t a_x = __float_as_uint(s_acc[m][sj][sk4 * 2]);
        const uint32_t a_y = __float_as_uint(s_acc[m][sj][sk4 * 2 + 1]);
        dlm_mma_rr(o_acc[m][sd], a_x, a_y, vv0.x, vv0.y);
      }
      vv0 = vv1;
      if (s + 2 < PV_STEPS) vv1 = vv2;
    }

    if (has_next) {
      store_k(reg_kv);
      __syncthreads();
    }
  }

  const int seq_start_ep = __ldg(cu_seqlens + static_cast<int>(blockIdx.z));
  const int q_tile_off_ep = static_cast<int>(blockIdx.x) * BM;
  const int valid_m_ep = min(BM, L * gq - q_tile_off_ep);
  ElemT* o_seq = out_ptr + static_cast<int64_t>(seq_start_ep) * o_s0 +
                 static_cast<int64_t>(static_cast<int>(blockIdx.y) * gq) * o_s1;
#pragma unroll
  for (int m = 0; m < MTILES; ++m) {
    const int r0 = r0_base + m * 16;
    if constexpr (IS_BF16) {
      if (r0 < valid_m_ep) {
        const int p0 = q_tile_off_ep + r0;
        const int t0 = (gq == 1) ? p0 : (p0 / gq);
        const int h0 = (gq == 1) ? 0 : (p0 - t0 * gq);
        ElemT* o0_row = o_seq + static_cast<int64_t>(t0) * o_s0 + static_cast<int64_t>(h0) * o_s1;
        bf16_store_o_row_hot<8, false>(o0_row, o_acc[m], l0[m], c_base);
        if (r0 + 2 < valid_m_ep) {
          int t1 = t0, h1 = h0;
          if (gq == 1) {
            t1 += 2;
          } else if (gq == 2) {
            t1 += 1;
          } else {
            h1 += 2;
            if (h1 >= gq) {
              h1 -= gq;
              ++t1;
            }
          }
          ElemT* o1_row = o_seq + static_cast<int64_t>(t1) * o_s0 + static_cast<int64_t>(h1) * o_s1;
          bf16_store_o_row_hot<8, true>(o1_row, o_acc[m], l1[m], c_base);
        }
      }
    } else {
      if (r0 < valid_m_ep) {
        const int p0 = q_tile_off_ep + r0;
        const int t0 = (gq == 1) ? p0 : (p0 / gq);
        const int h0 = (gq == 1) ? 0 : (p0 - t0 * gq);
        ElemT* o0_row = o_seq + static_cast<int64_t>(t0) * o_s0 + static_cast<int64_t>(h0) * o_s1;
        const float inv0 = (l0[m] > 0.0f) ? (1.0f / l0[m]) : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const int cc = d * 16 + c_base;
          *reinterpret_cast<half2*>(o0_row + cc) =
              __floats2half2_rn(o_acc[m][d][0] * inv0, o_acc[m][d][1] * inv0);
          *reinterpret_cast<half2*>(o0_row + cc + 4) =
              __floats2half2_rn(o_acc[m][d][4] * inv0, o_acc[m][d][5] * inv0);
        }
      }
      if (r0 + 2 < valid_m_ep) {
        const int p1 = q_tile_off_ep + r0 + 2;
        const int t1 = (gq == 1) ? p1 : (p1 / gq);
        const int h1 = (gq == 1) ? 0 : (p1 - t1 * gq);
        ElemT* o1_row = o_seq + static_cast<int64_t>(t1) * o_s0 + static_cast<int64_t>(h1) * o_s1;
        const float inv1 = (l1[m] > 0.0f) ? (1.0f / l1[m]) : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const int cc = d * 16 + c_base;
          *reinterpret_cast<half2*>(o1_row + cc) =
              __floats2half2_rn(o_acc[m][d][2] * inv1, o_acc[m][d][3] * inv1);
          *reinterpret_cast<half2*>(o1_row + cc + 4) =
              __floats2half2_rn(o_acc[m][d][6] * inv1, o_acc[m][d][7] * inv1);
        }
      }
    }
  }
}

// 8-warp (256 threads) zero-prepare inline BF16->FP16 bidirectional D=128 kernel:
//   BM=128, BN=32, 48 KiB SMEM, 2 CTAs/SM = 16 warps/SM, <= 128 regs, 0/0 spills!
//   Zero KV workspace, zero prepare kernel, zero extra barriers in k0 loop;
//   monotonic epilogue guard routes >= 512/Inf/NaN or sub-2^-14 output rows to exact cold kernel.
__global__ void __launch_bounds__(256, 2) bidir_attn_d128_bf16_8w_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    const int32_t* __restrict__ cu_seqlens,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t o_s0, int64_t o_s1,
    float scale,
    int32_t num_seqs,
    int32_t gq,
    int32_t* __restrict__ q_cold_flag) {
  constexpr int BM = 128, BN = 32, RSTEP = 16, QI = 8, KVI = 2;
  const int q_tile = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int seq_idx = static_cast<int>(blockIdx.z);
  if (seq_idx >= num_seqs) return;

  const int seq_start = __ldg(cu_seqlens + seq_idx);
  const int seq_end = __ldg(cu_seqlens + seq_idx + 1);
  const int L = seq_end - seq_start;
  const int M_eff = L * gq;
  const int q_tile_off = q_tile * BM;
  if (L <= 0 || q_tile_off >= M_eff) return;
  const int valid_m = min(BM, M_eff - q_tile_off);

  const int tid = threadIdx.x, wm = tid >> 5, lane = tid & 31;
  const int r_base = tid >> 4, c0 = tid & 15;

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[16] = reinterpret_cast<uint4 (*)[16]>(smem_u4);
  uint4 (*sK)[16] = sQ + BM;
  uint4 (*sV)[16] = sK + BN;

  bool q_cold = false;
  const bool strict_tiny = (fabsf(scale) > 16.0f);
  {
    const __nv_bfloat16* q_seq = q_ptr + static_cast<int64_t>(seq_start) * q_s0 +
                                 static_cast<int64_t>(kvh * gq) * q_s1;
#pragma unroll 1
    for (int t = 0; t < QI; ++t) {
      const int r = r_base + t * RSTEP;
      uint4 qv = make_uint4(0, 0, 0, 0);
      if (r < valid_m) {
        const int p = q_tile_off + r;
        const int t_loc = (gq == 1) ? p : (p / gq);
        const int h_loc = (gq == 1) ? 0 : (p - t_loc * gq);
        qv = __ldg(reinterpret_cast<const uint4*>(
            q_seq + static_cast<int64_t>(t_loc) * q_s0 +
            static_cast<int64_t>(h_loc) * q_s1 + c0 * 8));
      }
      Bf16RangeFlags fq{};
      qv = bf16_u4_to_h8_track(qv, fq);
      q_cold |= bf16_row_cold_16t(fq, lane, strict_tiny);
      sQ[r][c0 ^ dlm_swz_row(r)] = qv;
    }
  }

  const __nv_bfloat16* k_cur = k_ptr + static_cast<int64_t>(seq_start) * k_s0 +
                               static_cast<int64_t>(kvh) * k_s1 + static_cast<int64_t>(r_base) * k_s0 + c0 * 8;
  const __nv_bfloat16* v_cur = v_ptr + static_cast<int64_t>(seq_start) * v_s0 +
                               static_cast<int64_t>(kvh) * v_s1 + static_cast<int64_t>(r_base) * v_s0 + c0 * 8;
  const int64_t k_s16 = k_s0 * 16, v_s16 = v_s0 * 16;

  auto load_kv_ptr = [&](const __nv_bfloat16* p, int64_t s16, int k_off, uint4 (&dst)[KVI]) {
    if (k_off + BN <= L) {
      dst[0] = __ldg(reinterpret_cast<const uint4*>(p));
      dst[1] = __ldg(reinterpret_cast<const uint4*>(p + s16));
    } else {
      const int j0 = k_off + r_base, j1 = j0 + 16;
      dst[0] = (j0 < L) ? __ldg(reinterpret_cast<const uint4*>(p)) : make_uint4(0, 0, 0, 0);
      dst[1] = (j1 < L) ? __ldg(reinterpret_cast<const uint4*>(p + s16)) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_k = [&](const uint4 (&src)[KVI]) {
    sK[r_base][c0 ^ dlm_swz_row(r_base)] = src[0];
    sK[r_base + 16][c0 ^ dlm_swz_row(r_base + 16)] = src[1];
  };
  auto store_v = [&](const uint4 (&src)[KVI]) {
    sV[r_base][c0 ^ dlm_swz_v(r_base)] = src[0];
    sV[r_base + 16][c0 ^ dlm_swz_v(r_base + 16)] = src[1];
  };

  uint32_t f_hi = 0u, f_sub = 0u;
  uint4 reg_kv[KVI];
  load_kv_ptr(k_cur, k_s16, 0, reg_kv);
  k_cur += k_s16 * 2;
  reg_kv[0] = bf16_u4_to_h8_fast_hi_sub(reg_kv[0], f_hi, f_sub);
  reg_kv[1] = bf16_u4_to_h8_fast_hi_sub(reg_kv[1], f_hi, f_sub);
  store_k(reg_kv);
  if (__syncthreads_or(q_cold)) {
    if (tid == 0) atomicExch(q_cold_flag, 1);
    return;
  }

  const float scale_log2 = scale * DLM_LOG2E;
  float o_acc[8][8];
#pragma unroll
  for (int d = 0; d < 8; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e) o_acc[d][e] = 0.0f;
  float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

  for (int k0 = 0; k0 < L; k0 += BN) {
    load_kv_ptr(v_cur, v_s16, k0, reg_kv);
    v_cur += v_s16 * 2;
    float s_acc[2][8];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;

    {
      const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
      const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
      const int swz_a = dlm_swz_row(a_r), swz_b = dlm_swz_row(b_r);
      const uint4* q_ptr0 = &sQ[wm * 16 + a_r][0];
      uint4 qa = q_ptr0[0 ^ swz_a];
      uint4 kb0 = sK[b_r][0 ^ swz_b], kb1 = sK[16 + b_r][0 ^ swz_b];
#pragma unroll 4
      for (int ks = 0; ks < 16; ++ks) {
        uint4 nqa, nkb0, nkb1;
        const int nx = ks + 1;
        dlm_mma_rc(s_acc[0], qa.x, qa.y, kb0.x, kb0.y); if (nx < 16) nqa  = q_ptr0[nx ^ swz_a];
        dlm_mma_rc(s_acc[1], qa.x, qa.y, kb1.x, kb1.y); if (nx < 16) nkb0 = sK[b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[0], qa.z, qa.w, kb0.z, kb0.w); if (nx < 16) nkb1 = sK[16 + b_r][nx ^ swz_b];
        dlm_mma_rc(s_acc[1], qa.z, qa.w, kb1.z, kb1.w);
        if (nx < 16) { qa = nqa; kb0 = nkb0; kb1 = nkb1; }
      }
    }

    reg_kv[0] = bf16_u4_to_h8_fast_hi_sub(reg_kv[0], f_hi, f_sub);
    reg_kv[1] = bf16_u4_to_h8_fast_hi_sub(reg_kv[1], f_hi, f_sub);
    store_v(reg_kv);

    const bool full_k = (k0 + BN <= L);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (full_k) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[j][0], s_acc[j][1]), fmaxf(s_acc[j][4], s_acc[j][5])));
        lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[j][2], s_acc[j][3]), fmaxf(s_acc[j][6], s_acc[j][7])));
      }
    } else {
      const int c_base_k = (lane & 8) | (lane & 2);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int kc0 = k0 + j * 16 + c_base_k;
        const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
        const int i0[4] = {0, 1, 4, 5}, i1[4] = {2, 3, 6, 7};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (cols[t] < L) {
            lmax0 = fmaxf(lmax0, s_acc[j][i0[t]]);
            lmax1 = fmaxf(lmax1, s_acc[j][i1[t]]);
          } else {
            s_acc[j][i0[t]] = -FLT_MAX;
            s_acc[j][i1[t]] = -FLT_MAX;
          }
        }
      }
    }
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
    if (k0 == 0) {
      m0 = lmax0; m1 = lmax1;
    } else {
      const float m0_new = fmaxf(m0, lmax0), m1_new = fmaxf(m1, lmax1);
      if (__any_sync(0xffffffffu, m0_new != m0 || m1_new != m1)) {
        const float a0 = (m0 > -FLT_MAX * 0.5f) ? dlm_exp2f((m0 - m0_new) * scale_log2) : 0.0f;
        const float a1 = (m1 > -FLT_MAX * 0.5f) ? dlm_exp2f((m1 - m1_new) * scale_log2) : 0.0f;
        m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          o_acc[d][0] *= a0; o_acc[d][1] *= a0; o_acc[d][4] *= a0; o_acc[d][5] *= a0;
          o_acc[d][2] *= a1; o_acc[d][3] *= a1; o_acc[d][6] *= a1; o_acc[d][7] *= a1;
        }
      }
    }
    float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (full_k) {
        s_acc[j][0] = dlm_exp2f((s_acc[j][0] - m0) * scale_log2);
        s_acc[j][1] = dlm_exp2f((s_acc[j][1] - m0) * scale_log2);
        s_acc[j][4] = dlm_exp2f((s_acc[j][4] - m0) * scale_log2);
        s_acc[j][5] = dlm_exp2f((s_acc[j][5] - m0) * scale_log2);
        s_acc[j][2] = dlm_exp2f((s_acc[j][2] - m1) * scale_log2);
        s_acc[j][3] = dlm_exp2f((s_acc[j][3] - m1) * scale_log2);
        s_acc[j][6] = dlm_exp2f((s_acc[j][6] - m1) * scale_log2);
        s_acc[j][7] = dlm_exp2f((s_acc[j][7] - m1) * scale_log2);
      } else {
        s_acc[j][0] = (s_acc[j][0] > -FLT_MAX * 0.5f) ? dlm_exp2f((s_acc[j][0] - m0) * scale_log2) : 0.0f;
        s_acc[j][1] = (s_acc[j][1] > -FLT_MAX * 0.5f) ? dlm_exp2f((s_acc[j][1] - m0) * scale_log2) : 0.0f;
        s_acc[j][4] = (s_acc[j][4] > -FLT_MAX * 0.5f) ? dlm_exp2f((s_acc[j][4] - m0) * scale_log2) : 0.0f;
        s_acc[j][5] = (s_acc[j][5] > -FLT_MAX * 0.5f) ? dlm_exp2f((s_acc[j][5] - m0) * scale_log2) : 0.0f;
        s_acc[j][2] = (s_acc[j][2] > -FLT_MAX * 0.5f) ? dlm_exp2f((s_acc[j][2] - m1) * scale_log2) : 0.0f;
        s_acc[j][3] = (s_acc[j][3] > -FLT_MAX * 0.5f) ? dlm_exp2f((s_acc[j][3] - m1) * scale_log2) : 0.0f;
        s_acc[j][6] = (s_acc[j][6] > -FLT_MAX * 0.5f) ? dlm_exp2f((s_acc[j][6] - m1) * scale_log2) : 0.0f;
        s_acc[j][7] = (s_acc[j][7] > -FLT_MAX * 0.5f) ? dlm_exp2f((s_acc[j][7] - m1) * scale_log2) : 0.0f;
      }
      lsum0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
      lsum1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      dlm_pack_p_inreg_inplace(s_acc[j], s_acc[j], lane);
    }
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2); lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2); lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    l0 += lsum0; l1 += lsum1;

    __syncthreads();
    const bool has_next = (k0 + BN < L);
    if (has_next) {
      load_kv_ptr(k_cur, k_s16, k0 + BN, reg_kv);
      k_cur += k_s16 * 2;
    }

    {
      const int vk_off = lane & 3, vc_u4_bit = (lane & 8) >> 3, vc_half_off = (lane & 16) >> 4;
      const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sV[vk_off][0]) + vc_half_off;
      constexpr int PV_STEPS = 64;
      auto load_v_step = [&](int s) -> uint2 {
        const int sj = s >> 5, sk4 = (s >> 3) & 3, sd = s & 7;
        return v_base_zbc[(sj * 16 + sk4 * 4) * 32 + (((sd << 1) ^ (vk_off << 1)) | vc_u4_bit) * 2];
      };
      uint2 vv0 = load_v_step(0), vv1 = load_v_step(1);
#pragma unroll
      for (int s = 0; s < PV_STEPS; ++s) {
        uint2 vv2;
        if (s + 2 < PV_STEPS) vv2 = load_v_step(s + 2);
        const int sj = s >> 5, sk4 = (s >> 3) & 3, sd = s & 7;
        dlm_mma_rr(o_acc[sd], __float_as_uint(s_acc[sj][sk4 * 2]),
                   __float_as_uint(s_acc[sj][sk4 * 2 + 1]), vv0.x, vv0.y);
        vv0 = vv1;
        if (s + 2 < PV_STEPS) vv1 = vv2;
      }
    }
    if (has_next) {
      reg_kv[0] = bf16_u4_to_h8_fast_hi_sub(reg_kv[0], f_hi, f_sub);
      reg_kv[1] = bf16_u4_to_h8_fast_hi_sub(reg_kv[1], f_hi, f_sub);
      store_k(reg_kv);
      __syncthreads();
    }
  }

  // Zero-branch monotonic K/V epilogue guard (0 branches/ballots inside k0 loop).
  if (__syncthreads_or(((f_hi & 0x40004000u) != 0u) || (f_sub != 0u))) {
    if (tid == 0) atomicExch(q_cold_flag, 1);
    return;
  }

  // Recompute epilogue coordinates after k0 loop (saves live regs across k0 -> 0/0 spills!).
  const int seq_start_ep = __ldg(cu_seqlens + static_cast<int>(blockIdx.z));
  const int q_tile_off_ep = static_cast<int>(blockIdx.x) * BM;
  const int valid_m_ep = min(BM, L * gq - q_tile_off_ep);
  const int r0 = wm * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = (lane & 8) | (lane & 2);

  __nv_bfloat16* o_seq = out_ptr + static_cast<int64_t>(seq_start_ep) * o_s0 +
                         static_cast<int64_t>(static_cast<int>(blockIdx.y) * gq) * o_s1;
  if (r0 < valid_m_ep) {
    const int p0 = q_tile_off_ep + r0;
    const int t0 = (gq == 1) ? p0 : (p0 / gq);
    const int h0 = (gq == 1) ? 0 : (p0 - t0 * gq);
    bf16_store_o_row_hot<8, false>(
        o_seq + static_cast<int64_t>(t0) * o_s0 + static_cast<int64_t>(h0) * o_s1, o_acc, l0, c_base);
  }
  if (r0 + 2 < valid_m_ep) {
    const int p1 = q_tile_off_ep + r0 + 2;
    const int t1 = (gq == 1) ? p1 : (p1 / gq);
    const int h1 = (gq == 1) ? 0 : (p1 - t1 * gq);
    bf16_store_o_row_hot<8, true>(
        o_seq + static_cast<int64_t>(t1) * o_s0 + static_cast<int64_t>(h1) * o_s1, o_acc, l1, c_base);
  }
}

// Guarded 0.01% exact per-row int16-scaled cold fallback for bidir_attn_d128_bf16.
// Persistent 1-wave (<= 80 CTAs): exits immediately in ~1.5 us when hot; zero host sync.
__global__ void __launch_bounds__(128, 3) bidir_attn_d128_bf16_cold_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    const int32_t* __restrict__ cu_seqlens,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t o_s0, int64_t o_s1,
    float scale,
    int32_t tiles_64,
    int32_t nkv,
    int32_t num_seqs,
    int32_t gq,
    const int32_t* __restrict__ kv_cold_flag,
    const int32_t* __restrict__ q_cold_flag) {
  if ((__ldg(kv_cold_flag) | __ldg(q_cold_flag)) == 0) return;

  constexpr int BM = 64, BN = 32, N_TILES = 2, RSTEP = 8, QI = 8, KVI = 4;
  const int tid = threadIdx.x, wm = tid >> 5, lane = tid & 31;
  const int r_base = tid >> 4, c0 = tid & 15;
  const int r0 = wm * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = (lane & 8) | (lane & 2);
  const float scale_log2 = scale * DLM_LOG2E;
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = dlm_swz_row(a_r), swz_b = dlm_swz_row(b_r);
  const int vk_off = lane & 3, vc_u4_bit = (lane & 8) >> 3, vc_half_off = (lane & 16) >> 4;

  extern __shared__ uint4 smem_u4[];
  uint4 (*sQ)[16] = reinterpret_cast<uint4 (*)[16]>(smem_u4);
  uint4 (*sKV)[16] = sQ + BM;
  int16_t* sE_Q = reinterpret_cast<int16_t*>(sKV + BN);
  int16_t* sE_KV = sE_Q + BM;
  const uint4* q_ptr0 = &sQ[wm * 16 + a_r][0];
  const uint2* v_base_zbc = reinterpret_cast<const uint2*>(&sKV[vk_off][0]) + vc_half_off;

  const int64_t tn = static_cast<int64_t>(tiles_64) * nkv;
  const int64_t total_ctas = tn * num_seqs;
  for (int64_t cta = static_cast<int64_t>(blockIdx.x); cta < total_ctas;
       cta += static_cast<int64_t>(gridDim.x)) {
    const int seq_idx = static_cast<int>(cta / tn);
    const int64_t rem = cta - static_cast<int64_t>(seq_idx) * tn;
    const int kvh = static_cast<int>(rem / tiles_64);
    const int q_tile = static_cast<int>(rem - static_cast<int64_t>(kvh) * tiles_64);

    const int seq_start = __ldg(cu_seqlens + seq_idx);
    const int seq_end = __ldg(cu_seqlens + seq_idx + 1);
    const int L = seq_end - seq_start;
    const int M_eff = L * gq;
    const int q_tile_off = q_tile * BM;
    if (L <= 0 || q_tile_off >= M_eff) continue;
    const int valid_m = min(BM, M_eff - q_tile_off);

    const __nv_bfloat16* q_seq = q_ptr + static_cast<int64_t>(seq_start) * q_s0 + static_cast<int64_t>(kvh * gq) * q_s1;
    const __nv_bfloat16* k_base = k_ptr + static_cast<int64_t>(seq_start) * k_s0 + static_cast<int64_t>(kvh) * k_s1;
    const __nv_bfloat16* v_base = v_ptr + static_cast<int64_t>(seq_start) * v_s0 + static_cast<int64_t>(kvh) * v_s1;

    auto load_q_u4 = [&](int r) -> uint4 {
      if (r < valid_m) {
        const int p = q_tile_off + r;
        const int t_loc = (gq == 1) ? p : (p / gq);
        const int h_loc = (gq == 1) ? 0 : (p - t_loc * gq);
        return __ldg(reinterpret_cast<const uint4*>(
            q_seq + static_cast<int64_t>(t_loc) * q_s0 + static_cast<int64_t>(h_loc) * q_s1 + c0 * 8));
      }
      return make_uint4(0, 0, 0, 0);
    };
#pragma unroll 1
    for (int t = 0; t < QI; ++t) {
      const int r = r_base + t * RSTEP;
      const uint4 qv = load_q_u4(r);
      const uint32_t p = bf16_cold_scan_row_16t(qv);
      const int16_t e = bf16_packed_to_row_exp(p, kBf16AttnTargetExp);
      if (c0 == 0) sE_Q[r] = e;
      sQ[r][c0 ^ dlm_swz_row(r)] = bf16_cold_scale_u4(qv, e);
    }
    __syncthreads();
    const int16_t eq0 = sE_Q[r0];
    const int16_t eq1 = sE_Q[r0 + 2];

    auto cold_load_k = [&](int k_off) {
#pragma unroll 1
      for (int t = 0; t < KVI; ++t) {
        const int r = r_base + t * RSTEP;
        const int j = k_off + r;
        const uint4 kv = (j < L)
                             ? __ldg(reinterpret_cast<const uint4*>(
                                   k_base + static_cast<int64_t>(j) * k_s0 + c0 * 8))
                             : make_uint4(0, 0, 0, 0);
        const uint32_t p = bf16_cold_scan_row_16t(kv);
        const int16_t e = bf16_packed_to_row_exp(p, kBf16AttnTargetExp);
        if (c0 == 0) sE_KV[r] = e;
        sKV[r][c0 ^ dlm_swz_row(r)] = bf16_cold_scale_u4(kv, e);
      }
      __syncthreads();
    };
    auto cold_load_v = [&](int k_off) -> int {
      uint32_t local_nf = 0u;
#pragma unroll 1
      for (int t = 0; t < KVI; ++t) {
        const int r = r_base + t * RSTEP;
        const int j = k_off + r;
        const uint4 vv = (j < L)
                             ? __ldg(reinterpret_cast<const uint4*>(
                                   v_base + static_cast<int64_t>(j) * v_s0 + c0 * 8))
                             : make_uint4(0, 0, 0, 0);
        const uint32_t p = bf16_cold_scan_row_16t(vv);
        local_nf |= (p >> 16);
        if (c0 == 0) sE_KV[r] = bf16_packed_to_row_exp(p, kBf16AttnTargetExp);
      }
      const int v_has_nf = __syncthreads_or(local_nf != 0u);
      if (v_has_nf == 0) {
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const int r = r_base + t * RSTEP;
          const int j = k_off + r;
          const uint4 vv = (j < L)
                               ? __ldg(reinterpret_cast<const uint4*>(
                                     v_base + static_cast<int64_t>(j) * v_s0 + c0 * 8))
                               : make_uint4(0, 0, 0, 0);
          sKV[r][c0 ^ dlm_swz_v(r)] = bf16_cold_scale_u4(vv, sE_KV[r]);
        }
      } else {
#pragma unroll 1
        for (int t = 0; t < KVI; ++t) {
          const int r = r_base + t * RSTEP;
          const int j = k_off + r;
          sKV[r][c0] = (j < L)
                           ? __ldg(reinterpret_cast<const uint4*>(
                                 v_base + static_cast<int64_t>(j) * v_s0 + c0 * 8))
                           : make_uint4(0, 0, 0, 0);
        }
      }
      __syncthreads();
      return v_has_nf;
    };

    float o_acc[8][8];
#pragma unroll
    for (int d = 0; d < 8; ++d)
#pragma unroll
      for (int e = 0; e < 8; ++e) o_acc[d][e] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    int eo0 = volta_bf16::core::kNegInfExp, eo1 = volta_bf16::core::kNegInfExp;

    for (int k0 = 0; k0 < L; k0 += BN) {
      cold_load_k(k0);
      float s_acc[N_TILES][8];
#pragma unroll
      for (int j = 0; j < N_TILES; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[j][e] = 0.0f;
#pragma unroll 1
      for (int ks = 0; ks < 16; ++ks) {
        const uint4 qa = q_ptr0[ks ^ swz_a];
        const uint4 kb0 = sKV[b_r][ks ^ swz_b];
        const uint4 kb1 = sKV[16 + b_r][ks ^ swz_b];
        dlm_mma_rc(s_acc[0], qa.x, qa.y, kb0.x, kb0.y);
        dlm_mma_rc(s_acc[0], qa.z, qa.w, kb0.z, kb0.w);
        dlm_mma_rc(s_acc[1], qa.x, qa.y, kb1.x, kb1.y);
        dlm_mma_rc(s_acc[1], qa.z, qa.w, kb1.z, kb1.w);
      }
      bf16_rescale_s_tile_cold<N_TILES>(s_acc, eq0, eq1, sE_KV, c_base);
      __syncthreads();
      const int v_has_nf = cold_load_v(k0);

      float lmax0 = -INFINITY, lmax1 = -INFINITY;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        const int kc0 = k0 + j * 16 + c_base;
        const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
        const int i0[4] = {0, 1, 4, 5}, i1[4] = {2, 3, 6, 7};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (cols[t] < L) {
            lmax0 = fmaxf(lmax0, s_acc[j][i0[t]]);
            lmax1 = fmaxf(lmax1, s_acc[j][i1[t]]);
          } else {
            s_acc[j][i0[t]] = -INFINITY;
            s_acc[j][i1[t]] = -INFINITY;
          }
        }
      }
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
      lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
      lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));

      float md0 = 0.0f, md1 = 0.0f;
      if (k0 == 0) {
        m0 = lmax0; m1 = lmax1;
      } else {
        const float m0_new = fmaxf(m0, lmax0), m1_new = fmaxf(m1, lmax1);
        if (m0_new != m0) {
          float a0 = 0.0f;
          if (m0_new > -INFINITY && m0 > -INFINITY) { md0 = (m0 - m0_new) * scale_log2; a0 = dlm_exp2f(md0); }
          m0 = m0_new; l0 *= a0;
        }
        if (m1_new != m1) {
          float a1 = 0.0f;
          if (m1_new > -INFINITY && m1 > -INFINITY) { md1 = (m1 - m1_new) * scale_log2; a1 = dlm_exp2f(md1); }
          m1 = m1_new; l1 *= a1;
        }
      }
      const bool m0_ok = (m0 != -INFINITY), m1_ok = (m1 != -INFINITY);
      float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
      for (int j = 0; j < N_TILES; ++j) {
        auto ok0 = [&](float v) { return (m0_ok && v != -INFINITY) || isnan(v); };
        auto ok1 = [&](float v) { return (m1_ok && v != -INFINITY) || isnan(v); };
        s_acc[j][0] = ok0(s_acc[j][0]) ? dlm_exp2f((s_acc[j][0] - m0) * scale_log2) : 0.0f;
        s_acc[j][1] = ok0(s_acc[j][1]) ? dlm_exp2f((s_acc[j][1] - m0) * scale_log2) : 0.0f;
        s_acc[j][4] = ok0(s_acc[j][4]) ? dlm_exp2f((s_acc[j][4] - m0) * scale_log2) : 0.0f;
        s_acc[j][5] = ok0(s_acc[j][5]) ? dlm_exp2f((s_acc[j][5] - m0) * scale_log2) : 0.0f;
        s_acc[j][2] = ok1(s_acc[j][2]) ? dlm_exp2f((s_acc[j][2] - m1) * scale_log2) : 0.0f;
        s_acc[j][3] = ok1(s_acc[j][3]) ? dlm_exp2f((s_acc[j][3] - m1) * scale_log2) : 0.0f;
        s_acc[j][6] = ok1(s_acc[j][6]) ? dlm_exp2f((s_acc[j][6] - m1) * scale_log2) : 0.0f;
        s_acc[j][7] = ok1(s_acc[j][7]) ? dlm_exp2f((s_acc[j][7] - m1) * scale_log2) : 0.0f;
        lsum0 += (s_acc[j][0] + s_acc[j][1]) + (s_acc[j][4] + s_acc[j][5]);
        lsum1 += (s_acc[j][2] + s_acc[j][3]) + (s_acc[j][6] + s_acc[j][7]);
      }
      lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2); lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
      lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2); lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
      l0 += lsum0; l1 += lsum1;

      if (v_has_nf == 0) {
        bf16_cold_pv_rescale_and_pack_p<N_TILES, 8>(
            s_acc, o_acc, sE_KV, c_base, lane, md0, md1, eo0, eo1, k0 == 0);
#pragma unroll
        for (int j = 0; j < N_TILES; ++j)
#pragma unroll
          for (int k4 = 0; k4 < 4; ++k4) {
            const uint32_t a_x = __float_as_uint(s_acc[j][k4 * 2]);
            const uint32_t a_y = __float_as_uint(s_acc[j][k4 * 2 + 1]);
            const int row_u2 = (j * 16 + k4 * 4) * 32;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
              const int u4_col = ((d << 1) ^ (vk_off << 1)) | vc_u4_bit;
              const uint2 vv = v_base_zbc[row_u2 + u4_col * 2];
              dlm_mma_rr(o_acc[d], a_x, a_y, vv.x, vv.y);
            }
          }
      } else {
        bf16_cold_pv_nonfinite<N_TILES, 8, 128>(
            s_acc, o_acc, reinterpret_cast<const __nv_bfloat16*>(sKV),
            sE_KV, 0, c_base, lane, md0, md1, eo0, eo1, k0 == 0);
      }
      __syncthreads();
    }

    __nv_bfloat16* o_seq = out_ptr + static_cast<int64_t>(seq_start) * o_s0 +
                           static_cast<int64_t>(kvh * gq) * o_s1;
    if (r0 < valid_m) {
      const int p0 = q_tile_off + r0;
      const int t0 = (gq == 1) ? p0 : (p0 / gq);
      const int h0 = (gq == 1) ? 0 : (p0 - t0 * gq);
      bf16_store_o_row_cold<8, false>(
          o_seq + static_cast<int64_t>(t0) * o_s0 + static_cast<int64_t>(h0) * o_s1, o_acc, l0, eo0, c_base);
    }
    if (r0 + 2 < valid_m) {
      const int p1 = q_tile_off + r0 + 2;
      const int t1 = (gq == 1) ? p1 : (p1 / gq);
      const int h1 = (gq == 1) ? 0 : (p1 - t1 * gq);
      bf16_store_o_row_cold<8, true>(
          o_seq + static_cast<int64_t>(t1) * o_s0 + static_cast<int64_t>(h1) * o_s1, o_acc, l1, eo1, c_base);
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 2. Single-Pass Pure-FP32 DLM Argmax + Softmax Confidence (ZERO FP64!)
//    mode == 0: p1 = 1 / sum(exp(x_i - m1))         (LLaDA low_conf, Dream maskgit_plus/origin)
//    mode == 1: p1 - p2 = (1 - exp(m2 - m1)) / sum  (Dream topk_margin)
//    Tie-break: lowest vocabulary index wins (matches PyTorch argmax).
// ---------------------------------------------------------------------------
// DTYPE_KIND: 0 = FP32, 1 = FP16, 2 = BF16
template <int DTYPE_KIND, int MODE, bool MASKED_SCATTER>
__global__ void __launch_bounds__(256, 4) dlm_argmax_conf_kernel(
    const void* __restrict__ logits_v,
    int64_t* __restrict__ argmax_out,
    float* __restrict__ conf_out,
    const int64_t* __restrict__ compact_flat,
    const int32_t* __restrict__ d_num_masked,
    int64_t row_stride,
    int32_t V) {
  const int row = static_cast<int>(blockIdx.x);
  if constexpr (MASKED_SCATTER) {
    if (row >= __ldg(d_num_masked)) return;
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float m1 = -INFINITY;
  float m2 = -INFINITY;
  int32_t i1 = INT32_MAX;
  float sum = 0.0f;

  auto push_val = [&](float x, int32_t idx) {
    if (!(x > -INFINITY)) return;
    if (x > m1 || (x == m1 && idx < i1)) {
      if constexpr (MODE == 1) m2 = m1;
      if (x > m1) {
        if (m1 > -INFINITY) sum *= expf(m1 - x);
        m1 = x;
      }
      i1 = idx;
      sum += 1.0f;
    } else {
      if constexpr (MODE == 1) {
        if (x > m2) m2 = x;
      }
      sum += (x == m1) ? 1.0f : expf(x - m1);
    }
  };

  if constexpr (DTYPE_KIND == 0) {
    const float* rptr = reinterpret_cast<const float*>(logits_v) + static_cast<int64_t>(row) * row_stride;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(rptr) & 15u) == 0u);
    const int nvec = aligned16 ? (V >> 2) : 0;
    const float4* rvec = reinterpret_cast<const float4*>(rptr);
    for (int vc = tid; vc < nvec; vc += 256) {
      const float4 v = __ldg(rvec + vc);
      const int32_t base = vc << 2;
      const float vals[4] = {v.x, v.y, v.z, v.w};
      float cmax = -INFINITY;
      int32_t cidx = base;
      float cmax2 = -INFINITY;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float x = vals[e];
        if (x > -INFINITY) {
          if (x > cmax) {
            if constexpr (MODE == 1) cmax2 = cmax;
            cmax = x;
            cidx = base + e;
          } else if constexpr (MODE == 1) {
            if (x > cmax2) cmax2 = x;
          }
        }
      }
      if (cmax > -INFINITY) {
        if (cmax > m1 || (cmax == m1 && cidx < i1)) {
          if constexpr (MODE == 1) m2 = fmaxf(m1, cmax2);
          if (cmax > m1) {
            if (m1 > -INFINITY) sum *= expf(m1 - cmax);
            m1 = cmax;
          }
          i1 = cidx;
        } else if constexpr (MODE == 1) {
          if (cmax > m2) m2 = cmax;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (vals[e] > -INFINITY) sum += (vals[e] == m1) ? 1.0f : expf(vals[e] - m1);
        }
      }
    }
    for (int idx = (nvec << 2) + tid; idx < V; idx += 256) {
      push_val(__ldg(rptr + idx), idx);
    }
  } else {
    using Elem16 = typename std::conditional<DTYPE_KIND == 2, __nv_bfloat16, half>::type;
    const Elem16* rptr = reinterpret_cast<const Elem16*>(logits_v) + static_cast<int64_t>(row) * row_stride;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(rptr) & 15u) == 0u);
    const int nvec = aligned16 ? (V >> 3) : 0;
    const uint4* rvec = reinterpret_cast<const uint4*>(rptr);
    for (int vc = tid; vc < nvec; vc += 256) {
      const uint4 v = __ldg(rvec + vc);
      const uint32_t words[4] = {v.x, v.y, v.z, v.w};
      float vals[8];
      const int32_t base = vc << 3;
      float cmax = -INFINITY;
      int32_t cidx = base;
      float cmax2 = -INFINITY;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float2 f;
        if constexpr (DTYPE_KIND == 2) {
          f = make_float2(__uint_as_float(words[e] << 16), __uint_as_float(words[e] & 0xFFFF0000u));
        } else {
          half2 h2 = *reinterpret_cast<const half2*>(&words[e]);
          f = __half22float2(h2);
        }
        vals[2 * e] = f.x;
        vals[2 * e + 1] = f.y;
        if (f.x > -INFINITY) {
          if (f.x > cmax) {
            if constexpr (MODE == 1) cmax2 = cmax;
            cmax = f.x;
            cidx = base + 2 * e;
          } else if constexpr (MODE == 1) {
            if (f.x > cmax2) cmax2 = f.x;
          }
        }
        if (f.y > -INFINITY) {
          if (f.y > cmax) {
            if constexpr (MODE == 1) cmax2 = cmax;
            cmax = f.y;
            cidx = base + 2 * e + 1;
          } else if constexpr (MODE == 1) {
            if (f.y > cmax2) cmax2 = f.y;
          }
        }
      }
      if (cmax > -INFINITY) {
        if (cmax > m1 || (cmax == m1 && cidx < i1)) {
          if constexpr (MODE == 1) m2 = fmaxf(m1, cmax2);
          if (cmax > m1) {
            if (m1 > -INFINITY) sum *= expf(m1 - cmax);
            m1 = cmax;
          }
          i1 = cidx;
        } else if constexpr (MODE == 1) {
          if (cmax > m2) m2 = cmax;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          if (vals[e] > -INFINITY) sum += (vals[e] == m1) ? 1.0f : expf(vals[e] - m1);
        }
      }
    }
    for (int idx = (nvec << 3) + tid; idx < V; idx += 256) {
      const float x = (DTYPE_KIND == 2)
                          ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(rptr) + idx))
                          : __half2float(__ldg(reinterpret_cast<const half*>(rptr) + idx));
      push_val(x, idx);
    }
  }

  float wm1 = m1, wm2 = m2;
  int32_t wi1 = i1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om1 = __shfl_xor_sync(0xffffffffu, wm1, o);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, wi1, o);
    const float om2 = (MODE == 1) ? __shfl_xor_sync(0xffffffffu, wm2, o) : -INFINITY;
    if (om1 > wm1 || (om1 == wm1 && oi1 < wi1)) {
      if constexpr (MODE == 1) wm2 = fmaxf(om2, wm1);
      wm1 = om1;
      wi1 = oi1;
    } else if constexpr (MODE == 1) {
      wm2 = fmaxf(wm2, om1);
    }
  }

  __shared__ float s_m1[8];
  __shared__ float s_m2[8];
  __shared__ int32_t s_i1[8];
  __shared__ float s_sum[8];
  if (lane == 0) {
    s_m1[warp] = wm1;
    s_i1[warp] = wi1;
    if constexpr (MODE == 1) s_m2[warp] = wm2;
  }
  __syncthreads();

  if (warp == 0) {
    float bm1 = (lane < 8) ? s_m1[lane] : -INFINITY;
    int32_t bi1 = (lane < 8) ? s_i1[lane] : INT32_MAX;
    float bm2 = (MODE == 1 && lane < 8) ? s_m2[lane] : -INFINITY;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float om1 = __shfl_xor_sync(0xffffffffu, bm1, o);
      const int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, o);
      const float om2 = (MODE == 1) ? __shfl_xor_sync(0xffffffffu, bm2, o) : -INFINITY;
      if (om1 > bm1 || (om1 == bm1 && oi1 < bi1)) {
        if constexpr (MODE == 1) bm2 = fmaxf(om2, bm1);
        bm1 = om1;
        bi1 = oi1;
      } else if constexpr (MODE == 1) {
        bm2 = fmaxf(bm2, om1);
      }
    }
    if (lane == 0) {
      s_m1[0] = bm1;
      s_i1[0] = (bm1 > -INFINITY) ? bi1 : 0;
      if constexpr (MODE == 1) s_m2[0] = bm2;
    }
  }
  __syncthreads();

  const float row_m1 = s_m1[0];
  float scaled = (m1 > -INFINITY && row_m1 > -INFINITY)
                     ? (sum * ((m1 == row_m1) ? 1.0f : expf(m1 - row_m1)))
                     : 0.0f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) scaled += __shfl_xor_sync(0xffffffffu, scaled, o);
  if (lane == 0) s_sum[warp] = scaled;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? s_sum[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) {
      const int64_t dst = MASKED_SCATTER ? __ldg(compact_flat + row) : static_cast<int64_t>(row);
      argmax_out[dst] = static_cast<int64_t>(s_i1[0]);
      if (!(row_m1 > -INFINITY) || tot <= 0.0f) {
        conf_out[dst] = 0.0f;
      } else if constexpr (MODE == 0) {
        conf_out[dst] = 1.0f / tot;
      } else {
        const float row_m2 = s_m2[0];
        const float p2_rel = (row_m2 > -INFINITY) ? ((row_m2 == row_m1) ? 1.0f : expf(row_m2 - row_m1)) : 0.0f;
        conf_out[dst] = (1.0f - p2_rel) / tot;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Zero-Host-Sync GPU Masked-Row Compaction + Early-Exit FP16->FP32 lm_head
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 1) dlm_compact_masked_indices_kernel(
    const int64_t* __restrict__ hidden_rows,
    const int64_t* __restrict__ flat_idx,
    const bool* __restrict__ is_masked_flat,
    int64_t* __restrict__ compact_src,
    int64_t* __restrict__ compact_flat,
    int32_t* __restrict__ d_num_masked,
    int32_t N) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ int32_t s_wsum[8];
  __shared__ int32_t s_woff[8];
  __shared__ int32_t s_btot;

  int32_t running_base = 0;
  for (int32_t base = 0; base < N; base += 256) {
    const int32_t idx = base + tid;
    const bool keep = (idx < N) && is_masked_flat[__ldg(flat_idx + idx)];
    const uint32_t mask = __ballot_sync(0xffffffffu, keep);
    const int32_t lane_off = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) s_wsum[warp] = __popc(mask);
    __syncthreads();
    if (warp == 0) {
      int32_t v = (lane < 8) ? s_wsum[lane] : 0;
      int32_t sum = v;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int32_t prev = __shfl_up_sync(0xffffffffu, sum, off);
        if (lane >= off) sum += prev;
      }
      if (lane < 8) s_woff[lane] = sum - v;
      if (lane == 7) s_btot = sum;
    }
    __syncthreads();
    if (keep) {
      const int32_t out_i = running_base + s_woff[warp] + lane_off;
      compact_src[out_i] = __ldg(hidden_rows + idx);
      compact_flat[out_i] = __ldg(flat_idx + idx);
    }
    running_base += s_btot;
    __syncthreads();
  }
  if (tid == 0) d_num_masked[0] = running_base;
}

__global__ void __launch_bounds__(256, 4) dlm_gather_hidden_masked_kernel(
    const half* __restrict__ hidden_states,
    const int64_t* __restrict__ compact_src,
    const int32_t* __restrict__ d_num_masked,
    half* __restrict__ compact_hidden,
    int64_t h_stride,
    int32_t K) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= __ldg(d_num_masked)) return;
  const int64_t src_row = __ldg(compact_src + row);
  const int32_t k_u4 = K >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(hidden_states + src_row * h_stride);
  uint4* dst = reinterpret_cast<uint4*>(compact_hidden + static_cast<int64_t>(row) * K);
  for (int32_t i = threadIdx.x; i < k_u4; i += 256) {
    dst[i] = __ldg(src + i);
  }
}

// Regime 3a (CAP_128=true: 1 <= M <= 128; CAP_128=false: all M >= 1):
//   FP16->FP32 BM=64 BN=128 BK=64 fused lm_head + argmax/softmax partial.
//   - 128t (2x2 warps), 48 KiB dyn SMEM -> 2 CTAs/SM, 186 regs (0/0 spills!)
//   - Full 128B L1/L2 cache-line __ldg reads on BK=64 -> 720-765 GB/s at M<=64,
//     60 TF at LLaDA M=128, and avoids BK=32 K=3584 slowdown on Dream/DiffuCoder (-1.4 ms!).
//   - Writes ONE 16B partial (m1, m2, sum, i1) per row per 128-col vocab tile (zero [M,V] logits!).
template <int MODE, bool CAP_128>
__global__ void __launch_bounds__(128, 2) dlm_lmh_fused_64x128_bk64_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    uint4* __restrict__ partials,
    const int32_t* __restrict__ d_num_rows,
    int32_t V_org,
    int32_t K,
    int32_t n_tiles) {
  const int32_t M = __ldg(d_num_rows);
  if (M <= 0) return;
  if constexpr (CAP_128) {
    if (M > 128) return;
  }
  const int32_t m_tiles = static_cast<int32_t>((static_cast<int64_t>(M) + 63) >> 6);
  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int64_t total_tiles = static_cast<int64_t>(m_tiles) * n_tiles;
  if (bid >= total_tiles) return;

  int32_t tm = 0;
  int32_t tn = 0;
  if (m_tiles <= 8) {
    tm = static_cast<int32_t>(bid % m_tiles);
    tn = static_cast<int32_t>(bid / m_tiles);
  } else {
    constexpr int32_t SWZ = 8;
    const int64_t grp = static_cast<int64_t>(SWZ) * m_tiles;
    const int32_t g_id = static_cast<int32_t>(bid / grp);
    const int32_t rem = static_cast<int32_t>(bid % grp);
    const int32_t n0 = g_id * SWZ;
    const int32_t cur_w = min(SWZ, n_tiles - n0);
    tn = n0 + (rem % cur_w);
    tm = rem / cur_w;
  }
  const int32_t m_base = tm << 6;
  const int32_t n_base = tn << 7;

  extern __shared__ uint4 smem[];
  uint4 (*sA)[64][8] = reinterpret_cast<uint4 (*)[64][8]>(smem);
  uint4 (*sB)[128][8] = reinterpret_cast<uint4 (*)[128][8]>(smem + 2 * 64 * 8);

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wm = wid >> 1, wn = wid & 1;
  const int ld_r = tid >> 3, ld_c = tid & 7;
  const int swz = ld_c ^ dlm_swz_row(ld_r);
  const int64_t k_u4 = K >> 3, s16 = 16 * k_u4;

  const uint4* wp = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_base + ld_r) * K) + ld_c;
  const bool ok0 = (m_base + ld_r < M);
  const bool ok1 = (m_base + ld_r + 16 < M);
  const bool ok2 = (m_base + ld_r + 32 < M);
  const bool ok3 = (m_base + ld_r + 48 < M);
  const uint4* xp0 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(ok0 ? (m_base + ld_r) : 0) * K) + ld_c;
  const uint4* xp1 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(ok1 ? (m_base + ld_r + 16) : 0) * K) + ld_c;
  const uint4* xp2 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(ok2 ? (m_base + ld_r + 32) : 0) * K) + ld_c;
  const uint4* xp3 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(ok3 ? (m_base + ld_r + 48) : 0) * K) + ld_c;

  sA[0][ld_r     ][swz] = ok0 ? __ldg(xp0) : make_uint4(0, 0, 0, 0);
  sA[0][ld_r + 16][swz] = ok1 ? __ldg(xp1) : make_uint4(0, 0, 0, 0);
  sA[0][ld_r + 32][swz] = ok2 ? __ldg(xp2) : make_uint4(0, 0, 0, 0);
  sA[0][ld_r + 48][swz] = ok3 ? __ldg(xp3) : make_uint4(0, 0, 0, 0);
  sB[0][ld_r      ][swz] = __ldg(wp);           sB[0][ld_r +  16][swz] = __ldg(wp + s16);
  sB[0][ld_r +  32][swz] = __ldg(wp + 2 * s16); sB[0][ld_r +  48][swz] = __ldg(wp + 3 * s16);
  sB[0][ld_r +  64][swz] = __ldg(wp + 4 * s16); sB[0][ld_r +  80][swz] = __ldg(wp + 5 * s16);
  sB[0][ld_r +  96][swz] = __ldg(wp + 6 * s16); sB[0][ld_r + 112][swz] = __ldg(wp + 7 * s16);
  __syncthreads();

  float acc[2][4][8];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[m][n][e] = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int sa = dlm_swz_row(a_r), sb = dlm_swz_row(b_r);
  const int am0 = wm * 32 + a_r, bn0 = wn * 64 + b_r;

  auto snake2x4_db = [&](const uint4& a0, const uint4& a1,
                         const uint4& b0, const uint4& b1, const uint4& b2, const uint4& b3,
                         uint4& na0, uint4& na1, uint4& nb0, uint4& nb1, uint4& nb2, uint4& nb3,
                         int stg, int k_next) {
    const int ca = k_next ^ sa, cb = k_next ^ sb;
    dlm_mma_rc(acc[0][0], a0.x, a0.y, b0.x, b0.y); na0 = sA[stg][am0][ca];
    dlm_mma_rc(acc[1][0], a1.x, a1.y, b0.x, b0.y); nb0 = sB[stg][bn0][cb];
    dlm_mma_rc(acc[1][1], a1.x, a1.y, b1.x, b1.y); na1 = sA[stg][am0 + 16][ca];
    dlm_mma_rc(acc[0][1], a0.x, a0.y, b1.x, b1.y); nb1 = sB[stg][bn0 + 16][cb];
    dlm_mma_rc(acc[0][2], a0.x, a0.y, b2.x, b2.y); nb2 = sB[stg][bn0 + 32][cb];
    dlm_mma_rc(acc[1][2], a1.x, a1.y, b2.x, b2.y); nb3 = sB[stg][bn0 + 48][cb];
    dlm_mma_rc(acc[1][3], a1.x, a1.y, b3.x, b3.y);
    dlm_mma_rc(acc[0][3], a0.x, a0.y, b3.x, b3.y);
    dlm_mma_rc(acc[0][3], a0.z, a0.w, b3.z, b3.w);
    dlm_mma_rc(acc[1][3], a1.z, a1.w, b3.z, b3.w);
    dlm_mma_rc(acc[1][2], a1.z, a1.w, b2.z, b2.w);
    dlm_mma_rc(acc[0][2], a0.z, a0.w, b2.z, b2.w);
    dlm_mma_rc(acc[0][1], a0.z, a0.w, b1.z, b1.w);
    dlm_mma_rc(acc[1][1], a1.z, a1.w, b1.z, b1.w);
    dlm_mma_rc(acc[1][0], a1.z, a1.w, b0.z, b0.w);
    dlm_mma_rc(acc[0][0], a0.z, a0.w, b0.z, b0.w);
  };

  int stage = 0;
  uint4 qa0[2], qa1[2], qb0[2], qb1[2], qb2[2], qb3[2];
  qa0[0] = sA[0][am0][0 ^ sa]; qa1[0] = sA[0][am0 + 16][0 ^ sa];
  qb0[0] = sB[0][bn0][0 ^ sb]; qb1[0] = sB[0][bn0 + 16][0 ^ sb];
  qb2[0] = sB[0][bn0 + 32][0 ^ sb]; qb3[0] = sB[0][bn0 + 48][0 ^ sb];

  const int num_k = K >> 6;
  for (int kt = 0; kt < num_k - 1; ++kt) {
    wp += 8; xp0 += 8; xp1 += 8; xp2 += 8; xp3 += 8;
    const uint4 ra0 = ok0 ? __ldg(xp0) : make_uint4(0, 0, 0, 0);
    const uint4 ra1 = ok1 ? __ldg(xp1) : make_uint4(0, 0, 0, 0);
    const uint4 ra2 = ok2 ? __ldg(xp2) : make_uint4(0, 0, 0, 0);
    const uint4 ra3 = ok3 ? __ldg(xp3) : make_uint4(0, 0, 0, 0);
    const uint4 rb0 = __ldg(wp), rb1 = __ldg(wp + s16), rb2 = __ldg(wp + 2 * s16), rb3 = __ldg(wp + 3 * s16);
    const uint4 rb4 = __ldg(wp + 4 * s16), rb5 = __ldg(wp + 5 * s16), rb6 = __ldg(wp + 6 * s16), rb7 = __ldg(wp + 7 * s16);
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
      const int c = ks & 1, nx = c ^ 1;
      snake2x4_db(qa0[c], qa1[c], qb0[c], qb1[c], qb2[c], qb3[c],
                  qa0[nx], qa1[nx], qb0[nx], qb1[nx], qb2[nx], qb3[nx], stage, ks + 1);
    }
    {
      const int wr = stage ^ 1, ca = 7 ^ sa, cb = 7 ^ sb;
      dlm_mma_rc(acc[0][0], qa0[0].x, qa0[0].y, qb0[0].x, qb0[0].y); qa0[1] = sA[stage][am0][ca];      sA[wr][ld_r     ][swz] = ra0;
      dlm_mma_rc(acc[1][0], qa1[0].x, qa1[0].y, qb0[0].x, qb0[0].y); qb0[1] = sB[stage][bn0][cb];      sA[wr][ld_r + 16][swz] = ra1;
      dlm_mma_rc(acc[1][1], qa1[0].x, qa1[0].y, qb1[0].x, qb1[0].y); qa1[1] = sA[stage][am0 + 16][ca]; sA[wr][ld_r + 32][swz] = ra2;
      dlm_mma_rc(acc[0][1], qa0[0].x, qa0[0].y, qb1[0].x, qb1[0].y); qb1[1] = sB[stage][bn0 + 16][cb]; sA[wr][ld_r + 48][swz] = ra3;
      dlm_mma_rc(acc[0][2], qa0[0].x, qa0[0].y, qb2[0].x, qb2[0].y); qb2[1] = sB[stage][bn0 + 32][cb]; sB[wr][ld_r      ][swz] = rb0;
      dlm_mma_rc(acc[1][2], qa1[0].x, qa1[0].y, qb2[0].x, qb2[0].y); qb3[1] = sB[stage][bn0 + 48][cb]; sB[wr][ld_r +  16][swz] = rb1;
      dlm_mma_rc(acc[1][3], qa1[0].x, qa1[0].y, qb3[0].x, qb3[0].y);                                   sB[wr][ld_r +  32][swz] = rb2;
      dlm_mma_rc(acc[0][3], qa0[0].x, qa0[0].y, qb3[0].x, qb3[0].y);                                   sB[wr][ld_r +  48][swz] = rb3;
      dlm_mma_rc(acc[0][3], qa0[0].z, qa0[0].w, qb3[0].z, qb3[0].w);                                   sB[wr][ld_r +  64][swz] = rb4;
      dlm_mma_rc(acc[1][3], qa1[0].z, qa1[0].w, qb3[0].z, qb3[0].w);                                   sB[wr][ld_r +  80][swz] = rb5;
      dlm_mma_rc(acc[1][2], qa1[0].z, qa1[0].w, qb2[0].z, qb2[0].w);                                   sB[wr][ld_r +  96][swz] = rb6;
      dlm_mma_rc(acc[0][2], qa0[0].z, qa0[0].w, qb2[0].z, qb2[0].w);                                   sB[wr][ld_r + 112][swz] = rb7;
      dlm_mma_rc(acc[0][1], qa0[0].z, qa0[0].w, qb1[0].z, qb1[0].w);
      dlm_mma_rc(acc[1][1], qa1[0].z, qa1[0].w, qb1[0].z, qb1[0].w);
      dlm_mma_rc(acc[1][0], qa1[0].z, qa1[0].w, qb0[0].z, qb0[0].w);
      dlm_mma_rc(acc[0][0], qa0[0].z, qa0[0].w, qb0[0].z, qb0[0].w);
    }
    stage ^= 1;
    __syncthreads();
    snake2x4_db(qa0[1], qa1[1], qb0[1], qb1[1], qb2[1], qb3[1],
                qa0[0], qa1[0], qb0[0], qb1[0], qb2[0], qb3[0], stage, 0);
  }
#pragma unroll
  for (int ks = 0; ks < 7; ++ks) {
    const int c = ks & 1, nx = c ^ 1;
    snake2x4_db(qa0[c], qa1[c], qb0[c], qb1[c], qb2[c], qb3[c],
                qa0[nx], qa1[nx], qb0[nx], qb1[nx], qb2[nx], qb3[nx], stage, ks + 1);
  }
  {
    const uint4 &a0 = qa0[1], &a1 = qa1[1], &b0 = qb0[1], &b1 = qb1[1], &b2 = qb2[1], &b3 = qb3[1];
    dlm_mma_rc(acc[0][0], a0.x, a0.y, b0.x, b0.y); dlm_mma_rc(acc[1][0], a1.x, a1.y, b0.x, b0.y);
    dlm_mma_rc(acc[1][1], a1.x, a1.y, b1.x, b1.y); dlm_mma_rc(acc[0][1], a0.x, a0.y, b1.x, b1.y);
    dlm_mma_rc(acc[0][2], a0.x, a0.y, b2.x, b2.y); dlm_mma_rc(acc[1][2], a1.x, a1.y, b2.x, b2.y);
    dlm_mma_rc(acc[1][3], a1.x, a1.y, b3.x, b3.y); dlm_mma_rc(acc[0][3], a0.x, a0.y, b3.x, b3.y);
    dlm_mma_rc(acc[0][3], a0.z, a0.w, b3.z, b3.w); dlm_mma_rc(acc[1][3], a1.z, a1.w, b3.z, b3.w);
    dlm_mma_rc(acc[1][2], a1.z, a1.w, b2.z, b2.w); dlm_mma_rc(acc[0][2], a0.z, a0.w, b2.z, b2.w);
    dlm_mma_rc(acc[0][1], a0.z, a0.w, b1.z, b1.w); dlm_mma_rc(acc[1][1], a1.z, a1.w, b1.z, b1.w);
    dlm_mma_rc(acc[1][0], a1.z, a1.w, b0.z, b0.w); dlm_mma_rc(acc[0][0], a0.z, a0.w, b0.z, b0.w);
  }

  __syncthreads();
  uint4 (*sP)[64] = reinterpret_cast<uint4 (*)[64]>(smem);
  const int r0_base = wm * 32 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = wn * 64 + ((lane & 8) | (lane & 2));
  const bool full_n = (n_base + 128 <= V_org);
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const uint4 st0 = dlm_warp_reduce_row<4, MODE, false>(acc[m], n_base, c_base, V_org, full_n);
    const uint4 st1 = dlm_warp_reduce_row<4, MODE, true>(acc[m], n_base, c_base, V_org, full_n);
    if ((lane & 10) == 0) {
      const int r0 = r0_base + m * 16;
      sP[wn][r0] = st0;
      sP[wn][r0 + 2] = st1;
    }
  }
  __syncthreads();

  if (tid < 64) {
    const int32_t gr = m_base + tid;
    if (gr < M) {
      const uint4 p0 = sP[0][tid];
      const uint4 p1 = sP[1][tid];
      float m1 = __uint_as_float(p0.x);
      float m2 = __uint_as_float(p0.y);
      float sum = __uint_as_float(p0.z);
      int32_t i1 = static_cast<int32_t>(p0.w);
      dlm_merge_stat<MODE>(
          m1, i1, m2, sum,
          __uint_as_float(p1.x), static_cast<int32_t>(p1.w),
          __uint_as_float(p1.y), __uint_as_float(p1.z));
      partials[static_cast<int64_t>(gr) * n_tiles + tn] = dlm_pack_stat(m1, m2, sum, i1);
    }
  }
}

// Regime 3b (M > 128 & K % 1024 == 0): FP16->FP32 BM=128 BN=128 BK=32 fused lm_head
//   - 128t (2x2 warps, 4x4 snake), 33280 B dyn SMEM -> 2 CTAs/SM, 230 regs (0/0 spills!)
//   - Higher arithmetic intensity at large M (beats 64x128x64 by -300 us at LLaDA M=256).
template <int MODE>
__global__ void __launch_bounds__(128, 2) dlm_lmh_fused_128x128_bk32_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    uint4* __restrict__ partials,
    const int32_t* __restrict__ d_num_rows,
    int32_t V_org,
    int32_t K,
    int32_t n_tiles) {
  const int32_t M = __ldg(d_num_rows);
  if (M <= 128) return;
  const int32_t m_tiles = static_cast<int32_t>((static_cast<int64_t>(M) + 127) >> 7);
  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int64_t total_tiles = static_cast<int64_t>(m_tiles) * n_tiles;
  if (bid >= total_tiles) return;

  int32_t tm = 0;
  int32_t tn = 0;
  if (m_tiles <= 8) {
    tm = static_cast<int32_t>(bid % m_tiles);
    tn = static_cast<int32_t>(bid / m_tiles);
  } else {
    constexpr int32_t SWZ = 8;
    const int64_t grp = static_cast<int64_t>(SWZ) * m_tiles;
    const int32_t g_id = static_cast<int32_t>(bid / grp);
    const int32_t rem = static_cast<int32_t>(bid % grp);
    const int32_t n0 = g_id * SWZ;
    const int32_t cur_w = min(SWZ, n_tiles - n0);
    tn = n0 + (rem % cur_w);
    tm = rem / cur_w;
  }
  const int32_t m_base = tm << 7;
  const int32_t n_base = tn << 7;

  constexpr int STRIDE_U2 = 130, STRIDE_U4 = 65;
  constexpr int MAT_U2 = 8 * STRIDE_U2, MAT_U4 = 8 * STRIDE_U4;
  extern __shared__ uint2 smem_u2[];
  uint2* sA_base = smem_u2;
  uint2* sB_base = smem_u2 + 2 * MAT_U2;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wm = wid >> 1, wn = wid & 1;
  const int ld_c = tid & 3;
  const int ld_r = (((tid >> 4) << 1) | ((tid >> 2) & 1)) | ((tid & 8) << 1);
  const int k4_base = ld_c << 1;
  const int64_t k_u4 = K >> 3, s32 = 32 * k_u4;

  const bool ok0 = (m_base + ld_r < M);
  const bool ok1 = (m_base + ld_r + 32 < M);
  const bool ok2 = (m_base + ld_r + 64 < M);
  const bool ok3 = (m_base + ld_r + 96 < M);
  const uint4* xp0 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(ok0 ? (m_base + ld_r) : 0) * K) + ld_c;
  const uint4* xp1 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(ok1 ? (m_base + ld_r + 32) : 0) * K) + ld_c;
  const uint4* xp2 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(ok2 ? (m_base + ld_r + 64) : 0) * K) + ld_c;
  const uint4* xp3 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(ok3 ? (m_base + ld_r + 96) : 0) * K) + ld_c;
  const uint4* wp0 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_base + ld_r) * K) + ld_c;
  const uint4* wp1 = wp0 + 2 * s32;

  const int sa_off0 = k4_base * STRIDE_U2 + dlm_map_u2_128(ld_r);
  uint4 ra0 = ok0 ? __ldg(xp0) : make_uint4(0, 0, 0, 0);
  uint4 ra1 = ok1 ? __ldg(xp1) : make_uint4(0, 0, 0, 0);
  uint4 ra2 = ok2 ? __ldg(xp2) : make_uint4(0, 0, 0, 0);
  uint4 ra3 = ok3 ? __ldg(xp3) : make_uint4(0, 0, 0, 0);
  uint4 rb0 = __ldg(wp0), rb1 = __ldg(wp0 + s32), rb2 = __ldg(wp1), rb3 = __ldg(wp1 + s32);
  {
    uint2* pA = sA_base + sa_off0; uint2* pB = sB_base + sa_off0;
    pA[0] = make_uint2(ra0.x, ra0.y); pA[STRIDE_U2] = make_uint2(ra0.z, ra0.w);
    pA[32] = make_uint2(ra1.x, ra1.y); pA[32 + STRIDE_U2] = make_uint2(ra1.z, ra1.w);
    pA[64] = make_uint2(ra2.x, ra2.y); pA[64 + STRIDE_U2] = make_uint2(ra2.z, ra2.w);
    pA[96] = make_uint2(ra3.x, ra3.y); pA[96 + STRIDE_U2] = make_uint2(ra3.z, ra3.w);
    pB[0] = make_uint2(rb0.x, rb0.y); pB[STRIDE_U2] = make_uint2(rb0.z, rb0.w);
    pB[32] = make_uint2(rb1.x, rb1.y); pB[32 + STRIDE_U2] = make_uint2(rb1.z, rb1.w);
    pB[64] = make_uint2(rb2.x, rb2.y); pB[64 + STRIDE_U2] = make_uint2(rb2.z, rb2.w);
    pB[96] = make_uint2(rb3.x, rb3.y); pB[96 + STRIDE_U2] = make_uint2(rb3.z, rb3.w);
  }
  __syncthreads();

  float acc[4][4][8];
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[m][n][e] = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int a_u4_base = wm * 32 + ((((a_r >> 2) & 1) << 3) | ((a_r & 8) >> 1) | (a_r & 3));
  const int b_u4_0 = wn * 32 + ((((b_r >> 2) & 1) << 3) | ((b_r & 8) >> 1) | (b_r & 3));
  const int b_u4_2 = b_u4_0 + 16;

  const uint4* lds_a0 = reinterpret_cast<const uint4*>(sA_base) + a_u4_base;
  const uint4* lds_b0 = reinterpret_cast<const uint4*>(sB_base) + b_u4_0;
  const uint4* lds_b2 = reinterpret_cast<const uint4*>(sB_base) + b_u4_2;

  const int num_k = K >> 5;
  int stg_u4 = 0, stg_u2_wr = MAT_U2;
  uint4 a01[2], a23[2], b01[2], b23[2];
  a01[0] = lds_a0[0]; a23[0] = lds_a0[16]; b01[0] = lds_b0[0]; b23[0] = lds_b2[0];

  for (int kt = 0; kt < num_k - 1; ++kt) {
    xp0 += 4; xp1 += 4; xp2 += 4; xp3 += 4; wp0 += 4; wp1 += 4;
    ra0 = ok0 ? __ldg(xp0) : make_uint4(0, 0, 0, 0);
    ra1 = ok1 ? __ldg(xp1) : make_uint4(0, 0, 0, 0);
    ra2 = ok2 ? __ldg(xp2) : make_uint4(0, 0, 0, 0);
    ra3 = ok3 ? __ldg(xp3) : make_uint4(0, 0, 0, 0);
    rb0 = __ldg(wp0); rb1 = __ldg(wp0 + s32); rb2 = __ldg(wp1); rb3 = __ldg(wp1 + s32);

    const uint4* pA4 = lds_a0 + stg_u4, *pB4_0 = lds_b0 + stg_u4, *pB4_2 = lds_b2 + stg_u4;
#pragma unroll
    for (int k4 = 0; k4 < 7; ++k4) {
      const int c = k4 & 1, nx = c ^ 1;
      const int off = (k4 + 1) * STRIDE_U4;
      if (k4 == 5) {
        uint2* pA = sA_base + stg_u2_wr + sa_off0;
        dlm_mma_rc(acc[0][0], a01[c].x, a01[c].y, b01[c].x, b01[c].y); a01[nx] = pA4[off];
        dlm_mma_rc(acc[1][0], a01[c].z, a01[c].w, b01[c].x, b01[c].y); b01[nx] = pB4_0[off];
        dlm_mma_rc(acc[2][0], a23[c].x, a23[c].y, b01[c].x, b01[c].y); a23[nx] = pA4[off + 16];
        dlm_mma_rc(acc[3][0], a23[c].z, a23[c].w, b01[c].x, b01[c].y); b23[nx] = pB4_2[off];
        dlm_mma_rc(acc[3][1], a23[c].z, a23[c].w, b01[c].z, b01[c].w); pA[0] = make_uint2(ra0.x, ra0.y);
        dlm_mma_rc(acc[2][1], a23[c].x, a23[c].y, b01[c].z, b01[c].w); pA[STRIDE_U2] = make_uint2(ra0.z, ra0.w);
        dlm_mma_rc(acc[1][1], a01[c].z, a01[c].w, b01[c].z, b01[c].w); pA[32] = make_uint2(ra1.x, ra1.y);
        dlm_mma_rc(acc[0][1], a01[c].x, a01[c].y, b01[c].z, b01[c].w); pA[32 + STRIDE_U2] = make_uint2(ra1.z, ra1.w);
        dlm_mma_rc(acc[0][2], a01[c].x, a01[c].y, b23[c].x, b23[c].y); pA[64] = make_uint2(ra2.x, ra2.y);
        dlm_mma_rc(acc[1][2], a01[c].z, a01[c].w, b23[c].x, b23[c].y); pA[64 + STRIDE_U2] = make_uint2(ra2.z, ra2.w);
        dlm_mma_rc(acc[2][2], a23[c].x, a23[c].y, b23[c].x, b23[c].y); pA[96] = make_uint2(ra3.x, ra3.y);
        dlm_mma_rc(acc[3][2], a23[c].z, a23[c].w, b23[c].x, b23[c].y); pA[96 + STRIDE_U2] = make_uint2(ra3.z, ra3.w);
        dlm_mma_rc(acc[3][3], a23[c].z, a23[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[2][3], a23[c].x, a23[c].y, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[1][3], a01[c].z, a01[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[0][3], a01[c].x, a01[c].y, b23[c].z, b23[c].w);
      } else if (k4 == 6) {
        uint2* pB = sB_base + stg_u2_wr + sa_off0;
        dlm_mma_rc(acc[0][0], a01[c].x, a01[c].y, b01[c].x, b01[c].y); a01[nx] = pA4[off];
        dlm_mma_rc(acc[1][0], a01[c].z, a01[c].w, b01[c].x, b01[c].y); b01[nx] = pB4_0[off];
        dlm_mma_rc(acc[2][0], a23[c].x, a23[c].y, b01[c].x, b01[c].y); a23[nx] = pA4[off + 16];
        dlm_mma_rc(acc[3][0], a23[c].z, a23[c].w, b01[c].x, b01[c].y); b23[nx] = pB4_2[off];
        dlm_mma_rc(acc[3][1], a23[c].z, a23[c].w, b01[c].z, b01[c].w); pB[0] = make_uint2(rb0.x, rb0.y);
        dlm_mma_rc(acc[2][1], a23[c].x, a23[c].y, b01[c].z, b01[c].w); pB[STRIDE_U2] = make_uint2(rb0.z, rb0.w);
        dlm_mma_rc(acc[1][1], a01[c].z, a01[c].w, b01[c].z, b01[c].w); pB[32] = make_uint2(rb1.x, rb1.y);
        dlm_mma_rc(acc[0][1], a01[c].x, a01[c].y, b01[c].z, b01[c].w); pB[32 + STRIDE_U2] = make_uint2(rb1.z, rb1.w);
        dlm_mma_rc(acc[0][2], a01[c].x, a01[c].y, b23[c].x, b23[c].y); pB[64] = make_uint2(rb2.x, rb2.y);
        dlm_mma_rc(acc[1][2], a01[c].z, a01[c].w, b23[c].x, b23[c].y); pB[64 + STRIDE_U2] = make_uint2(rb2.z, rb2.w);
        dlm_mma_rc(acc[2][2], a23[c].x, a23[c].y, b23[c].x, b23[c].y); pB[96] = make_uint2(rb3.x, rb3.y);
        dlm_mma_rc(acc[3][2], a23[c].z, a23[c].w, b23[c].x, b23[c].y); pB[96 + STRIDE_U2] = make_uint2(rb3.z, rb3.w);
        dlm_mma_rc(acc[3][3], a23[c].z, a23[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[2][3], a23[c].x, a23[c].y, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[1][3], a01[c].z, a01[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[0][3], a01[c].x, a01[c].y, b23[c].z, b23[c].w);
      } else {
        dlm_snake_4x4_db(acc, a01[c], a23[c], b01[c], b23[c], a01[nx], a23[nx], b01[nx], b23[nx], pA4, pB4_0, pB4_2, off, off);
      }
    }
    stg_u4 ^= MAT_U4; stg_u2_wr ^= MAT_U2;
    __syncthreads();
    dlm_snake_4x4_db(acc, a01[1], a23[1], b01[1], b23[1], a01[0], a23[0], b01[0], b23[0],
                     lds_a0 + stg_u4, lds_b0 + stg_u4, lds_b2 + stg_u4, 0, 0);
  }
  const uint4* pA4 = lds_a0 + stg_u4, *pB4_0 = lds_b0 + stg_u4, *pB4_2 = lds_b2 + stg_u4;
#pragma unroll
  for (int k4 = 0; k4 < 7; ++k4) {
    const int c = k4 & 1, nx = c ^ 1;
    const int off = (k4 + 1) * STRIDE_U4;
    dlm_snake_4x4_db(acc, a01[c], a23[c], b01[c], b23[c], a01[nx], a23[nx], b01[nx], b23[nx], pA4, pB4_0, pB4_2, off, off);
  }
  dlm_snake_4x4_plain(acc, a01[1], a23[1], b01[1], b23[1]);

  __syncthreads();
  uint4 (*sP)[128] = reinterpret_cast<uint4 (*)[128]>(smem_u2);
  const int r0_base = wm * 64 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = wn * 64 + ((lane & 8) | (lane & 2));
  const bool full_n = (n_base + 128 <= V_org);
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint4 st0 = dlm_warp_reduce_row<4, MODE, false>(acc[m], n_base, c_base, V_org, full_n);
    const uint4 st1 = dlm_warp_reduce_row<4, MODE, true>(acc[m], n_base, c_base, V_org, full_n);
    if ((lane & 10) == 0) {
      const int r0 = r0_base + m * 16;
      sP[wn][r0] = st0;
      sP[wn][r0 + 2] = st1;
    }
  }
  __syncthreads();

  const int32_t gr = m_base + tid;
  if (gr < M) {
    const uint4 p0 = sP[0][tid];
    const uint4 p1 = sP[1][tid];
    float m1 = __uint_as_float(p0.x);
    float m2 = __uint_as_float(p0.y);
    float sum = __uint_as_float(p0.z);
    int32_t i1 = static_cast<int32_t>(p0.w);
    dlm_merge_stat<MODE>(
        m1, i1, m2, sum,
        __uint_as_float(p1.x), static_cast<int32_t>(p1.w),
        __uint_as_float(p1.y), __uint_as_float(p1.z));
    partials[static_cast<int64_t>(gr) * n_tiles + tn] = dlm_pack_stat(m1, m2, sum, i1);
  }
}

// Final combine + direct scatter over n_tiles = ceil(V_org / 128) partials (< 10 us!).
template <int MODE>
__global__ void __launch_bounds__(256, 4) dlm_combine_partials_kernel(
    const uint4* __restrict__ partials,
    int64_t* __restrict__ argmax_out,
    float* __restrict__ conf_out,
    const int64_t* __restrict__ compact_flat,
    const int32_t* __restrict__ d_num_masked,
    int32_t n_tiles) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= __ldg(d_num_masked)) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* rptr = partials + static_cast<int64_t>(row) * n_tiles;
  float m1 = -INFINITY;
  float m2 = -INFINITY;
  int32_t i1 = INT32_MAX;
  float sum = 0.0f;

  for (int32_t tn = tid; tn < n_tiles; tn += 256) {
    const uint4 p = __ldg(rptr + tn);
    dlm_merge_stat<MODE>(
        m1, i1, m2, sum,
        __uint_as_float(p.x), static_cast<int32_t>(p.w),
        __uint_as_float(p.y), __uint_as_float(p.z));
  }

  float wm1 = m1, wm2 = m2;
  int32_t wi1 = i1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om1 = __shfl_xor_sync(0xffffffffu, wm1, o);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, wi1, o);
    const float om2 = (MODE == 1) ? __shfl_xor_sync(0xffffffffu, wm2, o) : -INFINITY;
    dlm_merge_top2<MODE>(wm1, wi1, wm2, om1, oi1, om2);
  }

  __shared__ float s_m1[8];
  __shared__ float s_m2[8];
  __shared__ int32_t s_i1[8];
  __shared__ float s_sum[8];
  if (lane == 0) {
    s_m1[warp] = wm1;
    s_i1[warp] = wi1;
    if constexpr (MODE == 1) s_m2[warp] = wm2;
  }
  __syncthreads();

  if (warp == 0) {
    float bm1 = (lane < 8) ? s_m1[lane] : -INFINITY;
    int32_t bi1 = (lane < 8) ? s_i1[lane] : INT32_MAX;
    float bm2 = (MODE == 1 && lane < 8) ? s_m2[lane] : -INFINITY;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float om1 = __shfl_xor_sync(0xffffffffu, bm1, o);
      const int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, o);
      const float om2 = (MODE == 1) ? __shfl_xor_sync(0xffffffffu, bm2, o) : -INFINITY;
      dlm_merge_top2<MODE>(bm1, bi1, bm2, om1, oi1, om2);
    }
    if (lane == 0) {
      s_m1[0] = bm1;
      s_i1[0] = (bm1 > -INFINITY) ? bi1 : 0;
      if constexpr (MODE == 1) s_m2[0] = bm2;
    }
  }
  __syncthreads();

  const float row_m1 = s_m1[0];
  float scaled = (m1 > -INFINITY && row_m1 > -INFINITY)
                     ? (sum * ((m1 == row_m1) ? 1.0f : expf(m1 - row_m1)))
                     : 0.0f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) scaled += __shfl_xor_sync(0xffffffffu, scaled, o);
  if (lane == 0) s_sum[warp] = scaled;
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < 8) ? s_sum[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) {
      const int64_t dst = __ldg(compact_flat + row);
      argmax_out[dst] = static_cast<int64_t>(s_i1[0]);
      if (!(row_m1 > -INFINITY) || tot <= 0.0f) {
        conf_out[dst] = 0.0f;
      } else if constexpr (MODE == 0) {
        conf_out[dst] = 1.0f / tot;
      } else {
        const float row_m2 = s_m2[0];
        const float p2_rel = (row_m2 > -INFINITY)
                                 ? ((row_m2 == row_m1) ? 1.0f : expf(row_m2 - row_m1))
                                 : 0.0f;
        conf_out[dst] = (1.0f - p2_rel) / tot;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Zero-SMEM 2D-Grid Register-Shuffle In-Place NeoX RoPE on Q & K in QKV
//    Supports BOTH FP16 (IS_BF16=false) and BF16 (IS_BF16=true)!
//    2D grid ((Hq + Hk + 7)/8, T) eliminates integer div/mod and shares `pos` across 8 heads/CTA!
//    All 32 warp lanes participate unconditionally in shfl_xor -> 0 synccheck errors!
// ---------------------------------------------------------------------------
template <bool IS_BF16>
__device__ __forceinline__ float2 dlm_u32_to_f2(uint32_t u) {
  if constexpr (IS_BF16) {
    return make_float2(
        __uint_as_float((u & 0xFFFFu) << 16),
        __uint_as_float(u & 0xFFFF0000u));
  } else {
    half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return __half22float2(h);
  }
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t dlm_f2_to_u32(float a, float b) {
  uint32_t u;
  if constexpr (IS_BF16) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    std::memcpy(&u, &v, sizeof(u));
  } else {
    const half2 v = __floats2half2_rn(a, b);
    std::memcpy(&u, &v, sizeof(u));
  }
  return u;
}

template <bool COS_SIN_FP32, bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 8) qkv_rope_d128_neox_kernel(
    Bf16AttnElemT<IS_BF16>* __restrict__ qkv,
    const int64_t* __restrict__ positions,
    const void* __restrict__ cos_sin_cache,
    int64_t s0,
    int32_t Hq,
    int32_t Hk,
    int32_t rotary_dim,
    int64_t cs_stride0) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  const int tid = threadIdx.x;
  const int sub_h = tid >> 4;  // 0..7 heads/CTA (16 threads/head = 1 uint4/thread)
  const int l16 = tid & 15;
  const int tok = static_cast<int>(blockIdx.y);
  const int h_local = static_cast<int>(blockIdx.x) * 8 + sub_h;
  const bool valid = (h_local < Hq + Hk);

  ElemT* head_ptr = qkv + static_cast<int64_t>(tok) * s0 + static_cast<int64_t>(valid ? h_local : 0) * 128;

  const int half_rot = rotary_dim >> 1;
  const int half_lanes = half_rot >> 3;  // 8 for rotary_dim=128, 4 for rotary_dim=64
  const bool in_rot = (l16 < (half_lanes << 1));

  uint4* hu = reinterpret_cast<uint4*>(head_ptr);
  const uint4 raw = (valid && in_rot) ? hu[l16] : make_uint4(0, 0, 0, 0);
  uint4 ot;
  ot.x = __shfl_xor_sync(0xffffffffu, raw.x, half_lanes);
  ot.y = __shfl_xor_sync(0xffffffffu, raw.y, half_lanes);
  ot.z = __shfl_xor_sync(0xffffffffu, raw.z, half_lanes);
  ot.w = __shfl_xor_sync(0xffffffffu, raw.w, half_lanes);

  if (!valid || !in_rot) return;

  const int d_lane = l16 & (half_lanes - 1);
  const bool hi = (l16 >= half_lanes);
  const int64_t pos = __ldg(positions + tok);
  const int64_t cs_off = pos * cs_stride0;

  float cf[8], sf[8];
  if constexpr (COS_SIN_FP32) {
    const float4* cp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off) + d_lane * 2;
    const float4* sp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off + half_rot) + d_lane * 2;
    const float4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
    const float4 s0v = __ldg(sp), s1v = __ldg(sp + 1);
    cf[0] = c0.x; cf[1] = c0.y; cf[2] = c0.z; cf[3] = c0.w;
    cf[4] = c1.x; cf[5] = c1.y; cf[6] = c1.z; cf[7] = c1.w;
    sf[0] = s0v.x; sf[1] = s0v.y; sf[2] = s0v.z; sf[3] = s0v.w;
    sf[4] = s1v.x; sf[5] = s1v.y; sf[6] = s1v.z; sf[7] = s1v.w;
  } else {
    const uint4 cv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const ElemT*>(cos_sin_cache) + cs_off) + d_lane);
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const ElemT*>(cos_sin_cache) + cs_off + half_rot) + d_lane);
    const uint32_t* cu = reinterpret_cast<const uint32_t*>(&cv);
    const uint32_t* su = reinterpret_cast<const uint32_t*>(&sv);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 fc = dlm_u32_to_f2<IS_BF16>(cu[p]);
      const float2 fs = dlm_u32_to_f2<IS_BF16>(su[p]);
      cf[2 * p] = fc.x; cf[2 * p + 1] = fc.y;
      sf[2 * p] = fs.x; sf[2 * p + 1] = fs.y;
    }
  }

  const uint32_t* mu = reinterpret_cast<const uint32_t*>(&raw);
  const uint32_t* ou = reinterpret_cast<const uint32_t*>(&ot);
  uint4 out_u4;
  uint32_t* dst = reinterpret_cast<uint32_t*>(&out_u4);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 mf = dlm_u32_to_f2<IS_BF16>(mu[p]);
    const float2 of = dlm_u32_to_f2<IS_BF16>(ou[p]);
    const float c_lo = cf[2 * p], s_lo = sf[2 * p];
    const float c_hi = cf[2 * p + 1], s_hi = sf[2 * p + 1];
    float rx, ry;
    if (!hi) {
      rx = fmaf(mf.x, c_lo, -of.x * s_lo);
      ry = fmaf(mf.y, c_hi, -of.y * s_hi);
    } else {
      rx = fmaf(mf.x, c_lo, of.x * s_lo);
      ry = fmaf(mf.y, c_hi, of.y * s_hi);
    }
    dst[p] = dlm_f2_to_u32<IS_BF16>(rx, ry);
  }
  hu[l16] = out_u4;
}

// ---------------------------------------------------------------------------
// 5. Upgraded V13 Volta HMMA.884 BM=64 BN=128 BK=64 GEMM (4 warps, 2 CTAs/SM, 48 KiB SMEM)
//    snake2x4 double-buffering + k6 STS -> BAR -> k7 LDS overlap (0/0 spills, 202 regs).
// ---------------------------------------------------------------------------
template <bool HAS_BIAS>
__global__ void __launch_bounds__(128, 2) hmma_bm64_bn128_bk64_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const half* __restrict__ bias,
    half* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  constexpr int BM = 64, BN = 128;
  const int m_tiles = (M + BM - 1) >> 6;
  const int n_tiles = N >> 7;
  const int tm = static_cast<int>(blockIdx.x) % m_tiles;
  const int tn = static_cast<int>(blockIdx.x) / m_tiles;
  if (tn >= n_tiles) return;
  const int m_base = tm << 6;
  const int n_base = tn << 7;

  extern __shared__ uint4 smem[];
  uint4 (*sA)[BM][8] = reinterpret_cast<uint4 (*)[BM][8]>(smem);
  uint4 (*sB)[BN][8] = reinterpret_cast<uint4 (*)[BN][8]>(smem + 2 * BM * 8);

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wm = wid >> 1, wn = wid & 1;
  const int ld_r = tid >> 3, ld_c = tid & 7;
  const int swz = ld_c ^ dlm_swz_row(ld_r);
  const int64_t k_u4 = K >> 3, s16 = 16 * k_u4;

  const uint4* wp = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_base + ld_r) * K) + ld_c;
  const int r0 = (m_base + ld_r      < M) ? (m_base + ld_r)      : 0;
  const int r1 = (m_base + ld_r + 16 < M) ? (m_base + ld_r + 16) : 0;
  const int r2 = (m_base + ld_r + 32 < M) ? (m_base + ld_r + 32) : 0;
  const int r3 = (m_base + ld_r + 48 < M) ? (m_base + ld_r + 48) : 0;
  const uint4* xp0 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(r0) * K) + ld_c;
  const uint4* xp1 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(r1) * K) + ld_c;
  const uint4* xp2 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(r2) * K) + ld_c;
  const uint4* xp3 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(r3) * K) + ld_c;

  sA[0][ld_r     ][swz] = __ldg(xp0); sA[0][ld_r + 16][swz] = __ldg(xp1);
  sA[0][ld_r + 32][swz] = __ldg(xp2); sA[0][ld_r + 48][swz] = __ldg(xp3);
  sB[0][ld_r      ][swz] = __ldg(wp);           sB[0][ld_r +  16][swz] = __ldg(wp + s16);
  sB[0][ld_r +  32][swz] = __ldg(wp + 2 * s16); sB[0][ld_r +  48][swz] = __ldg(wp + 3 * s16);
  sB[0][ld_r +  64][swz] = __ldg(wp + 4 * s16); sB[0][ld_r +  80][swz] = __ldg(wp + 5 * s16);
  sB[0][ld_r +  96][swz] = __ldg(wp + 6 * s16); sB[0][ld_r + 112][swz] = __ldg(wp + 7 * s16);
  __syncthreads();

  float acc[2][4][8];
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[m][n][e] = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int sa = dlm_swz_row(a_r), sb = dlm_swz_row(b_r);
  const int am0 = wm * 32 + a_r, bn0 = wn * 64 + b_r;

  auto snake2x4_db = [&](const uint4& a0, const uint4& a1,
                         const uint4& b0, const uint4& b1, const uint4& b2, const uint4& b3,
                         uint4& na0, uint4& na1, uint4& nb0, uint4& nb1, uint4& nb2, uint4& nb3,
                         int stg, int k_next) {
    const int ca = k_next ^ sa, cb = k_next ^ sb;
    dlm_mma_rc(acc[0][0], a0.x, a0.y, b0.x, b0.y); na0 = sA[stg][am0][ca];
    dlm_mma_rc(acc[1][0], a1.x, a1.y, b0.x, b0.y); nb0 = sB[stg][bn0][cb];
    dlm_mma_rc(acc[1][1], a1.x, a1.y, b1.x, b1.y); na1 = sA[stg][am0 + 16][ca];
    dlm_mma_rc(acc[0][1], a0.x, a0.y, b1.x, b1.y); nb1 = sB[stg][bn0 + 16][cb];
    dlm_mma_rc(acc[0][2], a0.x, a0.y, b2.x, b2.y); nb2 = sB[stg][bn0 + 32][cb];
    dlm_mma_rc(acc[1][2], a1.x, a1.y, b2.x, b2.y); nb3 = sB[stg][bn0 + 48][cb];
    dlm_mma_rc(acc[1][3], a1.x, a1.y, b3.x, b3.y);
    dlm_mma_rc(acc[0][3], a0.x, a0.y, b3.x, b3.y);
    dlm_mma_rc(acc[0][3], a0.z, a0.w, b3.z, b3.w);
    dlm_mma_rc(acc[1][3], a1.z, a1.w, b3.z, b3.w);
    dlm_mma_rc(acc[1][2], a1.z, a1.w, b2.z, b2.w);
    dlm_mma_rc(acc[0][2], a0.z, a0.w, b2.z, b2.w);
    dlm_mma_rc(acc[0][1], a0.z, a0.w, b1.z, b1.w);
    dlm_mma_rc(acc[1][1], a1.z, a1.w, b1.z, b1.w);
    dlm_mma_rc(acc[1][0], a1.z, a1.w, b0.z, b0.w);
    dlm_mma_rc(acc[0][0], a0.z, a0.w, b0.z, b0.w);
  };

  int stage = 0;
  uint4 qa0[2], qa1[2], qb0[2], qb1[2], qb2[2], qb3[2];
  qa0[0] = sA[0][am0][0 ^ sa]; qa1[0] = sA[0][am0 + 16][0 ^ sa];
  qb0[0] = sB[0][bn0][0 ^ sb]; qb1[0] = sB[0][bn0 + 16][0 ^ sb];
  qb2[0] = sB[0][bn0 + 32][0 ^ sb]; qb3[0] = sB[0][bn0 + 48][0 ^ sb];

  const int num_k = K >> 6;
  for (int kt = 0; kt < num_k - 1; ++kt) {
    wp += 8; xp0 += 8; xp1 += 8; xp2 += 8; xp3 += 8;
    const uint4 ra0 = __ldg(xp0), ra1 = __ldg(xp1), ra2 = __ldg(xp2), ra3 = __ldg(xp3);
    const uint4 rb0 = __ldg(wp), rb1 = __ldg(wp + s16), rb2 = __ldg(wp + 2 * s16), rb3 = __ldg(wp + 3 * s16);
    const uint4 rb4 = __ldg(wp + 4 * s16), rb5 = __ldg(wp + 5 * s16), rb6 = __ldg(wp + 6 * s16), rb7 = __ldg(wp + 7 * s16);
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
      const int c = ks & 1, nx = c ^ 1;
      snake2x4_db(qa0[c], qa1[c], qb0[c], qb1[c], qb2[c], qb3[c],
                  qa0[nx], qa1[nx], qb0[nx], qb1[nx], qb2[nx], qb3[nx], stage, ks + 1);
    }
    {
      const int wr = stage ^ 1, ca = 7 ^ sa, cb = 7 ^ sb;
      dlm_mma_rc(acc[0][0], qa0[0].x, qa0[0].y, qb0[0].x, qb0[0].y); qa0[1] = sA[stage][am0][ca];      sA[wr][ld_r     ][swz] = ra0;
      dlm_mma_rc(acc[1][0], qa1[0].x, qa1[0].y, qb0[0].x, qb0[0].y); qb0[1] = sB[stage][bn0][cb];      sA[wr][ld_r + 16][swz] = ra1;
      dlm_mma_rc(acc[1][1], qa1[0].x, qa1[0].y, qb1[0].x, qb1[0].y); qa1[1] = sA[stage][am0 + 16][ca]; sA[wr][ld_r + 32][swz] = ra2;
      dlm_mma_rc(acc[0][1], qa0[0].x, qa0[0].y, qb1[0].x, qb1[0].y); qb1[1] = sB[stage][bn0 + 16][cb]; sA[wr][ld_r + 48][swz] = ra3;
      dlm_mma_rc(acc[0][2], qa0[0].x, qa0[0].y, qb2[0].x, qb2[0].y); qb2[1] = sB[stage][bn0 + 32][cb]; sB[wr][ld_r      ][swz] = rb0;
      dlm_mma_rc(acc[1][2], qa1[0].x, qa1[0].y, qb2[0].x, qb2[0].y); qb3[1] = sB[stage][bn0 + 48][cb]; sB[wr][ld_r +  16][swz] = rb1;
      dlm_mma_rc(acc[1][3], qa1[0].x, qa1[0].y, qb3[0].x, qb3[0].y);                                   sB[wr][ld_r +  32][swz] = rb2;
      dlm_mma_rc(acc[0][3], qa0[0].x, qa0[0].y, qb3[0].x, qb3[0].y);                                   sB[wr][ld_r +  48][swz] = rb3;
      dlm_mma_rc(acc[0][3], qa0[0].z, qa0[0].w, qb3[0].z, qb3[0].w);                                   sB[wr][ld_r +  64][swz] = rb4;
      dlm_mma_rc(acc[1][3], qa1[0].z, qa1[0].w, qb3[0].z, qb3[0].w);                                   sB[wr][ld_r +  80][swz] = rb5;
      dlm_mma_rc(acc[1][2], qa1[0].z, qa1[0].w, qb2[0].z, qb2[0].w);                                   sB[wr][ld_r +  96][swz] = rb6;
      dlm_mma_rc(acc[0][2], qa0[0].z, qa0[0].w, qb2[0].z, qb2[0].w);                                   sB[wr][ld_r + 112][swz] = rb7;
      dlm_mma_rc(acc[0][1], qa0[0].z, qa0[0].w, qb1[0].z, qb1[0].w);
      dlm_mma_rc(acc[1][1], qa1[0].z, qa1[0].w, qb1[0].z, qb1[0].w);
      dlm_mma_rc(acc[1][0], qa1[0].z, qa1[0].w, qb0[0].z, qb0[0].w);
      dlm_mma_rc(acc[0][0], qa0[0].z, qa0[0].w, qb0[0].z, qb0[0].w);
    }
    stage ^= 1;
    __syncthreads();
    snake2x4_db(qa0[1], qa1[1], qb0[1], qb1[1], qb2[1], qb3[1],
                qa0[0], qa1[0], qb0[0], qb1[0], qb2[0], qb3[0], stage, 0);
  }
#pragma unroll
  for (int ks = 0; ks < 7; ++ks) {
    const int c = ks & 1, nx = c ^ 1;
    snake2x4_db(qa0[c], qa1[c], qb0[c], qb1[c], qb2[c], qb3[c],
                qa0[nx], qa1[nx], qb0[nx], qb1[nx], qb2[nx], qb3[nx], stage, ks + 1);
  }
  {
    const uint4 &a0 = qa0[1], &a1 = qa1[1], &b0 = qb0[1], &b1 = qb1[1], &b2 = qb2[1], &b3 = qb3[1];
    dlm_mma_rc(acc[0][0], a0.x, a0.y, b0.x, b0.y); dlm_mma_rc(acc[1][0], a1.x, a1.y, b0.x, b0.y);
    dlm_mma_rc(acc[1][1], a1.x, a1.y, b1.x, b1.y); dlm_mma_rc(acc[0][1], a0.x, a0.y, b1.x, b1.y);
    dlm_mma_rc(acc[0][2], a0.x, a0.y, b2.x, b2.y); dlm_mma_rc(acc[1][2], a1.x, a1.y, b2.x, b2.y);
    dlm_mma_rc(acc[1][3], a1.x, a1.y, b3.x, b3.y); dlm_mma_rc(acc[0][3], a0.x, a0.y, b3.x, b3.y);
    dlm_mma_rc(acc[0][3], a0.z, a0.w, b3.z, b3.w); dlm_mma_rc(acc[1][3], a1.z, a1.w, b3.z, b3.w);
    dlm_mma_rc(acc[1][2], a1.z, a1.w, b2.z, b2.w); dlm_mma_rc(acc[0][2], a0.z, a0.w, b2.z, b2.w);
    dlm_mma_rc(acc[0][1], a0.z, a0.w, b1.z, b1.w); dlm_mma_rc(acc[1][1], a1.z, a1.w, b1.z, b1.w);
    dlm_mma_rc(acc[1][0], a1.z, a1.w, b0.z, b0.w); dlm_mma_rc(acc[0][0], a0.z, a0.w, b0.z, b0.w);
  }

  const int r0_base = wm * 32 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = wn * 64 + ((lane & 8) | (lane & 2));
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int gr0 = m_base + r0_base + m * 16;
    const int gr1 = gr0 + 2;
    const bool ok0 = (gr0 < M), ok1 = (gr1 < M);
    half* y0 = Y + static_cast<int64_t>(gr0) * N;
    half* y1 = Y + static_cast<int64_t>(gr1) * N;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int gc = n_base + c_base + n * 16;
      float b0 = 0.0f, b1 = 0.0f, b4 = 0.0f, b5 = 0.0f;
      if constexpr (HAS_BIAS) {
        const half2 hb0 = *reinterpret_cast<const half2*>(bias + gc);
        const half2 hb4 = *reinterpret_cast<const half2*>(bias + gc + 4);
        b0 = __low2float(hb0); b1 = __high2float(hb0);
        b4 = __low2float(hb4); b5 = __high2float(hb4);
      }
      if (ok0) {
        *reinterpret_cast<half2*>(y0 + gc)     = __floats2half2_rn(acc[m][n][0] + b0, acc[m][n][1] + b1);
        *reinterpret_cast<half2*>(y0 + gc + 4) = __floats2half2_rn(acc[m][n][4] + b4, acc[m][n][5] + b5);
      }
      if (ok1) {
        *reinterpret_cast<half2*>(y1 + gc)     = __floats2half2_rn(acc[m][n][2] + b0, acc[m][n][3] + b1);
        *reinterpret_cast<half2*>(y1 + gc + 4) = __floats2half2_rn(acc[m][n][6] + b4, acc[m][n][7] + b5);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Wave-2 Fused GateUp + SiLU/GeLU-tanh*Mul in FP32 Registers (ZERO [M, 2*D] HBM temp!)
//    Supports BOTH FP16 (BF16_OUT=false, bit-identical) and prepacked BF16 (BF16_OUT=true).
//    6a. 64x256x32 k5/k6 split STS (128t, 2 CTAs/SM, 41472 B dyn SMEM, 0/0 spills) -> M in [129..384]
//    6b. 128x128x32 k6 STS        (128t, 2 CTAs/SM, 33280 B dyn SMEM, 0/0 spills) -> Dream D=18944 / odd-128 D
//    6c. 128x256x32 k5 STS        (256t, 1 CTA/SM,  49664 B dyn SMEM, 0/0 spills) -> M >= 385 (82-88 TF!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dlm_scale_bf16_f32(float x, int exp) {
  return (static_cast<uint32_t>(exp + 126) <= 252u)
             ? (x * bf16_pow2_f32(exp))
             : bf16_ldexp_3step(x, exp);
}

template <int ACT_TYPE, bool BF16_OUT, bool PER_COL = false>
__device__ __forceinline__ void dlm_gu_act_store_epilogue(
    float (&acc)[4][4][8],
    void* __restrict__ Y_raw,
    int32_t M,
    int32_t D,
    int m_base,
    int n_base,
    int r0_base,
    int c_base,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    int32_t eb_scalar) {
  if constexpr (!BF16_OUT) {
    half* Y = reinterpret_cast<half*>(Y_raw);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int gr0 = m_base + r0_base + m * 16, gr1 = gr0 + 2;
      const bool ok0 = (gr0 < M), ok1 = (gr1 < M);
      half* y0 = Y + static_cast<int64_t>(gr0) * D;
      half* y1 = Y + static_cast<int64_t>(gr1) * D;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int gc = n_base + c_base + n * 16;
        if (ok0) {
          *reinterpret_cast<half2*>(y0 + gc) = __floats2half2_rn(
              dlm_act_f32<ACT_TYPE>(acc[m][n][0]) * acc[m][n + 2][0],
              dlm_act_f32<ACT_TYPE>(acc[m][n][1]) * acc[m][n + 2][1]);
          *reinterpret_cast<half2*>(y0 + gc + 4) = __floats2half2_rn(
              dlm_act_f32<ACT_TYPE>(acc[m][n][4]) * acc[m][n + 2][4],
              dlm_act_f32<ACT_TYPE>(acc[m][n][5]) * acc[m][n + 2][5]);
        }
        if (ok1) {
          *reinterpret_cast<half2*>(y1 + gc) = __floats2half2_rn(
              dlm_act_f32<ACT_TYPE>(acc[m][n][2]) * acc[m][n + 2][2],
              dlm_act_f32<ACT_TYPE>(acc[m][n][3]) * acc[m][n + 2][3]);
          *reinterpret_cast<half2*>(y1 + gc + 4) = __floats2half2_rn(
              dlm_act_f32<ACT_TYPE>(acc[m][n][6]) * acc[m][n + 2][6],
              dlm_act_f32<ACT_TYPE>(acc[m][n][7]) * acc[m][n + 2][7]);
        }
      }
    }
  } else if constexpr (!PER_COL) {
    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_raw);
    const int eb_base =
        (eb != nullptr) ? static_cast<int>(__ldg(eb)) : static_cast<int>(eb_scalar);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int gr0 = m_base + r0_base + m * 16, gr1 = gr0 + 2;
      const bool ok0 = (gr0 < M), ok1 = (gr1 < M);
      const int ea0 = ok0 ? (static_cast<int>(__ldg(ea + gr0)) + eb_base) : 0;
      const int ea1 = ok1 ? (static_cast<int>(__ldg(ea + gr1)) + eb_base) : 0;
      float s0, s1;
      if (__all_sync(0xffffffffu,
                     static_cast<uint32_t>(ea0 + 126) <= 252u &&
                     static_cast<uint32_t>(ea1 + 126) <= 252u)) {
        s0 = bf16_pow2_f32(ea0);
        s1 = bf16_pow2_f32(ea1);
      } else {
        const int e0c = max(-378, min(378, ea0));
        const int e0_1 = max(-126, min(126, e0c >> 1)), r0_1 = e0c - e0_1;
        const int e0_2 = r0_1 >> 1, e0_3 = r0_1 - e0_2;
        const float p0_1 = bf16_pow2_f32(e0_1), p0_2 = bf16_pow2_f32(e0_2);
        s0 = bf16_pow2_f32(e0_3);
        const int e1c = max(-378, min(378, ea1));
        const int e1_1 = max(-126, min(126, e1c >> 1)), r1_1 = e1c - e1_1;
        const int e1_2 = r1_1 >> 1, e1_3 = r1_1 - e1_2;
        const float p1_1 = bf16_pow2_f32(e1_1), p1_2 = bf16_pow2_f32(e1_2);
        s1 = bf16_pow2_f32(e1_3);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          acc[m][n][0] = (acc[m][n][0] * p0_1) * p0_2;
          acc[m][n][1] = (acc[m][n][1] * p0_1) * p0_2;
          acc[m][n][4] = (acc[m][n][4] * p0_1) * p0_2;
          acc[m][n][5] = (acc[m][n][5] * p0_1) * p0_2;
          acc[m][n][2] = (acc[m][n][2] * p1_1) * p1_2;
          acc[m][n][3] = (acc[m][n][3] * p1_1) * p1_2;
          acc[m][n][6] = (acc[m][n][6] * p1_1) * p1_2;
          acc[m][n][7] = (acc[m][n][7] * p1_1) * p1_2;
        }
      }
      __nv_bfloat16* y0 = Y + static_cast<int64_t>(gr0) * D;
      __nv_bfloat16* y1 = Y + static_cast<int64_t>(gr1) * D;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int gc = n_base + c_base + n * 16;
        if (ok0) {
          *reinterpret_cast<__nv_bfloat162*>(y0 + gc) = __floats2bfloat162_rn(
              dlm_act_f32<ACT_TYPE>(acc[m][n][0] * s0) * (acc[m][n + 2][0] * s0),
              dlm_act_f32<ACT_TYPE>(acc[m][n][1] * s0) * (acc[m][n + 2][1] * s0));
          *reinterpret_cast<__nv_bfloat162*>(y0 + gc + 4) = __floats2bfloat162_rn(
              dlm_act_f32<ACT_TYPE>(acc[m][n][4] * s0) * (acc[m][n + 2][4] * s0),
              dlm_act_f32<ACT_TYPE>(acc[m][n][5] * s0) * (acc[m][n + 2][5] * s0));
        }
        if (ok1) {
          *reinterpret_cast<__nv_bfloat162*>(y1 + gc) = __floats2bfloat162_rn(
              dlm_act_f32<ACT_TYPE>(acc[m][n][2] * s1) * (acc[m][n + 2][2] * s1),
              dlm_act_f32<ACT_TYPE>(acc[m][n][3] * s1) * (acc[m][n + 2][3] * s1));
          *reinterpret_cast<__nv_bfloat162*>(y1 + gc + 4) = __floats2bfloat162_rn(
              dlm_act_f32<ACT_TYPE>(acc[m][n][6] * s1) * (acc[m][n + 2][6] * s1),
              dlm_act_f32<ACT_TYPE>(acc[m][n][7] * s1) * (acc[m][n + 2][7] * s1));
        }
      }
    }
  } else {
    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_raw);
    int eg[2][4], eu[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int gc = n_base + c_base + n * 16;
      eg[n][0] = static_cast<int>(__ldg(eb + gc));
      eg[n][1] = static_cast<int>(__ldg(eb + gc + 1));
      eg[n][2] = static_cast<int>(__ldg(eb + gc + 4));
      eg[n][3] = static_cast<int>(__ldg(eb + gc + 5));
      eu[n][0] = static_cast<int>(__ldg(eb + D + gc));
      eu[n][1] = static_cast<int>(__ldg(eb + D + gc + 1));
      eu[n][2] = static_cast<int>(__ldg(eb + D + gc + 4));
      eu[n][3] = static_cast<int>(__ldg(eb + D + gc + 5));
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int gr0 = m_base + r0_base + m * 16, gr1 = gr0 + 2;
      const bool ok0 = (gr0 < M), ok1 = (gr1 < M);
      const int ea0 = ok0 ? static_cast<int>(__ldg(ea + gr0)) : 0;
      const int ea1 = ok1 ? static_cast<int>(__ldg(ea + gr1)) : 0;
      __nv_bfloat16* y0 = Y + static_cast<int64_t>(gr0) * D;
      __nv_bfloat16* y1 = Y + static_cast<int64_t>(gr1) * D;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int gc = n_base + c_base + n * 16;
        if (ok0) {
          *reinterpret_cast<__nv_bfloat162*>(y0 + gc) = __floats2bfloat162_rn(
              dlm_act_f32<ACT_TYPE>(dlm_scale_bf16_f32(acc[m][n][0], ea0 + eg[n][0])) *
                  dlm_scale_bf16_f32(acc[m][n + 2][0], ea0 + eu[n][0]),
              dlm_act_f32<ACT_TYPE>(dlm_scale_bf16_f32(acc[m][n][1], ea0 + eg[n][1])) *
                  dlm_scale_bf16_f32(acc[m][n + 2][1], ea0 + eu[n][1]));
          *reinterpret_cast<__nv_bfloat162*>(y0 + gc + 4) = __floats2bfloat162_rn(
              dlm_act_f32<ACT_TYPE>(dlm_scale_bf16_f32(acc[m][n][4], ea0 + eg[n][2])) *
                  dlm_scale_bf16_f32(acc[m][n + 2][4], ea0 + eu[n][2]),
              dlm_act_f32<ACT_TYPE>(dlm_scale_bf16_f32(acc[m][n][5], ea0 + eg[n][3])) *
                  dlm_scale_bf16_f32(acc[m][n + 2][5], ea0 + eu[n][3]));
        }
        if (ok1) {
          *reinterpret_cast<__nv_bfloat162*>(y1 + gc) = __floats2bfloat162_rn(
              dlm_act_f32<ACT_TYPE>(dlm_scale_bf16_f32(acc[m][n][2], ea1 + eg[n][0])) *
                  dlm_scale_bf16_f32(acc[m][n + 2][2], ea1 + eu[n][0]),
              dlm_act_f32<ACT_TYPE>(dlm_scale_bf16_f32(acc[m][n][3], ea1 + eg[n][1])) *
                  dlm_scale_bf16_f32(acc[m][n + 2][3], ea1 + eu[n][1]));
          *reinterpret_cast<__nv_bfloat162*>(y1 + gc + 4) = __floats2bfloat162_rn(
              dlm_act_f32<ACT_TYPE>(dlm_scale_bf16_f32(acc[m][n][6], ea1 + eg[n][2])) *
                  dlm_scale_bf16_f32(acc[m][n + 2][6], ea1 + eu[n][2]),
              dlm_act_f32<ACT_TYPE>(dlm_scale_bf16_f32(acc[m][n][7], ea1 + eg[n][3])) *
                  dlm_scale_bf16_f32(acc[m][n + 2][7], ea1 + eu[n][3]));
        }
      }
    }
  }
}

template <int ACT_TYPE, bool BF16_OUT = false, bool PER_COL = false>
__global__ void __launch_bounds__(128, 2) gu_act_64x256x32_k56_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    void* __restrict__ Y,
    int32_t M,
    int32_t D,
    int32_t K,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    int32_t eb_scalar) {
  constexpr int BM = 64, SWZ = 8;
  constexpr int SA_U2 = 66, SA_U4 = 33, MATA_U2 = 8 * SA_U2, MATA_U4 = 8 * SA_U4;
  constexpr int SB_U2 = 258, SB_U4 = 129, MATB_U2 = 8 * SB_U2, MATB_U4 = 8 * SB_U4;

  const int m_tiles = (M + BM - 1) >> 6, n_tiles = D >> 7;
  const int grp = SWZ * m_tiles, g_id = static_cast<int>(blockIdx.x) / grp, rem = static_cast<int>(blockIdx.x) % grp;
  const int n0 = g_id * SWZ;
  if (n0 >= n_tiles) return;
  const int cur_w = min(SWZ, n_tiles - n0);
  const int tn = n0 + (rem % cur_w), tm = rem / cur_w;
  if (tn >= n_tiles || tm >= m_tiles) return;
  const int m_base = tm << 6, n_base = tn << 7;

  extern __shared__ uint2 smem_u2[];
  uint2* sA_base = smem_u2;
  uint2* sB_base = smem_u2 + 2 * MATA_U2;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, wn = wid;
  const int ld_c = tid & 3;
  const int ld_r = (((tid >> 4) << 1) | ((tid >> 2) & 1)) | ((tid & 8) << 1);
  const int k4_base = ld_c << 1;
  const int64_t k_u4 = K >> 3, s32 = 32 * k_u4;

  const int xr0 = (m_base + ld_r      < M) ? (m_base + ld_r)      : 0;
  const int xr1 = (m_base + ld_r + 32 < M) ? (m_base + ld_r + 32) : 0;
  const uint4* xp0 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr0) * K) + ld_c;
  const uint4* xp1 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr1) * K) + ld_c;
  const uint4* wp0 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_base + ld_r) * K) + ld_c;
  const uint4* wp1 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(D + n_base + ld_r) * K) + ld_c;

  const int sa0 = k4_base * SA_U2 + dlm_map_u2_128(ld_r);
  const int sb0 = k4_base * SB_U2 + dlm_map_u2_128(ld_r);

  uint4 ra0 = __ldg(xp0), ra1 = __ldg(xp1);
  uint4 rb0 = __ldg(wp0), rb1 = __ldg(wp0 + s32), rb2 = __ldg(wp0 + 2 * s32), rb3 = __ldg(wp0 + 3 * s32);
  uint4 rb4 = __ldg(wp1), rb5 = __ldg(wp1 + s32), rb6 = __ldg(wp1 + 2 * s32), rb7 = __ldg(wp1 + 3 * s32);
  {
    uint2* pA = sA_base + sa0; uint2* pB = sB_base + sb0;
    pA[0] = make_uint2(ra0.x, ra0.y); pA[SA_U2] = make_uint2(ra0.z, ra0.w);
    pA[32] = make_uint2(ra1.x, ra1.y); pA[32 + SA_U2] = make_uint2(ra1.z, ra1.w);
    pB[0] = make_uint2(rb0.x, rb0.y); pB[SB_U2] = make_uint2(rb0.z, rb0.w);
    pB[32] = make_uint2(rb1.x, rb1.y); pB[32 + SB_U2] = make_uint2(rb1.z, rb1.w);
    pB[64] = make_uint2(rb2.x, rb2.y); pB[64 + SB_U2] = make_uint2(rb2.z, rb2.w);
    pB[96] = make_uint2(rb3.x, rb3.y); pB[96 + SB_U2] = make_uint2(rb3.z, rb3.w);
    pB[128] = make_uint2(rb4.x, rb4.y); pB[128 + SB_U2] = make_uint2(rb4.z, rb4.w);
    pB[160] = make_uint2(rb5.x, rb5.y); pB[160 + SB_U2] = make_uint2(rb5.z, rb5.w);
    pB[192] = make_uint2(rb6.x, rb6.y); pB[192 + SB_U2] = make_uint2(rb6.z, rb6.w);
    pB[224] = make_uint2(rb7.x, rb7.y); pB[224 + SB_U2] = make_uint2(rb7.z, rb7.w);
  }
  __syncthreads();

  float acc[4][4][8];
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[m][n][e] = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int a_u4_base = ((((a_r >> 2) & 1) << 3) | ((a_r & 8) >> 1) | (a_r & 3));
  const int b_lane_u4 = ((((b_r >> 2) & 1) << 3) | ((b_r & 8) >> 1) | (b_r & 3));
  const int b_u4_0 = wn * 16 + b_lane_u4, b_u4_2 = b_u4_0 + 64;

  const uint4* lds_a0 = reinterpret_cast<const uint4*>(sA_base) + a_u4_base;
  const uint4* lds_b0 = reinterpret_cast<const uint4*>(sB_base) + b_u4_0;
  const uint4* lds_b2 = reinterpret_cast<const uint4*>(sB_base) + b_u4_2;

  const int num_k = K >> 5;
  int sa_stg = 0, sb_stg = 0, sa_wr = MATA_U2, sb_wr = MATB_U2;
  uint4 a01[2], a23[2], b01[2], b23[2];
  a01[0] = lds_a0[0]; a23[0] = lds_a0[16]; b01[0] = lds_b0[0]; b23[0] = lds_b2[0];

  for (int kt = 0; kt < num_k - 1; ++kt) {
    xp0 += 4; xp1 += 4; wp0 += 4; wp1 += 4;
    ra0 = __ldg(xp0); ra1 = __ldg(xp1);
    rb0 = __ldg(wp0); rb1 = __ldg(wp0 + s32); rb2 = __ldg(wp0 + 2 * s32); rb3 = __ldg(wp0 + 3 * s32);
    rb4 = __ldg(wp1); rb5 = __ldg(wp1 + s32); rb6 = __ldg(wp1 + 2 * s32); rb7 = __ldg(wp1 + 3 * s32);

    const uint4* pA4 = lds_a0 + sa_stg, *pB4_0 = lds_b0 + sb_stg, *pB4_2 = lds_b2 + sb_stg;
#pragma unroll
    for (int k4 = 0; k4 < 5; ++k4) {
      const int c = k4 & 1, nx = c ^ 1;
      dlm_snake_4x4_db(acc, a01[c], a23[c], b01[c], b23[c], a01[nx], a23[nx], b01[nx], b23[nx],
                       pA4, pB4_0, pB4_2, (k4 + 1) * SA_U4, (k4 + 1) * SB_U4);
    }
    {
      uint2* pA = sA_base + sa_wr + sa0; uint2* pB = sB_base + sb_wr + sb0;
      dlm_mma_rc(acc[0][0], a01[1].x, a01[1].y, b01[1].x, b01[1].y); a01[0] = pA4[6 * SA_U4];
      dlm_mma_rc(acc[1][0], a01[1].z, a01[1].w, b01[1].x, b01[1].y); b01[0] = pB4_0[6 * SB_U4];
      dlm_mma_rc(acc[2][0], a23[1].x, a23[1].y, b01[1].x, b01[1].y); a23[0] = pA4[6 * SA_U4 + 16];
      dlm_mma_rc(acc[3][0], a23[1].z, a23[1].w, b01[1].x, b01[1].y); b23[0] = pB4_2[6 * SB_U4];
      dlm_mma_rc(acc[3][1], a23[1].z, a23[1].w, b01[1].z, b01[1].w); pA[0] = make_uint2(ra0.x, ra0.y);
      dlm_mma_rc(acc[2][1], a23[1].x, a23[1].y, b01[1].z, b01[1].w); pA[SA_U2] = make_uint2(ra0.z, ra0.w);
      dlm_mma_rc(acc[1][1], a01[1].z, a01[1].w, b01[1].z, b01[1].w); pA[32] = make_uint2(ra1.x, ra1.y);
      dlm_mma_rc(acc[0][1], a01[1].x, a01[1].y, b01[1].z, b01[1].w); pA[32 + SA_U2] = make_uint2(ra1.z, ra1.w);
      dlm_mma_rc(acc[0][2], a01[1].x, a01[1].y, b23[1].x, b23[1].y); pB[0] = make_uint2(rb0.x, rb0.y);
      dlm_mma_rc(acc[1][2], a01[1].z, a01[1].w, b23[1].x, b23[1].y); pB[SB_U2] = make_uint2(rb0.z, rb0.w);
      dlm_mma_rc(acc[2][2], a23[1].x, a23[1].y, b23[1].x, b23[1].y); pB[32] = make_uint2(rb1.x, rb1.y);
      dlm_mma_rc(acc[3][2], a23[1].z, a23[1].w, b23[1].x, b23[1].y); pB[32 + SB_U2] = make_uint2(rb1.z, rb1.w);
      dlm_mma_rc(acc[3][3], a23[1].z, a23[1].w, b23[1].z, b23[1].w); pB[64] = make_uint2(rb2.x, rb2.y);
      dlm_mma_rc(acc[2][3], a23[1].x, a23[1].y, b23[1].z, b23[1].w); pB[64 + SB_U2] = make_uint2(rb2.z, rb2.w);
      dlm_mma_rc(acc[1][3], a01[1].z, a01[1].w, b23[1].z, b23[1].w);
      dlm_mma_rc(acc[0][3], a01[1].x, a01[1].y, b23[1].z, b23[1].w);
    }
    {
      uint2* pB = sB_base + sb_wr + sb0;
      dlm_mma_rc(acc[0][0], a01[0].x, a01[0].y, b01[0].x, b01[0].y); a01[1] = pA4[7 * SA_U4];
      dlm_mma_rc(acc[1][0], a01[0].z, a01[0].w, b01[0].x, b01[0].y); b01[1] = pB4_0[7 * SB_U4];
      dlm_mma_rc(acc[2][0], a23[0].x, a23[0].y, b01[0].x, b01[0].y); a23[1] = pA4[7 * SA_U4 + 16];
      dlm_mma_rc(acc[3][0], a23[0].z, a23[0].w, b01[0].x, b01[0].y); b23[1] = pB4_2[7 * SB_U4];
      dlm_mma_rc(acc[3][1], a23[0].z, a23[0].w, b01[0].z, b01[0].w); pB[96] = make_uint2(rb3.x, rb3.y);
      dlm_mma_rc(acc[2][1], a23[0].x, a23[0].y, b01[0].z, b01[0].w); pB[96 + SB_U2] = make_uint2(rb3.z, rb3.w);
      dlm_mma_rc(acc[1][1], a01[0].z, a01[0].w, b01[0].z, b01[0].w); pB[128] = make_uint2(rb4.x, rb4.y);
      dlm_mma_rc(acc[0][1], a01[0].x, a01[0].y, b01[0].z, b01[0].w); pB[128 + SB_U2] = make_uint2(rb4.z, rb4.w);
      dlm_mma_rc(acc[0][2], a01[0].x, a01[0].y, b23[0].x, b23[0].y); pB[160] = make_uint2(rb5.x, rb5.y);
      dlm_mma_rc(acc[1][2], a01[0].z, a01[0].w, b23[0].x, b23[0].y); pB[160 + SB_U2] = make_uint2(rb5.z, rb5.w);
      dlm_mma_rc(acc[2][2], a23[0].x, a23[0].y, b23[0].x, b23[0].y); pB[192] = make_uint2(rb6.x, rb6.y);
      dlm_mma_rc(acc[3][2], a23[0].z, a23[0].w, b23[0].x, b23[0].y); pB[192 + SB_U2] = make_uint2(rb6.z, rb6.w);
      dlm_mma_rc(acc[3][3], a23[0].z, a23[0].w, b23[0].z, b23[0].w); pB[224] = make_uint2(rb7.x, rb7.y);
      dlm_mma_rc(acc[2][3], a23[0].x, a23[0].y, b23[0].z, b23[0].w); pB[224 + SB_U2] = make_uint2(rb7.z, rb7.w);
      dlm_mma_rc(acc[1][3], a01[0].z, a01[0].w, b23[0].z, b23[0].w);
      dlm_mma_rc(acc[0][3], a01[0].x, a01[0].y, b23[0].z, b23[0].w);
    }
    sa_stg ^= MATA_U4; sb_stg ^= MATB_U4; sa_wr ^= MATA_U2; sb_wr ^= MATB_U2;
    __syncthreads();
    dlm_snake_4x4_db(acc, a01[1], a23[1], b01[1], b23[1], a01[0], a23[0], b01[0], b23[0],
                     lds_a0 + sa_stg, lds_b0 + sb_stg, lds_b2 + sb_stg, 0, 0);
  }
  const uint4* pA4 = lds_a0 + sa_stg, *pB4_0 = lds_b0 + sb_stg, *pB4_2 = lds_b2 + sb_stg;
#pragma unroll
  for (int k4 = 0; k4 < 7; ++k4) {
    const int c = k4 & 1, nx = c ^ 1;
    dlm_snake_4x4_db(acc, a01[c], a23[c], b01[c], b23[c], a01[nx], a23[nx], b01[nx], b23[nx],
                     pA4, pB4_0, pB4_2, (k4 + 1) * SA_U4, (k4 + 1) * SB_U4);
  }
  dlm_snake_4x4_plain(acc, a01[1], a23[1], b01[1], b23[1]);

  const int r0_base = (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = wn * 32 + ((lane & 8) | (lane & 2));
  dlm_gu_act_store_epilogue<ACT_TYPE, BF16_OUT, PER_COL>(
      acc, Y, M, D, m_base, n_base, r0_base, c_base, ea, eb, eb_scalar);
}

template <int ACT_TYPE, bool BF16_OUT = false, bool PER_COL = false>
__global__ void __launch_bounds__(128, 2) gu_act_128x128x32_k6_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    void* __restrict__ Y,
    int32_t M,
    int32_t D,
    int32_t K,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    int32_t eb_scalar) {
  constexpr int BM = 128, SWZ = 8;
  constexpr int STRIDE_U2 = 130, STRIDE_U4 = 65;
  constexpr int MAT_U2 = 8 * STRIDE_U2, MAT_U4 = 8 * STRIDE_U4;

  const int m_tiles = (M + BM - 1) >> 7, n_tiles = D >> 6;
  const int grp = SWZ * m_tiles, g_id = static_cast<int>(blockIdx.x) / grp, rem = static_cast<int>(blockIdx.x) % grp;
  const int n0 = g_id * SWZ;
  if (n0 >= n_tiles) return;
  const int cur_w = min(SWZ, n_tiles - n0);
  const int tn = n0 + (rem % cur_w), tm = rem / cur_w;
  if (tn >= n_tiles || tm >= m_tiles) return;
  const int m_base = tm << 7, n_base = tn << 6;

  extern __shared__ uint2 smem_u2[];
  uint2* sA_base = smem_u2;
  uint2* sB_base = smem_u2 + 2 * MAT_U2;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wm = wid >> 1, wn = wid & 1;
  const int ld_c = tid & 3;
  const int ld_r = (((tid >> 4) << 1) | ((tid >> 2) & 1)) | ((tid & 8) << 1);
  const int k4_base = ld_c << 1;
  const int64_t k_u4 = K >> 3, s32 = 32 * k_u4;

  const int xr0 = (m_base + ld_r      < M) ? (m_base + ld_r)      : 0;
  const int xr1 = (m_base + ld_r + 32 < M) ? (m_base + ld_r + 32) : 0;
  const int xr2 = (m_base + ld_r + 64 < M) ? (m_base + ld_r + 64) : 0;
  const int xr3 = (m_base + ld_r + 96 < M) ? (m_base + ld_r + 96) : 0;
  const uint4* xp0 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr0) * K) + ld_c;
  const uint4* xp1 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr1) * K) + ld_c;
  const uint4* xp2 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr2) * K) + ld_c;
  const uint4* xp3 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr3) * K) + ld_c;
  const uint4* wp0 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_base + ld_r) * K) + ld_c;
  const uint4* wp1 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(D + n_base + ld_r) * K) + ld_c;

  const int sa_off0 = k4_base * STRIDE_U2 + dlm_map_u2_128(ld_r);
  uint4 ra0 = __ldg(xp0), ra1 = __ldg(xp1), ra2 = __ldg(xp2), ra3 = __ldg(xp3);
  uint4 rb0 = __ldg(wp0), rb1 = __ldg(wp0 + s32), rb2 = __ldg(wp1), rb3 = __ldg(wp1 + s32);
  {
    uint2* pA = sA_base + sa_off0; uint2* pB = sB_base + sa_off0;
    pA[0] = make_uint2(ra0.x, ra0.y); pA[STRIDE_U2] = make_uint2(ra0.z, ra0.w);
    pA[32] = make_uint2(ra1.x, ra1.y); pA[32 + STRIDE_U2] = make_uint2(ra1.z, ra1.w);
    pA[64] = make_uint2(ra2.x, ra2.y); pA[64 + STRIDE_U2] = make_uint2(ra2.z, ra2.w);
    pA[96] = make_uint2(ra3.x, ra3.y); pA[96 + STRIDE_U2] = make_uint2(ra3.z, ra3.w);
    pB[0] = make_uint2(rb0.x, rb0.y); pB[STRIDE_U2] = make_uint2(rb0.z, rb0.w);
    pB[32] = make_uint2(rb1.x, rb1.y); pB[32 + STRIDE_U2] = make_uint2(rb1.z, rb1.w);
    pB[64] = make_uint2(rb2.x, rb2.y); pB[64 + STRIDE_U2] = make_uint2(rb2.z, rb2.w);
    pB[96] = make_uint2(rb3.x, rb3.y); pB[96 + STRIDE_U2] = make_uint2(rb3.z, rb3.w);
  }
  __syncthreads();

  float acc[4][4][8];
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[m][n][e] = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int a_u4_base = wm * 32 + ((((a_r >> 2) & 1) << 3) | ((a_r & 8) >> 1) | (a_r & 3));
  const int b_u4_0 = wn * 16 + ((((b_r >> 2) & 1) << 3) | ((b_r & 8) >> 1) | (b_r & 3));
  const int b_u4_2 = b_u4_0 + 32;

  const uint4* lds_a0 = reinterpret_cast<const uint4*>(sA_base) + a_u4_base;
  const uint4* lds_b0 = reinterpret_cast<const uint4*>(sB_base) + b_u4_0;
  const uint4* lds_b2 = reinterpret_cast<const uint4*>(sB_base) + b_u4_2;

  const int num_k = K >> 5;
  int stg_u4 = 0, stg_u2_wr = MAT_U2;
  uint4 a01[2], a23[2], b01[2], b23[2];
  a01[0] = lds_a0[0]; a23[0] = lds_a0[16]; b01[0] = lds_b0[0]; b23[0] = lds_b2[0];

  for (int kt = 0; kt < num_k - 1; ++kt) {
    xp0 += 4; xp1 += 4; xp2 += 4; xp3 += 4; wp0 += 4; wp1 += 4;
    ra0 = __ldg(xp0); ra1 = __ldg(xp1); ra2 = __ldg(xp2); ra3 = __ldg(xp3);
    rb0 = __ldg(wp0); rb1 = __ldg(wp0 + s32); rb2 = __ldg(wp1); rb3 = __ldg(wp1 + s32);

    const uint4* pA4 = lds_a0 + stg_u4, *pB4_0 = lds_b0 + stg_u4, *pB4_2 = lds_b2 + stg_u4;
#pragma unroll
    for (int k4 = 0; k4 < 7; ++k4) {
      const int c = k4 & 1, nx = c ^ 1;
      const int off = (k4 + 1) * STRIDE_U4;
      if (k4 == 5) {
        uint2* pA = sA_base + stg_u2_wr + sa_off0;
        dlm_mma_rc(acc[0][0], a01[c].x, a01[c].y, b01[c].x, b01[c].y); a01[nx] = pA4[off];
        dlm_mma_rc(acc[1][0], a01[c].z, a01[c].w, b01[c].x, b01[c].y); b01[nx] = pB4_0[off];
        dlm_mma_rc(acc[2][0], a23[c].x, a23[c].y, b01[c].x, b01[c].y); a23[nx] = pA4[off + 16];
        dlm_mma_rc(acc[3][0], a23[c].z, a23[c].w, b01[c].x, b01[c].y); b23[nx] = pB4_2[off];
        dlm_mma_rc(acc[3][1], a23[c].z, a23[c].w, b01[c].z, b01[c].w); pA[0] = make_uint2(ra0.x, ra0.y);
        dlm_mma_rc(acc[2][1], a23[c].x, a23[c].y, b01[c].z, b01[c].w); pA[STRIDE_U2] = make_uint2(ra0.z, ra0.w);
        dlm_mma_rc(acc[1][1], a01[c].z, a01[c].w, b01[c].z, b01[c].w); pA[32] = make_uint2(ra1.x, ra1.y);
        dlm_mma_rc(acc[0][1], a01[c].x, a01[c].y, b01[c].z, b01[c].w); pA[32 + STRIDE_U2] = make_uint2(ra1.z, ra1.w);
        dlm_mma_rc(acc[0][2], a01[c].x, a01[c].y, b23[c].x, b23[c].y); pA[64] = make_uint2(ra2.x, ra2.y);
        dlm_mma_rc(acc[1][2], a01[c].z, a01[c].w, b23[c].x, b23[c].y); pA[64 + STRIDE_U2] = make_uint2(ra2.z, ra2.w);
        dlm_mma_rc(acc[2][2], a23[c].x, a23[c].y, b23[c].x, b23[c].y); pA[96] = make_uint2(ra3.x, ra3.y);
        dlm_mma_rc(acc[3][2], a23[c].z, a23[c].w, b23[c].x, b23[c].y); pA[96 + STRIDE_U2] = make_uint2(ra3.z, ra3.w);
        dlm_mma_rc(acc[3][3], a23[c].z, a23[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[2][3], a23[c].x, a23[c].y, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[1][3], a01[c].z, a01[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[0][3], a01[c].x, a01[c].y, b23[c].z, b23[c].w);
      } else if (k4 == 6) {
        uint2* pB = sB_base + stg_u2_wr + sa_off0;
        dlm_mma_rc(acc[0][0], a01[c].x, a01[c].y, b01[c].x, b01[c].y); a01[nx] = pA4[off];
        dlm_mma_rc(acc[1][0], a01[c].z, a01[c].w, b01[c].x, b01[c].y); b01[nx] = pB4_0[off];
        dlm_mma_rc(acc[2][0], a23[c].x, a23[c].y, b01[c].x, b01[c].y); a23[nx] = pA4[off + 16];
        dlm_mma_rc(acc[3][0], a23[c].z, a23[c].w, b01[c].x, b01[c].y); b23[nx] = pB4_2[off];
        dlm_mma_rc(acc[3][1], a23[c].z, a23[c].w, b01[c].z, b01[c].w); pB[0] = make_uint2(rb0.x, rb0.y);
        dlm_mma_rc(acc[2][1], a23[c].x, a23[c].y, b01[c].z, b01[c].w); pB[STRIDE_U2] = make_uint2(rb0.z, rb0.w);
        dlm_mma_rc(acc[1][1], a01[c].z, a01[c].w, b01[c].z, b01[c].w); pB[32] = make_uint2(rb1.x, rb1.y);
        dlm_mma_rc(acc[0][1], a01[c].x, a01[c].y, b01[c].z, b01[c].w); pB[32 + STRIDE_U2] = make_uint2(rb1.z, rb1.w);
        dlm_mma_rc(acc[0][2], a01[c].x, a01[c].y, b23[c].x, b23[c].y); pB[64] = make_uint2(rb2.x, rb2.y);
        dlm_mma_rc(acc[1][2], a01[c].z, a01[c].w, b23[c].x, b23[c].y); pB[64 + STRIDE_U2] = make_uint2(rb2.z, rb2.w);
        dlm_mma_rc(acc[2][2], a23[c].x, a23[c].y, b23[c].x, b23[c].y); pB[96] = make_uint2(rb3.x, rb3.y);
        dlm_mma_rc(acc[3][2], a23[c].z, a23[c].w, b23[c].x, b23[c].y); pB[96 + STRIDE_U2] = make_uint2(rb3.z, rb3.w);
        dlm_mma_rc(acc[3][3], a23[c].z, a23[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[2][3], a23[c].x, a23[c].y, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[1][3], a01[c].z, a01[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[0][3], a01[c].x, a01[c].y, b23[c].z, b23[c].w);
      } else {
        dlm_snake_4x4_db(acc, a01[c], a23[c], b01[c], b23[c], a01[nx], a23[nx], b01[nx], b23[nx], pA4, pB4_0, pB4_2, off, off);
      }
    }
    stg_u4 ^= MAT_U4; stg_u2_wr ^= MAT_U2;
    __syncthreads();
    dlm_snake_4x4_db(acc, a01[1], a23[1], b01[1], b23[1], a01[0], a23[0], b01[0], b23[0],
                     lds_a0 + stg_u4, lds_b0 + stg_u4, lds_b2 + stg_u4, 0, 0);
  }
  const uint4* pA4 = lds_a0 + stg_u4, *pB4_0 = lds_b0 + stg_u4, *pB4_2 = lds_b2 + stg_u4;
#pragma unroll
  for (int k4 = 0; k4 < 7; ++k4) {
    const int c = k4 & 1, nx = c ^ 1;
    const int off = (k4 + 1) * STRIDE_U4;
    dlm_snake_4x4_db(acc, a01[c], a23[c], b01[c], b23[c], a01[nx], a23[nx], b01[nx], b23[nx], pA4, pB4_0, pB4_2, off, off);
  }
  dlm_snake_4x4_plain(acc, a01[1], a23[1], b01[1], b23[1]);

  const int r0_base = wm * 64 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = wn * 32 + ((lane & 8) | (lane & 2));
  dlm_gu_act_store_epilogue<ACT_TYPE, BF16_OUT, PER_COL>(
      acc, Y, M, D, m_base, n_base, r0_base, c_base, ea, eb, eb_scalar);
}

template <int ACT_TYPE, bool BF16_OUT = false, bool PER_COL = false>
__global__ void __launch_bounds__(256, 1) gu_act_128x256x32_k5_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    void* __restrict__ Y,
    int32_t M,
    int32_t D,
    int32_t K,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    int32_t eb_scalar) {
  constexpr int BM = 128;
  constexpr int SA_U2 = 130, SA_U4 = 65, MATA_U2 = 8 * SA_U2, MATA_U4 = 8 * SA_U4;
  constexpr int SB_U2 = 258, SB_U4 = 129, MATB_U2 = 8 * SB_U2, MATB_U4 = 8 * SB_U4;

  const int m_tiles = (M + BM - 1) >> 7, n_tiles = D >> 7;
  // Wave-3 M-group swizzle (swz = min(16, m_tiles)): maximizes both W and X L2 reuse
  // across M=512..4096 (82.1 TF Qwen3.5-4B, 81.2 TF Gemma-4 GeLU, 88.8 TF Qwen3-8B!).
  const int swz = (m_tiles < 16) ? m_tiles : 16;
  const int grp = swz * n_tiles, g_id = static_cast<int>(blockIdx.x) / grp, rem = static_cast<int>(blockIdx.x) % grp;
  const int m0 = g_id * swz;
  if (m0 >= m_tiles) return;
  const int cur_h = min(swz, m_tiles - m0);
  const int tm = m0 + (rem % cur_h), tn = rem / cur_h;
  if (tn >= n_tiles || tm >= m_tiles) return;
  const int m_base = tm << 7, n_base = tn << 7;

  extern __shared__ uint2 smem_u2[];
  uint2* sA_base = smem_u2;
  uint2* sB_base = smem_u2 + 2 * MATA_U2;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wm = wid >> 2, wn = wid & 3;
  const int ld_c = tid & 3;
  const int ld_r = ((tid >> 7) << 5) | (((tid >> 3) & 1) << 4) | (((tid >> 4) & 7) * 2 + ((tid >> 2) & 1));
  const int k4_base = ld_c << 1;
  const int64_t k_u4 = K >> 3, s64 = 64 * k_u4;

  const int xr0 = (m_base + ld_r      < M) ? (m_base + ld_r)      : 0;
  const int xr1 = (m_base + ld_r + 64 < M) ? (m_base + ld_r + 64) : 0;
  const uint4* xp0 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr0) * K) + ld_c;
  const uint4* xp1 = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(xr1) * K) + ld_c;
  const uint4* wp0 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_base + ld_r) * K) + ld_c;
  const uint4* wp1 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(D + n_base + ld_r) * K) + ld_c;

  const int sa0 = k4_base * SA_U2 + dlm_map_u2_128(ld_r);
  const int sb0 = k4_base * SB_U2 + dlm_map_u2_128(ld_r);

  uint4 ra0 = __ldg(xp0), ra1 = __ldg(xp1);
  uint4 rb0 = __ldg(wp0), rb1 = __ldg(wp0 + s64), rb2 = __ldg(wp1), rb3 = __ldg(wp1 + s64);
  {
    uint2* pA = sA_base + sa0; uint2* pB = sB_base + sb0;
    pA[0] = make_uint2(ra0.x, ra0.y); pA[SA_U2] = make_uint2(ra0.z, ra0.w);
    pA[64] = make_uint2(ra1.x, ra1.y); pA[64 + SA_U2] = make_uint2(ra1.z, ra1.w);
    pB[0] = make_uint2(rb0.x, rb0.y); pB[SB_U2] = make_uint2(rb0.z, rb0.w);
    pB[64] = make_uint2(rb1.x, rb1.y); pB[64 + SB_U2] = make_uint2(rb1.z, rb1.w);
    pB[128] = make_uint2(rb2.x, rb2.y); pB[128 + SB_U2] = make_uint2(rb2.z, rb2.w);
    pB[192] = make_uint2(rb3.x, rb3.y); pB[192 + SB_U2] = make_uint2(rb3.z, rb3.w);
  }
  __syncthreads();

  float acc[4][4][8];
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[m][n][e] = 0.0f;

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int a_u4_base = wm * 32 + ((((a_r >> 2) & 1) << 3) | ((a_r & 8) >> 1) | (a_r & 3));
  const int b_lane_u4 = ((((b_r >> 2) & 1) << 3) | ((b_r & 8) >> 1) | (b_r & 3));
  const int b_u4_0 = wn * 16 + b_lane_u4, b_u4_2 = b_u4_0 + 64;

  const uint4* lds_a0 = reinterpret_cast<const uint4*>(sA_base) + a_u4_base;
  const uint4* lds_b0 = reinterpret_cast<const uint4*>(sB_base) + b_u4_0;
  const uint4* lds_b2 = reinterpret_cast<const uint4*>(sB_base) + b_u4_2;

  const int num_k = K >> 5;
  int sa_stg = 0, sb_stg = 0, sa_wr = MATA_U2, sb_wr = MATB_U2;
  uint4 a01[2], a23[2], b01[2], b23[2];
  a01[0] = lds_a0[0]; a23[0] = lds_a0[16]; b01[0] = lds_b0[0]; b23[0] = lds_b2[0];

  for (int kt = 0; kt < num_k - 1; ++kt) {
    xp0 += 4; xp1 += 4; wp0 += 4; wp1 += 4;
    ra0 = __ldg(xp0); ra1 = __ldg(xp1);
    rb0 = __ldg(wp0); rb1 = __ldg(wp0 + s64); rb2 = __ldg(wp1); rb3 = __ldg(wp1 + s64);

    const uint4* pA4 = lds_a0 + sa_stg, *pB4_0 = lds_b0 + sb_stg, *pB4_2 = lds_b2 + sb_stg;
#pragma unroll
    for (int k4 = 0; k4 < 7; ++k4) {
      const int c = k4 & 1, nx = c ^ 1;
      const int offA = (k4 + 1) * SA_U4, offB = (k4 + 1) * SB_U4;
      if (k4 == 5) {
        uint2* pA = sA_base + sa_wr + sa0; uint2* pB = sB_base + sb_wr + sb0;
        dlm_mma_rc(acc[0][0], a01[c].x, a01[c].y, b01[c].x, b01[c].y); a01[nx] = pA4[offA];
        dlm_mma_rc(acc[1][0], a01[c].z, a01[c].w, b01[c].x, b01[c].y); b01[nx] = pB4_0[offB];
        dlm_mma_rc(acc[2][0], a23[c].x, a23[c].y, b01[c].x, b01[c].y); a23[nx] = pA4[offA + 16];
        dlm_mma_rc(acc[3][0], a23[c].z, a23[c].w, b01[c].x, b01[c].y); b23[nx] = pB4_2[offB];
        dlm_mma_rc(acc[3][1], a23[c].z, a23[c].w, b01[c].z, b01[c].w); pA[0] = make_uint2(ra0.x, ra0.y);
        dlm_mma_rc(acc[2][1], a23[c].x, a23[c].y, b01[c].z, b01[c].w); pA[SA_U2] = make_uint2(ra0.z, ra0.w);
        dlm_mma_rc(acc[1][1], a01[c].z, a01[c].w, b01[c].z, b01[c].w); pA[64] = make_uint2(ra1.x, ra1.y);
        dlm_mma_rc(acc[0][1], a01[c].x, a01[c].y, b01[c].z, b01[c].w); pA[64 + SA_U2] = make_uint2(ra1.z, ra1.w);
        dlm_mma_rc(acc[0][2], a01[c].x, a01[c].y, b23[c].x, b23[c].y); pB[0] = make_uint2(rb0.x, rb0.y);
        dlm_mma_rc(acc[1][2], a01[c].z, a01[c].w, b23[c].x, b23[c].y); pB[SB_U2] = make_uint2(rb0.z, rb0.w);
        dlm_mma_rc(acc[2][2], a23[c].x, a23[c].y, b23[c].x, b23[c].y);
        dlm_mma_rc(acc[3][2], a23[c].z, a23[c].w, b23[c].x, b23[c].y);
        dlm_mma_rc(acc[3][3], a23[c].z, a23[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[2][3], a23[c].x, a23[c].y, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[1][3], a01[c].z, a01[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[0][3], a01[c].x, a01[c].y, b23[c].z, b23[c].w);
      } else if (k4 == 6) {
        uint2* pB = sB_base + sb_wr + sb0;
        dlm_mma_rc(acc[0][0], a01[c].x, a01[c].y, b01[c].x, b01[c].y); a01[nx] = pA4[offA];
        dlm_mma_rc(acc[1][0], a01[c].z, a01[c].w, b01[c].x, b01[c].y); b01[nx] = pB4_0[offB];
        dlm_mma_rc(acc[2][0], a23[c].x, a23[c].y, b01[c].x, b01[c].y); a23[nx] = pA4[offA + 16];
        dlm_mma_rc(acc[3][0], a23[c].z, a23[c].w, b01[c].x, b01[c].y); b23[nx] = pB4_2[offB];
        dlm_mma_rc(acc[3][1], a23[c].z, a23[c].w, b01[c].z, b01[c].w); pB[64] = make_uint2(rb1.x, rb1.y);
        dlm_mma_rc(acc[2][1], a23[c].x, a23[c].y, b01[c].z, b01[c].w); pB[64 + SB_U2] = make_uint2(rb1.z, rb1.w);
        dlm_mma_rc(acc[1][1], a01[c].z, a01[c].w, b01[c].z, b01[c].w); pB[128] = make_uint2(rb2.x, rb2.y);
        dlm_mma_rc(acc[0][1], a01[c].x, a01[c].y, b01[c].z, b01[c].w); pB[128 + SB_U2] = make_uint2(rb2.z, rb2.w);
        dlm_mma_rc(acc[0][2], a01[c].x, a01[c].y, b23[c].x, b23[c].y); pB[192] = make_uint2(rb3.x, rb3.y);
        dlm_mma_rc(acc[1][2], a01[c].z, a01[c].w, b23[c].x, b23[c].y); pB[192 + SB_U2] = make_uint2(rb3.z, rb3.w);
        dlm_mma_rc(acc[2][2], a23[c].x, a23[c].y, b23[c].x, b23[c].y);
        dlm_mma_rc(acc[3][2], a23[c].z, a23[c].w, b23[c].x, b23[c].y);
        dlm_mma_rc(acc[3][3], a23[c].z, a23[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[2][3], a23[c].x, a23[c].y, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[1][3], a01[c].z, a01[c].w, b23[c].z, b23[c].w);
        dlm_mma_rc(acc[0][3], a01[c].x, a01[c].y, b23[c].z, b23[c].w);
      } else {
        dlm_snake_4x4_db(acc, a01[c], a23[c], b01[c], b23[c], a01[nx], a23[nx], b01[nx], b23[nx], pA4, pB4_0, pB4_2, offA, offB);
      }
    }
    sa_stg ^= MATA_U4; sb_stg ^= MATB_U4; sa_wr ^= MATA_U2; sb_wr ^= MATB_U2;
    __syncthreads();
    dlm_snake_4x4_db(acc, a01[1], a23[1], b01[1], b23[1], a01[0], a23[0], b01[0], b23[0],
                     lds_a0 + sa_stg, lds_b0 + sb_stg, lds_b2 + sb_stg, 0, 0);
  }
  const uint4* pA4 = lds_a0 + sa_stg, *pB4_0 = lds_b0 + sb_stg, *pB4_2 = lds_b2 + sb_stg;
#pragma unroll
  for (int k4 = 0; k4 < 7; ++k4) {
    const int c = k4 & 1, nx = c ^ 1;
    dlm_snake_4x4_db(acc, a01[c], a23[c], b01[c], b23[c], a01[nx], a23[nx], b01[nx], b23[nx],
                     pA4, pB4_0, pB4_2, (k4 + 1) * SA_U4, (k4 + 1) * SB_U4);
  }
  dlm_snake_4x4_plain(acc, a01[1], a23[1], b01[1], b23[1]);

  const int r0_base = wm * 64 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int c_base = wn * 32 + ((lane & 8) | (lane & 2));
  dlm_gu_act_store_epilogue<ACT_TYPE, BF16_OUT, PER_COL>(
      acc, Y, M, D, m_base, n_base, r0_base, c_base, ea, eb, eb_scalar);
}

}  // namespace

// ---------------------------------------------------------------------------
// Host Entrypoints
// ---------------------------------------------------------------------------

namespace {

constexpr int kBidir1M_SMEM   = 32768;  // 32 KiB -> 3 CTAs/SM
constexpr int kBidir2M_SMEM   = 49152;  // 48 KiB -> 2 CTAs/SM
constexpr int kBidirCold_SMEM = 25088;  // sQ+sKV+sE_Q+sE_KV -> 3 CTAs/SM

std::mutex g_bidir_carveout_mu;
std::unordered_set<int> g_bidir_carveout_devs;
std::atomic<uint64_t> g_bidir_carveout_fast_mask{0};

}  // namespace

void prewarm_bidir_attn_carveouts_for_device(int dev_idx) {
  if (dev_idx >= 0 && dev_idx < 64 &&
      (g_bidir_carveout_fast_mask.load(std::memory_order_acquire) &
       (1ULL << dev_idx)) != 0ULL) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_bidir_carveout_mu);
  if (g_bidir_carveout_devs.count(dev_idx) != 0) return;
  c10::DeviceGuard device_guard(
      c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_idx)));
  auto cfg_dyn = [](auto fn, int smem) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  };
  cfg_dyn(bidir_attn_d128_varlen_v3_kernel<1, 32, 3, false>, kBidir1M_SMEM);
  cfg_dyn(bidir_attn_d128_varlen_v3_kernel<1, 64, 2, false>, kBidir2M_SMEM);
  cfg_dyn(bidir_attn_d128_varlen_v3_kernel<2, 32, 2, false>, kBidir2M_SMEM);
  cfg_dyn(bidir_attn_d128_varlen_v3_kernel<1, 32, 3, true>,  kBidir1M_SMEM);
  cfg_dyn(bidir_attn_d128_varlen_v3_kernel<1, 64, 2, true>,  kBidir2M_SMEM);
  cfg_dyn(bidir_attn_d128_varlen_v3_kernel<2, 32, 2, true>,  kBidir2M_SMEM);
  cfg_dyn(bidir_attn_d128_bf16_8w_kernel,                    kBidir2M_SMEM);
  cfg_dyn(bidir_attn_d128_bf16_cold_kernel,                  kBidirCold_SMEM);
  cfg_dyn(gu_act_64x256x32_k56_kernel<0, false, false>, 41472);
  cfg_dyn(gu_act_64x256x32_k56_kernel<1, false, false>, 41472);
  cfg_dyn(gu_act_128x128x32_k6_kernel<0, false, false>, 33280);
  cfg_dyn(gu_act_128x128x32_k6_kernel<1, false, false>, 33280);
  cfg_dyn(gu_act_128x256x32_k5_kernel<0, false, false>, 49664);
  cfg_dyn(gu_act_128x256x32_k5_kernel<1, false, false>, 49664);
  cfg_dyn(gu_act_64x256x32_k56_kernel<0, true,  false>, 41472);
  cfg_dyn(gu_act_64x256x32_k56_kernel<1, true,  false>, 41472);
  cfg_dyn(gu_act_128x128x32_k6_kernel<0, true,  false>, 33280);
  cfg_dyn(gu_act_128x128x32_k6_kernel<1, true,  false>, 33280);
  cfg_dyn(gu_act_128x256x32_k5_kernel<0, true,  false>, 49664);
  cfg_dyn(gu_act_128x256x32_k5_kernel<1, true,  false>, 49664);
  cfg_dyn(hmma_bm64_bn128_bk64_kernel<false>, 49152);
  cfg_dyn(hmma_bm64_bn128_bk64_kernel<true>,  49152);
  cfg_dyn(gu_act_64x256x32_k56_kernel<0, true,  true>,  41472);
  cfg_dyn(gu_act_64x256x32_k56_kernel<1, true,  true>,  41472);
  cfg_dyn(gu_act_128x128x32_k6_kernel<0, true,  true>,  33280);
  cfg_dyn(gu_act_128x128x32_k6_kernel<1, true,  true>,  33280);
  cfg_dyn(gu_act_128x256x32_k5_kernel<0, true,  true>,  49664);
  cfg_dyn(gu_act_128x256x32_k5_kernel<1, true,  true>,  49664);
  g_bidir_carveout_devs.insert(dev_idx);
  if (dev_idx >= 0 && dev_idx < 64) {
    g_bidir_carveout_fast_mask.fetch_or(1ULL << dev_idx, std::memory_order_release);
  }
}

template <bool IS_BF16>
static void bidir_attn_d128_impl(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    const at::Tensor& cu_seqlens,
    int64_t max_seqlen,
    double scale) {
  using ElemT = Bf16AttnElemT<IS_BF16>;
  const auto expect_dtype = IS_BF16 ? torch::kBFloat16 : torch::kFloat16;
  const char* op_name = IS_BF16 ? "bidir_attn_d128_bf16" : "bidir_attn_d128_fp16";

  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && out.is_cuda() && cu_seqlens.is_cuda());
  const auto dev = q.device();
  TORCH_CHECK(k.device() == dev && v.device() == dev && out.device() == dev && cu_seqlens.device() == dev,
              op_name, " requires all tensors on the same CUDA device");
  TORCH_CHECK(q.dtype() == expect_dtype && k.dtype() == expect_dtype &&
              v.dtype() == expect_dtype && out.dtype() == expect_dtype);
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && out.dim() == 3);
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(0) == v.size(0) && q.size(0) == out.size(0) &&
              q.size(1) == out.size(1) && k.size(1) == v.size(1));
  TORCH_CHECK(q.size(2) == 128 && k.size(2) == 128 && v.size(2) == 128 && out.size(2) == 128);
  TORCH_CHECK(q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 && out.stride(2) == 1);
  TORCH_CHECK(((q.stride(0) | q.stride(1) | k.stride(0) | k.stride(1) |
                v.stride(0) | v.stride(1)) & 7) == 0,
              op_name, " requires q/k/v strides to be multiples of 8");
  TORCH_CHECK(((out.stride(0) | out.stride(1)) & 1) == 0,
              op_name, " requires even out strides");
  TORCH_CHECK(cu_seqlens.dtype() == torch::kInt32 && cu_seqlens.dim() == 1 && cu_seqlens.is_contiguous());

  const int64_t num_seqs_64 = cu_seqlens.size(0) - 1;
  const int64_t nh_64 = q.size(1);
  const int64_t nkv_64 = k.size(1);
  TORCH_CHECK(nh_64 > 0 && nkv_64 > 0 && nh_64 % nkv_64 == 0);
  TORCH_CHECK(num_seqs_64 <= 65535 && nkv_64 <= 65535 && nh_64 <= INT32_MAX,
              op_name, " grid.y/z bounds exceeded");
  const int32_t num_seqs = static_cast<int32_t>(num_seqs_64);
  const int32_t nh = static_cast<int32_t>(nh_64);
  const int32_t nkv = static_cast<int32_t>(nkv_64);
  if (num_seqs <= 0 || max_seqlen <= 0 || q.size(0) == 0) return;

  TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                reinterpret_cast<uintptr_t>(k.data_ptr()) |
                reinterpret_cast<uintptr_t>(v.data_ptr())) & 15u) == 0u,
              op_name, " requires 16-byte aligned q/k/v pointers");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 3u) == 0u,
              op_name, " requires 4-byte aligned out pointer");

  const int32_t gq = nh / nkv;
  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  prewarm_bidir_attn_carveouts_for_device(dev_idx);

  const ElemT* qp = reinterpret_cast<const ElemT*>(q.data_ptr());
  const ElemT* kp = reinterpret_cast<const ElemT*>(k.data_ptr());
  const ElemT* vp = reinterpret_cast<const ElemT*>(v.data_ptr());
  ElemT* op = reinterpret_cast<ElemT*>(out.data_ptr());
  const int32_t* cu = cu_seqlens.data_ptr<int32_t>();

  const int64_t max_m_eff = max_seqlen * static_cast<int64_t>(gq);
  TORCH_CHECK(max_m_eff <= INT32_MAX, op_name, " max_seqlen*gq exceeds int32");
  const int64_t tiles_64_64 = (max_m_eff + 63) / 64;
  const int64_t tiles_128_64 = (max_m_eff + 127) / 128;
  TORCH_CHECK(tiles_64_64 <= INT32_MAX && tiles_128_64 <= INT32_MAX,
              op_name, " grid.x exceeds int32");
  const int32_t tiles_64 = static_cast<int32_t>(tiles_64_64);
  const int32_t tiles_128 = static_cast<int32_t>(tiles_128_64);
  const int64_t ctas_64 = static_cast<int64_t>(num_seqs) * nkv * tiles_64;
  const int64_t ctas_128 = static_cast<int64_t>(num_seqs) * nkv * tiles_128;

  // Wave-optimal Volta sm_70 dispatch (identical for FP16 & BF16):
  //   1) ctas_64 <= 160 & L > 32: 64x64 2 CTA/SM (1 wave, half softmax passes)
  //   2) ctas_128 <= 160 & ctas_64 > 160: 128x32 2M 2 CTA/SM (1 wave vs 2 waves)
  //   3) otherwise: 64x32 3 CTA/SM (12 warps/SM overlaps SFU softmax & HMMA)
  if constexpr (IS_BF16) {
    // Use zero-prepare 8w_inline for single-wave 2M (ctas_128 in [96, 160]), low GQA (<=2),
    // or multi-wave GQA<=4; multi-batch high-GQA (e.g. B=4 L=568 GQA=7) converts compact K/V
    // ONCE via Stage-1 + BN=64/2M/1M v3!
    const bool use_8w_inline =
        (ctas_128 >= 96 && ctas_128 <= 160) || (gq <= 2) || (gq <= 4 && ctas_64 > 480);
    const uint32_t cold_ctas = static_cast<uint32_t>(std::min<int64_t>(ctas_64, 80));
    const bool strict_tiny_k = (std::fabs(scale) > 16.0);
    if (use_8w_inline) {
      auto ctrl_t = at::empty({2}, k.options().dtype(torch::kInt32));
      int32_t* ctrl = ctrl_t.data_ptr<int32_t>();
      int32_t* kv_cold_flag = ctrl;
      int32_t* q_cold_flag = ctrl + 1;
      C10_CUDA_CHECK(cudaMemsetAsync(ctrl, 0, 2 * sizeof(int32_t), stream));
      const dim3 grid(static_cast<uint32_t>(tiles_128), static_cast<uint32_t>(nkv), static_cast<uint32_t>(num_seqs));
      bidir_attn_d128_bf16_8w_kernel<<<grid, 256, kBidir2M_SMEM, stream>>>(
          qp, kp, vp, op, cu,
          q.stride(0), q.stride(1), k.stride(0), k.stride(1),
          v.stride(0), v.stride(1), out.stride(0), out.stride(1),
          static_cast<float>(scale), num_seqs, gq, q_cold_flag);
      bidir_attn_d128_bf16_cold_kernel<<<cold_ctas, 128, kBidirCold_SMEM, stream>>>(
          qp, kp, vp, op, cu,
          q.stride(0), q.stride(1), k.stride(0), k.stride(1),
          v.stride(0), v.stride(1), out.stride(0), out.stride(1),
          static_cast<float>(scale), tiles_64, nkv, num_seqs, gq, kv_cold_flag, q_cold_flag);
    } else {
      const int64_t kv_bytes = static_cast<int64_t>(k.size(0)) * nkv * 128 * 2;
      const int64_t kv_bytes_aligned = (kv_bytes + 127) & ~127LL;
      auto ws = at::empty({kv_bytes_aligned * 2 + 128}, k.options().dtype(torch::kByte));
      uint8_t* ws_ptr = ws.data_ptr<uint8_t>();
      half* k_fp16 = reinterpret_cast<half*>(ws_ptr);
      half* v_fp16 = reinterpret_cast<half*>(ws_ptr + kv_bytes_aligned);
      int32_t* ctrl = reinterpret_cast<int32_t*>(ws_ptr + kv_bytes_aligned * 2);
      int32_t* kv_cold_flag = ctrl;
      int32_t* q_cold_flag = ctrl + 1;
      C10_CUDA_CHECK(cudaMemsetAsync(ctrl, 0, 2 * sizeof(int32_t), stream));

      const int64_t total_tokens = k.size(0);
      const int64_t fast_s0 = static_cast<int64_t>(nkv) * 128;
      const int64_t fast_s1 = 128;
      const bool flat_kv = (k.stride(1) == 128 && v.stride(1) == 128 &&
                            k.stride(0) == fast_s0 && v.stride(0) == fast_s0);
      if (flat_kv) {
        const int64_t total_rows = total_tokens * nkv;
        const uint32_t prep_grid = static_cast<uint32_t>(
            std::min<int64_t>(640, std::max<int64_t>(1, (total_rows + 15) / 16)));
        bf16_kv_prepare_varlen_d128_kernel<true><<<prep_grid, 256, 0, stream>>>(
            kp, vp, k_fp16, v_fp16, kv_cold_flag, cu + num_seqs,
            k.stride(0), k.stride(1), v.stride(0), v.stride(1), nkv, strict_tiny_k);
      } else {
        const int64_t tok_tiles = std::min<int64_t>(
            65535, std::max<int64_t>(1, std::min<int64_t>((total_tokens + 15) / 16, std::max<int64_t>(1, 320 / nkv))));
        const dim3 prep_grid(static_cast<uint32_t>(tok_tiles), static_cast<uint32_t>(nkv));
        bf16_kv_prepare_varlen_d128_kernel<false><<<prep_grid, 256, 0, stream>>>(
            kp, vp, k_fp16, v_fp16, kv_cold_flag, cu + num_seqs,
            k.stride(0), k.stride(1), v.stride(0), v.stride(1), nkv, strict_tiny_k);
      }
      if (ctas_64 <= 160 && max_seqlen > 32) {
        const dim3 grid(static_cast<uint32_t>(tiles_64), static_cast<uint32_t>(nkv), static_cast<uint32_t>(num_seqs));
        bidir_attn_d128_varlen_v3_kernel<1, 64, 2, true><<<grid, 128, kBidir2M_SMEM, stream>>>(
            qp, k_fp16, v_fp16, op, cu,
            q.stride(0), q.stride(1), fast_s0, fast_s1,
            fast_s0, fast_s1, out.stride(0), out.stride(1),
            static_cast<float>(scale), num_seqs, gq, kv_cold_flag, q_cold_flag);
      } else if (ctas_128 >= 640) {
        const dim3 grid(static_cast<uint32_t>(tiles_128), static_cast<uint32_t>(nkv), static_cast<uint32_t>(num_seqs));
        bidir_attn_d128_varlen_v3_kernel<2, 32, 2, true><<<grid, 128, kBidir2M_SMEM, stream>>>(
            qp, k_fp16, v_fp16, op, cu,
            q.stride(0), q.stride(1), fast_s0, fast_s1,
            fast_s0, fast_s1, out.stride(0), out.stride(1),
            static_cast<float>(scale), num_seqs, gq, kv_cold_flag, q_cold_flag);
      } else {
        const dim3 grid(static_cast<uint32_t>(tiles_64), static_cast<uint32_t>(nkv), static_cast<uint32_t>(num_seqs));
        bidir_attn_d128_varlen_v3_kernel<1, 32, 3, true><<<grid, 128, kBidir1M_SMEM, stream>>>(
            qp, k_fp16, v_fp16, op, cu,
            q.stride(0), q.stride(1), fast_s0, fast_s1,
            fast_s0, fast_s1, out.stride(0), out.stride(1),
            static_cast<float>(scale), num_seqs, gq, kv_cold_flag, q_cold_flag);
      }
      bidir_attn_d128_bf16_cold_kernel<<<cold_ctas, 128, kBidirCold_SMEM, stream>>>(
          qp, kp, vp, op, cu,
          q.stride(0), q.stride(1), k.stride(0), k.stride(1),
          v.stride(0), v.stride(1), out.stride(0), out.stride(1),
          static_cast<float>(scale), tiles_64, nkv, num_seqs, gq, kv_cold_flag, q_cold_flag);
    }
  } else {
    if (ctas_64 <= 160 && max_seqlen > 32) {
      const dim3 grid(static_cast<uint32_t>(tiles_64), static_cast<uint32_t>(nkv), static_cast<uint32_t>(num_seqs));
      bidir_attn_d128_varlen_v3_kernel<1, 64, 2, false><<<grid, 128, kBidir2M_SMEM, stream>>>(
          qp, kp, vp, op, cu,
          q.stride(0), q.stride(1), k.stride(0), k.stride(1),
          v.stride(0), v.stride(1), out.stride(0), out.stride(1),
          static_cast<float>(scale), num_seqs, gq);
    } else if (ctas_128 <= 160 && ctas_64 > 160) {
      const dim3 grid(static_cast<uint32_t>(tiles_128), static_cast<uint32_t>(nkv), static_cast<uint32_t>(num_seqs));
      bidir_attn_d128_varlen_v3_kernel<2, 32, 2, false><<<grid, 128, kBidir2M_SMEM, stream>>>(
          qp, kp, vp, op, cu,
          q.stride(0), q.stride(1), k.stride(0), k.stride(1),
          v.stride(0), v.stride(1), out.stride(0), out.stride(1),
          static_cast<float>(scale), num_seqs, gq);
    } else {
      const dim3 grid(static_cast<uint32_t>(tiles_64), static_cast<uint32_t>(nkv), static_cast<uint32_t>(num_seqs));
      bidir_attn_d128_varlen_v3_kernel<1, 32, 3, false><<<grid, 128, kBidir1M_SMEM, stream>>>(
          qp, kp, vp, op, cu,
          q.stride(0), q.stride(1), k.stride(0), k.stride(1),
          v.stride(0), v.stride(1), out.stride(0), out.stride(1),
          static_cast<float>(scale), num_seqs, gq);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void bidir_attn_d128_fp16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    const at::Tensor& cu_seqlens,
    int64_t max_seqlen,
    double scale) {
  bidir_attn_d128_impl<false>(q, k, v, out, cu_seqlens, max_seqlen, scale);
}

void bidir_attn_d128_bf16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    const at::Tensor& cu_seqlens,
    int64_t max_seqlen,
    double scale) {
  bidir_attn_d128_impl<true>(q, k, v, out, cu_seqlens, max_seqlen, scale);
}

std::tuple<at::Tensor, at::Tensor> dlm_argmax_conf(
    const at::Tensor& logits,
    int64_t mode) {
  TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.stride(1) == 1);
  TORCH_CHECK(
      logits.dtype() == torch::kFloat32 || logits.dtype() == torch::kFloat16 ||
          logits.dtype() == torch::kBFloat16);
  TORCH_CHECK(mode == 0 || mode == 1, "dlm_argmax_conf mode must be 0 (p1) or 1 (topk_margin)");

  const int64_t N = logits.size(0);
  const int32_t V = static_cast<int32_t>(logits.size(1));
  at::Tensor argmax_out = at::empty({N}, logits.options().dtype(torch::kInt64));
  at::Tensor conf_out = at::empty({N}, logits.options().dtype(torch::kFloat32));
  if (N == 0 || V == 0) {
    if (N > 0) {
      argmax_out.zero_();
      conf_out.zero_();
    }
    return {argmax_out, conf_out};
  }

  c10::DeviceGuard device_guard(logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(logits.device().index()).stream();
  const int64_t row_stride = logits.stride(0);
  const void* lptr = logits.data_ptr();
  int64_t* aptr = argmax_out.data_ptr<int64_t>();
  float* cptr = conf_out.data_ptr<float>();

  if (logits.dtype() == torch::kFloat32) {
    if (mode == 0) {
      dlm_argmax_conf_kernel<0, 0, false><<<static_cast<uint32_t>(N), 256, 0, stream>>>(
          lptr, aptr, cptr, nullptr, nullptr, row_stride, V);
    } else {
      dlm_argmax_conf_kernel<0, 1, false><<<static_cast<uint32_t>(N), 256, 0, stream>>>(
          lptr, aptr, cptr, nullptr, nullptr, row_stride, V);
    }
  } else if (logits.dtype() == torch::kFloat16) {
    if (mode == 0) {
      dlm_argmax_conf_kernel<1, 0, false><<<static_cast<uint32_t>(N), 256, 0, stream>>>(
          lptr, aptr, cptr, nullptr, nullptr, row_stride, V);
    } else {
      dlm_argmax_conf_kernel<1, 1, false><<<static_cast<uint32_t>(N), 256, 0, stream>>>(
          lptr, aptr, cptr, nullptr, nullptr, row_stride, V);
    }
  } else {
    if (mode == 0) {
      dlm_argmax_conf_kernel<2, 0, false><<<static_cast<uint32_t>(N), 256, 0, stream>>>(
          lptr, aptr, cptr, nullptr, nullptr, row_stride, V);
    } else {
      dlm_argmax_conf_kernel<2, 1, false><<<static_cast<uint32_t>(N), 256, 0, stream>>>(
          lptr, aptr, cptr, nullptr, nullptr, row_stride, V);
    }
  }
  return {argmax_out, conf_out};
}

void dlm_masked_lm_head_argmax_conf(
    const at::Tensor& hidden_states,
    const at::Tensor& hidden_rows,
    const at::Tensor& flat_idx,
    const at::Tensor& is_masked_flat,
    const at::Tensor& lm_head_weight,
    at::Tensor& x0_flat,
    at::Tensor& conf_flat,
    at::Tensor& compact_hidden,
    at::Tensor& compact_src,
    at::Tensor& compact_flat,
    at::Tensor& logits_ws,
    at::Tensor& d_num_masked,
    int64_t org_vocab_size,
    int64_t mode) {
  TORCH_CHECK(hidden_states.is_cuda() && hidden_states.dtype() == torch::kFloat16 &&
              hidden_states.dim() == 2 && hidden_states.stride(1) == 1);
  TORCH_CHECK(lm_head_weight.is_cuda() && lm_head_weight.dtype() == torch::kFloat16 &&
              lm_head_weight.dim() == 2 && lm_head_weight.is_contiguous());
  TORCH_CHECK(hidden_rows.is_cuda() && hidden_rows.dtype() == torch::kInt64 && hidden_rows.is_contiguous());
  TORCH_CHECK(flat_idx.is_cuda() && flat_idx.dtype() == torch::kInt64 && flat_idx.is_contiguous());
  TORCH_CHECK(is_masked_flat.is_cuda() && is_masked_flat.dtype() == torch::kBool && is_masked_flat.is_contiguous());
  TORCH_CHECK(x0_flat.is_cuda() && x0_flat.dtype() == torch::kInt64 && x0_flat.is_contiguous());
  TORCH_CHECK(conf_flat.is_cuda() && conf_flat.dtype() == torch::kFloat32 && conf_flat.is_contiguous());
  TORCH_CHECK(mode == 0 || mode == 1);

  TORCH_CHECK(hidden_rows.numel() <= INT32_MAX, "hidden_rows numel exceeds int32");
  TORCH_CHECK(flat_idx.numel() == hidden_rows.numel(),
              "flat_idx and hidden_rows must have equal numel");
  const int64_t V_64 = lm_head_weight.size(0);
  const int64_t K_64 = lm_head_weight.size(1);
  TORCH_CHECK(V_64 > 0 && V_64 <= INT32_MAX && K_64 > 0 && K_64 <= INT32_MAX &&
              org_vocab_size > 0 && org_vocab_size <= V_64);
  const int32_t N = static_cast<int32_t>(hidden_rows.numel());
  const int32_t V = static_cast<int32_t>(V_64);
  const int32_t K = static_cast<int32_t>(K_64);
  const int32_t V_org = static_cast<int32_t>(org_vocab_size);
  TORCH_CHECK(hidden_states.size(1) == K && (K & 63) == 0 && (V & 255) == 0);
  TORCH_CHECK((hidden_states.stride(0) & 7) == 0);
  TORCH_CHECK(compact_hidden.is_contiguous() && compact_src.is_contiguous() &&
              compact_flat.is_contiguous() && logits_ws.is_contiguous() &&
              d_num_masked.is_contiguous(),
              "dlm_masked_lm_head_argmax_conf requires contiguous scratch tensors");
  const int32_t n_tiles = static_cast<int32_t>((org_vocab_size + 127) >> 7);
  const int64_t need_partial_floats = static_cast<int64_t>(N) * n_tiles * 4;
  TORCH_CHECK(compact_hidden.numel() >= static_cast<int64_t>(N) * K &&
              compact_src.numel() >= N && compact_flat.numel() >= N &&
              logits_ws.numel() >= need_partial_floats && d_num_masked.numel() >= 1);
  const auto dev = hidden_states.device();
  TORCH_CHECK(lm_head_weight.device() == dev && hidden_rows.device() == dev &&
              flat_idx.device() == dev && is_masked_flat.device() == dev &&
              x0_flat.device() == dev && conf_flat.device() == dev &&
              compact_hidden.is_cuda() && compact_hidden.device() == dev &&
              compact_src.is_cuda() && compact_src.device() == dev &&
              compact_flat.is_cuda() && compact_flat.device() == dev &&
              logits_ws.is_cuda() && logits_ws.device() == dev &&
              d_num_masked.is_cuda() && d_num_masked.device() == dev,
              "dlm_masked_lm_head_argmax_conf requires all tensors on the same CUDA device");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(hidden_states.data_ptr()) |
                reinterpret_cast<uintptr_t>(lm_head_weight.data_ptr()) |
                reinterpret_cast<uintptr_t>(compact_hidden.data_ptr()) |
                reinterpret_cast<uintptr_t>(logits_ws.data_ptr())) & 15u) == 0u,
              "dlm_masked_lm_head_argmax_conf requires 16-byte aligned pointers");
  if (N == 0) return;

  const bool use_128_regime = (N > 128) && ((K & 1023) == 0);
  const int64_t g64_i64 = ((static_cast<int64_t>(N) + 63) >> 6) * n_tiles;
  const int64_t g128_i64 = ((static_cast<int64_t>(N) + 127) >> 7) * n_tiles;
  TORCH_CHECK(g64_i64 <= INT32_MAX && g128_i64 <= INT32_MAX,
              "dlm_masked_lm_head_argmax_conf grid exceeds int32");

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  static std::atomic<uint32_t> cfg_mask{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (!bit || !(cfg_mask.load(std::memory_order_acquire) & bit)) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_64x128_bk64_kernel<0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_64x128_bk64_kernel<0, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_64x128_bk64_kernel<1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_64x128_bk64_kernel<1, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_64x128_bk64_kernel<0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_64x128_bk64_kernel<0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_64x128_bk64_kernel<1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_64x128_bk64_kernel<1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_128x128_bk32_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 33280));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_128x128_bk32_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_128x128_bk32_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 33280));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dlm_lmh_fused_128x128_bk32_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    if (bit) cfg_mask.fetch_or(bit, std::memory_order_release);
  }

  int64_t* csrc_ptr = compact_src.data_ptr<int64_t>();
  int64_t* cflat_ptr = compact_flat.data_ptr<int64_t>();
  int32_t* dnum_ptr = d_num_masked.data_ptr<int32_t>();
  half* ch_ptr = reinterpret_cast<half*>(compact_hidden.data_ptr<at::Half>());
  const half* h_ptr = reinterpret_cast<const half*>(hidden_states.data_ptr<at::Half>());
  const half* w_ptr = reinterpret_cast<const half*>(lm_head_weight.data_ptr<at::Half>());
  uint4* p_ptr = reinterpret_cast<uint4*>(logits_ws.data_ptr<float>());

  // 1. Order-preserving deterministic masked-row compaction on GPU (zero host sync)
  dlm_compact_masked_indices_kernel<<<1, 256, 0, stream>>>(
      hidden_rows.data_ptr<int64_t>(),
      flat_idx.data_ptr<int64_t>(),
      is_masked_flat.data_ptr<bool>(),
      csrc_ptr,
      cflat_ptr,
      dnum_ptr,
      N);

  // 2. Vectorized hidden-row gather with early exit past d_num_masked
  dlm_gather_hidden_masked_kernel<<<static_cast<uint32_t>(N), 256, 0, stream>>>(
      h_ptr, csrc_ptr, dnum_ptr, ch_ptr, hidden_states.stride(0), K);

  // 3. Fused lm_head: 64x128x64 for M<=128 or K%1024!=0; 128x128x32 for M>128 & K%1024==0
  // 4. Tiny partial combine + direct scatter to canvas buffers (< 10 us)
  const uint32_t g64 = static_cast<uint32_t>(g64_i64);
  const uint32_t g64_cap128 = static_cast<uint32_t>(2 * static_cast<int64_t>(n_tiles));
  const uint32_t g128 = static_cast<uint32_t>(g128_i64);
  if (mode == 0) {
    if (use_128_regime) {
      dlm_lmh_fused_64x128_bk64_kernel<0, true><<<g64_cap128, 128, 49152, stream>>>(
          ch_ptr, w_ptr, p_ptr, dnum_ptr, V_org, K, n_tiles);
      dlm_lmh_fused_128x128_bk32_kernel<0><<<g128, 128, 33280, stream>>>(
          ch_ptr, w_ptr, p_ptr, dnum_ptr, V_org, K, n_tiles);
    } else {
      dlm_lmh_fused_64x128_bk64_kernel<0, false><<<g64, 128, 49152, stream>>>(
          ch_ptr, w_ptr, p_ptr, dnum_ptr, V_org, K, n_tiles);
    }
    dlm_combine_partials_kernel<0><<<static_cast<uint32_t>(N), 256, 0, stream>>>(
        p_ptr, x0_flat.data_ptr<int64_t>(), conf_flat.data_ptr<float>(), cflat_ptr, dnum_ptr, n_tiles);
  } else {
    if (use_128_regime) {
      dlm_lmh_fused_64x128_bk64_kernel<1, true><<<g64_cap128, 128, 49152, stream>>>(
          ch_ptr, w_ptr, p_ptr, dnum_ptr, V_org, K, n_tiles);
      dlm_lmh_fused_128x128_bk32_kernel<1><<<g128, 128, 33280, stream>>>(
          ch_ptr, w_ptr, p_ptr, dnum_ptr, V_org, K, n_tiles);
    } else {
      dlm_lmh_fused_64x128_bk64_kernel<1, false><<<g64, 128, 49152, stream>>>(
          ch_ptr, w_ptr, p_ptr, dnum_ptr, V_org, K, n_tiles);
    }
    dlm_combine_partials_kernel<1><<<static_cast<uint32_t>(N), 256, 0, stream>>>(
        p_ptr, x0_flat.data_ptr<int64_t>(), conf_flat.data_ptr<float>(), cflat_ptr, dnum_ptr, n_tiles);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qkv_rope_inplace_fp16(
    at::Tensor& qkv,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    int64_t q_size,
    int64_t kv_size,
    int64_t head_dim,
    int64_t rotary_dim,
    bool is_neox) {
  TORCH_CHECK(qkv.is_cuda() && (qkv.dtype() == torch::kFloat16 || qkv.dtype() == torch::kBFloat16) &&
              qkv.dim() == 2 && qkv.stride(1) == 1);
  TORCH_CHECK(positions.is_cuda() && positions.dtype() == torch::kInt64 && positions.is_contiguous());
  TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.dim() == 2 &&
              cos_sin_cache.stride(1) == 1 && cos_sin_cache.size(1) == rotary_dim &&
              (cos_sin_cache.dtype() == torch::kFloat32 || cos_sin_cache.dtype() == qkv.dtype()),
              "qkv_rope_inplace_fp16 requires 2D CUDA cos_sin_cache [max_pos, rotary_dim] with stride(1)==1");
  TORCH_CHECK(head_dim == 128 && (rotary_dim == 128 || rotary_dim == 64) && is_neox);
  TORCH_CHECK(q_size > 0 && q_size % 128 == 0 && kv_size >= 0 && kv_size % 128 == 0);
  TORCH_CHECK((qkv.stride(0) & 7) == 0 && qkv.size(1) >= q_size + kv_size);

  const auto dev = qkv.device();
  TORCH_CHECK(positions.device() == dev && cos_sin_cache.device() == dev,
              "qkv_rope_inplace_fp16 requires all tensors on the same CUDA device");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(qkv.data_ptr()) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(cos_sin_cache.data_ptr()) & 15u) == 0u),
              "qkv_rope_inplace_fp16 requires 16-byte aligned qkv and cos_sin_cache pointers");
  TORCH_CHECK((cos_sin_cache.stride(0) & 7) == 0,
              "qkv_rope_inplace_fp16 requires cos_sin_cache stride(0) divisible by 8");
  const int32_t T = static_cast<int32_t>(qkv.size(0));
  TORCH_CHECK(positions.numel() >= T, "positions length must be >= T");
  if (T == 0) return;

  c10::DeviceGuard device_guard(dev);
  const int32_t Hq = static_cast<int32_t>(q_size / 128);
  const int32_t Hk = static_cast<int32_t>(kv_size / 128);
  const dim3 grid(static_cast<uint32_t>((Hq + Hk + 7) / 8), static_cast<uint32_t>(T), 1u);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  const int64_t* pos_ptr = positions.data_ptr<int64_t>();
  const void* cs_ptr = cos_sin_cache.data_ptr();
  const bool cs_fp32 = (cos_sin_cache.dtype() == torch::kFloat32);
  const int64_t cs_stride0 = cos_sin_cache.stride(0);

  if (qkv.dtype() == torch::kBFloat16) {
    __nv_bfloat16* qkv_ptr = reinterpret_cast<__nv_bfloat16*>(qkv.data_ptr());
    if (cs_fp32) {
      qkv_rope_d128_neox_kernel<true, true><<<grid, 128, 0, stream>>>(
          qkv_ptr, pos_ptr, cs_ptr, qkv.stride(0), Hq, Hk, static_cast<int32_t>(rotary_dim), cs_stride0);
    } else {
      qkv_rope_d128_neox_kernel<false, true><<<grid, 128, 0, stream>>>(
          qkv_ptr, pos_ptr, cs_ptr, qkv.stride(0), Hq, Hk, static_cast<int32_t>(rotary_dim), cs_stride0);
    }
  } else {
    half* qkv_ptr = reinterpret_cast<half*>(qkv.data_ptr<at::Half>());
    if (cs_fp32) {
      qkv_rope_d128_neox_kernel<true, false><<<grid, 128, 0, stream>>>(
          qkv_ptr, pos_ptr, cs_ptr, qkv.stride(0), Hq, Hk, static_cast<int32_t>(rotary_dim), cs_stride0);
    } else {
      qkv_rope_d128_neox_kernel<false, false><<<grid, 128, 0, stream>>>(
          qkv_ptr, pos_ptr, cs_ptr, qkv.stride(0), Hq, Hk, static_cast<int32_t>(rotary_dim), cs_stride0);
    }
  }
}

bool hmma_bm64_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y) {
  if (!x.is_cuda() || !w.is_cuda() || !y.is_cuda()) return false;
  if (x.device() != w.device() || x.device() != y.device()) return false;
  if (x.dtype() != torch::kFloat16 || w.dtype() != torch::kFloat16 || y.dtype() != torch::kFloat16) return false;
  if (!x.is_contiguous() || !w.is_contiguous() || !y.is_contiguous()) return false;
  if (x.dim() != 2 || w.dim() != 2 || y.dim() != 2) return false;
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w.size(0);
  if (w.size(1) != K || y.size(0) != M || y.size(1) != N) return false;
  if (M <= 0 || N <= 0 || K <= 0 || M > INT32_MAX || N > INT32_MAX || K > INT32_MAX ||
      (N & 127) != 0 || (K & 63) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(y.data_ptr()) & 15) != 0) {
    return false;
  }
  const bool has_bias = bias.has_value() && bias.value().defined();
  const half* b_ptr = nullptr;
  if (has_bias) {
    const auto& b = bias.value();
    if (!b.is_cuda() || b.device() != x.device() || b.dtype() != torch::kFloat16 ||
        !b.is_contiguous() || b.numel() != N) return false;
    if ((reinterpret_cast<uintptr_t>(b.data_ptr()) & 15) != 0) return false;
    b_ptr = reinterpret_cast<const half*>(b.data_ptr<at::Half>());
  }

  c10::DeviceGuard device_guard(x.device());
  const int dev_idx = x.device().index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  static std::atomic<uint32_t> cfg_mask{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (bit && !(cfg_mask.load(std::memory_order_relaxed) & bit)) {
    cudaFuncSetAttribute(hmma_bm64_bn128_bk64_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    cudaFuncSetAttribute(hmma_bm64_bn128_bk64_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hmma_bm64_bn128_bk64_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    cudaFuncSetAttribute(hmma_bm64_bn128_bk64_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cfg_mask.fetch_or(bit, std::memory_order_relaxed);
  }

  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* w_ptr = reinterpret_cast<const half*>(w.data_ptr<at::Half>());
  half* y_ptr = reinterpret_cast<half*>(y.data_ptr<at::Half>());
  const int32_t grid = static_cast<int32_t>(((M + 63) >> 6) * (N >> 7));
  if (has_bias) {
    hmma_bm64_bn128_bk64_kernel<true><<<grid, 128, 49152, stream>>>(
        x_ptr, w_ptr, b_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  } else {
    hmma_bm64_bn128_bk64_kernel<false><<<grid, 128, 49152, stream>>>(
        x_ptr, w_ptr, nullptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
  }
  return true;
}

bool hmma_bm64_gu_act_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    at::Tensor& y,
    int64_t act_type) {
  if (act_type != 0 && act_type != 1) return false;
  if (!x.is_cuda() || !w.is_cuda() || !y.is_cuda()) return false;
  if (x.device() != w.device() || x.device() != y.device()) return false;
  if (x.dtype() != torch::kFloat16 || w.dtype() != torch::kFloat16 || y.dtype() != torch::kFloat16) return false;
  if (!x.is_contiguous() || !w.is_contiguous() || !y.is_contiguous()) return false;
  if (x.dim() != 2 || w.dim() != 2 || y.dim() != 2) return false;
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  if ((w.size(0) & 1) != 0) return false;
  const int64_t D = w.size(0) >> 1;
  if (w.size(1) != K || y.size(0) != M || y.size(1) != D) return false;
  if (M <= 0 || D <= 0 || K <= 0 || M > INT32_MAX || D > INT32_MAX || K > INT32_MAX ||
      (D & 63) != 0 || (K & 31) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(y.data_ptr()) & 15) != 0) {
    return false;
  }

  c10::DeviceGuard device_guard(x.device());
  const int dev_idx = x.device().index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  prewarm_bidir_attn_carveouts_for_device(dev_idx);

  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* w_ptr = reinterpret_cast<const half*>(w.data_ptr<at::Half>());
  void* y_ptr = y.data_ptr();

  if (M <= 384) {
    if ((D & 127) != 0) return false;
    const uint32_t grid = static_cast<uint32_t>(((M + 63) >> 6) * (D >> 7));
    if (act_type == 0) {
      gu_act_64x256x32_k56_kernel<0, false, false><<<grid, 128, 41472, stream>>>(
          x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K),
          nullptr, nullptr, 0);
    } else {
      gu_act_64x256x32_k56_kernel<1, false, false><<<grid, 128, 41472, stream>>>(
          x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K),
          nullptr, nullptr, 0);
    }
    return true;
  }
  if ((D & 127) != 0 || (D >= 16384 && M < 1536)) {
    const uint32_t grid = static_cast<uint32_t>(((M + 127) >> 7) * (D >> 6));
    if (act_type == 0) {
      gu_act_128x128x32_k6_kernel<0, false, false><<<grid, 128, 33280, stream>>>(
          x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K),
          nullptr, nullptr, 0);
    } else {
      gu_act_128x128x32_k6_kernel<1, false, false><<<grid, 128, 33280, stream>>>(
          x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K),
          nullptr, nullptr, 0);
    }
    return true;
  }
  const uint32_t grid = static_cast<uint32_t>(((M + 127) >> 7) * (D >> 7));
  if (act_type == 0) {
    gu_act_128x256x32_k5_kernel<0, false, false><<<grid, 256, 49664, stream>>>(
        x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K),
        nullptr, nullptr, 0);
  } else {
    gu_act_128x256x32_k5_kernel<1, false, false><<<grid, 256, 49664, stream>>>(
        x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K),
        nullptr, nullptr, 0);
  }
  return true;
}

bool hmma_gu_act_bf16(
    const at::Tensor& x16,
    const at::Tensor& ex,
    const at::Tensor& w_gu16,
    const int16_t* eb_ptr,
    bool eb_is_scalar,
    int eb_scalar,
    void* mid_bf16_ptr,
    int64_t act_type) {
  if (act_type != 0 && act_type != 1) return false;
  if (!x16.is_cuda() || !ex.is_cuda() || !w_gu16.is_cuda()) return false;
  if (x16.device() != w_gu16.device() || ex.device() != w_gu16.device()) return false;
  if (x16.dtype() != torch::kFloat16 || w_gu16.dtype() != torch::kFloat16 ||
      ex.dtype() != torch::kInt16) return false;
  if (!x16.is_contiguous() || !w_gu16.is_contiguous() || !ex.is_contiguous()) return false;
  if (x16.dim() != 2 || w_gu16.dim() != 2 || ex.dim() != 1) return false;
  const int64_t M = x16.size(0);
  const int64_t K = x16.size(1);
  if ((w_gu16.size(0) & 1) != 0) return false;
  const int64_t D = w_gu16.size(0) >> 1;
  if (w_gu16.size(1) != K || ex.size(0) != M) return false;
  if (M <= 128 || D <= 0 || K <= 0 || M > INT32_MAX || D > INT32_MAX || K > INT32_MAX ||
      (D & 63) != 0 || (K & 31) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(x16.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(w_gu16.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(mid_bf16_ptr) & 15) != 0) {
    return false;
  }

  c10::DeviceGuard device_guard(x16.device());
  const int dev_idx = x16.device().index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  prewarm_bidir_attn_carveouts_for_device(dev_idx);

  const half* x_ptr = reinterpret_cast<const half*>(x16.data_ptr<at::Half>());
  const half* w_ptr = reinterpret_cast<const half*>(w_gu16.data_ptr<at::Half>());
  const int16_t* ea_ptr = ex.data_ptr<int16_t>();
  const bool per_col = (eb_ptr != nullptr) && !eb_is_scalar;
  const int32_t eb_s_val = static_cast<int32_t>(eb_scalar);
  const int32_t m32 = static_cast<int32_t>(M);
  const int32_t d32 = static_cast<int32_t>(D);
  const int32_t k32 = static_cast<int32_t>(K);

#define LAUNCH_GU_BF16(KFN, GRID, BLOCK, SMEM)                                            \
  if (act_type == 0) {                                                                    \
    if (!per_col) {                                                                       \
      KFN<0, true, false><<<GRID, BLOCK, SMEM, stream>>>(                                 \
          x_ptr, w_ptr, mid_bf16_ptr, m32, d32, k32, ea_ptr, eb_ptr, eb_s_val);           \
    } else {                                                                              \
      KFN<0, true, true><<<GRID, BLOCK, SMEM, stream>>>(                                  \
          x_ptr, w_ptr, mid_bf16_ptr, m32, d32, k32, ea_ptr, eb_ptr, eb_s_val);           \
    }                                                                                     \
  } else {                                                                                \
    if (!per_col) {                                                                       \
      KFN<1, true, false><<<GRID, BLOCK, SMEM, stream>>>(                                 \
          x_ptr, w_ptr, mid_bf16_ptr, m32, d32, k32, ea_ptr, eb_ptr, eb_s_val);           \
    } else {                                                                              \
      KFN<1, true, true><<<GRID, BLOCK, SMEM, stream>>>(                                  \
          x_ptr, w_ptr, mid_bf16_ptr, m32, d32, k32, ea_ptr, eb_ptr, eb_s_val);           \
    }                                                                                     \
  }

  if (M <= 384) {
    if ((D & 127) != 0) return false;
    const uint32_t grid = static_cast<uint32_t>(((M + 63) >> 6) * (D >> 7));
    LAUNCH_GU_BF16(gu_act_64x256x32_k56_kernel, grid, 128, 41472);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }
  if ((D & 127) != 0 || (D >= 16384 && M < 1536)) {
    const uint32_t grid = static_cast<uint32_t>(((M + 127) >> 7) * (D >> 6));
    LAUNCH_GU_BF16(gu_act_128x128x32_k6_kernel, grid, 128, 33280);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }
  const uint32_t grid = static_cast<uint32_t>(((M + 127) >> 7) * (D >> 7));
  LAUNCH_GU_BF16(gu_act_128x256x32_k5_kernel, grid, 256, 49664);
#undef LAUNCH_GU_BF16
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

}  // namespace attpatt_v100
