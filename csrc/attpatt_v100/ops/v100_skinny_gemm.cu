// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) V13 Native Volta HMMA.884 Skinny-GEMM (SK-First BK=128 + Direct Reg Epilogue)
// (M = 1..128, FP16 I/O, strict FP32 accumulation, bitwise deterministic, zero offline tables).
//
// Iteration 13 upgrades over V12:
//   1. SK-first scheduling in skinny_gemm_mma884_sk_kernel: overlaps Stream-K reductions with
//      DP tile execution instead of sitting at the tail (-8% to -18% across M=16/32/64!).
//   2. Added <16, 128> specialization (256t = 1x8 warps, 36 KiB SMEM, 100 regs, 0/0 spill, 821 GB/s).
//   3. Direct register-to-HBM epilogue for all !KSPLIT specs (<16,64>, <16,128>, <32,32>,
//      <32,128>, <64,128>): eliminates 2 barriers + SMEM C staging on every output tile.
//   4. Replaced 2stage_bk64 + reduce_vec4 across all M=5..128 with single-launch BK=128 Stream-K
//      (-1.6 to -2.6 ms across Qwen3-8B, Qwen3.5-9B/4B, Gemma-4-E4B; zero split-K reduce launches!).
#include "format.cuh"
#include "kernels.cuh"
#include <torch/all.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <climits>
#include <mutex>
#include <stdint.h>
#include <type_traits>
#include <unordered_map>

namespace attpatt_v100 {

constexpr int SG_WARP = 32;
constexpr int64_t SG_LOCK_RESERVE = 512;
constexpr int SG_FUSED_LOCKS = 4096;
constexpr int SG_GU_SK_WS_FLOATS = 80 * 2 * 2 * 32 * 32;  // 1.25 MiB per-stream scratch for BM=32 Fused GateUp Stream-K
constexpr int64_t SG_AUTO_WS_FLOATS = SG_LOCK_RESERVE + 160LL * 2 * 64 * 128;

namespace {

struct SgStreamKey {
  int dev;
  uintptr_t stream;
  bool operator==(const SgStreamKey& o) const {
    return dev == o.dev && stream == o.stream;
  }
};

struct SgStreamKeyHash {
  size_t operator()(const SgStreamKey& k) const {
    return std::hash<uintptr_t>{}(k.stream) ^ (static_cast<size_t>(k.dev) * 0x9e3779b9u);
  }
};

struct SgStreamScratch {
  int32_t* locks = nullptr;
  float* gu_sk_ws = nullptr;
  float* skinny_ws = nullptr;
};

static std::mutex g_sg_scratch_mu;
static std::unordered_map<SgStreamKey, SgStreamScratch, SgStreamKeyHash> g_sg_stream_scratch;

static SgStreamScratch get_sg_stream_scratch(
    int dev_idx, cudaStream_t stream, bool need_gu_ws, bool need_skinny_ws = false) {
  const SgStreamKey key{dev_idx, reinterpret_cast<uintptr_t>(stream)};
  std::lock_guard<std::mutex> lk(g_sg_scratch_mu);
  auto& entry = g_sg_stream_scratch[key];
  if (entry.locks != nullptr && (!need_gu_ws || entry.gu_sk_ws != nullptr) &&
      (!need_skinny_ws || entry.skinny_ws != nullptr)) {
    return entry;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
    return entry;
  }
  if (entry.locks == nullptr) {
    int32_t* lptr = nullptr;
    if (cudaMalloc(&lptr, static_cast<size_t>(SG_FUSED_LOCKS) * sizeof(int32_t)) == cudaSuccess) {
      if (cudaMemsetAsync(lptr, 0, static_cast<size_t>(SG_FUSED_LOCKS) * sizeof(int32_t), stream) == cudaSuccess) {
        entry.locks = lptr;
      } else {
        cudaFree(lptr);
      }
    }
  }
  if (need_gu_ws && entry.gu_sk_ws == nullptr) {
    float* wptr = nullptr;
    if (cudaMalloc(&wptr, static_cast<size_t>(SG_GU_SK_WS_FLOATS) * sizeof(float)) == cudaSuccess) {
      entry.gu_sk_ws = wptr;
    }
  }
  if (need_skinny_ws && entry.skinny_ws == nullptr) {
    float* sptr = nullptr;
    const size_t bytes = static_cast<size_t>(SG_AUTO_WS_FLOATS) * sizeof(float);
    if (cudaMalloc(&sptr, bytes) == cudaSuccess) {
      if (cudaMemsetAsync(sptr, 0, bytes, stream) == cudaSuccess) {
        entry.skinny_ws = sptr;
      } else {
        cudaFree(sptr);
      }
    }
  }
  return entry;
}

}  // namespace

// Forward declarations of sibling ops in namespace attpatt_v100 for M > 32 fused MLP delegation.
bool prefill_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y);
at::Tensor fused_act_and_mul_fp16(const at::Tensor& x, int64_t act_type);
bool hmma_bm64_gu_act_fp16(
    const at::Tensor& x, const at::Tensor& w, at::Tensor& y, int64_t act_type);

__device__ __forceinline__ float sg_silu_f32(float g) {
  return g / (1.0f + expf(-g));
}

__device__ __forceinline__ float sg_gelu_tanh_f32(float g) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  return 0.5f * g * (1.0f + tanhf(kSqrt2OverPi * fmaf(0.044715f * g * g, g, g)));
}

template <int ACT_TYPE>
__device__ __forceinline__ float sg_act_f32(float g) {
  if constexpr (ACT_TYPE == 0) {
    return sg_silu_f32(g);
  } else {
    return sg_gelu_tanh_f32(g);
  }
}

__device__ __forceinline__ float sg_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float sg_dot8(const uint4& a, const uint4& b) {
  const half2* ha = reinterpret_cast<const half2*>(&a);
  const half2* hb = reinterpret_cast<const half2*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fa = __half22float2(ha[i]);
    const float2 fb = __half22float2(hb[i]);
    s = fmaf(fa.x, fb.x, s);
    s = fmaf(fa.y, fb.y, s);
  }
  return s;
}

__device__ __forceinline__ int sg_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
}

__device__ __forceinline__ void sg_mma_m8n8k4_rc(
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

// L2-coherent global load/store helpers for same-kernel cross-CTA Stream-K partial exchange.
__device__ __forceinline__ void st_cg_f4(float4* p, const float4& v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_cg_f2(float2* p, const float2& v) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};"
               :: "l"(p), "f"(v.x), "f"(v.y)
               : "memory");
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_cs_u4(uint4* p, const uint4& v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 sg_ld_cs_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

template <bool BF16_OUT>
using SgOutT = typename std::conditional<BF16_OUT, __nv_bfloat16, half>::type;

template <bool BF16_OUT, bool HAS_BIAS>
__device__ __forceinline__ SgOutT<BF16_OUT> sg_epi_scalar(
    float acc,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ ew_rows,
    int32_t ew_scalar,
    int32_t gm,
    int32_t gn) {
  if constexpr (BF16_OUT) {
    const int ew = (ew_rows != nullptr)
                       ? static_cast<int>(__ldg(ew_scalar ? ew_rows : (ew_rows + gn)))
                       : ew_scalar;
    const int e = static_cast<int>(__ldg(ea + gm)) + ew;
    float v = ldexpf(acc, e);
    if constexpr (HAS_BIAS) v += __bfloat162float(__ldg(bias + gn));
    return volta_bf16::core::f32_to_bf16_rn(v);
  } else {
    if constexpr (HAS_BIAS) acc += __half2float(__ldg(bias + gn));
    return __float2half_rn(acc);
  }
}

template <bool BF16_OUT, bool HAS_BIAS>
__device__ __forceinline__ uint32_t sg_epi_pair(
    float a0, float a1,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ ew_rows,
    int32_t ew_scalar,
    int32_t gm,
    int32_t gn) {
  if constexpr (BF16_OUT) {
    const int ea_m = static_cast<int>(__ldg(ea + gm));
    int ew0, ew1;
    if (ew_rows != nullptr) {
      if (ew_scalar) {
        ew0 = ew1 = static_cast<int>(__ldg(ew_rows));
      } else {
        ew0 = static_cast<int>(__ldg(ew_rows + gn));
        ew1 = static_cast<int>(__ldg(ew_rows + gn + 1));
      }
    } else {
      ew0 = ew1 = ew_scalar;
    }
    const int e0 = ea_m + ew0;
    const int e1 = ea_m + ew1;
    float v0 = ldexpf(a0, e0);
    float v1 = ldexpf(a1, e1);
    if constexpr (HAS_BIAS) {
      const uint32_t bb = __ldg(reinterpret_cast<const uint32_t*>(bias + gn));
      v0 += __uint_as_float((bb & 0xFFFFu) << 16);
      v1 += __uint_as_float(bb & 0xFFFF0000u);
    }
    return volta_bf16::core::f32x2_to_bf16x2_rn(v0, v1);
  } else {
    if constexpr (HAS_BIAS) {
      const float2 bf = __half22float2(__ldg(reinterpret_cast<const half2*>(bias + gn)));
      a0 += bf.x;
      a1 += bf.y;
    }
    const half2 h2 = __floats2half2_rn(a0, a1);
    return *reinterpret_cast<const uint32_t*>(&h2);
  }
}

template <bool BF16_OUT, bool HAS_BIAS>
__device__ __forceinline__ uint2 sg_epi_vec4(
    float a0, float a1, float a2, float a3,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ ew_rows,
    int32_t ew_scalar,
    int32_t gm,
    int32_t gn) {
  uint2 o;
  o.x = sg_epi_pair<BF16_OUT, HAS_BIAS>(a0, a1, bias, ea, ew_rows, ew_scalar, gm, gn);
  o.y = sg_epi_pair<BF16_OUT, HAS_BIAS>(a2, a3, bias, ea, ew_rows, ew_scalar, gm, gn + 2);
  return o;
}

// ---------------------------------------------------------------------------
// Regime 1a-1row: V14 Single-launch M = 1 wave-exact 1-row/CTA (256t = 8 warps/row,
//   2x K-unroll, ld.cs on W -> 4 CTAs/SM = 320 CTAs/wave, zero row-to-row partition camping,
//   zero workspace, zero split-K reduce launch, 100% bitwise deterministic!).
//   Optimal for N <= 8192 & K >= 4096 (810-855 GB/s across Qwen3-8B / Qwen3.5 / Gemma-4).
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(256, 4) skinny_gemm_m1_1row_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ y,
    int32_t N,
    int32_t K,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  const int nr = blockIdx.x;
  if (nr >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(x);
  const uint4* wr = reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(nr) * k_vecs;

  float acc = 0.0f;
  int kv = tid;
  for (; kv + 256 < k_vecs; kv += 512) {
    const uint4 x0 = __ldg(xu + kv);
    const uint4 x1 = __ldg(xu + kv + 256);
    const uint4 w0 = sg_ld_cs_u4(wr + kv);
    const uint4 w1 = sg_ld_cs_u4(wr + kv + 256);
    acc += sg_dot8(x0, w0) + sg_dot8(x1, w1);
  }
  for (; kv < k_vecs; kv += 256) {
    acc += sg_dot8(__ldg(xu + kv), sg_ld_cs_u4(wr + kv));
  }
  acc = sg_warp_sum(acc);
  __shared__ float s_w[8];
  if (lane == 0) s_w[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) {
      y[nr] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, 0, nr);
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 1a-small: Single-launch M = 1 small-N (N <= 512, K >= 1024), 8 warps/row
//   Zero workspace, zero split-K reduce launch, 100% bitwise deterministic!
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(256, 4) skinny_gemm_m1_smalln_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ y,
    int32_t N,
    int32_t K,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  const int nr = blockIdx.x;
  if (nr >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(x);
  const uint4* wr = reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(nr) * k_vecs;

  float acc = 0.0f;
  for (int kv = tid; kv < k_vecs; kv += 256) {
    acc += sg_dot8(__ldg(xu + kv), __ldg(wr + kv));
  }
  acc = sg_warp_sum(acc);
  __shared__ float s_w[8];
  if (lane == 0) s_w[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) {
      y[nr] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, 0, nr);
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 1a: M = 1 Zero-SMEM FMA (91-97% of 900 GB/s across all shapes)
// ---------------------------------------------------------------------------
template <int NW, int RPT, bool HAS_BIAS, bool SPLIT_K, bool BF16_OUT = false>
__global__ void __launch_bounds__(NW * SG_WARP, 4) skinny_gemm_m1_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ y,
    float* __restrict__ ws,
    int32_t N,
    int32_t K,
    int32_t k_vecs_per_split,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_base = (blockIdx.x * NW + warp) * RPT;
  if (n_base >= N) return;

  const int k_vecs = K >> 3;
  const int pid_k = blockIdx.y;
  const int kv0 = pid_k * k_vecs_per_split;
  const int kv1 = min(kv0 + k_vecs_per_split, k_vecs);
  if (kv0 >= kv1) return;

  float acc[RPT];
#pragma unroll
  for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  int kv = kv0 + lane;
  if constexpr (RPT == 1) {
    // 4x K-unroll (4 contiguous 16B loads = 4 KiB/warp in flight -> 820-882 GB/s across all shapes!)
    const int64_t row = static_cast<int64_t>(n_base) * k_vecs;
    for (; kv + 96 < kv1; kv += 128) {
      const uint4 xv0 = __ldg(x_u4 + kv);
      const uint4 xv1 = __ldg(x_u4 + kv + 32);
      const uint4 xv2 = __ldg(x_u4 + kv + 64);
      const uint4 xv3 = __ldg(x_u4 + kv + 96);
      const uint4 wv0 = sg_ld_cs_u4(w_u4 + row + kv);
      const uint4 wv1 = sg_ld_cs_u4(w_u4 + row + kv + 32);
      const uint4 wv2 = sg_ld_cs_u4(w_u4 + row + kv + 64);
      const uint4 wv3 = sg_ld_cs_u4(w_u4 + row + kv + 96);
      acc[0] += sg_dot8(xv0, wv0) + sg_dot8(xv1, wv1) + sg_dot8(xv2, wv2) + sg_dot8(xv3, wv3);
    }
    for (; kv < kv1; kv += 32) {
      acc[0] += sg_dot8(__ldg(x_u4 + kv), sg_ld_cs_u4(w_u4 + row + kv));
    }
  } else {
    for (; kv + 32 < kv1; kv += 64) {
      const uint4 xv0 = __ldg(x_u4 + kv);
      const uint4 xv1 = __ldg(x_u4 + kv + 32);
      uint4 w0[RPT], w1[RPT];
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int nr = n_base + r;
        const int64_t row = static_cast<int64_t>(nr) * k_vecs;
        w0[r] = (nr < N) ? sg_ld_cs_u4(w_u4 + row + kv) : make_uint4(0, 0, 0, 0);
        w1[r] = (nr < N) ? sg_ld_cs_u4(w_u4 + row + kv + 32) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int r = 0; r < RPT; ++r) acc[r] += sg_dot8(xv0, w0[r]) + sg_dot8(xv1, w1[r]);
    }
    if (kv < kv1) {
      const uint4 xv0 = __ldg(x_u4 + kv);
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int nr = n_base + r;
        if (nr < N) acc[r] += sg_dot8(xv0, sg_ld_cs_u4(w_u4 + static_cast<int64_t>(nr) * k_vecs + kv));
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RPT; ++r) {
    const int nr = n_base + r;
    if (nr < N) {
      const float v = sg_warp_sum(acc[r]);
      if (lane == 0) {
        if constexpr (!SPLIT_K) y[nr] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, 0, nr);
        else ws[static_cast<int64_t>(pid_k) * N + nr] = v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 1b: M = 2..4 SMEM-staged x FMA
// ---------------------------------------------------------------------------
template <int BM, int NW, int RPT, bool HAS_BIAS, bool SPLIT_K, bool BF16_OUT = false>
__global__ void __launch_bounds__(NW * SG_WARP, 4) skinny_gemm_m4_smem_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ y,
    float* __restrict__ ws,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t k_vecs_per_split,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_base = (blockIdx.x * NW + warp) * RPT;
  const int k_vecs = K >> 3;
  const int pid_k = blockIdx.y;
  const int kv0 = pid_k * k_vecs_per_split;
  const int kv1 = min(kv0 + k_vecs_per_split, k_vecs);
  if (kv0 >= kv1) return;

  constexpr int K_STEP = 32;
  __shared__ uint4 s_x[BM][K_STEP];

  float acc[RPT][BM];
#pragma unroll
  for (int r = 0; r < RPT; ++r) {
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;
  }

  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  for (int kv = kv0; kv < kv1; kv += K_STEP) {
    for (int m = warp; m < M; m += NW) {
      const uint4* xm = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);
      s_x[m][lane] = (kv + lane < kv1) ? __ldg(xm + kv + lane) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const int idx_k = kv + lane;
    if (idx_k < kv1 && n_base < N) {
      uint4 wreg[RPT];
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int nr = n_base + r;
        wreg[r] = (nr < N) ? __ldg(w_u4 + static_cast<int64_t>(nr) * k_vecs + idx_k) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const uint4 xv = s_x[m][lane];
#pragma unroll
          for (int r = 0; r < RPT; ++r) acc[r][m] += sg_dot8(xv, wreg[r]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < RPT; ++r) {
    const int nr = n_base + r;
    if (nr < N) {
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const float v = sg_warp_sum(acc[r][m]);
          if (lane == 0) {
            if constexpr (!SPLIT_K) y[static_cast<int64_t>(m) * N + nr] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, m, nr);
            else ws[(static_cast<int64_t>(pid_k) * M + m) * N + nr] = v;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 2: V13 Native Volta HMMA.884 Single-Launch SK-First Hybrid Stream-K (M = 5..128)
//   Specializations (all 0/0 register spills, zero SMEM padding, zero bank conflicts):
//     - BM=16, BN=64  (128t = 1x4 warps, 20 KiB, 4 CTAs/SM, direct reg epilogue)
//     - BM=16, BN=128 (256t = 1x8 warps, 36 KiB, 2 CTAs/SM, direct reg epilogue)
//     - BM=32, BN=32  (128t = 2x2 warps, 16 KiB, 4 CTAs/SM, direct reg epilogue)
//     - BM=32, BN=64  (256t = 2x2x2 K-split, 24 KiB, 2 CTAs/SM)
//     - BM=32, BN=128 (256t = 2x4 warps, 40 KiB, 2 CTAs/SM, direct reg epilogue)
//     - BM=64, BN=64  (256t = 2x2x2 K-split, 32 KiB, 2 CTAs/SM)
//     - BM=64, BN=128 (256t = 2x4 warps, 48 KiB EXACT, 2 CTAs/SM, direct reg epilogue)
// ---------------------------------------------------------------------------
template <int BM, int BN, bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(
    ((BM == 16 && BN == 64) || (BM == 32 && BN == 32)) ? 128 : 256,
    ((BM == 16 && BN == 64) || (BM == 32 && BN == 32)) ? 4 : 2)
skinny_gemm_mma884_sk_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    float* __restrict__ partials,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dp_tiles,
    int32_t sk_tiles,
    int32_t sk_ctas,
    int32_t grid_ctas,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BK = 128;
  constexpr bool KSPLIT = (BM >= 32 && BN == 64);
  constexpr bool IS_128T = (BM == 16 && BN == 64) || (BM == 32 && BN == 32);
  constexpr int NT = IS_128T ? 128 : 256;
  constexpr int RM = (BM == 64) ? 2 : 1;
  constexpr int RN = ((BM >= 32 && BN == 128) || KSPLIT) ? 2 : 1;
  constexpr int RSTEP = NT / 16;          // 8 (128t) or 16 (256t)
  constexpr int AI = BM / RSTEP;
  constexpr int BI = BN / RSTEP;
  constexpr int KSTEPS = KSPLIT ? 8 : 16;
  constexpr bool USE_DIR_EPI = !KSPLIT && (BM <= 32);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wk = KSPLIT ? (warp >> 2) : 0;
  const int wm = KSPLIT ? ((warp >> 1) & 1)
                        : ((BM == 16) ? 0 : ((BM == 32 && BN == 32) ? (warp >> 1) : (warp >> 2)));
  const int wn = (KSPLIT || (BM == 32 && BN == 32))
                     ? (warp & 1)
                     : ((BM == 16 && BN == 128) ? (warp & 7) : (warp & 3));

  const int n_tiles = (N + BN - 1) / BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int cta = blockIdx.x;
  int dp_o = cta;
  const int sk_work = sk_tiles * k_tiles;
  const int w0 = (sk_tiles > 0 && cta < sk_ctas)
      ? static_cast<int>(static_cast<int64_t>(cta) * sk_work / sk_ctas)
      : 0;
  const int w1 = (sk_tiles > 0 && cta < sk_ctas)
      ? static_cast<int>(static_cast<int64_t>(cta + 1) * sk_work / sk_ctas)
      : 0;
  int cur = w0;
  if (dp_o >= dp_tiles && cur >= w1) return;

  __shared__ __align__(16) union {
    struct {
      uint4 A[BM][16];
      uint4 B[BN][16];
    } ab;
    float C[USE_DIR_EPI ? 1 : (KSPLIT ? 2 : 1)][USE_DIR_EPI ? 1 : BM][USE_DIR_EPI ? 1 : BN];
    int32_t is_last;
  } smem;

  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);

  const int a_r_in16 = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r_in16 = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r_in16);
  const int swz_b = sg_swz_row(b_r_in16);
  const int r_base = tid >> 4;
  const int c0 = tid & 15;
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int ku0 = wk * 8;

  while (cur < w1 || dp_o < dp_tiles) {
    int o_idx, k_start_t, k_end_t, partial_slot, sk_local_o;
    bool is_full;
    if (cur < w1) {
      const int local_o = cur / k_tiles;
      o_idx = dp_tiles + local_o;
      k_start_t = cur - local_o * k_tiles;
      const int tile_end = min(w1, (local_o + 1) * k_tiles);
      k_end_t = tile_end - local_o * k_tiles;
      is_full = (k_start_t == 0 && k_end_t == k_tiles);
      partial_slot = (cur == w0) ? (cta * 2) : (cta * 2 + 1);
      sk_local_o = local_o;
      cur = tile_end;
    } else {
      o_idx = dp_o;
      k_start_t = 0;
      k_end_t = k_tiles;
      is_full = true;
      partial_slot = 0;
      sk_local_o = -1;
      dp_o += grid_ctas;
    }
    const int m_blk = o_idx / n_tiles;
    const int n_idx = o_idx - m_blk * n_tiles;
    const int m0 = m_blk * BM;
    const int n0 = n_idx * BN;

    float acc[RM][RN][8];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
      for (int j = 0; j < RN; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    constexpr bool DEFER_A_LOAD = (BM == 64 && BN == 128);
    uint4 ra[DEFER_A_LOAD ? 1 : AI];
    uint4 rb[BI];
    auto load_a_direct = [&](int kt) {
      const int gkv = kt * 16 + c0;
      const bool kv_ok = (gkv < k_vecs);
#pragma unroll
      for (int t = 0; t < AI; ++t) {
        const int r = r_base + t * RSTEP;
        const int gm = m0 + r;
        smem.ab.A[r][c0 ^ sg_swz_row(r)] =
            (gm < M && kv_ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv)
                              : make_uint4(0, 0, 0, 0);
      }
    };
    auto load_ab = [&](int kt) {
      const int gkv = kt * 16 + c0;
      const bool kv_ok = (gkv < k_vecs);
      if constexpr (!DEFER_A_LOAD) {
#pragma unroll
        for (int t = 0; t < AI; ++t) {
          const int gm = m0 + r_base + t * RSTEP;
          ra[t] = (gm < M && kv_ok)
                      ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv)
                      : make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int t = 0; t < BI; ++t) {
        const int gn = n0 + r_base + t * RSTEP;
        rb[t] = (gn < N && kv_ok)
                    ? __ldg(wu + static_cast<int64_t>(gn) * k_vecs + gkv)
                    : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_ab = [&](int kt) {
      if constexpr (DEFER_A_LOAD) {
        load_a_direct(kt);
      } else {
#pragma unroll
        for (int t = 0; t < AI; ++t) {
          const int r = r_base + t * RSTEP;
          smem.ab.A[r][c0 ^ sg_swz_row(r)] = ra[t];
        }
      }
#pragma unroll
      for (int t = 0; t < BI; ++t) {
        const int r = r_base + t * RSTEP;
        smem.ab.B[r][c0 ^ sg_swz_row(r)] = rb[t];
      }
    };

    load_ab(k_start_t);
    store_ab(k_start_t);
    __syncthreads();

    for (int kt = k_start_t; kt < k_end_t; ++kt) {
      const bool has_next = (kt + 1 < k_end_t);
      if (has_next) load_ab(kt + 1);
      if constexpr (DEFER_A_LOAD || (BM == 64 && BN == 64)) {
#pragma unroll 1
        for (int ks = 0; ks < KSTEPS; ++ks) {
          const int kc = ku0 + ks;
          const uint4 a0 = smem.ab.A[(wm * 2) * 16 + a_r_in16][kc ^ swz_a];
          const uint4 a1 = smem.ab.A[(wm * 2 + 1) * 16 + a_r_in16][kc ^ swz_a];
#pragma unroll
          for (int j = 0; j < RN; ++j) {
            const uint4 bj = smem.ab.B[(wn * RN + j) * 16 + b_r_in16][kc ^ swz_b];
            sg_mma_m8n8k4_rc(acc[0][j], a0.x, a0.y, bj.x, bj.y);
            sg_mma_m8n8k4_rc(acc[1][j], a1.x, a1.y, bj.x, bj.y);
            sg_mma_m8n8k4_rc(acc[0][j], a0.z, a0.w, bj.z, bj.w);
            sg_mma_m8n8k4_rc(acc[1][j], a1.z, a1.w, bj.z, bj.w);
          }
        }
      } else {
#pragma unroll 2
        for (int ks = 0; ks < KSTEPS; ++ks) {
          const int kc = ku0 + ks;
          uint4 a[RM], b[RN];
#pragma unroll
          for (int i = 0; i < RM; ++i)
            a[i] = smem.ab.A[(wm * RM + i) * 16 + a_r_in16][kc ^ swz_a];
#pragma unroll
          for (int j = 0; j < RN; ++j)
            b[j] = smem.ab.B[(wn * RN + j) * 16 + b_r_in16][kc ^ swz_b];
#pragma unroll
          for (int i = 0; i < RM; ++i)
#pragma unroll
            for (int j = 0; j < RN; ++j) {
              sg_mma_m8n8k4_rc(acc[i][j], a[i].x, a[i].y, b[j].x, b[j].y);
              sg_mma_m8n8k4_rc(acc[i][j], a[i].z, a[i].w, b[j].z, b[j].w);
            }
        }
      }
      if (has_next) {
        __syncthreads();
        store_ab(kt + 1);
        __syncthreads();
      }
    }

    if constexpr (USE_DIR_EPI) {
      if (is_full) {
#pragma unroll
        for (int j = 0; j < RN; ++j) {
          const int cc = n0 + (wn * RN + j) * 16 + c_d;
          if (((N & 1) == 0) && (cc + 5 < N)) {
#pragma unroll
            for (int i = 0; i < RM; ++i) {
              const int rr0 = m0 + (wm * RM + i) * 16 + r_d;
              const int rr1 = rr0 + 2;
              if (rr0 < M) {
                *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr0) * N + cc) =
                    sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[i][j][0], acc[i][j][1], bias, ea, ew_rows, ew_scalar, rr0, cc);
                *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr0) * N + cc + 4) =
                    sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[i][j][4], acc[i][j][5], bias, ea, ew_rows, ew_scalar, rr0, cc + 4);
              }
              if (rr1 < M) {
                *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr1) * N + cc) =
                    sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[i][j][2], acc[i][j][3], bias, ea, ew_rows, ew_scalar, rr1, cc);
                *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr1) * N + cc + 4) =
                    sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[i][j][6], acc[i][j][7], bias, ea, ew_rows, ew_scalar, rr1, cc + 4);
              }
            }
          } else if (cc < N) {
#pragma unroll
            for (int i = 0; i < RM; ++i) {
              const int rr0 = m0 + (wm * RM + i) * 16 + r_d;
              const int rr1 = rr0 + 2;
              const int cols[4] = {cc, cc + 1, cc + 4, cc + 5};
              const float v0[4] = {acc[i][j][0], acc[i][j][1], acc[i][j][4], acc[i][j][5]};
              const float v1[4] = {acc[i][j][2], acc[i][j][3], acc[i][j][6], acc[i][j][7]};
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const int gc = cols[e];
                if (gc < N) {
                  if (rr0 < M) Y[static_cast<int64_t>(rr0) * N + gc] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v0[e], bias, ea, ew_rows, ew_scalar, rr0, gc);
                  if (rr1 < M) Y[static_cast<int64_t>(rr1) * N + gc] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v1[e], bias, ea, ew_rows, ew_scalar, rr1, gc);
                }
              }
            }
          }
        }
      } else {
        float* pbase = partials + static_cast<int64_t>(partial_slot) * BM * BN;
#pragma unroll
        for (int j = 0; j < RN; ++j) {
          const int cc = (wn * RN + j) * 16 + c_d;
#pragma unroll
          for (int i = 0; i < RM; ++i) {
            const int rr0 = (wm * RM + i) * 16 + r_d;
            const int rr1 = rr0 + 2;
            *reinterpret_cast<float2*>(pbase + rr0 * BN + cc) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(pbase + rr0 * BN + cc + 4) = make_float2(acc[i][j][4], acc[i][j][5]);
            *reinterpret_cast<float2*>(pbase + rr1 * BN + cc) = make_float2(acc[i][j][2], acc[i][j][3]);
            *reinterpret_cast<float2*>(pbase + rr1 * BN + cc + 4) = make_float2(acc[i][j][6], acc[i][j][7]);
          }
        }
        __syncthreads();
        __threadfence();

        const int tile_w0 = sk_local_o * k_tiles;
        const int tile_w1 = tile_w0 + k_tiles;
        const int c_first = static_cast<int>(
            (static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int c_last = static_cast<int>(
            (static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int n_contrib = c_last - c_first + 1;
        if (tid == 0) {
          const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
          if (prev + 1 == n_contrib) {
            atomicExch(&locks[sk_local_o], 0);
            smem.is_last = 1;
          } else {
            smem.is_last = 0;
          }
        }
        __syncthreads();

        if (smem.is_last && n0 < N) {
          const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
          const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
          const int nrows = min(BM, M - m0);
          const int64_t slot_stride_f4 = static_cast<int64_t>(BM) * (BN / 4);
          const float4* p4 = reinterpret_cast<const float4*>(partials);
          const bool aligned_vec4 = ((N & 3) == 0) && (n0 + BN <= N);

          if (aligned_vec4) {
            constexpr int VPR4 = BN / 4;
            const int tot_v = nrows * VPR4;
            for (int i = tid; i < tot_v; i += NT) {
              const int r = i / VPR4;
              const int vc = i - r * VPR4;
              float4 a = ld_cg_f4(p4 + static_cast<int64_t>(first_slot) * slot_stride_f4 + i);
              for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                const float4 v = ld_cg_f4(p4 + static_cast<int64_t>(c2 * 2) * slot_stride_f4 + i);
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
              }
              reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] =
                  sg_epi_vec4<BF16_OUT, HAS_BIAS>(a.x, a.y, a.z, a.w, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + vc * 4);
            }
          } else {
            const int64_t slot_stride = static_cast<int64_t>(BM) * BN;
            const int total = nrows * BN;
            for (int i = tid; i < total; i += NT) {
              const int r = i / BN;
              const int col = i - r * BN;
              const int gn = n0 + col;
              if (gn < N) {
                float a = ld_cg_f32(partials + static_cast<int64_t>(first_slot) * slot_stride + i);
                for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                  a += ld_cg_f32(partials + static_cast<int64_t>(c2 * 2) * slot_stride + i);
                }
                Y[static_cast<int64_t>(m0 + r) * N + gn] =
                    sg_epi_scalar<BF16_OUT, HAS_BIAS>(a, bias, ea, ew_rows, ew_scalar, m0 + r, gn);
              }
            }
          }
        }
      }
      if (cur < w1 || dp_o < dp_tiles) __syncthreads();
    } else {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < RM; ++i) {
#pragma unroll
        for (int j = 0; j < RN; ++j) {
          const int rr = (wm * RM + i) * 16 + r_d;
          const int cc = (wn * RN + j) * 16 + c_d;
          smem.C[wk][rr][cc] = acc[i][j][0];
          smem.C[wk][rr][cc + 1] = acc[i][j][1];
          smem.C[wk][rr + 2][cc] = acc[i][j][2];
          smem.C[wk][rr + 2][cc + 1] = acc[i][j][3];
          smem.C[wk][rr][cc + 4] = acc[i][j][4];
          smem.C[wk][rr][cc + 5] = acc[i][j][5];
          smem.C[wk][rr + 2][cc + 4] = acc[i][j][6];
          smem.C[wk][rr + 2][cc + 5] = acc[i][j][7];
        }
      }
      __syncthreads();

      if (is_full) {
        const bool aligned_vec8 = ((N & 7) == 0) && (n0 + BN <= N);
        if (aligned_vec8) {
          constexpr int VPR = BN / 8;
          const int total_vecs = BM * VPR;
          for (int idx = tid; idx < total_vecs; idx += NT) {
            const int r = idx / VPR;
            const int vc = idx - r * VPR;
            const int gm = m0 + r;
            if (gm < M) {
              const float* s0 = &smem.C[0][r][vc * 8];
              const float* s1 = KSPLIT ? &smem.C[1][r][vc * 8] : nullptr;
              const int gn = n0 + vc * 8;
              uint4 pack;
              auto getv = [&](int k) -> float { return KSPLIT ? (s0[k] + s1[k]) : s0[k]; };
              pack.x = sg_epi_pair<BF16_OUT, HAS_BIAS>(getv(0), getv(1), bias, ea, ew_rows, ew_scalar, gm, gn);
              pack.y = sg_epi_pair<BF16_OUT, HAS_BIAS>(getv(2), getv(3), bias, ea, ew_rows, ew_scalar, gm, gn + 2);
              pack.z = sg_epi_pair<BF16_OUT, HAS_BIAS>(getv(4), getv(5), bias, ea, ew_rows, ew_scalar, gm, gn + 4);
              pack.w = sg_epi_pair<BF16_OUT, HAS_BIAS>(getv(6), getv(7), bias, ea, ew_rows, ew_scalar, gm, gn + 6);
              st_cs_u4(reinterpret_cast<uint4*>(Y + static_cast<int64_t>(gm) * N + n0) + vc, pack);
            }
          }
        } else {
          const int total = BM * BN;
          for (int idx = tid; idx < total; idx += NT) {
            const int r = idx / BN;
            const int c = idx - r * BN;
            const int gm = m0 + r;
            const int gn = n0 + c;
            if (gm < M && gn < N) {
              float val = smem.C[0][r][c];
              if constexpr (KSPLIT) val += smem.C[1][r][c];
              Y[static_cast<int64_t>(gm) * N + gn] =
                  sg_epi_scalar<BF16_OUT, HAS_BIAS>(val, bias, ea, ew_rows, ew_scalar, gm, gn);
            }
          }
        }
      } else {
        constexpr int VPR = BN / 4;
        const int total_vecs = BM * VPR;
        float4* dst_base = reinterpret_cast<float4*>(
            partials + static_cast<int64_t>(partial_slot) * BM * BN);
        for (int idx = tid; idx < total_vecs; idx += NT) {
          const int r = idx / VPR;
          const int vc = idx - r * VPR;
          if (m0 + r < M) {
            const float* s0 = &smem.C[0][r][vc * 4];
            if constexpr (KSPLIT) {
              const float* s1 = &smem.C[1][r][vc * 4];
              st_cg_f4(dst_base + idx,
                       make_float4(s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]));
            } else {
              st_cg_f4(dst_base + idx, make_float4(s0[0], s0[1], s0[2], s0[3]));
            }
          }
        }
        __syncthreads();
        __threadfence();

        const int tile_w0 = sk_local_o * k_tiles;
        const int tile_w1 = tile_w0 + k_tiles;
        const int c_first = static_cast<int>(
            (static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int c_last = static_cast<int>(
            (static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int n_contrib = c_last - c_first + 1;
        if (tid == 0) {
          const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
          if (prev + 1 == n_contrib) {
            atomicExch(&locks[sk_local_o], 0);
            smem.is_last = 1;
          } else {
            smem.is_last = 0;
          }
        }
        __syncthreads();

        if (smem.is_last && n0 < N) {
          const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
          const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
          const int nrows = min(BM, M - m0);
          const int64_t slot_stride_f4 = static_cast<int64_t>(BM) * (BN / 4);
          const float4* p4 = reinterpret_cast<const float4*>(partials);
          const bool aligned_vec4 = ((N & 3) == 0) && (n0 + BN <= N);

          if (aligned_vec4) {
            constexpr int VPR4 = BN / 4;
            const int tot_v = nrows * VPR4;
            for (int i = tid; i < tot_v; i += NT) {
              const int r = i / VPR4;
              const int vc = i - r * VPR4;
              float4 a = ld_cg_f4(p4 + static_cast<int64_t>(first_slot) * slot_stride_f4 + i);
              for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                const float4 v = ld_cg_f4(p4 + static_cast<int64_t>(c2 * 2) * slot_stride_f4 + i);
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
              }
              reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] =
                  sg_epi_vec4<BF16_OUT, HAS_BIAS>(a.x, a.y, a.z, a.w, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + vc * 4);
            }
          } else {
            const int64_t slot_stride = static_cast<int64_t>(BM) * BN;
            const int total = nrows * BN;
            for (int i = tid; i < total; i += NT) {
              const int r = i / BN;
              const int col = i - r * BN;
              const int gn = n0 + col;
              if (gn < N) {
                float a = ld_cg_f32(partials + static_cast<int64_t>(first_slot) * slot_stride + i);
                for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                  a += ld_cg_f32(partials + static_cast<int64_t>(c2 * 2) * slot_stride + i);
                }
                Y[static_cast<int64_t>(m0 + r) * N + gn] =
                    sg_epi_scalar<BF16_OUT, HAS_BIAS>(a, bias, ea, ew_rows, ew_scalar, m0 + r, gn);
              }
            }
          }
        }
      }
      if (cur < w1 || dp_o < dp_tiles) __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// Regime 2b: V14 Native Volta HMMA.884 BK=256 Stream-K (32 threads/row = 512B contiguous DRAM burst!)
//   Specializations (0/0 register spills, zero bank conflicts):
//     - BM=16, BN=32 (128t = 1x2x2 K-split, 24 KiB SMEM -> 4 CTAs/SM = 320 CTAs/wave, 730-810 GB/s at M=5..16!)
//     - BM=32, BN=32 (128t = 2x2 warps, 32 KiB SMEM -> 3 CTAs/SM = 240 CTAs/wave, pipelined rb[8], direct reg epi!)
// ---------------------------------------------------------------------------
template <int BM, int BN, bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(128, (BM == 16) ? 4 : 3)
skinny_gemm_bk256_sk_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    float* __restrict__ partials,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dp_tiles,
    int32_t sk_tiles,
    int32_t sk_ctas,
    int32_t grid_ctas,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BK = 256;
  constexpr int NT = 128;
  constexpr int NW = 4;
  constexpr bool KSPLIT = (BM == 16 && BN == 32);
  constexpr bool PIPE_B = (BM == 32 && BN == 32);
  constexpr int KSTEPS = KSPLIT ? 16 : 32;
  constexpr int BI = BN / NW;  // 8

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;  // 0..31 -> 512 bytes contiguous per warp!

  const int wk = KSPLIT ? (warp >> 1) : 0;
  const int wm = (BM == 16) ? 0 : (warp >> 1);
  const int wn = warp & 1;
  const int ku0 = wk * 16;

  const int n_tiles = (N + BN - 1) / BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int cta = blockIdx.x;
  int dp_o = cta;
  const int sk_work = sk_tiles * k_tiles;
  const int w0 = (sk_tiles > 0 && cta < sk_ctas)
      ? static_cast<int>(static_cast<int64_t>(cta) * sk_work / sk_ctas)
      : 0;
  const int w1 = (sk_tiles > 0 && cta < sk_ctas)
      ? static_cast<int>(static_cast<int64_t>(cta + 1) * sk_work / sk_ctas)
      : 0;
  int cur = w0;
  if (dp_o >= dp_tiles && cur >= w1) return;

  __shared__ __align__(16) union {
    struct {
      uint4 A[BM][32];
      uint4 B[BN][32];
    } ab;
    float C[KSPLIT ? 2 : 1][KSPLIT ? BM : 1][KSPLIT ? BN : 1];
    int32_t is_last;
  } smem;

  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r_in16 = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r_in16 = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r_in16);
  const int swz_b = sg_swz_row(b_r_in16);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);

  while (cur < w1 || dp_o < dp_tiles) {
    int o_idx, k_start_t, k_end_t, partial_slot, sk_local_o;
    bool is_full;
    if (cur < w1) {
      const int local_o = cur / k_tiles;
      o_idx = dp_tiles + local_o;
      k_start_t = cur - local_o * k_tiles;
      const int tile_end = min(w1, (local_o + 1) * k_tiles);
      k_end_t = tile_end - local_o * k_tiles;
      is_full = (k_start_t == 0 && k_end_t == k_tiles);
      partial_slot = (cur == w0) ? (cta * 2) : (cta * 2 + 1);
      sk_local_o = local_o;
      cur = tile_end;
    } else {
      o_idx = dp_o;
      k_start_t = 0;
      k_end_t = k_tiles;
      is_full = true;
      partial_slot = 0;
      sk_local_o = -1;
      dp_o += grid_ctas;
    }
    const int m_blk = o_idx / n_tiles;
    const int n_idx = o_idx - m_blk * n_tiles;
    const int m0 = m_blk * BM;
    const int n0 = n_idx * BN;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto load_a_to_smem = [&](int kt) {
      const int gkv = kt * 32 + lane;
      const bool kv_ok = (gkv < k_vecs);
#pragma unroll
      for (int r = warp; r < BM; r += NW) {
        const int gm = m0 + r;
        smem.ab.A[r][(lane & 24) | ((lane & 7) ^ sg_swz_row(r))] =
            (gm < M && kv_ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv)
                              : make_uint4(0, 0, 0, 0);
      }
    };

    if constexpr (PIPE_B) {
      uint4 rb[BI];
      auto load_b_reg = [&](int kt) {
        const int gkv = kt * 32 + lane;
        const bool kv_ok = (gkv < k_vecs);
#pragma unroll
        for (int u = 0; u < BI; ++u) {
          const int r = u * NW + warp;
          const int gn = n0 + r;
          rb[u] = (gn < N && kv_ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv)
                                    : make_uint4(0, 0, 0, 0);
        }
      };
      auto store_b_smem = [&]() {
#pragma unroll
        for (int u = 0; u < BI; ++u) {
          const int r = u * NW + warp;
          smem.ab.B[r][(lane & 24) | ((lane & 7) ^ sg_swz_row(r))] = rb[u];
        }
      };
      load_b_reg(k_start_t);
      load_a_to_smem(k_start_t);
      store_b_smem();
      __syncthreads();

      for (int kt = k_start_t; kt < k_end_t; ++kt) {
        const bool has_next = (kt + 1 < k_end_t);
        if (has_next) load_b_reg(kt + 1);
#pragma unroll 4
        for (int ks = 0; ks < KSTEPS; ++ks) {
          const int kc = ku0 + ks;
          const uint4 a0 = smem.ab.A[wm * 16 + a_r_in16][(kc & 24) | ((kc & 7) ^ swz_a)];
          const uint4 b0 = smem.ab.B[wn * 16 + b_r_in16][(kc & 24) | ((kc & 7) ^ swz_b)];
          sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
          sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
        }
        if (has_next) {
          __syncthreads();
          load_a_to_smem(kt + 1);
          store_b_smem();
          __syncthreads();
        }
      }
    } else {
      for (int kt = k_start_t; kt < k_end_t; ++kt) {
        load_a_to_smem(kt);
        const int gkv = kt * 32 + lane;
        const bool kv_ok = (gkv < k_vecs);
#pragma unroll
        for (int rb0 = 0; rb0 < BN; rb0 += NW * 4) {
          uint4 buf[4];
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r = rb0 + u * NW + warp;
            const int gn = n0 + r;
            buf[u] = (gn < N && kv_ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv)
                                       : make_uint4(0, 0, 0, 0);
          }
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int r = rb0 + u * NW + warp;
            smem.ab.B[r][(lane & 24) | ((lane & 7) ^ sg_swz_row(r))] = buf[u];
          }
        }
        __syncthreads();
#pragma unroll 4
        for (int ks = 0; ks < KSTEPS; ++ks) {
          const int kc = ku0 + ks;
          const uint4 a0 = smem.ab.A[wm * 16 + a_r_in16][(kc & 24) | ((kc & 7) ^ swz_a)];
          const uint4 b0 = smem.ab.B[wn * 16 + b_r_in16][(kc & 24) | ((kc & 7) ^ swz_b)];
          sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
          sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
        }
        if (kt + 1 < k_end_t) __syncthreads();
      }
    }

    if constexpr (!KSPLIT) {
      if (is_full) {
        const int cc = n0 + wn * 16 + c_d;
        const int rr0 = m0 + wm * 16 + r_d;
        const int rr1 = rr0 + 2;
        if (((N & 1) == 0) && (cc + 5 < N)) {
          if (rr0 < M) {
            *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr0) * N + cc) =
                sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[0], acc[1], bias, ea, ew_rows, ew_scalar, rr0, cc);
            *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr0) * N + cc + 4) =
                sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[4], acc[5], bias, ea, ew_rows, ew_scalar, rr0, cc + 4);
          }
          if (rr1 < M) {
            *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr1) * N + cc) =
                sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[2], acc[3], bias, ea, ew_rows, ew_scalar, rr1, cc);
            *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr1) * N + cc + 4) =
                sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[6], acc[7], bias, ea, ew_rows, ew_scalar, rr1, cc + 4);
          }
        } else if (cc < N) {
          const int cols[4] = {cc, cc + 1, cc + 4, cc + 5};
          const float v0[4] = {acc[0], acc[1], acc[4], acc[5]};
          const float v1[4] = {acc[2], acc[3], acc[6], acc[7]};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int gc = cols[e];
            if (gc < N) {
              if (rr0 < M) Y[static_cast<int64_t>(rr0) * N + gc] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v0[e], bias, ea, ew_rows, ew_scalar, rr0, gc);
              if (rr1 < M) Y[static_cast<int64_t>(rr1) * N + gc] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v1[e], bias, ea, ew_rows, ew_scalar, rr1, gc);
            }
          }
        }
      } else {
        float* pbase = partials + static_cast<int64_t>(partial_slot) * BM * BN;
        const int cc = wn * 16 + c_d;
        const int rr0 = wm * 16 + r_d;
        const int rr1 = rr0 + 2;
        *reinterpret_cast<float2*>(pbase + rr0 * BN + cc) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(pbase + rr0 * BN + cc + 4) = make_float2(acc[4], acc[5]);
        *reinterpret_cast<float2*>(pbase + rr1 * BN + cc) = make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(pbase + rr1 * BN + cc + 4) = make_float2(acc[6], acc[7]);
        __syncthreads();
        __threadfence();
        const int tile_w0 = sk_local_o * k_tiles;
        const int tile_w1 = tile_w0 + k_tiles;
        const int c_first = static_cast<int>(
            (static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int c_last = static_cast<int>(
            (static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
        if (tid == 0) {
          const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
          if (prev + 1 == c_last - c_first + 1) {
            atomicExch(&locks[sk_local_o], 0);
            smem.is_last = 1;
          } else {
            smem.is_last = 0;
          }
        }
        __syncthreads();
        if (smem.is_last && n0 < N) {
          const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
          const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
          const int nrows = min(BM, M - m0);
          const int64_t slot_stride_f4 = static_cast<int64_t>(BM) * (BN / 4);
          const float4* p4 = reinterpret_cast<const float4*>(partials);
          const bool aligned_vec4 = ((N & 3) == 0) && (n0 + BN <= N);
          if (aligned_vec4) {
            constexpr int VPR4 = BN / 4;
            for (int i = tid; i < nrows * VPR4; i += NT) {
              const int r = i / VPR4;
              const int vc = i - r * VPR4;
              float4 a = ld_cg_f4(p4 + static_cast<int64_t>(first_slot) * slot_stride_f4 + i);
              for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                const float4 v = ld_cg_f4(p4 + static_cast<int64_t>(c2 * 2) * slot_stride_f4 + i);
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
              }
              reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] =
                  sg_epi_vec4<BF16_OUT, HAS_BIAS>(a.x, a.y, a.z, a.w, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + vc * 4);
            }
          } else {
            const int64_t slot_stride = static_cast<int64_t>(BM) * BN;
            for (int i = tid; i < nrows * BN; i += NT) {
              const int r = i / BN;
              const int col = i - r * BN;
              const int gn = n0 + col;
              if (gn < N) {
                float a = ld_cg_f32(partials + static_cast<int64_t>(first_slot) * slot_stride + i);
                for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                  a += ld_cg_f32(partials + static_cast<int64_t>(c2 * 2) * slot_stride + i);
                }
                Y[static_cast<int64_t>(m0 + r) * N + gn] =
                    sg_epi_scalar<BF16_OUT, HAS_BIAS>(a, bias, ea, ew_rows, ew_scalar, m0 + r, gn);
              }
            }
          }
        }
      }
    } else {
      __syncthreads();
      const int rr = wm * 16 + r_d;
      const int cc = wn * 16 + c_d;
      smem.C[wk][rr][cc] = acc[0];
      smem.C[wk][rr][cc + 1] = acc[1];
      smem.C[wk][rr + 2][cc] = acc[2];
      smem.C[wk][rr + 2][cc + 1] = acc[3];
      smem.C[wk][rr][cc + 4] = acc[4];
      smem.C[wk][rr][cc + 5] = acc[5];
      smem.C[wk][rr + 2][cc + 4] = acc[6];
      smem.C[wk][rr + 2][cc + 5] = acc[7];
      __syncthreads();
      if (is_full) {
        const bool aligned_vec8 = ((N & 7) == 0) && (n0 + BN <= N);
        if (aligned_vec8) {
          constexpr int VPR = BN / 8;
          for (int idx = tid; idx < BM * VPR; idx += NT) {
            const int r = idx / VPR;
            const int vc = idx - r * VPR;
            const int gm = m0 + r;
            if (gm < M) {
              const float* s0 = &smem.C[0][r][vc * 8];
              const float* s1 = &smem.C[1][r][vc * 8];
              const int gn = n0 + vc * 8;
              uint4 pack;
              pack.x = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[0] + s1[0], s0[1] + s1[1], bias, ea, ew_rows, ew_scalar, gm, gn);
              pack.y = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[2] + s1[2], s0[3] + s1[3], bias, ea, ew_rows, ew_scalar, gm, gn + 2);
              pack.z = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[4] + s1[4], s0[5] + s1[5], bias, ea, ew_rows, ew_scalar, gm, gn + 4);
              pack.w = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[6] + s1[6], s0[7] + s1[7], bias, ea, ew_rows, ew_scalar, gm, gn + 6);
              st_cs_u4(reinterpret_cast<uint4*>(Y + static_cast<int64_t>(gm) * N + n0) + vc, pack);
            }
          }
        } else {
          for (int idx = tid; idx < BM * BN; idx += NT) {
            const int r = idx / BN;
            const int c = idx - r * BN;
            const int gm = m0 + r;
            const int gn = n0 + c;
            if (gm < M && gn < N) {
              float val = smem.C[0][r][c] + smem.C[1][r][c];
              Y[static_cast<int64_t>(gm) * N + gn] =
                  sg_epi_scalar<BF16_OUT, HAS_BIAS>(val, bias, ea, ew_rows, ew_scalar, gm, gn);
            }
          }
        }
      } else {
        constexpr int VPR = BN / 4;
        float4* dst_base = reinterpret_cast<float4*>(
            partials + static_cast<int64_t>(partial_slot) * BM * BN);
        for (int idx = tid; idx < BM * VPR; idx += NT) {
          const int r = idx / VPR;
          const int vc = idx - r * VPR;
          if (m0 + r < M) {
            const float* s0 = &smem.C[0][r][vc * 4];
            const float* s1 = &smem.C[1][r][vc * 4];
            st_cg_f4(dst_base + idx,
                     make_float4(s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]));
          }
        }
        __syncthreads();
        __threadfence();
        const int tile_w0 = sk_local_o * k_tiles;
        const int tile_w1 = tile_w0 + k_tiles;
        const int c_first = static_cast<int>(
            (static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
        const int c_last = static_cast<int>(
            (static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
        if (tid == 0) {
          const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
          if (prev + 1 == c_last - c_first + 1) {
            atomicExch(&locks[sk_local_o], 0);
            smem.is_last = 1;
          } else {
            smem.is_last = 0;
          }
        }
        __syncthreads();
        if (smem.is_last && n0 < N) {
          const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
          const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
          const int nrows = min(BM, M - m0);
          const int64_t slot_stride_f4 = static_cast<int64_t>(BM) * (BN / 4);
          const float4* p4 = reinterpret_cast<const float4*>(partials);
          const bool aligned_vec4 = ((N & 3) == 0) && (n0 + BN <= N);
          if (aligned_vec4) {
            constexpr int VPR4 = BN / 4;
            for (int i = tid; i < nrows * VPR4; i += NT) {
              const int r = i / VPR4;
              const int vc = i - r * VPR4;
              float4 a = ld_cg_f4(p4 + static_cast<int64_t>(first_slot) * slot_stride_f4 + i);
              for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                const float4 v = ld_cg_f4(p4 + static_cast<int64_t>(c2 * 2) * slot_stride_f4 + i);
                a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
              }
              reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] =
                  sg_epi_vec4<BF16_OUT, HAS_BIAS>(a.x, a.y, a.z, a.w, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + vc * 4);
            }
          } else {
            const int64_t slot_stride = static_cast<int64_t>(BM) * BN;
            for (int i = tid; i < nrows * BN; i += NT) {
              const int r = i / BN;
              const int col = i - r * BN;
              const int gn = n0 + col;
              if (gn < N) {
                float a = ld_cg_f32(partials + static_cast<int64_t>(first_slot) * slot_stride + i);
                for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                  a += ld_cg_f32(partials + static_cast<int64_t>(c2 * 2) * slot_stride + i);
                }
                Y[static_cast<int64_t>(m0 + r) * N + gn] =
                    sg_epi_scalar<BF16_OUT, HAS_BIAS>(a, bias, ea, ew_rows, ew_scalar, m0 + r, gn);
              }
            }
          }
        }
      }
    }
    if (cur < w1 || dp_o < dp_tiles) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// V15-A: Zero-lock small-matrix HMMA kernel (BM in {16, 32}, BN=16, BK=256, 4-way K-split)
//   Targets tiny PLE / in_proj_ba shapes (N<=512 & K>=1024, or K<=512 & N<=4096).
//   Eliminates Stream-K atomic locks and __threadfence() overhead (-18% to -28%).
// ---------------------------------------------------------------------------
template <int BM, bool HAS_BIAS, bool SPLIT_K, bool BF16_OUT = false>
__global__ void __launch_bounds__((BM == 16 ? 128 : 256), (BM == 16 ? 4 : 2))
skinny_gemm_small_n16_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    float* __restrict__ ws,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t SK,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BN = 16, BK = 256;
  constexpr int NM = BM / 16;
  constexpr int NK = 4;
  constexpr int NW = NM * NK;
  constexpr int NT = NW * 32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / NK;
  const int wk = warp - wm * NK;
  const int ku0 = wk * 8;

  const int n_idx = blockIdx.x;
  const int sk_id = SPLIT_K ? blockIdx.y : 0;
  const int m_blk = blockIdx.z;
  const int m0 = m_blk * BM;
  const int n0 = n_idx * BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int kt0 = SPLIT_K ? ((sk_id * k_tiles) / SK) : 0;
  const int kt1 = SPLIT_K ? (((sk_id + 1) * k_tiles) / SK) : k_tiles;
  const int k_vecs = K >> 3;

  __shared__ __align__(16) union {
    struct {
      uint4 A[BM][32];
      uint4 B[BN][32];
    } ab;
    float C[NK][BM][BN];
    int32_t is_last;
  } smem;

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  constexpr int AR = BM / NW;
  constexpr int BR = BN / NW;
  uint4 ra[AR], rb[BR];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 32 + lane;
    const bool kv_ok = (gkv < k_vecs);
#pragma unroll
    for (int u = 0; u < AR; ++u) {
      const int gm = m0 + u * NW + warp;
      ra[u] = (gm < M && kv_ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < BR; ++u) {
      const int gn = n0 + u * NW + warp;
      rb[u] = (gn < N && kv_ok) ? __ldg(wu + static_cast<int64_t>(gn) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&]() {
#pragma unroll
    for (int u = 0; u < AR; ++u) {
      const int r = u * NW + warp;
      smem.ab.A[r][(lane & 24) | ((lane & 7) ^ sg_swz_row(r))] = ra[u];
    }
#pragma unroll
    for (int u = 0; u < BR; ++u) {
      const int r = u * NW + warp;
      smem.ab.B[r][(lane & 24) | ((lane & 7) ^ sg_swz_row(r))] = rb[u];
    }
  };

  if (kt0 < kt1) {
    load_ab(kt0);
    store_ab();
    __syncthreads();
    for (int kt = kt0; kt < kt1; ++kt) {
      const bool has_next = (kt + 1 < kt1);
      if (has_next) load_ab(kt + 1);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int kc = ku0 + ks;
        const uint4 a0 = smem.ab.A[wm * 16 + a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
        const uint4 b0 = smem.ab.B[b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
        sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
        sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
      }
      if (has_next) {
        __syncthreads();
        store_ab();
        __syncthreads();
      }
    }
  }

  __syncthreads();
  const int rr = wm * 16 + r_d;
  smem.C[wk][rr][c_d] = acc[0];
  smem.C[wk][rr][c_d + 1] = acc[1];
  smem.C[wk][rr + 2][c_d] = acc[2];
  smem.C[wk][rr + 2][c_d + 1] = acc[3];
  smem.C[wk][rr][c_d + 4] = acc[4];
  smem.C[wk][rr][c_d + 5] = acc[5];
  smem.C[wk][rr + 2][c_d + 4] = acc[6];
  smem.C[wk][rr + 2][c_d + 5] = acc[7];
  __syncthreads();

  if constexpr (!SPLIT_K) {
    const bool aligned_vec8 = ((N & 7) == 0) && (n0 + BN <= N);
    if (aligned_vec8) {
      constexpr int VPR = BN / 8;
      for (int idx = tid; idx < BM * VPR; idx += NT) {
        const int r = idx / VPR;
        const int vc = idx - r * VPR;
        const int gm = m0 + r;
        if (gm < M) {
          const int c0 = vc * 8;
          const int gn = n0 + c0;
          auto sv = [&](int k) -> float {
            return (smem.C[0][r][c0 + k] + smem.C[1][r][c0 + k]) +
                   (smem.C[2][r][c0 + k] + smem.C[3][r][c0 + k]);
          };
          uint4 pack;
          pack.x = sg_epi_pair<BF16_OUT, HAS_BIAS>(sv(0), sv(1), bias, ea, ew_rows, ew_scalar, gm, gn);
          pack.y = sg_epi_pair<BF16_OUT, HAS_BIAS>(sv(2), sv(3), bias, ea, ew_rows, ew_scalar, gm, gn + 2);
          pack.z = sg_epi_pair<BF16_OUT, HAS_BIAS>(sv(4), sv(5), bias, ea, ew_rows, ew_scalar, gm, gn + 4);
          pack.w = sg_epi_pair<BF16_OUT, HAS_BIAS>(sv(6), sv(7), bias, ea, ew_rows, ew_scalar, gm, gn + 6);
          reinterpret_cast<uint4*>(Y + static_cast<int64_t>(gm) * N + n0)[vc] = pack;
        }
      }
    } else {
      for (int idx = tid; idx < BM * BN; idx += NT) {
        const int r = idx / BN;
        const int c = idx - r * BN;
        const int gm = m0 + r;
        const int gn = n0 + c;
        if (gm < M && gn < N) {
          float v = (smem.C[0][r][c] + smem.C[1][r][c]) + (smem.C[2][r][c] + smem.C[3][r][c]);
          Y[static_cast<int64_t>(gm) * N + gn] =
              sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, gm, gn);
        }
      }
    }
  } else {
    // V16: Single-kernel .bss fused Split-K combine (ZERO reduce_vec4 launch!).
    const int tile_id = m_blk * gridDim.x + n_idx;
    constexpr int VPR4 = BN / 4;
    float4* dst = reinterpret_cast<float4*>(ws + (static_cast<int64_t>(tile_id) * SK + sk_id) * (BM * BN));
    for (int idx = tid; idx < BM * VPR4; idx += NT) {
      const int r = idx / VPR4;
      const int vc = idx - r * VPR4;
      const int c0 = vc * 4;
      float4 v;
      v.x = (smem.C[0][r][c0] + smem.C[1][r][c0]) + (smem.C[2][r][c0] + smem.C[3][r][c0]);
      v.y = (smem.C[0][r][c0 + 1] + smem.C[1][r][c0 + 1]) + (smem.C[2][r][c0 + 1] + smem.C[3][r][c0 + 1]);
      v.z = (smem.C[0][r][c0 + 2] + smem.C[1][r][c0 + 2]) + (smem.C[2][r][c0 + 2] + smem.C[3][r][c0 + 2]);
      v.w = (smem.C[0][r][c0 + 3] + smem.C[1][r][c0 + 3]) + (smem.C[2][r][c0 + 3] + smem.C[3][r][c0 + 3]);
      st_cg_f4(dst + idx, v);
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) {
      const int32_t prev = atomicAdd(&locks[tile_id], 1);
      if (prev + 1 == SK) {
        atomicExch(&locks[tile_id], 0);
        smem.is_last = 1;
      } else {
        smem.is_last = 0;
      }
    }
    __syncthreads();
    if (!smem.is_last) return;

    const float4* tbase4 = reinterpret_cast<const float4*>(ws + static_cast<int64_t>(tile_id) * SK * (BM * BN));
    const int nrows = min(BM, M - m0);
    const bool aligned_vec4 = ((N & 3) == 0) && (n0 + BN <= N);
    if (aligned_vec4) {
      constexpr int TSTR4 = BM * VPR4;
      for (int idx = tid; idx < nrows * VPR4; idx += NT) {
        const int r = idx / VPR4;
        const int vc = idx - r * VPR4;
        float4 a = ld_cg_f4(tbase4 + idx);
        for (int s = 1; s < SK; ++s) {
          const float4 v = ld_cg_f4(tbase4 + s * TSTR4 + idx);
          a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] =
            sg_epi_vec4<BF16_OUT, HAS_BIAS>(a.x, a.y, a.z, a.w, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + vc * 4);
      }
    } else {
      const float* tbase = ws + static_cast<int64_t>(tile_id) * SK * (BM * BN);
      for (int idx = tid; idx < nrows * BN; idx += NT) {
        const int r = idx / BN;
        const int c = idx - r * BN;
        const int gn = n0 + c;
        if (gn < N) {
          float a = ld_cg_f32(tbase + idx);
          for (int s = 1; s < SK; ++s) a += ld_cg_f32(tbase + s * (BM * BN) + idx);
          Y[static_cast<int64_t>(m0 + r) * N + gn] =
              sg_epi_scalar<BF16_OUT, HAS_BIAS>(a, bias, ea, ew_rows, ew_scalar, m0 + r, gn);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// V15-B: Double-Buffered Flat Uniform Split-K BK=128 HMMA.884 Kernel (ONLY 1 sync/step!)
//   Supports (BM=16, BN=64, 256t, 2 CTAs/SM), (BM=32, BN=64, 256t, 2 CTAs/SM),
//   and (BM=32, BN=32, 128t, 3 CTAs/SM) with carveout=100 (96 KiB SMEM).
//   Eliminates Stream-K locks/fences and cuts syncs in half (+50 to +200 GB/s at M=8/32!).
// ---------------------------------------------------------------------------
template <int BM, int BN, bool HAS_BIAS, bool SPLIT_K, bool BF16_OUT = false>
__global__ void __launch_bounds__((BN == 32 ? 128 : 256), (BN == 32 ? 3 : 2))
skinny_gemm_db128_flat_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    float* __restrict__ ws,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t SK,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BK = 128;
  constexpr int NT = (BN == 32) ? 128 : 256;
  constexpr int NW = NT / 32;
  constexpr bool KSPLIT = (BM == 16);
  constexpr int KSTEPS = KSPLIT ? 8 : 16;
  constexpr int RSTEP = NW * 2;  // 8 for BN=32, 16 for BN=64
  constexpr int AI = BM / RSTEP;
  constexpr int BI = BN / RSTEP;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = KSPLIT ? 0 : (BN == 32 ? (warp >> 1) : (warp >> 2));
  const int wk = KSPLIT ? (warp >> 2) : 0;
  const int wn = (BN == 32) ? (warp & 1) : (warp & 3);
  const int ku0 = wk * 8;
  const int half_w = lane >> 4;
  const int lk = lane & 15;
  const int row_base = warp * 2 + half_w;

  const int n_idx = blockIdx.x;
  const int sk_id = SPLIT_K ? blockIdx.y : 0;
  const int m_blk = blockIdx.z;
  const int m0 = m_blk * BM;
  const int n0 = n_idx * BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_start = SPLIT_K ? ((sk_id * k_tiles) / SK) : 0;
  const int k_end = SPLIT_K ? (((sk_id + 1) * k_tiles) / SK) : k_tiles;
  const int k_vecs = K >> 3;

  __shared__ __align__(16) union {
    struct {
      uint4 A[2][BM][16];
      uint4 B[2][BN][16];
    } ab;
    float C[KSPLIT ? 2 : 1][KSPLIT ? BM : 1][KSPLIT ? BN : 1];
    int32_t is_last;
  } smem;

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint4 ra[AI], rb[BI];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 16 + lk;
    const bool kv_ok = (gkv < k_vecs);
#pragma unroll
    for (int u = 0; u < AI; ++u) {
      const int gm = m0 + u * RSTEP + row_base;
      ra[u] = (gm < M && kv_ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < BI; ++u) {
      const int gn = n0 + u * RSTEP + row_base;
      rb[u] = (gn < N && kv_ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&](int stg) {
#pragma unroll
    for (int u = 0; u < AI; ++u) {
      const int r = u * RSTEP + row_base;
      smem.ab.A[stg][r][(lk & 8) | ((lk & 7) ^ sg_swz_row(r))] = ra[u];
    }
#pragma unroll
    for (int u = 0; u < BI; ++u) {
      const int r = u * RSTEP + row_base;
      smem.ab.B[stg][r][(lk & 8) | ((lk & 7) ^ sg_swz_row(r))] = rb[u];
    }
  };

  if (k_start < k_end) {
    int stg = 0;
    load_ab(k_start);
    store_ab(0);
    __syncthreads();
    for (int kt = k_start; kt < k_end; ++kt) {
      const bool has_next = (kt + 1 < k_end);
      if (has_next) load_ab(kt + 1);
#pragma unroll 4
      for (int ks = 0; ks < KSTEPS; ++ks) {
        const int kc = ku0 + ks;
        const uint4 a0 = smem.ab.A[stg][wm * 16 + a_r][(kc & 8) | ((kc & 7) ^ swz_a)];
        const uint4 b0 = smem.ab.B[stg][wn * 16 + b_r][(kc & 8) | ((kc & 7) ^ swz_b)];
        sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
        sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
      }
      if (has_next) {
        stg ^= 1;
        store_ab(stg);
        __syncthreads();
      }
    }
  }

  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  if constexpr (!SPLIT_K) {
    if constexpr (!KSPLIT) {
      const int cc = n0 + wn * 16 + c_d;
      const int rr0 = m0 + wm * 16 + r_d;
      const int rr1 = rr0 + 2;
      if (((N & 1) == 0) && (cc + 5 < N)) {
        if (rr0 < M) {
          *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr0) * N + cc) =
              sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[0], acc[1], bias, ea, ew_rows, ew_scalar, rr0, cc);
          *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr0) * N + cc + 4) =
              sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[4], acc[5], bias, ea, ew_rows, ew_scalar, rr0, cc + 4);
        }
        if (rr1 < M) {
          *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr1) * N + cc) =
              sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[2], acc[3], bias, ea, ew_rows, ew_scalar, rr1, cc);
          *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr1) * N + cc + 4) =
              sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[6], acc[7], bias, ea, ew_rows, ew_scalar, rr1, cc + 4);
        }
      } else if (cc < N) {
        const int cols[4] = {cc, cc + 1, cc + 4, cc + 5};
        const float v0[4] = {acc[0], acc[1], acc[4], acc[5]};
        const float v1[4] = {acc[2], acc[3], acc[6], acc[7]};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int gc = cols[e];
          if (gc < N) {
            if (rr0 < M) Y[static_cast<int64_t>(rr0) * N + gc] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v0[e], bias, ea, ew_rows, ew_scalar, rr0, gc);
            if (rr1 < M) Y[static_cast<int64_t>(rr1) * N + gc] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v1[e], bias, ea, ew_rows, ew_scalar, rr1, gc);
          }
        }
      }
    } else {
      __syncthreads();
      const int cc = wn * 16 + c_d;
      smem.C[wk][r_d][cc] = acc[0];
      smem.C[wk][r_d][cc + 1] = acc[1];
      smem.C[wk][r_d + 2][cc] = acc[2];
      smem.C[wk][r_d + 2][cc + 1] = acc[3];
      smem.C[wk][r_d][cc + 4] = acc[4];
      smem.C[wk][r_d][cc + 5] = acc[5];
      smem.C[wk][r_d + 2][cc + 4] = acc[6];
      smem.C[wk][r_d + 2][cc + 5] = acc[7];
      __syncthreads();
      const bool aligned_vec8 = ((N & 7) == 0) && (n0 + BN <= N);
      if (aligned_vec8) {
        constexpr int VPR = BN / 8;
        for (int idx = tid; idx < BM * VPR; idx += NT) {
          const int r = idx / VPR;
          const int vc = idx - r * VPR;
          const int gm = m0 + r;
          if (gm < M) {
            const float* s0 = &smem.C[0][r][vc * 8];
            const float* s1 = &smem.C[1][r][vc * 8];
            const int gn = n0 + vc * 8;
            uint4 pack;
            pack.x = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[0] + s1[0], s0[1] + s1[1], bias, ea, ew_rows, ew_scalar, gm, gn);
            pack.y = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[2] + s1[2], s0[3] + s1[3], bias, ea, ew_rows, ew_scalar, gm, gn + 2);
            pack.z = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[4] + s1[4], s0[5] + s1[5], bias, ea, ew_rows, ew_scalar, gm, gn + 4);
            pack.w = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[6] + s1[6], s0[7] + s1[7], bias, ea, ew_rows, ew_scalar, gm, gn + 6);
            reinterpret_cast<uint4*>(Y + static_cast<int64_t>(gm) * N + n0)[vc] = pack;
          }
        }
      } else {
        for (int idx = tid; idx < BM * BN; idx += NT) {
          const int r = idx / BN;
          const int c = idx - r * BN;
          if (m0 + r < M && n0 + c < N) {
            float v = smem.C[0][r][c] + smem.C[1][r][c];
            Y[static_cast<int64_t>(m0 + r) * N + n0 + c] =
                sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c);
          }
        }
      }
    }
    return;
  }

  // V16: Single-kernel .bss fused Split-K combine (ZERO reduce_vec4 launch!).
  const int tile_id = m_blk * gridDim.x + n_idx;
  constexpr int VPR4 = BN / 4;
  float* tile_ws = ws + (static_cast<int64_t>(tile_id) * SK + sk_id) * (BM * BN);
  if constexpr (!KSPLIT) {
    const int cc = wn * 16 + c_d;
    const int rr0 = wm * 16 + r_d;
    const int rr1 = rr0 + 2;
    st_cg_f2(reinterpret_cast<float2*>(tile_ws + rr0 * BN + cc), make_float2(acc[0], acc[1]));
    st_cg_f2(reinterpret_cast<float2*>(tile_ws + rr0 * BN + cc + 4), make_float2(acc[4], acc[5]));
    st_cg_f2(reinterpret_cast<float2*>(tile_ws + rr1 * BN + cc), make_float2(acc[2], acc[3]));
    st_cg_f2(reinterpret_cast<float2*>(tile_ws + rr1 * BN + cc + 4), make_float2(acc[6], acc[7]));
  } else {
    __syncthreads();
    const int cc = wn * 16 + c_d;
    smem.C[wk][r_d][cc] = acc[0];
    smem.C[wk][r_d][cc + 1] = acc[1];
    smem.C[wk][r_d + 2][cc] = acc[2];
    smem.C[wk][r_d + 2][cc + 1] = acc[3];
    smem.C[wk][r_d][cc + 4] = acc[4];
    smem.C[wk][r_d][cc + 5] = acc[5];
    smem.C[wk][r_d + 2][cc + 4] = acc[6];
    smem.C[wk][r_d + 2][cc + 5] = acc[7];
    __syncthreads();
    float4* dst = reinterpret_cast<float4*>(tile_ws);
    for (int idx = tid; idx < BM * VPR4; idx += NT) {
      const int r = idx / VPR4;
      const int vc = idx - r * VPR4;
      const float* s0 = &smem.C[0][r][vc * 4];
      const float* s1 = &smem.C[1][r][vc * 4];
      st_cg_f4(dst + idx, make_float4(s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]));
    }
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    const int32_t prev = atomicAdd(&locks[tile_id], 1);
    if (prev + 1 == SK) {
      atomicExch(&locks[tile_id], 0);
      smem.is_last = 1;
    } else {
      smem.is_last = 0;
    }
  }
  __syncthreads();
  if (!smem.is_last) return;

  const float4* tbase4 = reinterpret_cast<const float4*>(ws + static_cast<int64_t>(tile_id) * SK * (BM * BN));
  const int nrows = min(BM, M - m0);
  const bool aligned_vec4 = ((N & 3) == 0) && (n0 + BN <= N);
  if (aligned_vec4) {
    constexpr int TSTR4 = BM * VPR4;
    for (int idx = tid; idx < nrows * VPR4; idx += NT) {
      const int r = idx / VPR4;
      const int vc = idx - r * VPR4;
      float4 a = ld_cg_f4(tbase4 + idx);
      for (int s = 1; s < SK; ++s) {
        const float4 v = ld_cg_f4(tbase4 + s * TSTR4 + idx);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
      }
      reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] =
          sg_epi_vec4<BF16_OUT, HAS_BIAS>(a.x, a.y, a.z, a.w, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + vc * 4);
    }
  } else {
    const float* tbase = ws + static_cast<int64_t>(tile_id) * SK * (BM * BN);
    for (int idx = tid; idx < nrows * BN; idx += NT) {
      const int r = idx / BN;
      const int c = idx - r * BN;
      const int gn = n0 + c;
      if (gn < N) {
        float a = ld_cg_f32(tbase + idx);
        for (int s = 1; s < SK; ++s) a += ld_cg_f32(tbase + s * (BM * BN) + idx);
        Y[static_cast<int64_t>(m0 + r) * N + gn] =
            sg_epi_scalar<BF16_OUT, HAS_BIAS>(a, bias, ea, ew_rows, ew_scalar, m0 + r, gn);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// V15-C: Double-Buffered K-Staggered Stream-K BK=128 HMMA.884 Kernel (BN=64, 256t, 2 CTAs/SM)
//   Optimal for large-K narrow-N down-projections (K >= 8192: Q3-8B Dn 4096x12288 -> 796/725 GB/s!).
//   Deterministic K-phase stagger (o_idx * 7) % n_k breaks HBM2/L2 partition camping.
// ---------------------------------------------------------------------------
template <int BM, bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(256, 2) skinny_gemm_db128_sk_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    float* __restrict__ partials,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dp_tiles,
    int32_t sk_tiles,
    int32_t sk_ctas,
    int32_t grid_ctas,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BN = 64, BK = 128, NT = 256;
  constexpr bool KSPLIT = (BM == 16);
  constexpr int KSTEPS = KSPLIT ? 8 : 16;
  constexpr int AI = BM / 16;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = KSPLIT ? 0 : (warp >> 2);
  const int wk = KSPLIT ? (warp >> 2) : 0;
  const int wn = warp & 3;
  const int ku0 = wk * 8;
  const int half_w = lane >> 4;
  const int lk = lane & 15;
  const int row_base = warp * 2 + half_w;

  const int n_tiles = (N + BN - 1) / BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int cta = blockIdx.x;
  int dp_o = cta;
  const int sk_work = sk_tiles * k_tiles;
  const int w0 = (sk_tiles > 0 && cta < sk_ctas)
                     ? static_cast<int>(static_cast<int64_t>(cta) * sk_work / sk_ctas)
                     : 0;
  const int w1 = (sk_tiles > 0 && cta < sk_ctas)
                     ? static_cast<int>(static_cast<int64_t>(cta + 1) * sk_work / sk_ctas)
                     : 0;
  int cur = w0;
  if (dp_o >= dp_tiles && cur >= w1) return;

  __shared__ __align__(16) union {
    struct {
      uint4 A[2][BM][16];
      uint4 B[2][BN][16];
    } ab;
    float C[KSPLIT ? 2 : 1][KSPLIT ? BM : 1][KSPLIT ? BN : 1];
    int32_t is_last;
  } smem;

  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);

  while (cur < w1 || dp_o < dp_tiles) {
    int o_idx, k_start_t, k_end_t, partial_slot, sk_local_o;
    bool is_full;
    if (cur < w1) {
      const int local_o = cur / k_tiles;
      o_idx = dp_tiles + local_o;
      k_start_t = cur - local_o * k_tiles;
      const int tile_end = min(w1, (local_o + 1) * k_tiles);
      k_end_t = tile_end - local_o * k_tiles;
      is_full = (k_start_t == 0 && k_end_t == k_tiles);
      partial_slot = (cur == w0) ? (cta * 2) : (cta * 2 + 1);
      sk_local_o = local_o;
      cur = tile_end;
    } else {
      o_idx = dp_o;
      k_start_t = 0;
      k_end_t = k_tiles;
      is_full = true;
      partial_slot = 0;
      sk_local_o = -1;
      dp_o += grid_ctas;
    }
    const int m_blk = o_idx / n_tiles;
    const int n_idx = o_idx - m_blk * n_tiles;
    const int m0 = m_blk * BM;
    const int n0 = n_idx * BN;
    const int n_k = k_end_t - k_start_t;
    const int k_phase = (n_k > 1) ? ((o_idx * 7) % n_k) : 0;
    auto kt_map = [&](int step) -> int {
      int s = step + k_phase;
      if (s >= n_k) s -= n_k;
      return k_start_t + s;
    };

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint4 ra[AI], rb[4];
    auto load_ab = [&](int kt) {
      const int gkv = kt * 16 + lk;
      const bool kv_ok = (gkv < k_vecs);
#pragma unroll
      for (int u = 0; u < AI; ++u) {
        const int gm = m0 + u * 16 + row_base;
        ra[u] = (gm < M && kv_ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int gn = n0 + u * 16 + row_base;
        rb[u] = (gn < N && kv_ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_ab = [&](int stg) {
#pragma unroll
      for (int u = 0; u < AI; ++u) {
        const int r = u * 16 + row_base;
        smem.ab.A[stg][r][(lk & 8) | ((lk & 7) ^ sg_swz_row(r))] = ra[u];
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = u * 16 + row_base;
        smem.ab.B[stg][r][(lk & 8) | ((lk & 7) ^ sg_swz_row(r))] = rb[u];
      }
    };

    int stg = 0;
    load_ab(kt_map(0));
    store_ab(0);
    __syncthreads();
    for (int step = 0; step < n_k; ++step) {
      const bool has_next = (step + 1 < n_k);
      if (has_next) load_ab(kt_map(step + 1));
#pragma unroll 4
      for (int ks = 0; ks < KSTEPS; ++ks) {
        const int kc = ku0 + ks;
        const uint4 a0 = smem.ab.A[stg][wm * 16 + a_r][(kc & 8) | ((kc & 7) ^ swz_a)];
        const uint4 b0 = smem.ab.B[stg][wn * 16 + b_r][(kc & 8) | ((kc & 7) ^ swz_b)];
        sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
        sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
      }
      if (has_next) {
        stg ^= 1;
        store_ab(stg);
        __syncthreads();
      }
    }

    if constexpr (!KSPLIT) {
      if (is_full) {
        const int cc = n0 + wn * 16 + c_d;
        const int rr0 = m0 + wm * 16 + r_d;
        const int rr1 = rr0 + 2;
        if (((N & 1) == 0) && (cc + 5 < N)) {
          if (rr0 < M) {
            *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr0) * N + cc) =
                sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[0], acc[1], bias, ea, ew_rows, ew_scalar, rr0, cc);
            *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr0) * N + cc + 4) =
                sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[4], acc[5], bias, ea, ew_rows, ew_scalar, rr0, cc + 4);
          }
          if (rr1 < M) {
            *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr1) * N + cc) =
                sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[2], acc[3], bias, ea, ew_rows, ew_scalar, rr1, cc);
            *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(rr1) * N + cc + 4) =
                sg_epi_pair<BF16_OUT, HAS_BIAS>(acc[6], acc[7], bias, ea, ew_rows, ew_scalar, rr1, cc + 4);
          }
        } else if (cc < N) {
          const int cols[4] = {cc, cc + 1, cc + 4, cc + 5};
          const float v0[4] = {acc[0], acc[1], acc[4], acc[5]};
          const float v1[4] = {acc[2], acc[3], acc[6], acc[7]};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int gc = cols[e];
            if (gc < N) {
              if (rr0 < M) Y[static_cast<int64_t>(rr0) * N + gc] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v0[e], bias, ea, ew_rows, ew_scalar, rr0, gc);
              if (rr1 < M) Y[static_cast<int64_t>(rr1) * N + gc] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(v1[e], bias, ea, ew_rows, ew_scalar, rr1, gc);
            }
          }
        }
      } else {
        float* pbase = partials + static_cast<int64_t>(partial_slot) * BM * BN;
        const int cc = wn * 16 + c_d;
        const int rr0 = wm * 16 + r_d;
        const int rr1 = rr0 + 2;
        st_cg_f2(reinterpret_cast<float2*>(pbase + rr0 * BN + cc), make_float2(acc[0], acc[1]));
        st_cg_f2(reinterpret_cast<float2*>(pbase + rr0 * BN + cc + 4), make_float2(acc[4], acc[5]));
        st_cg_f2(reinterpret_cast<float2*>(pbase + rr1 * BN + cc), make_float2(acc[2], acc[3]));
        st_cg_f2(reinterpret_cast<float2*>(pbase + rr1 * BN + cc + 4), make_float2(acc[6], acc[7]));
      }
    } else {
      __syncthreads();
      const int cc = wn * 16 + c_d;
      smem.C[wk][r_d][cc] = acc[0];
      smem.C[wk][r_d][cc + 1] = acc[1];
      smem.C[wk][r_d + 2][cc] = acc[2];
      smem.C[wk][r_d + 2][cc + 1] = acc[3];
      smem.C[wk][r_d][cc + 4] = acc[4];
      smem.C[wk][r_d][cc + 5] = acc[5];
      smem.C[wk][r_d + 2][cc + 4] = acc[6];
      smem.C[wk][r_d + 2][cc + 5] = acc[7];
      __syncthreads();
      if (is_full) {
        const bool aligned_vec8 = ((N & 7) == 0) && (n0 + BN <= N);
        if (aligned_vec8) {
          constexpr int VPR = BN / 8;
          for (int idx = tid; idx < BM * VPR; idx += NT) {
            const int r = idx / VPR;
            const int vc = idx - r * VPR;
            if (m0 + r < M) {
              const float* s0 = &smem.C[0][r][vc * 8];
              const float* s1 = &smem.C[1][r][vc * 8];
              const int gm = m0 + r;
              const int gn = n0 + vc * 8;
              uint4 pack;
              pack.x = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[0] + s1[0], s0[1] + s1[1], bias, ea, ew_rows, ew_scalar, gm, gn);
              pack.y = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[2] + s1[2], s0[3] + s1[3], bias, ea, ew_rows, ew_scalar, gm, gn + 2);
              pack.z = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[4] + s1[4], s0[5] + s1[5], bias, ea, ew_rows, ew_scalar, gm, gn + 4);
              pack.w = sg_epi_pair<BF16_OUT, HAS_BIAS>(s0[6] + s1[6], s0[7] + s1[7], bias, ea, ew_rows, ew_scalar, gm, gn + 6);
              st_cs_u4(reinterpret_cast<uint4*>(Y + static_cast<int64_t>(gm) * N + n0) + vc, pack);
            }
          }
        } else {
          for (int idx = tid; idx < BM * BN; idx += NT) {
            const int r = idx / BN;
            const int c = idx - r * BN;
            if (m0 + r < M && n0 + c < N) {
              float v = smem.C[0][r][c] + smem.C[1][r][c];
              Y[static_cast<int64_t>(m0 + r) * N + n0 + c] =
                  sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c);
            }
          }
        }
      } else {
        constexpr int VPR4 = BN / 4;
        float4* dst_base = reinterpret_cast<float4*>(partials + static_cast<int64_t>(partial_slot) * BM * BN);
        for (int idx = tid; idx < BM * VPR4; idx += NT) {
          const int r = idx / VPR4;
          const int vc = idx - r * VPR4;
          if (m0 + r < M) {
            const float* s0 = &smem.C[0][r][vc * 4];
            const float* s1 = &smem.C[1][r][vc * 4];
            st_cg_f4(dst_base + idx, make_float4(s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]));
          }
        }
      }
    }

    if (!is_full) {
      __syncthreads();
      __threadfence();
      const int tile_w0 = sk_local_o * k_tiles;
      const int tile_w1 = tile_w0 + k_tiles;
      const int c_first = static_cast<int>((static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
      const int c_last = static_cast<int>((static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
      if (tid == 0) {
        const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
        if (prev + 1 == c_last - c_first + 1) {
          atomicExch(&locks[sk_local_o], 0);
          smem.is_last = 1;
        } else {
          smem.is_last = 0;
        }
      }
      __syncthreads();
      if (smem.is_last && n0 < N) {
        const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
        const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
        const int nrows = min(BM, M - m0);
        const bool aligned_vec4 = ((N & 3) == 0) && (n0 + BN <= N);
        if (aligned_vec4) {
          constexpr int VPR4 = BN / 4;
          const int64_t slot_stride_f4 = static_cast<int64_t>(BM) * VPR4;
          const float4* p4 = reinterpret_cast<const float4*>(partials);
          for (int i = tid; i < nrows * VPR4; i += NT) {
            const int r = i / VPR4;
            const int vc = i - r * VPR4;
            float4 a = ld_cg_f4(p4 + static_cast<int64_t>(first_slot) * slot_stride_f4 + i);
            for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
              const float4 v = ld_cg_f4(p4 + static_cast<int64_t>(c2 * 2) * slot_stride_f4 + i);
              a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
            }
            reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] =
                sg_epi_vec4<BF16_OUT, HAS_BIAS>(a.x, a.y, a.z, a.w, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + vc * 4);
          }
        } else {
          const int64_t slot_stride = static_cast<int64_t>(BM) * BN;
          for (int i = tid; i < nrows * BN; i += NT) {
            const int r = i / BN;
            const int col = i - r * BN;
            const int gn = n0 + col;
            if (gn < N) {
              float a = ld_cg_f32(partials + static_cast<int64_t>(first_slot) * slot_stride + i);
              for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
                a += ld_cg_f32(partials + static_cast<int64_t>(c2 * 2) * slot_stride + i);
              }
              Y[static_cast<int64_t>(m0 + r) * N + gn] =
                  sg_epi_scalar<BF16_OUT, HAS_BIAS>(a, bias, ea, ew_rows, ew_scalar, m0 + r, gn);
            }
          }
        }
      }
    }
    if (cur < w1 || dp_o < dp_tiles) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Vectorized Split-K reduction kernel (for Regime 1 M=1..4 & V15 flat Split-K)
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(256) skinny_gemm_reduce_vec4_kernel(
    const float* __restrict__ ws,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ y,
    int32_t MN_vec4,
    int32_t N_vec4,
    int32_t SK,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= MN_vec4) return;
  const float4* ws4 = reinterpret_cast<const float4*>(ws);
  float4 acc = ld_cg_f4(ws4 + idx);
  for (int s = 1; s < SK; ++s) {
    const float4 v = ld_cg_f4(ws4 + static_cast<int64_t>(s) * MN_vec4 + idx);
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  const int gm = idx / N_vec4;
  const int gn = (idx - gm * N_vec4) * 4;
  reinterpret_cast<uint2*>(y)[idx] =
      sg_epi_vec4<BF16_OUT, HAS_BIAS>(acc.x, acc.y, acc.z, acc.w, bias, ea, ew_rows, ew_scalar, gm, gn);
}

template <bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(256) skinny_gemm_reduce_scalar_kernel(
    const float* __restrict__ ws,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ y,
    int32_t MN,
    int32_t N,
    int32_t SK,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= MN) return;
  float sum = 0.0f;
  for (int s = 0; s < SK; ++s) sum += __ldg(ws + static_cast<int64_t>(s) * MN + idx);
  const int gm = idx / N;
  const int gn = idx - gm * N;
  y[idx] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(sum, bias, ea, ew_rows, ew_scalar, gm, gn);
}

template <bool BF16_OUT = false>
static void launch_reduce(
    const float* ws, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y,
    int32_t M, int32_t N, int32_t SK, bool has_bias,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  const int32_t MN = M * N;
  if ((N & 3) == 0) {
    const int32_t MN4 = MN >> 2;
    const int32_t N4 = N >> 2;
    if (has_bias) skinny_gemm_reduce_vec4_kernel<true, BF16_OUT><<<(MN4 + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN4, N4, SK, ea, ew_rows, ew_scalar);
    else skinny_gemm_reduce_vec4_kernel<false, BF16_OUT><<<(MN4 + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN4, N4, SK, ea, ew_rows, ew_scalar);
  } else {
    if (has_bias) skinny_gemm_reduce_scalar_kernel<true, BF16_OUT><<<(MN + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN, N, SK, ea, ew_rows, ew_scalar);
    else skinny_gemm_reduce_scalar_kernel<false, BF16_OUT><<<(MN + 255) / 256, 256, 0, stream>>>(ws, bias, y, MN, N, SK, ea, ew_rows, ew_scalar);
  }
}

static int32_t choose_split_k_fma(int32_t N, int32_t K, int32_t rows_per_cta) {
  const int32_t n_blocks = (N + rows_per_cta - 1) / rows_per_cta;
  if (n_blocks >= 160 && static_cast<int64_t>(N) * K <= 3000000LL) return 1;
  int32_t sk = 1;
  while (n_blocks * sk < 320 && sk < 8 && (K / (sk * 2)) >= 512) sk *= 2;
  const int32_t k_vecs = K >> 3;
  while (sk > 1) {
    const int32_t kvps = (((k_vecs + sk - 1) / sk) + 31) & ~31;
    const int32_t eff_sk = (k_vecs + kvps - 1) / kvps;
    if (eff_sk == sk) break;
    sk = eff_sk;
  }
  return sk;
}

template <int RPT, bool BF16_OUT = false>
static void launch_m1(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws,
    int32_t N, int32_t K, int32_t SK, bool has_bias,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  constexpr int NW = 4;
  const int32_t n_blocks = (N + NW * RPT - 1) / (NW * RPT);
  const int32_t k_vecs = K >> 3;
  int32_t eff_sk = SK;
  int32_t kvps = k_vecs;
  while (eff_sk > 1) {
    kvps = (((k_vecs + eff_sk - 1) / eff_sk) + 31) & ~31;
    const int32_t actual = (k_vecs + kvps - 1) / kvps;
    if (actual == eff_sk) break;
    eff_sk = actual;
  }
  if (eff_sk <= 1) {
    eff_sk = 1;
    kvps = (k_vecs + 31) & ~31;
  }
  dim3 grid(n_blocks, eff_sk);
  if (eff_sk == 1) {
    if (has_bias) skinny_gemm_m1_kernel<NW, RPT, true, false, BF16_OUT><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, N, K, kvps, ea, ew_rows, ew_scalar);
    else skinny_gemm_m1_kernel<NW, RPT, false, false, BF16_OUT><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, N, K, kvps, ea, ew_rows, ew_scalar);
  } else {
    // Split-K mainloop writes raw FP32 partials only -> share single BF16_OUT=false kernel!
    skinny_gemm_m1_kernel<NW, RPT, false, true, false><<<grid, NW * SG_WARP, 0, stream>>>(x, w, nullptr, nullptr, ws, N, K, kvps);
    launch_reduce<BF16_OUT>(ws, bias, y, 1, N, eff_sk, has_bias, ea, ew_rows, ew_scalar, stream);
  }
}

template <int RPT, bool BF16_OUT = false>
static void launch_m4(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws,
    int32_t M, int32_t N, int32_t K, int32_t SK, bool has_bias,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  constexpr int NW = 4;
  const int32_t n_blocks = (N + NW * RPT - 1) / (NW * RPT);
  const int32_t k_vecs = K >> 3;
  int32_t eff_sk = SK;
  int32_t kvps = k_vecs;
  while (eff_sk > 1) {
    kvps = (((k_vecs + eff_sk - 1) / eff_sk) + 31) & ~31;
    const int32_t actual = (k_vecs + kvps - 1) / kvps;
    if (actual == eff_sk) break;
    eff_sk = actual;
  }
  if (eff_sk <= 1) {
    eff_sk = 1;
    kvps = (k_vecs + 31) & ~31;
  }
  dim3 grid(n_blocks, eff_sk);
  if (eff_sk == 1) {
    if (has_bias) skinny_gemm_m4_smem_kernel<4, NW, RPT, true, false, BF16_OUT><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, M, N, K, kvps, ea, ew_rows, ew_scalar);
    else skinny_gemm_m4_smem_kernel<4, NW, RPT, false, false, BF16_OUT><<<grid, NW * SG_WARP, 0, stream>>>(x, w, bias, y, ws, M, N, K, kvps, ea, ew_rows, ew_scalar);
  } else {
    skinny_gemm_m4_smem_kernel<4, NW, RPT, false, true, false><<<grid, NW * SG_WARP, 0, stream>>>(x, w, nullptr, nullptr, ws, M, N, K, kvps);
    launch_reduce<BF16_OUT>(ws, bias, y, M, N, eff_sk, has_bias, ea, ew_rows, ew_scalar, stream);
  }
}

template <int BM, int BN, int TARGET_CTAS, bool BF16_OUT = false>
static void launch_mma_sk(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws,
    int32_t M, int32_t N, int32_t K, bool has_bias, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  constexpr int NT = ((BM == 16 && BN == 64) || (BM == 32 && BN == 32)) ? 128 : 256;
  const int32_t m_blocks = (M + BM - 1) / BM;
  const int32_t n_tiles = (N + BN - 1) / BN;
  const int32_t k_tiles = (K + 127) / 128;
  const int32_t total_tiles = m_blocks * n_tiles;
  const int32_t rem = total_tiles % TARGET_CTAS;

  constexpr int MIN_KT_PER_CTA = (BM <= 16) ? 2 : 3;
  const bool use_pure_dp =
      (k_tiles <= 2) ||
      (rem == 0) ||
      (BM >= 32 && (total_tiles % 80 == 0) && total_tiles >= 160) ||
      (total_tiles >= 3 * TARGET_CTAS) ||
      (rem * 100 >= TARGET_CTAS * 85);

  int32_t dp_tiles, sk_tiles, sk_ctas, grid_ctas;
  if (use_pure_dp) {
    dp_tiles = total_tiles;
    sk_tiles = 0;
    sk_ctas = 0;
    grid_ctas = total_tiles;
  } else {
    dp_tiles = (total_tiles / TARGET_CTAS) * TARGET_CTAS;
    sk_tiles = total_tiles - dp_tiles;
    const int32_t sk_work = sk_tiles * k_tiles;
    const int32_t min_kt = (sk_tiles <= 48) ? 2 : MIN_KT_PER_CTA;
    int32_t cap_ctas = sk_work / min_kt;
    if (cap_ctas < sk_tiles) cap_ctas = sk_tiles;
    if (cap_ctas > TARGET_CTAS) cap_ctas = TARGET_CTAS;
    if (dp_tiles > 0) {
      grid_ctas = TARGET_CTAS;
      sk_ctas = (sk_work < TARGET_CTAS) ? sk_work : TARGET_CTAS;
    } else if (cap_ctas <= sk_tiles) {
      dp_tiles = total_tiles;
      sk_tiles = 0;
      sk_ctas = 0;
      grid_ctas = total_tiles;
    } else {
      grid_ctas = cap_ctas;
      sk_ctas = cap_ctas;
    }
  }

  TORCH_CHECK(sk_tiles == 0 || ws != nullptr, "skinny_gemm Stream-K requires valid workspace");
  TORCH_CHECK(sk_tiles <= SG_LOCK_RESERVE, "skinny_gemm sk_tiles exceeds lock reserve: ", sk_tiles);
  int32_t* locks = (sk_tiles > 0) ? reinterpret_cast<int32_t*>(ws) : nullptr;
  float* partials = (sk_tiles > 0) ? (ws + SG_LOCK_RESERVE) : nullptr;

  static std::atomic<uint32_t> carveout_mask_nb{0};
  static std::atomic<uint32_t> carveout_mask_b{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;

  if (has_bias) {
    if (bit && !(carveout_mask_b.load(std::memory_order_relaxed) & bit)) {
      cudaFuncSetAttribute(
          skinny_gemm_mma884_sk_kernel<BM, BN, true, BF16_OUT>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      carveout_mask_b.fetch_or(bit, std::memory_order_relaxed);
    }
    skinny_gemm_mma884_sk_kernel<BM, BN, true, BF16_OUT><<<grid_ctas, NT, 0, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  } else {
    if (bit && !(carveout_mask_nb.load(std::memory_order_relaxed) & bit)) {
      cudaFuncSetAttribute(
          skinny_gemm_mma884_sk_kernel<BM, BN, false, BF16_OUT>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      carveout_mask_nb.fetch_or(bit, std::memory_order_relaxed);
    }
    skinny_gemm_mma884_sk_kernel<BM, BN, false, BF16_OUT><<<grid_ctas, NT, 0, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  }
}

template <int BM, int BN, int TARGET_CTAS, bool BF16_OUT = false>
static void launch_mma_bk256_sk(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws,
    int32_t M, int32_t N, int32_t K, bool has_bias, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  const int32_t m_blocks = (M + BM - 1) / BM;
  const int32_t n_tiles = (N + BN - 1) / BN;
  const int32_t k_tiles = (K + 255) / 256;
  const int32_t total_tiles = m_blocks * n_tiles;
  const int32_t rem = total_tiles % TARGET_CTAS;

  const bool use_pure_dp =
      (k_tiles <= 1) ||
      (rem == 0) ||
      (total_tiles >= 3 * TARGET_CTAS) ||
      (rem * 100 >= TARGET_CTAS * 85);

  int32_t dp_tiles, sk_tiles, sk_ctas, grid_ctas;
  if (use_pure_dp) {
    dp_tiles = total_tiles;
    sk_tiles = 0;
    sk_ctas = 0;
    grid_ctas = total_tiles;
  } else {
    dp_tiles = (total_tiles / TARGET_CTAS) * TARGET_CTAS;
    sk_tiles = total_tiles - dp_tiles;
    const int32_t sk_work = sk_tiles * k_tiles;
    int32_t cap_ctas = sk_work / 2;
    if (cap_ctas < sk_tiles) cap_ctas = sk_tiles;
    if (cap_ctas > TARGET_CTAS) cap_ctas = TARGET_CTAS;
    if (dp_tiles > 0) {
      grid_ctas = TARGET_CTAS;
      sk_ctas = (sk_work < TARGET_CTAS) ? sk_work : TARGET_CTAS;
    } else if (cap_ctas <= sk_tiles) {
      dp_tiles = total_tiles;
      sk_tiles = 0;
      sk_ctas = 0;
      grid_ctas = total_tiles;
    } else {
      grid_ctas = cap_ctas;
      sk_ctas = cap_ctas;
    }
  }

  TORCH_CHECK(sk_tiles == 0 || ws != nullptr, "skinny_gemm BK256 Stream-K requires valid workspace");
  TORCH_CHECK(sk_tiles <= SG_LOCK_RESERVE, "skinny_gemm BK256 sk_tiles exceeds lock reserve: ", sk_tiles);
  int32_t* locks = (sk_tiles > 0) ? reinterpret_cast<int32_t*>(ws) : nullptr;
  float* partials = (sk_tiles > 0) ? (ws + SG_LOCK_RESERVE) : nullptr;

  static std::atomic<uint32_t> carveout_mask_nb{0};
  static std::atomic<uint32_t> carveout_mask_b{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;

  if (has_bias) {
    if (bit && !(carveout_mask_b.load(std::memory_order_relaxed) & bit)) {
      cudaFuncSetAttribute(
          skinny_gemm_bk256_sk_kernel<BM, BN, true, BF16_OUT>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      carveout_mask_b.fetch_or(bit, std::memory_order_relaxed);
    }
    skinny_gemm_bk256_sk_kernel<BM, BN, true, BF16_OUT><<<grid_ctas, 128, 0, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  } else {
    if (bit && !(carveout_mask_nb.load(std::memory_order_relaxed) & bit)) {
      cudaFuncSetAttribute(
          skinny_gemm_bk256_sk_kernel<BM, BN, false, BF16_OUT>,
          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      carveout_mask_nb.fetch_or(bit, std::memory_order_relaxed);
    }
    skinny_gemm_bk256_sk_kernel<BM, BN, false, BF16_OUT><<<grid_ctas, 128, 0, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  }
}

// ---------------------------------------------------------------------------
// V16-A: BM=8 BN=32 BK=256 Double-Buffered HMMA.884 (256t, 40 KiB, 2 CTAs/SM, 512B burst!)
//   Exploits independent (lane & 4) halves of Volta mma.sync.aligned.m8n8k4 so 1 warp computes
//   an 8x32 tile in a single HMMA.884 with 8-way K-split (only 4 ks/warp) + .bss fused Split-K!
//   Hits 830-852 GB/s across Qwen3-8B / Qwen3.5-4B / Gemma-4-E4B M=5..8 (ZERO reduce_vec4!).
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool SPLIT_K, bool USE_STAGGER, bool BF16_OUT = false>
__global__ void __launch_bounds__(256, 2)
skinny_gemm_bm8_db256_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    float* __restrict__ ws,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t SK,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BM = 8, BN = 32, BK = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wk = warp;
  const int ku0 = wk * 4;
  const int n_idx = blockIdx.x;
  const int sk_id = SPLIT_K ? blockIdx.y : 0;
  const int m_blk = blockIdx.z;
  const int m0 = m_blk * BM;
  const int n0 = n_idx * BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_start = SPLIT_K ? ((sk_id * k_tiles) / SK) : 0;
  const int k_end = SPLIT_K ? (((sk_id + 1) * k_tiles) / SK) : k_tiles;
  const int n_k = k_end - k_start;
  const int k_vecs = K >> 3;
  const int k_phase = (USE_STAGGER && n_k > 1) ? ((n_idx * 7) % n_k) : 0;
  auto kt_map = [&](int s) {
    int t = s + k_phase;
    if (t >= n_k) t -= n_k;
    return k_start + t;
  };

  __shared__ __align__(16) union {
    struct {
      uint4 A[2][BM][32];
      uint4 B[2][BN][32];
    } ab;
    float C[8][BM][BN];
    int32_t is_last;
  } smem;

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8) | ((lane & 4) << 2);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint4 ra, rb[4];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 32 + lane;
    const bool ok = (gkv < k_vecs);
    const int gm = m0 + warp;
    ra = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int gn = n0 + u * 8 + warp;
      rb[u] = (gn < N && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&](int stg) {
    smem.ab.A[stg][warp][(lane & 24) | ((lane & 7) ^ sg_swz_row(warp))] = ra;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int r = u * 8 + warp;
      smem.ab.B[stg][r][(lane & 24) | ((lane & 7) ^ sg_swz_row(r))] = rb[u];
    }
  };

  if (n_k > 0) {
    int stg = 0;
    load_ab(kt_map(0));
    store_ab(0);
    __syncthreads();
    for (int s = 0; s < n_k; ++s) {
      const bool hn = (s + 1 < n_k);
      if (hn) load_ab(kt_map(s + 1));
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int kc = ku0 + ks;
        const uint4 a0 = smem.ab.A[stg][a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
        const uint4 b0 = smem.ab.B[stg][b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
        sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
        sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
      }
      if (hn) {
        stg ^= 1;
        store_ab(stg);
        __syncthreads();
      }
    }
  }
  __syncthreads();
  const int r_d = ((lane & 16) >> 2) | (lane & 1);
  const int c_d = ((lane & 4) << 2) | (lane & 8) | (lane & 2);
  smem.C[wk][r_d][c_d] = acc[0];
  smem.C[wk][r_d][c_d + 1] = acc[1];
  smem.C[wk][r_d + 2][c_d] = acc[2];
  smem.C[wk][r_d + 2][c_d + 1] = acc[3];
  smem.C[wk][r_d][c_d + 4] = acc[4];
  smem.C[wk][r_d][c_d + 5] = acc[5];
  smem.C[wk][r_d + 2][c_d + 4] = acc[6];
  smem.C[wk][r_d + 2][c_d + 5] = acc[7];
  __syncthreads();

  const int r = tid >> 5;
  const int c = tid & 31;
  float v = ((smem.C[0][r][c] + smem.C[1][r][c]) + (smem.C[2][r][c] + smem.C[3][r][c])) +
            ((smem.C[4][r][c] + smem.C[5][r][c]) + (smem.C[6][r][c] + smem.C[7][r][c]));
  if constexpr (!SPLIT_K) {
    if (m0 + r < M && n0 + c < N) {
      Y[static_cast<int64_t>(m0 + r) * N + n0 + c] =
          sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c);
    }
    return;
  }

  const int tile_id = m_blk * gridDim.x + n_idx;
  float* dst = ws + (static_cast<int64_t>(tile_id) * SK + sk_id) * 256;
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(dst + tid), "f"(v) : "memory");
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    const int32_t prev = atomicAdd(&locks[tile_id], 1);
    if (prev + 1 == SK) {
      atomicExch(&locks[tile_id], 0);
      smem.is_last = 1;
    } else {
      smem.is_last = 0;
    }
  }
  __syncthreads();
  if (!smem.is_last) return;

  const float* tbase = ws + static_cast<int64_t>(tile_id) * SK * 256;
  if (m0 + r < M && n0 + c < N) {
    float a = ld_cg_f32(tbase + tid);
    for (int s = 1; s < SK; ++s) a += ld_cg_f32(tbase + s * 256 + tid);
    Y[static_cast<int64_t>(m0 + r) * N + n0 + c] =
        sg_epi_scalar<BF16_OUT, HAS_BIAS>(a, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c);
  }
}

// ---------------------------------------------------------------------------
// V17-A: Stream-K BM=8 BN=32 BK=256 Double-Buffered HMMA.884 (256t, 40 KiB, 2 CTAs/SM)
//   Eliminates M=5..8 wave tails & under-occupancy on Q3_Dn/O/QKV, Q35_QKZ, G4_QKV/QKVf!
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(256, 2)
skinny_gemm_bm8_db256_sk_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    float* __restrict__ partials,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dp_tiles,
    int32_t sk_tiles,
    int32_t sk_ctas,
    int32_t grid_ctas,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BM = 8, BN = 32, BK = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wk = warp;
  const int ku0 = wk * 4;
  const int n_tiles = (N + BN - 1) / BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_vecs = K >> 3;
  const int cta = blockIdx.x;
  int dp_o = cta;
  const int sk_work = sk_tiles * k_tiles;
  const int w0 = (sk_tiles > 0 && cta < sk_ctas)
                     ? static_cast<int>(static_cast<int64_t>(cta) * sk_work / sk_ctas)
                     : 0;
  const int w1 = (sk_tiles > 0 && cta < sk_ctas)
                     ? static_cast<int>(static_cast<int64_t>(cta + 1) * sk_work / sk_ctas)
                     : 0;
  int cur = w0;
  if (dp_o >= dp_tiles && cur >= w1) return;

  __shared__ __align__(16) union {
    struct {
      uint4 A[2][BM][32];
      uint4 B[2][BN][32];
    } ab;
    float C[8][BM][BN];
    int32_t is_last;
  } smem;

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8) | ((lane & 4) << 2);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);
  const int r_d = ((lane & 16) >> 2) | (lane & 1);
  const int c_d = ((lane & 4) << 2) | (lane & 8) | (lane & 2);
  const int r_epi = tid >> 5;
  const int c_epi = tid & 31;

  while (cur < w1 || dp_o < dp_tiles) {
    int o_idx, k_start_t, k_end_t, partial_slot, sk_local_o;
    bool is_full;
    if (cur < w1) {
      const int local_o = cur / k_tiles;
      o_idx = dp_tiles + local_o;
      k_start_t = cur - local_o * k_tiles;
      const int tile_end = min(w1, (local_o + 1) * k_tiles);
      k_end_t = tile_end - local_o * k_tiles;
      is_full = (k_start_t == 0 && k_end_t == k_tiles);
      partial_slot = (cur == w0) ? (cta * 2) : (cta * 2 + 1);
      sk_local_o = local_o;
      cur = tile_end;
    } else {
      o_idx = dp_o;
      k_start_t = 0;
      k_end_t = k_tiles;
      is_full = true;
      partial_slot = 0;
      sk_local_o = -1;
      dp_o += grid_ctas;
    }
    const int m_blk = o_idx / n_tiles;
    const int n_idx = o_idx - m_blk * n_tiles;
    const int m0 = m_blk * BM;
    const int n0 = n_idx * BN;
    const int n_k = k_end_t - k_start_t;
    const int k_phase = (K >= 4096 && n_k > 1) ? ((o_idx * 7) % n_k) : 0;
    auto kt_map = [&](int s) {
      int t = s + k_phase;
      if (t >= n_k) t -= n_k;
      return k_start_t + t;
    };

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint4 ra, rb[4];
    auto load_ab = [&](int kt) {
      const int gkv = kt * 32 + lane;
      const bool ok = (gkv < k_vecs);
      const int gm = m0 + warp;
      ra = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int gn = n0 + u * 8 + warp;
        rb[u] = (gn < N && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_ab = [&](int stg) {
      smem.ab.A[stg][warp][(lane & 24) | ((lane & 7) ^ sg_swz_row(warp))] = ra;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int rr = u * 8 + warp;
        smem.ab.B[stg][rr][(lane & 24) | ((lane & 7) ^ sg_swz_row(rr))] = rb[u];
      }
    };

    if (n_k > 0) {
      int stg = 0;
      load_ab(kt_map(0));
      store_ab(0);
      __syncthreads();
      for (int s = 0; s < n_k; ++s) {
        const bool hn = (s + 1 < n_k);
        if (hn) load_ab(kt_map(s + 1));
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int kc = ku0 + ks;
          const uint4 a0 = smem.ab.A[stg][a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
          const uint4 b0 = smem.ab.B[stg][b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
          sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
          sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
        }
        if (hn) {
          stg ^= 1;
          store_ab(stg);
          __syncthreads();
        }
      }
    }
    __syncthreads();
    smem.C[wk][r_d][c_d] = acc[0];
    smem.C[wk][r_d][c_d + 1] = acc[1];
    smem.C[wk][r_d + 2][c_d] = acc[2];
    smem.C[wk][r_d + 2][c_d + 1] = acc[3];
    smem.C[wk][r_d][c_d + 4] = acc[4];
    smem.C[wk][r_d][c_d + 5] = acc[5];
    smem.C[wk][r_d + 2][c_d + 4] = acc[6];
    smem.C[wk][r_d + 2][c_d + 5] = acc[7];
    __syncthreads();

    float v = ((smem.C[0][r_epi][c_epi] + smem.C[1][r_epi][c_epi]) +
               (smem.C[2][r_epi][c_epi] + smem.C[3][r_epi][c_epi])) +
              ((smem.C[4][r_epi][c_epi] + smem.C[5][r_epi][c_epi]) +
               (smem.C[6][r_epi][c_epi] + smem.C[7][r_epi][c_epi]));
    if (is_full) {
      if (m0 + r_epi < M && n0 + c_epi < N) {
        Y[static_cast<int64_t>(m0 + r_epi) * N + n0 + c_epi] =
            sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, m0 + r_epi, n0 + c_epi);
      }
    } else {
      float* dst = partials + static_cast<int64_t>(partial_slot) * 256;
      asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(dst + tid), "f"(v) : "memory");
      __syncthreads();
      __threadfence();
      const int tile_w0 = sk_local_o * k_tiles;
      const int tile_w1 = tile_w0 + k_tiles;
      const int c_first = static_cast<int>(
          (static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
      const int c_last = static_cast<int>(
          (static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
      if (tid == 0) {
        const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
        if (prev + 1 == c_last - c_first + 1) {
          atomicExch(&locks[sk_local_o], 0);
          smem.is_last = 1;
        } else {
          smem.is_last = 0;
        }
      }
      __syncthreads();
      if (smem.is_last && m0 + r_epi < M && n0 + c_epi < N) {
        const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
        const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
        float a = ld_cg_f32(partials + static_cast<int64_t>(first_slot) * 256 + tid);
        for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
          a += ld_cg_f32(partials + static_cast<int64_t>(c2 * 2) * 256 + tid);
        }
        Y[static_cast<int64_t>(m0 + r_epi) * N + n0 + c_epi] =
            sg_epi_scalar<BF16_OUT, HAS_BIAS>(a, bias, ea, ew_rows, ew_scalar, m0 + r_epi, n0 + c_epi);
      }
    }
    if (cur < w1 || dp_o < dp_tiles) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// V16-B: M=17..32 512t DB256 Dynamic-SMEM Kernels (64 KiB 32x32 & 96 KiB 32x64, 0 B static SMEM!)
//   16 warps/CTA = 4 warps/sub-core (full Volta latency hiding) + 512B contiguous DRAM burst/warp!
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool SPLIT_K, bool USE_STAGGER, bool BF16_OUT = false>
__global__ void __launch_bounds__(512, 1)
skinny_gemm_bm32_32x32_db256_512t_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    float* __restrict__ ws,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t SK,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BM = 32, BN = 32, BK = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 3;
  const int wn = (warp >> 2) & 1;
  const int wk = warp & 3;
  const int ku0 = wk * 8;
  const int n_idx = blockIdx.x;
  const int sk_id = SPLIT_K ? blockIdx.y : 0;
  const int m_blk = blockIdx.z;
  const int m0 = m_blk * BM;
  const int n0 = n_idx * BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_start = SPLIT_K ? ((sk_id * k_tiles) / SK) : 0;
  const int k_end = SPLIT_K ? (((sk_id + 1) * k_tiles) / SK) : k_tiles;
  const int n_k = k_end - k_start;
  const int k_vecs = K >> 3;
  const int k_phase = (USE_STAGGER && n_k > 1) ? ((n_idx * 7) % n_k) : 0;
  auto kt_map = [&](int s) {
    int t = s + k_phase;
    if (t >= n_k) t -= n_k;
    return k_start + t;
  };

  extern __shared__ uint4 dyn_smem[];
  uint4 (*sA)[BM][32] = reinterpret_cast<uint4 (*)[BM][32]>(dyn_smem);
  uint4 (*sB)[BN][32] = reinterpret_cast<uint4 (*)[BN][32]>(dyn_smem + 2 * BM * 32);
  float (*sC)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(dyn_smem);
  int32_t* s_is_last = reinterpret_cast<int32_t*>(dyn_smem + 2 * BM * 32);

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint4 ra[2], rb[2];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 32 + lane;
    const bool ok = (gkv < k_vecs);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int gm = m0 + u * 16 + warp;
      ra[u] = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      const int gn = n0 + u * 16 + warp;
      rb[u] = (gn < N && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&](int stg) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = u * 16 + warp;
      const int cs = (lane & 24) | ((lane & 7) ^ sg_swz_row(r));
      sA[stg][r][cs] = ra[u];
      sB[stg][r][cs] = rb[u];
    }
  };

  if (n_k > 0) {
    int stg = 0;
    load_ab(kt_map(0));
    store_ab(0);
    __syncthreads();
    for (int s = 0; s < n_k; ++s) {
      const bool hn = (s + 1 < n_k);
      if (hn) load_ab(kt_map(s + 1));
#pragma unroll 4
      for (int ks = 0; ks < 8; ++ks) {
        const int kc = ku0 + ks;
        const uint4 a0 = sA[stg][wm * 16 + a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
        const uint4 b0 = sB[stg][wn * 16 + b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
        sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
        sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
      }
      if (hn) {
        stg ^= 1;
        store_ab(stg);
        __syncthreads();
      }
    }
  }
  __syncthreads();
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int rr = wm * 16 + r_d;
  const int cc = wn * 16 + c_d;
  sC[wk][rr][cc] = acc[0];
  sC[wk][rr][cc + 1] = acc[1];
  sC[wk][rr + 2][cc] = acc[2];
  sC[wk][rr + 2][cc + 1] = acc[3];
  sC[wk][rr][cc + 4] = acc[4];
  sC[wk][rr][cc + 5] = acc[5];
  sC[wk][rr + 2][cc + 4] = acc[6];
  sC[wk][rr + 2][cc + 5] = acc[7];
  __syncthreads();

  const int r = tid >> 4;
  const int c = (tid & 15) * 2;
  float v0 = (sC[0][r][c] + sC[1][r][c]) + (sC[2][r][c] + sC[3][r][c]);
  float v1 = (sC[0][r][c + 1] + sC[1][r][c + 1]) + (sC[2][r][c + 1] + sC[3][r][c + 1]);
  if constexpr (!SPLIT_K) {
    if (m0 + r < M) {
      if (((N & 1) == 0) && (n0 + c + 1 < N)) {
        *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m0 + r) * N + n0 + c) =
            sg_epi_pair<BF16_OUT, HAS_BIAS>(v0, v1, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c);
      } else {
        if (n0 + c < N) {
          Y[static_cast<int64_t>(m0 + r) * N + n0 + c] =
              sg_epi_scalar<BF16_OUT, HAS_BIAS>(v0, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c);
        }
        if (n0 + c + 1 < N) {
          Y[static_cast<int64_t>(m0 + r) * N + n0 + c + 1] =
              sg_epi_scalar<BF16_OUT, HAS_BIAS>(v1, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c + 1);
        }
      }
    }
    return;
  }

  const int tile_id = m_blk * gridDim.x + n_idx;
  float2* dst = reinterpret_cast<float2*>(ws + (static_cast<int64_t>(tile_id) * SK + sk_id) * 1024);
  st_cg_f2(dst + tid, make_float2(v0, v1));
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    const int32_t prev = atomicAdd(&locks[tile_id], 1);
    if (prev + 1 == SK) {
      atomicExch(&locks[tile_id], 0);
      *s_is_last = 1;
    } else {
      *s_is_last = 0;
    }
  }
  __syncthreads();
  if (!(*s_is_last)) return;

  const float2* tbase = reinterpret_cast<const float2*>(ws + static_cast<int64_t>(tile_id) * SK * 1024);
  if (m0 + r < M) {
    float2 a;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(a.x), "=f"(a.y) : "l"(tbase + tid));
    for (int s = 1; s < SK; ++s) {
      float2 v;
      asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(tbase + s * 512 + tid));
      a.x += v.x;
      a.y += v.y;
    }
    if (((N & 1) == 0) && (n0 + c + 1 < N)) {
      *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m0 + r) * N + n0 + c) =
          sg_epi_pair<BF16_OUT, HAS_BIAS>(a.x, a.y, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c);
    } else {
      if (n0 + c < N) {
        Y[static_cast<int64_t>(m0 + r) * N + n0 + c] =
            sg_epi_scalar<BF16_OUT, HAS_BIAS>(a.x, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c);
      }
      if (n0 + c + 1 < N) {
        Y[static_cast<int64_t>(m0 + r) * N + n0 + c + 1] =
            sg_epi_scalar<BF16_OUT, HAS_BIAS>(a.y, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c + 1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// V17-B: Stream-K BM=32 BN=32 BK=256 512t Dynamic-SMEM (64 KiB dyn, 0 B static, TARGET=80 CTAs!)
//   Eliminates M=17..32 wave tails on Q3_Dn/QKV/O, Q35_QKZ, G4_QKV/QKVf with full 512B bursts!
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(512, 1)
skinny_gemm_bm32_32x32_db256_512t_sk_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    float* __restrict__ partials,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dp_tiles,
    int32_t sk_tiles,
    int32_t sk_ctas,
    int32_t grid_ctas,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BM = 32, BN = 32, BK = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 3;
  const int wn = (warp >> 2) & 1;
  const int wk = warp & 3;
  const int ku0 = wk * 8;
  const int n_tiles = (N + BN - 1) / BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_vecs = K >> 3;
  const int cta = blockIdx.x;
  int dp_o = cta;
  const int sk_work = sk_tiles * k_tiles;
  const int w0 = (sk_tiles > 0 && cta < sk_ctas)
                     ? static_cast<int>(static_cast<int64_t>(cta) * sk_work / sk_ctas)
                     : 0;
  const int w1 = (sk_tiles > 0 && cta < sk_ctas)
                     ? static_cast<int>(static_cast<int64_t>(cta + 1) * sk_work / sk_ctas)
                     : 0;
  int cur = w0;
  if (dp_o >= dp_tiles && cur >= w1) return;

  extern __shared__ uint4 dyn_smem[];
  uint4 (*sA)[BM][32] = reinterpret_cast<uint4 (*)[BM][32]>(dyn_smem);
  uint4 (*sB)[BN][32] = reinterpret_cast<uint4 (*)[BN][32]>(dyn_smem + 2 * BM * 32);
  float (*sC)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(dyn_smem);
  int32_t* s_is_last = reinterpret_cast<int32_t*>(dyn_smem + 2 * BM * 32);

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int rr = wm * 16 + r_d;
  const int cc = wn * 16 + c_d;
  const int r_epi = tid >> 4;
  const int c_epi = (tid & 15) * 2;

  while (cur < w1 || dp_o < dp_tiles) {
    int o_idx, k_start_t, k_end_t, partial_slot, sk_local_o;
    bool is_full;
    if (cur < w1) {
      const int local_o = cur / k_tiles;
      o_idx = dp_tiles + local_o;
      k_start_t = cur - local_o * k_tiles;
      const int tile_end = min(w1, (local_o + 1) * k_tiles);
      k_end_t = tile_end - local_o * k_tiles;
      is_full = (k_start_t == 0 && k_end_t == k_tiles);
      partial_slot = (cur == w0) ? (cta * 2) : (cta * 2 + 1);
      sk_local_o = local_o;
      cur = tile_end;
    } else {
      o_idx = dp_o;
      k_start_t = 0;
      k_end_t = k_tiles;
      is_full = true;
      partial_slot = 0;
      sk_local_o = -1;
      dp_o += grid_ctas;
    }
    const int m_blk = o_idx / n_tiles;
    const int n_idx = o_idx - m_blk * n_tiles;
    const int m0 = m_blk * BM;
    const int n0 = n_idx * BN;
    const int n_k = k_end_t - k_start_t;
    const int k_phase = (K >= 4096 && n_k > 1) ? ((o_idx * 7) % n_k) : 0;
    auto kt_map = [&](int s) {
      int t = s + k_phase;
      if (t >= n_k) t -= n_k;
      return k_start_t + t;
    };

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint4 ra[2], rb[2];
    auto load_ab = [&](int kt) {
      const int gkv = kt * 32 + lane;
      const bool ok = (gkv < k_vecs);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int gm = m0 + u * 16 + warp;
        ra[u] = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
        const int gn = n0 + u * 16 + warp;
        rb[u] = (gn < N && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_ab = [&](int stg) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int r = u * 16 + warp;
        const int cs = (lane & 24) | ((lane & 7) ^ sg_swz_row(r));
        sA[stg][r][cs] = ra[u];
        sB[stg][r][cs] = rb[u];
      }
    };

    if (n_k > 0) {
      int stg = 0;
      load_ab(kt_map(0));
      store_ab(0);
      __syncthreads();
      for (int s = 0; s < n_k; ++s) {
        const bool hn = (s + 1 < n_k);
        if (hn) load_ab(kt_map(s + 1));
#pragma unroll 4
        for (int ks = 0; ks < 8; ++ks) {
          const int kc = ku0 + ks;
          const uint4 a0 = sA[stg][wm * 16 + a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
          const uint4 b0 = sB[stg][wn * 16 + b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
          sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
          sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
        }
        if (hn) {
          stg ^= 1;
          store_ab(stg);
          __syncthreads();
        }
      }
    }
    __syncthreads();
    sC[wk][rr][cc] = acc[0];
    sC[wk][rr][cc + 1] = acc[1];
    sC[wk][rr + 2][cc] = acc[2];
    sC[wk][rr + 2][cc + 1] = acc[3];
    sC[wk][rr][cc + 4] = acc[4];
    sC[wk][rr][cc + 5] = acc[5];
    sC[wk][rr + 2][cc + 4] = acc[6];
    sC[wk][rr + 2][cc + 5] = acc[7];
    __syncthreads();

    float v0 = (sC[0][r_epi][c_epi] + sC[1][r_epi][c_epi]) + (sC[2][r_epi][c_epi] + sC[3][r_epi][c_epi]);
    float v1 = (sC[0][r_epi][c_epi + 1] + sC[1][r_epi][c_epi + 1]) + (sC[2][r_epi][c_epi + 1] + sC[3][r_epi][c_epi + 1]);
    if (is_full) {
      if (m0 + r_epi < M) {
        if (((N & 1) == 0) && (n0 + c_epi + 1 < N)) {
          *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m0 + r_epi) * N + n0 + c_epi) =
              sg_epi_pair<BF16_OUT, HAS_BIAS>(v0, v1, bias, ea, ew_rows, ew_scalar, m0 + r_epi, n0 + c_epi);
        } else {
          if (n0 + c_epi < N) {
            Y[static_cast<int64_t>(m0 + r_epi) * N + n0 + c_epi] =
                sg_epi_scalar<BF16_OUT, HAS_BIAS>(v0, bias, ea, ew_rows, ew_scalar, m0 + r_epi, n0 + c_epi);
          }
          if (n0 + c_epi + 1 < N) {
            Y[static_cast<int64_t>(m0 + r_epi) * N + n0 + c_epi + 1] =
                sg_epi_scalar<BF16_OUT, HAS_BIAS>(v1, bias, ea, ew_rows, ew_scalar, m0 + r_epi, n0 + c_epi + 1);
          }
        }
      }
    } else {
      float2* dst = reinterpret_cast<float2*>(partials + static_cast<int64_t>(partial_slot) * 1024);
      st_cg_f2(dst + tid, make_float2(v0, v1));
      __syncthreads();
      __threadfence();
      const int tile_w0 = sk_local_o * k_tiles;
      const int tile_w1 = tile_w0 + k_tiles;
      const int c_first = static_cast<int>(
          (static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
      const int c_last = static_cast<int>(
          (static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
      if (tid == 0) {
        const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
        if (prev + 1 == c_last - c_first + 1) {
          atomicExch(&locks[sk_local_o], 0);
          *s_is_last = 1;
        } else {
          *s_is_last = 0;
        }
      }
      __syncthreads();
      if (*s_is_last && m0 + r_epi < M) {
        const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
        const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
        const float2* p2 = reinterpret_cast<const float2*>(partials);
        float2 a;
        asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(a.x), "=f"(a.y)
                     : "l"(p2 + static_cast<int64_t>(first_slot) * 512 + tid));
        for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
          float2 v;
          asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y)
                       : "l"(p2 + static_cast<int64_t>(c2 * 2) * 512 + tid));
          a.x += v.x;
          a.y += v.y;
        }
        if (((N & 1) == 0) && (n0 + c_epi + 1 < N)) {
          *reinterpret_cast<uint32_t*>(Y + static_cast<int64_t>(m0 + r_epi) * N + n0 + c_epi) =
              sg_epi_pair<BF16_OUT, HAS_BIAS>(a.x, a.y, bias, ea, ew_rows, ew_scalar, m0 + r_epi, n0 + c_epi);
        } else {
          if (n0 + c_epi < N) {
            Y[static_cast<int64_t>(m0 + r_epi) * N + n0 + c_epi] =
                sg_epi_scalar<BF16_OUT, HAS_BIAS>(a.x, bias, ea, ew_rows, ew_scalar, m0 + r_epi, n0 + c_epi);
          }
          if (n0 + c_epi + 1 < N) {
            Y[static_cast<int64_t>(m0 + r_epi) * N + n0 + c_epi + 1] =
                sg_epi_scalar<BF16_OUT, HAS_BIAS>(a.y, bias, ea, ew_rows, ew_scalar, m0 + r_epi, n0 + c_epi + 1);
          }
        }
      }
    }
    if (cur < w1 || dp_o < dp_tiles) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// V18-A: Ultra-Fast Gemma-4 K<=256 GEMM (M=1 zero-SMEM 4-row/CTA; M=2..32 32x16 2-K-split 24KiB)
//   Proven 3.86 us (M=1) & 5.79 us (M=2..32) vs 11.9 us V17 (-0.34 / -0.26 ms x42, 0/0 spills!)
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(128, 8)
skinny_gemm_k256_m1_fast_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    int32_t N,
    int32_t K,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nr = blockIdx.x * 4 + warp;
  if (nr >= N) return;
  const int k_vecs = K >> 3;
  float acc = 0.0f;
  if (lane < k_vecs) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X) + lane);
    const uint4 wv = sg_ld_cs_u4(reinterpret_cast<const uint4*>(W) + static_cast<int64_t>(nr) * k_vecs + lane);
    acc = sg_dot8(xv, wv);
  }
  acc = sg_warp_sum(acc);
  if (lane == 0) {
    Y[nr] = sg_epi_scalar<BF16_OUT, HAS_BIAS>(acc, bias, ea, ew_rows, ew_scalar, 0, nr);
  }
}

template <bool HAS_BIAS, bool BF16_OUT = false>
__global__ void __launch_bounds__(128, 4)
skinny_gemm_k256_m32_fast_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BM = 32, BN = 16;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..1
  const int wk = warp & 1;   // 0..1
  const int n0 = blockIdx.x * BN;
  const int m0 = blockIdx.z * BM;
  const int k_vecs = K >> 3;

  __shared__ __align__(16) union {
    struct {
      uint4 A[BM][32];
      uint4 B[BN][32];
    } ab;
    float C[2][BM][BN];
  } sm;

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const bool ok = (lane < k_vecs);
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int r = u * 4 + warp;
    const int cs = (lane & 24) | ((lane & 7) ^ sg_swz_row(r));
    sm.ab.A[r][cs] = (m0 + r < M && ok) ? __ldg(xu + static_cast<int64_t>(m0 + r) * k_vecs + lane) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int r = u * 4 + warp;
    const int cs = (lane & 24) | ((lane & 7) ^ sg_swz_row(r));
    sm.ab.B[r][cs] = (n0 + r < N && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(n0 + r) * k_vecs + lane) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int ku0 = wk * 16;
#pragma unroll 4
  for (int ks = 0; ks < 16; ++ks) {
    const int kc = ku0 + ks;
    const uint4 a0 = sm.ab.A[wm * 16 + a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
    const uint4 b0 = sm.ab.B[b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
    sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
    sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
  }
  __syncthreads();
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int rr = wm * 16 + r_d;
  sm.C[wk][rr][c_d] = acc[0];
  sm.C[wk][rr][c_d + 1] = acc[1];
  sm.C[wk][rr + 2][c_d] = acc[2];
  sm.C[wk][rr + 2][c_d + 1] = acc[3];
  sm.C[wk][rr][c_d + 4] = acc[4];
  sm.C[wk][rr][c_d + 5] = acc[5];
  sm.C[wk][rr + 2][c_d + 4] = acc[6];
  sm.C[wk][rr + 2][c_d + 5] = acc[7];
  __syncthreads();
  const int r = tid >> 2;
  const int vc = tid & 3;
  const int c0 = vc * 4;
  if (m0 + r < M) {
    if (((N & 3) == 0) && (n0 + c0 + 3 < N)) {
      float v0 = sm.C[0][r][c0] + sm.C[1][r][c0];
      float v1 = sm.C[0][r][c0 + 1] + sm.C[1][r][c0 + 1];
      float v2 = sm.C[0][r][c0 + 2] + sm.C[1][r][c0 + 2];
      float v3 = sm.C[0][r][c0 + 3] + sm.C[1][r][c0 + 3];
      reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] =
          sg_epi_vec4<BF16_OUT, HAS_BIAS>(v0, v1, v2, v3, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c0);
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int gc = n0 + c0 + e;
        if (gc < N) {
          float v = sm.C[0][r][c0 + e] + sm.C[1][r][c0 + e];
          Y[static_cast<int64_t>(m0 + r) * N + gc] =
              sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, m0 + r, gc);
        }
      }
    }
  }
}

template <bool HAS_BIAS, bool USE_STAGGER, bool BF16_OUT = false>
__global__ void __launch_bounds__(512, 1)
skinny_gemm_bm32_32x64_db256_512t_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    const SgOutT<BF16_OUT>* __restrict__ bias,
    SgOutT<BF16_OUT>* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    const int16_t* __restrict__ ea = nullptr,
    const int16_t* __restrict__ ew_rows = nullptr,
    int32_t ew_scalar = 0) {
  constexpr int BM = 32, BN = 64, BK = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 3;
  const int wn = (warp >> 1) & 3;
  const int wk = warp & 1;
  const int ku0 = wk * 16;
  const int n_idx = blockIdx.x;
  const int m0 = blockIdx.z * BM;
  const int n0 = n_idx * BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_vecs = K >> 3;
  const int k_phase = (USE_STAGGER && k_tiles > 1) ? ((n_idx * 7) % k_tiles) : 0;
  auto kt_map = [&](int s) {
    int t = s + k_phase;
    if (t >= k_tiles) t -= k_tiles;
    return t;
  };

  extern __shared__ uint4 dyn_smem[];
  uint4 (*sA)[BM][32] = reinterpret_cast<uint4 (*)[BM][32]>(dyn_smem);
  uint4 (*sB)[BN][32] = reinterpret_cast<uint4 (*)[BN][32]>(dyn_smem + 2 * BM * 32);
  float (*sC)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(dyn_smem);

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint4 ra[2], rb[4];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 32 + lane;
    const bool ok = (gkv < k_vecs);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int gm = m0 + u * 16 + warp;
      ra[u] = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int gn = n0 + u * 16 + warp;
      rb[u] = (gn < N && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&](int stg) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = u * 16 + warp;
      sA[stg][r][(lane & 24) | ((lane & 7) ^ sg_swz_row(r))] = ra[u];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int r = u * 16 + warp;
      sB[stg][r][(lane & 24) | ((lane & 7) ^ sg_swz_row(r))] = rb[u];
    }
  };

  int stg = 0;
  load_ab(kt_map(0));
  store_ab(0);
  __syncthreads();
  for (int s = 0; s < k_tiles; ++s) {
    const bool hn = (s + 1 < k_tiles);
    if (hn) load_ab(kt_map(s + 1));
#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const int kc = ku0 + ks;
      const uint4 a0 = sA[stg][wm * 16 + a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
      const uint4 b0 = sB[stg][wn * 16 + b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
      sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
      sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
    }
    if (hn) {
      stg ^= 1;
      store_ab(stg);
      __syncthreads();
    }
  }
  __syncthreads();
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int rr = wm * 16 + r_d;
  const int cc = wn * 16 + c_d;
  sC[wk][rr][cc] = acc[0];
  sC[wk][rr][cc + 1] = acc[1];
  sC[wk][rr + 2][cc] = acc[2];
  sC[wk][rr + 2][cc + 1] = acc[3];
  sC[wk][rr][cc + 4] = acc[4];
  sC[wk][rr][cc + 5] = acc[5];
  sC[wk][rr + 2][cc + 4] = acc[6];
  sC[wk][rr + 2][cc + 5] = acc[7];
  __syncthreads();

  const int r = tid >> 4;
  const int vc = tid & 15;
  const int c0 = vc * 4;
  if (m0 + r < M) {
    if (((N & 3) == 0) && (n0 + c0 + 3 < N)) {
      float v0 = sC[0][r][c0] + sC[1][r][c0];
      float v1 = sC[0][r][c0 + 1] + sC[1][r][c0 + 1];
      float v2 = sC[0][r][c0 + 2] + sC[1][r][c0 + 2];
      float v3 = sC[0][r][c0 + 3] + sC[1][r][c0 + 3];
      reinterpret_cast<uint2*>(Y + static_cast<int64_t>(m0 + r) * N + n0)[vc] =
          sg_epi_vec4<BF16_OUT, HAS_BIAS>(v0, v1, v2, v3, bias, ea, ew_rows, ew_scalar, m0 + r, n0 + c0);
    } else {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int gn = n0 + c0 + e;
        if (gn < N) {
          float v = sC[0][r][c0 + e] + sC[1][r][c0 + e];
          Y[static_cast<int64_t>(m0 + r) * N + gn] =
              sg_epi_scalar<BF16_OUT, HAS_BIAS>(v, bias, ea, ew_rows, ew_scalar, m0 + r, gn);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// V16-C: Fused GateUp + SiLU/GELU-tanh + Mul Kernels (M=1, M=2..8, M=9..16, M=17..32)
//   ZERO intermediate [M, 2*D] tensor, ZERO fused_act_and_mul launch, 2x A reuse!
// ---------------------------------------------------------------------------
template <int ACT_TYPE>
__global__ void __launch_bounds__(128, 8)
fused_gu_act_m1_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    half* __restrict__ Y,
    int32_t D,
    int32_t K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d = blockIdx.x * 4 + warp;
  if (d >= D) return;
  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wg = reinterpret_cast<const uint4*>(W) + static_cast<int64_t>(d) * k_vecs;
  const uint4* wu = reinterpret_cast<const uint4*>(W) + static_cast<int64_t>(d + D) * k_vecs;
  float ag = 0.0f, au = 0.0f;
  int kv = lane;
  for (; kv + 32 < k_vecs; kv += 64) {
    const uint4 x0 = __ldg(xu + kv);
    const uint4 x1 = __ldg(xu + kv + 32);
    const uint4 g0 = sg_ld_cs_u4(wg + kv);
    const uint4 g1 = sg_ld_cs_u4(wg + kv + 32);
    const uint4 u0 = sg_ld_cs_u4(wu + kv);
    const uint4 u1 = sg_ld_cs_u4(wu + kv + 32);
    ag += sg_dot8(x0, g0) + sg_dot8(x1, g1);
    au += sg_dot8(x0, u0) + sg_dot8(x1, u1);
  }
  if (kv < k_vecs) {
    const uint4 x0 = __ldg(xu + kv);
    ag += sg_dot8(x0, sg_ld_cs_u4(wg + kv));
    au += sg_dot8(x0, sg_ld_cs_u4(wu + kv));
  }
  ag = sg_warp_sum(ag);
  au = sg_warp_sum(au);
  if (lane == 0) {
    Y[d] = __float2half_rn(sg_act_f32<ACT_TYPE>(ag) * au);
  }
}

template <int ACT_TYPE, bool USE_STAGGER>
__global__ void __launch_bounds__(256, 2)
fused_gu_act_bm8_db256_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    half* __restrict__ Y,
    int32_t M,
    int32_t D,
    int32_t K) {
  constexpr int BM = 8, BN_OUT = 16, BK = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wk = warp;
  const int ku0 = wk * 4;
  const int n_idx = blockIdx.x;
  const int d0 = n_idx * BN_OUT;
  const int m0 = blockIdx.z * BM;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_vecs = K >> 3;
  const int k_phase = (USE_STAGGER && k_tiles > 1) ? ((n_idx * 7) % k_tiles) : 0;
  auto kt_map = [&](int s) {
    int t = s + k_phase;
    if (t >= k_tiles) t -= k_tiles;
    return t;
  };

  __shared__ __align__(16) union {
    struct {
      uint4 A[2][BM][32];
      uint4 B[2][2 * BN_OUT][32];
    } ab;
    float C[8][BM][2 * BN_OUT];
  } smem;

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8) | ((lane & 4) << 2);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint4 ra, rbg[2], rbu[2];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 32 + lane;
    const bool ok = (gkv < k_vecs);
    const int gm = m0 + warp;
    ra = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int gd = d0 + u * 8 + warp;
      rbg[u] = (gd < D && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gd) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      rbu[u] = (gd < D && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gd + D) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&](int stg) {
    smem.ab.A[stg][warp][(lane & 24) | ((lane & 7) ^ sg_swz_row(warp))] = ra;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = u * 8 + warp;
      const int cs = (lane & 24) | ((lane & 7) ^ sg_swz_row(r));
      smem.ab.B[stg][r][cs] = rbg[u];
      smem.ab.B[stg][r + 16][cs] = rbu[u];
    }
  };

  int stg = 0;
  load_ab(kt_map(0));
  store_ab(0);
  __syncthreads();
  for (int s = 0; s < k_tiles; ++s) {
    const bool hn = (s + 1 < k_tiles);
    if (hn) load_ab(kt_map(s + 1));
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kc = ku0 + ks;
      const uint4 a0 = smem.ab.A[stg][a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
      const uint4 b0 = smem.ab.B[stg][b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
      sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
      sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
    }
    if (hn) {
      stg ^= 1;
      store_ab(stg);
      __syncthreads();
    }
  }
  __syncthreads();
  const int r_d = ((lane & 16) >> 2) | (lane & 1);
  const int c_d = ((lane & 4) << 2) | (lane & 8) | (lane & 2);
  smem.C[wk][r_d][c_d] = acc[0];
  smem.C[wk][r_d][c_d + 1] = acc[1];
  smem.C[wk][r_d + 2][c_d] = acc[2];
  smem.C[wk][r_d + 2][c_d + 1] = acc[3];
  smem.C[wk][r_d][c_d + 4] = acc[4];
  smem.C[wk][r_d][c_d + 5] = acc[5];
  smem.C[wk][r_d + 2][c_d + 4] = acc[6];
  smem.C[wk][r_d + 2][c_d + 5] = acc[7];
  __syncthreads();
  if (tid < 128) {
    const int r = tid >> 4;
    const int c = tid & 15;
    if (m0 + r < M && d0 + c < D) {
      const float g = ((smem.C[0][r][c] + smem.C[1][r][c]) + (smem.C[2][r][c] + smem.C[3][r][c])) +
                      ((smem.C[4][r][c] + smem.C[5][r][c]) + (smem.C[6][r][c] + smem.C[7][r][c]));
      const float u = ((smem.C[0][r][c + 16] + smem.C[1][r][c + 16]) + (smem.C[2][r][c + 16] + smem.C[3][r][c + 16])) +
                      ((smem.C[4][r][c + 16] + smem.C[5][r][c + 16]) + (smem.C[6][r][c + 16] + smem.C[7][r][c + 16]));
      Y[static_cast<int64_t>(m0 + r) * D + d0 + c] = __float2half_rn(sg_act_f32<ACT_TYPE>(g) * u);
    }
  }
}

template <int ACT_TYPE>
__global__ void __launch_bounds__(128, 4)
fused_gu_act_bm16_db128_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    half* __restrict__ Y,
    int32_t M,
    int32_t D,
    int32_t K) {
  constexpr int BM = 16, BN = 16, BK = 128;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wk = warp;
  const int ku0 = wk * 4;
  const int half_w = lane >> 4;
  const int lk = lane & 15;
  const int row_base = warp * 2 + half_w;
  const int d0 = blockIdx.x * BN;
  const int m0 = blockIdx.z * BM;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_vecs = K >> 3;

  __shared__ __align__(16) union {
    struct {
      uint4 A[2][BM][16];
      uint4 Bg[2][BN][16];
      uint4 Bu[2][BN][16];
    } ab;
    struct {
      float G[4][BM][BN];
      float U[4][BM][BN];
    } c;
  } smem;

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);

  float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint4 ra[2], rbg[2], rbu[2];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 16 + lk;
    const bool ok = (gkv < k_vecs);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int gm = m0 + u * 8 + row_base;
      ra[u] = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      const int gd = d0 + u * 8 + row_base;
      rbg[u] = (gd < D && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gd) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      rbu[u] = (gd < D && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gd + D) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&](int stg) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = u * 8 + row_base;
      const int cs = (lk & 8) | ((lk & 7) ^ sg_swz_row(r));
      smem.ab.A[stg][r][cs] = ra[u];
      smem.ab.Bg[stg][r][cs] = rbg[u];
      smem.ab.Bu[stg][r][cs] = rbu[u];
    }
  };

  int stg = 0;
  load_ab(0);
  store_ab(0);
  __syncthreads();
  for (int kt = 0; kt < k_tiles; ++kt) {
    const bool hn = (kt + 1 < k_tiles);
    if (hn) load_ab(kt + 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kc = ku0 + ks;
      const uint4 a0 = smem.ab.A[stg][a_r][(kc & 8) | ((kc & 7) ^ swz_a)];
      const uint4 bg = smem.ab.Bg[stg][b_r][(kc & 8) | ((kc & 7) ^ swz_b)];
      const uint4 bu = smem.ab.Bu[stg][b_r][(kc & 8) | ((kc & 7) ^ swz_b)];
      sg_mma_m8n8k4_rc(ag, a0.x, a0.y, bg.x, bg.y);
      sg_mma_m8n8k4_rc(au, a0.x, a0.y, bu.x, bu.y);
      sg_mma_m8n8k4_rc(ag, a0.z, a0.w, bg.z, bg.w);
      sg_mma_m8n8k4_rc(au, a0.z, a0.w, bu.z, bu.w);
    }
    if (hn) {
      stg ^= 1;
      store_ab(stg);
      __syncthreads();
    }
  }
  __syncthreads();
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  smem.c.G[wk][r_d][c_d] = ag[0]; smem.c.G[wk][r_d][c_d + 1] = ag[1];
  smem.c.G[wk][r_d + 2][c_d] = ag[2]; smem.c.G[wk][r_d + 2][c_d + 1] = ag[3];
  smem.c.G[wk][r_d][c_d + 4] = ag[4]; smem.c.G[wk][r_d][c_d + 5] = ag[5];
  smem.c.G[wk][r_d + 2][c_d + 4] = ag[6]; smem.c.G[wk][r_d + 2][c_d + 5] = ag[7];
  smem.c.U[wk][r_d][c_d] = au[0]; smem.c.U[wk][r_d][c_d + 1] = au[1];
  smem.c.U[wk][r_d + 2][c_d] = au[2]; smem.c.U[wk][r_d + 2][c_d + 1] = au[3];
  smem.c.U[wk][r_d][c_d + 4] = au[4]; smem.c.U[wk][r_d][c_d + 5] = au[5];
  smem.c.U[wk][r_d + 2][c_d + 4] = au[6]; smem.c.U[wk][r_d + 2][c_d + 5] = au[7];
  __syncthreads();

  const int r = tid >> 3;
  const int c = (tid & 7) * 2;
  if (m0 + r < M) {
    const float gx = (smem.c.G[0][r][c] + smem.c.G[1][r][c]) + (smem.c.G[2][r][c] + smem.c.G[3][r][c]);
    const float ux = (smem.c.U[0][r][c] + smem.c.U[1][r][c]) + (smem.c.U[2][r][c] + smem.c.U[3][r][c]);
    const float gy = (smem.c.G[0][r][c + 1] + smem.c.G[1][r][c + 1]) + (smem.c.G[2][r][c + 1] + smem.c.G[3][r][c + 1]);
    const float uy = (smem.c.U[0][r][c + 1] + smem.c.U[1][r][c + 1]) + (smem.c.U[2][r][c + 1] + smem.c.U[3][r][c + 1]);
    const float ox = sg_act_f32<ACT_TYPE>(gx) * ux;
    const float oy = sg_act_f32<ACT_TYPE>(gy) * uy;
    if (((D & 1) == 0) && (d0 + c + 1 < D)) {
      *reinterpret_cast<half2*>(Y + static_cast<int64_t>(m0 + r) * D + d0 + c) = __floats2half2_rn(ox, oy);
    } else {
      if (d0 + c < D) Y[static_cast<int64_t>(m0 + r) * D + d0 + c] = __float2half_rn(ox);
      if (d0 + c + 1 < D) Y[static_cast<int64_t>(m0 + r) * D + d0 + c + 1] = __float2half_rn(oy);
    }
  }
}

template <int ACT_TYPE, bool USE_STAGGER>
__global__ void __launch_bounds__(512, 1)
fused_gu_act_bm32_db256_512t_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    half* __restrict__ Y,
    int32_t M,
    int32_t D,
    int32_t K) {
  constexpr int BM = 32, BN = 32, BK = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 3;
  const int wn = (warp >> 2) & 1;
  const int wk = warp & 3;
  const int ku0 = wk * 8;
  const int n_idx = blockIdx.x;
  const int m0 = blockIdx.z * BM;
  const int d0 = n_idx * BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_vecs = K >> 3;
  const int k_phase = (USE_STAGGER && k_tiles > 1) ? ((n_idx * 7) % k_tiles) : 0;
  auto kt_map = [&](int s) {
    int t = s + k_phase;
    if (t >= k_tiles) t -= k_tiles;
    return t;
  };

  extern __shared__ uint4 dyn_smem[];
  uint4 (*sA)[BM][32] = reinterpret_cast<uint4 (*)[BM][32]>(dyn_smem);
  uint4 (*sBg)[BN][32] = reinterpret_cast<uint4 (*)[BN][32]>(dyn_smem + 2 * BM * 32);
  uint4 (*sBu)[BN][32] = reinterpret_cast<uint4 (*)[BN][32]>(dyn_smem + 2 * BM * 32 + 2 * BN * 32);
  float (*sG)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(dyn_smem);
  float (*sU)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(dyn_smem + 4 * BM * BN / 4);

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);

  float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint4 ra[2], rbg[2], rbu[2];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 32 + lane;
    const bool ok = (gkv < k_vecs);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int gm = m0 + u * 16 + warp;
      ra[u] = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      const int gd = d0 + u * 16 + warp;
      rbg[u] = (gd < D && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gd) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      rbu[u] = (gd < D && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gd + D) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&](int stg) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = u * 16 + warp;
      const int cs = (lane & 24) | ((lane & 7) ^ sg_swz_row(r));
      sA[stg][r][cs] = ra[u];
      sBg[stg][r][cs] = rbg[u];
      sBu[stg][r][cs] = rbu[u];
    }
  };

  int stg = 0;
  load_ab(kt_map(0));
  store_ab(0);
  __syncthreads();
  for (int s = 0; s < k_tiles; ++s) {
    const bool hn = (s + 1 < k_tiles);
    if (hn) load_ab(kt_map(s + 1));
#pragma unroll 4
    for (int ks = 0; ks < 8; ++ks) {
      const int kc = ku0 + ks;
      const uint4 a0 = sA[stg][wm * 16 + a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
      const uint4 bg = sBg[stg][wn * 16 + b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
      const uint4 bu = sBu[stg][wn * 16 + b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
      sg_mma_m8n8k4_rc(ag, a0.x, a0.y, bg.x, bg.y);
      sg_mma_m8n8k4_rc(au, a0.x, a0.y, bu.x, bu.y);
      sg_mma_m8n8k4_rc(ag, a0.z, a0.w, bg.z, bg.w);
      sg_mma_m8n8k4_rc(au, a0.z, a0.w, bu.z, bu.w);
    }
    if (hn) {
      stg ^= 1;
      store_ab(stg);
      __syncthreads();
    }
  }
  __syncthreads();
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int rr = wm * 16 + r_d;
  const int cc = wn * 16 + c_d;
  sG[wk][rr][cc] = ag[0]; sG[wk][rr][cc + 1] = ag[1];
  sG[wk][rr + 2][cc] = ag[2]; sG[wk][rr + 2][cc + 1] = ag[3];
  sG[wk][rr][cc + 4] = ag[4]; sG[wk][rr][cc + 5] = ag[5];
  sG[wk][rr + 2][cc + 4] = ag[6]; sG[wk][rr + 2][cc + 5] = ag[7];
  sU[wk][rr][cc] = au[0]; sU[wk][rr][cc + 1] = au[1];
  sU[wk][rr + 2][cc] = au[2]; sU[wk][rr + 2][cc + 1] = au[3];
  sU[wk][rr][cc + 4] = au[4]; sU[wk][rr][cc + 5] = au[5];
  sU[wk][rr + 2][cc + 4] = au[6]; sU[wk][rr + 2][cc + 5] = au[7];
  __syncthreads();

  const int r = tid >> 4;
  const int c = (tid & 15) * 2;
  if (m0 + r < M) {
    const float gx = (sG[0][r][c] + sG[1][r][c]) + (sG[2][r][c] + sG[3][r][c]);
    const float ux = (sU[0][r][c] + sU[1][r][c]) + (sU[2][r][c] + sU[3][r][c]);
    const float gy = (sG[0][r][c + 1] + sG[1][r][c + 1]) + (sG[2][r][c + 1] + sG[3][r][c + 1]);
    const float uy = (sU[0][r][c + 1] + sU[1][r][c + 1]) + (sU[2][r][c + 1] + sU[3][r][c + 1]);
    const float ox = sg_act_f32<ACT_TYPE>(gx) * ux;
    const float oy = sg_act_f32<ACT_TYPE>(gy) * uy;
    if (((D & 1) == 0) && (d0 + c + 1 < D)) {
      *reinterpret_cast<half2*>(Y + static_cast<int64_t>(m0 + r) * D + d0 + c) = __floats2half2_rn(ox, oy);
    } else {
      if (d0 + c < D) Y[static_cast<int64_t>(m0 + r) * D + d0 + c] = __float2half_rn(ox);
      if (d0 + c + 1 < D) Y[static_cast<int64_t>(m0 + r) * D + d0 + c + 1] = __float2half_rn(oy);
    }
  }
}

// V17-D: Stream-K Remainder-Wave Fused GateUp + Act + Mul (BM=32, BN_OUT=32, BK=256, 512t, 96 KiB dyn)
//   Eliminates final partial-wave tail on Q35_GU (288=240+48) & Q3_GU (384=320+64) at M=17..32!
template <int ACT_TYPE>
__global__ void __launch_bounds__(512, 1)
fused_gu_act_bm32_db256_512t_sk_kernel(
    const half* __restrict__ X,
    const half* __restrict__ W,
    half* __restrict__ Y,
    float* __restrict__ gu_sk_ws,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t D,
    int32_t K,
    int32_t dp_tiles,
    int32_t sk_tiles,
    int32_t sk_ctas,
    int32_t grid_ctas) {
  constexpr int BM = 32, BN = 32, BK = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 3;
  const int wn = (warp >> 2) & 1;
  const int wk = warp & 3;
  const int ku0 = wk * 8;
  const int n_tiles = (D + BN - 1) / BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_vecs = K >> 3;
  const int cta = blockIdx.x;
  int dp_o = cta;
  const int sk_work = sk_tiles * k_tiles;
  const int w0 = (sk_tiles > 0 && cta < sk_ctas)
                     ? static_cast<int>(static_cast<int64_t>(cta) * sk_work / sk_ctas)
                     : 0;
  const int w1 = (sk_tiles > 0 && cta < sk_ctas)
                     ? static_cast<int>(static_cast<int64_t>(cta + 1) * sk_work / sk_ctas)
                     : 0;
  int cur = w0;
  if (dp_o >= dp_tiles && cur >= w1) return;

  extern __shared__ uint4 dyn_smem[];
  uint4 (*sA)[BM][32] = reinterpret_cast<uint4 (*)[BM][32]>(dyn_smem);
  uint4 (*sBg)[BN][32] = reinterpret_cast<uint4 (*)[BN][32]>(dyn_smem + 2 * BM * 32);
  uint4 (*sBu)[BN][32] = reinterpret_cast<uint4 (*)[BN][32]>(dyn_smem + 2 * BM * 32 + 2 * BN * 32);
  float (*sG)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(dyn_smem);
  float (*sU)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(dyn_smem + 4 * BM * BN / 4);
  int32_t* s_is_last = reinterpret_cast<int32_t*>(dyn_smem + 8 * BM * BN / 4);

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(W);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int rr = wm * 16 + r_d;
  const int cc = wn * 16 + c_d;
  const int r_epi = tid >> 4;
  const int c_epi = (tid & 15) * 2;

  while (cur < w1 || dp_o < dp_tiles) {
    int o_idx, k_start_t, k_end_t, partial_slot, sk_local_o;
    bool is_full;
    if (cur < w1) {
      const int local_o = cur / k_tiles;
      o_idx = dp_tiles + local_o;
      k_start_t = cur - local_o * k_tiles;
      const int tile_end = min(w1, (local_o + 1) * k_tiles);
      k_end_t = tile_end - local_o * k_tiles;
      is_full = (k_start_t == 0 && k_end_t == k_tiles);
      partial_slot = (cur == w0) ? (cta * 2) : (cta * 2 + 1);
      sk_local_o = local_o;
      cur = tile_end;
    } else {
      o_idx = dp_o;
      k_start_t = 0;
      k_end_t = k_tiles;
      is_full = true;
      partial_slot = 0;
      sk_local_o = -1;
      dp_o += grid_ctas;
    }
    const int m_blk = o_idx / n_tiles;
    const int n_idx = o_idx - m_blk * n_tiles;
    const int m0 = m_blk * BM;
    const int d0 = n_idx * BN;
    const int n_k = k_end_t - k_start_t;

    float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint4 ra[2], rbg[2], rbu[2];
    auto load_ab = [&](int kt) {
      const int gkv = kt * 32 + lane;
      const bool ok = (gkv < k_vecs);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int gm = m0 + u * 16 + warp;
        ra[u] = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
        const int gd = d0 + u * 16 + warp;
        rbg[u] = (gd < D && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gd) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
        rbu[u] = (gd < D && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gd + D) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      }
    };
    auto store_ab = [&](int stg) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int r = u * 16 + warp;
        const int cs = (lane & 24) | ((lane & 7) ^ sg_swz_row(r));
        sA[stg][r][cs] = ra[u];
        sBg[stg][r][cs] = rbg[u];
        sBu[stg][r][cs] = rbu[u];
      }
    };

    if (n_k > 0) {
      int stg = 0;
      load_ab(k_start_t);
      store_ab(0);
      __syncthreads();
      for (int s = 0; s < n_k; ++s) {
        const bool hn = (s + 1 < n_k);
        if (hn) load_ab(k_start_t + s + 1);
#pragma unroll 4
        for (int ks = 0; ks < 8; ++ks) {
          const int kc = ku0 + ks;
          const uint4 a0 = sA[stg][wm * 16 + a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
          const uint4 bg = sBg[stg][wn * 16 + b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
          const uint4 bu = sBu[stg][wn * 16 + b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
          sg_mma_m8n8k4_rc(ag, a0.x, a0.y, bg.x, bg.y);
          sg_mma_m8n8k4_rc(au, a0.x, a0.y, bu.x, bu.y);
          sg_mma_m8n8k4_rc(ag, a0.z, a0.w, bg.z, bg.w);
          sg_mma_m8n8k4_rc(au, a0.z, a0.w, bu.z, bu.w);
        }
        if (hn) {
          stg ^= 1;
          store_ab(stg);
          __syncthreads();
        }
      }
    }
    __syncthreads();
    sG[wk][rr][cc] = ag[0]; sG[wk][rr][cc + 1] = ag[1];
    sG[wk][rr + 2][cc] = ag[2]; sG[wk][rr + 2][cc + 1] = ag[3];
    sG[wk][rr][cc + 4] = ag[4]; sG[wk][rr][cc + 5] = ag[5];
    sG[wk][rr + 2][cc + 4] = ag[6]; sG[wk][rr + 2][cc + 5] = ag[7];
    sU[wk][rr][cc] = au[0]; sU[wk][rr][cc + 1] = au[1];
    sU[wk][rr + 2][cc] = au[2]; sU[wk][rr + 2][cc + 1] = au[3];
    sU[wk][rr][cc + 4] = au[4]; sU[wk][rr][cc + 5] = au[5];
    sU[wk][rr + 2][cc + 4] = au[6]; sU[wk][rr + 2][cc + 5] = au[7];
    __syncthreads();

    const float gx = (sG[0][r_epi][c_epi] + sG[1][r_epi][c_epi]) + (sG[2][r_epi][c_epi] + sG[3][r_epi][c_epi]);
    const float ux = (sU[0][r_epi][c_epi] + sU[1][r_epi][c_epi]) + (sU[2][r_epi][c_epi] + sU[3][r_epi][c_epi]);
    const float gy = (sG[0][r_epi][c_epi + 1] + sG[1][r_epi][c_epi + 1]) + (sG[2][r_epi][c_epi + 1] + sG[3][r_epi][c_epi + 1]);
    const float uy = (sU[0][r_epi][c_epi + 1] + sU[1][r_epi][c_epi + 1]) + (sU[2][r_epi][c_epi + 1] + sU[3][r_epi][c_epi + 1]);

    if (is_full) {
      if (m0 + r_epi < M) {
        const float ox = sg_act_f32<ACT_TYPE>(gx) * ux;
        const float oy = sg_act_f32<ACT_TYPE>(gy) * uy;
        if (((D & 1) == 0) && (d0 + c_epi + 1 < D)) {
          *reinterpret_cast<half2*>(Y + static_cast<int64_t>(m0 + r_epi) * D + d0 + c_epi) = __floats2half2_rn(ox, oy);
        } else {
          if (d0 + c_epi < D) Y[static_cast<int64_t>(m0 + r_epi) * D + d0 + c_epi] = __float2half_rn(ox);
          if (d0 + c_epi + 1 < D) Y[static_cast<int64_t>(m0 + r_epi) * D + d0 + c_epi + 1] = __float2half_rn(oy);
        }
      }
    } else {
      float4* dst = reinterpret_cast<float4*>(gu_sk_ws + static_cast<int64_t>(partial_slot) * 2048);
      st_cg_f4(dst + tid, make_float4(gx, gy, ux, uy));
      __syncthreads();
      __threadfence();
      const int tile_w0 = sk_local_o * k_tiles;
      const int tile_w1 = tile_w0 + k_tiles;
      const int c_first = static_cast<int>(
          (static_cast<int64_t>(tile_w0 + 1) * sk_ctas + sk_work - 1) / sk_work - 1);
      const int c_last = static_cast<int>(
          (static_cast<int64_t>(tile_w1) * sk_ctas + sk_work - 1) / sk_work - 1);
      if (tid == 0) {
        const int32_t prev = atomicAdd(&locks[sk_local_o], 1);
        if (prev + 1 == c_last - c_first + 1) {
          atomicExch(&locks[sk_local_o], 0);
          *s_is_last = 1;
        } else {
          *s_is_last = 0;
        }
      }
      __syncthreads();
      if (*s_is_last && m0 + r_epi < M) {
        const int w0_first = static_cast<int>(static_cast<int64_t>(c_first) * sk_work / sk_ctas);
        const int first_slot = (w0_first == tile_w0) ? (c_first * 2) : (c_first * 2 + 1);
        const float4* p4 = reinterpret_cast<const float4*>(gu_sk_ws);
        float4 a = ld_cg_f4(p4 + static_cast<int64_t>(first_slot) * 512 + tid);
        for (int c2 = c_first + 1; c2 <= c_last; ++c2) {
          const float4 v = ld_cg_f4(p4 + static_cast<int64_t>(c2 * 2) * 512 + tid);
          a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        const float ox = sg_act_f32<ACT_TYPE>(a.x) * a.z;
        const float oy = sg_act_f32<ACT_TYPE>(a.y) * a.w;
        if (((D & 1) == 0) && (d0 + c_epi + 1 < D)) {
          *reinterpret_cast<half2*>(Y + static_cast<int64_t>(m0 + r_epi) * D + d0 + c_epi) = __floats2half2_rn(ox, oy);
        } else {
          if (d0 + c_epi < D) Y[static_cast<int64_t>(m0 + r_epi) * D + d0 + c_epi] = __float2half_rn(ox);
          if (d0 + c_epi + 1 < D) Y[static_cast<int64_t>(m0 + r_epi) * D + d0 + c_epi + 1] = __float2half_rn(oy);
        }
      }
    }
    if (cur < w1 || dp_o < dp_tiles) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// V18-B: Ultra-Fast Zero-Atomic Gemma-4 PLE Gate + GELU-tanh * ple_in (0/0 spills!)
//   Proven 5.67 us (M=1), 10.04 us (M=2..8), 11.03 us (M=9..32) -> -0.49/-0.36/-0.28 ms x42!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 8)
ple_gate_m1_fast_kernel(
    const half* __restrict__ X,
    const half* __restrict__ Wg,
    const half* __restrict__ PLE,
    half* __restrict__ Y,
    int32_t N,
    int32_t K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nr = blockIdx.x * 4 + warp;
  if (nr >= N) return;
  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(Wg) + static_cast<int64_t>(nr) * k_vecs;
  float acc = 0.0f;
  int kv = lane;
  for (; kv + 96 < k_vecs; kv += 128) {
    const uint4 x0 = __ldg(xu + kv),      w0 = sg_ld_cs_u4(wu + kv);
    const uint4 x1 = __ldg(xu + kv + 32), w1 = sg_ld_cs_u4(wu + kv + 32);
    const uint4 x2 = __ldg(xu + kv + 64), w2 = sg_ld_cs_u4(wu + kv + 64);
    const uint4 x3 = __ldg(xu + kv + 96), w3 = sg_ld_cs_u4(wu + kv + 96);
    acc += sg_dot8(x0, w0) + sg_dot8(x1, w1) + sg_dot8(x2, w2) + sg_dot8(x3, w3);
  }
  for (; kv < k_vecs; kv += 32) {
    acc += sg_dot8(__ldg(xu + kv), sg_ld_cs_u4(wu + kv));
  }
  acc = sg_warp_sum(acc);
  if (lane == 0) {
    Y[nr] = __float2half_rn(sg_gelu_tanh_f32(acc) * __half2float(__ldg(PLE + nr)));
  }
}

__global__ void __launch_bounds__(256, 4)
ple_gate_m8_fast_kernel(
    const half* __restrict__ X,
    const half* __restrict__ Wg,
    const half* __restrict__ PLE,
    half* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t s_ple0) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * 2;
  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(Wg);
  float acc[2][8];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[j][m] = 0.0f;

  for (int kv = tid; kv < k_vecs; kv += 256) {
    const uint4 w0 = (n0 < N) ? sg_ld_cs_u4(wu + static_cast<int64_t>(n0) * k_vecs + kv) : make_uint4(0, 0, 0, 0);
    const uint4 w1 = (n0 + 1 < N) ? sg_ld_cs_u4(wu + static_cast<int64_t>(n0 + 1) * k_vecs + kv) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const uint4 xv = __ldg(xu + static_cast<int64_t>(m) * k_vecs + kv);
        acc[0][m] += sg_dot8(xv, w0);
        acc[1][m] += sg_dot8(xv, w1);
      }
    }
  }
  __shared__ float sm[8][2][8];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float v = sg_warp_sum(acc[j][m]);
      if (lane == 0) sm[warp][j][m] = v;
    }
  }
  __syncthreads();
  if (tid < 16) {
    const int m = tid >> 1;
    const int j = tid & 1;
    if (m < M && n0 + j < N) {
      const float s = ((sm[0][j][m] + sm[1][j][m]) + (sm[2][j][m] + sm[3][j][m])) +
                      ((sm[4][j][m] + sm[5][j][m]) + (sm[6][j][m] + sm[7][j][m]));
      const float p = __half2float(__ldg(PLE + static_cast<int64_t>(m) * s_ple0 + n0 + j));
      Y[static_cast<int64_t>(m) * N + n0 + j] = __float2half_rn(sg_gelu_tanh_f32(s) * p);
    }
  }
}

__global__ void __launch_bounds__(256, 4)
ple_gate_m32_noatomic_kernel(
    const half* __restrict__ X,
    const half* __restrict__ Wg,
    const half* __restrict__ PLE,
    half* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t s_ple0) {
  constexpr int BM = 16, BN = 16, BK = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m0 = blockIdx.z * BM;
  const int n0 = blockIdx.x * BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int k_vecs = K >> 3;
  const int ku0 = warp * 4;

  __shared__ __align__(16) union {
    struct {
      uint4 A[2][BM][32];
      uint4 B[2][BN][32];
    } ab;
    float C[8][BM][BN];
  } sm;

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(Wg);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint4 ra[2], rb[2];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 32 + lane;
    const bool ok = (gkv < k_vecs);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = u * 8 + warp;
      ra[u] = (m0 + r < M && ok) ? __ldg(xu + static_cast<int64_t>(m0 + r) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
      rb[u] = (n0 + r < N && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(n0 + r) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&](int stg) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int r = u * 8 + warp;
      const int cs = (lane & 24) | ((lane & 7) ^ sg_swz_row(r));
      sm.ab.A[stg][r][cs] = ra[u];
      sm.ab.B[stg][r][cs] = rb[u];
    }
  };

  int stg = 0;
  load_ab(0);
  store_ab(0);
  __syncthreads();
  for (int kt = 0; kt < k_tiles; ++kt) {
    const bool hn = (kt + 1 < k_tiles);
    if (hn) load_ab(kt + 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kc = ku0 + ks;
      const uint4 a0 = sm.ab.A[stg][a_r][(kc & 24) | ((kc & 7) ^ swz_a)];
      const uint4 b0 = sm.ab.B[stg][b_r][(kc & 24) | ((kc & 7) ^ swz_b)];
      sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
      sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
    }
    if (hn) {
      stg ^= 1;
      store_ab(stg);
      __syncthreads();
    }
  }
  __syncthreads();
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  sm.C[warp][r_d][c_d] = acc[0];
  sm.C[warp][r_d][c_d + 1] = acc[1];
  sm.C[warp][r_d + 2][c_d] = acc[2];
  sm.C[warp][r_d + 2][c_d + 1] = acc[3];
  sm.C[warp][r_d][c_d + 4] = acc[4];
  sm.C[warp][r_d][c_d + 5] = acc[5];
  sm.C[warp][r_d + 2][c_d + 4] = acc[6];
  sm.C[warp][r_d + 2][c_d + 5] = acc[7];
  __syncthreads();
  const int r = tid >> 4;
  const int c = tid & 15;
  if (m0 + r < M && n0 + c < N) {
    const float g = ((sm.C[0][r][c] + sm.C[1][r][c]) + (sm.C[2][r][c] + sm.C[3][r][c])) +
                    ((sm.C[4][r][c] + sm.C[5][r][c]) + (sm.C[6][r][c] + sm.C[7][r][c]));
    const float p = __half2float(__ldg(PLE + static_cast<int64_t>(m0 + r) * s_ple0 + n0 + c));
    Y[static_cast<int64_t>(m0 + r) * N + n0 + c] = __float2half_rn(sg_gelu_tanh_f32(g) * p);
  }
}

// ---------------------------------------------------------------------------
// V16-D: Fused Gemma-4 PLE Gate + GELU-tanh * per_layer_input (ALL M >= 1, ZERO Triton!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
ple_gate_gelu_mul_m1_kernel(
    const half* __restrict__ X,
    const half* __restrict__ Wg,
    const half* __restrict__ PLE,
    half* __restrict__ Y,
    int32_t N,
    int32_t K) {
  const int nr = blockIdx.x;
  if (nr >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_vecs = K >> 3;
  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(Wg) + static_cast<int64_t>(nr) * k_vecs;
  float acc = 0.0f;
  int kv = tid;
  for (; kv + 256 < k_vecs; kv += 512) {
    acc += sg_dot8(__ldg(xu + kv), sg_ld_cs_u4(wu + kv));
    acc += sg_dot8(__ldg(xu + kv + 256), sg_ld_cs_u4(wu + kv + 256));
  }
  if (kv < k_vecs) {
    acc += sg_dot8(__ldg(xu + kv), sg_ld_cs_u4(wu + kv));
  }
  acc = sg_warp_sum(acc);
  __shared__ float wsum[8];
  if (lane == 0) wsum[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    const float g = ((wsum[0] + wsum[1]) + (wsum[2] + wsum[3])) + ((wsum[4] + wsum[5]) + (wsum[6] + wsum[7]));
    const float p = __half2float(__ldg(PLE + nr));
    Y[nr] = __float2half_rn(sg_gelu_tanh_f32(g) * p);
  }
}

template <int BM, bool SPLIT_K>
__global__ void __launch_bounds__((BM == 16 ? 128 : 256), (BM == 16 ? 4 : 2))
ple_gate_gelu_mul_kernel(
    const half* __restrict__ X,
    const half* __restrict__ Wg,
    const half* __restrict__ PLE,
    half* __restrict__ Y,
    float* __restrict__ ws,
    int32_t* __restrict__ locks,
    int32_t M,
    int32_t N,
    int32_t K,
    int64_t s_ple0,
    int32_t SK) {
  // V17: Double-buffered BK=128 (ONLY 1 sync/step!) + sg_ld_cs_u4 on Wg + SK=10 (160 CTAs = 2 CTAs/SM!)
  constexpr int BN = 16, BK = 128;
  constexpr int NM = BM / 16, NK = 4, NW = NM * NK, NT = NW * 32;
  constexpr int RSTEP = NW * 2;
  constexpr int AR = BM / RSTEP;
  constexpr int BR = BN / RSTEP;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / NK;
  const int wk = warp - wm * NK;
  const int ku0 = wk * 4;
  const int half_w = lane >> 4;
  const int lk = lane & 15;
  const int row_base = warp * 2 + half_w;
  const int n_idx = blockIdx.x;
  const int sk_id = SPLIT_K ? blockIdx.y : 0;
  const int m_blk = blockIdx.z;
  const int m0 = m_blk * BM;
  const int n0 = n_idx * BN;
  const int k_tiles = (K + BK - 1) / BK;
  const int kt0 = SPLIT_K ? ((sk_id * k_tiles) / SK) : 0;
  const int kt1 = SPLIT_K ? (((sk_id + 1) * k_tiles) / SK) : k_tiles;
  const int k_vecs = K >> 3;

  __shared__ __align__(16) union {
    struct {
      uint4 A[2][BM][16];
      uint4 B[2][BN][16];
    } ab;
    float C[NK][BM][BN];
    int32_t is_last;
  } smem;

  const uint4* xu = reinterpret_cast<const uint4*>(X);
  const uint4* wu = reinterpret_cast<const uint4*>(Wg);
  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = sg_swz_row(a_r);
  const int swz_b = sg_swz_row(b_r);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint4 ra[AR], rb[BR];
  auto load_ab = [&](int kt) {
    const int gkv = kt * 16 + lk;
    const bool ok = (gkv < k_vecs);
#pragma unroll
    for (int u = 0; u < AR; ++u) {
      const int gm = m0 + u * RSTEP + row_base;
      ra[u] = (gm < M && ok) ? __ldg(xu + static_cast<int64_t>(gm) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < BR; ++u) {
      const int gn = n0 + u * RSTEP + row_base;
      rb[u] = (gn < N && ok) ? sg_ld_cs_u4(wu + static_cast<int64_t>(gn) * k_vecs + gkv) : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_ab = [&](int stg) {
#pragma unroll
    for (int u = 0; u < AR; ++u) {
      const int r = u * RSTEP + row_base;
      smem.ab.A[stg][r][(lk & 8) | ((lk & 7) ^ sg_swz_row(r))] = ra[u];
    }
#pragma unroll
    for (int u = 0; u < BR; ++u) {
      const int r = u * RSTEP + row_base;
      smem.ab.B[stg][r][(lk & 8) | ((lk & 7) ^ sg_swz_row(r))] = rb[u];
    }
  };

  if (kt0 < kt1) {
    int stg = 0;
    load_ab(kt0);
    store_ab(0);
    __syncthreads();
    for (int kt = kt0; kt < kt1; ++kt) {
      const bool hn = (kt + 1 < kt1);
      if (hn) load_ab(kt + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int kc = ku0 + ks;
        const uint4 a0 = smem.ab.A[stg][wm * 16 + a_r][(kc & 8) | ((kc & 7) ^ swz_a)];
        const uint4 b0 = smem.ab.B[stg][b_r][(kc & 8) | ((kc & 7) ^ swz_b)];
        sg_mma_m8n8k4_rc(acc, a0.x, a0.y, b0.x, b0.y);
        sg_mma_m8n8k4_rc(acc, a0.z, a0.w, b0.z, b0.w);
      }
      if (hn) {
        stg ^= 1;
        store_ab(stg);
        __syncthreads();
      }
    }
  }
  __syncthreads();
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int rr = wm * 16 + r_d;
  smem.C[wk][rr][c_d] = acc[0]; smem.C[wk][rr][c_d + 1] = acc[1];
  smem.C[wk][rr + 2][c_d] = acc[2]; smem.C[wk][rr + 2][c_d + 1] = acc[3];
  smem.C[wk][rr][c_d + 4] = acc[4]; smem.C[wk][rr][c_d + 5] = acc[5];
  smem.C[wk][rr + 2][c_d + 4] = acc[6]; smem.C[wk][rr + 2][c_d + 5] = acc[7];
  __syncthreads();

  constexpr int VPR4 = BN / 4;
  const bool aligned4 = ((N & 3) == 0) && ((s_ple0 & 3) == 0) && (n0 + BN <= N);
  if constexpr (!SPLIT_K) {
    if (aligned4) {
      for (int idx = tid; idx < BM * VPR4; idx += NT) {
        const int r = idx / VPR4, vc = idx - r * VPR4, gm = m0 + r;
        if (gm < M) {
          const int c0 = vc * 4;
          const half2* p2 = reinterpret_cast<const half2*>(PLE + static_cast<int64_t>(gm) * s_ple0 + n0 + c0);
          const float2 p01 = __half22float2(__ldg(p2));
          const float2 p23 = __half22float2(__ldg(p2 + 1));
          const float g0 = (smem.C[0][r][c0] + smem.C[1][r][c0]) + (smem.C[2][r][c0] + smem.C[3][r][c0]);
          const float g1 = (smem.C[0][r][c0 + 1] + smem.C[1][r][c0 + 1]) + (smem.C[2][r][c0 + 1] + smem.C[3][r][c0 + 1]);
          const float g2 = (smem.C[0][r][c0 + 2] + smem.C[1][r][c0 + 2]) + (smem.C[2][r][c0 + 2] + smem.C[3][r][c0 + 2]);
          const float g3 = (smem.C[0][r][c0 + 3] + smem.C[1][r][c0 + 3]) + (smem.C[2][r][c0 + 3] + smem.C[3][r][c0 + 3]);
          uint2 o2;
          half2* oh = reinterpret_cast<half2*>(&o2);
          oh[0] = __floats2half2_rn(sg_gelu_tanh_f32(g0) * p01.x, sg_gelu_tanh_f32(g1) * p01.y);
          oh[1] = __floats2half2_rn(sg_gelu_tanh_f32(g2) * p23.x, sg_gelu_tanh_f32(g3) * p23.y);
          reinterpret_cast<uint2*>(Y + static_cast<int64_t>(gm) * N + n0)[vc] = o2;
        }
      }
    } else {
      for (int idx = tid; idx < BM * BN; idx += NT) {
        const int r = idx / BN, c = idx - r * BN, gm = m0 + r, gn = n0 + c;
        if (gm < M && gn < N) {
          const float g = (smem.C[0][r][c] + smem.C[1][r][c]) + (smem.C[2][r][c] + smem.C[3][r][c]);
          const float p = __half2float(__ldg(PLE + static_cast<int64_t>(gm) * s_ple0 + gn));
          Y[static_cast<int64_t>(gm) * N + gn] = __float2half_rn(sg_gelu_tanh_f32(g) * p);
        }
      }
    }
    return;
  }

  const int tile_id = m_blk * gridDim.x + n_idx;
  float4* dst = reinterpret_cast<float4*>(ws + (static_cast<int64_t>(tile_id) * SK + sk_id) * (BM * BN));
  for (int idx = tid; idx < BM * VPR4; idx += NT) {
    const int r = idx / VPR4, vc = idx - r * VPR4, c0 = vc * 4;
    float4 v;
    v.x = (smem.C[0][r][c0] + smem.C[1][r][c0]) + (smem.C[2][r][c0] + smem.C[3][r][c0]);
    v.y = (smem.C[0][r][c0 + 1] + smem.C[1][r][c0 + 1]) + (smem.C[2][r][c0 + 1] + smem.C[3][r][c0 + 1]);
    v.z = (smem.C[0][r][c0 + 2] + smem.C[1][r][c0 + 2]) + (smem.C[2][r][c0 + 2] + smem.C[3][r][c0 + 2]);
    v.w = (smem.C[0][r][c0 + 3] + smem.C[1][r][c0 + 3]) + (smem.C[2][r][c0 + 3] + smem.C[3][r][c0 + 3]);
    st_cg_f4(dst + idx, v);
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    const int32_t prev = atomicAdd(&locks[tile_id], 1);
    if (prev + 1 == SK) {
      atomicExch(&locks[tile_id], 0);
      smem.is_last = 1;
    } else {
      smem.is_last = 0;
    }
  }
  __syncthreads();
  if (!smem.is_last) return;

  const int nrows = min(BM, M - m0);
  if (aligned4) {
    const float4* tbase = reinterpret_cast<const float4*>(ws + static_cast<int64_t>(tile_id) * SK * (BM * BN));
    constexpr int TSTR4 = BM * VPR4;
    for (int idx = tid; idx < nrows * VPR4; idx += NT) {
      const int r = idx / VPR4, vc = idx - r * VPR4, gm = m0 + r;
      float4 a = ld_cg_f4(tbase + idx);
      for (int s = 1; s < SK; ++s) {
        const float4 v = ld_cg_f4(tbase + s * TSTR4 + idx);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
      }
      const half2* p2 = reinterpret_cast<const half2*>(PLE + static_cast<int64_t>(gm) * s_ple0 + n0 + vc * 4);
      const float2 p01 = __half22float2(__ldg(p2));
      const float2 p23 = __half22float2(__ldg(p2 + 1));
      uint2 o2;
      half2* oh = reinterpret_cast<half2*>(&o2);
      oh[0] = __floats2half2_rn(sg_gelu_tanh_f32(a.x) * p01.x, sg_gelu_tanh_f32(a.y) * p01.y);
      oh[1] = __floats2half2_rn(sg_gelu_tanh_f32(a.z) * p23.x, sg_gelu_tanh_f32(a.w) * p23.y);
      reinterpret_cast<uint2*>(Y + static_cast<int64_t>(gm) * N + n0)[vc] = o2;
    }
  } else {
    const float* tbase = ws + static_cast<int64_t>(tile_id) * SK * (BM * BN);
    for (int idx = tid; idx < nrows * BN; idx += NT) {
      const int r = idx / BN, c = idx - r * BN, gm = m0 + r, gn = n0 + c;
      if (gn < N) {
        float a = ld_cg_f32(tbase + idx);
        for (int s = 1; s < SK; ++s) a += ld_cg_f32(tbase + s * (BM * BN) + idx);
        const float p = __half2float(__ldg(PLE + static_cast<int64_t>(gm) * s_ple0 + gn));
        Y[static_cast<int64_t>(gm) * N + gn] = __float2half_rn(sg_gelu_tanh_f32(a) * p);
      }
    }
  }
}

__global__ void __launch_bounds__(256, 4)
gelu_tanh_mul_vec8_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ ple,
    half* __restrict__ out,
    int64_t s_ple0,
    int32_t M,
    int32_t N) {
  const int64_t total = static_cast<int64_t>(M) * N;
  const bool vec8 = ((N & 7) == 0) && ((s_ple0 & 7) == 0);
  if (vec8) {
    const int nvec = N >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(M) * nvec) return;
    const int64_t row = idx / nvec;
    const int vc = static_cast<int>(idx - row * nvec);
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + row * N) + vc);
    const uint4 pv = __ldg(reinterpret_cast<const uint4*>(ple + row * s_ple0) + vc);
    const half2* gh = reinterpret_cast<const half2*>(&gv);
    const half2* ph = reinterpret_cast<const half2*>(&pv);
    uint4 ov;
    half2* oh = reinterpret_cast<half2*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gf = __half22float2(gh[e]);
      const float2 pf = __half22float2(ph[e]);
      oh[e] = __floats2half2_rn(sg_gelu_tanh_f32(gf.x) * pf.x, sg_gelu_tanh_f32(gf.y) * pf.y);
    }
    reinterpret_cast<uint4*>(out + row * N)[vc] = ov;
  } else {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t row = idx / N;
    const int col = static_cast<int>(idx - row * N);
    const float g = __half2float(__ldg(gate + idx));
    const float p = __half2float(__ldg(ple + row * s_ple0 + col));
    out[idx] = __float2half_rn(sg_gelu_tanh_f32(g) * p);
  }
}

template <int BM, bool BF16_OUT = false>
static void launch_small_n16(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws, int64_t ws_numel,
    int32_t M, int32_t N, int32_t K, int32_t want_sk, bool has_bias, int32_t* locks,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  constexpr int NT = (BM == 16) ? 128 : 256;
  const int32_t n_tiles = (N + 15) / 16;
  const int32_t m_blks = (M + BM - 1) / BM;
  const int32_t k_tiles = (K + 255) / 256;
  int32_t sk = (want_sk > k_tiles) ? k_tiles : want_sk;
  if (sk < 1 || locks == nullptr) sk = 1;
  const int64_t total_tiles = static_cast<int64_t>(m_blks) * n_tiles;
  if (total_tiles > SG_FUSED_LOCKS) sk = 1;
  while (sk > 1 && SG_LOCK_RESERVE + total_tiles * sk * (BM * 16) > ws_numel) --sk;
  dim3 grid(n_tiles, sk, m_blks);
  if (sk == 1) {
    if (has_bias) {
      skinny_gemm_small_n16_kernel<BM, true, false, BF16_OUT><<<grid, NT, 0, stream>>>(x, w, bias, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
    } else {
      skinny_gemm_small_n16_kernel<BM, false, false, BF16_OUT><<<grid, NT, 0, stream>>>(x, w, bias, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
    }
  } else {
    float* p_ws = ws + SG_LOCK_RESERVE;
    if (has_bias) {
      skinny_gemm_small_n16_kernel<BM, true, true, BF16_OUT><<<grid, NT, 0, stream>>>(x, w, bias, y, p_ws, locks, M, N, K, sk, ea, ew_rows, ew_scalar);
    } else {
      skinny_gemm_small_n16_kernel<BM, false, true, BF16_OUT><<<grid, NT, 0, stream>>>(x, w, nullptr, y, p_ws, locks, M, N, K, sk, ea, ew_rows, ew_scalar);
    }
  }
}

template <int BM, int BN, bool BF16_OUT = false>
static void launch_db128_flat(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws, int64_t ws_numel,
    int32_t M, int32_t N, int32_t K, int32_t want_sk, bool has_bias, int32_t* locks, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  constexpr int NT = (BN == 32) ? 128 : 256;
  const int32_t n_tiles = (N + BN - 1) / BN;
  const int32_t m_blks = (M + BM - 1) / BM;
  const int32_t k_tiles = (K + 127) / 128;
  int32_t sk = (want_sk > k_tiles) ? k_tiles : want_sk;
  if (sk < 1 || locks == nullptr) sk = 1;
  const int64_t total_tiles = static_cast<int64_t>(m_blks) * n_tiles;
  if (total_tiles > SG_FUSED_LOCKS) sk = 1;
  while (sk > 1 && SG_LOCK_RESERVE + total_tiles * sk * (BM * BN) > ws_numel) --sk;

  static std::atomic<uint32_t> cm_nb{0}, cm_b{0}, cm_sk_nb{0}, cm_sk_b{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  dim3 grid(n_tiles, sk, m_blks);
  if (sk == 1) {
    if (has_bias) {
      if (bit && !(cm_b.load(std::memory_order_relaxed) & bit)) {
        cudaFuncSetAttribute(skinny_gemm_db128_flat_kernel<BM, BN, true, false, BF16_OUT>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cm_b.fetch_or(bit, std::memory_order_relaxed);
      }
      skinny_gemm_db128_flat_kernel<BM, BN, true, false, BF16_OUT><<<grid, NT, 0, stream>>>(x, w, bias, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
    } else {
      if (bit && !(cm_nb.load(std::memory_order_relaxed) & bit)) {
        cudaFuncSetAttribute(skinny_gemm_db128_flat_kernel<BM, BN, false, false, BF16_OUT>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cm_nb.fetch_or(bit, std::memory_order_relaxed);
      }
      skinny_gemm_db128_flat_kernel<BM, BN, false, false, BF16_OUT><<<grid, NT, 0, stream>>>(x, w, bias, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
    }
  } else {
    float* p_ws = ws + SG_LOCK_RESERVE;
    if (has_bias) {
      if (bit && !(cm_sk_b.load(std::memory_order_relaxed) & bit)) {
        cudaFuncSetAttribute(skinny_gemm_db128_flat_kernel<BM, BN, true, true, BF16_OUT>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cm_sk_b.fetch_or(bit, std::memory_order_relaxed);
      }
      skinny_gemm_db128_flat_kernel<BM, BN, true, true, BF16_OUT><<<grid, NT, 0, stream>>>(x, w, bias, y, p_ws, locks, M, N, K, sk, ea, ew_rows, ew_scalar);
    } else {
      if (bit && !(cm_sk_nb.load(std::memory_order_relaxed) & bit)) {
        cudaFuncSetAttribute(skinny_gemm_db128_flat_kernel<BM, BN, false, true, BF16_OUT>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cm_sk_nb.fetch_or(bit, std::memory_order_relaxed);
      }
      skinny_gemm_db128_flat_kernel<BM, BN, false, true, BF16_OUT><<<grid, NT, 0, stream>>>(x, w, nullptr, y, p_ws, locks, M, N, K, sk, ea, ew_rows, ew_scalar);
    }
  }
}

template <bool BF16_OUT = false>
static void launch_bm8_db256(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws, int64_t ws_numel,
    int32_t M, int32_t N, int32_t K, int32_t want_sk, bool use_stagger, bool has_bias, int32_t* locks, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  const int32_t n_tiles = (N + 31) / 32;
  const int32_t m_blks = (M + 7) / 8;
  const int32_t k_tiles = (K + 255) / 256;
  int32_t sk = (want_sk > k_tiles) ? k_tiles : want_sk;
  if (sk < 1 || locks == nullptr) sk = 1;
  const int64_t total_tiles = static_cast<int64_t>(m_blks) * n_tiles;
  if (total_tiles > SG_FUSED_LOCKS) sk = 1;
  while (sk > 1 && SG_LOCK_RESERVE + total_tiles * sk * 256 > ws_numel) --sk;

  static std::atomic<uint32_t> cm{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (bit && !(cm.load(std::memory_order_relaxed) & bit)) {
    cudaFuncSetAttribute(skinny_gemm_bm8_db256_kernel<false, false, false, BF16_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(skinny_gemm_bm8_db256_kernel<false, false, true,  BF16_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(skinny_gemm_bm8_db256_kernel<false, true,  false, BF16_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(skinny_gemm_bm8_db256_kernel<true,  false, false, BF16_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(skinny_gemm_bm8_db256_kernel<true,  false, true,  BF16_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(skinny_gemm_bm8_db256_kernel<true,  true,  false, BF16_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cm.fetch_or(bit, std::memory_order_relaxed);
  }
  dim3 grid(n_tiles, sk, m_blks);
  if (sk == 1) {
    if (has_bias) {
      if (use_stagger) skinny_gemm_bm8_db256_kernel<true, false, true, BF16_OUT><<<grid, 256, 0, stream>>>(x, w, bias, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
      else             skinny_gemm_bm8_db256_kernel<true, false, false, BF16_OUT><<<grid, 256, 0, stream>>>(x, w, bias, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
    } else {
      if (use_stagger) skinny_gemm_bm8_db256_kernel<false, false, true, BF16_OUT><<<grid, 256, 0, stream>>>(x, w, nullptr, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
      else             skinny_gemm_bm8_db256_kernel<false, false, false, BF16_OUT><<<grid, 256, 0, stream>>>(x, w, nullptr, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
    }
  } else {
    float* p_ws = ws + SG_LOCK_RESERVE;
    if (has_bias) skinny_gemm_bm8_db256_kernel<true, true, false, BF16_OUT><<<grid, 256, 0, stream>>>(x, w, bias, y, p_ws, locks, M, N, K, sk, ea, ew_rows, ew_scalar);
    else          skinny_gemm_bm8_db256_kernel<false, true, false, BF16_OUT><<<grid, 256, 0, stream>>>(x, w, nullptr, y, p_ws, locks, M, N, K, sk, ea, ew_rows, ew_scalar);
  }
}

template <bool BF16_OUT = false>
static void launch_bm8_db256_sk(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws, int64_t ws_numel,
    int32_t M, int32_t N, int32_t K, bool has_bias, int32_t* locks, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  constexpr int TARGET_CTAS = 160;
  const int32_t n_tiles = (N + 31) / 32;
  const int32_t m_blks = (M + 7) / 8;
  const int32_t k_tiles = (K + 255) / 256;
  const int32_t total_tiles = m_blks * n_tiles;
  const int32_t dp_tiles = (total_tiles / TARGET_CTAS) * TARGET_CTAS;
  const int32_t sk_tiles = total_tiles - dp_tiles;
  const int32_t sk_work = sk_tiles * k_tiles;
  if (locks == nullptr || sk_tiles <= 0 || sk_tiles > SG_FUSED_LOCKS || sk_work <= sk_tiles ||
      SG_LOCK_RESERVE + static_cast<int64_t>(TARGET_CTAS) * 2 * 256 > ws_numel) {
    launch_bm8_db256<BF16_OUT>(x, w, bias, y, ws, ws_numel, M, N, K, 1, K >= 4096, has_bias, locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    return;
  }
  const int32_t grid_ctas = (dp_tiles > 0) ? TARGET_CTAS : ((sk_work < TARGET_CTAS) ? sk_work : TARGET_CTAS);
  const int32_t sk_ctas = (sk_work < TARGET_CTAS) ? sk_work : TARGET_CTAS;

  static std::atomic<uint32_t> cm{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (bit && !(cm.load(std::memory_order_relaxed) & bit)) {
    cudaFuncSetAttribute(skinny_gemm_bm8_db256_sk_kernel<false, BF16_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(skinny_gemm_bm8_db256_sk_kernel<true,  BF16_OUT>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cm.fetch_or(bit, std::memory_order_relaxed);
  }
  float* partials = ws + SG_LOCK_RESERVE;
  if (has_bias) {
    skinny_gemm_bm8_db256_sk_kernel<true, BF16_OUT><<<grid_ctas, 256, 0, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  } else {
    skinny_gemm_bm8_db256_sk_kernel<false, BF16_OUT><<<grid_ctas, 256, 0, stream>>>(
        x, w, nullptr, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  }
}

template <bool BF16_OUT = false>
static void launch_bm32_32x32_db256_512t(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws, int64_t ws_numel,
    int32_t M, int32_t N, int32_t K, int32_t want_sk, bool use_stagger, bool has_bias, int32_t* locks, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream);

template <bool BF16_OUT = false>
static void launch_bm32_32x32_db256_512t_sk(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws, int64_t ws_numel,
    int32_t M, int32_t N, int32_t K, bool has_bias, int32_t* locks, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  constexpr int TARGET_CTAS = 80;
  const int32_t n_tiles = (N + 31) / 32;
  const int32_t m_blks = (M + 31) / 32;
  const int32_t k_tiles = (K + 255) / 256;
  const int32_t total_tiles = m_blks * n_tiles;
  const int32_t dp_tiles = (total_tiles / TARGET_CTAS) * TARGET_CTAS;
  const int32_t sk_tiles = total_tiles - dp_tiles;
  const int32_t sk_work = sk_tiles * k_tiles;
  if (locks == nullptr || sk_tiles <= 0 || sk_tiles > SG_FUSED_LOCKS || sk_work <= sk_tiles ||
      SG_LOCK_RESERVE + static_cast<int64_t>(TARGET_CTAS) * 2 * 1024 > ws_numel) {
    launch_bm32_32x32_db256_512t<BF16_OUT>(x, w, bias, y, ws, ws_numel, M, N, K, 1, K >= 4096, has_bias, locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    return;
  }
  const int32_t grid_ctas = (dp_tiles > 0) ? TARGET_CTAS : ((sk_work < TARGET_CTAS) ? sk_work : TARGET_CTAS);
  const int32_t sk_ctas = (sk_work < TARGET_CTAS) ? sk_work : TARGET_CTAS;

  static std::atomic<uint32_t> cm{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (bit && !(cm.load(std::memory_order_relaxed) & bit)) {
    auto cfg = [](auto fn) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    cfg(skinny_gemm_bm32_32x32_db256_512t_sk_kernel<false, BF16_OUT>);
    cfg(skinny_gemm_bm32_32x32_db256_512t_sk_kernel<true,  BF16_OUT>);
    cm.fetch_or(bit, std::memory_order_relaxed);
  }
  float* partials = ws + SG_LOCK_RESERVE;
  if (has_bias) {
    skinny_gemm_bm32_32x32_db256_512t_sk_kernel<true, BF16_OUT><<<grid_ctas, 512, 65536, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  } else {
    skinny_gemm_bm32_32x32_db256_512t_sk_kernel<false, BF16_OUT><<<grid_ctas, 512, 65536, stream>>>(
        x, w, nullptr, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  }
}

template <bool BF16_OUT>
static void launch_bm32_32x32_db256_512t(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws, int64_t ws_numel,
    int32_t M, int32_t N, int32_t K, int32_t want_sk, bool use_stagger, bool has_bias, int32_t* locks, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  const int32_t n_tiles = (N + 31) / 32;
  const int32_t m_blks = (M + 31) / 32;
  const int32_t k_tiles = (K + 255) / 256;
  int32_t sk = (want_sk > k_tiles) ? k_tiles : want_sk;
  if (sk < 1 || locks == nullptr) sk = 1;
  const int64_t total_tiles = static_cast<int64_t>(m_blks) * n_tiles;
  if (total_tiles > SG_FUSED_LOCKS) sk = 1;
  while (sk > 1 && SG_LOCK_RESERVE + total_tiles * sk * 1024 > ws_numel) --sk;

  static std::atomic<uint32_t> cm{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (bit && !(cm.load(std::memory_order_relaxed) & bit)) {
    auto cfg = [](auto fn) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    cfg(skinny_gemm_bm32_32x32_db256_512t_kernel<false, false, false, BF16_OUT>);
    cfg(skinny_gemm_bm32_32x32_db256_512t_kernel<false, false, true,  BF16_OUT>);
    cfg(skinny_gemm_bm32_32x32_db256_512t_kernel<false, true,  false, BF16_OUT>);
    cfg(skinny_gemm_bm32_32x32_db256_512t_kernel<true,  false, false, BF16_OUT>);
    cfg(skinny_gemm_bm32_32x32_db256_512t_kernel<true,  false, true,  BF16_OUT>);
    cfg(skinny_gemm_bm32_32x32_db256_512t_kernel<true,  true,  false, BF16_OUT>);
    cm.fetch_or(bit, std::memory_order_relaxed);
  }
  dim3 grid(n_tiles, sk, m_blks);
  if (sk == 1) {
    if (has_bias) {
      if (use_stagger) skinny_gemm_bm32_32x32_db256_512t_kernel<true, false, true, BF16_OUT><<<grid, 512, 65536, stream>>>(x, w, bias, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
      else             skinny_gemm_bm32_32x32_db256_512t_kernel<true, false, false, BF16_OUT><<<grid, 512, 65536, stream>>>(x, w, bias, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
    } else {
      if (use_stagger) skinny_gemm_bm32_32x32_db256_512t_kernel<false, false, true, BF16_OUT><<<grid, 512, 65536, stream>>>(x, w, nullptr, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
      else             skinny_gemm_bm32_32x32_db256_512t_kernel<false, false, false, BF16_OUT><<<grid, 512, 65536, stream>>>(x, w, nullptr, y, nullptr, nullptr, M, N, K, 1, ea, ew_rows, ew_scalar);
    }
  } else {
    float* p_ws = ws + SG_LOCK_RESERVE;
    if (has_bias) skinny_gemm_bm32_32x32_db256_512t_kernel<true, true, false, BF16_OUT><<<grid, 512, 65536, stream>>>(x, w, bias, y, p_ws, locks, M, N, K, sk, ea, ew_rows, ew_scalar);
    else          skinny_gemm_bm32_32x32_db256_512t_kernel<false, true, false, BF16_OUT><<<grid, 512, 65536, stream>>>(x, w, nullptr, y, p_ws, locks, M, N, K, sk, ea, ew_rows, ew_scalar);
  }
}

template <bool BF16_OUT = false>
static void launch_bm32_32x64_db256_512t(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y,
    int32_t M, int32_t N, int32_t K, bool use_stagger, bool has_bias, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  static std::atomic<uint32_t> cm{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (bit && !(cm.load(std::memory_order_relaxed) & bit)) {
    auto cfg = [](auto fn) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    cfg(skinny_gemm_bm32_32x64_db256_512t_kernel<false, false, BF16_OUT>);
    cfg(skinny_gemm_bm32_32x64_db256_512t_kernel<false, true,  BF16_OUT>);
    cfg(skinny_gemm_bm32_32x64_db256_512t_kernel<true,  false, BF16_OUT>);
    cfg(skinny_gemm_bm32_32x64_db256_512t_kernel<true,  true,  BF16_OUT>);
    cm.fetch_or(bit, std::memory_order_relaxed);
  }
  dim3 grid((N + 63) / 64, 1, (M + 31) / 32);
  if (has_bias) {
    if (use_stagger) skinny_gemm_bm32_32x64_db256_512t_kernel<true, true, BF16_OUT><<<grid, 512, 98304, stream>>>(x, w, bias, y, M, N, K, ea, ew_rows, ew_scalar);
    else             skinny_gemm_bm32_32x64_db256_512t_kernel<true, false, BF16_OUT><<<grid, 512, 98304, stream>>>(x, w, bias, y, M, N, K, ea, ew_rows, ew_scalar);
  } else {
    if (use_stagger) skinny_gemm_bm32_32x64_db256_512t_kernel<false, true, BF16_OUT><<<grid, 512, 98304, stream>>>(x, w, nullptr, y, M, N, K, ea, ew_rows, ew_scalar);
    else             skinny_gemm_bm32_32x64_db256_512t_kernel<false, false, BF16_OUT><<<grid, 512, 98304, stream>>>(x, w, nullptr, y, M, N, K, ea, ew_rows, ew_scalar);
  }
}

template <int BM, bool BF16_OUT = false>
static void launch_db128_sk(
    const half* x, const half* w, const SgOutT<BF16_OUT>* bias, SgOutT<BF16_OUT>* y, float* ws,
    int32_t M, int32_t N, int32_t K, bool has_bias, int dev_idx,
    const int16_t* ea, const int16_t* ew_rows, int32_t ew_scalar, cudaStream_t stream) {
  constexpr int BN = 64;
  constexpr int TARGET_CTAS = 160;
  const int32_t m_blocks = (M + BM - 1) / BM;
  const int32_t n_tiles = (N + BN - 1) / BN;
  const int32_t k_tiles = (K + 127) / 128;
  const int32_t total_tiles = m_blocks * n_tiles;
  const int32_t rem = total_tiles % TARGET_CTAS;

  const bool use_pure_dp =
      (k_tiles <= 1) || (rem == 0) || (total_tiles >= 3 * TARGET_CTAS) || (rem * 100 >= TARGET_CTAS * 85);
  int32_t dp_tiles, sk_tiles, sk_ctas, grid_ctas;
  if (use_pure_dp) {
    dp_tiles = total_tiles; sk_tiles = 0; sk_ctas = 0; grid_ctas = total_tiles;
  } else {
    dp_tiles = (total_tiles / TARGET_CTAS) * TARGET_CTAS;
    sk_tiles = total_tiles - dp_tiles;
    const int32_t sk_work = sk_tiles * k_tiles;
    int32_t cap_ctas = sk_work / 2;
    if (cap_ctas < sk_tiles) cap_ctas = sk_tiles;
    if (cap_ctas > TARGET_CTAS) cap_ctas = TARGET_CTAS;
    if (dp_tiles > 0) {
      grid_ctas = TARGET_CTAS;
      sk_ctas = (sk_work < TARGET_CTAS) ? sk_work : TARGET_CTAS;
    } else if (cap_ctas <= sk_tiles) {
      dp_tiles = total_tiles; sk_tiles = 0; sk_ctas = 0; grid_ctas = total_tiles;
    } else {
      grid_ctas = cap_ctas; sk_ctas = cap_ctas;
    }
  }

  TORCH_CHECK(sk_tiles == 0 || ws != nullptr, "skinny_gemm DB128 Stream-K requires valid workspace");
  TORCH_CHECK(sk_tiles <= SG_LOCK_RESERVE, "skinny_gemm DB128 sk_tiles exceeds lock reserve: ", sk_tiles);
  int32_t* locks = (sk_tiles > 0) ? reinterpret_cast<int32_t*>(ws) : nullptr;
  float* partials = (sk_tiles > 0) ? (ws + SG_LOCK_RESERVE) : nullptr;

  static std::atomic<uint32_t> cm_nb{0}, cm_b{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (has_bias) {
    if (bit && !(cm_b.load(std::memory_order_relaxed) & bit)) {
      cudaFuncSetAttribute(skinny_gemm_db128_sk_kernel<BM, true, BF16_OUT>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cm_b.fetch_or(bit, std::memory_order_relaxed);
    }
    skinny_gemm_db128_sk_kernel<BM, true, BF16_OUT><<<grid_ctas, 256, 0, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  } else {
    if (bit && !(cm_nb.load(std::memory_order_relaxed) & bit)) {
      cudaFuncSetAttribute(skinny_gemm_db128_sk_kernel<BM, false, BF16_OUT>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cm_nb.fetch_or(bit, std::memory_order_relaxed);
    }
    skinny_gemm_db128_sk_kernel<BM, false, BF16_OUT><<<grid_ctas, 256, 0, stream>>>(
        x, w, bias, y, partials, locks, M, N, K, dp_tiles, sk_tiles, sk_ctas, grid_ctas, ea, ew_rows, ew_scalar);
  }
}

template <bool BF16_OUT>
static void skinny_gemm_dispatch_impl(
    const half* x_ptr,
    const half* w_ptr,
    const SgOutT<BF16_OUT>* b_ptr,
    SgOutT<BF16_OUT>* y_ptr,
    float* ws_ptr,
    int64_t ws_numel,
    int32_t M,
    int32_t N,
    int32_t K,
    bool has_bias,
    int dev_idx,
    const int16_t* ea,
    const int16_t* ew_rows,
    int32_t ew_scalar,
    cudaStream_t stream) {
  int32_t* stream_locks = (M > 4 && M <= 32) ? get_sg_stream_scratch(dev_idx, stream, false).locks : nullptr;

  if (M == 1) {
    if (K <= 256 && N <= 4096) {
      const int32_t blocks = (N + 3) / 4;
      if (has_bias) skinny_gemm_k256_m1_fast_kernel<true, BF16_OUT><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, N, K, ea, ew_rows, ew_scalar);
      else skinny_gemm_k256_m1_fast_kernel<false, BF16_OUT><<<blocks, 128, 0, stream>>>(x_ptr, w_ptr, nullptr, y_ptr, N, K, ea, ew_rows, ew_scalar);
    } else if (N <= 512 && K >= 1024) {
      if (has_bias) skinny_gemm_m1_smalln_kernel<true, BF16_OUT><<<N, 256, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, N, K, ea, ew_rows, ew_scalar);
      else skinny_gemm_m1_smalln_kernel<false, BF16_OUT><<<N, 256, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, N, K, ea, ew_rows, ew_scalar);
    } else if (N <= 8192 && K >= 4096) {
      if (has_bias) skinny_gemm_m1_1row_kernel<true, BF16_OUT><<<N, 256, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, N, K, ea, ew_rows, ew_scalar);
      else skinny_gemm_m1_1row_kernel<false, BF16_OUT><<<N, 256, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, N, K, ea, ew_rows, ew_scalar);
    } else {
      const int32_t sk = choose_split_k_fma(N, K, 4);
      TORCH_CHECK(sk == 1 || ws_numel >= SG_LOCK_RESERVE + static_cast<int64_t>(sk) * M * N);
      launch_m1<1, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, sk > 1 ? (ws_ptr + SG_LOCK_RESERVE) : nullptr, N, K, sk, has_bias, ea, ew_rows, ew_scalar, stream);
    }
  } else if (M <= 4) {
    if (K <= 256 && N <= 4096) {
      dim3 grid((N + 15) / 16, 1, 1);
      if (has_bias) skinny_gemm_k256_m32_fast_kernel<true, BF16_OUT><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, ea, ew_rows, ew_scalar);
      else skinny_gemm_k256_m32_fast_kernel<false, BF16_OUT><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, nullptr, y_ptr, M, N, K, ea, ew_rows, ew_scalar);
    } else if (N <= 3072) {
      const int32_t sk = choose_split_k_fma(N, K, 4);
      TORCH_CHECK(sk == 1 || ws_numel >= SG_LOCK_RESERVE + static_cast<int64_t>(sk) * M * N);
      launch_m4<1, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, sk > 1 ? (ws_ptr + SG_LOCK_RESERVE) : nullptr, M, N, K, sk, has_bias, ea, ew_rows, ew_scalar, stream);
    } else if (N <= 5120) {
      const int32_t sk = choose_split_k_fma(N, K, 8);
      TORCH_CHECK(sk == 1 || ws_numel >= SG_LOCK_RESERVE + static_cast<int64_t>(sk) * M * N);
      launch_m4<2, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, sk > 1 ? (ws_ptr + SG_LOCK_RESERVE) : nullptr, M, N, K, sk, has_bias, ea, ew_rows, ew_scalar, stream);
    } else {
      const int32_t sk = choose_split_k_fma(N, K, 16);
      TORCH_CHECK(sk == 1 || ws_numel >= SG_LOCK_RESERVE + static_cast<int64_t>(sk) * M * N);
      launch_m4<4, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, sk > 1 ? (ws_ptr + SG_LOCK_RESERVE) : nullptr, M, N, K, sk, has_bias, ea, ew_rows, ew_scalar, stream);
    }
  } else if (M <= 8) {
    const int32_t n_tiles = (N + 31) / 32;
    const int32_t k_tiles = (K + 255) / 256;
    if (K <= 256 && N <= 4096) {
      dim3 grid((N + 15) / 16, 1, 1);
      if (has_bias) skinny_gemm_k256_m32_fast_kernel<true, BF16_OUT><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, ea, ew_rows, ew_scalar);
      else skinny_gemm_k256_m32_fast_kernel<false, BF16_OUT><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, nullptr, y_ptr, M, N, K, ea, ew_rows, ew_scalar);
    } else if (K <= 512 && N <= 4096) {
      launch_small_n16<16, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, 1, has_bias, stream_locks, ea, ew_rows, ew_scalar, stream);
    } else if (N <= 512 && K >= 1024) {
      const int32_t nt16 = (N + 15) / 16;
      const int32_t want_sk = (nt16 < 80) ? ((80 / nt16) > 1 ? (80 / nt16) : 1) : 1;
      launch_small_n16<16, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, want_sk, has_bias, stream_locks, ea, ew_rows, ew_scalar, stream);
    } else if (n_tiles == 80 && k_tiles >= 4) {
      launch_bm8_db256<BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, 2, false, has_bias, stream_locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (n_tiles < 480 && (n_tiles % 160) != 0 && k_tiles >= 4) {
      launch_bm8_db256_sk<BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, has_bias, stream_locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else {
      const bool use_stagger = (K >= 4096);
      launch_bm8_db256<BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, 1, use_stagger, has_bias, stream_locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    }
  } else if (M <= 16) {
    if (K <= 512 && N <= 4096) {
      launch_small_n16<16, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, 1, has_bias, stream_locks, ea, ew_rows, ew_scalar, stream);
    } else if (N <= 512 && K >= 1024) {
      const int32_t nt16 = (N + 15) / 16;
      const int32_t want_sk = (nt16 < 80) ? ((80 / nt16) > 1 ? (80 / nt16) : 1) : 1;
      launch_small_n16<16, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, want_sk, has_bias, stream_locks, ea, ew_rows, ew_scalar, stream);
    } else if (N >= 65536) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(240) * 2 * 16 * 64;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_sk<16, 64, 240, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (N <= 4096 && K >= 8192) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 16 * 64;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_db128_sk<16, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (N < 10240 && K >= 1024) {
      const int32_t nt64 = (N + 63) / 64;
      const int32_t want_sk = (nt64 <= 40) ? 2 : ((nt64 <= 48 && K <= 3072) ? 3 : ((nt64 <= 64) ? 2 : 4));
      launch_db128_flat<16, 64, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, want_sk, has_bias, stream_locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(320) * 2 * 16 * 32;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_bk256_sk<16, 32, 320, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    }
  } else if (M <= 32) {
    const int32_t n_tiles = (N + 31) / 32;
    const int32_t k_tiles = (K + 255) / 256;
    if (K <= 256 && N <= 4096) {
      dim3 grid((N + 15) / 16, 1, 1);
      if (has_bias) skinny_gemm_k256_m32_fast_kernel<true, BF16_OUT><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, ea, ew_rows, ew_scalar);
      else skinny_gemm_k256_m32_fast_kernel<false, BF16_OUT><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, nullptr, y_ptr, M, N, K, ea, ew_rows, ew_scalar);
    } else if (K <= 512 && N <= 4096) {
      launch_small_n16<32, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, 1, has_bias, stream_locks, ea, ew_rows, ew_scalar, stream);
    } else if (N <= 512 && K >= 1024) {
      const int32_t nt16 = (N + 15) / 16;
      const int32_t want_sk = (nt16 < 80) ? ((80 / nt16) > 1 ? (80 / nt16) : 1) : 1;
      launch_small_n16<32, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, want_sk, has_bias, stream_locks, ea, ew_rows, ew_scalar, stream);
    } else if (N >= 65536) {
      launch_bm32_32x64_db256_512t<BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, true, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (N >= 16384 && K < 4096) {
      launch_db128_flat<32, 64, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, 1, has_bias, stream_locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (N >= 16384) {
      launch_bm32_32x64_db256_512t<BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, true, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (K <= 4096 && N >= 3584 && N <= 8192) {
      launch_db128_flat<32, 32, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, 1, has_bias, stream_locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (N >= 10240 && K <= 4096) {
      launch_bm32_32x32_db256_512t<BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, 1, true, has_bias, stream_locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if ((n_tiles % 80) == 0 || k_tiles < 2) {
      launch_bm32_32x32_db256_512t<BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, 1, true, has_bias, stream_locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (N <= 4096 && K >= 10240 &&
               ws_numel >= SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 64) {
      launch_db128_sk<32, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else {
      launch_bm32_32x32_db256_512t_sk<BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, ws_numel, M, N, K, has_bias, stream_locks, dev_idx, ea, ew_rows, ew_scalar, stream);
    }
  } else if (M <= 64) {
    if (N <= 512 && K >= 1024) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 32;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_sk<32, 32, 160, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if ((K <= 512 && N <= 4096) || (N <= 3072 && K <= 3072)) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 64;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_sk<32, 64, 160, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (N >= 16384) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 64 * 128;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_sk<64, 128, 160, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 64 * 64;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_sk<64, 64, 160, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    }
  } else {
    if (N <= 512 && K >= 1024) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 32;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_sk<32, 32, 160, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (K <= 512 && N <= 4096) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 32 * 64;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_sk<32, 64, 160, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else if (N >= 16384) {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 64 * 128;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_sk<64, 128, 160, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    } else {
      const int64_t need = SG_LOCK_RESERVE + static_cast<int64_t>(160) * 2 * 64 * 64;
      TORCH_CHECK(ws_numel >= need, "skinny_gemm ws too small: need ", need, ", got ", ws_numel);
      launch_mma_sk<64, 64, 160, BF16_OUT>(x_ptr, w_ptr, b_ptr, y_ptr, ws_ptr, M, N, K, has_bias, dev_idx, ea, ew_rows, ew_scalar, stream);
    }
  }
}

at::Tensor skinny_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& ws,
    at::Tensor& y) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  const auto dev = x.device();
  TORCH_CHECK(w.is_cuda() && w.device() == dev && w.dtype() == torch::kFloat16 && w.is_contiguous() && w.dim() == 2);
  TORCH_CHECK(y.is_cuda() && y.device() == dev && y.dtype() == torch::kFloat16 && y.is_contiguous() && y.dim() == 2);
  TORCH_CHECK(ws.is_cuda() && ws.device() == dev && ws.dtype() == torch::kFloat32 && ws.is_contiguous());
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 128 && x.size(1) > 0 && x.size(1) <= INT32_MAX &&
              w.size(0) > 0 && w.size(0) <= INT32_MAX,
              "skinny_gemm_fp16 supports 1 <= M <= 128 and 0 < N, K <= INT32_MAX");
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t K = static_cast<int32_t>(x.size(1));
  const int32_t N = static_cast<int32_t>(w.size(0));
  TORCH_CHECK(w.size(1) == K && y.size(0) == M && y.size(1) == N,
              "skinny_gemm_fp16 shape mismatch between x, w, and y");
  TORCH_CHECK(K % 8 == 0, "skinny_gemm_fp16 supports K % 8 == 0");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(w.data_ptr())) & 15u) == 0u,
              "skinny_gemm_fp16 requires 16-byte aligned x and w pointers");

  const bool has_bias = bias.has_value() && bias.value().defined();
  if (has_bias) {
    const auto& b = bias.value();
    TORCH_CHECK(b.is_cuda() && b.device() == dev && b.dtype() == torch::kFloat16 &&
                b.is_contiguous() && b.numel() == N,
                "skinny_gemm_fp16 bias must be contiguous CUDA FP16 of length N on same device");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(b.data_ptr()) & 3u) == 0u,
                "skinny_gemm_fp16 requires 4-byte aligned bias pointer");
  }
  const half* b_ptr = has_bias ? reinterpret_cast<const half*>(bias.value().data_ptr<at::Half>()) : nullptr;
  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* w_ptr = reinterpret_cast<const half*>(w.data_ptr<at::Half>());
  half* y_ptr = reinterpret_cast<half*>(y.data_ptr<at::Half>());
  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  skinny_gemm_dispatch_impl<false>(
      x_ptr, w_ptr, b_ptr, y_ptr, ws.data_ptr<float>(), ws.numel(),
      M, N, K, has_bias, dev_idx, nullptr, nullptr, 0, stream);
  return y;
}

at::Tensor skinny_gemm_bf16_prepacked(
    const at::Tensor& x16,
    const at::Tensor& ex,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& ws,
    at::Tensor& y_bf16) {
  TORCH_CHECK(x16.is_cuda() && x16.dtype() == torch::kFloat16 && x16.is_contiguous() && x16.dim() == 2);
  const auto dev = x16.device();
  TORCH_CHECK(ex.is_cuda() && ex.device() == dev && ex.dtype() == torch::kInt16 && ex.dim() == 1);
  TORCH_CHECK(w16.is_cuda() && w16.device() == dev && w16.dtype() == torch::kFloat16 && w16.is_contiguous() && w16.dim() == 2);
  TORCH_CHECK(y_bf16.is_cuda() && y_bf16.device() == dev && y_bf16.dtype() == torch::kBFloat16 && y_bf16.is_contiguous() && y_bf16.dim() == 2);
  TORCH_CHECK(ws.is_cuda() && ws.device() == dev && ws.dtype() == torch::kFloat32 && ws.is_contiguous());
  TORCH_CHECK(x16.size(0) >= 1 && x16.size(0) <= 128 && x16.size(1) > 0 && x16.size(1) <= INT32_MAX &&
              w16.size(0) > 0 && w16.size(0) <= INT32_MAX,
              "skinny_gemm_bf16_prepacked supports 1 <= M <= 128 and 0 < N, K <= INT32_MAX");
  const int32_t M = static_cast<int32_t>(x16.size(0));
  const int32_t K = static_cast<int32_t>(x16.size(1));
  const int32_t N = static_cast<int32_t>(w16.size(0));
  TORCH_CHECK(ex.size(0) == M && w16.size(1) == K && y_bf16.size(0) == M && y_bf16.size(1) == N,
              "skinny_gemm_bf16_prepacked shape mismatch between x16, ex, w16, and y_bf16");
  TORCH_CHECK(K % 8 == 0, "skinny_gemm_bf16_prepacked supports K % 8 == 0");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x16.data_ptr()) |
                reinterpret_cast<uintptr_t>(w16.data_ptr())) & 15u) == 0u,
              "skinny_gemm_bf16_prepacked requires 16-byte aligned x16 and w16 pointers");

  at::Tensor ex_c = ex.is_contiguous() ? ex : ex.contiguous();
  const bool has_ew_rows = ew_rows.has_value() && ew_rows.value().defined();
  TORCH_CHECK(!(has_ew_rows && ew_scalar != 0),
              "skinny_gemm_bf16_prepacked: cannot specify both ew_rows and non-zero ew_scalar");
  at::Tensor ew_rows_c;
  const int16_t* ew_rows_ptr = nullptr;
  int32_t eff_ew_scalar = static_cast<int32_t>(ew_scalar);
  if (has_ew_rows) {
    const auto& er = ew_rows.value();
    TORCH_CHECK(er.is_cuda() && er.device() == dev && er.dtype() == torch::kInt16 &&
                er.dim() == 1 && (er.size(0) == N || er.size(0) == 1),
                "skinny_gemm_bf16_prepacked ew_rows must be 1D CUDA int16 of length N or 1");
    ew_rows_c = er.contiguous();
    ew_rows_ptr = ew_rows_c.data_ptr<int16_t>();
    eff_ew_scalar = (ew_rows_c.size(0) == 1) ? 1 : 0;
  }

  const bool has_bias = bias.has_value() && bias.value().defined();
  const __nv_bfloat16* b_ptr = nullptr;
  if (has_bias) {
    const auto& b = bias.value();
    TORCH_CHECK(b.is_cuda() && b.device() == dev && b.dtype() == torch::kBFloat16 &&
                b.is_contiguous() && b.numel() == N,
                "skinny_gemm_bf16_prepacked bias must be contiguous CUDA BF16 of length N on same device");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(b.data_ptr()) & 3u) == 0u,
                "skinny_gemm_bf16_prepacked requires 4-byte aligned bias pointer");
    b_ptr = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  }

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const half* x16_ptr = reinterpret_cast<const half*>(x16.data_ptr<at::Half>());
  const half* w16_ptr = reinterpret_cast<const half*>(w16.data_ptr<at::Half>());
  __nv_bfloat16* y_ptr = reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr());
  skinny_gemm_dispatch_impl<true>(
      x16_ptr, w16_ptr, b_ptr, y_ptr, ws.data_ptr<float>(), ws.numel(),
      M, N, K, has_bias, dev_idx,
      ex_c.data_ptr<int16_t>(), ew_rows_ptr, eff_ew_scalar, stream);
  return y_bf16;
}

void skinny_gemm_bf16_prepacked_auto_ws(
    const at::Tensor& x16,
    const at::Tensor& ex,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y_bf16) {
  const auto dev = x16.device();
  const int dev_idx = dev.index();
  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const int32_t M = static_cast<int32_t>(x16.size(0));
  const int32_t K = static_cast<int32_t>(x16.size(1));
  const int32_t N = static_cast<int32_t>(w16.size(0));

  at::Tensor ex_c = ex.is_contiguous() ? ex : ex.contiguous();
  const bool has_ew_rows = ew_rows.has_value() && ew_rows.value().defined();
  TORCH_CHECK(!(has_ew_rows && ew_scalar != 0),
              "skinny_gemm_bf16_prepacked: cannot specify both ew_rows and non-zero ew_scalar");
  at::Tensor ew_rows_c;
  const int16_t* ew_rows_ptr = nullptr;
  int32_t eff_ew_scalar = static_cast<int32_t>(ew_scalar);
  if (has_ew_rows) {
    const auto& er = ew_rows.value();
    TORCH_CHECK(er.is_cuda() && er.device() == dev && er.dtype() == torch::kInt16 &&
                er.dim() == 1 && (er.size(0) == N || er.size(0) == 1),
                "skinny_gemm_bf16_prepacked ew_rows must be 1D CUDA int16 of length N or 1");
    ew_rows_c = er.contiguous();
    ew_rows_ptr = ew_rows_c.data_ptr<int16_t>();
    eff_ew_scalar = (ew_rows_c.size(0) == 1) ? 1 : 0;
  }
  const bool has_bias = bias.has_value() && bias.value().defined();
  at::Tensor bias_c;
  const __nv_bfloat16* b_ptr = nullptr;
  if (has_bias) {
    bias_c = bias.value().is_contiguous() ? bias.value() : bias.value().contiguous();
    b_ptr = reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr());
  }

  float* ws_ptr = nullptr;
  int64_t ws_numel = 0;
  at::Tensor tmp_ws;
  const bool m1_no_ws =
      (M == 1) && ((K <= 256 && N <= 4096) || (N <= 512 && K >= 1024) ||
                   (N <= 8192 && K >= 4096) || choose_split_k_fma(N, K, 4) == 1);
  if (!m1_no_ws) {
    const SgStreamScratch sc = get_sg_stream_scratch(dev_idx, stream, false, true);
    if (sc.skinny_ws != nullptr) {
      ws_ptr = sc.skinny_ws;
      ws_numel = SG_AUTO_WS_FLOATS;
    } else {
      tmp_ws = at::empty({SG_AUTO_WS_FLOATS}, x16.options().dtype(torch::kFloat32));
      cudaMemsetAsync(tmp_ws.data_ptr<float>(), 0, SG_LOCK_RESERVE * sizeof(float), stream);
      ws_ptr = tmp_ws.data_ptr<float>();
      ws_numel = SG_AUTO_WS_FLOATS;
    }
  }
  const half* x16_ptr = reinterpret_cast<const half*>(x16.data_ptr<at::Half>());
  const half* w16_ptr = reinterpret_cast<const half*>(w16.data_ptr<at::Half>());
  __nv_bfloat16* y_ptr = reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr());
  skinny_gemm_dispatch_impl<true>(
      x16_ptr, w16_ptr, b_ptr, y_ptr, ws_ptr, ws_numel,
      M, N, K, has_bias, dev_idx,
      ex_c.data_ptr<int16_t>(), ew_rows_ptr, eff_ew_scalar, stream);
}

at::Tensor skinny_gemm_bf16_packed(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& ws,
    at::Tensor& y_bf16) {
  TORCH_CHECK(x_bf16.is_cuda() && x_bf16.dtype() == torch::kBFloat16 && x_bf16.is_contiguous() && x_bf16.dim() == 2);
  const auto dev = x_bf16.device();
  TORCH_CHECK(x_bf16.size(0) >= 1 && x_bf16.size(0) <= 128 && x_bf16.size(1) > 0 && x_bf16.size(1) <= INT32_MAX,
              "skinny_gemm_bf16_packed supports 1 <= M <= 128 and 0 < K <= INT32_MAX");
  const int32_t M = static_cast<int32_t>(x_bf16.size(0));
  const int32_t K = static_cast<int32_t>(x_bf16.size(1));
  TORCH_CHECK(K % 8 == 0, "skinny_gemm_bf16_packed supports K % 8 == 0");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x_bf16.data_ptr()) & 15u) == 0u,
              "skinny_gemm_bf16_packed requires 16-byte aligned x_bf16 pointer");
  TORCH_CHECK(!((ew_rows.has_value() && ew_rows.value().defined()) && ew_scalar != 0),
              "skinny_gemm_bf16_packed: cannot specify both ew_rows and non-zero ew_scalar");

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();

  at::Tensor x16 = at::empty({M, K}, x_bf16.options().dtype(torch::kFloat16));
  at::Tensor ea = at::empty({M}, x_bf16.options().dtype(torch::kInt16));
  const cudaError_t qerr = volta_bf16::core::quantize_rows(
      reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
      reinterpret_cast<__half*>(x16.data_ptr()),
      ea.data_ptr<int16_t>(),
      M, K, K, 1, K, volta_bf16::core::kDefaultTargetExp, stream);
  TORCH_CHECK(qerr == cudaSuccess, "skinny_gemm_bf16_packed quantize_rows failed: ", cudaGetErrorString(qerr));
  return skinny_gemm_bf16_prepacked(x16, ea, w16, ew_rows, ew_scalar, bias, ws, y_bf16);
}

// ---------------------------------------------------------------------------
// V16 Fused GateUp + SiLU/GELU-tanh + Mul Host Dispatcher (ALL M >= 1!)
// ---------------------------------------------------------------------------
at::Tensor fused_gate_up_act_mul_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    int64_t act_type) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() >= 2,
              "fused_gate_up_act_mul_fp16 requires CUDA FP16 x with dim >= 2");
  const auto dev = x.device();
  TORCH_CHECK(w.is_cuda() && w.device() == dev && w.dtype() == torch::kFloat16 &&
              w.dim() == 2 && w.is_contiguous(),
              "fused_gate_up_act_mul_fp16 requires contiguous 2D CUDA FP16 weight on same device");
  TORCH_CHECK(act_type == 0 || act_type == 1, "fused_gate_up_act_mul_fp16 supports act_type 0 (silu) or 1 (gelu_tanh)");
  const int64_t two_d = w.size(0);
  const int64_t K = w.size(1);
  TORCH_CHECK((two_d & 1) == 0 && two_d > 0 && K > 0 && x.size(-1) == K);
  const int64_t D = two_d >> 1;

  c10::DeviceGuard device_guard(dev);
  auto out_sizes = x.sizes().vec();
  out_sizes.back() = D;
  at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  const int64_t M = x_c.numel() / K;
  at::Tensor y = at::empty(out_sizes, x.options());
  if (M == 0) return y;

  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const bool fast_aligned = ((K & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15) == 0) &&
                            ((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0);

  if (fast_aligned && M <= 32) {
    const half* x_ptr = reinterpret_cast<const half*>(x_c.data_ptr<at::Half>());
    const half* w_ptr = reinterpret_cast<const half*>(w.data_ptr<at::Half>());
    half* y_ptr = reinterpret_cast<half*>(y.data_ptr<at::Half>());
    if (M == 1) {
      const dim3 grid((static_cast<int32_t>(D) + 3) / 4);
      if (act_type == 0) {
        fused_gu_act_m1_kernel<0><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(D), static_cast<int32_t>(K));
      } else {
        fused_gu_act_m1_kernel<1><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(D), static_cast<int32_t>(K));
      }
      return y;
    }
    if (M <= 8) {
      static std::atomic<uint32_t> cm8{0};
      const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
      if (bit && !(cm8.load(std::memory_order_relaxed) & bit)) {
        cudaFuncSetAttribute(fused_gu_act_bm8_db256_kernel<0, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fused_gu_act_bm8_db256_kernel<0, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fused_gu_act_bm8_db256_kernel<1, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fused_gu_act_bm8_db256_kernel<1, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cm8.fetch_or(bit, std::memory_order_relaxed);
      }
      const dim3 grid((static_cast<int32_t>(D) + 15) / 16, 1, 1);
      const bool stg = (K >= 4096);
      if (act_type == 0) {
        if (stg) fused_gu_act_bm8_db256_kernel<0, true><<<grid, 256, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K));
        else     fused_gu_act_bm8_db256_kernel<0, false><<<grid, 256, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K));
      } else {
        if (stg) fused_gu_act_bm8_db256_kernel<1, true><<<grid, 256, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K));
        else     fused_gu_act_bm8_db256_kernel<1, false><<<grid, 256, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K));
      }
      return y;
    }
    if (M <= 16) {
      static std::atomic<uint32_t> cm16{0};
      const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
      if (bit && !(cm16.load(std::memory_order_relaxed) & bit)) {
        cudaFuncSetAttribute(fused_gu_act_bm16_db128_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fused_gu_act_bm16_db128_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cm16.fetch_or(bit, std::memory_order_relaxed);
      }
      const dim3 grid((static_cast<int32_t>(D) + 15) / 16, 1, 1);
      if (act_type == 0) {
        fused_gu_act_bm16_db128_kernel<0><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K));
      } else {
        fused_gu_act_bm16_db128_kernel<1><<<grid, 128, 0, stream>>>(x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K));
      }
      return y;
    }
    // 17 <= M <= 32: 96 KiB dyn SMEM 512t DB256 + Stream-K remainder-wave (ZERO wave tail!)
    static std::atomic<uint32_t> cm32{0};
    const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
    if (bit && !(cm32.load(std::memory_order_relaxed) & bit)) {
      auto cfg = [](auto fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      };
      cfg(fused_gu_act_bm32_db256_512t_kernel<0, false>);
      cfg(fused_gu_act_bm32_db256_512t_kernel<1, false>);
      cfg(fused_gu_act_bm32_db256_512t_sk_kernel<0>);
      cfg(fused_gu_act_bm32_db256_512t_sk_kernel<1>);
      cm32.fetch_or(bit, std::memory_order_relaxed);
    }
    const int32_t n_tiles = (static_cast<int32_t>(D) + 31) / 32;
    const int32_t k_tiles = (static_cast<int32_t>(K) + 255) / 256;
    const int32_t dp_tiles = (n_tiles / 80) * 80;
    const int32_t sk_tiles = n_tiles - dp_tiles;
    if (sk_tiles > 0 && k_tiles >= 4 && sk_tiles <= SG_FUSED_LOCKS && sk_tiles * k_tiles > sk_tiles) {
      const SgStreamScratch sc = get_sg_stream_scratch(dev_idx, stream, true);
      if (sc.locks != nullptr && sc.gu_sk_ws != nullptr) {
        const int32_t sk_work = sk_tiles * k_tiles;
        const int32_t grid_ctas = (dp_tiles > 0) ? 80 : ((sk_work < 80) ? sk_work : 80);
        const int32_t sk_ctas = (sk_work < 80) ? sk_work : 80;
        if (act_type == 0) {
          fused_gu_act_bm32_db256_512t_sk_kernel<0><<<grid_ctas, 512, 98304, stream>>>(
              x_ptr, w_ptr, y_ptr, sc.gu_sk_ws, sc.locks,
              static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K),
              dp_tiles, sk_tiles, sk_ctas, grid_ctas);
        } else {
          fused_gu_act_bm32_db256_512t_sk_kernel<1><<<grid_ctas, 512, 98304, stream>>>(
              x_ptr, w_ptr, y_ptr, sc.gu_sk_ws, sc.locks,
              static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K),
              dp_tiles, sk_tiles, sk_ctas, grid_ctas);
        }
        return y;
      }
    }
    const dim3 grid(n_tiles, 1, 1);
    if (act_type == 0) {
      fused_gu_act_bm32_db256_512t_kernel<0, false><<<grid, 512, 98304, stream>>>(
          x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K));
    } else {
      fused_gu_act_bm32_db256_512t_kernel<1, false><<<grid, 512, 98304, stream>>>(
          x_ptr, w_ptr, y_ptr, static_cast<int32_t>(M), static_cast<int32_t>(D), static_cast<int32_t>(K));
    }
    return y;
  }

  // M > 32 (or unaligned): Wave-3 fused GateUp + SiLU/GeLU-tanh*Mul (zero [M, 2*D] HBM temp!)
  // Strictly gated to winning regimes: M in [193..384] (64x256x32), K >= 3584 & M >= 448
  // (Qwen3/LLaDA/Dream), or K < 3584 & M >= 2560 (Qwen3.5/Gemma-4 L=4096: 81-82 TF!).
  at::Tensor x2 = x_c.view({M, K});
  if (fast_aligned &&
      (((M >= 193 && M <= 384) && (D & 127) == 0) ||
       (M >= 448 && (K >= 3584 || M >= 2560))) &&
      D >= 8192 && (D & 63) == 0 && (K & 31) == 0) {
    at::Tensor act_out = at::empty({M, D}, x.options());
    if (hmma_bm64_gu_act_fp16(x2, w, act_out, act_type)) {
      return act_out.view(out_sizes);
    }
  }
  at::Tensor gate_up = at::empty({M, two_d}, x.options());
  bool done = false;
  if (fast_aligned && M <= 128 && two_d >= 64 && K >= 256 && two_d * K >= 131072LL) {
    const int64_t ws_floats = SG_LOCK_RESERVE + 160LL * 2 * 64 * 128;
    at::Tensor ws = at::empty({ws_floats}, x.options().dtype(torch::kFloat32));
    cudaMemsetAsync(ws.data_ptr<float>(), 0, SG_LOCK_RESERVE * sizeof(float), stream);
    skinny_gemm_fp16(x2, w, c10::nullopt, ws, gate_up);
    done = true;
  } else if (fast_aligned && M >= 129) {
    done = prefill_gemm_fp16(x2, w, c10::nullopt, gate_up);
  }
  if (!done) {
    at::mm_out(gate_up, x2, w.t());
  }
  if ((two_d & 15) == 0) {
    at::Tensor act_out = fused_act_and_mul_fp16(gate_up, act_type);
    return act_out.view(out_sizes);
  }
  // Odd-D generic fallback
  auto chunks = gate_up.split(D, -1);
  at::Tensor g32 = chunks[0].to(torch::kFloat32);
  at::Tensor u32 = chunks[1].to(torch::kFloat32);
  at::Tensor a32 = (act_type == 0) ? (g32 * at::sigmoid(g32)) : at::gelu(g32, "tanh");
  return (a32 * u32).to(torch::kFloat16).view(out_sizes);
}

// ---------------------------------------------------------------------------
// V16 Fused Gemma-4 PLE Gate + GELU-tanh * ple_in Host Dispatcher (ALL M >= 1!)
// ---------------------------------------------------------------------------
at::Tensor fused_ple_gate_gelu_mul_fp16(
    const at::Tensor& x,
    const at::Tensor& w_gate,
    const at::Tensor& ple_in) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2 && x.stride(1) == 1);
  const auto dev = x.device();
  TORCH_CHECK(w_gate.is_cuda() && w_gate.device() == dev && w_gate.dtype() == torch::kFloat16 &&
              w_gate.dim() == 2 && w_gate.is_contiguous());
  TORCH_CHECK(ple_in.is_cuda() && ple_in.device() == dev && ple_in.dtype() == torch::kFloat16 &&
              ple_in.dim() == 2 && ple_in.stride(1) == 1);
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t K = static_cast<int32_t>(x.size(1));
  const int32_t N = static_cast<int32_t>(w_gate.size(0));
  TORCH_CHECK(w_gate.size(1) == K && ple_in.size(0) == M && ple_in.size(1) == N);

  c10::DeviceGuard device_guard(dev);
  at::Tensor out = at::empty({M, N}, x.options());
  if (M == 0 || N == 0) return out;

  at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const half* x_ptr = reinterpret_cast<const half*>(x_c.data_ptr<at::Half>());
  const half* w_ptr = reinterpret_cast<const half*>(w_gate.data_ptr<at::Half>());
  const half* p_ptr = reinterpret_cast<const half*>(ple_in.data_ptr<at::Half>());
  half* y_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

  const bool fast_aligned = ((K & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15) == 0) &&
                            ((reinterpret_cast<uintptr_t>(w_gate.data_ptr()) & 15) == 0);

  if (fast_aligned && M == 1) {
    ple_gate_m1_fast_kernel<<<(N + 3) / 4, 128, 0, stream>>>(x_ptr, w_ptr, p_ptr, y_ptr, N, K);
    return out;
  }
  if (fast_aligned && M <= 8 && N <= 512 && K >= 256) {
    ple_gate_m8_fast_kernel<<<(N + 1) / 2, 256, 0, stream>>>(x_ptr, w_ptr, p_ptr, y_ptr, M, N, K, ple_in.stride(0));
    return out;
  }
  if (fast_aligned && M <= 32 && N <= 512 && K >= 256) {
    dim3 grid((N + 15) / 16, 1, (M + 15) / 16);
    ple_gate_m32_noatomic_kernel<<<grid, 256, 0, stream>>>(x_ptr, w_ptr, p_ptr, y_ptr, M, N, K, ple_in.stride(0));
    return out;
  }

  // M > 32 (e.g., L=512/2048/4096 prefill): cuBLAS gate_proj + native SM70 CUDA gelu_tanh * ple_in (ZERO Triton!)
  at::Tensor gate = at::empty({M, N}, x.options());
  at::mm_out(gate, x_c, w_gate.t());
  const half* g_ptr = reinterpret_cast<const half*>(gate.data_ptr<at::Half>());
  const bool vec8 = ((N & 7) == 0) && ((ple_in.stride(0) & 7) == 0);
  const int64_t n_work = vec8 ? (static_cast<int64_t>(M) * (N >> 3)) : (static_cast<int64_t>(M) * N);
  const int32_t blocks = static_cast<int32_t>((n_work + 255) / 256);
  gelu_tanh_mul_vec8_kernel<<<blocks, 256, 0, stream>>>(g_ptr, p_ptr, y_ptr, ple_in.stride(0), M, N);
  return out;
}

static std::atomic<uint32_t> g_sg_prewarm_mask{0};

void prewarm_skinny_gemm_carveouts_for_device(int dev_idx) {
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (!bit || (g_sg_prewarm_mask.load(std::memory_order_relaxed) & bit)) return;
  c10::DeviceGuard device_guard(
      c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_idx)));
  auto cfg_dyn = [](auto fn, int smem) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  };
  auto cfg_co = [](auto fn) {
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  };
  auto cfg_dtype = [&](auto bf16_tag) {
    constexpr bool B = decltype(bf16_tag)::value;
    cfg_dyn(skinny_gemm_bm32_32x32_db256_512t_sk_kernel<false, B>, 65536);
    cfg_dyn(skinny_gemm_bm32_32x32_db256_512t_sk_kernel<true,  B>, 65536);
    cfg_dyn(skinny_gemm_bm32_32x32_db256_512t_kernel<false, false, false, B>, 65536);
    cfg_dyn(skinny_gemm_bm32_32x32_db256_512t_kernel<false, false, true,  B>, 65536);
    cfg_dyn(skinny_gemm_bm32_32x32_db256_512t_kernel<false, true,  false, B>, 65536);
    cfg_dyn(skinny_gemm_bm32_32x32_db256_512t_kernel<true,  false, false, B>, 65536);
    cfg_dyn(skinny_gemm_bm32_32x32_db256_512t_kernel<true,  false, true,  B>, 65536);
    cfg_dyn(skinny_gemm_bm32_32x32_db256_512t_kernel<true,  true,  false, B>, 65536);
    cfg_dyn(skinny_gemm_bm32_32x64_db256_512t_kernel<false, false, B>, 98304);
    cfg_dyn(skinny_gemm_bm32_32x64_db256_512t_kernel<false, true,  B>, 98304);
    cfg_dyn(skinny_gemm_bm32_32x64_db256_512t_kernel<true,  false, B>, 98304);
    cfg_dyn(skinny_gemm_bm32_32x64_db256_512t_kernel<true,  true,  B>, 98304);
    cfg_co(skinny_gemm_bm8_db256_kernel<false, false, false, B>);
    cfg_co(skinny_gemm_bm8_db256_kernel<false, false, true,  B>);
    cfg_co(skinny_gemm_bm8_db256_kernel<false, true,  false, B>);
    cfg_co(skinny_gemm_bm8_db256_kernel<true,  false, false, B>);
    cfg_co(skinny_gemm_bm8_db256_kernel<true,  false, true,  B>);
    cfg_co(skinny_gemm_bm8_db256_kernel<true,  true,  false, B>);
    cfg_co(skinny_gemm_bm8_db256_sk_kernel<false, B>);
    cfg_co(skinny_gemm_bm8_db256_sk_kernel<true,  B>);
  };
  cfg_dtype(std::false_type{});
  cfg_dtype(std::true_type{});
  cfg_co(fused_gu_act_bm8_db256_kernel<0, false>);
  cfg_co(fused_gu_act_bm8_db256_kernel<0, true>);
  cfg_co(fused_gu_act_bm8_db256_kernel<1, false>);
  cfg_co(fused_gu_act_bm8_db256_kernel<1, true>);
  cfg_co(fused_gu_act_bm16_db128_kernel<0>);
  cfg_co(fused_gu_act_bm16_db128_kernel<1>);
  cfg_dyn(fused_gu_act_bm32_db256_512t_kernel<0, false>, 98304);
  cfg_dyn(fused_gu_act_bm32_db256_512t_kernel<1, false>, 98304);
  cfg_dyn(fused_gu_act_bm32_db256_512t_sk_kernel<0>, 98304);
  cfg_dyn(fused_gu_act_bm32_db256_512t_sk_kernel<1>, 98304);
  g_sg_prewarm_mask.fetch_or(bit, std::memory_order_relaxed);
}

}  // namespace attpatt_v100
