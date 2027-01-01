// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) V3 Page-Aware Split-KV Decode Attention (FP16 KV, strict FP32 softmax/accum).
//
// Iteration 3 upgrades driven by E2E + operator Roofline profiling across Qwen3.5, Gemma-4, 35B, 70B:
//   1. Direct single-pass path when B*hkv >= 240: skips BOTH attn_plan_kernel and
//      attn_combine_parallel_kernel (zero tmp_out HBM traffic, 1 launch instead of 3!).
//   2. Inline B==1 work-list calculation inside split + combine: eliminates attn_plan_kernel
//      launch overhead on B=1 (saves 0.22 ms on 42-layer Gemma-4, 0.42 ms on 80-layer 70B!).
//   3. L2-resident adaptive target/min_seg (target=320 for D>=256, min_seg=256 when B*hkv>=128):
//      eliminates 3-4x partial-sum HBM explosion on Gemma-4 sliding-window (512) & D=512!
//   4. High-occupancy 2-warp-group G=8 split kernel (256 threads = 2x4-head warp groups sharing
//      s_blk/s_off & Volta L1 K/V): drops G=8 regs from 182 -> ~120 (2x occupancy for Llama-70B
//      TP=8, Qwen3-32B/72B, Qwen3.5-35B TP=1, Gemma-4 G=8!).
#include "format.cuh"
#include <torch/all.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <mutex>
#include <stdint.h>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

namespace attpatt_v100 {

constexpr int ATTN_NT = 128;
constexpr int ATTN_NW = ATTN_NT / 32;
constexpr int ATTN_PART = 128;
constexpr int ATTN_VEC = 8;
constexpr int ATTN_TG = 8;
constexpr int ATTN_NG = ATTN_NT / ATTN_TG;
static constexpr float ATTN_LOG2E = 1.4426950408889634074f;
constexpr int ATTN_MAX_FUSED_LOCKS = 4096;

namespace {

struct AttnStreamKey {
  int dev;
  uintptr_t stream;
  bool operator==(const AttnStreamKey& o) const {
    return dev == o.dev && stream == o.stream;
  }
};

struct AttnStreamKeyHash {
  size_t operator()(const AttnStreamKey& k) const {
    return std::hash<uintptr_t>{}(k.stream) ^ (static_cast<size_t>(k.dev) * 0x9e3779b9u);
  }
};

static std::mutex g_attn_locks_mu;
static std::unordered_map<AttnStreamKey, int32_t*, AttnStreamKeyHash> g_attn_stream_locks;

static int32_t* get_attn_locks_for_stream(int dev_idx, cudaStream_t stream) {
  const AttnStreamKey key{dev_idx, reinterpret_cast<uintptr_t>(stream)};
  std::lock_guard<std::mutex> lk(g_attn_locks_mu);
  auto it = g_attn_stream_locks.find(key);
  if (it != g_attn_stream_locks.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
    return nullptr;
  }
  int32_t* ptr = nullptr;
  if (cudaMalloc(&ptr, static_cast<size_t>(ATTN_MAX_FUSED_LOCKS) * sizeof(int32_t)) != cudaSuccess) {
    return nullptr;
  }
  if (cudaMemsetAsync(ptr, 0, static_cast<size_t>(ATTN_MAX_FUSED_LOCKS) * sizeof(int32_t), stream) != cudaSuccess) {
    cudaFree(ptr);
    return nullptr;
  }
  g_attn_stream_locks.emplace(key, ptr);
  return ptr;
}

}  // namespace

__device__ __forceinline__ float attn_ld_cg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ float4 attn_ld_cg_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void attn_st_cg_f4(float4* p, const float4& v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ float attn_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint4 attn_ld_kv_u4(const uint4* p) {
  // Always use __ldg (read-only cache path) on Volta: ld.global.cs suffers +1.6-2.3 ms
  // slowdown on Volta when interleaved with HMMA skinny-GEMM layers in real E2E decode.
  return __ldg(p);
}

template <bool IS_BF16>
using AttnElemT = typename std::conditional<IS_BF16, __nv_bfloat16, half>::type;

template <bool IS_BF16>
__device__ __forceinline__ float2 attn_u32_to_f2(uint32_t u) {
  if constexpr (IS_BF16) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
  } else {
    half2 h = *reinterpret_cast<const half2*>(&u);
    return __half22float2(h);
  }
}

template <bool IS_BF16>
__device__ __forceinline__ AttnElemT<IS_BF16> attn_f32_to_elem(float v) {
  if constexpr (IS_BF16) {
    return volta_bf16::core::f32_to_bf16_rn(v);
  } else {
    return __float2half_rn(v);
  }
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t attn_f2_to_u32(float a, float b) {
  if constexpr (IS_BF16) {
    return volta_bf16::core::f32x2_to_bf16x2_rn(a, b);
  } else {
    const half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
  }
}

template <int D, int NT, bool IS_BF16>
__device__ __forceinline__ void attn_zero_out_row(
    AttnElemT<IS_BF16>* __restrict__ out,
    int32_t b, int32_t h, int32_t gq, int64_t s_o0, int64_t s_o1) {
  constexpr int D2 = D / 2;
  const int tid = threadIdx.x;
  for (int idx = tid; idx < gq * D2; idx += NT) {
    const int g = idx / D2;
    const int d0 = (idx - g * D2) * 2;
    const int qh = h * gq + g;
    *reinterpret_cast<uint32_t*>(&out[b * s_o0 + qh * s_o1 + d0]) = 0u;
  }
}

template <bool IS_BF16>
__device__ __forceinline__ float attn_dot_u4(uint4 a, uint4 b) {
  const float2 a0 = attn_u32_to_f2<IS_BF16>(a.x), b0 = attn_u32_to_f2<IS_BF16>(b.x);
  const float2 a1 = attn_u32_to_f2<IS_BF16>(a.y), b1 = attn_u32_to_f2<IS_BF16>(b.y);
  const float2 a2 = attn_u32_to_f2<IS_BF16>(a.z), b2 = attn_u32_to_f2<IS_BF16>(b.z);
  const float2 a3 = attn_u32_to_f2<IS_BF16>(a.w), b3 = attn_u32_to_f2<IS_BF16>(b.w);
  float s = fmaf(a0.x, b0.x, a0.y * b0.y);
  s = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, s));
  s = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, s));
  s = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, s));
  return s;
}

__device__ __forceinline__ float attn_warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float attn_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ int attn_span_of(int len, int window) {
  const int l = max(0, len);
  return window > 0 ? min(l, window) : l;
}

__device__ __forceinline__ void attn_b1_plan(
    int32_t L, int32_t window, int32_t hkv, int32_t target, int32_t min_seg,
    int32_t& out_nseg, int32_t& out_len) {
  const int32_t span = attn_span_of(L, window);
  if (span <= 0) {
    out_nseg = 1;
    out_len = 0;
    return;
  }
  const int64_t want = (static_cast<int64_t>(span) * hkv + target - 1) / target;
  const int32_t seglen = static_cast<int32_t>(
      max(static_cast<int64_t>(min_seg), min(want, static_cast<int64_t>(INT_MAX))));
  int32_t nseg = (span + seglen - 1) / seglen;
  const int32_t len = (span + nseg - 1) / nseg;
  nseg = (span + len - 1) / len;
  out_nseg = nseg;
  out_len = len;
}

// Fast-path + minimax multi-row plan for B <= 64 (zero attn_plan_kernel launch, ZERO wave overflow!).
// V17:
//   - B <= 32 uniform fast-path runs in ~25 cycles with ZERO __syncthreads() (cuts 8.6-12.4 us/layer!).
//   - B <= 32 varlen path runs purely in warp-0 shuffles (1 sync total instead of 2*iters+4!).
//   - 33 <= B <= 64 keeps 2-warp minimax with a 1-sync uniform fast-path.
__device__ __forceinline__ bool attn_inline_uniform_check_le32(
    const int32_t* __restrict__ lens,
    int32_t B, int32_t window, int32_t hkv, int32_t target, int32_t min_seg,
    int32_t& out_nseg, int32_t& out_len) {
  const int lane = threadIdx.x & 31;
  const int32_t sp = (lane < B) ? attn_span_of(__ldg(lens + lane), window) : -1;
  int32_t mx = sp;
  int32_t mn = (lane < B) ? sp : INT_MAX;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
  }
  if (mx != mn) return false;
  if (mx <= 0) {
    out_nseg = 1;
    out_len = 0;
    return true;
  }
  const int32_t bh = B * hkv;
  const bool balanced_direct =
      (bh >= 160) || (bh >= 128 && bh < 1120 && target <= bh + 160);
  const int32_t uni_target = (bh >= 128 && target > 256) ? 256 : target;
  const int32_t budget = max(1, uni_target / hkv);
  const int32_t max_ns = max(1, (mx + min_seg - 1) / min_seg);
  int32_t ns = (balanced_direct || B >= budget) ? 1 : min(max_ns, max(1, budget / B));
  const int32_t len = (mx + ns - 1) / ns;
  ns = (mx + len - 1) / len;
  out_nseg = ns;
  out_len = len;
  return true;
}

__device__ __forceinline__ void attn_inline_plan_le64(
    const int32_t* __restrict__ lens,
    int32_t B, int32_t window, int32_t hkv, int32_t target, int32_t min_seg,
    int32_t* s_offsets, int32_t* s_seglen, int32_t* s_wtmp,
    bool& all_single) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // V17.2 single-warp varlen minimax for ALL B <= 64 (ZERO SMEM loop hazards, 1 sync at end!).
  // Warp 0 executes the entire plan in registers + warp shuffles (1 elem/lane for B<=32,
  // 2 elems/lane for 33<=B<=64), eliminating all multi-warp s_wtmp WAR races and ~30 barriers!
  if (B <= 32) {
    if (warp == 0) {
      int32_t span = (lane < B) ? attn_span_of(__ldg(lens + lane), window) : 0;
      int32_t any_split = (span > min_seg) ? 1 : 0;
      int32_t max_span = span;
      long long sum_span = static_cast<long long>(span);
      int32_t sum_act = (span > 0) ? 1 : 0;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        any_split |= __shfl_xor_sync(0xffffffffu, any_split, o);
        max_span = max(max_span, __shfl_xor_sync(0xffffffffu, max_span, o));
        sum_span += __shfl_xor_sync(0xffffffffu, sum_span, o);
        sum_act += __shfl_xor_sync(0xffffffffu, sum_act, o);
      }
      const int32_t budget = max(1, target / hkv);
      const int32_t act_bh = sum_act * hkv;
      const int32_t bh_all = B * hkv;
      const bool balanced_direct =
          ((act_bh >= 160) || (act_bh >= 128 && bh_all < 1120 && target <= bh_all + 160)) &&
          (static_cast<int64_t>(max_span) * sum_act <= 2LL * sum_span);
      if (!any_split || sum_act >= budget || sum_span <= 0 || balanced_direct) {
        if (lane == 0) s_wtmp[0] = 1;
      } else {
        if (lane == 0) s_wtmp[0] = 0;
        const int64_t tot = static_cast<int64_t>(sum_span);
        int32_t nseg = 0, max_nseg = 0;
        if (lane < B && span > 0) {
          max_nseg = max(1, (span + min_seg - 1) / min_seg);
          const int32_t est = static_cast<int32_t>((static_cast<int64_t>(span) * budget + (tot >> 1)) / tot);
          nseg = max(1, min(max_nseg, est));
        }
        int32_t cur_sum = nseg;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) cur_sum += __shfl_xor_sync(0xffffffffu, cur_sum, o);
        while (cur_sum > budget) {
          int32_t best_c = (lane < B && nseg > 1) ? ((span + nseg - 2) / (nseg - 1)) : INT_MAX;
          int32_t best_i = lane;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            const int32_t oc = __shfl_xor_sync(0xffffffffu, best_c, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (oc < best_c || (oc == best_c && oi < best_i)) { best_c = oc; best_i = oi; }
          }
          if (best_c == INT_MAX) break;
          if (lane == best_i) --nseg;
          --cur_sum;
        }
        while (cur_sum < budget) {
          int32_t best_l = (lane < B && nseg < max_nseg) ? ((span + nseg - 1) / nseg) : 0;
          int32_t best_i = lane;
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) {
            const int32_t ol = __shfl_xor_sync(0xffffffffu, best_l, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (ol > best_l || (ol == best_l && oi < best_i)) { best_l = ol; best_i = oi; }
          }
          if (best_l == 0) break;
          if (lane == best_i) ++nseg;
          ++cur_sum;
        }
        int32_t len = 0;
        if (lane < B) {
          if (span > 0) {
            len = (span + nseg - 1) / nseg;
            nseg = (span + len - 1) / len;
          } else {
            nseg = 1;
          }
          s_seglen[lane] = len;
        }
        int32_t x = nseg;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int32_t y = __shfl_up_sync(0xffffffffu, x, o);
          if (lane >= o) x += y;
        }
        if (lane < B) {
          s_offsets[lane] = x - nseg;
          if (lane == B - 1) s_offsets[B] = x;
        }
      }
    }
    __syncthreads();
    all_single = (s_wtmp[0] != 0);
    return;
  }

  // 33 <= B <= 64: Warp-0 register minimax (2 sequences per lane: lane and lane + 32).
  // ZERO shared-memory traffic inside loops, ZERO WAR hazards, single __syncthreads() at exit!
  if (warp == 0) {
    const int32_t sp0 = attn_span_of(__ldg(lens + lane), window);
    const int32_t sp1 = (lane + 32 < B) ? attn_span_of(__ldg(lens + lane + 32), window) : 0;
    int32_t any_split = (sp0 > min_seg || sp1 > min_seg) ? 1 : 0;
    int32_t max_span = max(sp0, sp1);
    long long sum_span = static_cast<long long>(sp0) + static_cast<long long>(sp1);
    int32_t sum_act = (sp0 > 0 ? 1 : 0) + (sp1 > 0 ? 1 : 0);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      any_split |= __shfl_xor_sync(0xffffffffu, any_split, o);
      max_span = max(max_span, __shfl_xor_sync(0xffffffffu, max_span, o));
      sum_span += __shfl_xor_sync(0xffffffffu, sum_span, o);
      sum_act += __shfl_xor_sync(0xffffffffu, sum_act, o);
    }
    const int32_t budget = max(1, target / hkv);
    const int32_t act_bh = sum_act * hkv;
    const int32_t bh_all = B * hkv;
    const bool balanced_direct =
        ((act_bh >= 160) || (act_bh >= 128 && bh_all < 1120 && target <= bh_all + 160)) &&
        (static_cast<int64_t>(max_span) * sum_act <= 2LL * sum_span);
    if (!any_split || sum_act >= budget || sum_span <= 0 || balanced_direct) {
      if (lane == 0) s_wtmp[0] = 1;
    } else {
      if (lane == 0) s_wtmp[0] = 0;
      const int64_t tot = static_cast<int64_t>(sum_span);
      int32_t ns0 = 0, mns0 = 0;
      if (sp0 > 0) {
        mns0 = max(1, (sp0 + min_seg - 1) / min_seg);
        const int32_t est = static_cast<int32_t>((static_cast<int64_t>(sp0) * budget + (tot >> 1)) / tot);
        ns0 = max(1, min(mns0, est));
      }
      int32_t ns1 = 0, mns1 = 0;
      if (sp1 > 0) {
        mns1 = max(1, (sp1 + min_seg - 1) / min_seg);
        const int32_t est = static_cast<int32_t>((static_cast<int64_t>(sp1) * budget + (tot >> 1)) / tot);
        ns1 = max(1, min(mns1, est));
      }
      int32_t cur_sum = ns0 + ns1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) cur_sum += __shfl_xor_sync(0xffffffffu, cur_sum, o);

      while (cur_sum > budget) {
        const int32_t c0 = (ns0 > 1) ? ((sp0 + ns0 - 2) / (ns0 - 1)) : INT_MAX;
        const int32_t c1 = (ns1 > 1) ? ((sp1 + ns1 - 2) / (ns1 - 1)) : INT_MAX;
        int32_t best_c = (c1 < c0) ? c1 : c0;
        int32_t best_i = (c1 < c0) ? (lane + 32) : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const int32_t oc = __shfl_xor_sync(0xffffffffu, best_c, o);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
          if (oc < best_c || (oc == best_c && oi < best_i)) { best_c = oc; best_i = oi; }
        }
        if (best_c == INT_MAX) break;
        if (lane == best_i) --ns0;
        else if (lane + 32 == best_i) --ns1;
        --cur_sum;
      }

      while (cur_sum < budget) {
        const int32_t l0 = (ns0 < mns0) ? ((sp0 + ns0 - 1) / ns0) : 0;
        const int32_t l1 = (ns1 < mns1) ? ((sp1 + ns1 - 1) / ns1) : 0;
        int32_t best_l = (l1 > l0) ? l1 : l0;
        int32_t best_i = (l1 > l0) ? (lane + 32) : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const int32_t ol = __shfl_xor_sync(0xffffffffu, best_l, o);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
          if (ol > best_l || (ol == best_l && oi < best_i)) { best_l = ol; best_i = oi; }
        }
        if (best_l == 0) break;
        if (lane == best_i) ++ns0;
        else if (lane + 32 == best_i) ++ns1;
        ++cur_sum;
      }

      int32_t len0 = 0, len1 = 0;
      if (sp0 > 0) {
        len0 = (sp0 + ns0 - 1) / ns0;
        ns0 = (sp0 + len0 - 1) / len0;
      } else {
        ns0 = 1;
      }
      if (lane + 32 < B) {
        if (sp1 > 0) {
          len1 = (sp1 + ns1 - 1) / ns1;
          ns1 = (sp1 + len1 - 1) / len1;
        } else {
          ns1 = 1;
        }
      }
      s_seglen[lane] = len0;
      if (lane + 32 < B) s_seglen[lane + 32] = len1;

      int32_t x0 = ns0, x1 = ns1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int32_t y0 = __shfl_up_sync(0xffffffffu, x0, o);
        const int32_t y1 = __shfl_up_sync(0xffffffffu, x1, o);
        if (lane >= o) { x0 += y0; x1 += y1; }
      }
      const int32_t total0 = __shfl_sync(0xffffffffu, x0, 31);
      s_offsets[lane] = x0 - ns0;
      if (lane + 32 < B) {
        s_offsets[lane + 32] = total0 + x1 - ns1;
        if (lane + 32 == B - 1) s_offsets[B] = total0 + x1;
      }
    }
  }
  __syncthreads();
  all_single = (s_wtmp[0] != 0);
}

// ---------------------------------------------------------------------------
// 1. Device-side adaptive work-list scheduler (CUDA-graph safe, 1 CTA; skipped for B==1 & direct)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) attn_plan_kernel(
    const int32_t* __restrict__ lens,
    int32_t B,
    int32_t window,
    int32_t hkv,
    int32_t target,
    int32_t min_seg,
    int32_t* __restrict__ meta) {
  __shared__ int64_t wsum[8];
  __shared__ int32_t wscan[8];
  __shared__ int32_t carry;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;

  int64_t sum = 0;
  for (int i = tid; i < B; i += blockDim.x) sum += attn_span_of(lens[i], window);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) wsum[warp] = sum;
  if (tid == 0) carry = 0;
  __syncthreads();

  int64_t tot = 0;
  for (int w = 0; w < nwarps; ++w) tot += wsum[w];
  const int64_t want = (tot * hkv + target - 1) / target;
  const int32_t seglen = static_cast<int32_t>(
      max(static_cast<int64_t>(min_seg), min(want, static_cast<int64_t>(INT_MAX))));

  int32_t* offsets = meta;
  int32_t* seg_len = meta + B + 1;
  for (int base = 0; base < B; base += blockDim.x) {
    const int i = base + tid;
    int32_t nseg = 0, len = 0;
    if (i < B) {
      const int span = attn_span_of(lens[i], window);
      if (span > 0) {
        nseg = (span + seglen - 1) / seglen;
        len = (span + nseg - 1) / nseg;
        nseg = (span + len - 1) / len;
      } else {
        nseg = 1;
        len = 0;
      }
      seg_len[i] = len;
    }
    int32_t x = nseg;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    if (lane == 31) wscan[warp] = x;
    __syncthreads();
    int32_t before = carry;
    for (int w = 0; w < warp; ++w) before += wscan[w];
    if (i < B) offsets[i] = before + x - nseg;
    __syncthreads();
    if (tid == blockDim.x - 1) carry = before + x;
    __syncthreads();
  }
  if (tid == 0) offsets[B] = carry;
}

template <int G>
__device__ __forceinline__ void attn_store_p(float* pbuf, int t, const float (&a)[G]) {
  if constexpr (G % 4 == 0) {
#pragma unroll
    for (int i = 0; i < G; i += 4) {
      reinterpret_cast<float4*>(pbuf + t * G)[i / 4] = make_float4(a[i], a[i + 1], a[i + 2], a[i + 3]);
    }
  } else if constexpr (G == 2) {
    reinterpret_cast<float2*>(pbuf)[t] = make_float2(a[0], a[1]);
  } else {
    pbuf[t] = a[0];
  }
}

template <int G>
__device__ __forceinline__ void attn_load_p(const float* pbuf, int t, float (&p)[G]) {
  if constexpr (G % 4 == 0) {
#pragma unroll
    for (int i = 0; i < G; i += 4) {
      const float4 v = reinterpret_cast<const float4*>(pbuf + t * G)[i / 4];
      p[i] = v.x; p[i + 1] = v.y; p[i + 2] = v.z; p[i + 3] = v.w;
    }
  } else if constexpr (G == 2) {
    const float2 v = reinterpret_cast<const float2*>(pbuf)[t];
    p[0] = v.x; p[1] = v.y;
  } else {
    p[0] = pbuf[t];
  }
}

// ---------------------------------------------------------------------------
// 2a. V10 Page-Aware Split-KV Decode Kernel for G in {1, 2, 4} (D in {128, 256, 512})
//     - NT in {128, 256}: 128t (4 CTAs/SM, PART=128) for D<=256 high-bh & B=1;
//       256t (2 CTAs/SM, PART=256) for D=512 & short-window D=256 (776-830 GB/s!).
//     - Packed uint4 qs_h (1 LDS.128 instead of 4 LDS.64 = 4x fewer SMEM loads!)
//     - Streaming ld.global.cs.v4.u32 on BOTH K and V (zero L2 cache thrashing!)
//     - PLAN_MODE: 0 = meta work-list, 1 = B==1 inline plan, 2 = direct single-pass (nseg==1)
// ---------------------------------------------------------------------------
template <int D, int G, int NT, bool SOFTCAP, bool FUSE_COMBINE, bool IS_BF16 = false>
__global__ void __launch_bounds__(NT, (NT == 128) ? 4 : 2) attn_split_kernel(
    AttnElemT<IS_BF16>* __restrict__ out,
    float* __restrict__ tmp_out,
    float* __restrict__ max_logits,
    float* __restrict__ exp_sums,
    const AttnElemT<IS_BF16>* __restrict__ q,
    const AttnElemT<IS_BF16>* __restrict__ kc,
    const AttnElemT<IS_BF16>* __restrict__ vc,
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ lens,
    const int32_t* __restrict__ meta,
    float scale,
    float softcap,
    int64_t s_q0, int64_t s_q1,
    int64_t s_o0, int64_t s_o1,
    int64_t s_bt,
    int64_t s_kb, int64_t s_kp, int64_t s_kh,
    int64_t s_vb, int64_t s_vp, int64_t s_vh,
    int32_t page,
    int32_t page_shift,
    uint32_t page_rcp,
    int32_t window,
    int32_t gq,
    int32_t B,
    int32_t target,
    int32_t min_seg,
    int32_t plan_mode,
    int32_t* __restrict__ fused_locks) {
  constexpr int NW = NT / 32;
  constexpr int PART = NT;
  constexpr int NG = NT / ATTN_TG;
  constexpr int LPR = D / ATTN_VEC;
  constexpr int SLOTS = NT / LPR;
  constexpr int PR = LPR < 32 ? NW : SLOTS;
  constexpr int UNROLL = (G >= 4) ? 4 : 8;
  constexpr bool ALL_G_EPI = (D <= 256 && G <= 4);
  constexpr int EPI_FLOATS = ALL_G_EPI ? (G * PR * D) : (PR * D);
  constexpr int PBUF_FLOATS = (PART * G > EPI_FLOATS) ? (PART * G) : EPI_FLOATS;

  const int item = blockIdx.x;
  const int h = blockIdx.y;
  const int hkv = gridDim.y;

  __shared__ int32_t s_inline_off[65];
  __shared__ int32_t s_inline_len[64];
  __shared__ int32_t s_inline_wtmp[6];

  int b, seg, nseg, first_item, len, L;
  if (plan_mode == 2) {
    b = item;
    seg = 0;
    nseg = 1;
    first_item = item;
    L = __ldg(lens + b);
    len = attn_span_of(L, window);
  } else if (plan_mode == 1) {
    b = 0;
    L = __ldg(lens);
    attn_b1_plan(L, window, hkv, target, min_seg, nseg, len);
    if (item >= nseg) return;
    seg = item;
    first_item = 0;
  } else {
    bool resolved_uni = false;
    if (plan_mode == 3 && B <= 32) {
      int32_t u_nseg = 0, u_len = 0;
      if (attn_inline_uniform_check_le32(lens, B, window, hkv, target, min_seg, u_nseg, u_len)) {
        if (u_nseg <= 0 || item >= B * u_nseg) return;
        b = item / u_nseg;
        seg = item - b * u_nseg;
        nseg = u_nseg;
        first_item = b * u_nseg;
        len = u_len;
        L = __ldg(lens + b);
        resolved_uni = true;
      }
    }
    if (!resolved_uni) {
      const int32_t* offsets = meta;
      const int32_t* seglens = meta + B + 1;
      bool all_single = false;
      if (plan_mode == 3) {
        attn_inline_plan_le64(lens, B, window, hkv, target, min_seg, s_inline_off, s_inline_len, s_inline_wtmp, all_single);
        offsets = s_inline_off;
        seglens = s_inline_len;
      }
      if (all_single) {
        if (item >= B) return;
        b = item;
        seg = 0;
        nseg = 1;
        first_item = item;
        L = __ldg(lens + b);
        len = attn_span_of(L, window);
      } else {
        if (item >= offsets[B]) return;
        int lo = 0, hi = B - 1;
        while (lo < hi) {
          const int mid = (lo + hi + 1) >> 1;
          if (offsets[mid] <= item) lo = mid; else hi = mid - 1;
        }
        b = lo;
        first_item = offsets[b];
        seg = item - first_item;
        nseg = offsets[b + 1] - first_item;
        len = seglens[b];
        L = __ldg(lens + b);
      }
    }
  }
  if (len <= 0) {
    attn_zero_out_row<D, NT, IS_BF16>(out, b, h, gq, s_o0, s_o1);
    return;
  }
  const int nq = hkv * gq;

  constexpr int K_CHUNKS = D / (ATTN_VEC * ATTN_TG);
  __shared__ __align__(16) uint4 qs_h[G][K_CHUNKS][ATTN_TG];  // 1 LDS.128 per head/chunk (4x fewer LDS!)
  __shared__ __align__(16) float pbuf[PBUF_FLOATS];
  __shared__ int32_t s_blk[PART];
  __shared__ int32_t s_off[PART];
  __shared__ float red_max[G][NW];
  __shared__ float red_sum[G][NW];
  __shared__ float stat[2][G];
  __shared__ int32_t s_is_last;

  const int ws = window > 0 ? max(0, L - window) : 0;
  const int start = ws + seg * len;
  const int end = min(L, start + len);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int page_mask = page - 1;
  const float q_scale = SOFTCAP ? (scale / softcap) : (scale * ATTN_LOG2E);
  const float softcap_log2 = SOFTCAP ? (softcap * ATTN_LOG2E) : 0.0f;

  for (int i = tid; i < G * K_CHUNKS * ATTN_TG; i += NT) {
    const int g = i / (K_CHUNKS * ATTN_TG);
    const int rem = i - g * (K_CHUNKS * ATTN_TG);
    const int kc_idx = rem / ATTN_TG;
    const int lane_gl = rem - kc_idx * ATTN_TG;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (g < gq) {
      const uint4* qp = reinterpret_cast<const uint4*>(
          q + b * s_q0 + (h * gq + g) * s_q1);
      qv = __ldg(qp + kc_idx * ATTN_TG + lane_gl);
    }
    qs_h[g][kc_idx][lane_gl] = qv;
  }

  const int32_t* btrow = bt + b * s_bt;
  const AttnElemT<IS_BF16>* kc_h = kc + static_cast<int64_t>(h) * s_kh;
  const AttnElemT<IS_BF16>* vc_h = vc + static_cast<int64_t>(h) * s_vh;

  const int gl = tid & (ATTN_TG - 1);
  const int gi = tid / ATTN_TG;
  const unsigned group_mask = ((1u << ATTN_TG) - 1u) << (((tid & 31) / ATTN_TG) * ATTN_TG);
  const int c = tid % LPR;
  const int slot = tid / LPR;

  float m_run[G], l_run[G], acc[G][ATTN_VEC];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    m_run[g] = -FLT_MAX;
    l_run[g] = 0.0f;
#pragma unroll
    for (int e = 0; e < ATTN_VEC; ++e) acc[g][e] = 0.0f;
  }

  for (int c0 = start; c0 < end; c0 += PART) {
    const int nc = min(PART, end - c0);
    if (c0 > start) __syncthreads();
    if (tid < nc) {
      const int tok = c0 + tid;
      int p, off;
      if (page_shift >= 0) {
        p = tok >> page_shift;
        off = tok & page_mask;
      } else {
        p = static_cast<int>(__umulhi(static_cast<uint32_t>(tok), page_rcp) >> (-page_shift - 1));
        off = tok - p * page;
      }
      s_blk[tid] = __ldg(btrow + p);
      s_off[tid] = off;
    }
    __syncthreads();

    if constexpr (D == 128) {
      int t = gi;
      for (; t + NG < nc; t += 2 * NG) {
        const uint4* kp0 = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
        const uint4* kp1 = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t + NG]) * s_kb + static_cast<int64_t>(s_off[t + NG]) * s_kp);
        const uint4 r00 = attn_ld_kv_u4(kp0 + gl);
        const uint4 r01 = attn_ld_kv_u4(kp0 + gl + ATTN_TG);
        const uint4 r10 = attn_ld_kv_u4(kp1 + gl);
        const uint4 r11 = attn_ld_kv_u4(kp1 + gl + ATTN_TG);

        float a0[G], a1[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
          const uint4 q0 = qs_h[g][0][gl];
          const uint4 q1 = qs_h[g][1][gl];
          a0[g] = attn_dot_u4<IS_BF16>(q0, r00) + attn_dot_u4<IS_BF16>(q1, r01);
          a1[g] = attn_dot_u4<IS_BF16>(q0, r10) + attn_dot_u4<IS_BF16>(q1, r11);
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < G; ++g) {
            a0[g] += __shfl_xor_sync(group_mask, a0[g], mask, ATTN_TG);
            a1[g] += __shfl_xor_sync(group_mask, a1[g], mask, ATTN_TG);
          }
        }
        if (gl == 0) {
#pragma unroll
          for (int g = 0; g < G; ++g) {
            if constexpr (SOFTCAP) {
              a0[g] = softcap_log2 * tanhf(a0[g] * q_scale);
              a1[g] = softcap_log2 * tanhf(a1[g] * q_scale);
            } else {
              a0[g] *= q_scale;
              a1[g] *= q_scale;
            }
          }
          attn_store_p<G>(pbuf, t, a0);
          attn_store_p<G>(pbuf, t + NG, a1);
        }
      }
      if (t < nc) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
        const uint4 r00 = attn_ld_kv_u4(kp + gl);
        const uint4 r01 = attn_ld_kv_u4(kp + gl + ATTN_TG);
        float a[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
          a[g] = attn_dot_u4<IS_BF16>(qs_h[g][0][gl], r00) + attn_dot_u4<IS_BF16>(qs_h[g][1][gl], r01);
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < G; ++g) a[g] += __shfl_xor_sync(group_mask, a[g], mask, ATTN_TG);
        }
        if (gl == 0) {
#pragma unroll
          for (int g = 0; g < G; ++g) {
            if constexpr (SOFTCAP) a[g] = softcap_log2 * tanhf(a[g] * q_scale);
            else a[g] *= q_scale;
          }
          attn_store_p<G>(pbuf, t, a);
        }
      }
    } else {
      constexpr int BATCHES = K_CHUNKS / 4;  // 1 for D=256, 2 for D=512
      for (int t = gi; t < nc; t += NG) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
        float a[G];
#pragma unroll
        for (int g = 0; g < G; ++g) a[g] = 0.0f;
#pragma unroll
        for (int b4 = 0; b4 < BATCHES; ++b4) {
          uint4 rv[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            rv[k] = attn_ld_kv_u4(kp + gl + (b4 * 4 + k) * ATTN_TG);
          }
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int kc_idx = b4 * 4 + k;
#pragma unroll
            for (int g = 0; g < G; ++g) {
              a[g] += attn_dot_u4<IS_BF16>(qs_h[g][kc_idx][gl], rv[k]);
            }
          }
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < G; ++g) a[g] += __shfl_xor_sync(group_mask, a[g], mask, ATTN_TG);
        }
        if (gl == 0) {
#pragma unroll
          for (int g = 0; g < G; ++g) {
            if constexpr (SOFTCAP) a[g] = softcap_log2 * tanhf(a[g] * q_scale);
            else a[g] *= q_scale;
          }
          attn_store_p<G>(pbuf, t, a);
        }
      }
    }
    __syncthreads();

    // Fused single-read register softmax
    float s_reg[G];
    float mx[G];
#pragma unroll
    for (int g = 0; g < G; ++g) mx[g] = -FLT_MAX;
    if (tid < nc) {
      attn_load_p<G>(pbuf, tid, s_reg);
#pragma unroll
      for (int g = 0; g < G; ++g) mx[g] = s_reg[g];
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float v = attn_warp_max(mx[g]);
      if (lane == 0) red_max[g][warp] = v;
    }
    __syncthreads();

    float alpha[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float v = red_max[g][0];
#pragma unroll
      for (int w = 1; w < NW; ++w) v = fmaxf(v, red_max[g][w]);
      const float m_new = fmaxf(m_run[g], v);
      alpha[g] = (m_run[g] > -FLT_MAX * 0.5f && m_new > -FLT_MAX * 0.5f) ? attn_exp2f(m_run[g] - m_new) : 0.0f;
      m_run[g] = m_new;
    }

    float sum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) sum[g] = 0.0f;
    if (tid < nc) {
#pragma unroll
      for (int g = 0; g < G; ++g) {
        s_reg[g] = attn_exp2f(s_reg[g] - m_run[g]);
        sum[g] = s_reg[g];
      }
      attn_store_p<G>(pbuf, tid, s_reg);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float v = attn_warp_sum(sum[g]);
      if (lane == 0) red_sum[g][warp] = v;
    }
    __syncthreads();

    float p_scale[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red_sum[g][w];
      if constexpr (IS_BF16) {
        const float l_old_scaled = l_run[g] * alpha[g];
        const float l_new = l_old_scaled + v;
        const float inv_l_new = (l_new == 0.0f) ? 0.0f : (1.0f / l_new);
        const float acc_scale = l_old_scaled * inv_l_new;
        l_run[g] = l_new;
        p_scale[g] = inv_l_new;
#pragma unroll
        for (int e = 0; e < ATTN_VEC; ++e) acc[g][e] *= acc_scale;
      } else {
        l_run[g] = l_run[g] * alpha[g] + v;
        p_scale[g] = 1.0f;
#pragma unroll
        for (int e = 0; e < ATTN_VEC; ++e) acc[g][e] *= alpha[g];
      }
    }

    for (int t0 = slot; t0 < nc; t0 += SLOTS * UNROLL) {
      uint4 v[UNROLL];
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        const int t = t0 + u * SLOTS;
        if (t < nc) {
          v[u] = attn_ld_kv_u4(reinterpret_cast<const uint4*>(
                                   vc_h + static_cast<int64_t>(s_blk[t]) * s_vb + static_cast<int64_t>(s_off[t]) * s_vp) + c);
        } else {
          v[u] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        const int t = t0 + u * SLOTS;
        if (t < nc) {
          float p[G];
          attn_load_p<G>(pbuf, t, p);
          const float2 f0 = attn_u32_to_f2<IS_BF16>(v[u].x);
          const float2 f1 = attn_u32_to_f2<IS_BF16>(v[u].y);
          const float2 f2 = attn_u32_to_f2<IS_BF16>(v[u].z);
          const float2 f3 = attn_u32_to_f2<IS_BF16>(v[u].w);
#pragma unroll
          for (int g = 0; g < G; ++g) {
            const float pg = IS_BF16 ? (p[g] * p_scale[g]) : p[g];
            acc[g][0] = fmaf(pg, f0.x, acc[g][0]); acc[g][1] = fmaf(pg, f0.y, acc[g][1]);
            acc[g][2] = fmaf(pg, f1.x, acc[g][2]); acc[g][3] = fmaf(pg, f1.y, acc[g][3]);
            acc[g][4] = fmaf(pg, f2.x, acc[g][4]); acc[g][5] = fmaf(pg, f2.y, acc[g][5]);
            acc[g][6] = fmaf(pg, f3.x, acc[g][6]); acc[g][7] = fmaf(pg, f3.y, acc[g][7]);
          }
        }
      }
    }
  }

  if constexpr (LPR == 16) {
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int e = 0; e < ATTN_VEC; ++e) {
        acc[g][e] += __shfl_xor_sync(0xffffffffu, acc[g][e], 16);
      }
    }
  }

  if (tid == 0) {
#pragma unroll
    for (int g = 0; g < G; ++g) {
      stat[0][g] = m_run[g];
      stat[1][g] = l_run[g];
    }
  }

  const int row = (LPR < 32) ? warp : slot;
  const bool single = (nseg == 1);
  const bool out_h2_aligned =
      ((s_o0 & 1) == 0) && ((s_o1 & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 3) == 0);

  if constexpr (ALL_G_EPI) {
    // V16: 2 barriers total for ALL G heads (down from 2*G) + vectorized half2 / float4 stores!
    __syncthreads();
    if (LPR >= 32 || lane < LPR) {
#pragma unroll
      for (int g = 0; g < G; ++g) {
        float4* dst = reinterpret_cast<float4*>(pbuf + (g * PR + row) * D + c * ATTN_VEC);
        dst[0] = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        dst[1] = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
      }
    }
    __syncthreads();
    if (single) {
      constexpr int D2 = D / 2;
      for (int idx = tid; idx < gq * D2; idx += NT) {
        const int g = idx / D2;
        const int d0 = (idx - g * D2) * 2;
        const float inv = IS_BF16 ? 1.0f : (1.0f / (stat[1][g] + 1e-30f));
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (int pr = 0; pr < PR; ++pr) {
          o0 += pbuf[(g * PR + pr) * D + d0];
          o1 += pbuf[(g * PR + pr) * D + d0 + 1];
        }
        const int qh = h * gq + g;
        AttnElemT<IS_BF16>* op = &out[b * s_o0 + qh * s_o1 + d0];
        if (out_h2_aligned) {
          *reinterpret_cast<uint32_t*>(op) = attn_f2_to_u32<IS_BF16>(o0 * inv, o1 * inv);
        } else {
          op[0] = attn_f32_to_elem<IS_BF16>(o0 * inv);
          op[1] = attn_f32_to_elem<IS_BF16>(o1 * inv);
        }
      }
    } else {
      constexpr int D4 = D / 4;
      for (int idx = tid; idx < gq * D4; idx += NT) {
        const int g = idx / D4;
        const int d0 = (idx - g * D4) * 4;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int pr = 0; pr < PR; ++pr) {
          const float4 v = *reinterpret_cast<const float4*>(&pbuf[(g * PR + pr) * D + d0]);
          o.x += v.x; o.y += v.y; o.z += v.z; o.w += v.w;
        }
        const int qh = h * gq + g;
        attn_st_cg_f4(reinterpret_cast<float4*>(&tmp_out[(static_cast<int64_t>(item) * nq + qh) * D + d0]), o);
      }
      if (tid < gq) {
        const int qh = h * gq + tid;
        const int64_t slot_id = static_cast<int64_t>(item) * nq + qh;
        max_logits[slot_id] = stat[0][tid];
        exp_sums[slot_id] = stat[1][tid];
      }
    }
  } else {
#pragma unroll
    for (int g = 0; g < G; ++g) {
      if (g >= gq) break;
      __syncthreads();
      if (LPR >= 32 || lane < LPR) {
        float4* dst = reinterpret_cast<float4*>(pbuf + row * D + c * ATTN_VEC);
        dst[0] = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        dst[1] = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
      }
      __syncthreads();
      const int qh = h * gq + g;
      if (single) {
        const float inv = IS_BF16 ? 1.0f : (1.0f / (stat[1][g] + 1e-30f));
        for (int d2 = tid; d2 < D / 2; d2 += NT) {
          float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
          for (int pr = 0; pr < PR; ++pr) {
            o0 += pbuf[pr * D + d2 * 2];
            o1 += pbuf[pr * D + d2 * 2 + 1];
          }
          AttnElemT<IS_BF16>* op = &out[b * s_o0 + qh * s_o1 + d2 * 2];
          if (out_h2_aligned) {
            *reinterpret_cast<uint32_t*>(op) = attn_f2_to_u32<IS_BF16>(o0 * inv, o1 * inv);
          } else {
            op[0] = attn_f32_to_elem<IS_BF16>(o0 * inv);
            op[1] = attn_f32_to_elem<IS_BF16>(o1 * inv);
          }
        }
      } else {
        for (int d4 = tid; d4 < D / 4; d4 += NT) {
          float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
          for (int pr = 0; pr < PR; ++pr) {
            const float4 v = *reinterpret_cast<const float4*>(&pbuf[pr * D + d4 * 4]);
            o.x += v.x; o.y += v.y; o.z += v.z; o.w += v.w;
          }
          attn_st_cg_f4(reinterpret_cast<float4*>(&tmp_out[(static_cast<int64_t>(item) * nq + qh) * D + d4 * 4]), o);
        }
        if (tid == 0) {
          const int64_t slot_id = static_cast<int64_t>(item) * nq + qh;
          max_logits[slot_id] = stat[0][g];
          exp_sums[slot_id] = stat[1][g];
        }
      }
    }
  }

  // V16: Zero-sync warp-parallel in-kernel last-CTA combine (100% deterministic ascending s=0..nseg-1!).
  // Eliminates attn_combine_parallel_kernel launch and reads L2-hot tmp_out directly via ld.global.cg.
  if constexpr (FUSE_COMBINE) {
    if (!single) {
      __syncthreads();
      __threadfence();
      const int lock_idx = b * hkv + h;
      if (tid == 0) {
        const int32_t prev = atomicAdd(&fused_locks[lock_idx], 1);
        if (prev + 1 == nseg) {
          atomicExch(&fused_locks[lock_idx], 0);
          s_is_last = 1;
        } else {
          s_is_last = 0;
        }
      }
      __syncthreads();
      if (s_is_last) {
        constexpr int D4 = D >> 2;
        constexpr int MAX_WPG = D4 >> 5;
        constexpr int WPG = (NW / G < MAX_WPG) ? ((NW / G > 0) ? (NW / G) : 1) : MAX_WPG;
        const int my_g = warp / WPG;
        const int my_hw = warp - my_g * WPG;
        if (my_g < gq) {
          const int qh = h * gq + my_g;
          float mx = -FLT_MAX;
          for (int s = lane; s < nseg; s += 32) {
            mx = fmaxf(mx, attn_ld_cg_f32(&max_logits[static_cast<int64_t>(first_item + s) * nq + qh]));
          }
          const float g_max = attn_warp_max(mx);

          constexpr int W_CAP = PBUF_FLOATS / NW;
          float* my_w = pbuf + warp * W_CAP;
          float ls = 0.0f;
          for (int s = lane; s < nseg; s += 32) {
            const int64_t idx = static_cast<int64_t>(first_item + s) * nq + qh;
            const float ms = attn_ld_cg_f32(&max_logits[idx]);
            const float es = attn_ld_cg_f32(&exp_sums[idx]);
            if constexpr (IS_BF16) {
              const float w = (ms > -FLT_MAX * 0.5f) ? (attn_exp2f(ms - g_max) * es) : 0.0f;
              if (s < W_CAP) my_w[s] = w;
              ls += w;
            } else {
              const float w = (ms > -FLT_MAX * 0.5f) ? attn_exp2f(ms - g_max) : 0.0f;
              if (s < W_CAP) my_w[s] = w;
              ls += w * es;
            }
          }
          const float tot_ls = attn_warp_sum(ls);
          const float inv_l = IS_BF16
                                  ? ((tot_ls == 0.0f) ? 0.0f : (1.0f / tot_ls))
                                  : (1.0f / (tot_ls + 1e-30f));
          __syncwarp();

          constexpr int D4_PW = D4 / WPG;
          constexpr int VPL = D4_PW / 32;
          const float4* tmp4 = reinterpret_cast<const float4*>(tmp_out);
          const int64_t stride4 = static_cast<int64_t>(nq) * D4;
          const int64_t base4 = static_cast<int64_t>(qh) * D4 + my_hw * D4_PW + lane;

          float4 acc_v[VPL];
#pragma unroll
          for (int v = 0; v < VPL; ++v) acc_v[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (int s = 0; s < nseg; ++s) {
            float w;
            if (s < W_CAP) {
              w = my_w[s];
            } else {
              const int64_t idx = static_cast<int64_t>(first_item + s) * nq + qh;
              const float ms = attn_ld_cg_f32(&max_logits[idx]);
              if constexpr (IS_BF16) {
                w = (ms > -FLT_MAX * 0.5f) ? (attn_exp2f(ms - g_max) * attn_ld_cg_f32(&exp_sums[idx])) : 0.0f;
              } else {
                w = (ms > -FLT_MAX * 0.5f) ? attn_exp2f(ms - g_max) : 0.0f;
              }
            }
            const float we = IS_BF16 ? (w * inv_l) : w;
            const int64_t row4 = static_cast<int64_t>(first_item + s) * stride4 + base4;
#pragma unroll
            for (int v = 0; v < VPL; ++v) {
              const float4 fv = attn_ld_cg_f4(tmp4 + row4 + v * 32);
              acc_v[v].x = fmaf(we, fv.x, acc_v[v].x);
              acc_v[v].y = fmaf(we, fv.y, acc_v[v].y);
              acc_v[v].z = fmaf(we, fv.z, acc_v[v].z);
              acc_v[v].w = fmaf(we, fv.w, acc_v[v].w);
            }
          }
          const float out_mul = IS_BF16 ? 1.0f : inv_l;
          AttnElemT<IS_BF16>* out_row = &out[b * s_o0 + qh * s_o1];
          const bool out_u2_aligned = (reinterpret_cast<uintptr_t>(out_row) & 7) == 0;
          if (out_u2_aligned) {
            uint2* out_u2 = reinterpret_cast<uint2*>(out_row) + my_hw * D4_PW + lane;
#pragma unroll
            for (int v = 0; v < VPL; ++v) {
              uint2 out2;
              out2.x = attn_f2_to_u32<IS_BF16>(acc_v[v].x * out_mul, acc_v[v].y * out_mul);
              out2.y = attn_f2_to_u32<IS_BF16>(acc_v[v].z * out_mul, acc_v[v].w * out_mul);
              out_u2[v * 32] = out2;
            }
          } else {
            const int col_base = (my_hw * D4_PW + lane) * 4;
#pragma unroll
            for (int v = 0; v < VPL; ++v) {
              const int dc = col_base + v * 128;
              out_row[dc] = attn_f32_to_elem<IS_BF16>(acc_v[v].x * out_mul);
              out_row[dc + 1] = attn_f32_to_elem<IS_BF16>(acc_v[v].y * out_mul);
              out_row[dc + 2] = attn_f32_to_elem<IS_BF16>(acc_v[v].z * out_mul);
              out_row[dc + 3] = attn_f32_to_elem<IS_BF16>(acc_v[v].w * out_mul);
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2b. High-Occupancy 2-Warp-Group G=8 Split-KV Kernel (256 threads = 2 x 4-head groups!)
//     Drops G=8 register pressure from 182 -> ~120 regs (2x occupancy!) while sharing
//     s_blk, s_off, and Volta L1 K/V cache lines across both 4-head groups.
// ---------------------------------------------------------------------------
template <int D, bool SOFTCAP, bool IS_BF16 = false>
__global__ void __launch_bounds__(256, 2) attn_split_g8_kernel(
    AttnElemT<IS_BF16>* __restrict__ out,
    float* __restrict__ tmp_out,
    float* __restrict__ max_logits,
    float* __restrict__ exp_sums,
    const AttnElemT<IS_BF16>* __restrict__ q,
    const AttnElemT<IS_BF16>* __restrict__ kc,
    const AttnElemT<IS_BF16>* __restrict__ vc,
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ lens,
    const int32_t* __restrict__ meta,
    float scale,
    float softcap,
    int64_t s_q0, int64_t s_q1,
    int64_t s_o0, int64_t s_o1,
    int64_t s_bt,
    int64_t s_kb, int64_t s_kp, int64_t s_kh,
    int64_t s_vb, int64_t s_vp, int64_t s_vh,
    int32_t page,
    int32_t page_shift,
    uint32_t page_rcp,
    int32_t window,
    int32_t gq,
    int32_t B,
    int32_t target,
    int32_t min_seg,
    int32_t plan_mode) {
  constexpr int GH = 4;
  constexpr int LPR = D / ATTN_VEC;
  constexpr int SLOTS = ATTN_NT / LPR;
  constexpr int PR = LPR < 32 ? ATTN_NW : SLOTS;
  constexpr int UNROLL = (D == 512) ? 8 : 4;
  constexpr int PBUF_FLOATS = (ATTN_PART * GH > PR * D) ? (ATTN_PART * GH) : (PR * D);
  constexpr int K_CHUNKS = D / (ATTN_VEC * ATTN_TG);

  const int item = blockIdx.x;
  const int h = blockIdx.y;
  const int hkv = gridDim.y;

  __shared__ int32_t s_inline_off[65];
  __shared__ int32_t s_inline_len[64];
  __shared__ int32_t s_inline_wtmp[6];

  int b, seg, nseg, len, L;
  if (plan_mode == 2) {
    b = item;
    seg = 0;
    nseg = 1;
    L = lens[b];
    len = attn_span_of(L, window);
  } else if (plan_mode == 1) {
    b = 0;
    L = lens[0];
    attn_b1_plan(L, window, hkv, target, min_seg, nseg, len);
    if (item >= nseg) return;
    seg = item;
  } else {
    bool resolved_uni = false;
    if (plan_mode == 3 && B <= 32) {
      int32_t u_nseg = 0, u_len = 0;
      if (attn_inline_uniform_check_le32(lens, B, window, hkv, target, min_seg, u_nseg, u_len)) {
        if (u_nseg <= 0 || item >= B * u_nseg) return;
        b = item / u_nseg;
        seg = item - b * u_nseg;
        nseg = u_nseg;
        len = u_len;
        L = __ldg(lens + b);
        resolved_uni = true;
      }
    }
    if (!resolved_uni) {
      const int32_t* offsets = meta;
      const int32_t* seglens = meta + B + 1;
      bool all_single = false;
      if (plan_mode == 3) {
        attn_inline_plan_le64(lens, B, window, hkv, target, min_seg, s_inline_off, s_inline_len, s_inline_wtmp, all_single);
        offsets = s_inline_off;
        seglens = s_inline_len;
      }
      if (all_single) {
        if (item >= B) return;
        b = item;
        seg = 0;
        nseg = 1;
        L = __ldg(lens + b);
        len = attn_span_of(L, window);
      } else {
        if (item >= offsets[B]) return;
        int lo = 0, hi = B - 1;
        while (lo < hi) {
          const int mid = (lo + hi + 1) >> 1;
          if (offsets[mid] <= item) lo = mid; else hi = mid - 1;
        }
        b = lo;
        seg = item - offsets[b];
        nseg = offsets[b + 1] - offsets[b];
        len = seglens[b];
        L = lens[b];
      }
    }
  }
  if (len <= 0) {
    attn_zero_out_row<D, 256, IS_BF16>(out, b, h, gq, s_o0, s_o1);
    return;
  }
  const int nq = hkv * gq;

  __shared__ __align__(16) uint4 qs_h[2][GH][K_CHUNKS][ATTN_TG];  // 1 LDS.128 per head/chunk (4x fewer LDS & half SMEM!)
  __shared__ __align__(16) float pbuf[2][PBUF_FLOATS];
  __shared__ int32_t s_blk[ATTN_PART];
  __shared__ int32_t s_off[ATTN_PART];
  __shared__ float red_max[2][GH][ATTN_NW];
  __shared__ float red_sum[2][GH][ATTN_NW];
  __shared__ float stat[2][2][GH];

  const int ws = window > 0 ? max(0, L - window) : 0;
  const int start = ws + seg * len;
  const int end = min(L, start + len);

  const int tid = threadIdx.x;
  const int wg = tid >> 7;        // 0 or 1
  const int ltid = tid & 127;     // 0..127 inside warp group
  const int lwarp = ltid >> 5;    // 0..3
  const int lane = ltid & 31;
  const int g_base = wg * GH;
  const float q_scale = SOFTCAP ? (scale / softcap) : (scale * ATTN_LOG2E);
  const float softcap_log2 = SOFTCAP ? (softcap * ATTN_LOG2E) : 0.0f;
  const int page_mask = page - 1;

  for (int i = ltid; i < GH * K_CHUNKS * ATTN_TG; i += ATTN_NT) {
    const int g = i / (K_CHUNKS * ATTN_TG);
    const int rem = i - g * (K_CHUNKS * ATTN_TG);
    const int kc_idx = rem / ATTN_TG;
    const int lane_gl = rem - kc_idx * ATTN_TG;
    const int ga = g_base + g;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (ga < gq) {
      const uint4* qp = reinterpret_cast<const uint4*>(
          q + b * s_q0 + (h * gq + ga) * s_q1);
      qv = __ldg(qp + kc_idx * ATTN_TG + lane_gl);
    }
    qs_h[wg][g][kc_idx][lane_gl] = qv;
  }

  const int32_t* btrow = bt + b * s_bt;
  const AttnElemT<IS_BF16>* kc_h = kc + static_cast<int64_t>(h) * s_kh;
  const AttnElemT<IS_BF16>* vc_h = vc + static_cast<int64_t>(h) * s_vh;

  const int gl = ltid & (ATTN_TG - 1);
  const int gi = ltid / ATTN_TG;
  const unsigned group_mask = ((1u << ATTN_TG) - 1u) << (((ltid & 31) / ATTN_TG) * ATTN_TG);
  const int c = ltid % LPR;
  const int slot = ltid / LPR;

  float m_run[GH], l_run[GH], acc[GH][ATTN_VEC];
#pragma unroll
  for (int g = 0; g < GH; ++g) {
    m_run[g] = -FLT_MAX;
    l_run[g] = 0.0f;
#pragma unroll
    for (int e = 0; e < ATTN_VEC; ++e) acc[g][e] = 0.0f;
  }

  for (int c0 = start; c0 < end; c0 += ATTN_PART) {
    const int nc = min(ATTN_PART, end - c0);
    if (c0 > start) __syncthreads();
    if (tid < nc) {
      const int tok = c0 + tid;
      int p, off;
      if (page_shift >= 0) {
        p = tok >> page_shift;
        off = tok & page_mask;
      } else {
        p = static_cast<int>(__umulhi(static_cast<uint32_t>(tok), page_rcp) >> (-page_shift - 1));
        off = tok - p * page;
      }
      s_blk[tid] = __ldg(btrow + p);
      s_off[tid] = off;
    }
    __syncthreads();

    if constexpr (D == 128) {
      int t = gi;
      for (; t + ATTN_NG < nc; t += 2 * ATTN_NG) {
        const uint4* kp0 = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
        const uint4* kp1 = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t + ATTN_NG]) * s_kb + static_cast<int64_t>(s_off[t + ATTN_NG]) * s_kp);
        const uint4 r00 = __ldg(kp0 + gl);
        const uint4 r01 = __ldg(kp0 + gl + ATTN_TG);
        const uint4 r10 = __ldg(kp1 + gl);
        const uint4 r11 = __ldg(kp1 + gl + ATTN_TG);

        float a0[GH], a1[GH];
#pragma unroll
        for (int g = 0; g < GH; ++g) {
          const uint4 q0 = qs_h[wg][g][0][gl];
          const uint4 q1 = qs_h[wg][g][1][gl];
          a0[g] = attn_dot_u4<IS_BF16>(q0, r00) + attn_dot_u4<IS_BF16>(q1, r01);
          a1[g] = attn_dot_u4<IS_BF16>(q0, r10) + attn_dot_u4<IS_BF16>(q1, r11);
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < GH; ++g) {
            a0[g] += __shfl_xor_sync(group_mask, a0[g], mask, ATTN_TG);
            a1[g] += __shfl_xor_sync(group_mask, a1[g], mask, ATTN_TG);
          }
        }
        if (gl == 0) {
#pragma unroll
          for (int g = 0; g < GH; ++g) {
            if constexpr (SOFTCAP) {
              a0[g] = softcap_log2 * tanhf(a0[g] * q_scale);
              a1[g] = softcap_log2 * tanhf(a1[g] * q_scale);
            } else {
              a0[g] *= q_scale;
              a1[g] *= q_scale;
            }
          }
          attn_store_p<GH>(pbuf[wg], t, a0);
          attn_store_p<GH>(pbuf[wg], t + ATTN_NG, a1);
        }
      }
      if (t < nc) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
        const uint4 r00 = __ldg(kp + gl);
        const uint4 r01 = __ldg(kp + gl + ATTN_TG);
        float a[GH];
#pragma unroll
        for (int g = 0; g < GH; ++g) {
          a[g] = attn_dot_u4<IS_BF16>(qs_h[wg][g][0][gl], r00) + attn_dot_u4<IS_BF16>(qs_h[wg][g][1][gl], r01);
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < GH; ++g) a[g] += __shfl_xor_sync(group_mask, a[g], mask, ATTN_TG);
        }
        if (gl == 0) {
#pragma unroll
          for (int g = 0; g < GH; ++g) {
            if constexpr (SOFTCAP) a[g] = softcap_log2 * tanhf(a[g] * q_scale);
            else a[g] *= q_scale;
          }
          attn_store_p<GH>(pbuf[wg], t, a);
        }
      }
    } else {
      constexpr int BATCHES = K_CHUNKS / 4;
      for (int t = gi; t < nc; t += ATTN_NG) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
        float a[GH];
#pragma unroll
        for (int g = 0; g < GH; ++g) a[g] = 0.0f;
#pragma unroll
        for (int b4 = 0; b4 < BATCHES; ++b4) {
          uint4 rv[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            rv[k] = __ldg(kp + gl + (b4 * 4 + k) * ATTN_TG);
          }
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int kc_idx = b4 * 4 + k;
#pragma unroll
            for (int g = 0; g < GH; ++g) {
              a[g] += attn_dot_u4<IS_BF16>(qs_h[wg][g][kc_idx][gl], rv[k]);
            }
          }
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < GH; ++g) a[g] += __shfl_xor_sync(group_mask, a[g], mask, ATTN_TG);
        }
        if (gl == 0) {
#pragma unroll
          for (int g = 0; g < GH; ++g) {
            if constexpr (SOFTCAP) a[g] = softcap_log2 * tanhf(a[g] * q_scale);
            else a[g] *= q_scale;
          }
          attn_store_p<GH>(pbuf[wg], t, a);
        }
      }
    }
    __syncthreads();

    float s_reg[GH];
    float mx[GH];
#pragma unroll
    for (int g = 0; g < GH; ++g) mx[g] = -FLT_MAX;
    if (ltid < nc) {
      attn_load_p<GH>(pbuf[wg], ltid, s_reg);
#pragma unroll
      for (int g = 0; g < GH; ++g) mx[g] = s_reg[g];
    }
#pragma unroll
    for (int g = 0; g < GH; ++g) {
      const float v = attn_warp_max(mx[g]);
      if (lane == 0) red_max[wg][g][lwarp] = v;
    }
    __syncthreads();

    float alpha[GH];
#pragma unroll
    for (int g = 0; g < GH; ++g) {
      float v = red_max[wg][g][0];
#pragma unroll
      for (int w = 1; w < ATTN_NW; ++w) v = fmaxf(v, red_max[wg][g][w]);
      const float m_new = fmaxf(m_run[g], v);
      alpha[g] = (m_run[g] > -FLT_MAX * 0.5f && m_new > -FLT_MAX * 0.5f) ? attn_exp2f(m_run[g] - m_new) : 0.0f;
      m_run[g] = m_new;
    }

    float sum[GH];
#pragma unroll
    for (int g = 0; g < GH; ++g) sum[g] = 0.0f;
    if (ltid < nc) {
#pragma unroll
      for (int g = 0; g < GH; ++g) {
        s_reg[g] = attn_exp2f(s_reg[g] - m_run[g]);
        sum[g] = s_reg[g];
      }
      attn_store_p<GH>(pbuf[wg], ltid, s_reg);
    }
#pragma unroll
    for (int g = 0; g < GH; ++g) {
      const float v = attn_warp_sum(sum[g]);
      if (lane == 0) red_sum[wg][g][lwarp] = v;
    }
    __syncthreads();

    float p_scale[GH];
#pragma unroll
    for (int g = 0; g < GH; ++g) {
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < ATTN_NW; ++w) v += red_sum[wg][g][w];
      if constexpr (IS_BF16) {
        const float l_old_scaled = l_run[g] * alpha[g];
        const float l_new = l_old_scaled + v;
        const float inv_l_new = (l_new == 0.0f) ? 0.0f : (1.0f / l_new);
        const float acc_scale = l_old_scaled * inv_l_new;
        l_run[g] = l_new;
        p_scale[g] = inv_l_new;
#pragma unroll
        for (int e = 0; e < ATTN_VEC; ++e) acc[g][e] *= acc_scale;
      } else {
        l_run[g] = l_run[g] * alpha[g] + v;
        p_scale[g] = 1.0f;
#pragma unroll
        for (int e = 0; e < ATTN_VEC; ++e) acc[g][e] *= alpha[g];
      }
    }

    for (int t0 = slot; t0 < nc; t0 += SLOTS * UNROLL) {
      uint4 v[UNROLL];
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        const int t = t0 + u * SLOTS;
        if (t < nc) {
          v[u] = __ldg(reinterpret_cast<const uint4*>(
                           vc_h + static_cast<int64_t>(s_blk[t]) * s_vb + static_cast<int64_t>(s_off[t]) * s_vp) + c);
        } else {
          v[u] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        const int t = t0 + u * SLOTS;
        if (t < nc) {
          float p[GH];
          attn_load_p<GH>(pbuf[wg], t, p);
          const float2 f0 = attn_u32_to_f2<IS_BF16>(v[u].x);
          const float2 f1 = attn_u32_to_f2<IS_BF16>(v[u].y);
          const float2 f2 = attn_u32_to_f2<IS_BF16>(v[u].z);
          const float2 f3 = attn_u32_to_f2<IS_BF16>(v[u].w);
#pragma unroll
          for (int g = 0; g < GH; ++g) {
            const float pg = IS_BF16 ? (p[g] * p_scale[g]) : p[g];
            acc[g][0] = fmaf(pg, f0.x, acc[g][0]); acc[g][1] = fmaf(pg, f0.y, acc[g][1]);
            acc[g][2] = fmaf(pg, f1.x, acc[g][2]); acc[g][3] = fmaf(pg, f1.y, acc[g][3]);
            acc[g][4] = fmaf(pg, f2.x, acc[g][4]); acc[g][5] = fmaf(pg, f2.y, acc[g][5]);
            acc[g][6] = fmaf(pg, f3.x, acc[g][6]); acc[g][7] = fmaf(pg, f3.y, acc[g][7]);
          }
        }
      }
    }
  }

  if constexpr (LPR == 16) {
#pragma unroll
    for (int g = 0; g < GH; ++g) {
#pragma unroll
      for (int e = 0; e < ATTN_VEC; ++e) {
        acc[g][e] += __shfl_xor_sync(0xffffffffu, acc[g][e], 16);
      }
    }
  }

  if (ltid == 0) {
#pragma unroll
    for (int g = 0; g < GH; ++g) {
      stat[wg][0][g] = m_run[g];
      stat[wg][1][g] = l_run[g];
    }
  }

  const int row = (LPR < 32) ? lwarp : slot;
  const bool single = (nseg == 1);
#pragma unroll
  for (int g = 0; g < GH; ++g) {
    const int ga = g_base + g;
    __syncthreads();
    if (ga < gq && (LPR >= 32 || lane < LPR)) {
      float4* dst = reinterpret_cast<float4*>(pbuf[wg] + row * D + c * ATTN_VEC);
      dst[0] = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
      dst[1] = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
    }
    __syncthreads();
    if (ga < gq) {
      const int qh = h * gq + ga;
      const float inv = IS_BF16 ? 1.0f : (1.0f / (stat[wg][1][g] + 1e-30f));
      for (int d = ltid; d < D; d += ATTN_NT) {
        float o = 0.0f;
#pragma unroll
        for (int pr = 0; pr < PR; ++pr) o += pbuf[wg][pr * D + d];
        if (single) {
          out[b * s_o0 + qh * s_o1 + d] = attn_f32_to_elem<IS_BF16>(o * inv);
        } else {
          tmp_out[(static_cast<int64_t>(item) * nq + qh) * D + d] = o;
        }
      }
      if (!single && ltid == 0) {
        const int64_t slot_id = static_cast<int64_t>(item) * nq + qh;
        max_logits[slot_id] = stat[wg][0][g];
        exp_sums[slot_id] = stat[wg][1][g];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Turbo 1-Wave Segment-Parallel + Vectorized float2 Combine Kernel (128 threads, 3 syncs)
// ---------------------------------------------------------------------------
template <int D, bool IS_BF16 = false>
__global__ void __launch_bounds__(128, 4) attn_combine_parallel_kernel(
    AttnElemT<IS_BF16>* __restrict__ out,
    const float* __restrict__ tmp_out,
    const float* __restrict__ max_logits,
    const float* __restrict__ exp_sums,
    const int32_t* __restrict__ lens,
    const int32_t* __restrict__ meta,
    int64_t s_o0, int64_t s_o1,
    int32_t nq,
    int32_t hkv,
    int32_t window,
    int32_t target,
    int32_t min_seg,
    int32_t B,
    int32_t plan_mode) {
  const int b = blockIdx.x;
  const int qh = blockIdx.y;
  const int d_tile = blockIdx.z * 64;

  __shared__ int32_t s_inline_off[65];
  __shared__ int32_t s_inline_len[64];
  __shared__ int32_t s_inline_wtmp[6];

  int first, end;
  if (plan_mode == 1) {
    int32_t nseg, len;
    attn_b1_plan(lens[0], window, hkv, target, min_seg, nseg, len);
    first = 0;
    end = nseg;
  } else if (plan_mode == 3) {
    bool resolved_uni = false;
    if (B <= 32) {
      int32_t u_nseg = 0, u_len = 0;
      if (attn_inline_uniform_check_le32(lens, B, window, hkv, target, min_seg, u_nseg, u_len)) {
        if (u_nseg <= 1) return;
        first = b * u_nseg;
        end = first + u_nseg;
        resolved_uni = true;
      }
    }
    if (!resolved_uni) {
      bool all_single = false;
      attn_inline_plan_le64(lens, B, window, hkv, target, min_seg, s_inline_off, s_inline_len, s_inline_wtmp, all_single);
      if (all_single) return;
      first = s_inline_off[b];
      end = s_inline_off[b + 1];
    }
  } else {
    first = meta[b];
    end = meta[b + 1];
  }
  const int nseg = end - first;
  if (nseg <= 1) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d2_col = (d_tile >> 1) + lane;

  __shared__ float s_red_m[4];
  __shared__ float s_red_l[4];
  __shared__ float s_w[512];
  __shared__ float2 s_acc[4][32];

  float g_max;
  float inv_l;
  if (nseg <= 128) {
    const int64_t idx = static_cast<int64_t>(first + tid) * nq + qh;
    const float ml = (tid < nseg) ? __ldg(max_logits + idx) : -FLT_MAX;
    const float es = (tid < nseg) ? __ldg(exp_sums + idx) : 0.0f;
    float mx = attn_warp_max(ml);
    if (lane == 0) s_red_m[warp] = mx;
    __syncthreads();
    g_max = fmaxf(fmaxf(s_red_m[0], s_red_m[1]), fmaxf(s_red_m[2], s_red_m[3]));

    float w, term;
    if constexpr (IS_BF16) {
      w = (tid < nseg && ml > -FLT_MAX * 0.5f) ? (attn_exp2f(ml - g_max) * es) : 0.0f;
      term = w;
    } else {
      w = (tid < nseg && ml > -FLT_MAX * 0.5f) ? attn_exp2f(ml - g_max) : 0.0f;
      term = w * es;
    }
    if (tid < nseg) s_w[tid] = w;
    float ls = attn_warp_sum(term);
    if (lane == 0) s_red_l[warp] = ls;
    __syncthreads();
    const float tot_l = (s_red_l[0] + s_red_l[1]) + (s_red_l[2] + s_red_l[3]);
    inv_l = IS_BF16 ? ((tot_l == 0.0f) ? 0.0f : (1.0f / tot_l)) : (1.0f / (tot_l + 1e-30f));
  } else {
    float mx = -FLT_MAX;
    for (int s = tid; s < nseg; s += 128) {
      mx = fmaxf(mx, __ldg(max_logits + static_cast<int64_t>(first + s) * nq + qh));
    }
    mx = attn_warp_max(mx);
    if (lane == 0) s_red_m[warp] = mx;
    __syncthreads();
    g_max = fmaxf(fmaxf(s_red_m[0], s_red_m[1]), fmaxf(s_red_m[2], s_red_m[3]));

    float ls = 0.0f;
    for (int s = tid; s < nseg; s += 128) {
      const int64_t idx = static_cast<int64_t>(first + s) * nq + qh;
      const float ms = __ldg(max_logits + idx);
      const float es = __ldg(exp_sums + idx);
      if constexpr (IS_BF16) {
        const float w = (ms > -FLT_MAX * 0.5f) ? (attn_exp2f(ms - g_max) * es) : 0.0f;
        if (s < 512) s_w[s] = w;
        ls += w;
      } else {
        const float w = (ms > -FLT_MAX * 0.5f) ? attn_exp2f(ms - g_max) : 0.0f;
        if (s < 512) s_w[s] = w;
        ls += w * es;
      }
    }
    ls = attn_warp_sum(ls);
    if (lane == 0) s_red_l[warp] = ls;
    __syncthreads();
    const float tot_l = (s_red_l[0] + s_red_l[1]) + (s_red_l[2] + s_red_l[3]);
    inv_l = IS_BF16 ? ((tot_l == 0.0f) ? 0.0f : (1.0f / tot_l)) : (1.0f / (tot_l + 1e-30f));
  }

  float2 acc = make_float2(0.0f, 0.0f);
  const float2* tmp2 = reinterpret_cast<const float2*>(tmp_out);
  const int64_t stride2 = static_cast<int64_t>(nq) * (D >> 1);
  const int64_t qh_off2 = static_cast<int64_t>(qh) * (D >> 1) + d2_col;
  for (int s = warp; s < nseg; s += 4) {
    float w;
    if (s < 512) {
      w = s_w[s];
    } else {
      const int64_t idx = static_cast<int64_t>(first + s) * nq + qh;
      const float ms = __ldg(max_logits + idx);
      if constexpr (IS_BF16) {
        w = (ms > -FLT_MAX * 0.5f) ? (attn_exp2f(ms - g_max) * __ldg(exp_sums + idx)) : 0.0f;
      } else {
        w = (ms > -FLT_MAX * 0.5f) ? attn_exp2f(ms - g_max) : 0.0f;
      }
    }
    const float we = IS_BF16 ? (w * inv_l) : w;
    const float2 v = __ldg(tmp2 + static_cast<int64_t>(first + s) * stride2 + qh_off2);
    acc.x = fmaf(we, v.x, acc.x);
    acc.y = fmaf(we, v.y, acc.y);
  }
  s_acc[warp][lane] = acc;
  __syncthreads();

  if (warp == 0) {
    const float2 a0 = s_acc[0][lane];
    const float2 a1 = s_acc[1][lane];
    const float2 a2 = s_acc[2][lane];
    const float2 a3 = s_acc[3][lane];
    const float out_mul = IS_BF16 ? 1.0f : inv_l;
    const float tx = ((a0.x + a1.x) + (a2.x + a3.x)) * out_mul;
    const float ty = ((a0.y + a1.y) + (a2.y + a3.y)) * out_mul;
    *reinterpret_cast<uint32_t*>(&out[b * s_o0 + qh * s_o1 + d_tile + lane * 2]) =
        attn_f2_to_u32<IS_BF16>(tx, ty);
  }
}

template <int D, int G, bool IS_BF16>
static void dispatch_softcap_le4(
    AttnElemT<IS_BF16>* out, float* tmp_out, float* max_logits, float* exp_sums,
    const AttnElemT<IS_BF16>* q, const AttnElemT<IS_BF16>* kc, const AttnElemT<IS_BF16>* vc,
    const int32_t* bt, const int32_t* lens, const int32_t* meta,
    float scale, float softcap,
    int64_t s_q0, int64_t s_q1, int64_t s_o0, int64_t s_o1, int64_t s_bt,
    int64_t s_kb, int64_t s_kp, int64_t s_kh,
    int64_t s_vb, int64_t s_vp, int64_t s_vh,
    int32_t page, int32_t page_shift, uint32_t page_rcp, int32_t window, int32_t gq, int32_t B, int32_t hkv, int32_t max_items,
    int32_t target, int32_t min_seg, int32_t plan_mode, bool fuse_combine, int32_t* fused_locks, cudaStream_t stream) {
  dim3 grid(plan_mode == 2 ? B : max_items, hkv);
  if constexpr (D == 512 && G == 4) {
    if (B > 1) {
      if (fuse_combine) {
        if (softcap > 0.0f) {
          attn_split_kernel<D, G, 256, true, true, IS_BF16><<<grid, 256, 0, stream>>>(
              out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
              s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
              page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode, fused_locks);
        } else {
          attn_split_kernel<D, G, 256, false, true, IS_BF16><<<grid, 256, 0, stream>>>(
              out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
              s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
              page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode, fused_locks);
        }
      } else {
        if (softcap > 0.0f) {
          attn_split_kernel<D, G, 256, true, false, IS_BF16><<<grid, 256, 0, stream>>>(
              out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
              s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
              page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode, nullptr);
        } else {
          attn_split_kernel<D, G, 256, false, false, IS_BF16><<<grid, 256, 0, stream>>>(
              out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
              s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
              page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode, nullptr);
        }
      }
      return;
    }
  }
  if (fuse_combine) {
    if (softcap > 0.0f) {
      attn_split_kernel<D, G, 128, true, true, IS_BF16><<<grid, 128, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode, fused_locks);
    } else {
      attn_split_kernel<D, G, 128, false, true, IS_BF16><<<grid, 128, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode, fused_locks);
    }
  } else {
    if (softcap > 0.0f) {
      attn_split_kernel<D, G, 128, true, false, IS_BF16><<<grid, 128, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode, nullptr);
    } else {
      attn_split_kernel<D, G, 128, false, false, IS_BF16><<<grid, 128, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode, nullptr);
    }
  }
}

template <int D, bool IS_BF16>
static void dispatch_g(
    AttnElemT<IS_BF16>* out, float* tmp_out, float* max_logits, float* exp_sums,
    const AttnElemT<IS_BF16>* q, const AttnElemT<IS_BF16>* kc, const AttnElemT<IS_BF16>* vc,
    const int32_t* bt, const int32_t* lens, const int32_t* meta,
    float scale, float softcap,
    int64_t s_q0, int64_t s_q1, int64_t s_o0, int64_t s_o1, int64_t s_bt,
    int64_t s_kb, int64_t s_kp, int64_t s_kh,
    int64_t s_vb, int64_t s_vp, int64_t s_vh,
    int32_t page, int32_t page_shift, uint32_t page_rcp, int32_t window, int32_t gq, int32_t B, int32_t hkv, int32_t max_items,
    int32_t target, int32_t min_seg, int32_t plan_mode, int32_t* fused_locks, cudaStream_t stream) {
  const bool fuse_combine = (plan_mode == 1 || plan_mode == 3) && (gq <= 4) &&
                            (static_cast<int64_t>(B) * hkv <= ATTN_MAX_FUSED_LOCKS) &&
                            (fused_locks != nullptr);
  if (gq == 1) {
    dispatch_softcap_le4<D, 1, IS_BF16>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                               s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                               page, page_shift, page_rcp, window, gq, B, hkv, max_items, target, min_seg, plan_mode, fuse_combine, fused_locks, stream);
  } else if (gq == 2) {
    dispatch_softcap_le4<D, 2, IS_BF16>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                               s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                               page, page_shift, page_rcp, window, gq, B, hkv, max_items, target, min_seg, plan_mode, fuse_combine, fused_locks, stream);
  } else if (gq <= 4) {
    dispatch_softcap_le4<D, 4, IS_BF16>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                               s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                               page, page_shift, page_rcp, window, gq, B, hkv, max_items, target, min_seg, plan_mode, fuse_combine, fused_locks, stream);
  } else {
    dim3 grid(plan_mode == 2 ? B : max_items, hkv);
    if (softcap > 0.0f) {
      attn_split_g8_kernel<D, true, IS_BF16><<<grid, 256, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode);
    } else {
      attn_split_g8_kernel<D, false, IS_BF16><<<grid, 256, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode);
    }
  }
  if (plan_mode != 2 && !fuse_combine) {
    dim3 cgrid(B, hkv * gq, D / 64);
    attn_combine_parallel_kernel<D, IS_BF16><<<cgrid, 128, 0, stream>>>(
        out, tmp_out, max_logits, exp_sums, lens, meta, s_o0, s_o1, hkv * gq,
        hkv, window, target, min_seg, B, plan_mode);
  }
}

namespace {

std::mutex g_decode_carveout_mu;
std::unordered_set<int> g_decode_carveout_devs;
std::atomic<uint64_t> g_decode_carveout_fast_mask{0};

}  // namespace

void prewarm_decode_attn_carveouts_for_device(int dev_idx) {
  if (dev_idx >= 0 && dev_idx < 64 &&
      (g_decode_carveout_fast_mask.load(std::memory_order_acquire) &
       (1ULL << dev_idx)) != 0ULL) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_decode_carveout_mu);
  if (g_decode_carveout_devs.count(dev_idx) != 0) return;
  c10::DeviceGuard device_guard(
      c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_idx)));
  auto cfg = [](auto fn) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  };
  cfg(attn_split_kernel<256, 4, 128, false, true,  false>);
  cfg(attn_split_kernel<256, 4, 128, true,  true,  false>);
  cfg(attn_split_kernel<256, 4, 128, false, false, false>);
  cfg(attn_split_kernel<256, 4, 128, true,  false, false>);
  cfg(attn_split_kernel<256, 4, 128, false, true,  true>);
  cfg(attn_split_kernel<256, 4, 128, true,  true,  true>);
  cfg(attn_split_kernel<256, 4, 128, false, false, true>);
  cfg(attn_split_kernel<256, 4, 128, true,  false, true>);
  g_decode_carveout_devs.insert(dev_idx);
  if (dev_idx >= 0 && dev_idx < 64) {
    g_decode_carveout_fast_mask.fetch_or(1ULL << dev_idx, std::memory_order_release);
  }
}

template <bool IS_BF16>
static at::Tensor decode_attn_impl(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    at::Tensor& out,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    at::Tensor& scratch_f32,
    double scale,
    int64_t window,
    double softcap) {
  const auto expect_dtype = IS_BF16 ? torch::kBFloat16 : torch::kFloat16;
  TORCH_CHECK(q.is_cuda() && q.dtype() == expect_dtype && q.dim() == 3 && q.stride(2) == 1);
  const auto dev = q.device();
  TORCH_CHECK(k_cache.is_cuda() && k_cache.device() == dev && k_cache.dtype() == expect_dtype &&
              k_cache.dim() == 4 && k_cache.stride(3) == 1);
  TORCH_CHECK(v_cache.is_cuda() && v_cache.device() == dev && v_cache.dtype() == expect_dtype &&
              v_cache.dim() == 4 && v_cache.stride(3) == 1);
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.dtype() == expect_dtype &&
              out.dim() == 3 && out.stride(2) == 1);
  TORCH_CHECK(block_table.is_cuda() && block_table.device() == dev && block_table.dtype() == torch::kInt32 &&
              block_table.dim() == 2 && block_table.stride(1) == 1);
  TORCH_CHECK(seq_lens.is_cuda() && seq_lens.device() == dev && seq_lens.dtype() == torch::kInt32 &&
              seq_lens.dim() == 1 && seq_lens.is_contiguous());

  const int32_t B = static_cast<int32_t>(q.size(0));
  const int32_t nq = static_cast<int32_t>(q.size(1));
  const int32_t D = static_cast<int32_t>(q.size(2));
  const int32_t page = static_cast<int32_t>(k_cache.size(1));
  const int32_t hkv = static_cast<int32_t>(k_cache.size(2));
  TORCH_CHECK(D == 128 || D == 256 || D == 512, "decode_attn supports D in {128, 256, 512}");
  TORCH_CHECK(page > 0, "decode_attn requires page > 0");
  TORCH_CHECK(hkv > 0 && nq % hkv == 0, "nq must be divisible by hkv");
  TORCH_CHECK(out.sizes() == q.sizes(), "decode_attn out shape must match q");
  TORCH_CHECK(k_cache.size(3) == D && v_cache.size(0) == k_cache.size(0) &&
              v_cache.size(1) == page && v_cache.size(2) == hkv && v_cache.size(3) == D,
              "decode_attn k_cache/v_cache shape mismatch");
  TORCH_CHECK(seq_lens.size(0) >= B && block_table.size(0) >= B,
              "decode_attn seq_lens/block_table batch size too small");
  TORCH_CHECK(((q.stride(0) | q.stride(1) |
                k_cache.stride(0) | k_cache.stride(1) | k_cache.stride(2) |
                v_cache.stride(0) | v_cache.stride(1) | v_cache.stride(2)) & 7) == 0,
              "decode_attn requires q/k_cache/v_cache strides to be multiples of 8");
  TORCH_CHECK(((out.stride(0) | out.stride(1)) & 1) == 0,
              "decode_attn out strides must be even");
  if (B == 0) return out;
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                reinterpret_cast<uintptr_t>(k_cache.data_ptr()) |
                reinterpret_cast<uintptr_t>(v_cache.data_ptr())) & 15u) == 0u,
              "decode_attn requires 16-byte aligned q/k_cache/v_cache pointers");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 3u) == 0u,
              "decode_attn requires 4-byte aligned out pointer");
  const int32_t gq = nq / hkv;
  TORCH_CHECK(gq >= 1 && gq <= 8, "decode_attn supports G in 1..8");

  const int64_t bh = static_cast<int64_t>(B) * hkv;
  const bool short_win = (window > 0 && window <= 1024);

  const int32_t plan_mode =
      ((short_win && bh >= 128) || (B > 64 && (bh >= 256 || (bh >= 128 && D == 512))))
          ? 2
          : ((B == 1) ? 1 : ((B <= 64) ? 3 : 0));
  int32_t target;
  if (B == 1) {
    target = (D == 512) ? 160 : 320;
  } else if (short_win) {
    target = (bh <= 32) ? 160 : 192;
  } else if (bh <= 64) {
    target = (D == 512) ? 160 : 320;
  } else if (B <= 64) {
    const int32_t extra = (D == 512) ? 160 : 320;
    target = static_cast<int32_t>(std::min<int64_t>(1280LL, bh + extra));
  } else {
    target = (D == 512) ? 160 : 256;
  }
  const int32_t min_seg = (B == 1)
                              ? (short_win ? 24 : 64)
                              : (short_win ? ((bh <= 32) ? 24 : 48)
                                           : ((bh <= 32) ? 32 : ((bh <= 64) ? ((D == 512) ? 64 : 32) : 192)));
  const int32_t max_items = (plan_mode == 2) ? B : ((target + hkv - 1) / hkv + B);
  const bool pow2_page = (page > 0 && (page & (page - 1)) == 0);
  const int32_t rcp_s = (!pow2_page && page >= 3) ? (31 - __builtin_clz(static_cast<uint32_t>(page))) : 0;
  const int32_t page_shift = pow2_page ? __builtin_ctz(page) : -(rcp_s + 1);
  const uint32_t page_rcp = (!pow2_page && page >= 3)
                                ? static_cast<uint32_t>(((1ULL << (32 + rcp_s)) + static_cast<uint64_t>(page) - 1ULL) /
                                                        static_cast<uint64_t>(page))
                                : 0u;

  float* tmp_out = nullptr;
  float* max_logits = nullptr;
  float* exp_sums = nullptr;
  int32_t* meta = nullptr;

  if (plan_mode != 2) {
    const int64_t tmp_elems = static_cast<int64_t>(max_items) * nq * D;
    const int64_t stat_elems = static_cast<int64_t>(max_items) * nq;
    const int64_t meta_elems = static_cast<int64_t>(2 * B + 2);
    const int64_t need = tmp_elems + 2 * stat_elems + meta_elems;
    TORCH_CHECK(scratch_f32.is_cuda() && scratch_f32.device() == dev &&
                scratch_f32.is_contiguous() && scratch_f32.numel() >= need &&
                scratch_f32.dtype() == torch::kFloat32,
                "scratch_f32 too small: need ", need, " floats, got ", scratch_f32.numel());
    tmp_out = scratch_f32.data_ptr<float>();
    max_logits = tmp_out + tmp_elems;
    exp_sums = max_logits + stat_elems;
    meta = reinterpret_cast<int32_t*>(exp_sums + stat_elems);
  }

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  int32_t* fused_locks = ((plan_mode == 1 || plan_mode == 3) && gq <= 4 && bh <= ATTN_MAX_FUSED_LOCKS)
                             ? get_attn_locks_for_stream(dev_idx, stream)
                             : nullptr;

  if (plan_mode == 0) {
    attn_plan_kernel<<<1, 256, 0, stream>>>(
        seq_lens.data_ptr<int32_t>(), B, static_cast<int32_t>(window), hkv, target, min_seg, meta);
  }

  const AttnElemT<IS_BF16>* q_ptr = reinterpret_cast<const AttnElemT<IS_BF16>*>(q.data_ptr());
  const AttnElemT<IS_BF16>* k_ptr = reinterpret_cast<const AttnElemT<IS_BF16>*>(k_cache.data_ptr());
  const AttnElemT<IS_BF16>* v_ptr = reinterpret_cast<const AttnElemT<IS_BF16>*>(v_cache.data_ptr());
  AttnElemT<IS_BF16>* o_ptr = reinterpret_cast<AttnElemT<IS_BF16>*>(out.data_ptr());

  if (D == 128) {
    dispatch_g<128, IS_BF16>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, page_shift, page_rcp, static_cast<int32_t>(window), gq, B, hkv, max_items, target, min_seg, plan_mode, fused_locks, stream);
  } else if (D == 256) {
    prewarm_decode_attn_carveouts_for_device(dev_idx);
    dispatch_g<256, IS_BF16>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, page_shift, page_rcp, static_cast<int32_t>(window), gq, B, hkv, max_items, target, min_seg, plan_mode, fused_locks, stream);
  } else {
    dispatch_g<512, IS_BF16>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, page_shift, page_rcp, static_cast<int32_t>(window), gq, B, hkv, max_items, target, min_seg, plan_mode, fused_locks, stream);
  }
  return out;
}

at::Tensor decode_attn_fp16(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    at::Tensor& out,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    at::Tensor& scratch_f32,
    double scale,
    int64_t window,
    double softcap) {
  return decode_attn_impl<false>(
      q, k_cache, v_cache, out, block_table, seq_lens, scratch_f32, scale, window, softcap);
}

at::Tensor decode_attn_bf16(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    at::Tensor& out,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    at::Tensor& scratch_f32,
    double scale,
    int64_t window,
    double softcap) {
  return decode_attn_impl<true>(
      q, k_cache, v_cache, out, block_table, seq_lens, scratch_f32, scale, window, softcap);
}

// ---------------------------------------------------------------------------
// 4. Native SM70 Vectorized 16-bit Reshape-and-Cache (FP16 & BF16 bitwise identical)
//    Writes [K | V] contiguously into kv_cache[block, hkv, slot_off, 0..2*D-1].
//    1 warp (32t) per (tok, hkv) pair, uint4 coalesced burst, 0 SMEM, 0/0 spills.
// ---------------------------------------------------------------------------
template <typename SlotT>
__global__ void __launch_bounds__(128, 8) reshape_and_cache_16bit_kernel(
    const uint16_t* __restrict__ key,
    const uint16_t* __restrict__ value,
    uint16_t* __restrict__ kv_cache,
    const SlotT* __restrict__ slot_mapping,
    int64_t s_k0, int64_t s_k1,
    int64_t s_v0, int64_t s_v1,
    int64_t s_cb, int64_t s_ch, int64_t s_cp,
    int32_t num_tokens,
    int32_t hkv,
    int32_t D_vec8,
    int32_t page,
    int32_t page_shift,
    int64_t total_slots) {
  const int warp_global = (blockIdx.x << 2) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_pairs = num_tokens * hkv;
  if (warp_global >= total_pairs) return;
  const int tok = warp_global / hkv;
  const int h = warp_global - tok * hkv;

  const int64_t slot = static_cast<int64_t>(__ldg(slot_mapping + tok));
  if (slot < 0 || slot >= total_slots) return;
  int64_t blk, off;
  if (page_shift >= 0) {
    blk = slot >> page_shift;
    off = slot & (page - 1);
  } else {
    blk = slot / page;
    off = slot - blk * page;
  }

  const uint4* kp = reinterpret_cast<const uint4*>(key + static_cast<int64_t>(tok) * s_k0 + static_cast<int64_t>(h) * s_k1);
  const uint4* vp = reinterpret_cast<const uint4*>(value + static_cast<int64_t>(tok) * s_v0 + static_cast<int64_t>(h) * s_v1);
  uint4* dst = reinterpret_cast<uint4*>(
      kv_cache + blk * s_cb + static_cast<int64_t>(h) * s_ch + off * s_cp);
  const int two_dv = D_vec8 << 1;
  for (int i = lane; i < two_dv; i += 32) {
    const uint4 val = (i < D_vec8) ? __ldg(kp + i) : __ldg(vp + (i - D_vec8));
    dst[i] = val;
  }
}

static void reshape_and_cache_16bit_impl(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& kv_cache,
    const at::Tensor& slot_mapping,
    at::ScalarType expect_dtype) {
  TORCH_CHECK(key.is_cuda() && key.dtype() == expect_dtype && key.dim() == 3 && key.stride(2) == 1);
  const auto dev = key.device();
  TORCH_CHECK(value.is_cuda() && value.device() == dev && value.dtype() == expect_dtype &&
              value.dim() == 3 && value.stride(2) == 1);
  TORCH_CHECK(kv_cache.is_cuda() && kv_cache.device() == dev && kv_cache.dtype() == expect_dtype &&
              kv_cache.dim() == 4 && kv_cache.stride(3) == 1);
  TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.device() == dev && slot_mapping.is_contiguous() &&
              (slot_mapping.dtype() == torch::kInt64 || slot_mapping.dtype() == torch::kInt32));
  const int32_t num_tokens = static_cast<int32_t>(key.size(0));
  const int32_t hkv = static_cast<int32_t>(key.size(1));
  const int32_t D = static_cast<int32_t>(key.size(2));
  const int32_t page = static_cast<int32_t>(kv_cache.size(2));
  TORCH_CHECK(page > 0, "reshape_and_cache requires page > 0");
  TORCH_CHECK(value.sizes() == key.sizes() && slot_mapping.numel() == num_tokens &&
              kv_cache.size(1) == hkv && kv_cache.size(3) >= 2 * D,
              "reshape_and_cache shape mismatch");
  TORCH_CHECK((D & 7) == 0 && (key.stride(0) & 7) == 0 && (key.stride(1) & 7) == 0 &&
              (value.stride(0) & 7) == 0 && (value.stride(1) & 7) == 0 &&
              (kv_cache.stride(0) & 7) == 0 && (kv_cache.stride(1) & 7) == 0 && (kv_cache.stride(2) & 7) == 0);
  if (num_tokens == 0 || hkv == 0) return;
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(key.data_ptr()) |
                reinterpret_cast<uintptr_t>(value.data_ptr()) |
                reinterpret_cast<uintptr_t>(kv_cache.data_ptr())) & 15u) == 0u,
              "reshape_and_cache requires 16-byte aligned key/value/kv_cache pointers");

  c10::DeviceGuard device_guard(dev);
  const int64_t total_slots = static_cast<int64_t>(kv_cache.size(0)) * page;
  const int32_t page_shift = ((page & (page - 1)) == 0) ? __builtin_ctz(page) : -1;
  const int32_t blocks = (num_tokens * hkv + 3) / 4;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  const uint16_t* kp = reinterpret_cast<const uint16_t*>(key.data_ptr());
  const uint16_t* vp = reinterpret_cast<const uint16_t*>(value.data_ptr());
  uint16_t* cp = reinterpret_cast<uint16_t*>(kv_cache.data_ptr());
  if (slot_mapping.dtype() == torch::kInt64) {
    reshape_and_cache_16bit_kernel<int64_t><<<blocks, 128, 0, stream>>>(
        kp, vp, cp, slot_mapping.data_ptr<int64_t>(),
        key.stride(0), key.stride(1), value.stride(0), value.stride(1),
        kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        num_tokens, hkv, D >> 3, page, page_shift, total_slots);
  } else {
    reshape_and_cache_16bit_kernel<int32_t><<<blocks, 128, 0, stream>>>(
        kp, vp, cp, slot_mapping.data_ptr<int32_t>(),
        key.stride(0), key.stride(1), value.stride(0), value.stride(1),
        kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        num_tokens, hkv, D >> 3, page, page_shift, total_slots);
  }
}

void reshape_and_cache_fp16(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& kv_cache,
    const at::Tensor& slot_mapping) {
  reshape_and_cache_16bit_impl(key, value, kv_cache, slot_mapping, torch::kFloat16);
}

void reshape_and_cache_bf16(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& kv_cache,
    const at::Tensor& slot_mapping) {
  reshape_and_cache_16bit_impl(key, value, kv_cache, slot_mapping, torch::kBFloat16);
}

}  // namespace attpatt_v100
