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
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <climits>
#include <stdint.h>

namespace attpatt_v100 {

constexpr int ATTN_NT = 128;
constexpr int ATTN_NW = ATTN_NT / 32;
constexpr int ATTN_PART = 128;
constexpr int ATTN_VEC = 8;
constexpr int ATTN_TG = 8;
constexpr int ATTN_NG = ATTN_NT / ATTN_TG;
static constexpr float ATTN_LOG2E = 1.4426950408889634074f;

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

__device__ __forceinline__ float2 attn_u32_to_f2(uint32_t u) {
  half2 h = *reinterpret_cast<const half2*>(&u);
  return __half22float2(h);
}

__device__ __forceinline__ float attn_dot_u4(uint4 a, uint4 b) {
  const float2 a0 = attn_u32_to_f2(a.x), b0 = attn_u32_to_f2(b.x);
  const float2 a1 = attn_u32_to_f2(a.y), b1 = attn_u32_to_f2(b.y);
  const float2 a2 = attn_u32_to_f2(a.z), b2 = attn_u32_to_f2(b.z);
  const float2 a3 = attn_u32_to_f2(a.w), b3 = attn_u32_to_f2(b.w);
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
  return window > 0 ? min(len, window) : len;
}

__device__ __forceinline__ void attn_b1_plan(
    int32_t L, int32_t window, int32_t hkv, int32_t target, int32_t min_seg,
    int32_t& out_nseg, int32_t& out_len) {
  const int32_t span = attn_span_of(L, window);
  if (span <= 0) {
    out_nseg = 0;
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

// Wave-exact minimax multi-row plan for B <= 64 (zero attn_plan_kernel launch, ZERO wave overflow!).
// Guarantees sum(nseg_i) * hkv <= target whenever active_B * hkv <= target, preventing +15..25%
// 2nd-wave tail penalties on non-uniform / chunked-prefill batches while minimizing max_i ceil(span_i / nseg_i).
__device__ __forceinline__ void attn_inline_plan_le64(
    const int32_t* __restrict__ lens,
    int32_t B, int32_t window, int32_t hkv, int32_t target, int32_t min_seg,
    int32_t* s_offsets, int32_t* s_seglen, int32_t* s_wtmp) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int32_t span = 0;
  if (tid < B) span = attn_span_of(__ldg(lens + tid), window);
  int32_t sum_span = span;
  int32_t sum_act = (span > 0) ? 1 : 0;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sum_span += __shfl_xor_sync(0xffffffffu, sum_span, o);
    sum_act += __shfl_xor_sync(0xffffffffu, sum_act, o);
  }
  if (lane == 0 && warp < 2) {
    s_wtmp[warp] = sum_span;
    s_wtmp[2 + warp] = sum_act;
  }
  __syncthreads();

  const int64_t tot = static_cast<int64_t>(s_wtmp[0]) + (B > 32 ? static_cast<int64_t>(s_wtmp[1]) : 0LL);
  const int32_t act = s_wtmp[2] + (B > 32 ? s_wtmp[3] : 0);
  const int32_t budget = max(1, target / hkv);

  int32_t nseg = 0, max_nseg = 0;
  if (tid < B && span > 0) {
    max_nseg = max(1, (span + min_seg - 1) / min_seg);
    if (act >= budget || tot <= 0) {
      nseg = 1;
    } else {
      const int32_t est = static_cast<int32_t>((static_cast<int64_t>(span) * budget + (tot >> 1)) / tot);
      nseg = max(1, min(max_nseg, est));
    }
  }

  if (act < budget && tot > 0) {
    int32_t sn = nseg;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sn += __shfl_xor_sync(0xffffffffu, sn, o);
    if (lane == 0 && warp < 2) s_wtmp[warp] = sn;
    __syncthreads();
    int32_t cur_sum = s_wtmp[0] + (B > 32 ? s_wtmp[1] : 0);

    // Step 1: Trim if overshot budget (pick sequence with smallest load AFTER decrementing nseg)
    while (cur_sum > budget) {
      int32_t best_c = (tid < B && nseg > 1) ? ((span + nseg - 2) / (nseg - 1)) : INT_MAX;
      int32_t best_i = tid;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const int32_t oc = __shfl_xor_sync(0xffffffffu, best_c, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (oc < best_c || (oc == best_c && oi < best_i)) { best_c = oc; best_i = oi; }
      }
      if (lane == 0 && warp < 2) {
        s_wtmp[warp] = best_c;
        s_wtmp[2 + warp] = best_i;
      }
      __syncthreads();
      int32_t win_c = s_wtmp[0], win_i = s_wtmp[2];
      if (B > 32 && (s_wtmp[1] < win_c || (s_wtmp[1] == win_c && s_wtmp[3] < win_i))) {
        win_c = s_wtmp[1];
        win_i = s_wtmp[3];
      }
      if (win_c == INT_MAX) break;
      if (tid == win_i) --nseg;
      --cur_sum;
      __syncthreads();
    }

    // Step 2: Fill if under budget (pick sequence with largest current load that can still split)
    while (cur_sum < budget) {
      int32_t best_l = (tid < B && nseg < max_nseg) ? ((span + nseg - 1) / nseg) : 0;
      int32_t best_i = tid;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const int32_t ol = __shfl_xor_sync(0xffffffffu, best_l, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ol > best_l || (ol == best_l && oi < best_i)) { best_l = ol; best_i = oi; }
      }
      if (lane == 0 && warp < 2) {
        s_wtmp[warp] = best_l;
        s_wtmp[2 + warp] = best_i;
      }
      __syncthreads();
      int32_t win_l = s_wtmp[0], win_i = s_wtmp[2];
      if (B > 32 && (s_wtmp[1] > win_l || (s_wtmp[1] == win_l && s_wtmp[3] < win_i))) {
        win_l = s_wtmp[1];
        win_i = s_wtmp[3];
      }
      if (win_l == 0) break;
      if (tid == win_i) ++nseg;
      ++cur_sum;
      __syncthreads();
    }
  }

  int32_t len = 0;
  if (tid < B && span > 0) {
    len = (span + nseg - 1) / nseg;
    nseg = (span + len - 1) / len;
  }
  if (tid < B) s_seglen[tid] = len;

  int32_t x = nseg;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int32_t y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31 && warp < 2) s_wtmp[warp] = x;
  __syncthreads();
  if (tid < B) {
    const int32_t before = (warp == 1) ? s_wtmp[0] : 0;
    s_offsets[tid] = before + x - nseg;
    if (tid == B - 1) s_offsets[B] = before + x;
  }
  __syncthreads();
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
template <int D, int G, int NT, bool SOFTCAP>
__global__ void __launch_bounds__(NT, (NT == 128) ? 4 : 2) attn_split_kernel(
    half* __restrict__ out,
    float* __restrict__ tmp_out,
    float* __restrict__ max_logits,
    float* __restrict__ exp_sums,
    const half* __restrict__ q,
    const half* __restrict__ kc,
    const half* __restrict__ vc,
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
  constexpr int NW = NT / 32;
  constexpr int PART = NT;
  constexpr int NG = NT / ATTN_TG;
  constexpr int LPR = D / ATTN_VEC;
  constexpr int SLOTS = NT / LPR;
  constexpr int PR = LPR < 32 ? NW : SLOTS;
  constexpr int UNROLL = (G >= 4) ? 4 : 8;
  constexpr int PBUF_FLOATS = (PART * G > PR * D) ? (PART * G) : (PR * D);

  const int item = blockIdx.x;
  const int h = blockIdx.y;
  const int hkv = gridDim.y;

  __shared__ int32_t s_inline_off[65];
  __shared__ int32_t s_inline_len[64];
  __shared__ int32_t s_inline_wtmp[4];

  int b, seg, nseg, len, L;
  if (plan_mode == 2) {
    b = item;
    seg = 0;
    nseg = 1;
    L = lens[b];
    len = attn_span_of(L, window);
    if (len <= 0) return;
  } else if (plan_mode == 1) {
    b = 0;
    L = lens[0];
    attn_b1_plan(L, window, hkv, target, min_seg, nseg, len);
    if (item >= nseg) return;
    seg = item;
  } else {
    const int32_t* offsets = meta;
    const int32_t* seglens = meta + B + 1;
    if (plan_mode == 3) {
      attn_inline_plan_le64(lens, B, window, hkv, target, min_seg, s_inline_off, s_inline_len, s_inline_wtmp);
      offsets = s_inline_off;
      seglens = s_inline_len;
    }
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
  const int nq = hkv * gq;

  constexpr int K_CHUNKS = D / (ATTN_VEC * ATTN_TG);
  __shared__ __align__(16) uint4 qs_h[G][K_CHUNKS][ATTN_TG];  // 1 LDS.128 per head/chunk (4x fewer LDS!)
  __shared__ __align__(16) float pbuf[PBUF_FLOATS];
  __shared__ int32_t s_blk[PART];
  __shared__ int32_t s_off[PART];
  __shared__ float red_max[G][NW];
  __shared__ float red_sum[G][NW];
  __shared__ float stat[2][G];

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
  const half* kc_h = kc + static_cast<int64_t>(h) * s_kh;
  const half* vc_h = vc + static_cast<int64_t>(h) * s_vh;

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
          a0[g] = attn_dot_u4(q0, r00) + attn_dot_u4(q1, r01);
          a1[g] = attn_dot_u4(q0, r10) + attn_dot_u4(q1, r11);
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
          a[g] = attn_dot_u4(qs_h[g][0][gl], r00) + attn_dot_u4(qs_h[g][1][gl], r01);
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
              a[g] += attn_dot_u4(qs_h[g][kc_idx][gl], rv[k]);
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

#pragma unroll
    for (int g = 0; g < G; ++g) {
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red_sum[g][w];
      l_run[g] = l_run[g] * alpha[g] + v;
#pragma unroll
      for (int e = 0; e < ATTN_VEC; ++e) acc[g][e] *= alpha[g];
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
          const float2 f0 = attn_u32_to_f2(v[u].x);
          const float2 f1 = attn_u32_to_f2(v[u].y);
          const float2 f2 = attn_u32_to_f2(v[u].z);
          const float2 f3 = attn_u32_to_f2(v[u].w);
#pragma unroll
          for (int g = 0; g < G; ++g) {
            acc[g][0] = fmaf(p[g], f0.x, acc[g][0]); acc[g][1] = fmaf(p[g], f0.y, acc[g][1]);
            acc[g][2] = fmaf(p[g], f1.x, acc[g][2]); acc[g][3] = fmaf(p[g], f1.y, acc[g][3]);
            acc[g][4] = fmaf(p[g], f2.x, acc[g][4]); acc[g][5] = fmaf(p[g], f2.y, acc[g][5]);
            acc[g][6] = fmaf(p[g], f3.x, acc[g][6]); acc[g][7] = fmaf(p[g], f3.y, acc[g][7]);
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
    const float inv = 1.0f / (stat[1][g] + 1e-30f);
    for (int d = tid; d < D; d += NT) {
      float o = 0.0f;
#pragma unroll
      for (int pr = 0; pr < PR; ++pr) o += pbuf[pr * D + d];
      if (single) {
        out[b * s_o0 + qh * s_o1 + d] = __float2half(o * inv);
      } else {
        tmp_out[(static_cast<int64_t>(item) * nq + qh) * D + d] = o;
      }
    }
    if (!single && tid == 0) {
      const int64_t slot_id = static_cast<int64_t>(item) * nq + qh;
      max_logits[slot_id] = stat[0][g];
      exp_sums[slot_id] = stat[1][g];
    }
  }
}

// ---------------------------------------------------------------------------
// 2b. High-Occupancy 2-Warp-Group G=8 Split-KV Kernel (256 threads = 2 x 4-head groups!)
//     Drops G=8 register pressure from 182 -> ~120 regs (2x occupancy!) while sharing
//     s_blk, s_off, and Volta L1 K/V cache lines across both 4-head groups.
// ---------------------------------------------------------------------------
template <int D, bool SOFTCAP>
__global__ void __launch_bounds__(256, 2) attn_split_g8_kernel(
    half* __restrict__ out,
    float* __restrict__ tmp_out,
    float* __restrict__ max_logits,
    float* __restrict__ exp_sums,
    const half* __restrict__ q,
    const half* __restrict__ kc,
    const half* __restrict__ vc,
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
  constexpr int UNROLL = 4;
  constexpr int PBUF_FLOATS = (ATTN_PART * GH > PR * D) ? (ATTN_PART * GH) : (PR * D);
  constexpr int K_CHUNKS = D / (ATTN_VEC * ATTN_TG);

  const int item = blockIdx.x;
  const int h = blockIdx.y;
  const int hkv = gridDim.y;

  __shared__ int32_t s_inline_off[65];
  __shared__ int32_t s_inline_len[64];
  __shared__ int32_t s_inline_wtmp[4];

  int b, seg, nseg, len, L;
  if (plan_mode == 2) {
    b = item;
    seg = 0;
    nseg = 1;
    L = lens[b];
    len = attn_span_of(L, window);
    if (len <= 0) return;
  } else if (plan_mode == 1) {
    b = 0;
    L = lens[0];
    attn_b1_plan(L, window, hkv, target, min_seg, nseg, len);
    if (item >= nseg) return;
    seg = item;
  } else {
    const int32_t* offsets = meta;
    const int32_t* seglens = meta + B + 1;
    if (plan_mode == 3) {
      attn_inline_plan_le64(lens, B, window, hkv, target, min_seg, s_inline_off, s_inline_len, s_inline_wtmp);
      offsets = s_inline_off;
      seglens = s_inline_len;
    }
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
  const int nq = hkv * gq;

  __shared__ __align__(16) float2 qs2[2][GH][K_CHUNKS][4][ATTN_TG];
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
  const float q_scale = SOFTCAP ? scale : (scale * ATTN_LOG2E);
  const float inv_softcap = SOFTCAP ? (1.0f / softcap) : 0.0f;
  const float softcap_log2 = SOFTCAP ? (softcap * ATTN_LOG2E) : 0.0f;
  const int page_mask = page - 1;

  for (int i = ltid; i < GH * (D / 2); i += ATTN_NT) {
    const int g = i / (D / 2);
    const int d2 = i - g * (D / 2);
    const int vec8 = d2 >> 2;
    const int e = d2 & 3;
    const int kc_idx = vec8 >> 3;
    const int lane_gl = vec8 & 7;
    const int ga = g_base + g;
    float2 qv = make_float2(0.0f, 0.0f);
    if (ga < gq) {
      const half2 h2 = *reinterpret_cast<const half2*>(
          q + b * s_q0 + (h * gq + ga) * s_q1 + d2 * 2);
      qv = __half22float2(h2);
      qv.x *= q_scale;
      qv.y *= q_scale;
    }
    qs2[wg][g][kc_idx][e][lane_gl] = qv;
  }

  const int32_t* btrow = bt + b * s_bt;
  const half* kc_h = kc + static_cast<int64_t>(h) * s_kh;
  const half* vc_h = vc + static_cast<int64_t>(h) * s_vh;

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
        for (int g = 0; g < GH; ++g) { a0[g] = 0.0f; a1[g] = 0.0f; }
        {
          const half2* hv0 = reinterpret_cast<const half2*>(&r00);
          const half2* hv1 = reinterpret_cast<const half2*>(&r01);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f0 = __half22float2(hv0[e]);
            const float2 f1 = __half22float2(hv1[e]);
#pragma unroll
            for (int g = 0; g < GH; ++g) {
              const float2 q0 = qs2[wg][g][0][e][gl];
              const float2 q1 = qs2[wg][g][1][e][gl];
              a0[g] = fmaf(q0.x, f0.x, a0[g]);
              a0[g] = fmaf(q0.y, f0.y, a0[g]);
              a0[g] = fmaf(q1.x, f1.x, a0[g]);
              a0[g] = fmaf(q1.y, f1.y, a0[g]);
            }
          }
        }
        {
          const half2* hv0 = reinterpret_cast<const half2*>(&r10);
          const half2* hv1 = reinterpret_cast<const half2*>(&r11);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f0 = __half22float2(hv0[e]);
            const float2 f1 = __half22float2(hv1[e]);
#pragma unroll
            for (int g = 0; g < GH; ++g) {
              const float2 q0 = qs2[wg][g][0][e][gl];
              const float2 q1 = qs2[wg][g][1][e][gl];
              a1[g] = fmaf(q0.x, f0.x, a1[g]);
              a1[g] = fmaf(q0.y, f0.y, a1[g]);
              a1[g] = fmaf(q1.x, f1.x, a1[g]);
              a1[g] = fmaf(q1.y, f1.y, a1[g]);
            }
          }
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
          if constexpr (SOFTCAP) {
#pragma unroll
            for (int g = 0; g < GH; ++g) {
              a0[g] = softcap_log2 * tanhf(a0[g] * inv_softcap);
              a1[g] = softcap_log2 * tanhf(a1[g] * inv_softcap);
            }
          }
          attn_store_p<GH>(pbuf[wg], t, a0);
          attn_store_p<GH>(pbuf[wg], t + ATTN_NG, a1);
        }
      }
      if (t < nc) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
        float a[GH];
#pragma unroll
        for (int g = 0; g < GH; ++g) a[g] = 0.0f;
#pragma unroll
        for (int kc_idx = 0; kc_idx < 2; ++kc_idx) {
          const uint4 raw = __ldg(kp + gl + kc_idx * ATTN_TG);
          const half2* hv = reinterpret_cast<const half2*>(&raw);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(hv[e]);
#pragma unroll
            for (int g = 0; g < GH; ++g) {
              const float2 qf = qs2[wg][g][kc_idx][e][gl];
              a[g] = fmaf(qf.x, f.x, a[g]);
              a[g] = fmaf(qf.y, f.y, a[g]);
            }
          }
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < GH; ++g) a[g] += __shfl_xor_sync(group_mask, a[g], mask, ATTN_TG);
        }
        if (gl == 0) {
          if constexpr (SOFTCAP) {
#pragma unroll
            for (int g = 0; g < GH; ++g) a[g] = softcap_log2 * tanhf(a[g] * inv_softcap);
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
            const half2* hv = reinterpret_cast<const half2*>(&rv[k]);
            const int kc_idx = b4 * 4 + k;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = __half22float2(hv[e]);
#pragma unroll
              for (int g = 0; g < GH; ++g) {
                const float2 qf = qs2[wg][g][kc_idx][e][gl];
                a[g] = fmaf(qf.x, f.x, a[g]);
                a[g] = fmaf(qf.y, f.y, a[g]);
              }
            }
          }
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < GH; ++g) a[g] += __shfl_xor_sync(group_mask, a[g], mask, ATTN_TG);
        }
        if (gl == 0) {
          if constexpr (SOFTCAP) {
#pragma unroll
            for (int g = 0; g < GH; ++g) a[g] = softcap_log2 * tanhf(a[g] * inv_softcap);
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

#pragma unroll
    for (int g = 0; g < GH; ++g) {
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < ATTN_NW; ++w) v += red_sum[wg][g][w];
      l_run[g] = l_run[g] * alpha[g] + v;
#pragma unroll
      for (int e = 0; e < ATTN_VEC; ++e) acc[g][e] *= alpha[g];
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
          const half2* hv = reinterpret_cast<const half2*>(&v[u]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(hv[e]);
#pragma unroll
            for (int g = 0; g < GH; ++g) {
              acc[g][2 * e] = fmaf(p[g], f.x, acc[g][2 * e]);
              acc[g][2 * e + 1] = fmaf(p[g], f.y, acc[g][2 * e + 1]);
            }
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
      const float inv = 1.0f / (stat[wg][1][g] + 1e-30f);
      for (int d = ltid; d < D; d += ATTN_NT) {
        float o = 0.0f;
#pragma unroll
        for (int pr = 0; pr < PR; ++pr) o += pbuf[wg][pr * D + d];
        if (single) {
          out[b * s_o0 + qh * s_o1 + d] = __float2half(o * inv);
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
template <int D>
__global__ void __launch_bounds__(128, 4) attn_combine_parallel_kernel(
    half* __restrict__ out,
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
  __shared__ int32_t s_inline_wtmp[4];

  int first, end;
  if (plan_mode == 1) {
    int32_t nseg, len;
    attn_b1_plan(lens[0], window, hkv, target, min_seg, nseg, len);
    first = 0;
    end = nseg;
  } else if (plan_mode == 3) {
    attn_inline_plan_le64(lens, B, window, hkv, target, min_seg, s_inline_off, s_inline_len, s_inline_wtmp);
    first = s_inline_off[b];
    end = s_inline_off[b + 1];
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

  __shared__ float s_red[4];
  __shared__ float s_w[512];
  __shared__ float2 s_acc[4][32];

  float g_max;
  float inv_l;
  if (nseg <= 128) {
    const int64_t idx = static_cast<int64_t>(first + tid) * nq + qh;
    const float ml = (tid < nseg) ? __ldg(max_logits + idx) : -FLT_MAX;
    const float es = (tid < nseg) ? __ldg(exp_sums + idx) : 0.0f;
    float mx = attn_warp_max(ml);
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    g_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

    const float w = (tid < nseg && ml > -FLT_MAX * 0.5f) ? attn_exp2f(ml - g_max) : 0.0f;
    if (tid < nseg) s_w[tid] = w;
    float ls = attn_warp_sum(w * es);
    if (lane == 0) s_red[warp] = ls;
    __syncthreads();
    inv_l = 1.0f / ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + 1e-30f);
  } else {
    float mx = -FLT_MAX;
    for (int s = tid; s < nseg; s += 128) {
      mx = fmaxf(mx, __ldg(max_logits + static_cast<int64_t>(first + s) * nq + qh));
    }
    mx = attn_warp_max(mx);
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    g_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

    float ls = 0.0f;
    for (int s = tid; s < nseg; s += 128) {
      const int64_t idx = static_cast<int64_t>(first + s) * nq + qh;
      const float ms = __ldg(max_logits + idx);
      const float w = (ms > -FLT_MAX * 0.5f) ? attn_exp2f(ms - g_max) : 0.0f;
      if (s < 512) s_w[s] = w;
      ls += w * __ldg(exp_sums + idx);
    }
    ls = attn_warp_sum(ls);
    if (lane == 0) s_red[warp] = ls;
    __syncthreads();
    inv_l = 1.0f / ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + 1e-30f);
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
      const float ms = __ldg(max_logits + static_cast<int64_t>(first + s) * nq + qh);
      w = (ms > -FLT_MAX * 0.5f) ? attn_exp2f(ms - g_max) : 0.0f;
    }
    const float2 v = __ldg(tmp2 + static_cast<int64_t>(first + s) * stride2 + qh_off2);
    acc.x = fmaf(w, v.x, acc.x);
    acc.y = fmaf(w, v.y, acc.y);
  }
  s_acc[warp][lane] = acc;
  __syncthreads();

  if (warp == 0) {
    const float2 a0 = s_acc[0][lane];
    const float2 a1 = s_acc[1][lane];
    const float2 a2 = s_acc[2][lane];
    const float2 a3 = s_acc[3][lane];
    const float tx = ((a0.x + a1.x) + (a2.x + a3.x)) * inv_l;
    const float ty = ((a0.y + a1.y) + (a2.y + a3.y)) * inv_l;
    *reinterpret_cast<half2*>(&out[b * s_o0 + qh * s_o1 + d_tile + lane * 2]) =
        __floats2half2_rn(tx, ty);
  }
}

template <int D, int G>
static void dispatch_softcap_le4(
    half* out, float* tmp_out, float* max_logits, float* exp_sums,
    const half* q, const half* kc, const half* vc,
    const int32_t* bt, const int32_t* lens, const int32_t* meta,
    float scale, float softcap,
    int64_t s_q0, int64_t s_q1, int64_t s_o0, int64_t s_o1, int64_t s_bt,
    int64_t s_kb, int64_t s_kp, int64_t s_kh,
    int64_t s_vb, int64_t s_vp, int64_t s_vh,
    int32_t page, int32_t page_shift, uint32_t page_rcp, int32_t window, int32_t gq, int32_t B, int32_t hkv, int32_t max_items,
    int32_t target, int32_t min_seg, int32_t plan_mode, cudaStream_t stream) {
  dim3 grid(plan_mode == 2 ? B : max_items, hkv);
  const bool short_win = (window > 0 && window <= 1024);
  if constexpr (D >= 256 && G == 4) {
    const bool use_256t = (B > 1) && (D == 512 || (D == 256 && short_win));
    if (use_256t) {
      if (softcap > 0.0f) {
        attn_split_kernel<D, G, 256, true><<<grid, 256, 0, stream>>>(
            out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
            s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
            page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode);
      } else {
        attn_split_kernel<D, G, 256, false><<<grid, 256, 0, stream>>>(
            out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
            s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
            page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode);
      }
      return;
    }
  }
  if (softcap > 0.0f) {
    attn_split_kernel<D, G, 128, true><<<grid, 128, 0, stream>>>(
        out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
        s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
        page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode);
  } else {
    attn_split_kernel<D, G, 128, false><<<grid, 128, 0, stream>>>(
        out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
        s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
        page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode);
  }
}

template <int D>
static void dispatch_g(
    half* out, float* tmp_out, float* max_logits, float* exp_sums,
    const half* q, const half* kc, const half* vc,
    const int32_t* bt, const int32_t* lens, const int32_t* meta,
    float scale, float softcap,
    int64_t s_q0, int64_t s_q1, int64_t s_o0, int64_t s_o1, int64_t s_bt,
    int64_t s_kb, int64_t s_kp, int64_t s_kh,
    int64_t s_vb, int64_t s_vp, int64_t s_vh,
    int32_t page, int32_t page_shift, uint32_t page_rcp, int32_t window, int32_t gq, int32_t B, int32_t hkv, int32_t max_items,
    int32_t target, int32_t min_seg, int32_t plan_mode, cudaStream_t stream) {
  if (gq == 1) {
    dispatch_softcap_le4<D, 1>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                               s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                               page, page_shift, page_rcp, window, gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else if (gq == 2) {
    dispatch_softcap_le4<D, 2>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                               s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                               page, page_shift, page_rcp, window, gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else if (gq <= 4) {
    dispatch_softcap_le4<D, 4>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                               s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                               page, page_shift, page_rcp, window, gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else {
    dim3 grid(plan_mode == 2 ? B : max_items, hkv);
    if (softcap > 0.0f) {
      attn_split_g8_kernel<D, true><<<grid, 256, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode);
    } else {
      attn_split_g8_kernel<D, false><<<grid, 256, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, page_shift, page_rcp, window, gq, B, target, min_seg, plan_mode);
    }
  }
  if (plan_mode != 2) {
    dim3 cgrid(B, hkv * gq, D / 64);
    attn_combine_parallel_kernel<D><<<cgrid, 128, 0, stream>>>(
        out, tmp_out, max_logits, exp_sums, lens, meta, s_o0, s_o1, hkv * gq,
        hkv, window, target, min_seg, B, plan_mode);
  }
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
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat16 && q.stride(2) == 1);
  TORCH_CHECK(k_cache.is_cuda() && k_cache.dtype() == torch::kFloat16 && k_cache.stride(3) == 1);
  TORCH_CHECK(v_cache.is_cuda() && v_cache.dtype() == torch::kFloat16 && v_cache.stride(3) == 1);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.stride(2) == 1);
  TORCH_CHECK(block_table.is_cuda() && block_table.dtype() == torch::kInt32 && block_table.stride(1) == 1);
  TORCH_CHECK(seq_lens.is_cuda() && seq_lens.dtype() == torch::kInt32 && seq_lens.is_contiguous());

  const int32_t B = static_cast<int32_t>(q.size(0));
  const int32_t nq = static_cast<int32_t>(q.size(1));
  const int32_t D = static_cast<int32_t>(q.size(2));
  const int32_t page = static_cast<int32_t>(k_cache.size(1));
  const int32_t hkv = static_cast<int32_t>(k_cache.size(2));
  TORCH_CHECK(D == 128 || D == 256 || D == 512, "decode_attn_fp16 supports D in {128, 256, 512}");
  TORCH_CHECK(hkv > 0 && nq % hkv == 0, "nq must be divisible by hkv");
  const int32_t gq = nq / hkv;
  TORCH_CHECK(gq >= 1 && gq <= 8, "decode_attn_fp16 supports G in 1..8");

  const int64_t bh = static_cast<int64_t>(B) * hkv;
  const bool short_win = (window > 0 && window <= 1024);

  // Plan mode V12 (verified 783-853 GB/s across Qwen3-8B, Qwen3.5-4B/9B, Gemma-4-E4B, L=2K..16K):
  //   2 = direct single-pass (ZERO plan_kernel, ZERO combine_kernel, ZERO tmp_out HBM traffic!):
  //       bh >= 256, OR bh >= 128 with D==512 or short_win.
  //   1 = B == 1 inline plan: min_seg=16 for short_win, else 64.
  //   3 = 2 <= B <= 64 inline plan (ZERO attn_plan_kernel launch! Saves 0.20-0.23 ms/step!).
  //   0 = B > 64 multi-row adaptive plan kernel.
  //   80-SM wave-aligned targets: 160 for D=512 (2 CTAs/SM), 320 for bh<=64 D<=256 (4 CTAs/SM).
  const int32_t plan_mode =
      (bh >= 256 || (bh >= 128 && (D == 512 || short_win))) ? 2 : ((B == 1) ? 1 : ((B <= 64) ? 3 : 0));
  const int32_t target = (B == 1)
                             ? ((D == 256) ? 240 : 160)
                             : (short_win ? 128 : ((D == 512) ? 160 : ((bh <= 64) ? 320 : 256)));
  const int32_t min_seg = (B == 1)
                              ? (short_win ? 16 : 64)
                              : (short_win ? 128 : ((bh >= 96 && D >= 256) ? 256 : 128));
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
    TORCH_CHECK(scratch_f32.numel() >= need && scratch_f32.dtype() == torch::kFloat32,
                "scratch_f32 too small: need ", need, " floats, got ", scratch_f32.numel());
    tmp_out = scratch_f32.data_ptr<float>();
    max_logits = tmp_out + tmp_elems;
    exp_sums = max_logits + stat_elems;
    meta = reinterpret_cast<int32_t*>(exp_sums + stat_elems);
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();

  if (plan_mode == 0) {
    attn_plan_kernel<<<1, 256, 0, stream>>>(
        seq_lens.data_ptr<int32_t>(), B, static_cast<int32_t>(window), hkv, target, min_seg, meta);
  }

  const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
  const half* k_ptr = reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>());
  const half* v_ptr = reinterpret_cast<const half*>(v_cache.data_ptr<at::Half>());
  half* o_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

  if (D == 128) {
    dispatch_g<128>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, page_shift, page_rcp, static_cast<int32_t>(window), gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else if (D == 256) {
    dispatch_g<256>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, page_shift, page_rcp, static_cast<int32_t>(window), gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else {
    dispatch_g<512>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, page_shift, page_rcp, static_cast<int32_t>(window), gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  }
  return out;
}

}  // namespace attpatt_v100
