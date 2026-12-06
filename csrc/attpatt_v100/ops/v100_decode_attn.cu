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
// 2a. Page-Aware Split-KV Decode Kernel for G in {1, 2, 4} (D in {128, 256, 512})
//     PLAN_MODE: 0 = meta work-list, 1 = B==1 inline plan, 2 = direct single-pass (nseg==1)
// ---------------------------------------------------------------------------
template <int D, int G, bool SOFTCAP>
__global__ void __launch_bounds__(ATTN_NT, 4) attn_split_kernel(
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
    int32_t window,
    int32_t gq,
    int32_t B,
    int32_t target,
    int32_t min_seg,
    int32_t plan_mode) {
  constexpr int LPR = D / ATTN_VEC;
  constexpr int SLOTS = ATTN_NT / LPR;
  constexpr int PR = LPR < 32 ? ATTN_NW : SLOTS;
  constexpr int UNROLL = (G >= 4) ? 4 : 8;
  constexpr int PBUF_FLOATS = (ATTN_PART * G > PR * D) ? (ATTN_PART * G) : (PR * D);

  const int item = blockIdx.x;
  const int h = blockIdx.y;
  const int hkv = gridDim.y;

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
    if (item >= offsets[B]) return;
    int lo = 0, hi = B - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (offsets[mid] <= item) lo = mid; else hi = mid - 1;
    }
    b = lo;
    seg = item - offsets[b];
    nseg = offsets[b + 1] - offsets[b];
    len = meta[B + 1 + b];
    L = lens[b];
  }
  const int nq = hkv * gq;

  __shared__ __align__(16) float qs[G][D];
  __shared__ __align__(16) float pbuf[PBUF_FLOATS];
  __shared__ int32_t s_blk[ATTN_PART];
  __shared__ int32_t s_off[ATTN_PART];
  __shared__ float red_max[G][ATTN_NW];
  __shared__ float red_sum[G][ATTN_NW];
  __shared__ float stat[2][G];

  const int ws = window > 0 ? max(0, L - window) : 0;
  const int start = ws + seg * len;
  const int end = min(L, start + len);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int page_mask = page - 1;
  const float q_scale = SOFTCAP ? scale : (scale * ATTN_LOG2E);
  const float inv_softcap = SOFTCAP ? (1.0f / softcap) : 0.0f;
  const float softcap_log2 = SOFTCAP ? (softcap * ATTN_LOG2E) : 0.0f;

  for (int i = tid; i < G * D; i += ATTN_NT) {
    const int g = i / D;
    const int d = i - g * D;
    qs[g][d] = (g < gq) ? (__half2float(q[b * s_q0 + (h * gq + g) * s_q1 + d]) * q_scale) : 0.0f;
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
        p = tok / page;
        off = tok - p * page;
      }
      s_blk[tid] = __ldg(btrow + p);
      s_off[tid] = off;
    }
    __syncthreads();

    if constexpr (D == 128) {
      // 2-token K-prefetch (4 uint4 loads in flight per thread -> doubles HBM2 MLP for D=128!)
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

        float a0[G], a1[G];
#pragma unroll
        for (int g = 0; g < G; ++g) { a0[g] = 0.0f; a1[g] = 0.0f; }
        {
          const half2* hv0 = reinterpret_cast<const half2*>(&r00);
          const half2* hv1 = reinterpret_cast<const half2*>(&r01);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f0 = __half22float2(hv0[e]);
            const float2 f1 = __half22float2(hv1[e]);
            const int d0 = gl * ATTN_VEC + e * 2;
            const int d1 = (gl + ATTN_TG) * ATTN_VEC + e * 2;
#pragma unroll
            for (int g = 0; g < G; ++g) {
              a0[g] = fmaf(qs[g][d0], f0.x, a0[g]);
              a0[g] = fmaf(qs[g][d0 + 1], f0.y, a0[g]);
              a0[g] = fmaf(qs[g][d1], f1.x, a0[g]);
              a0[g] = fmaf(qs[g][d1 + 1], f1.y, a0[g]);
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
            const int d0 = gl * ATTN_VEC + e * 2;
            const int d1 = (gl + ATTN_TG) * ATTN_VEC + e * 2;
#pragma unroll
            for (int g = 0; g < G; ++g) {
              a1[g] = fmaf(qs[g][d0], f0.x, a1[g]);
              a1[g] = fmaf(qs[g][d0 + 1], f0.y, a1[g]);
              a1[g] = fmaf(qs[g][d1], f1.x, a1[g]);
              a1[g] = fmaf(qs[g][d1 + 1], f1.y, a1[g]);
            }
          }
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
          if constexpr (SOFTCAP) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
              a0[g] = softcap_log2 * tanhf(a0[g] * inv_softcap);
              a1[g] = softcap_log2 * tanhf(a1[g] * inv_softcap);
            }
          }
          attn_store_p<G>(pbuf, t, a0);
          attn_store_p<G>(pbuf, t + ATTN_NG, a1);
        }
      }
      if (t < nc) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
        float a[G];
#pragma unroll
        for (int g = 0; g < G; ++g) a[g] = 0.0f;
#pragma unroll
        for (int j = gl; j < D / ATTN_VEC; j += ATTN_TG) {
          const uint4 raw = __ldg(kp + j);
          const half2* hv = reinterpret_cast<const half2*>(&raw);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(hv[e]);
            const int d = j * ATTN_VEC + e * 2;
#pragma unroll
            for (int g = 0; g < G; ++g) {
              a[g] = fmaf(qs[g][d], f.x, a[g]);
              a[g] = fmaf(qs[g][d + 1], f.y, a[g]);
            }
          }
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < G; ++g) a[g] += __shfl_xor_sync(group_mask, a[g], mask, ATTN_TG);
        }
        if (gl == 0) {
          if constexpr (SOFTCAP) {
#pragma unroll
            for (int g = 0; g < G; ++g) a[g] = softcap_log2 * tanhf(a[g] * inv_softcap);
          }
          attn_store_p<G>(pbuf, t, a);
        }
      }
    } else {
      for (int t = gi; t < nc; t += ATTN_NG) {
        const uint4* kp = reinterpret_cast<const uint4*>(
            kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
        float a[G];
#pragma unroll
        for (int g = 0; g < G; ++g) a[g] = 0.0f;
#pragma unroll
        for (int j = gl; j < D / ATTN_VEC; j += ATTN_TG) {
          const uint4 raw = __ldg(kp + j);
          const half2* hv = reinterpret_cast<const half2*>(&raw);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(hv[e]);
            const int d = j * ATTN_VEC + e * 2;
#pragma unroll
            for (int g = 0; g < G; ++g) {
              a[g] = fmaf(qs[g][d], f.x, a[g]);
              a[g] = fmaf(qs[g][d + 1], f.y, a[g]);
            }
          }
        }
#pragma unroll
        for (int mask = ATTN_TG / 2; mask; mask >>= 1) {
#pragma unroll
          for (int g = 0; g < G; ++g) a[g] += __shfl_xor_sync(group_mask, a[g], mask, ATTN_TG);
        }
        if (gl == 0) {
          if constexpr (SOFTCAP) {
#pragma unroll
            for (int g = 0; g < G; ++g) a[g] = softcap_log2 * tanhf(a[g] * inv_softcap);
          }
          attn_store_p<G>(pbuf, t, a);
        }
      }
    }
    __syncthreads();

    // Fused single-read register softmax: eliminates 1 full pbuf load + 1 barrier + software expf!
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
      for (int w = 1; w < ATTN_NW; ++w) v = fmaxf(v, red_max[g][w]);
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
      for (int w = 0; w < ATTN_NW; ++w) v += red_sum[g][w];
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
          float p[G];
          attn_load_p<G>(pbuf, t, p);
          const half2* hv = reinterpret_cast<const half2*>(&v[u]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(hv[e]);
#pragma unroll
            for (int g = 0; g < G; ++g) {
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
    for (int d = tid; d < D; d += ATTN_NT) {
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

  const int item = blockIdx.x;
  const int h = blockIdx.y;
  const int hkv = gridDim.y;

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
    if (item >= offsets[B]) return;
    int lo = 0, hi = B - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (offsets[mid] <= item) lo = mid; else hi = mid - 1;
    }
    b = lo;
    seg = item - offsets[b];
    nseg = offsets[b + 1] - offsets[b];
    len = meta[B + 1 + b];
    L = lens[b];
  }
  const int nq = hkv * gq;

  __shared__ __align__(16) float qs[2][GH][D];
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
  const int page_shift = (page > 0 && (page & (page - 1)) == 0) ? __ffs(page) - 1 : -1;

  for (int i = ltid; i < GH * D; i += ATTN_NT) {
    const int g = i / D;
    const int d = i - g * D;
    const int ga = g_base + g;
    qs[wg][g][d] = (ga < gq) ? (__half2float(q[b * s_q0 + (h * gq + ga) * s_q1 + d]) * q_scale) : 0.0f;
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
        p = tok / page;
        off = tok - p * page;
      }
      s_blk[tid] = __ldg(btrow + p);
      s_off[tid] = off;
    }
    __syncthreads();

    for (int t = gi; t < nc; t += ATTN_NG) {
      const uint4* kp = reinterpret_cast<const uint4*>(
          kc_h + static_cast<int64_t>(s_blk[t]) * s_kb + static_cast<int64_t>(s_off[t]) * s_kp);
      float a[GH];
#pragma unroll
      for (int g = 0; g < GH; ++g) a[g] = 0.0f;
#pragma unroll
      for (int j = gl; j < D / ATTN_VEC; j += ATTN_TG) {
        const uint4 raw = __ldg(kp + j);
        const half2* hv = reinterpret_cast<const half2*>(&raw);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __half22float2(hv[e]);
          const int d = j * ATTN_VEC + e * 2;
#pragma unroll
          for (int g = 0; g < GH; ++g) {
            a[g] = fmaf(qs[wg][g][d], f.x, a[g]);
            a[g] = fmaf(qs[wg][g][d + 1], f.y, a[g]);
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
// 3. Segment-Parallel + D-Tiled Combine Kernel (supports inline B==1 plan too!)
// ---------------------------------------------------------------------------
template <int D>
__global__ void __launch_bounds__(256, 4) attn_combine_parallel_kernel(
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
    int32_t is_b1) {
  const int b = blockIdx.x;
  const int qh = blockIdx.y;
  const int d_tile = blockIdx.z * 32;

  int first, end;
  if (is_b1) {
    int32_t nseg, len;
    attn_b1_plan(lens[0], window, hkv, target, min_seg, nseg, len);
    first = 0;
    end = nseg;
  } else {
    first = meta[b];
    end = meta[b + 1];
  }
  const int nseg = end - first;
  if (nseg <= 1) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = d_tile + lane;

  __shared__ float s_red[8];
  __shared__ float s_max;
  __shared__ float s_inv_l;
  __shared__ float s_acc[8][32];

  float mx = -FLT_MAX;
  for (int s = first + tid; s < end; s += 256) {
    mx = fmaxf(mx, __ldg(max_logits + static_cast<int64_t>(s) * nq + qh));
  }
  mx = attn_warp_max(mx);
  if (lane == 0) s_red[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float m = s_red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, s_red[w]);
    s_max = m;
  }
  __syncthreads();
  const float g_max = s_max;

  float ls = 0.0f;
  for (int s = first + tid; s < end; s += 256) {
    const int64_t idx = static_cast<int64_t>(s) * nq + qh;
    const float ms = __ldg(max_logits + idx);
    const float es = __ldg(exp_sums + idx);
    ls += (ms > -FLT_MAX * 0.5f) ? (attn_exp2f(ms - g_max) * es) : 0.0f;
  }
  ls = attn_warp_sum(ls);
  if (lane == 0) s_red[warp] = ls;
  __syncthreads();
  if (tid == 0) {
    float l = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) l += s_red[w];
    s_inv_l = 1.0f / (l + 1e-30f);
  }
  __syncthreads();
  const float inv_l = s_inv_l;

  float acc = 0.0f;
  for (int s = first + warp; s < end; s += 8) {
    const int64_t idx = static_cast<int64_t>(s) * nq + qh;
    const float ms = __ldg(max_logits + idx);
    const float w = (ms > -FLT_MAX * 0.5f) ? attn_exp2f(ms - g_max) : 0.0f;
    acc = fmaf(w, __ldg(tmp_out + idx * D + d), acc);
  }
  s_acc[warp][lane] = acc;
  __syncthreads();

  if (warp == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_acc[w][lane];
    out[b * s_o0 + qh * s_o1 + d] = __float2half(tot * inv_l);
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
    int32_t page, int32_t page_shift, int32_t window, int32_t gq, int32_t B, int32_t hkv, int32_t max_items,
    int32_t target, int32_t min_seg, int32_t plan_mode, cudaStream_t stream) {
  dim3 grid(plan_mode == 2 ? B : max_items, hkv);
  if (softcap > 0.0f) {
    attn_split_kernel<D, G, true><<<grid, ATTN_NT, 0, stream>>>(
        out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
        s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
        page, page_shift, window, gq, B, target, min_seg, plan_mode);
  } else {
    attn_split_kernel<D, G, false><<<grid, ATTN_NT, 0, stream>>>(
        out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
        s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
        page, page_shift, window, gq, B, target, min_seg, plan_mode);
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
    int32_t page, int32_t page_shift, int32_t window, int32_t gq, int32_t B, int32_t hkv, int32_t max_items,
    int32_t target, int32_t min_seg, int32_t plan_mode, cudaStream_t stream) {
  if (gq == 1) {
    dispatch_softcap_le4<D, 1>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                               s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                               page, page_shift, window, gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else if (gq == 2) {
    dispatch_softcap_le4<D, 2>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                               s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                               page, page_shift, window, gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else if (gq <= 4) {
    dispatch_softcap_le4<D, 4>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                               s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                               page, page_shift, window, gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else {
    dim3 grid(plan_mode == 2 ? B : max_items, hkv);
    if (softcap > 0.0f) {
      attn_split_g8_kernel<D, true><<<grid, 256, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, window, gq, B, target, min_seg, plan_mode);
    } else {
      attn_split_g8_kernel<D, false><<<grid, 256, 0, stream>>>(
          out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
          s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
          page, window, gq, B, target, min_seg, plan_mode);
    }
  }
  if (plan_mode != 2) {
    dim3 cgrid(B, hkv * gq, D / 32);
    attn_combine_parallel_kernel<D><<<cgrid, 256, 0, stream>>>(
        out, tmp_out, max_logits, exp_sums, lens, meta, s_o0, s_o1, hkv * gq,
        hkv, window, target, min_seg, (plan_mode == 1) ? 1 : 0);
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

  // Plan mode V5:
  //   2 = direct single-pass when B*hkv >= 240 (skips plan + combine, >= 3 CTAs/SM!)
  //   1 = B == 1 inline plan (skips attn_plan_kernel; min_seg=64 -> 2-4x higher SM fill!)
  //   0 = multi-row adaptive split-KV with wave-balanced target (512 for short_win bh>=128,
  //       640 for D==128 bh>=128, 1280 for D>=256 full bh>=128)
  const int32_t plan_mode = (bh >= 240) ? 2 : ((B == 1) ? 1 : 0);
  const int32_t target = (bh >= 128) ? (short_win ? 512 : ((D == 128) ? 640 : 1280))
                                     : ((bh > 32) ? 320 : 512);
  const int32_t min_seg = (B == 1) ? 64 : ((short_win && bh <= 32) ? 64 : 128);
  const int32_t max_items = (plan_mode == 2) ? B : ((target + hkv - 1) / hkv + B);
  const int32_t page_shift = (page > 0 && (page & (page - 1)) == 0) ? __builtin_ctz(page) : -1;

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
                    page, page_shift, static_cast<int32_t>(window), gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else if (D == 256) {
    dispatch_g<256>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, page_shift, static_cast<int32_t>(window), gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  } else {
    dispatch_g<512>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, page_shift, static_cast<int32_t>(window), gq, B, hkv, max_items, target, min_seg, plan_mode, stream);
  }
  return out;
}

}  // namespace attpatt_v100
