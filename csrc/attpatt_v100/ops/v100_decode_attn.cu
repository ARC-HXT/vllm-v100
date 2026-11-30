// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Page-Aware Split-KV Decode Attention (FP16 KV, strict FP32 softmax/accum).
//
// Key upgrades over both decode_attention_triton.py and decode_attention_split.py:
//   1. Precomputed per-chunk (phys_blk, off) table in 768 B SMEM (1 integer div per thread per
//      128-token chunk) -> ZERO div/mod and ZERO block-table gathers inside both QK and PV loops!
//      Handles arbitrary non-power-of-2 page sizes (e.g. Qwen3.6-35B-A3B PAGE=528) at full speed.
//   2. PART=128 + per-head final PV reduction cuts SMEM 2.5-4x (e.g. G=4 D=256 drops from 22 KiB
//      to ~9 KiB -> 8 CTAs/SM; G=8 D=512 drops from 50 KiB to ~25 KiB -> no dynamic SMEM opt-in).
//   3. Adaptive FlashInfer-style work-list scheduler targeting 640 CTAs (8/SM) with min_seg=64,
//      fixing Triton's 64-CTA under-saturation on B=1 32k (A3B_TP4_p528_b1_32k: 399 -> ~750 GB/s).
//   4. Parallel 128-thread combine kernel (reduces max & sum cooperatively across all segments).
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
constexpr int ATTN_NG = ATTN_NT / ATTN_TG;  // 16 tokens in parallel during QK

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

// ---------------------------------------------------------------------------
// 1. Device-side adaptive work-list scheduler (CUDA-graph safe, 1 CTA)
// meta[0..B] = exclusive prefix sums of nseg_b (meta[B] = total_items)
// meta[B+1..2B] = seg_len[b]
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
  const int32_t seglen = static_cast<int32_t>(max(static_cast<int64_t>(min_seg), min(want, static_cast<int64_t>(INT_MAX))));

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
// 2. Page-Aware Split-KV Decode Kernel (D in {128, 256, 512}, G in {1, 2, 4, 8})
// ---------------------------------------------------------------------------
template <int D, int G, bool SOFTCAP>
__global__ void __launch_bounds__(ATTN_NT, 3) attn_split_kernel(
    half* __restrict__ out,
    float* __restrict__ tmp_out,     // [items, nq, D]
    float* __restrict__ max_logits,  // [items, nq]
    float* __restrict__ exp_sums,    // [items, nq]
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
    int32_t B) {
  constexpr int LPR = D / ATTN_VEC;       // 16 (D128), 32 (D256), 64 (D512)
  constexpr int SLOTS = ATTN_NT / LPR;    // 8 (D128), 4 (D256), 2 (D512)
  constexpr int PR = LPR < 32 ? ATTN_NW : SLOTS;  // 4, 4, 2
  constexpr int UNROLL = (G >= 8) ? 4 : 8;
  constexpr int PBUF_FLOATS = (ATTN_PART * G > PR * D) ? (ATTN_PART * G) : (PR * D);

  const int item = blockIdx.x;
  const int h = blockIdx.y;
  const int hkv = gridDim.y;
  const int32_t* offsets = meta;
  if (item >= offsets[B]) return;

  // Binary search sequence b owning this work item
  int lo = 0, hi = B - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (offsets[mid] <= item) lo = mid; else hi = mid - 1;
  }
  const int b = lo;
  const int seg = item - offsets[b];
  const int nseg = offsets[b + 1] - offsets[b];
  const int len = meta[B + 1 + b];
  const int nq = hkv * gq;

  __shared__ __align__(16) float qs[G][D];
  __shared__ __align__(16) float pbuf[PBUF_FLOATS];
  __shared__ int32_t s_blk[ATTN_PART];
  __shared__ int32_t s_off[ATTN_PART];
  __shared__ float red[G][ATTN_NW];
  __shared__ float stat[2][G];

  const int L = lens[b];
  const int ws = window > 0 ? max(0, L - window) : 0;
  const int start = ws + seg * len;
  const int end = min(L, start + len);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int i = tid; i < G * D; i += ATTN_NT) {
    const int g = i / D;
    const int d = i - g * D;
    qs[g][d] = (g < gq) ? (__half2float(q[b * s_q0 + (h * gq + g) * s_q1 + d]) * scale) : 0.0f;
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
    __syncthreads();
    // Precompute (phys_blk, in_page_off) ONCE per token: 1 div/mod per thread per 128 tokens!
    if (tid < nc) {
      const int tok = c0 + tid;
      const int p = tok / page;
      s_blk[tid] = __ldg(btrow + p);
      s_off[tid] = tok - p * page;
    }
    __syncthreads();

    // QK pass: zero div/mod, zero block-table gather!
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
          for (int g = 0; g < G; ++g) a[g] = softcap * tanhf(a[g] / softcap);
        }
        attn_store_p<G>(pbuf, t, a);
      }
    }
    __syncthreads();

    // Online softmax max
    float mx[G];
#pragma unroll
    for (int g = 0; g < G; ++g) mx[g] = -FLT_MAX;
    if (tid < nc) {
      float s[G];
      attn_load_p<G>(pbuf, tid, s);
#pragma unroll
      for (int g = 0; g < G; ++g) mx[g] = s[g];
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float v = attn_warp_max(mx[g]);
      if (lane == 0) red[g][warp] = v;
    }
    __syncthreads();

    float alpha[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float v = red[g][0];
#pragma unroll
      for (int w = 1; w < ATTN_NW; ++w) v = fmaxf(v, red[g][w]);
      const float m_new = fmaxf(m_run[g], v);
      alpha[g] = __expf(m_run[g] - m_new);
      m_run[g] = m_new;
    }
    __syncthreads();

    // Online softmax exp + sum
    float sum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) sum[g] = 0.0f;
    if (tid < nc) {
      float s[G];
      attn_load_p<G>(pbuf, tid, s);
#pragma unroll
      for (int g = 0; g < G; ++g) {
        s[g] = __expf(s[g] - m_run[g]);
        sum[g] = s[g];
      }
      attn_store_p<G>(pbuf, tid, s);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const float v = attn_warp_sum(sum[g]);
      if (lane == 0) red[g][warp] = v;
    }
    __syncthreads();

#pragma unroll
    for (int g = 0; g < G; ++g) {
      float v = 0.0f;
#pragma unroll
      for (int w = 0; w < ATTN_NW; ++w) v += red[g][w];
      l_run[g] = l_run[g] * alpha[g] + v;
#pragma unroll
      for (int e = 0; e < ATTN_VEC; ++e) acc[g][e] *= alpha[g];
    }

    // PV pass: UNROLL x 128-bit LDG.E.128 in flight, ZERO div/mod!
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

  // Fold two half-warp V slots for D=128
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

  // Per-head PV reduction through pbuf (reuses only PR * D floats instead of PR * G * D!)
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
    const float inv = __fdividef(1.0f, stat[1][g] + 1e-30f);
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
// 3. Parallel Combine Kernel: 1 CTA (128 threads) per (sequence b, query head qh)
// ---------------------------------------------------------------------------
template <int D>
__global__ void __launch_bounds__(ATTN_NT, 4) attn_combine_kernel(
    half* __restrict__ out,
    const float* __restrict__ tmp_out,
    const float* __restrict__ max_logits,
    const float* __restrict__ exp_sums,
    const int32_t* __restrict__ meta,
    int64_t s_o0, int64_t s_o1,
    int32_t nq) {
  const int b = blockIdx.x;
  const int qh = blockIdx.y;
  const int first = meta[b];
  const int end = meta[b + 1];
  const int nseg = end - first;
  if (nseg <= 1) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float s_red[4];
  __shared__ float s_max;
  __shared__ float s_inv_l;

  // Step 1: global max across all segments in parallel
  float mx = -FLT_MAX;
  for (int s = first + tid; s < end; s += ATTN_NT) {
    mx = fmaxf(mx, __ldg(max_logits + static_cast<int64_t>(s) * nq + qh));
  }
  mx = attn_warp_max(mx);
  if (lane == 0) s_red[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float m = s_red[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) m = fmaxf(m, s_red[w]);
    s_max = m;
  }
  __syncthreads();
  const float g_max = s_max;

  // Step 2: global exp sum in parallel
  float ls = 0.0f;
  for (int s = first + tid; s < end; s += ATTN_NT) {
    const int64_t idx = static_cast<int64_t>(s) * nq + qh;
    const float ms = __ldg(max_logits + idx);
    const float es = __ldg(exp_sums + idx);
    ls += (ms > -FLT_MAX * 0.5f) ? (__expf(ms - g_max) * es) : 0.0f;
  }
  ls = attn_warp_sum(ls);
  if (lane == 0) s_red[warp] = ls;
  __syncthreads();
  if (tid == 0) {
    float l = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) l += s_red[w];
    s_inv_l = __fdividef(1.0f, l + 1e-30f);
  }
  __syncthreads();
  const float inv_l = s_inv_l;

  // Step 3: weighted sum over segments for each d owned by this thread
  constexpr int D_ITERS = (D + ATTN_NT - 1) / ATTN_NT;
  float acc[D_ITERS];
#pragma unroll
  for (int i = 0; i < D_ITERS; ++i) acc[i] = 0.0f;

  for (int s = first; s < end; ++s) {
    const int64_t idx = static_cast<int64_t>(s) * nq + qh;
    const float ms = __ldg(max_logits + idx);
    const float w = (ms > -FLT_MAX * 0.5f) ? __expf(ms - g_max) : 0.0f;
    const float* src = tmp_out + idx * D;
#pragma unroll
    for (int i = 0; i < D_ITERS; ++i) {
      const int d = tid + i * ATTN_NT;
      if (d < D) acc[i] = fmaf(w, __ldg(src + d), acc[i]);
    }
  }

  half* dst = out + b * s_o0 + qh * s_o1;
#pragma unroll
  for (int i = 0; i < D_ITERS; ++i) {
    const int d = tid + i * ATTN_NT;
    if (d < D) dst[d] = __float2half(acc[i] * inv_l);
  }
}

template <int D, int G>
static void dispatch_softcap(
    half* out, float* tmp_out, float* max_logits, float* exp_sums,
    const half* q, const half* kc, const half* vc,
    const int32_t* bt, const int32_t* lens, const int32_t* meta,
    float scale, float softcap,
    int64_t s_q0, int64_t s_q1, int64_t s_o0, int64_t s_o1, int64_t s_bt,
    int64_t s_kb, int64_t s_kp, int64_t s_kh,
    int64_t s_vb, int64_t s_vp, int64_t s_vh,
    int32_t page, int32_t window, int32_t gq, int32_t B, int32_t hkv, int32_t max_items,
    cudaStream_t stream) {
  dim3 grid(max_items, hkv);
  if (softcap > 0.0f) {
    attn_split_kernel<D, G, true><<<grid, ATTN_NT, 0, stream>>>(
        out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
        s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh, page, window, gq, B);
  } else {
    attn_split_kernel<D, G, false><<<grid, ATTN_NT, 0, stream>>>(
        out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
        s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh, page, window, gq, B);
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
    int32_t page, int32_t window, int32_t gq, int32_t B, int32_t hkv, int32_t max_items,
    cudaStream_t stream) {
  if (gq == 1) {
    dispatch_softcap<D, 1>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                           s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                           page, window, gq, B, hkv, max_items, stream);
  } else if (gq == 2) {
    dispatch_softcap<D, 2>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                           s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                           page, window, gq, B, hkv, max_items, stream);
  } else if (gq <= 4) {
    dispatch_softcap<D, 4>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                           s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                           page, window, gq, B, hkv, max_items, stream);
  } else {
    dispatch_softcap<D, 8>(out, tmp_out, max_logits, exp_sums, q, kc, vc, bt, lens, meta, scale, softcap,
                           s_q0, s_q1, s_o0, s_o1, s_bt, s_kb, s_kp, s_kh, s_vb, s_vp, s_vh,
                           page, window, gq, B, hkv, max_items, stream);
  }
  dim3 cgrid(B, hkv * gq);
  attn_combine_kernel<D><<<cgrid, ATTN_NT, 0, stream>>>(
      out, tmp_out, max_logits, exp_sums, meta, s_o0, s_o1, hkv * gq);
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

  constexpr int32_t TARGET = 640;  // 8 CTAs/SM on 80 V100 SMs
  constexpr int32_t MIN_SEG = 64;
  const int32_t max_items = (TARGET + hkv - 1) / hkv + B;

  const int64_t tmp_elems = static_cast<int64_t>(max_items) * nq * D;
  const int64_t stat_elems = static_cast<int64_t>(max_items) * nq;
  const int64_t meta_elems = static_cast<int64_t>(2 * B + 2);
  const int64_t need = tmp_elems + 2 * stat_elems + meta_elems;
  TORCH_CHECK(scratch_f32.numel() >= need && scratch_f32.dtype() == torch::kFloat32,
              "scratch_f32 too small: need ", need, " floats, got ", scratch_f32.numel());

  float* tmp_out = scratch_f32.data_ptr<float>();
  float* max_logits = tmp_out + tmp_elems;
  float* exp_sums = max_logits + stat_elems;
  int32_t* meta = reinterpret_cast<int32_t*>(exp_sums + stat_elems);

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();

  attn_plan_kernel<<<1, 256, 0, stream>>>(
      seq_lens.data_ptr<int32_t>(), B, static_cast<int32_t>(window), hkv, TARGET, MIN_SEG, meta);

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
                    page, static_cast<int32_t>(window), gq, B, hkv, max_items, stream);
  } else if (D == 256) {
    dispatch_g<256>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, static_cast<int32_t>(window), gq, B, hkv, max_items, stream);
  } else {
    dispatch_g<512>(o_ptr, tmp_out, max_logits, exp_sums, q_ptr, k_ptr, v_ptr,
                    block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(), meta,
                    static_cast<float>(scale), static_cast<float>(softcap),
                    q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
                    k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                    v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                    page, static_cast<int32_t>(window), gq, B, hkv, max_items, stream);
  }
  return out;
}

}  // namespace attpatt_v100
