// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) V5 Zero-Padding FP16 Fused MoE + Expert Parallelism (EP) Kernels
// (Decode + Prefill M=1..32768, native expert_map, strict FP32 accumulation, bitwise deterministic).
//
// Regimes:
//   1. M == 1 or (M <= 4 && E_local >= 32): Double-Warp Fused 2-Kernel Path (0 grouping, 0 cache3,
//      0 moe_sum). Under EP, remote slots (expert_map[e] < 0) exit immediately in 3 cycles!
//   2. M = 5..32: Zero-SMEM FMA Stage 1 (92% HBM) + High-Occ Coalesced Stage 2 + EP-aware moe_sum.
//   3. M >= 33 & avg_tok_per_expert < 24: Volta HMMA.884 WMMA Fused MoE (BM=16, BN_HALF=32 / BN_OUT=64),
//      fused gate+up+SiLU*mul, native EP compaction (zero cache3.zero_(), EPx less moe_sum traffic).
//   4. Prefill / High-Batch (avg_tok_per_expert >= 24, up to M=32768, TP & EP):
//      Zero-contention multi-CTA histogram + flat MoETileDesc (CTA_M=64) load-balanced scheduler +
//      Volta HMMA.884 BM=64, BN_HALF=64 (W13+in-register SiLU*mul) & BM=64, BN_OUT=128 (W2) kernels!
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

namespace attpatt_v100 {

using namespace nvcuda;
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
//    2 warps per output row split K in half -> 2x active warps/SM on M=1..4!
//    Under EP, remote slots exit immediately before any weight load!
// ---------------------------------------------------------------------------
// Grid: (ceil(N / 2), M * topk), Block: 128 threads (4 warps = 2 rows x 2 K-halves).
__global__ void __launch_bounds__(128, 8) moe_smallm_w1_silu_kernel(
    const half* __restrict__ x,              // [M, K]
    const half* __restrict__ w1,             // [E_local, 2*N, K]
    half* __restrict__ inter,                // [M*topk, N]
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
  const int warp = threadIdx.x >> 5;   // 0..3
  const int lane = threadIdx.x & 31;
  const int row_local = warp >> 1;     // 0 or 1
  const int khalf = warp & 1;          // 0 or 1
  const int nr = blockIdx.x * 2 + row_local;

  __shared__ float s_g[2][2];
  __shared__ float s_u[2][2];

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  if (nr < N) {
    const int k_vecs = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(tok) * K);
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
      g_acc += dot8_fp16_fp32(xv0, wg0) + dot8_fp16_fp32(xv1, wg1);
      u_acc += dot8_fp16_fp32(xv0, wu0) + dot8_fp16_fp32(xv1, wu1);
    }
    if (kv < k_vecs) {
      const uint4 xv0 = __ldg(x_u4 + kv);
      const uint4 wg0 = __ldg(wg_row + kv);
      const uint4 wu0 = __ldg(wu_row + kv);
      g_acc += dot8_fp16_fp32(xv0, wg0);
      u_acc += dot8_fp16_fp32(xv0, wu0);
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
    const float g = s_g[row_local][0] + s_g[row_local][1];
    const float u = s_u[row_local][0] + s_u[row_local][1];
    const float silu = g / (1.0f + expf(-g));
    inter[static_cast<int64_t>(pair) * N + nr] = __float2half(silu * u);
  }
}

// Fused w2 + topk_weights + deterministic FP32 sum across topk -> out[M, K]
// Grid: (ceil(K / 4), M), Block: 128 threads (4 warps = 4 K rows).
template <bool HAS_EMAP>
__global__ void __launch_bounds__(128, 8) moe_smallm_w2_sum_kernel(
    const half* __restrict__ inter,          // [M*topk, N]
    const half* __restrict__ w2,             // [E_local, K, N]
    const float* __restrict__ topk_weights,  // [M*topk]
    const int32_t* __restrict__ topk_ids,    // [M*topk]
    const int32_t* __restrict__ expert_map,  // [E_global] or nullptr
    half* __restrict__ out,                  // [M, K]
    int32_t N,
    int32_t K,
    int32_t topk,
    int32_t E_global,
    int32_t E_local) {
  const int m = blockIdx.y;
  const int warp = threadIdx.x >> 5;   // 0..3 -> 1 K row per warp
  const int lane = threadIdx.x & 31;
  const int half_id = lane >> 4;       // 0 or 1 (splits topk slots)
  const int hlane = lane & 15;         // 0..15 along N
  const int kr = blockIdx.x * 4 + warp;
  if (kr >= K) return;

  const int n_vecs = N >> 3;
  const int p_base = m * topk;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2);

  float acc = 0.0f;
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
    out[static_cast<int64_t>(m) * K + kr] = __float2half(total);
  }
}

// ---------------------------------------------------------------------------
// 2. Parallel 256-thread grouping kernel (CUDA-graph safe, E_local <= 512, EP-aware)
// ---------------------------------------------------------------------------
template <int MAX_E>
__global__ void __launch_bounds__(256) moe_group_tokens_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_ptr,
    int32_t* __restrict__ sorted_pairs,
    int32_t total_pairs,
    int32_t E_global,
    int32_t E_local) {
  __shared__ int32_t counts[MAX_E];
  __shared__ int32_t write_pos[MAX_E];
  __shared__ int32_t warp_pair_tot[8];
  __shared__ int32_t warp_act_tot[8];
  __shared__ int32_t carry_pair;
  __shared__ int32_t carry_act;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int e = tid; e < E_local; e += 256) counts[e] = 0;
  if (tid == 0) {
    carry_pair = 0;
    carry_act = 0;
  }
  __syncthreads();

  for (int p = tid; p < total_pairs; p += 256) {
    const int32_t e = map_expert(__ldg(topk_ids + p), expert_map, E_global, E_local);
    if (e >= 0) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  for (int base = 0; base < E_local; base += 256) {
    const int e = base + tid;
    const int32_t c = (e < E_local) ? counts[e] : 0;
    const int32_t is_act = (c > 0) ? 1 : 0;

    int32_t sp = c;
    int32_t sa = is_act;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t yp = __shfl_up_sync(0xffffffffu, sp, o);
      const int32_t ya = __shfl_up_sync(0xffffffffu, sa, o);
      if (lane >= o) { sp += yp; sa += ya; }
    }
    if (lane == 31) {
      warp_pair_tot[warp] = sp;
      warp_act_tot[warp] = sa;
    }
    __syncthreads();

    int32_t bp = carry_pair;
    int32_t ba = carry_act;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) { bp += warp_pair_tot[w]; ba += warp_act_tot[w]; }
    }

    if (e < E_local) {
      const int32_t excl_p = bp + sp - c;
      write_pos[e] = excl_p;
      if (is_act) {
        const int32_t excl_a = ba + sa - 1;
        active_experts[excl_a] = e;
        active_offsets[excl_a] = excl_p;
      }
    }
    __syncthreads();
    if (tid == 255) {
      carry_pair = bp + sp;
      carry_act = ba + sa;
    }
    __syncthreads();
  }

  if (tid == 0) {
    active_offsets[carry_act] = carry_pair;
    num_active_ptr[0] = carry_act;
  }

  for (int p = tid; p < total_pairs; p += 256) {
    const int32_t e = map_expert(__ldg(topk_ids + p), expert_map, E_global, E_local);
    if (e >= 0) {
      const int32_t dst = atomicAdd(&write_pos[e], 1);
      sorted_pairs[dst] = p;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. M = 5..32 Zero-SMEM FMA Stage 1 (92.4% DRAM measured!) & High-Occ Coalesced Stage 2
// ---------------------------------------------------------------------------
template <int TM, int NW, int UNROLL_K>
__global__ void __launch_bounds__(NW * WARP_SIZE, 4) moe_w1_silu_nosync_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w1,
    half* __restrict__ inter,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K,
    int32_t topk) {
  const int act_id = blockIdx.y;
  if (act_id >= __ldg(num_active_ptr)) return;

  const int32_t e = __ldg(active_experts + act_id);
  const int32_t p_start = __ldg(active_offsets + act_id);
  const int32_t p_end = __ldg(active_offsets + act_id + 1);
  const int32_t cnt = p_end - p_start;
  if (cnt <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nr = blockIdx.x * NW + warp;
  if (nr >= N) return;

  const int k_vecs = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* wg_row = reinterpret_cast<const uint4*>(
      w1 + (static_cast<int64_t>(e) * (2LL * N) + nr) * K);
  const uint4* wu_row = wg_row + static_cast<int64_t>(N) * k_vecs;

  for (int c0 = 0; c0 < cnt; c0 += TM) {
    const int tc = min(TM, cnt - c0);
    int32_t pairs[TM];
    int32_t toks[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < tc) {
        const int32_t p = __ldg(sorted_pairs + p_start + c0 + m);
        pairs[m] = p;
        toks[m] = p / topk;
      } else {
        pairs[m] = 0;
        toks[m] = 0;
      }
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
        if (m < tc) {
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
        if (m < tc) {
          const uint4 xv0 = __ldg(x_u4 + static_cast<int64_t>(toks[m]) * k_vecs + kv);
          g_acc[m] += dot8_fp16_fp32(xv0, wg0);
          u_acc[m] += dot8_fp16_fp32(xv0, wu0);
        }
      }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < tc) {
        const float g = warp_reduce_sum(g_acc[m]);
        const float u = warp_reduce_sum(u_acc[m]);
        if (lane == 0) {
          const float silu = g / (1.0f + expf(-g));
          inter[static_cast<int64_t>(pairs[m]) * N + nr] = __float2half(silu * u);
        }
      }
    }
  }
}

template <int TM, int NHW, int RPT>
__global__ void __launch_bounds__(NHW * 16, 6) moe_w2_coalesced_kernel(
    const half* __restrict__ inter,
    const half* __restrict__ w2,
    const float* __restrict__ topk_weights,
    half* __restrict__ cache3,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K) {
  constexpr int K_TILE = NHW * RPT;
  const int act_id = blockIdx.y;
  if (act_id >= __ldg(num_active_ptr)) return;

  const int32_t e = __ldg(active_experts + act_id);
  const int32_t p_start = __ldg(active_offsets + act_id);
  const int32_t p_end = __ldg(active_offsets + act_id + 1);
  const int32_t cnt = p_end - p_start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int hlane = tid & 15;
  const int k_block = blockIdx.x * K_TILE;
  const int k_base = k_block + hw * RPT;

  __shared__ __align__(16) half s_out[TM][K_TILE];

  const int n_vecs = N >> 3;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  const uint4* w2_e = reinterpret_cast<const uint4*>(w2 + static_cast<int64_t>(e) * K * N);

  for (int c0 = 0; c0 < cnt; c0 += TM) {
    const int tc = min(TM, cnt - c0);
    int32_t pairs[TM];
    float tws[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < tc) {
        const int32_t p = __ldg(sorted_pairs + p_start + c0 + m);
        pairs[m] = p;
        tws[m] = __ldg(topk_weights + p);
      } else {
        pairs[m] = 0;
        tws[m] = 0.0f;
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
        wv[r] = (kr < K) ? __ldg(w2_e + static_cast<int64_t>(kr) * n_vecs + nv) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < tc) {
          const uint4 iv = __ldg(inter_u4 + static_cast<int64_t>(pairs[m]) * n_vecs + nv);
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
        if (m < tc) {
          const float val = halfwarp_reduce_sum(acc[r][m]);
          if (hlane == 0) s_out[m][local_k] = __float2half(val * tws[m]);
        }
      }
    }
    __syncthreads();

    constexpr int VECS_PER_TOK = K_TILE >> 3;
    const int total_stores = tc * VECS_PER_TOK;
    if (k_block + K_TILE <= K) {
      if (tid < total_stores) {
        const int m = tid / VECS_PER_TOK;
        const int v = tid - m * VECS_PER_TOK;
        const uint4 pack = reinterpret_cast<const uint4*>(&s_out[m][v * 8])[0];
        reinterpret_cast<uint4*>(cache3 + static_cast<int64_t>(pairs[m]) * K + k_block)[v] = pack;
      }
    } else {
      for (int idx = tid; idx < tc * K_TILE; idx += NHW * 16) {
        const int m = idx / K_TILE;
        const int lk = idx - m * K_TILE;
        if (k_block + lk < K) cache3[static_cast<int64_t>(pairs[m]) * K + k_block + lk] = s_out[m][lk];
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 4. Regime 3: Low/Medium-avg_tok/expert Volta WMMA (HMMA.884) Fused MoE (BM=16)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4) moe_wmma_w1_silu_kernel(
    const half* __restrict__ x,          // [M, K]
    const half* __restrict__ w1,         // [E_local, 2*N, K]
    half* __restrict__ inter,            // [M*topk, N]
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K,
    int32_t topk) {
  constexpr int BM = 16;
  constexpr int BN_HALF = 32;  // 32 gate + 32 up = 64 rows
  constexpr int BK = 64;
  constexpr int BK_PAD = 72;   // 144 B, bank-conflict free

  const int act_id = blockIdx.y;
  if (act_id >= __ldg(num_active_ptr)) return;

  const int32_t e = __ldg(active_experts + act_id);
  const int32_t p_start = __ldg(active_offsets + act_id);
  const int32_t p_end = __ldg(active_offsets + act_id + 1);
  const int32_t cnt = p_end - p_start;
  if (cnt <= 0) return;

  const int n0 = blockIdx.x * BN_HALF;
  if (n0 >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..3

  __shared__ __align__(16) union {
    struct {
      half A[BM][BK_PAD];
      half B[64][BK_PAD];
    } ab;
    float C[BM][64];  // [16][0..31] = gate, [16][32..63] = up
  } smem;
  __shared__ int32_t s_pair[BM];
  __shared__ int32_t s_tok[BM];

  const int k_vecs = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* w1_e = reinterpret_cast<const uint4*>(w1 + static_cast<int64_t>(e) * (2LL * N) * K);

  for (int c0 = 0; c0 < cnt; c0 += BM) {
    const int tc = min(BM, cnt - c0);
    if (tid < tc) {
      const int32_t p = __ldg(sorted_pairs + p_start + c0 + tid);
      s_pair[tid] = p;
      s_tok[tid] = p / topk;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    {
      const int ar = tid >> 3;
      const int ac = tid & 7;
      const uint4 aval = (ar < tc && (ac << 3) < K)
                             ? __ldg(x_u4 + static_cast<int64_t>(s_tok[ar]) * k_vecs + ac)
                             : make_uint4(0, 0, 0, 0);
      reinterpret_cast<uint4*>(&smem.ab.A[ar][ac * 8])[0] = aval;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int idx = tid + t * 128;
        const int br = idx >> 3;
        const int bc = idx & 7;
        const int nr = n0 + (br & 31);
        const int row_w = (br < 32) ? nr : (N + nr);
        const uint4 bval = (nr < N && (bc << 3) < K)
                               ? __ldg(w1_e + static_cast<int64_t>(row_w) * k_vecs + bc)
                               : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&smem.ab.B[br][bc * 8])[0] = bval;
      }
    }
    __syncthreads();

    for (int k = 0; k < K; k += BK) {
      const int next_k = k + BK;
      uint4 reg_a = make_uint4(0, 0, 0, 0);
      uint4 reg_b[4];
      if (next_k < K) {
        const int kv_base = next_k >> 3;
        const int ar = tid >> 3;
        const int ac = tid & 7;
        if (ar < tc && ((kv_base + ac) << 3) < K) {
          reg_a = __ldg(x_u4 + static_cast<int64_t>(s_tok[ar]) * k_vecs + kv_base + ac);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int idx = tid + t * 128;
          const int br = idx >> 3;
          const int bc = idx & 7;
          const int nr = n0 + (br & 31);
          const int row_w = (br < 32) ? nr : (N + nr);
          reg_b[t] = (nr < N && ((kv_base + bc) << 3) < K)
                         ? __ldg(w1_e + static_cast<int64_t>(row_w) * k_vecs + kv_base + bc)
                         : make_uint4(0, 0, 0, 0);
        }
      }

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &smem.ab.A[0][ks * 16], BK_PAD);
        wmma::load_matrix_sync(fb, &smem.ab.B[warp * 16][ks * 16], BK_PAD);
        wmma::mma_sync(acc, fa, fb, acc);
      }

      if (next_k < K) {
        __syncthreads();
        const int ar = tid >> 3;
        const int ac = tid & 7;
        reinterpret_cast<uint4*>(&smem.ab.A[ar][ac * 8])[0] = reg_a;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int idx = tid + t * 128;
          const int br = idx >> 3;
          const int bc = idx & 7;
          reinterpret_cast<uint4*>(&smem.ab.B[br][bc * 8])[0] = reg_b[t];
        }
        __syncthreads();
      }
    }

    __syncthreads();
    wmma::store_matrix_sync(&smem.C[0][warp * 16], acc, 64, wmma::mem_row_major);
    __syncthreads();

    for (int idx = tid; idx < tc * BN_HALF; idx += 128) {
      const int m = idx >> 5;
      const int ln = idx & 31;
      const int gn = n0 + ln;
      if (gn < N) {
        const float g = smem.C[m][ln];
        const float u = smem.C[m][32 + ln];
        const float silu = g / (1.0f + expf(-g));
        inter[static_cast<int64_t>(s_pair[m]) * N + gn] = __float2half(silu * u);
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(128, 4) moe_wmma_w2_kernel(
    const half* __restrict__ inter,          // [M*topk, N]
    const half* __restrict__ w2,             // [E_local, K, N]
    const float* __restrict__ topk_weights,  // [M*topk]
    half* __restrict__ cache3,               // [M*topk, K]
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K) {
  constexpr int BM = 16;
  constexpr int BN_OUT = 64;
  constexpr int BK_IN = 64;
  constexpr int BK_PAD = 72;

  const int act_id = blockIdx.y;
  if (act_id >= __ldg(num_active_ptr)) return;

  const int32_t e = __ldg(active_experts + act_id);
  const int32_t p_start = __ldg(active_offsets + act_id);
  const int32_t p_end = __ldg(active_offsets + act_id + 1);
  const int32_t cnt = p_end - p_start;
  if (cnt <= 0) return;

  const int k0 = blockIdx.x * BN_OUT;
  if (k0 >= K) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;

  __shared__ __align__(16) union {
    struct {
      half A[BM][BK_PAD];
      half B[BN_OUT][BK_PAD];
    } ab;
    float C[BM][BN_OUT];
  } smem;
  __shared__ int32_t s_pair[BM];
  __shared__ float s_tw[BM];

  const int n_vecs = N >> 3;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  const uint4* w2_e = reinterpret_cast<const uint4*>(w2 + static_cast<int64_t>(e) * K * N);

  for (int c0 = 0; c0 < cnt; c0 += BM) {
    const int tc = min(BM, cnt - c0);
    if (tid < tc) {
      const int32_t p = __ldg(sorted_pairs + p_start + c0 + tid);
      s_pair[tid] = p;
      s_tw[tid] = __ldg(topk_weights + p);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    {
      const int ar = tid >> 3;
      const int ac = tid & 7;
      const uint4 aval = (ar < tc && (ac << 3) < N)
                             ? __ldg(inter_u4 + static_cast<int64_t>(s_pair[ar]) * n_vecs + ac)
                             : make_uint4(0, 0, 0, 0);
      reinterpret_cast<uint4*>(&smem.ab.A[ar][ac * 8])[0] = aval;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int idx = tid + t * 128;
        const int br = idx >> 3;
        const int bc = idx & 7;
        const int kr = k0 + br;
        const uint4 bval = (kr < K && (bc << 3) < N)
                               ? __ldg(w2_e + static_cast<int64_t>(kr) * n_vecs + bc)
                               : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&smem.ab.B[br][bc * 8])[0] = bval;
      }
    }
    __syncthreads();

    for (int n = 0; n < N; n += BK_IN) {
      const int next_n = n + BK_IN;
      uint4 reg_a = make_uint4(0, 0, 0, 0);
      uint4 reg_b[4];
      if (next_n < N) {
        const int nv_base = next_n >> 3;
        const int ar = tid >> 3;
        const int ac = tid & 7;
        if (ar < tc && ((nv_base + ac) << 3) < N) {
          reg_a = __ldg(inter_u4 + static_cast<int64_t>(s_pair[ar]) * n_vecs + nv_base + ac);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int idx = tid + t * 128;
          const int br = idx >> 3;
          const int bc = idx & 7;
          const int kr = k0 + br;
          reg_b[t] = (kr < K && ((nv_base + bc) << 3) < N)
                         ? __ldg(w2_e + static_cast<int64_t>(kr) * n_vecs + nv_base + bc)
                         : make_uint4(0, 0, 0, 0);
        }
      }

#pragma unroll
      for (int ns = 0; ns < 4; ++ns) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &smem.ab.A[0][ns * 16], BK_PAD);
        wmma::load_matrix_sync(fb, &smem.ab.B[warp * 16][ns * 16], BK_PAD);
        wmma::mma_sync(acc, fa, fb, acc);
      }

      if (next_n < N) {
        __syncthreads();
        const int ar = tid >> 3;
        const int ac = tid & 7;
        reinterpret_cast<uint4*>(&smem.ab.A[ar][ac * 8])[0] = reg_a;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int idx = tid + t * 128;
          const int br = idx >> 3;
          const int bc = idx & 7;
          reinterpret_cast<uint4*>(&smem.ab.B[br][bc * 8])[0] = reg_b[t];
        }
        __syncthreads();
      }
    }

    __syncthreads();
    wmma::store_matrix_sync(&smem.C[0][warp * 16], acc, BN_OUT, wmma::mem_row_major);
    __syncthreads();

    if (k0 + BN_OUT <= K) {
      if (tid < tc * 8) {
        const int m = tid >> 3;
        const int v = tid & 7;
        const float tw = s_tw[m];
        const float* src = &smem.C[m][v * 8];
        uint4 pack;
        half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h2[i] = __floats2half2_rn(src[2 * i] * tw, src[2 * i + 1] * tw);
        }
        reinterpret_cast<uint4*>(cache3 + static_cast<int64_t>(s_pair[m]) * K + k0)[v] = pack;
      }
    } else {
      for (int idx = tid; idx < tc * BN_OUT; idx += 128) {
        const int m = idx >> 6;
        const int lk = idx & 63;
        if (k0 + lk < K) {
          cache3[static_cast<int64_t>(s_pair[m]) * K + k0 + lk] = __float2half(smem.C[m][lk] * s_tw[m]);
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 5. Regime 4: MoE Prefill / High-Batch (TP & EP, up to M=32768)
//    Zero-contention multi-CTA histogram + flat CTA_M=64 tile scheduler +
//    Volta HMMA.884 BM=64, BN_HALF=64 (W13+in-register SiLU*mul) & BM=64, BN_OUT=128 (W2)
// ---------------------------------------------------------------------------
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

template <int MAX_E, int CTA_M>
__global__ void __launch_bounds__(256) moe_prefill_scan_tiles_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_write_pos,
    int32_t* __restrict__ num_tiles_ptr,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t E_local) {
  __shared__ int32_t warp_pair_tot[8];
  __shared__ int32_t warp_tile_tot[8];
  __shared__ int32_t carry_pair;
  __shared__ int32_t carry_tile;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    carry_pair = 0;
    carry_tile = 0;
  }
  __syncthreads();

  for (int base = 0; base < E_local; base += 256) {
    const int e = base + tid;
    const int32_t c = (e < E_local) ? expert_counts[e] : 0;
    const int32_t nt = (c > 0) ? ((c + CTA_M - 1) / CTA_M) : 0;

    int32_t sp = c;
    int32_t st = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t yp = __shfl_up_sync(0xffffffffu, sp, o);
      const int32_t yt = __shfl_up_sync(0xffffffffu, st, o);
      if (lane >= o) { sp += yp; st += yt; }
    }
    if (lane == 31) {
      warp_pair_tot[warp] = sp;
      warp_tile_tot[warp] = st;
    }
    __syncthreads();

    int32_t bp = carry_pair;
    int32_t bt = carry_tile;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) { bp += warp_pair_tot[w]; bt += warp_tile_tot[w]; }
    }

    if (e < E_local) {
      const int32_t excl_p = bp + sp - c;
      const int32_t excl_t = bt + st - nt;
      expert_offsets[e] = excl_p;
      expert_write_pos[e] = excl_p;
      for (int k = 0; k < nt; ++k) {
        const int32_t tidx = excl_t + k;
        const int32_t rem = c - k * CTA_M;
        tile_expert[tidx] = e;
        tile_start[tidx] = excl_p + k * CTA_M;
        tile_count[tidx] = (rem < CTA_M) ? rem : CTA_M;
      }
    }
    __syncthreads();
    if (tid == 255) {
      carry_pair = bp + sp;
      carry_tile = bt + st;
    }
    __syncthreads();
  }

  if (tid == 0) {
    expert_offsets[E_local] = carry_pair;
    num_tiles_ptr[0] = carry_tile;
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

// Prefill Stage 1: BM in {32, 64}, BN_HALF=64 (64 gate + 64 up), BK=64,
// NT = (BM/16)*2*32 (128 for BM=32, 256 for BM=64), in-register fused SiLU(gate)*up,
// ping-pong fb0/fb1 SMEM overlap (0 spills!).
template <int BM>
__global__ void __launch_bounds__((BM / 16) * 64, (BM == 32 ? 3 : 2)) moe_prefill_w13_silu_kernel(
    const half* __restrict__ x,          // [M, K]
    const half* __restrict__ w1,         // [E_local, 2*N, K]
    half* __restrict__ inter,            // [M*topk, N]
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K,
    int32_t topk) {
  constexpr int NT = (BM / 16) * 64;
  constexpr int BN_HALF = 64;
  constexpr int BK = 64;
  constexpr int BK_PAD = 72;
  constexpr int A_ITERS = (BM * 8) / NT;     // 2 for both BM=32 & BM=64
  constexpr int B_ITERS = (128 * 8) / NT;    // 8 for BM=32, 4 for BM=64

  const int n0 = blockIdx.x * BN_HALF;
  if (n0 >= N) return;

  const int num_tiles = __ldg(num_tiles_ptr);
  if (blockIdx.y >= num_tiles) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int wm = warp >> 1;    // 0..1 (BM=32) or 0..3 (BM=64)
  const int wn = warp & 1;     // 0..1 (2 N-warps x 32 = 64)

  __shared__ __align__(16) union {
    struct {
      half A[BM][BK_PAD];
      half B[128][BK_PAD];      // 0..63 gate, 64..127 up
    } ab;
    float C[BM][68];            // fused SiLU*up
  } smem;
  __shared__ int32_t s_pair[BM];
  __shared__ int32_t s_tok[BM];

  const int k_vecs = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  for (int t = blockIdx.y; t < num_tiles; t += gridDim.y) {
    const int32_t e = __ldg(tile_expert + t);
    const int32_t p_start = __ldg(tile_start + t);
    const int32_t tc = __ldg(tile_count + t);
    if (tc <= 0) continue;

    if (tid < tc) {
      const int32_t p = __ldg(sorted_pairs + p_start + tid);
      s_pair[tid] = p;
      s_tok[tid] = p / topk;
    }
    __syncthreads();

    const uint4* w1_e = reinterpret_cast<const uint4*>(w1 + static_cast<int64_t>(e) * (2LL * N) * K);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_u[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::fill_fragment(acc_g[j], 0.0f);
      wmma::fill_fragment(acc_u[j], 0.0f);
    }

    // Prologue load k = 0
    {
#pragma unroll
      for (int it = 0; it < A_ITERS; ++it) {
        const int idx = tid + it * NT;
        const int ar = idx >> 3;
        const int ac = idx & 7;
        const uint4 aval = (ar < tc && (ac << 3) < K)
                               ? __ldg(x_u4 + static_cast<int64_t>(s_tok[ar]) * k_vecs + ac)
                               : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&smem.ab.A[ar][ac * 8])[0] = aval;
      }
#pragma unroll
      for (int it = 0; it < B_ITERS; ++it) {
        const int idx = tid + it * NT;
        const int br = idx >> 3;
        const int bc = idx & 7;
        const int nr = n0 + (br & 63);
        const int row_w = (br < 64) ? nr : (N + nr);
        const uint4 bval = (nr < N && (bc << 3) < K)
                               ? __ldg(w1_e + static_cast<int64_t>(row_w) * k_vecs + bc)
                               : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&smem.ab.B[br][bc * 8])[0] = bval;
      }
    }
    __syncthreads();

    for (int k = 0; k < K; k += BK) {
      const int next_k = k + BK;
      uint4 reg_a[A_ITERS];
      uint4 reg_b[B_ITERS];
      if (next_k < K) {
        const int kv_base = next_k >> 3;
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
          const int idx = tid + it * NT;
          const int ar = idx >> 3;
          const int ac = idx & 7;
          reg_a[it] = (ar < tc && ((kv_base + ac) << 3) < K)
                          ? __ldg(x_u4 + static_cast<int64_t>(s_tok[ar]) * k_vecs + kv_base + ac)
                          : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
          const int idx = tid + it * NT;
          const int br = idx >> 3;
          const int bc = idx & 7;
          const int nr = n0 + (br & 63);
          const int row_w = (br < 64) ? nr : (N + nr);
          reg_b[it] = (nr < N && ((kv_base + bc) << 3) < K)
                          ? __ldg(w1_e + static_cast<int64_t>(row_w) * k_vecs + kv_base + bc)
                          : make_uint4(0, 0, 0, 0);
        }
      }

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0, fb1;
        wmma::load_matrix_sync(fa, &smem.ab.A[wm * 16][ks * 16], BK_PAD);
        wmma::load_matrix_sync(fb0, &smem.ab.B[wn * 32][ks * 16], BK_PAD);
        wmma::load_matrix_sync(fb1, &smem.ab.B[wn * 32 + 16][ks * 16], BK_PAD);
        wmma::mma_sync(acc_g[0], fa, fb0, acc_g[0]);
        wmma::load_matrix_sync(fb0, &smem.ab.B[64 + wn * 32][ks * 16], BK_PAD);
        wmma::mma_sync(acc_g[1], fa, fb1, acc_g[1]);
        wmma::load_matrix_sync(fb1, &smem.ab.B[64 + wn * 32 + 16][ks * 16], BK_PAD);
        wmma::mma_sync(acc_u[0], fa, fb0, acc_u[0]);
        wmma::mma_sync(acc_u[1], fa, fb1, acc_u[1]);
      }

      if (next_k < K) {
        __syncthreads();
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
          const int idx = tid + it * NT;
          const int ar = idx >> 3;
          const int ac = idx & 7;
          reinterpret_cast<uint4*>(&smem.ab.A[ar][ac * 8])[0] = reg_a[it];
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
          const int idx = tid + it * NT;
          const int br = idx >> 3;
          const int bc = idx & 7;
          reinterpret_cast<uint4*>(&smem.ab.B[br][bc * 8])[0] = reg_b[it];
        }
        __syncthreads();
      }
    }

    // In-register fused SiLU(gate) * up (strict IEEE expf, identical lane layout)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int i = 0; i < acc_g[j].num_elements; ++i) {
        const float g = acc_g[j].x[i];
        const float u = acc_u[j].x[i];
        acc_g[j].x[i] = (g / (1.0f + expf(-g))) * u;
      }
    }

    __syncthreads();
    wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32], acc_g[0], 68, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32 + 16], acc_g[1], 68, wmma::mem_row_major);
    __syncthreads();

    if (n0 + BN_HALF <= N) {
      for (int idx = tid; idx < tc * 8; idx += NT) {
        const int m = idx >> 3;
        const int v = idx & 7;
        const float* src = &smem.C[m][v * 8];
        uint4 pack;
        half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h2[i] = __floats2half2_rn(src[2 * i], src[2 * i + 1]);
        }
        reinterpret_cast<uint4*>(inter + static_cast<int64_t>(s_pair[m]) * N + n0)[v] = pack;
      }
    } else {
      for (int idx = tid; idx < tc * BN_HALF; idx += NT) {
        const int m = idx >> 6;
        const int ln = idx & 63;
        if (n0 + ln < N) {
          inter[static_cast<int64_t>(s_pair[m]) * N + n0 + ln] = __float2half(smem.C[m][ln]);
        }
      }
    }
    __syncthreads();
  }
}

// Prefill Stage 2: BM in {32, 64}, BN_OUT=128, BK_IN=64, ping-pong fb0/fb1,
// 2-pass coalesced STG.E.128 epilogue (0 spills!).
template <int BM>
__global__ void __launch_bounds__((BM / 16) * 64, (BM == 32 ? 3 : 2)) moe_prefill_w2_kernel(
    const half* __restrict__ inter,          // [M*topk, N]
    const half* __restrict__ w2,             // [E_local, K, N]
    const float* __restrict__ topk_weights,  // [M*topk]
    half* __restrict__ cache3,               // [M*topk, K]
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K) {
  constexpr int NT = (BM / 16) * 64;
  constexpr int BN_OUT = 128;
  constexpr int BK_IN = 64;
  constexpr int BK_PAD = 72;
  constexpr int A_ITERS = (BM * 8) / NT;
  constexpr int B_ITERS = (BN_OUT * 8) / NT;

  const int k0 = blockIdx.x * BN_OUT;
  if (k0 >= K) return;

  const int num_tiles = __ldg(num_tiles_ptr);
  if (blockIdx.y >= num_tiles) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int wm = warp >> 1;  // 0..1 (BM=32) or 0..3 (BM=64)
  const int wn = warp & 1;   // 0..1 (owns 64 K-cols)

  __shared__ __align__(16) union {
    struct {
      half A[BM][BK_PAD];
      half B[BN_OUT][BK_PAD];
    } ab;
    float C[BM][68];            // 2-pass 64-col drain
  } smem;
  __shared__ int32_t s_pair[BM];
  __shared__ float s_tw[BM];

  const int n_vecs = N >> 3;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);

  for (int t = blockIdx.y; t < num_tiles; t += gridDim.y) {
    const int32_t e = __ldg(tile_expert + t);
    const int32_t p_start = __ldg(tile_start + t);
    const int32_t tc = __ldg(tile_count + t);
    if (tc <= 0) continue;

    if (tid < tc) {
      const int32_t p = __ldg(sorted_pairs + p_start + tid);
      s_pair[tid] = p;
      s_tw[tid] = __ldg(topk_weights + p);
    }
    __syncthreads();

    const uint4* w2_e = reinterpret_cast<const uint4*>(w2 + static_cast<int64_t>(e) * K * N);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

    // Prologue load n = 0
    {
#pragma unroll
      for (int it = 0; it < A_ITERS; ++it) {
        const int idx = tid + it * NT;
        const int ar = idx >> 3;
        const int ac = idx & 7;
        const uint4 aval = (ar < tc && (ac << 3) < N)
                               ? __ldg(inter_u4 + static_cast<int64_t>(s_pair[ar]) * n_vecs + ac)
                               : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&smem.ab.A[ar][ac * 8])[0] = aval;
      }
#pragma unroll
      for (int it = 0; it < B_ITERS; ++it) {
        const int idx = tid + it * NT;
        const int br = idx >> 3;
        const int bc = idx & 7;
        const int kr = k0 + br;
        const uint4 bval = (kr < K && (bc << 3) < N)
                               ? __ldg(w2_e + static_cast<int64_t>(kr) * n_vecs + bc)
                               : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&smem.ab.B[br][bc * 8])[0] = bval;
      }
    }
    __syncthreads();

    for (int n = 0; n < N; n += BK_IN) {
      const int next_n = n + BK_IN;
      uint4 reg_a[A_ITERS];
      uint4 reg_b[B_ITERS];
      if (next_n < N) {
        const int nv_base = next_n >> 3;
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
          const int idx = tid + it * NT;
          const int ar = idx >> 3;
          const int ac = idx & 7;
          reg_a[it] = (ar < tc && ((nv_base + ac) << 3) < N)
                          ? __ldg(inter_u4 + static_cast<int64_t>(s_pair[ar]) * n_vecs + nv_base + ac)
                          : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
          const int idx = tid + it * NT;
          const int br = idx >> 3;
          const int bc = idx & 7;
          const int kr = k0 + br;
          reg_b[it] = (kr < K && ((nv_base + bc) << 3) < N)
                          ? __ldg(w2_e + static_cast<int64_t>(kr) * n_vecs + nv_base + bc)
                          : make_uint4(0, 0, 0, 0);
        }
      }

#pragma unroll
      for (int ns = 0; ns < 4; ++ns) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0, fb1;
        wmma::load_matrix_sync(fa, &smem.ab.A[wm * 16][ns * 16], BK_PAD);
        wmma::load_matrix_sync(fb0, &smem.ab.B[wn * 64][ns * 16], BK_PAD);
        wmma::load_matrix_sync(fb1, &smem.ab.B[wn * 64 + 16][ns * 16], BK_PAD);
        wmma::mma_sync(acc[0], fa, fb0, acc[0]);
        wmma::load_matrix_sync(fb0, &smem.ab.B[wn * 64 + 32][ns * 16], BK_PAD);
        wmma::mma_sync(acc[1], fa, fb1, acc[1]);
        wmma::load_matrix_sync(fb1, &smem.ab.B[wn * 64 + 48][ns * 16], BK_PAD);
        wmma::mma_sync(acc[2], fa, fb0, acc[2]);
        wmma::mma_sync(acc[3], fa, fb1, acc[3]);
      }

      if (next_n < N) {
        __syncthreads();
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
          const int idx = tid + it * NT;
          const int ar = idx >> 3;
          const int ac = idx & 7;
          reinterpret_cast<uint4*>(&smem.ab.A[ar][ac * 8])[0] = reg_a[it];
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
          const int idx = tid + it * NT;
          const int br = idx >> 3;
          const int bc = idx & 7;
          reinterpret_cast<uint4*>(&smem.ab.B[br][bc * 8])[0] = reg_b[it];
        }
        __syncthreads();
      }
    }

    // 2-pass coalesced 128-bit STG.E.128 epilogue (64 K-cols per pass)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      __syncthreads();
      if (wn == pass) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          wmma::store_matrix_sync(&smem.C[wm * 16][j * 16], acc[j], 68, wmma::mem_row_major);
        }
      }
      __syncthreads();

      const int k_pass = k0 + pass * 64;
      if (k_pass < K) {
        if (k_pass + 64 <= K) {
          for (int idx = tid; idx < tc * 8; idx += NT) {
            const int m = idx >> 3;
            const int v = idx & 7;
            const float tw = s_tw[m];
            const float* src = &smem.C[m][v * 8];
            uint4 pack;
            half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              h2[i] = __floats2half2_rn(src[2 * i] * tw, src[2 * i + 1] * tw);
            }
            reinterpret_cast<uint4*>(cache3 + static_cast<int64_t>(s_pair[m]) * K + k_pass)[v] = pack;
          }
        } else {
          for (int idx = tid; idx < tc * 64; idx += NT) {
            const int m = idx >> 6;
            const int lk = idx & 63;
            if (k_pass + lk < K) {
              cache3[static_cast<int64_t>(s_pair[m]) * K + k_pass + lk] =
                  __float2half(smem.C[m][lk] * s_tw[m]);
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 6. Vectorized deterministic FP32 reduction across top_k slots -> out[M, K]
//    Under EP (HAS_EMAP=true), skips remote slots: zero cache3.zero_() + EPx less reads!
// ---------------------------------------------------------------------------
template <bool HAS_EMAP>
__global__ void __launch_bounds__(256) moe_sum_vec8_kernel(
    const half* __restrict__ cache3,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    half* __restrict__ out,
    int32_t M,
    int32_t topk,
    int32_t K,
    int32_t E_global,
    int32_t E_local) {
  const int k_vecs = K >> 3;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * k_vecs;
  if (idx >= total) return;

  const int m = idx / k_vecs;
  const int kv = idx - m * k_vecs;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const uint4* base = reinterpret_cast<const uint4*>(cache3 + static_cast<int64_t>(m) * topk * K) + kv;
  const int32_t* ids_m = HAS_EMAP ? (topk_ids + static_cast<int64_t>(m) * topk) : nullptr;
  for (int s = 0; s < topk; ++s) {
    if constexpr (HAS_EMAP) {
      if (map_expert(__ldg(ids_m + s), expert_map, E_global, E_local) < 0) continue;
    }
    const uint4 v = __ldg(base + static_cast<int64_t>(s) * k_vecs);
    const half2* hv = reinterpret_cast<const half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(hv[i]);
      acc[2 * i] += f.x;
      acc[2 * i + 1] += f.y;
    }
  }
  uint4 res;
  half2* hr = reinterpret_cast<half2*>(&res);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    hr[i] = __floats2half2_rn(acc[2 * i], acc[2 * i + 1]);
  }
  reinterpret_cast<uint4*>(out)[idx] = res;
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
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous());
  TORCH_CHECK(w1.is_cuda() && w1.dtype() == torch::kFloat16 && w1.is_contiguous());
  TORCH_CHECK(w2.is_cuda() && w2.dtype() == torch::kFloat16 && w2.is_contiguous());
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous());
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 && topk_ids.is_contiguous());

  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t K = static_cast<int32_t>(x.size(1));
  const int32_t E_local = static_cast<int32_t>(w1.size(0));
  const int32_t N = static_cast<int32_t>(w2.size(2));
  const int32_t topk = static_cast<int32_t>(topk_ids.size(1));
  TORCH_CHECK(E_local >= 1 && E_local <= 512, "moe_decode_fp16 supports 1 <= E_local <= 512");
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be multiples of 8");

  const bool has_emap = expert_map.has_value() && expert_map->defined();
  const int32_t* emap_ptr = nullptr;
  int32_t E_global = E_local;
  if (has_emap) {
    TORCH_CHECK(expert_map->is_cuda() && expert_map->dtype() == torch::kInt32 && expert_map->is_contiguous());
    emap_ptr = expert_map->data_ptr<int32_t>();
    E_global = static_cast<int32_t>(expert_map->size(0));
  }

  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* w1_ptr = reinterpret_cast<const half*>(w1.data_ptr<at::Half>());
  const half* w2_ptr = reinterpret_cast<const half*>(w2.data_ptr<at::Half>());
  half* inter_ptr = reinterpret_cast<half*>(inter.data_ptr<at::Half>());
  half* cache3_ptr = reinterpret_cast<half*>(cache3.data_ptr<at::Half>());
  half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int32_t* ids_ptr = topk_ids.data_ptr<int32_t>();
  const float* tw_ptr = topk_weights.data_ptr<float>();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

  // Regime 1: M = 1..4 double-warp fused 2-kernel path (zero grouping, zero cache3, zero moe_sum!)
  if (M == 1 || (M <= 4 && E_local >= 32)) {
    dim3 g1((N + 1) / 2, M * topk);
    moe_smallm_w1_silu_kernel<<<g1, 128, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, ids_ptr, emap_ptr, N, K, topk, E_global, E_local);
    dim3 g2((K + 3) / 4, M);
    if (has_emap) {
      moe_smallm_w2_sum_kernel<true><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, tw_ptr, ids_ptr, emap_ptr, out_ptr, N, K, topk, E_global, E_local);
    } else {
      moe_smallm_w2_sum_kernel<false><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, tw_ptr, ids_ptr, nullptr, out_ptr, N, K, topk, E_global, E_local);
    }
    return out;
  }

  const int32_t total_pairs = M * topk;
  const int32_t avg_tok_per_expert = total_pairs / (E_global > 0 ? E_global : 1);

  if (M > 32 && avg_tok_per_expert >= 10) {
    // Regime 4: High-Batch / Prefill flat-tile Volta HMMA MoE (TP & EP!)
    //   avg >= 32 -> CTA_M=64 (256 threads); 10 <= avg < 32 -> CTA_M=32 (128 threads, 2x less padding!)
    const bool use_bm64 = (avg_tok_per_expert >= 32);
    const int32_t cta_m = use_bm64 ? 64 : 32;
    const int32_t max_tiles = total_pairs / cta_m + E_local + 1;
    const int64_t need_i32 =
        static_cast<int64_t>(3 * E_local + 4) + total_pairs + 3LL * max_tiles;
    TORCH_CHECK(scratch_i32.numel() >= need_i32 && scratch_i32.dtype() == torch::kInt32);

    int32_t* expert_counts = scratch_i32.data_ptr<int32_t>();
    int32_t* expert_offsets = expert_counts + E_local;
    int32_t* expert_write_pos = expert_offsets + (E_local + 1);
    int32_t* num_tiles_ptr = expert_write_pos + E_local;
    int32_t* tile_expert = num_tiles_ptr + 1;
    int32_t* tile_start = tile_expert + max_tiles;
    int32_t* tile_count = tile_start + max_tiles;
    int32_t* sorted_pairs = tile_count + max_tiles;

    cudaMemsetAsync(expert_counts, 0, static_cast<size_t>(E_local) * sizeof(int32_t), stream);

    int hist_blocks = (total_pairs + 255) / 256;
    if (hist_blocks > 160) hist_blocks = 160;
    if (hist_blocks < 1) hist_blocks = 1;

    moe_prefill_hist_kernel<512><<<hist_blocks, 256, 0, stream>>>(
        ids_ptr, emap_ptr, expert_counts, total_pairs, E_global, E_local);
    if (use_bm64) {
      moe_prefill_scan_tiles_kernel<512, 64><<<1, 256, 0, stream>>>(
          expert_counts, expert_offsets, expert_write_pos, num_tiles_ptr,
          tile_expert, tile_start, tile_count, E_local);
    } else {
      moe_prefill_scan_tiles_kernel<512, 32><<<1, 256, 0, stream>>>(
          expert_counts, expert_offsets, expert_write_pos, num_tiles_ptr,
          tile_expert, tile_start, tile_count, E_local);
    }
    moe_prefill_scatter_kernel<512><<<hist_blocks, 256, 0, stream>>>(
        ids_ptr, emap_ptr, expert_write_pos, sorted_pairs, total_pairs, E_global, E_local);

    const int grid_y = max_tiles < 1024 ? max_tiles : 1024;
    dim3 g1((N + 63) / 64, grid_y);
    dim3 g2((K + 127) / 128, grid_y);
    if (use_bm64) {
      moe_prefill_w13_silu_kernel<64><<<g1, 256, 0, stream>>>(
          x_ptr, w1_ptr, inter_ptr, num_tiles_ptr, tile_expert, tile_start, tile_count,
          sorted_pairs, N, K, topk);
      moe_prefill_w2_kernel<64><<<g2, 256, 0, stream>>>(
          inter_ptr, w2_ptr, tw_ptr, cache3_ptr, num_tiles_ptr, tile_expert, tile_start, tile_count,
          sorted_pairs, N, K);
    } else {
      moe_prefill_w13_silu_kernel<32><<<g1, 128, 0, stream>>>(
          x_ptr, w1_ptr, inter_ptr, num_tiles_ptr, tile_expert, tile_start, tile_count,
          sorted_pairs, N, K, topk);
      moe_prefill_w2_kernel<32><<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, tw_ptr, cache3_ptr, num_tiles_ptr, tile_expert, tile_start, tile_count,
          sorted_pairs, N, K);
    }
  } else {
    const int32_t max_active = E_local < total_pairs ? E_local : total_pairs;
    const int64_t need_i32 = static_cast<int64_t>(2 * E_local + 2 + total_pairs);
    TORCH_CHECK(scratch_i32.numel() >= need_i32 && scratch_i32.dtype() == torch::kInt32);

    int32_t* active_experts = scratch_i32.data_ptr<int32_t>();
    int32_t* active_offsets = active_experts + E_local;
    int32_t* num_active_ptr = active_offsets + (E_local + 1);
    int32_t* sorted_pairs = num_active_ptr + 1;

    moe_group_tokens_kernel<512><<<1, 256, 0, stream>>>(
        ids_ptr, emap_ptr, active_experts, active_offsets, num_active_ptr,
        sorted_pairs, total_pairs, E_global, E_local);

    if (M <= 8) {
      constexpr int TM = 2, NW = 2, NHW = 4, RPT2 = 2;
      dim3 g1((N + NW - 1) / NW, max_active);
      moe_w1_silu_nosync_kernel<TM, NW, 2><<<g1, NW * WARP_SIZE, 0, stream>>>(
          x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
      dim3 g2((K + NHW * RPT2 - 1) / (NHW * RPT2), max_active);
      moe_w2_coalesced_kernel<TM, NHW, RPT2><<<g2, NHW * 16, 0, stream>>>(
          inter_ptr, w2_ptr, tw_ptr, cache3_ptr,
          active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
    } else if (M <= 32) {
      constexpr int TM = 4, NW = 4, NHW = 8, RPT2 = 2;
      dim3 g1((N + NW - 1) / NW, max_active);
      moe_w1_silu_nosync_kernel<TM, NW, 2><<<g1, NW * WARP_SIZE, 0, stream>>>(
          x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
      dim3 g2((K + NHW * RPT2 - 1) / (NHW * RPT2), max_active);
      moe_w2_coalesced_kernel<TM, NHW, RPT2><<<g2, NHW * 16, 0, stream>>>(
          inter_ptr, w2_ptr, tw_ptr, cache3_ptr,
          active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
    } else {
      dim3 g1((N + 31) / 32, max_active);
      moe_wmma_w1_silu_kernel<<<g1, 128, 0, stream>>>(
          x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
      dim3 g2((K + 63) / 64, max_active);
      moe_wmma_w2_kernel<<<g2, 128, 0, stream>>>(
          inter_ptr, w2_ptr, tw_ptr, cache3_ptr,
          active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
    }
  }

  const int total_vecs = M * (K >> 3);
  if (has_emap) {
    moe_sum_vec8_kernel<true><<<(total_vecs + 255) / 256, 256, 0, stream>>>(
        cache3_ptr, ids_ptr, emap_ptr, out_ptr, M, topk, K, E_global, E_local);
  } else {
    moe_sum_vec8_kernel<false><<<(total_vecs + 255) / 256, 256, 0, stream>>>(
        cache3_ptr, nullptr, nullptr, out_ptr, M, topk, K, E_global, E_local);
  }

  return out;
}

}  // namespace attpatt_v100
