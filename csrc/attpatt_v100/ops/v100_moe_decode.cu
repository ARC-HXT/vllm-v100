// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) V3 Zero-Padding FP16 Fused MoE Decode Kernels (strict FP32 accumulation, deterministic).
//
// Iteration 3 upgrades driven by torch.profiler kernel-level measurements on GPU 6:
//   1. Generalize ultra-fast 2-kernel zero-group, zero-cache3, zero-moe_sum path from M=1 to M=1..4
//      (cuts 8.1 us grouping + 4.2 us moe_sum + cache3 HBM round-trip on M=2, 4).
//   2. Parallel 256-thread warp-scan prefix-sum in moe_group_tokens_kernel (replaces serial tid==0
//      256-iter loop -> cuts 10.5-12.5 us grouping down to ~1.5 us for M=5..128).
//   3. Coalesced SMEM-staged 128-bit STG.E.128 epilogue + RPT2=4 in moe_w2_nosync_kernel
//      (eliminates 16x write amplification from scattered 2-byte stores to cache3 at M=32..128!).
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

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

// ---------------------------------------------------------------------------
// Small-M (M = 1..4) Ultra-Fast 2-Kernel Path: zero grouping, zero cache3, zero moe_sum!
// ---------------------------------------------------------------------------
// Grid: (ceil(N / 2), M * topk), Block: 64 threads (2 warps), 1 output row per warp.
__global__ void __launch_bounds__(64, 8) moe_smallm_w1_silu_kernel(
    const half* __restrict__ x,          // [M, K]
    const half* __restrict__ w1,         // [E, 2*N, K]
    half* __restrict__ inter,            // [M*topk, N]
    const int32_t* __restrict__ topk_ids,
    int32_t N,
    int32_t K,
    int32_t topk) {
  const int pair = blockIdx.y;
  const int tok = pair / topk;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nr = blockIdx.x * 2 + warp;
  if (nr >= N) return;

  const int32_t e = __ldg(topk_ids + pair);
  const int k_vecs = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(tok) * K);
  const uint4* wg_row = reinterpret_cast<const uint4*>(
      w1 + (static_cast<int64_t>(e) * (2LL * N) + nr) * K);
  const uint4* wu_row = wg_row + static_cast<int64_t>(N) * k_vecs;

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  int kv = lane;
  for (; kv + 32 < k_vecs; kv += 64) {
    const uint4 xv0 = __ldg(x_u4 + kv);
    const uint4 wg0 = __ldg(wg_row + kv);
    const uint4 wu0 = __ldg(wu_row + kv);
    const uint4 xv1 = __ldg(x_u4 + kv + 32);
    const uint4 wg1 = __ldg(wg_row + kv + 32);
    const uint4 wu1 = __ldg(wu_row + kv + 32);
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

  const float g = warp_reduce_sum(g_acc);
  const float u = warp_reduce_sum(u_acc);
  if (lane == 0) {
    const float silu = g / (1.0f + __expf(-g));
    inter[static_cast<int64_t>(pair) * N + nr] = __float2half(silu * u);
  }
}

// Fused w2 + topk_weights + deterministic FP32 sum across topk -> out[M, K]
// Grid: (ceil(K / 4), M), Block: 64 threads (4 half-warps).
__global__ void __launch_bounds__(64, 8) moe_smallm_w2_sum_kernel(
    const half* __restrict__ inter,          // [M*topk, N]
    const half* __restrict__ w2,             // [E, K, N]
    const float* __restrict__ topk_weights,  // [M*topk]
    const int32_t* __restrict__ topk_ids,    // [M*topk]
    half* __restrict__ out,                  // [M, K]
    int32_t N,
    int32_t K,
    int32_t topk) {
  const int m = blockIdx.y;
  const int hw = threadIdx.x >> 4;
  const int hlane = threadIdx.x & 15;
  const int kr = blockIdx.x * 4 + hw;
  if (kr >= K) return;

  const int n_vecs = N >> 3;
  const int p_base = m * topk;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2);

  float acc = 0.0f;
  int s = 0;
  for (; s + 1 < topk; s += 2) {
    const int p0 = p_base + s;
    const int p1 = p0 + 1;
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

  const float total = halfwarp_reduce_sum(acc);
  if (hlane == 0) {
    out[static_cast<int64_t>(m) * K + kr] = __float2half(total);
  }
}

// ---------------------------------------------------------------------------
// 1. Parallel 256-thread grouping kernel (CUDA-graph safe, zero host sync, E <= 512)
// Uses parallel warp prefix sums for both pair offsets and active-expert compaction (~1.5 us).
// ---------------------------------------------------------------------------
template <int MAX_E>
__global__ void __launch_bounds__(256) moe_group_tokens_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ active_offsets,
    int32_t* __restrict__ num_active_ptr,
    int32_t* __restrict__ sorted_pairs,
    int32_t total_pairs,
    int32_t E) {
  __shared__ int32_t counts[MAX_E];
  __shared__ int32_t write_pos[MAX_E];
  __shared__ int32_t warp_pair_tot[8];
  __shared__ int32_t warp_act_tot[8];
  __shared__ int32_t carry_pair;
  __shared__ int32_t carry_act;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int e = tid; e < E; e += 256) counts[e] = 0;
  if (tid == 0) {
    carry_pair = 0;
    carry_act = 0;
  }
  __syncthreads();

  for (int p = tid; p < total_pairs; p += 256) {
    const int32_t e = __ldg(topk_ids + p);
    if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  // Parallel scan in chunks of 256 experts (1 chunk for E<=256, 2 chunks for E<=512)
  for (int base = 0; base < E; base += 256) {
    const int e = base + tid;
    const int32_t c = (e < E) ? counts[e] : 0;
    const int32_t is_act = (c > 0) ? 1 : 0;

    int32_t sp = c;
    int32_t sa = is_act;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t yp = __shfl_up_sync(0xffffffffu, sp, o);
      const int32_t ya = __shfl_up_sync(0xffffffffu, sa, o);
      if (lane >= o) {
        sp += yp;
        sa += ya;
      }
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
      if (w < warp) {
        bp += warp_pair_tot[w];
        ba += warp_act_tot[w];
      }
    }

    if (e < E) {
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
    const int32_t e = __ldg(topk_ids + p);
    if (e >= 0 && e < E) {
      const int32_t dst = atomicAdd(&write_pos[e], 1);
      sorted_pairs[dst] = p;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Zero-SMEM, Zero-__syncthreads() Fused Stage 1: w1 + SiLU*mul -> inter
// ---------------------------------------------------------------------------
template <int TM, int NW, int UNROLL_K>
__global__ void __launch_bounds__(NW * WARP_SIZE, 4) moe_w1_silu_nosync_kernel(
    const half* __restrict__ x,          // [M, K]
    const half* __restrict__ w1,         // [E, 2*N, K]
    half* __restrict__ inter,            // [M*topk, N]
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
    for (int m = 0; m < TM; ++m) {
      g_acc[m] = 0.0f;
      u_acc[m] = 0.0f;
    }

    if constexpr (UNROLL_K == 2) {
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
    } else {
      for (int kv = lane; kv < k_vecs; kv += 32) {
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
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
      if (m < tc) {
        const float g = warp_reduce_sum(g_acc[m]);
        const float u = warp_reduce_sum(u_acc[m]);
        if (lane == 0) {
          const float silu = g / (1.0f + __expf(-g));
          inter[static_cast<int64_t>(pairs[m]) * N + nr] = __float2half(silu * u);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. V3 Stage 2: w2 + topk_weights -> COALESCED 128-bit STG.E.128 to cache3!
// Eliminates V2's 16x uncoalesced 2-byte write amplification on cache3.
// NHW=8 (128 threads), RPT=4 -> 32 contiguous K rows per CTA = 4 uint4 per token!
// ---------------------------------------------------------------------------
template <int TM, int NHW, int RPT>
__global__ void __launch_bounds__(NHW * 16, 4) moe_w2_coalesced_kernel(
    const half* __restrict__ inter,          // [M*topk, N]
    const half* __restrict__ w2,             // [E, K, N]
    const float* __restrict__ topk_weights,  // [M*topk]
    half* __restrict__ cache3,               // [M*topk, K]
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K) {
  constexpr int K_TILE = NHW * RPT;  // 32 contiguous K rows (must be multiple of 8)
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
          for (int r = 0; r < RPT; ++r) {
            acc[r][m] += dot8_fp16_fp32(iv, wv[r]);
          }
        }
      }
    }

    // Reduce into tiny SMEM staging buffer s_out[TM][K_TILE]
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
      const int local_k = hw * RPT + r;
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m < tc) {
          const float val = halfwarp_reduce_sum(acc[r][m]);
          if (hlane == 0) {
            s_out[m][local_k] = __float2half(val * tws[m]);
          }
        }
      }
    }
    __syncthreads();

    // Coalesced 128-bit STG.E.128 stores to cache3 (K_TILE/8 = 4 uint4 per token)
    constexpr int VECS_PER_TOK = K_TILE >> 3;
    const int total_stores = tc * VECS_PER_TOK;
    const bool full_tile = (k_block + K_TILE <= K);
    if (full_tile) {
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
        if (k_block + lk < K) {
          cache3[static_cast<int64_t>(pairs[m]) * K + k_block + lk] = s_out[m][lk];
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 4. Vectorized deterministic FP32 reduction across top_k slots -> out[M, K]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) moe_sum_vec8_kernel(
    const half* __restrict__ cache3,  // [M, topk, K]
    half* __restrict__ out,           // [M, K]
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
  const uint4* base = reinterpret_cast<const uint4*>(cache3 + static_cast<int64_t>(m) * topk * K) + kv;
  for (int s = 0; s < topk; ++s) {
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
  const int32_t E = static_cast<int32_t>(w1.size(0));
  const int32_t N = static_cast<int32_t>(w2.size(2));
  const int32_t topk = static_cast<int32_t>(topk_ids.size(1));
  TORCH_CHECK(E <= 512, "moe_decode_fp16 supports E <= 512");
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be multiples of 8");

  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* w1_ptr = reinterpret_cast<const half*>(w1.data_ptr<at::Half>());
  const half* w2_ptr = reinterpret_cast<const half*>(w2.data_ptr<at::Half>());
  half* inter_ptr = reinterpret_cast<half*>(inter.data_ptr<at::Half>());
  half* cache3_ptr = reinterpret_cast<half*>(cache3.data_ptr<at::Half>());
  half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

  // Ultra-fast 2-kernel path for M = 1..4 (when E >= 64, ~95-100% unique experts -> skip grouping & cache3!)
  if (M <= 4 && E >= 64) {
    dim3 g1((N + 1) / 2, M * topk);
    moe_smallm_w1_silu_kernel<<<g1, 64, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, topk_ids.data_ptr<int32_t>(), N, K, topk);
    dim3 g2((K + 3) / 4, M);
    moe_smallm_w2_sum_kernel<<<g2, 64, 0, stream>>>(
        inter_ptr, w2_ptr, topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(), out_ptr, N, K, topk);
    return out;
  }

  const int32_t total_pairs = M * topk;
  const int32_t max_active = E < total_pairs ? E : total_pairs;
  const int64_t need_i32 = static_cast<int64_t>(2 * E + 2 + total_pairs);
  TORCH_CHECK(scratch_i32.numel() >= need_i32 && scratch_i32.dtype() == torch::kInt32);

  int32_t* active_experts = scratch_i32.data_ptr<int32_t>();
  int32_t* active_offsets = active_experts + E;
  int32_t* num_active_ptr = active_offsets + (E + 1);
  int32_t* sorted_pairs = num_active_ptr + 1;

  moe_group_tokens_kernel<512><<<1, 256, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      active_experts,
      active_offsets,
      num_active_ptr,
      sorted_pairs,
      total_pairs,
      E);

  if (M <= 8) {
    constexpr int TM = 2, NW = 2, NHW = 4, RPT2 = 4;
    dim3 g1((N + NW - 1) / NW, max_active);
    moe_w1_silu_nosync_kernel<TM, NW, 2><<<g1, NW * WARP_SIZE, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
    dim3 g2((K + NHW * RPT2 - 1) / (NHW * RPT2), max_active);
    moe_w2_coalesced_kernel<TM, NHW, RPT2><<<g2, NHW * 16, 0, stream>>>(
        inter_ptr, w2_ptr, topk_weights.data_ptr<float>(), cache3_ptr,
        active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
  } else if (M <= 32) {
    constexpr int TM = 4, NW = 4, NHW = 8, RPT2 = 4;
    dim3 g1((N + NW - 1) / NW, max_active);
    moe_w1_silu_nosync_kernel<TM, NW, 2><<<g1, NW * WARP_SIZE, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
    dim3 g2((K + NHW * RPT2 - 1) / (NHW * RPT2), max_active);
    moe_w2_coalesced_kernel<TM, NHW, RPT2><<<g2, NHW * 16, 0, stream>>>(
        inter_ptr, w2_ptr, topk_weights.data_ptr<float>(), cache3_ptr,
        active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
  } else {
    constexpr int TM = 8, NW = 4, NHW = 8, RPT2 = 2;
    dim3 g1((N + NW - 1) / NW, max_active);
    moe_w1_silu_nosync_kernel<TM, NW, 1><<<g1, NW * WARP_SIZE, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
    dim3 g2((K + NHW * RPT2 - 1) / (NHW * RPT2), max_active);
    moe_w2_coalesced_kernel<TM, NHW, RPT2><<<g2, NHW * 16, 0, stream>>>(
        inter_ptr, w2_ptr, topk_weights.data_ptr<float>(), cache3_ptr,
        active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
  }

  const int total_vecs = M * (K >> 3);
  moe_sum_vec8_kernel<<<(total_vecs + 255) / 256, 256, 0, stream>>>(cache3_ptr, out_ptr, M, topk, K);

  return out;
}

}  // namespace attpatt_v100
