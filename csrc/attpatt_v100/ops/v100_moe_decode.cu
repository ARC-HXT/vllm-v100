// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) V2 Zero-Padding FP16 Fused MoE Decode Kernels (strict FP32 accumulation, deterministic).
//
// Iteration 2 upgrades driven by V1 GPU 6 A/B measurements:
//   1. M=1 ultra-fast 2-kernel path: eliminates moe_group_tokens_kernel, eliminates cache3 HBM
//      round-trip, eliminates moe_sum_vec8_kernel! Only 2 kernels total (w1_silu + fused w2_sum),
//      zero SMEM, zero __syncthreads(), UNROLL_K=2 LDG.E.128 prefetch, 512 CTAs (6.4/SM).
//   2. M=2..32 zero-SMEM, zero-__syncthreads() K/N loops reading L1/L2-resident x/inter via __ldg
//      with UNROLL_K=2 weight prefetching and double-CTA sizing at low M.
//   3. M=33..128 TM=8 zero-sync path: eliminates weight re-reads for experts with 5..8 tokens
//      (which caused V1's TM=4 bandwidth drop at M=128).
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
// M=1 Fast Path (2 kernels total: w1_silu + fused w2_sum; zero grouping, zero cache3)
// ---------------------------------------------------------------------------
// Grid: (ceil(N / 2), topk), Block: 64 threads (2 warps), 1 output row per warp.
// For N=128, topk=8 -> 64 * 8 = 512 CTAs (6.4 CTAs/SM), 0 SMEM, 0 __syncthreads().
__global__ void __launch_bounds__(64, 8) moe_m1_w1_silu_kernel(
    const half* __restrict__ x,          // [1, K]
    const half* __restrict__ w1,         // [E, 2*N, K]
    half* __restrict__ inter,            // [topk, N]
    const int32_t* __restrict__ topk_ids,
    int32_t N,
    int32_t K) {
  const int slot = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nr = blockIdx.x * 2 + warp;
  if (nr >= N) return;

  const int32_t e = __ldg(topk_ids + slot);
  const int k_vecs = K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* wg_row = reinterpret_cast<const uint4*>(
      w1 + (static_cast<int64_t>(e) * (2LL * N) + nr) * K);
  const uint4* wu_row = wg_row + static_cast<int64_t>(N) * k_vecs;

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  int kv = lane;
  // Unroll by 2 (64 uint4 = 512 fp16 per iter) to overlap 4x LDG.E.128 per thread
  for (; kv + 32 < k_vecs; kv += 64) {
    const uint4 xv0 = __ldg(x_u4 + kv);
    const uint4 wg0 = __ldg(wg_row + kv);
    const uint4 wu0 = __ldg(wu_row + kv);
    const uint4 xv1 = __ldg(x_u4 + kv + 32);
    const uint4 wg1 = __ldg(wg_row + kv + 32);
    const uint4 wu1 = __ldg(wu_row + kv + 32);
    g_acc += dot8_fp16_fp32(xv0, wg0);
    u_acc += dot8_fp16_fp32(xv0, wu0);
    g_acc += dot8_fp16_fp32(xv1, wg1);
    u_acc += dot8_fp16_fp32(xv1, wu1);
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
    inter[static_cast<int64_t>(slot) * N + nr] = __float2half(silu * u);
  }
}

// Fused w2 + topk_weights + deterministic sum across all topk slots -> out[K]
// Block: 64 threads = 4 half-warps, Grid: (ceil(K / 4)).
// For K=2048 -> 512 CTAs (6.4 CTAs/SM), 0 SMEM, 0 __syncthreads(), 0 cache3 traffic!
__global__ void __launch_bounds__(64, 8) moe_m1_w2_sum_kernel(
    const half* __restrict__ inter,          // [topk, N]
    const half* __restrict__ w2,             // [E, K, N]
    const float* __restrict__ topk_weights,  // [topk]
    const int32_t* __restrict__ topk_ids,    // [topk]
    half* __restrict__ out,                  // [K]
    int32_t N,
    int32_t K,
    int32_t topk) {
  const int hw = threadIdx.x >> 4;     // 0..3
  const int hlane = threadIdx.x & 15;  // 0..15
  const int kr = blockIdx.x * 4 + hw;
  if (kr >= K) return;

  const int n_vecs = N >> 3;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2);

  float acc = 0.0f;
  // Unroll by 2 experts in flight when possible
  int s = 0;
  for (; s + 1 < topk; s += 2) {
    const int32_t e0 = __ldg(topk_ids + s);
    const int32_t e1 = __ldg(topk_ids + s + 1);
    const float tw0 = __ldg(topk_weights + s);
    const float tw1 = __ldg(topk_weights + s + 1);
    const uint4* i0 = inter_u4 + static_cast<int64_t>(s) * n_vecs;
    const uint4* i1 = inter_u4 + static_cast<int64_t>(s + 1) * n_vecs;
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
    const int32_t e0 = __ldg(topk_ids + s);
    const float tw0 = __ldg(topk_weights + s);
    const uint4* i0 = inter_u4 + static_cast<int64_t>(s) * n_vecs;
    const uint4* w0 = w2_u4 + (static_cast<int64_t>(e0) * K + kr) * n_vecs;
    for (int nv = hlane; nv < n_vecs; nv += 16) {
      acc = fmaf(tw0, dot8_fp16_fp32(__ldg(i0 + nv), __ldg(w0 + nv)), acc);
    }
  }

  const float total = halfwarp_reduce_sum(acc);
  if (hlane == 0) {
    out[kr] = __float2half(total);
  }
}

// ---------------------------------------------------------------------------
// 1. Single-CTA grouping kernel (CUDA-graph safe, zero host sync, E <= 512)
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

  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += blockDim.x) counts[e] = 0;
  __syncthreads();

  for (int p = tid; p < total_pairs; p += blockDim.x) {
    const int32_t e = topk_ids[p];
    if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int32_t pair_acc = 0;
    int32_t act = 0;
    for (int e = 0; e < E; ++e) {
      const int32_t c = counts[e];
      write_pos[e] = pair_acc;
      if (c > 0) {
        active_experts[act] = e;
        active_offsets[act] = pair_acc;
        act++;
      }
      pair_acc += c;
    }
    active_offsets[act] = pair_acc;
    num_active_ptr[0] = act;
  }
  __syncthreads();

  for (int p = tid; p < total_pairs; p += blockDim.x) {
    const int32_t e = topk_ids[p];
    if (e >= 0 && e < E) {
      const int32_t dst = atomicAdd(&write_pos[e], 1);
      sorted_pairs[dst] = p;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. V2 Zero-SMEM, Zero-__syncthreads() Fused Stage 1: w1 + SiLU*mul -> inter
// Each warp computes 1 output row (nr), reusing each loaded weight uint4 across
// up to TM tokens whose x rows are L1/L2-resident. UNROLL_K=2 overlaps weight loads.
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
// 3. V2 Zero-SMEM, Zero-__syncthreads() Stage 2: w2 + topk_weights -> cache3
// Half-warp (16 threads) per K row -> 100% coalesced LDG.E.128 even for N=128.
// ---------------------------------------------------------------------------
template <int TM, int NHW, int RPT>
__global__ void __launch_bounds__(NHW * 16, 4) moe_w2_nosync_kernel(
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
  const int act_id = blockIdx.y;
  if (act_id >= __ldg(num_active_ptr)) return;

  const int32_t e = __ldg(active_experts + act_id);
  const int32_t p_start = __ldg(active_offsets + act_id);
  const int32_t p_end = __ldg(active_offsets + act_id + 1);
  const int32_t cnt = p_end - p_start;
  if (cnt <= 0) return;

  const int hw = threadIdx.x >> 4;
  const int hlane = threadIdx.x & 15;
  const int k_base = (blockIdx.x * NHW + hw) * RPT;
  if (k_base >= K) return;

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
      // Prefetch RPT weight vectors into registers to overlap HBM loads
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

#pragma unroll
    for (int r = 0; r < RPT; ++r) {
      const int kr = k_base + r;
      if (kr < K) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < tc) {
            const float val = halfwarp_reduce_sum(acc[r][m]);
            if (hlane == 0) {
              cache3[static_cast<int64_t>(pairs[m]) * K + kr] = __float2half(val * tws[m]);
            }
          }
        }
      }
    }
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

  // Ultra-fast M=1 2-kernel path: zero grouping, zero cache3, zero moe_sum!
  if (M == 1) {
    dim3 g1((N + 1) / 2, topk);
    moe_m1_w1_silu_kernel<<<g1, 64, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, topk_ids.data_ptr<int32_t>(), N, K);
    dim3 g2((K + 3) / 4);
    moe_m1_w2_sum_kernel<<<g2, 64, 0, stream>>>(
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
    constexpr int TM = 2, NW = 2, NHW = 4, RPT2 = 2;
    dim3 g1((N + NW - 1) / NW, max_active);
    moe_w1_silu_nosync_kernel<TM, NW, 2><<<g1, NW * WARP_SIZE, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
    dim3 g2((K + NHW * RPT2 - 1) / (NHW * RPT2), max_active);
    moe_w2_nosync_kernel<TM, NHW, RPT2><<<g2, NHW * 16, 0, stream>>>(
        inter_ptr, w2_ptr, topk_weights.data_ptr<float>(), cache3_ptr,
        active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
  } else if (M <= 32) {
    constexpr int TM = 4, NW = 4, NHW = 8, RPT2 = 2;
    dim3 g1((N + NW - 1) / NW, max_active);
    moe_w1_silu_nosync_kernel<TM, NW, 2><<<g1, NW * WARP_SIZE, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
    dim3 g2((K + NHW * RPT2 - 1) / (NHW * RPT2), max_active);
    moe_w2_nosync_kernel<TM, NHW, RPT2><<<g2, NHW * 16, 0, stream>>>(
        inter_ptr, w2_ptr, topk_weights.data_ptr<float>(), cache3_ptr,
        active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
  } else {
    constexpr int TM = 8, NW = 4, NHW = 8, RPT2 = 2;
    dim3 g1((N + NW - 1) / NW, max_active);
    moe_w1_silu_nosync_kernel<TM, NW, 1><<<g1, NW * WARP_SIZE, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
    dim3 g2((K + NHW * RPT2 - 1) / (NHW * RPT2), max_active);
    moe_w2_nosync_kernel<TM, NHW, RPT2><<<g2, NHW * 16, 0, stream>>>(
        inter_ptr, w2_ptr, topk_weights.data_ptr<float>(), cache3_ptr,
        active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
  }

  const int total_vecs = M * (K >> 3);
  moe_sum_vec8_kernel<<<(total_vecs + 255) / 256, 256, 0, stream>>>(cache3_ptr, out_ptr, M, topk, K);

  return out;
}

}  // namespace attpatt_v100
