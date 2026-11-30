// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) zero-padding FP16 Fused MoE decode kernels (strict FP32 accumulation, deterministic).
//
// Targets long-sequence decode where M = 1..128 tokens are routed across E = 64..512 experts (avg 1..8
// tokens per active expert). Eliminates:
//   1. Stock Triton's BLOCK_SIZE_M=32/64 row-padding waste (up to 16-32x wasted M rows)
//   2. Volta register/SMEM bloat from num_stages=3/4 without cp.async
//   3. Separate intermediate_cache1 HBM round-trip (w1 gate+up and SiLU*mul are fused in one pass)
//   4. Uncoalesced loads: 100% 128-bit LDG.E.128 (uint4) along K (w1) and N (w2), reusing each
//      loaded weight vector across all active tokens of that expert chunk.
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
// 1. Single-CTA grouping kernel (CUDA-graph safe, zero host sync, E <= 512).
// Produces:
//   active_experts[0..num_active) : expert IDs with count > 0
//   active_offsets[0..num_active] : start/end indices into sorted_pairs
//   num_active_ptr[0]             : number of active experts (<= min(E, M*topk))
//   sorted_pairs[0..M*topk)       : pair_idx = token_id * topk + slot_id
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
  __shared__ int32_t offsets[MAX_E];
  __shared__ int32_t write_pos[MAX_E];
  __shared__ int32_t active_idx[MAX_E];
  __shared__ int32_t s_num_active;

  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += blockDim.x) {
    counts[e] = 0;
  }
  __syncthreads();

  // Histogram over all M * top_k pairs
  for (int p = tid; p < total_pairs; p += blockDim.x) {
    const int32_t e = topk_ids[p];
    if (e >= 0 && e < E) {
      atomicAdd(&counts[e], 1);
    }
  }
  __syncthreads();

  // Prefix sum + active-expert compaction (E <= 512, fast single-thread scan takes < 0.8 us)
  if (tid == 0) {
    int32_t pair_acc = 0;
    int32_t act = 0;
    for (int e = 0; e < E; ++e) {
      const int32_t c = counts[e];
      offsets[e] = pair_acc;
      write_pos[e] = pair_acc;
      if (c > 0) {
        active_experts[act] = e;
        active_offsets[act] = pair_acc;
        active_idx[e] = act;
        act++;
      } else {
        active_idx[e] = -1;
      }
      pair_acc += c;
    }
    active_offsets[act] = pair_acc;
    s_num_active = act;
    num_active_ptr[0] = act;
  }
  __syncthreads();

  // Scatter pair indices into contiguous per-expert slices
  for (int p = tid; p < total_pairs; p += blockDim.x) {
    const int32_t e = topk_ids[p];
    if (e >= 0 && e < E) {
      const int32_t dst = atomicAdd(&write_pos[e], 1);
      sorted_pairs[dst] = p;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Fused Stage 1: w1 (gate + up) + SiLU*mul -> inter[pair_idx, N] (FP16)
// w1 layout: [E, 2*N, K] contiguous fp16 (rows 0..N-1 = gate, rows N..2N-1 = up)
// Grid: (ceil(N / (NW * RPT)), max_active_experts)
// Block: NW * 32 threads (128 threads = 4 warps).
// Each warp handles RPT output rows (gate+up pair), reading each weight uint4 ONCE
// and reusing it across up to TM tokens staged in shared memory per K-tile of 256.
// ---------------------------------------------------------------------------
template <int TM, int NW, int RPT>
__global__ void __launch_bounds__(NW * WARP_SIZE, 4) moe_w1_silu_kernel(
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
  if (act_id >= num_active_ptr[0]) return;

  const int32_t e = active_experts[act_id];
  const int32_t p_start = active_offsets[act_id];
  const int32_t p_end = active_offsets[act_id + 1];
  const int32_t cnt = p_end - p_start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int n_base = (blockIdx.x * NW + warp) * RPT;
  if (n_base >= N) return;

  // Shared memory caches TM tokens x 256 fp16 elements (32 uint4 per token) per K-step
  // Size: TM * 32 * 16 B = TM * 512 B (for TM=8: 4 KiB -> tiny, allows 8+ blocks/SM!)
  constexpr int K_TILE_VEC = 32;  // 32 * 8 = 256 fp16 per warp step
  __shared__ uint4 s_x[TM][K_TILE_VEC];
  __shared__ int32_t s_pair[TM];
  __shared__ int32_t s_tok[TM];

  const int k_vecs = K >> 3;  // K / 8
  const uint4* w1_e = reinterpret_cast<const uint4*>(w1 + static_cast<int64_t>(e) * (2LL * N) * K);

  // Process expert's assigned tokens in chunks of TM
  for (int c0 = 0; c0 < cnt; c0 += TM) {
    const int tc = min(TM, cnt - c0);
    if (tid < tc) {
      const int32_t p = sorted_pairs[p_start + c0 + tid];
      s_pair[tid] = p;
      s_tok[tid] = p / topk;
    }
    __syncthreads();

    float g_acc[RPT][TM];
    float u_acc[RPT][TM];
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        g_acc[r][m] = 0.0f;
        u_acc[r][m] = 0.0f;
      }
    }

    for (int kv = 0; kv < k_vecs; kv += K_TILE_VEC) {
      // Cooperative coalesced load of x[tc, kv..kv+31] into s_x
      // 128 threads = 4 warps; each warp loads 1 token row (32 uint4 = 512 B) per pass
      for (int m = warp; m < tc; m += NW) {
        const uint4* xm = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(s_tok[m]) * K);
        s_x[m][lane] = (kv + lane < k_vecs) ? __ldg(xm + kv + lane) : make_uint4(0, 0, 0, 0);
      }
      __syncthreads();

      const int idx_k = kv + lane;
      if (idx_k < k_vecs) {
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
          const int nr = n_base + r;
          if (nr < N) {
            const uint4 wg = __ldg(w1_e + static_cast<int64_t>(nr) * k_vecs + idx_k);
            const uint4 wu = __ldg(w1_e + static_cast<int64_t>(N + nr) * k_vecs + idx_k);
#pragma unroll
            for (int m = 0; m < TM; ++m) {
              if (m < tc) {
                const uint4 xv = s_x[m][lane];
                g_acc[r][m] += dot8_fp16_fp32(xv, wg);
                u_acc[r][m] += dot8_fp16_fp32(xv, wu);
              }
            }
          }
        }
      }
      __syncthreads();
    }

    // Reduce along K within warp & fuse SiLU(gate) * up -> FP16 store
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
      const int nr = n_base + r;
      if (nr < N) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
          if (m < tc) {
            const float g = warp_reduce_sum(g_acc[r][m]);
            const float u = warp_reduce_sum(u_acc[r][m]);
            if (lane == 0) {
              const float silu = g / (1.0f + __expf(-g));
              inter[static_cast<int64_t>(s_pair[m]) * N + nr] = __float2half(silu * u);
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 3. Stage 2: w2 + router topk_weights -> cache3[pair_idx, K] (FP16)
// w2 layout: [E, K, N] contiguous fp16 (N % 128 == 0 or N % 8 == 0; 16 threads = 128 fp16 = 256 B)
// Uses half-warp (16 threads) per output k-row so even N=128 (Qwen3.6-35B-A3B TP4) gets 100%
// full 16-lane coalesced 128-bit LDG.E.128 with zero wasted lanes!
// Block: 128 threads = 8 half-warps, each computing RPT rows of K.
// Grid: (ceil(K / (8 * RPT)), max_active_experts)
// ---------------------------------------------------------------------------
template <int TM, int RPT>
__global__ void __launch_bounds__(128, 4) moe_w2_kernel(
    const half* __restrict__ inter,       // [M*topk, N]
    const half* __restrict__ w2,          // [E, K, N]
    const float* __restrict__ topk_weights,  // [M*topk]
    half* __restrict__ cache3,            // [M*topk, K]
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ active_offsets,
    const int32_t* __restrict__ num_active_ptr,
    const int32_t* __restrict__ sorted_pairs,
    int32_t N,
    int32_t K) {
  const int act_id = blockIdx.y;
  if (act_id >= num_active_ptr[0]) return;

  const int32_t e = active_experts[act_id];
  const int32_t p_start = active_offsets[act_id];
  const int32_t p_end = active_offsets[act_id + 1];
  const int32_t cnt = p_end - p_start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int hw = tid >> 4;       // 0..7 half-warps
  const int hlane = tid & 15;    // 0..15 lane within half-warp

  const int k_base = (blockIdx.x * 8 + hw) * RPT;
  if (k_base >= K) return;

  constexpr int N_TILE_VEC = 16;  // 16 * 8 = 128 fp16 per half-warp step
  __shared__ uint4 s_in[TM][N_TILE_VEC];
  __shared__ int32_t s_pair[TM];
  __shared__ float s_w[TM];

  const int n_vecs = N >> 3;  // N / 8
  const uint4* w2_e = reinterpret_cast<const uint4*>(w2 + static_cast<int64_t>(e) * K * N);

  for (int c0 = 0; c0 < cnt; c0 += TM) {
    const int tc = min(TM, cnt - c0);
    if (tid < tc) {
      const int32_t p = sorted_pairs[p_start + c0 + tid];
      s_pair[tid] = p;
      s_w[tid] = topk_weights[p];
    }
    __syncthreads();

    float acc[RPT][TM];
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
#pragma unroll
      for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
    }

    for (int nv = 0; nv < n_vecs; nv += N_TILE_VEC) {
      // Cooperative load of inter[tc, nv..nv+15]: 8 half-warps load up to 8 tokens simultaneously!
      for (int m = hw; m < tc; m += 8) {
        const uint4* im = reinterpret_cast<const uint4*>(inter + static_cast<int64_t>(s_pair[m]) * N);
        s_in[m][hlane] = (nv + hlane < n_vecs) ? __ldg(im + nv + hlane) : make_uint4(0, 0, 0, 0);
      }
      __syncthreads();

      const int idx_n = nv + hlane;
      if (idx_n < n_vecs) {
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
          const int kr = k_base + r;
          if (kr < K) {
            const uint4 wv = __ldg(w2_e + static_cast<int64_t>(kr) * n_vecs + idx_n);
#pragma unroll
            for (int m = 0; m < TM; ++m) {
              if (m < tc) {
                acc[r][m] += dot8_fp16_fp32(s_in[m][hlane], wv);
              }
            }
          }
        }
      }
      __syncthreads();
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
              cache3[static_cast<int64_t>(s_pair[m]) * K + kr] = __float2half(val * s_w[m]);
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 4. Vectorized deterministic FP32 reduction across top_k slots -> out[M, K] (FP16)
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

  const int32_t total_pairs = M * topk;
  const int32_t max_active = E < total_pairs ? E : total_pairs;
  // scratch_i32 layout: active_experts[E] | active_offsets[E+1] | num_active[1] | sorted_pairs[total_pairs]
  const int64_t need_i32 = static_cast<int64_t>(2 * E + 2 + total_pairs);
  TORCH_CHECK(scratch_i32.numel() >= need_i32 && scratch_i32.dtype() == torch::kInt32);

  int32_t* active_experts = scratch_i32.data_ptr<int32_t>();
  int32_t* active_offsets = active_experts + E;
  int32_t* num_active_ptr = active_offsets + (E + 1);
  int32_t* sorted_pairs = num_active_ptr + 1;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

  moe_group_tokens_kernel<512><<<1, 256, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      active_experts,
      active_offsets,
      num_active_ptr,
      sorted_pairs,
      total_pairs,
      E);

  // Dispatch TM based on expected tokens per expert: small M uses TM=2 or 4 (lower regs, higher occupancy)
  const half* x_ptr = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* w1_ptr = reinterpret_cast<const half*>(w1.data_ptr<at::Half>());
  const half* w2_ptr = reinterpret_cast<const half*>(w2.data_ptr<at::Half>());
  half* inter_ptr = reinterpret_cast<half*>(inter.data_ptr<at::Half>());
  half* cache3_ptr = reinterpret_cast<half*>(cache3.data_ptr<at::Half>());
  half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

  if (M <= 16) {
    // Low M: max_active is small (8..128), expose more N-blocks (RPT=1 -> 4 rows/CTA)
    constexpr int TM = 2, NW = 4, RPT1 = 1, RPT2 = 2;
    dim3 g1((N + NW * RPT1 - 1) / (NW * RPT1), max_active);
    moe_w1_silu_kernel<TM, NW, RPT1><<<g1, NW * WARP_SIZE, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
    dim3 g2((K + 8 * RPT2 - 1) / (8 * RPT2), max_active);
    moe_w2_kernel<TM, RPT2><<<g2, 128, 0, stream>>>(
        inter_ptr, w2_ptr, topk_weights.data_ptr<float>(), cache3_ptr,
        active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
  } else {
    // Medium/High decode M (17..128): many active experts, TM=4 amortizes weights over up to 4 tokens
    constexpr int TM = 4, NW = 4, RPT1 = 2, RPT2 = 4;
    dim3 g1((N + NW * RPT1 - 1) / (NW * RPT1), max_active);
    moe_w1_silu_kernel<TM, NW, RPT1><<<g1, NW * WARP_SIZE, 0, stream>>>(
        x_ptr, w1_ptr, inter_ptr, active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K, topk);
    dim3 g2((K + 8 * RPT2 - 1) / (8 * RPT2), max_active);
    moe_w2_kernel<TM, RPT2><<<g2, 128, 0, stream>>>(
        inter_ptr, w2_ptr, topk_weights.data_ptr<float>(), cache3_ptr,
        active_experts, active_offsets, num_active_ptr, sorted_pairs, N, K);
  }

  const int total_vecs = M * (K >> 3);
  moe_sum_vec8_kernel<<<(total_vecs + 255) / 256, 256, 0, stream>>>(cache3_ptr, out_ptr, M, topk, K);

  return out;
}

}  // namespace attpatt_v100
