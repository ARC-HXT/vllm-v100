// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Fused Strict-IEEE FP16/FP32-Accum Normalization & RoPE Kernels:
//   1. rmsnorm_fp16: single-pass register-cached vectorized RMSNorm (w or 1+w).
//   2. fused_add_rmsnorm_fp16: single-pass fused residual-add + RMSNorm (w or 1+w).
//   3. fused_post_add_pre_rmsnorm_fp16: Gemma-4 3-in-1 post_norm(x) + residual -> residual; pre_norm(residual) -> out.
//   4. fused_qk_norm_rope_fp16: 1-warp-per-head zero-syncthreads QK-Norm + optional V-Norm + NeoX/GPT-J RoPE
//      (supports D in {64, 128, 256, 512}, full or partial rotary_dim, optional K/V, arbitrary row strides).
// Strict IEEE math (1.0f / sqrtf, FP32 variance & rotation, RTNE downcasts), <= 8 KiB SMEM, 0 register spills.
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace attpatt_v100 {

__device__ __forceinline__ float nr_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float nr_block_sum_256(float v, float* smem_red) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  v = nr_warp_sum(v);
  if (lane == 0) smem_red[warp] = v;
  __syncthreads();
  float tot = 0.0f;
  if (warp == 0) {
    tot = (lane < 8) ? smem_red[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) smem_red[0] = tot;
  }
  __syncthreads();
  return smem_red[0];
}

// ---------------------------------------------------------------------------
// Kernel 1: Single-Pass Register-Cached RMSNorm (H <= 4096 fast path + general fallback)
// ---------------------------------------------------------------------------
template <bool UNIT_OFFSET>
__global__ void __launch_bounds__(256, 4) rmsnorm_vec8_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    half* __restrict__ out,
    int64_t s_x0,
    int64_t s_o0,
    int32_t H,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int nvec = H >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * s_x0);
  const uint4* wr = reinterpret_cast<const uint4*>(w);
  uint4* orow = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * s_o0);

  __shared__ float s_red[8];

  if (nvec <= 512) {
    // H <= 4096: 1-2 uint4s per thread cached in registers -> ZERO second HBM read of x!
    uint4 xreg[2];
    float ss = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        xreg[it] = __ldg(xr + vc);
        const half2* h2 = reinterpret_cast<const half2*>(&xreg[it]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __half22float2(h2[e]);
          ss = fmaf(f.x, f.x, ss);
          ss = fmaf(f.y, f.y, ss);
        }
      }
    }
    const float inv = 1.0f / sqrtf(nr_block_sum_256(ss, s_red) / static_cast<float>(H) + eps);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 wv = __ldg(wr + vc);
        const half2* xh = reinterpret_cast<const half2*>(&xreg[it]);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        uint4 pack;
        half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 xf = __half22float2(xh[e]);
          const float2 wf = __half22float2(wh[e]);
          const float gx = UNIT_OFFSET ? (1.0f + wf.x) : wf.x;
          const float gy = UNIT_OFFSET ? (1.0f + wf.y) : wf.y;
          oh[e] = __floats2half2_rn(xf.x * inv * gx, xf.y * inv * gy);
        }
        orow[vc] = pack;
      }
    }
    return;
  }

  // General H > 4096 (2-pass, L1-cached on pass 2)
  float ss = 0.0f;
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 xv = __ldg(xr + vc);
    const half2* h2 = reinterpret_cast<const half2*>(&xv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __half22float2(h2[e]);
      ss = fmaf(f.x, f.x, ss);
      ss = fmaf(f.y, f.y, ss);
    }
  }
  const float inv = 1.0f / sqrtf(nr_block_sum_256(ss, s_red) / static_cast<float>(H) + eps);
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 xv = __ldg(xr + vc);
    const uint4 wv = __ldg(wr + vc);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
    const half2* wh = reinterpret_cast<const half2*>(&wv);
    uint4 pack;
    half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __half22float2(xh[e]);
      const float2 wf = __half22float2(wh[e]);
      const float gx = UNIT_OFFSET ? (1.0f + wf.x) : wf.x;
      const float gy = UNIT_OFFSET ? (1.0f + wf.y) : wf.y;
      oh[e] = __floats2half2_rn(xf.x * inv * gx, xf.y * inv * gy);
    }
    orow[vc] = pack;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Single-Pass Fused Residual-Add + RMSNorm (in-place on x & residual)
//   s = x + residual (FP32); residual = fp16(s); x = fp16(s * inv_rms * (UNIT_OFFSET ? 1+w : w))
// ---------------------------------------------------------------------------
template <bool UNIT_OFFSET>
__global__ void __launch_bounds__(256, 4) fused_add_rmsnorm_vec8_kernel(
    half* __restrict__ x,
    half* __restrict__ residual,
    const half* __restrict__ w,
    int64_t s_x0,
    int64_t s_r0,
    int32_t H,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int nvec = H >> 3;
  uint4* xr = reinterpret_cast<uint4*>(x + static_cast<int64_t>(row) * s_x0);
  uint4* rr = reinterpret_cast<uint4*>(residual + static_cast<int64_t>(row) * s_r0);
  const uint4* wr = reinterpret_cast<const uint4*>(w);

  __shared__ float s_red[8];

  if (nvec <= 512) {
    // H <= 4096: keep exact FP32 sum in 16 registers -> ZERO second HBM read!
    float sf[2][8];
    float ss = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 xv = xr[vc];
        const uint4 rv = rr[vc];
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* rh = reinterpret_cast<const half2*>(&rv);
        uint4 rpack;
        half2* rph = reinterpret_cast<half2*>(&rpack);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 xf = __half22float2(xh[e]);
          const float2 rf = __half22float2(rh[e]);
          const float sx = xf.x + rf.x;
          const float sy = xf.y + rf.y;
          sf[it][2 * e] = sx;
          sf[it][2 * e + 1] = sy;
          ss = fmaf(sx, sx, ss);
          ss = fmaf(sy, sy, ss);
          rph[e] = __floats2half2_rn(sx, sy);
        }
        rr[vc] = rpack;
      }
    }
    const float inv = 1.0f / sqrtf(nr_block_sum_256(ss, s_red) / static_cast<float>(H) + eps);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 wv = __ldg(wr + vc);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        uint4 xpack;
        half2* xph = reinterpret_cast<half2*>(&xpack);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 wf = __half22float2(wh[e]);
          const float gx = UNIT_OFFSET ? (1.0f + wf.x) : wf.x;
          const float gy = UNIT_OFFSET ? (1.0f + wf.y) : wf.y;
          xph[e] = __floats2half2_rn(sf[it][2 * e] * inv * gx, sf[it][2 * e + 1] * inv * gy);
        }
        xr[vc] = xpack;
      }
    }
    return;
  }

  // General H > 4096
  float ss = 0.0f;
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 xv = xr[vc];
    const uint4 rv = rr[vc];
    const half2* xh = reinterpret_cast<const half2*>(&xv);
    const half2* rh = reinterpret_cast<const half2*>(&rv);
    uint4 rpack;
    half2* rph = reinterpret_cast<half2*>(&rpack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __half22float2(xh[e]);
      const float2 rf = __half22float2(rh[e]);
      const float sx = xf.x + rf.x;
      const float sy = xf.y + rf.y;
      ss = fmaf(sx, sx, ss);
      ss = fmaf(sy, sy, ss);
      rph[e] = __floats2half2_rn(sx, sy);
    }
    rr[vc] = rpack;
  }
  const float inv = 1.0f / sqrtf(nr_block_sum_256(ss, s_red) / static_cast<float>(H) + eps);
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 rv = rr[vc];
    const uint4 wv = __ldg(wr + vc);
    const half2* rh = reinterpret_cast<const half2*>(&rv);
    const half2* wh = reinterpret_cast<const half2*>(&wv);
    uint4 xpack;
    half2* xph = reinterpret_cast<half2*>(&xpack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 rf = __half22float2(rh[e]);
      const float2 wf = __half22float2(wh[e]);
      const float gx = UNIT_OFFSET ? (1.0f + wf.x) : wf.x;
      const float gy = UNIT_OFFSET ? (1.0f + wf.y) : wf.y;
      xph[e] = __floats2half2_rn(rf.x * inv * gx, rf.y * inv * gy);
    }
    xr[vc] = xpack;
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Gemma-4 3-in-1 Fused post_norm(x) + residual -> residual; pre_norm(residual) -> out
//   Eliminates 2 kernel launches + 2 full HBM roundtrips per attention/MLP sublayer!
// ---------------------------------------------------------------------------
template <bool UNIT_OFFSET>
__global__ void __launch_bounds__(256, 4) fused_post_add_pre_rmsnorm_vec8_kernel(
    const half* __restrict__ x,
    const half* __restrict__ residual,
    const half* __restrict__ w_post,
    const half* __restrict__ w_pre,
    half* __restrict__ out,
    half* __restrict__ new_residual,
    int64_t s_x0,
    int64_t s_r0,
    int64_t s_o0,
    int64_t s_nr0,
    int32_t H,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int nvec = H >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * s_x0);
  const uint4* rr = reinterpret_cast<const uint4*>(residual + static_cast<int64_t>(row) * s_r0);
  const uint4* wpr = reinterpret_cast<const uint4*>(w_post);
  const uint4* wnr = reinterpret_cast<const uint4*>(w_pre);
  uint4* orow = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * s_o0);
  uint4* nrr = reinterpret_cast<uint4*>(new_residual + static_cast<int64_t>(row) * s_nr0);

  __shared__ float s_red[8];

  if (nvec <= 512) {
    float buf[2][8];
    float ss1 = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 xv = __ldg(xr + vc);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 xf = __half22float2(xh[e]);
          buf[it][2 * e] = xf.x;
          buf[it][2 * e + 1] = xf.y;
          ss1 = fmaf(xf.x, xf.x, ss1);
          ss1 = fmaf(xf.y, xf.y, ss1);
        }
      }
    }
    const float inv1 = 1.0f / sqrtf(nr_block_sum_256(ss1, s_red) / static_cast<float>(H) + eps);

    float ss2 = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 rv = __ldg(rr + vc);
        const uint4 wpv = __ldg(wpr + vc);
        const half2* rh = reinterpret_cast<const half2*>(&rv);
        const half2* wph = reinterpret_cast<const half2*>(&wpv);
        uint4 rpack;
        half2* rph = reinterpret_cast<half2*>(&rpack);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 rf = __half22float2(rh[e]);
          const float2 wpf = __half22float2(wph[e]);
          const float gx = UNIT_OFFSET ? (1.0f + wpf.x) : wpf.x;
          const float gy = UNIT_OFFSET ? (1.0f + wpf.y) : wpf.y;
          const float sx = rf.x + buf[it][2 * e] * inv1 * gx;
          const float sy = rf.y + buf[it][2 * e + 1] * inv1 * gy;
          buf[it][2 * e] = sx;
          buf[it][2 * e + 1] = sy;
          ss2 = fmaf(sx, sx, ss2);
          ss2 = fmaf(sy, sy, ss2);
          rph[e] = __floats2half2_rn(sx, sy);
        }
        nrr[vc] = rpack;
      }
    }
    const float inv2 = 1.0f / sqrtf(nr_block_sum_256(ss2, s_red) / static_cast<float>(H) + eps);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 wnv = __ldg(wnr + vc);
        const half2* wnh = reinterpret_cast<const half2*>(&wnv);
        uint4 opack;
        half2* oph = reinterpret_cast<half2*>(&opack);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 wnf = __half22float2(wnh[e]);
          const float gx = UNIT_OFFSET ? (1.0f + wnf.x) : wnf.x;
          const float gy = UNIT_OFFSET ? (1.0f + wnf.y) : wnf.y;
          oph[e] = __floats2half2_rn(buf[it][2 * e] * inv2 * gx, buf[it][2 * e + 1] * inv2 * gy);
        }
        orow[vc] = opack;
      }
    }
    return;
  }

  // General H > 4096
  float ss1 = 0.0f;
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 xv = __ldg(xr + vc);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __half22float2(xh[e]);
      ss1 = fmaf(xf.x, xf.x, ss1);
      ss1 = fmaf(xf.y, xf.y, ss1);
    }
  }
  const float inv1 = 1.0f / sqrtf(nr_block_sum_256(ss1, s_red) / static_cast<float>(H) + eps);

  float ss2 = 0.0f;
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 xv = __ldg(xr + vc);
    const uint4 rv = __ldg(rr + vc);
    const uint4 wpv = __ldg(wpr + vc);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
    const half2* rh = reinterpret_cast<const half2*>(&rv);
    const half2* wph = reinterpret_cast<const half2*>(&wpv);
    uint4 rpack;
    half2* rph = reinterpret_cast<half2*>(&rpack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __half22float2(xh[e]);
      const float2 rf = __half22float2(rh[e]);
      const float2 wpf = __half22float2(wph[e]);
      const float gx = UNIT_OFFSET ? (1.0f + wpf.x) : wpf.x;
      const float gy = UNIT_OFFSET ? (1.0f + wpf.y) : wpf.y;
      const float sx = rf.x + xf.x * inv1 * gx;
      const float sy = rf.y + xf.y * inv1 * gy;
      ss2 = fmaf(sx, sx, ss2);
      ss2 = fmaf(sy, sy, ss2);
      rph[e] = __floats2half2_rn(sx, sy);
    }
    nrr[vc] = rpack;
  }
  const float inv2 = 1.0f / sqrtf(nr_block_sum_256(ss2, s_red) / static_cast<float>(H) + eps);

  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 rv = nrr[vc];
    const uint4 wnv = __ldg(wnr + vc);
    const half2* rh = reinterpret_cast<const half2*>(&rv);
    const half2* wnh = reinterpret_cast<const half2*>(&wnv);
    uint4 opack;
    half2* oph = reinterpret_cast<half2*>(&opack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 rf = __half22float2(rh[e]);
      const float2 wnf = __half22float2(wnh[e]);
      const float gx = UNIT_OFFSET ? (1.0f + wnf.x) : wnf.x;
      const float gy = UNIT_OFFSET ? (1.0f + wnf.y) : wnf.y;
      oph[e] = __floats2half2_rn(rf.x * inv2 * gx, rf.y * inv2 * gy);
    }
    orow[vc] = opack;
  }
}

// ---------------------------------------------------------------------------
// Kernel 4: 1-Warp-Per-Head Zero-Syncthreads Fused QK-Norm + optional V-Norm + RoPE
//   4 warps/CTA (128 threads), SMEM <= 8 KiB, coalesced uint4 loads/stores, arbitrary row strides.
//   Supports D in {64, 128, 256, 512}, full/partial rotary_dim, NeoX/GPT-J, FP16/FP32 cos_sin_cache.
// ---------------------------------------------------------------------------
template <int D, bool UNIT_OFFSET, bool IS_NEOX, bool COS_SIN_FP32>
__global__ void __launch_bounds__(128, 8) fused_qk_norm_rope_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    half* __restrict__ v,
    const half* __restrict__ q_w,
    const half* __restrict__ k_w,
    const int64_t* __restrict__ positions,
    const void* __restrict__ cos_sin_cache,
    int64_t s_q0,
    int64_t s_k0,
    int64_t s_v0,
    int32_t num_tokens,
    int32_t Hq,
    int32_t Hkv_k,
    int32_t Hkv_v,
    int32_t rotary_dim,
    float eps) {
  constexpr int WARPS = 4;
  constexpr int NVEC = D / 8;  // 8, 16, 32, 64

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_h = Hq + Hkv_k + Hkv_v;
  const int g_idx = blockIdx.x * WARPS + warp;
  if (g_idx >= num_tokens * total_h) return;

  const int tok = g_idx / total_h;
  const int h_local = g_idx - tok * total_h;

  half* head_ptr;
  const half* w_ptr;
  bool do_rope;
  if (h_local < Hq) {
    head_ptr = q + static_cast<int64_t>(tok) * s_q0 + static_cast<int64_t>(h_local) * D;
    w_ptr = q_w;
    do_rope = true;
  } else if (h_local < Hq + Hkv_k) {
    const int kh = h_local - Hq;
    head_ptr = k + static_cast<int64_t>(tok) * s_k0 + static_cast<int64_t>(kh) * D;
    w_ptr = k_w;
    do_rope = true;
  } else {
    const int vh = h_local - Hq - Hkv_k;
    head_ptr = v + static_cast<int64_t>(tok) * s_v0 + static_cast<int64_t>(vh) * D;
    w_ptr = nullptr;
    do_rope = false;
  }

  __shared__ float s_x[WARPS][D];
  float* wx = s_x[warp];

  uint4* hu = reinterpret_cast<uint4*>(head_ptr);
  float ss = 0.0f;
#pragma unroll
  for (int vc = lane; vc < NVEC; vc += 32) {
    const uint4 raw = hu[vc];
    const half2* h2 = reinterpret_cast<const half2*>(&raw);
    const int base = vc * 8;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __half22float2(h2[e]);
      wx[base + 2 * e] = f.x;
      wx[base + 2 * e + 1] = f.y;
      ss = fmaf(f.x, f.x, ss);
      ss = fmaf(f.y, f.y, ss);
    }
  }

  const float inv = 1.0f / sqrtf(nr_warp_sum(ss) / static_cast<float>(D) + eps);

  if (!do_rope) {
    // V-norm (no learnable weight, no RoPE) -> direct coalesced writeback!
#pragma unroll
    for (int vc = lane; vc < NVEC; vc += 32) {
      const int base = vc * 8;
      uint4 pack;
      half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        oh[e] = __floats2half2_rn(wx[base + 2 * e] * inv, wx[base + 2 * e + 1] * inv);
      }
      hu[vc] = pack;
    }
    return;
  }

  // Apply RMSNorm scale (with optional learnable weight) in SMEM
  if (w_ptr != nullptr) {
    const uint4* wu = reinterpret_cast<const uint4*>(w_ptr);
#pragma unroll
    for (int vc = lane; vc < NVEC; vc += 32) {
      const uint4 wv = __ldg(wu + vc);
      const half2* wh = reinterpret_cast<const half2*>(&wv);
      const int base = vc * 8;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 wf = __half22float2(wh[e]);
        const float gx = UNIT_OFFSET ? (1.0f + wf.x) : wf.x;
        const float gy = UNIT_OFFSET ? (1.0f + wf.y) : wf.y;
        wx[base + 2 * e] *= (inv * gx);
        wx[base + 2 * e + 1] *= (inv * gy);
      }
    }
  } else {
#pragma unroll
    for (int vc = lane; vc < NVEC; vc += 32) {
      const int base = vc * 8;
#pragma unroll
      for (int e = 0; e < 8; ++e) wx[base + e] *= inv;
    }
  }
  __syncwarp();

  // Apply RoPE in strict FP32 on [0 .. rotary_dim)
  const int64_t pos = __ldg(positions + tok);
  const int half_rot = rotary_dim >> 1;
  const int64_t cs_off = pos * rotary_dim;
  for (int d = lane; d < half_rot; d += 32) {
    float c, s;
    if constexpr (COS_SIN_FP32) {
      const float* cs = reinterpret_cast<const float*>(cos_sin_cache) + cs_off;
      c = __ldg(cs + d);
      s = __ldg(cs + half_rot + d);
    } else {
      const half* cs = reinterpret_cast<const half*>(cos_sin_cache) + cs_off;
      c = __half2float(__ldg(cs + d));
      s = __half2float(__ldg(cs + half_rot + d));
    }
    const int i1 = IS_NEOX ? d : (2 * d);
    const int i2 = IS_NEOX ? (d + half_rot) : (2 * d + 1);
    const float v1 = wx[i1];
    const float v2 = wx[i2];
    wx[i1] = fmaf(v1, c, -v2 * s);
    wx[i2] = fmaf(v2, c, v1 * s);
  }
  __syncwarp();

  // Coalesced uint4 writeback
#pragma unroll
  for (int vc = lane; vc < NVEC; vc += 32) {
    const int base = vc * 8;
    uint4 pack;
    half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      oh[e] = __floats2half2_rn(wx[base + 2 * e], wx[base + 2 * e + 1]);
    }
    hu[vc] = pack;
  }
}

// ---------------------------------------------------------------------------
// Kernel 5: Gemma-4 Fused post_norm(x) + residual -> (* optional scalar) -> out
//   Single-pass register-cached for H <= 4096; replaces Inductor triton_red!
// ---------------------------------------------------------------------------
template <bool UNIT_OFFSET, bool HAS_SCALE, bool SCALE_FP16>
__global__ void __launch_bounds__(256, 4) fused_post_add_scale_rmsnorm_vec8_kernel(
    const half* __restrict__ x,
    const half* __restrict__ residual,
    const half* __restrict__ w_post,
    const void* __restrict__ scale_ptr,
    half* __restrict__ out,
    int64_t s_x0,
    int64_t s_r0,
    int64_t s_o0,
    int32_t H,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int nvec = H >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * s_x0);
  const uint4* rr = reinterpret_cast<const uint4*>(residual + static_cast<int64_t>(row) * s_r0);
  const uint4* wpr = reinterpret_cast<const uint4*>(w_post);
  uint4* orow = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * s_o0);
  const float lscale = HAS_SCALE
                           ? (SCALE_FP16 ? __half2float(__ldg(reinterpret_cast<const half*>(scale_ptr)))
                                         : __ldg(reinterpret_cast<const float*>(scale_ptr)))
                           : 1.0f;

  __shared__ float s_red[8];

  if (nvec <= 512) {
    uint4 xreg[2];
    float ss = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        xreg[it] = __ldg(xr + vc);
        const half2* h2 = reinterpret_cast<const half2*>(&xreg[it]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __half22float2(h2[e]);
          ss = fmaf(f.x, f.x, ss);
          ss = fmaf(f.y, f.y, ss);
        }
      }
    }
    const float inv = 1.0f / sqrtf(nr_block_sum_256(ss, s_red) / static_cast<float>(H) + eps);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 rv = __ldg(rr + vc);
        const uint4 wpv = __ldg(wpr + vc);
        const half2* xh = reinterpret_cast<const half2*>(&xreg[it]);
        const half2* rh = reinterpret_cast<const half2*>(&rv);
        const half2* wph = reinterpret_cast<const half2*>(&wpv);
        uint4 pack;
        half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 xf = __half22float2(xh[e]);
          const float2 rf = __half22float2(rh[e]);
          const float2 wpf = __half22float2(wph[e]);
          const float gx = UNIT_OFFSET ? (1.0f + wpf.x) : wpf.x;
          const float gy = UNIT_OFFSET ? (1.0f + wpf.y) : wpf.y;
          float sx = rf.x + xf.x * inv * gx;
          float sy = rf.y + xf.y * inv * gy;
          if constexpr (HAS_SCALE) {
            sx *= lscale;
            sy *= lscale;
          }
          oh[e] = __floats2half2_rn(sx, sy);
        }
        orow[vc] = pack;
      }
    }
    return;
  }

  // General H > 4096
  float ss = 0.0f;
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 xv = __ldg(xr + vc);
    const half2* h2 = reinterpret_cast<const half2*>(&xv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __half22float2(h2[e]);
      ss = fmaf(f.x, f.x, ss);
      ss = fmaf(f.y, f.y, ss);
    }
  }
  const float inv = 1.0f / sqrtf(nr_block_sum_256(ss, s_red) / static_cast<float>(H) + eps);
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 xv = __ldg(xr + vc);
    const uint4 rv = __ldg(rr + vc);
    const uint4 wpv = __ldg(wpr + vc);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
    const half2* rh = reinterpret_cast<const half2*>(&rv);
    const half2* wph = reinterpret_cast<const half2*>(&wpv);
    uint4 pack;
    half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __half22float2(xh[e]);
      const float2 rf = __half22float2(rh[e]);
      const float2 wpf = __half22float2(wph[e]);
      const float gx = UNIT_OFFSET ? (1.0f + wpf.x) : wpf.x;
      const float gy = UNIT_OFFSET ? (1.0f + wpf.y) : wpf.y;
      float sx = rf.x + xf.x * inv * gx;
      float sy = rf.y + xf.y * inv * gy;
      if constexpr (HAS_SCALE) {
        sx *= lscale;
        sy *= lscale;
      }
      oh[e] = __floats2half2_rn(sx, sy);
    }
    orow[vc] = pack;
  }
}

// ---------------------------------------------------------------------------
// Kernel 6: Gemma-4 Cross-Layer 4-in-1 Fused Kernel:
//   s = (post_norm(x, w_post) + residual) * scale -> new_residual;
//   out = pre_norm(s, w_pre)
// ---------------------------------------------------------------------------
template <bool UNIT_OFFSET, bool SCALE_FP16>
__global__ void __launch_bounds__(256, 4) fused_post_add_scale_pre_rmsnorm_vec8_kernel(
    const half* __restrict__ x,
    const half* __restrict__ residual,
    const half* __restrict__ w_post,
    const half* __restrict__ w_pre,
    const void* __restrict__ scale_ptr,
    half* __restrict__ out,
    half* __restrict__ new_residual,
    int64_t s_x0,
    int64_t s_r0,
    int64_t s_o0,
    int64_t s_nr0,
    int32_t H,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int nvec = H >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * s_x0);
  const uint4* rr = reinterpret_cast<const uint4*>(residual + static_cast<int64_t>(row) * s_r0);
  const uint4* wpr = reinterpret_cast<const uint4*>(w_post);
  const uint4* wnr = reinterpret_cast<const uint4*>(w_pre);
  uint4* orow = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * s_o0);
  uint4* nrr = reinterpret_cast<uint4*>(new_residual + static_cast<int64_t>(row) * s_nr0);
  const float lscale = SCALE_FP16 ? __half2float(__ldg(reinterpret_cast<const half*>(scale_ptr)))
                                  : __ldg(reinterpret_cast<const float*>(scale_ptr));

  __shared__ float s_red[8];

  if (nvec <= 512) {
    float buf[2][8];
    float ss1 = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 xv = __ldg(xr + vc);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 xf = __half22float2(xh[e]);
          buf[it][2 * e] = xf.x;
          buf[it][2 * e + 1] = xf.y;
          ss1 = fmaf(xf.x, xf.x, ss1);
          ss1 = fmaf(xf.y, xf.y, ss1);
        }
      }
    }
    const float inv1 = 1.0f / sqrtf(nr_block_sum_256(ss1, s_red) / static_cast<float>(H) + eps);

    float ss2 = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 rv = __ldg(rr + vc);
        const uint4 wpv = __ldg(wpr + vc);
        const half2* rh = reinterpret_cast<const half2*>(&rv);
        const half2* wph = reinterpret_cast<const half2*>(&wpv);
        uint4 rpack;
        half2* rph = reinterpret_cast<half2*>(&rpack);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 rf = __half22float2(rh[e]);
          const float2 wpf = __half22float2(wph[e]);
          const float gx = UNIT_OFFSET ? (1.0f + wpf.x) : wpf.x;
          const float gy = UNIT_OFFSET ? (1.0f + wpf.y) : wpf.y;
          const float sx = (rf.x + buf[it][2 * e] * inv1 * gx) * lscale;
          const float sy = (rf.y + buf[it][2 * e + 1] * inv1 * gy) * lscale;
          buf[it][2 * e] = sx;
          buf[it][2 * e + 1] = sy;
          ss2 = fmaf(sx, sx, ss2);
          ss2 = fmaf(sy, sy, ss2);
          rph[e] = __floats2half2_rn(sx, sy);
        }
        nrr[vc] = rpack;
      }
    }
    const float inv2 = 1.0f / sqrtf(nr_block_sum_256(ss2, s_red) / static_cast<float>(H) + eps);

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vc = tid + it * 256;
      if (vc < nvec) {
        const uint4 wnv = __ldg(wnr + vc);
        const half2* wnh = reinterpret_cast<const half2*>(&wnv);
        uint4 opack;
        half2* oph = reinterpret_cast<half2*>(&opack);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 wnf = __half22float2(wnh[e]);
          const float gx = UNIT_OFFSET ? (1.0f + wnf.x) : wnf.x;
          const float gy = UNIT_OFFSET ? (1.0f + wnf.y) : wnf.y;
          oph[e] = __floats2half2_rn(buf[it][2 * e] * inv2 * gx, buf[it][2 * e + 1] * inv2 * gy);
        }
        orow[vc] = opack;
      }
    }
    return;
  }

  // General H > 4096
  float ss1 = 0.0f;
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 xv = __ldg(xr + vc);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __half22float2(xh[e]);
      ss1 = fmaf(xf.x, xf.x, ss1);
      ss1 = fmaf(xf.y, xf.y, ss1);
    }
  }
  const float inv1 = 1.0f / sqrtf(nr_block_sum_256(ss1, s_red) / static_cast<float>(H) + eps);

  float ss2 = 0.0f;
  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 xv = __ldg(xr + vc);
    const uint4 rv = __ldg(rr + vc);
    const uint4 wpv = __ldg(wpr + vc);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
    const half2* rh = reinterpret_cast<const half2*>(&rv);
    const half2* wph = reinterpret_cast<const half2*>(&wpv);
    uint4 rpack;
    half2* rph = reinterpret_cast<half2*>(&rpack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __half22float2(xh[e]);
      const float2 rf = __half22float2(rh[e]);
      const float2 wpf = __half22float2(wph[e]);
      const float gx = UNIT_OFFSET ? (1.0f + wpf.x) : wpf.x;
      const float gy = UNIT_OFFSET ? (1.0f + wpf.y) : wpf.y;
      const float sx = (rf.x + xf.x * inv1 * gx) * lscale;
      const float sy = (rf.y + xf.y * inv1 * gy) * lscale;
      ss2 = fmaf(sx, sx, ss2);
      ss2 = fmaf(sy, sy, ss2);
      rph[e] = __floats2half2_rn(sx, sy);
    }
    nrr[vc] = rpack;
  }
  const float inv2 = 1.0f / sqrtf(nr_block_sum_256(ss2, s_red) / static_cast<float>(H) + eps);

  for (int vc = tid; vc < nvec; vc += 256) {
    const uint4 rv = nrr[vc];
    const uint4 wnv = __ldg(wnr + vc);
    const half2* rh = reinterpret_cast<const half2*>(&rv);
    const half2* wnh = reinterpret_cast<const half2*>(&wnv);
    uint4 opack;
    half2* oph = reinterpret_cast<half2*>(&opack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 rf = __half22float2(rh[e]);
      const float2 wnf = __half22float2(wnh[e]);
      const float gx = UNIT_OFFSET ? (1.0f + wnf.x) : wnf.x;
      const float gy = UNIT_OFFSET ? (1.0f + wnf.y) : wnf.y;
      oph[e] = __floats2half2_rn(rf.x * inv2 * gx, rf.y * inv2 * gy);
    }
    orow[vc] = opack;
  }
}

// ---------------------------------------------------------------------------
// Kernel 7: Zero-SMEM 16-Threads-Per-Head Fused GDN Gated RMSNorm (D = 128)
//   Replaces 1-warp Triton _fused_gdn_gated_rms_norm_kernel (65536 CTAs -> 8 heads/CTA uint4!)
//   Supports in-place out == x, strided z, FP16 or FP32 weight, norm_before_gate, silu/sigmoid.
// ---------------------------------------------------------------------------
template <bool WEIGHT_FP32, bool NORM_BEFORE_GATE, bool IS_SILU>
__global__ void __launch_bounds__(128, 8) fused_gdn_gated_rmsnorm_d128_kernel(
    const half* __restrict__ x,
    const half* __restrict__ z,
    const void* __restrict__ weight,
    half* __restrict__ out,
    int64_t s_x0,
    int64_t s_z0,
    int64_t s_o0,
    int32_t M,
    int32_t num_v_heads,
    float eps) {
  const int tid = threadIdx.x;
  const int sub_h = tid >> 4;   // 0..7 heads per CTA
  const int lane16 = tid & 15;  // 0..15 threads per head (8 halves/thread = 128)
  const int g_idx = blockIdx.x * 8 + sub_h;
  if (g_idx >= M * num_v_heads) return;

  const int tok = g_idx / num_v_heads;
  const int hv = g_idx - tok * num_v_heads;
  const int col = hv * 128 + lane16 * 8;
  const unsigned sub_mask = (sub_h & 1) ? 0xffff0000u : 0x0000ffffu;

  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(tok) * s_x0 + col));
  const uint4 zv = __ldg(reinterpret_cast<const uint4*>(z + static_cast<int64_t>(tok) * s_z0 + col));
  const half2* xh = reinterpret_cast<const half2*>(&xv);
  const half2* zh = reinterpret_cast<const half2*>(&zv);

  float xf[8], zf[8];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 fx = __half22float2(xh[p]);
    const float2 fz = __half22float2(zh[p]);
    xf[2 * p] = fx.x;
    xf[2 * p + 1] = fx.y;
    zf[2 * p] = fz.x;
    zf[2 * p + 1] = fz.y;
  }

  auto gate_fn = [](float gv) -> float {
    const float sig = 1.0f / (1.0f + expf(-gv));
    return IS_SILU ? (gv * sig) : sig;
  };

  if constexpr (!NORM_BEFORE_GATE) {
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] *= gate_fn(zf[e]);
  }

  float ss = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) ss = fmaf(xf[e], xf[e], ss);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(sub_mask, ss, o);
  const float inv = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);

  float wf[8];
  if constexpr (WEIGHT_FP32) {
    const float4* wp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(weight) + lane16 * 8);
    const float4 w0 = __ldg(wp);
    const float4 w1 = __ldg(wp + 1);
    wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
    wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
  } else {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(weight) + lane16 * 8));
    const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 fw = __half22float2(wh[p]);
      wf[2 * p] = fw.x;
      wf[2 * p + 1] = fw.y;
    }
  }

  uint4 opack;
  half2* oh = reinterpret_cast<half2*>(&opack);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    float y0 = xf[2 * p] * inv * wf[2 * p];
    float y1 = xf[2 * p + 1] * inv * wf[2 * p + 1];
    if constexpr (NORM_BEFORE_GATE) {
      y0 *= gate_fn(zf[2 * p]);
      y1 *= gate_fn(zf[2 * p + 1]);
    }
    oh[p] = __floats2half2_rn(y0, y1);
  }
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(tok) * s_o0 + col) = opack;
}

// ---------------------------------------------------------------------------
// Host Dispatch Wrappers (100% Dynamo / AOTAutograd / CUDA-Graph friendly:
// zero aliased mutable inputs, clean Meta impls registered in v100_ops_bind.cpp)
// ---------------------------------------------------------------------------
at::Tensor rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    bool unit_offset) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2 && x.stride(1) == 1);
  TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kFloat16 && weight.is_contiguous());
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0,
              "rmsnorm_fp16 requires H and row stride divisible by 8");
  at::Tensor out = at::empty({M, H}, x.options());
  if (M == 0) return out;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* wp = reinterpret_cast<const half*>(weight.data_ptr<at::Half>());
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  if (unit_offset) {
    rmsnorm_vec8_kernel<true><<<M, 256, 0, stream>>>(xp, wp, op, x.stride(0), out.stride(0), H, static_cast<float>(eps));
  } else {
    rmsnorm_vec8_kernel<false><<<M, 256, 0, stream>>>(xp, wp, op, x.stride(0), out.stride(0), H, static_cast<float>(eps));
  }
  return out;
}

void fused_add_rmsnorm_fp16(
    at::Tensor& x,
    at::Tensor& residual,
    const at::Tensor& weight,
    double eps,
    bool unit_offset) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2 && x.stride(1) == 1);
  TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kFloat16 && residual.dim() == 2 && residual.stride(1) == 1);
  TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kFloat16 && weight.is_contiguous());
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0 && (residual.stride(0) & 7) == 0,
              "fused_add_rmsnorm_fp16 requires H and row strides divisible by 8");
  if (M == 0) return;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  half* xp = reinterpret_cast<half*>(x.data_ptr<at::Half>());
  half* rp = reinterpret_cast<half*>(residual.data_ptr<at::Half>());
  const half* wp = reinterpret_cast<const half*>(weight.data_ptr<at::Half>());
  if (unit_offset) {
    fused_add_rmsnorm_vec8_kernel<true><<<M, 256, 0, stream>>>(xp, rp, wp, x.stride(0), residual.stride(0), H, static_cast<float>(eps));
  } else {
    fused_add_rmsnorm_vec8_kernel<false><<<M, 256, 0, stream>>>(xp, rp, wp, x.stride(0), residual.stride(0), H, static_cast<float>(eps));
  }
}

std::tuple<at::Tensor, at::Tensor> fused_post_add_pre_rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& w_post,
    const at::Tensor& w_pre,
    double eps,
    bool unit_offset) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2 && x.stride(1) == 1);
  TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kFloat16 && residual.dim() == 2 && residual.stride(1) == 1);
  TORCH_CHECK(w_post.is_cuda() && w_post.dtype() == torch::kFloat16 && w_post.is_contiguous());
  TORCH_CHECK(w_pre.is_cuda() && w_pre.dtype() == torch::kFloat16 && w_pre.is_contiguous());
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0 && (residual.stride(0) & 7) == 0,
              "fused_post_add_pre_rmsnorm_fp16 requires H and row strides divisible by 8");
  at::Tensor out = at::empty({M, H}, x.options());
  at::Tensor new_res = at::empty({M, H}, residual.options());
  if (M == 0) return {out, new_res};
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* rp = reinterpret_cast<const half*>(residual.data_ptr<at::Half>());
  const half* wpp = reinterpret_cast<const half*>(w_post.data_ptr<at::Half>());
  const half* wnp = reinterpret_cast<const half*>(w_pre.data_ptr<at::Half>());
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  half* nrp = reinterpret_cast<half*>(new_res.data_ptr<at::Half>());
  if (unit_offset) {
    fused_post_add_pre_rmsnorm_vec8_kernel<true><<<M, 256, 0, stream>>>(
        xp, rp, wpp, wnp, op, nrp, x.stride(0), residual.stride(0), out.stride(0), new_res.stride(0), H, static_cast<float>(eps));
  } else {
    fused_post_add_pre_rmsnorm_vec8_kernel<false><<<M, 256, 0, stream>>>(
        xp, rp, wpp, wnp, op, nrp, x.stride(0), residual.stride(0), out.stride(0), new_res.stride(0), H, static_cast<float>(eps));
  }
  return {out, new_res};
}

template <int D>
static void dispatch_qk_norm_rope(
    half* qp, half* kp, half* vp,
    const half* qwp, const half* kwp,
    const int64_t* pos, const void* cs,
    int64_t sq0, int64_t sk0, int64_t sv0,
    int32_t T, int32_t Hq, int32_t Hk, int32_t Hv,
    int32_t rotary_dim, float eps,
    bool unit_offset, bool is_neox, bool cs_fp32, cudaStream_t stream) {
  const int32_t blocks = (T * (Hq + Hk + Hv) + 3) / 4;
#define LAUNCH_QK(UO, NX, F32) \
  fused_qk_norm_rope_kernel<D, UO, NX, F32><<<blocks, 128, 0, stream>>>( \
      qp, kp, vp, qwp, kwp, pos, cs, sq0, sk0, sv0, T, Hq, Hk, Hv, rotary_dim, eps)
  if (is_neox) {
    if (unit_offset) {
      if (cs_fp32) LAUNCH_QK(true, true, true);
      else LAUNCH_QK(true, true, false);
    } else {
      if (cs_fp32) LAUNCH_QK(false, true, true);
      else LAUNCH_QK(false, true, false);
    }
  } else {
    if (unit_offset) {
      if (cs_fp32) LAUNCH_QK(true, false, true);
      else LAUNCH_QK(true, false, false);
    } else {
      if (cs_fp32) LAUNCH_QK(false, false, true);
      else LAUNCH_QK(false, false, false);
    }
  }
#undef LAUNCH_QK
}

void fused_qkv_norm_rope_fp16(
    at::Tensor& qkv,
    const c10::optional<at::Tensor>& q_w,
    const c10::optional<at::Tensor>& k_w,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    int64_t q_size,
    int64_t kv_size,
    int64_t head_dim,
    int64_t rotary_dim,
    double eps,
    bool unit_offset,
    bool is_neox,
    bool has_v_norm) {
  TORCH_CHECK(qkv.is_cuda() && qkv.dtype() == torch::kFloat16 && qkv.dim() == 2 && qkv.stride(1) == 1);
  TORCH_CHECK(positions.is_cuda() && positions.dtype() == torch::kInt64 && positions.is_contiguous());
  TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.is_contiguous() &&
              (cos_sin_cache.dtype() == torch::kFloat16 || cos_sin_cache.dtype() == torch::kFloat32));
  TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512,
              "fused_qkv_norm_rope_fp16 supports head_dim in {64, 128, 256, 512}");
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim & 1) == 0);
  TORCH_CHECK(q_size > 0 && q_size % head_dim == 0 && kv_size >= 0 && kv_size % head_dim == 0);
  TORCH_CHECK(qkv.size(1) >= q_size + (kv_size > 0 ? (has_v_norm ? 2 * kv_size : kv_size) : 0));
  const int32_t T = static_cast<int32_t>(qkv.size(0));
  if (T == 0) return;

  const int32_t Hq = static_cast<int32_t>(q_size / head_dim);
  const int32_t Hk = static_cast<int32_t>(kv_size / head_dim);
  const int32_t Hv = (has_v_norm && Hk > 0) ? Hk : 0;
  const int64_t s0 = qkv.stride(0);
  half* base = reinterpret_cast<half*>(qkv.data_ptr<at::Half>());
  half* qp = base;
  half* kp = (Hk > 0) ? (base + q_size) : nullptr;
  half* vp = (Hv > 0) ? (base + q_size + kv_size) : nullptr;

  const half* qwp = (q_w.has_value() && q_w.value().defined())
                        ? reinterpret_cast<const half*>(q_w.value().data_ptr<at::Half>())
                        : nullptr;
  const half* kwp = (k_w.has_value() && k_w.value().defined())
                        ? reinterpret_cast<const half*>(k_w.value().data_ptr<at::Half>())
                        : nullptr;
  const int64_t* pos = positions.data_ptr<int64_t>();
  const bool cs_fp32 = (cos_sin_cache.dtype() == torch::kFloat32);
  const void* cs = cos_sin_cache.data_ptr();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qkv.device().index()).stream();

  if (head_dim == 64) {
    dispatch_qk_norm_rope<64>(qp, kp, vp, qwp, kwp, pos, cs, s0, s0, s0, T, Hq, Hk, Hv,
                              static_cast<int32_t>(rotary_dim), static_cast<float>(eps), unit_offset, is_neox, cs_fp32, stream);
  } else if (head_dim == 128) {
    dispatch_qk_norm_rope<128>(qp, kp, vp, qwp, kwp, pos, cs, s0, s0, s0, T, Hq, Hk, Hv,
                               static_cast<int32_t>(rotary_dim), static_cast<float>(eps), unit_offset, is_neox, cs_fp32, stream);
  } else if (head_dim == 256) {
    dispatch_qk_norm_rope<256>(qp, kp, vp, qwp, kwp, pos, cs, s0, s0, s0, T, Hq, Hk, Hv,
                               static_cast<int32_t>(rotary_dim), static_cast<float>(eps), unit_offset, is_neox, cs_fp32, stream);
  } else {
    dispatch_qk_norm_rope<512>(qp, kp, vp, qwp, kwp, pos, cs, s0, s0, s0, T, Hq, Hk, Hv,
                               static_cast<int32_t>(rotary_dim), static_cast<float>(eps), unit_offset, is_neox, cs_fp32, stream);
  }
}

at::Tensor fused_post_add_scale_rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& w_post,
    const c10::optional<at::Tensor>& scale_opt,
    double eps,
    bool unit_offset) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2 && x.stride(1) == 1);
  TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kFloat16 && residual.dim() == 2 && residual.stride(1) == 1);
  TORCH_CHECK(w_post.is_cuda() && w_post.dtype() == torch::kFloat16 && w_post.is_contiguous());
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0 && (residual.stride(0) & 7) == 0);
  at::Tensor out = at::empty({M, H}, x.options());
  if (M == 0) return out;
  const bool has_scale = scale_opt.has_value() && scale_opt.value().defined();
  const bool scale_fp16 = has_scale && (scale_opt.value().dtype() == torch::kFloat16);
  const void* sp = has_scale ? scale_opt.value().data_ptr() : nullptr;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* rp = reinterpret_cast<const half*>(residual.data_ptr<at::Half>());
  const half* wpp = reinterpret_cast<const half*>(w_post.data_ptr<at::Half>());
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
#define LAUNCH_PAS(UO, HS, SF16)                                                       \
  fused_post_add_scale_rmsnorm_vec8_kernel<UO, HS, SF16><<<M, 256, 0, stream>>>(       \
      xp, rp, wpp, sp, op, x.stride(0), residual.stride(0), out.stride(0), H, static_cast<float>(eps))
  if (!has_scale) {
    if (unit_offset) LAUNCH_PAS(true, false, false);
    else             LAUNCH_PAS(false, false, false);
  } else if (scale_fp16) {
    if (unit_offset) LAUNCH_PAS(true, true, true);
    else             LAUNCH_PAS(false, true, true);
  } else {
    if (unit_offset) LAUNCH_PAS(true, true, false);
    else             LAUNCH_PAS(false, true, false);
  }
#undef LAUNCH_PAS
  return out;
}

std::tuple<at::Tensor, at::Tensor> fused_post_add_scale_pre_rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& w_post,
    const at::Tensor& w_pre,
    const at::Tensor& scale,
    double eps,
    bool unit_offset) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2 && x.stride(1) == 1);
  TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kFloat16 && residual.dim() == 2 && residual.stride(1) == 1);
  TORCH_CHECK(w_post.is_cuda() && w_post.dtype() == torch::kFloat16 && w_post.is_contiguous());
  TORCH_CHECK(w_pre.is_cuda() && w_pre.dtype() == torch::kFloat16 && w_pre.is_contiguous());
  TORCH_CHECK(scale.is_cuda() && (scale.dtype() == torch::kFloat16 || scale.dtype() == torch::kFloat32));
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0 && (residual.stride(0) & 7) == 0);
  at::Tensor out = at::empty({M, H}, x.options());
  at::Tensor new_res = at::empty({M, H}, residual.options());
  if (M == 0) return {out, new_res};
  const bool scale_fp16 = (scale.dtype() == torch::kFloat16);
  const void* sp = scale.data_ptr();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* rp = reinterpret_cast<const half*>(residual.data_ptr<at::Half>());
  const half* wpp = reinterpret_cast<const half*>(w_post.data_ptr<at::Half>());
  const half* wnp = reinterpret_cast<const half*>(w_pre.data_ptr<at::Half>());
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  half* nrp = reinterpret_cast<half*>(new_res.data_ptr<at::Half>());
#define LAUNCH_PASP(UO, SF16)                                                          \
  fused_post_add_scale_pre_rmsnorm_vec8_kernel<UO, SF16><<<M, 256, 0, stream>>>(       \
      xp, rp, wpp, wnp, sp, op, nrp, x.stride(0), residual.stride(0), out.stride(0),   \
      new_res.stride(0), H, static_cast<float>(eps))
  if (scale_fp16) {
    if (unit_offset) LAUNCH_PASP(true, true);
    else             LAUNCH_PASP(false, true);
  } else {
    if (unit_offset) LAUNCH_PASP(true, false);
    else             LAUNCH_PASP(false, false);
  }
#undef LAUNCH_PASP
  return {out, new_res};
}

void fused_gdn_gated_rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& z,
    const at::Tensor& weight,
    at::Tensor& out,
    double eps,
    int64_t num_v_heads,
    int64_t head_v_dim,
    bool norm_before_gate,
    bool is_silu) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2 && x.stride(1) == 1);
  TORCH_CHECK(z.is_cuda() && z.dtype() == torch::kFloat16 && z.dim() == 2 && z.stride(1) == 1);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.dim() == 2 && out.stride(1) == 1);
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() &&
              (weight.dtype() == torch::kFloat16 || weight.dtype() == torch::kFloat32));
  TORCH_CHECK(head_v_dim == 128, "fused_gdn_gated_rmsnorm_fp16 requires head_v_dim == 128");
  TORCH_CHECK((x.stride(0) & 7) == 0 && (z.stride(0) & 7) == 0 && (out.stride(0) & 7) == 0);
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(num_v_heads);
  if (M == 0 || H == 0) return;

  const int32_t blocks = (M * H + 7) / 8;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* zp = reinterpret_cast<const half*>(z.data_ptr<at::Half>());
  const void* wp = weight.data_ptr();
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const bool w_fp32 = (weight.dtype() == torch::kFloat32);
#define LAUNCH_GGN(WF32, NBG, SILU)                                                    \
  fused_gdn_gated_rmsnorm_d128_kernel<WF32, NBG, SILU><<<blocks, 128, 0, stream>>>(    \
      xp, zp, wp, op, x.stride(0), z.stride(0), out.stride(0), M, H, static_cast<float>(eps))
  if (w_fp32) {
    if (norm_before_gate) {
      if (is_silu) LAUNCH_GGN(true, true, true);
      else         LAUNCH_GGN(true, true, false);
    } else {
      if (is_silu) LAUNCH_GGN(true, false, true);
      else         LAUNCH_GGN(true, false, false);
    }
  } else {
    if (norm_before_gate) {
      if (is_silu) LAUNCH_GGN(false, true, true);
      else         LAUNCH_GGN(false, true, false);
    } else {
      if (is_silu) LAUNCH_GGN(false, false, true);
      else         LAUNCH_GGN(false, false, false);
    }
  }
#undef LAUNCH_GGN
}

}  // namespace attpatt_v100
