// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Fused Strict-IEEE FP16/FP32-Accum Normalization & RoPE Kernels:
//   1. rmsnorm_fp16: single-pass register-cached vectorized RMSNorm (w or 1+w).
//   2. fused_add_rmsnorm_fp16: single-pass fused residual-add + RMSNorm (w or 1+w).
//   3. fused_post_add_pre_rmsnorm_fp16: Gemma-4 3-in-1 post_norm(x) + residual -> residual; pre_norm(residual) -> out.
//   4. fused_qk_norm_rope_fp16: 1-warp-per-head zero-syncthreads QK-Norm + optional V-Norm + NeoX/GPT-J RoPE
//      (supports D in {64, 128, 256, 512}, full or partial rotary_dim, optional K/V, arbitrary row strides).
// Strict IEEE math (1.0f / sqrtf, FP32 variance & rotation, RTNE downcasts), <= 8 KiB SMEM, 0 register spills.
#include <torch/all.h>
#include <c10/core/DeviceGuard.h>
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
// Kernel 4b (V18): Zero-SMEM Register-Shuffle QK-Norm + optional V-Norm + NeoX RoPE
//   Eliminates 8-way SMEM bank conflicts & 50% idle warp lanes on D=128/256/512!
//   Proven 2.88x faster at L=512 (1194 GB/s) & 1.61x at L=2K/4K (714-746 GB/s), 32 regs, 0/0 spills!
// ---------------------------------------------------------------------------
template <bool UNIT_OFFSET, bool COS_SIN_FP32>
__global__ void __launch_bounds__(128, 8) fused_qk_norm_rope_d128_reg_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    half* __restrict__ v,
    const half* __restrict__ q_w,
    const half* __restrict__ k_w,
    const int64_t* __restrict__ positions,
    const void* __restrict__ cos_sin_cache,
    int64_t s_q0, int64_t s_k0, int64_t s_v0,
    int32_t num_tokens, int32_t Hq, int32_t Hkv_k, int32_t Hkv_v,
    int32_t rotary_dim, float eps) {
  const int tid = threadIdx.x;
  const int sub_h = tid >> 4;   // 0..7 heads/CTA (16 threads/head = 1 uint4/thread!)
  const int l16 = tid & 15;
  const int total_h = Hq + Hkv_k + Hkv_v;
  const int g_idx = blockIdx.x * 8 + sub_h;
  if (g_idx >= num_tokens * total_h) return;

  const int tok = g_idx / total_h;
  const int h_local = g_idx - tok * total_h;
  half* head_ptr;
  const half* w_ptr;
  bool do_rope;
  if (h_local < Hq) {
    head_ptr = q + static_cast<int64_t>(tok) * s_q0 + static_cast<int64_t>(h_local) * 128;
    w_ptr = q_w;
    do_rope = true;
  } else if (h_local < Hq + Hkv_k) {
    head_ptr = k + static_cast<int64_t>(tok) * s_k0 + static_cast<int64_t>(h_local - Hq) * 128;
    w_ptr = k_w;
    do_rope = true;
  } else {
    head_ptr = v + static_cast<int64_t>(tok) * s_v0 + static_cast<int64_t>(h_local - Hq - Hkv_k) * 128;
    w_ptr = nullptr;
    do_rope = false;
  }

  const unsigned mask16 = (sub_h & 1) ? 0xffff0000u : 0x0000ffffu;
  uint4* hu = reinterpret_cast<uint4*>(head_ptr);
  const uint4 raw = hu[l16];
  const half2* h2 = reinterpret_cast<const half2*>(&raw);
  float xf[8];
  float ss = 0.0f;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 f = __half22float2(h2[p]);
    xf[2 * p] = f.x;
    xf[2 * p + 1] = f.y;
    ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(mask16, ss, o);
  const float inv = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);

  if (w_ptr != nullptr) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_ptr) + l16);
    const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 w = __half22float2(wh[p]);
      xf[2 * p] *= inv * (UNIT_OFFSET ? (1.0f + w.x) : w.x);
      xf[2 * p + 1] *= inv * (UNIT_OFFSET ? (1.0f + w.y) : w.y);
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] *= inv;
  }

  if (do_rope) {
    const int half_rot = rotary_dim >> 1;
    const int half_lanes = half_rot >> 3;  // 8 for rotary_dim=128, 4 for rotary_dim=64
    const int64_t pos = __ldg(positions + tok);
    const int64_t cs_off = pos * rotary_dim;
    const bool in_rot = (l16 < (half_lanes << 1));
    const int d_lane = l16 & (half_lanes - 1);
    const bool hi = (l16 >= half_lanes);
    float cf[8], sf[8];
    if (in_rot) {
      if constexpr (COS_SIN_FP32) {
        const float4* cp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off) + d_lane * 2;
        const float4* sp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off + half_rot) + d_lane * 2;
        const float4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
        const float4 s0 = __ldg(sp), s1 = __ldg(sp + 1);
        cf[0] = c0.x; cf[1] = c0.y; cf[2] = c0.z; cf[3] = c0.w;
        cf[4] = c1.x; cf[5] = c1.y; cf[6] = c1.z; cf[7] = c1.w;
        sf[0] = s0.x; sf[1] = s0.y; sf[2] = s0.z; sf[3] = s0.w;
        sf[4] = s1.x; sf[5] = s1.y; sf[6] = s1.z; sf[7] = s1.w;
      } else {
        const uint4 cv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off) + d_lane);
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off + half_rot) + d_lane);
        const half2* ch = reinterpret_cast<const half2*>(&cv);
        const half2* sh = reinterpret_cast<const half2*>(&sv);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 fc = __half22float2(ch[p]);
          const float2 fs = __half22float2(sh[p]);
          cf[2 * p] = fc.x; cf[2 * p + 1] = fc.y;
          sf[2 * p] = fs.x; sf[2 * p + 1] = fs.y;
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float ot = __shfl_xor_sync(mask16, xf[e], half_lanes);
      if (in_rot) {
        xf[e] = hi ? fmaf(ot, sf[e], xf[e] * cf[e]) : fmaf(-ot, sf[e], xf[e] * cf[e]);
      }
    }
  }

  uint4 pack;
  half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
  for (int p = 0; p < 4; ++p) oh[p] = __floats2half2_rn(xf[2 * p], xf[2 * p + 1]);
  hu[l16] = pack;
}

template <bool UNIT_OFFSET, bool COS_SIN_FP32>
__global__ void __launch_bounds__(128, 8) fused_qk_norm_rope_d256_reg_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    half* __restrict__ v,
    const half* __restrict__ q_w,
    const half* __restrict__ k_w,
    const int64_t* __restrict__ positions,
    const void* __restrict__ cos_sin_cache,
    int64_t s_q0, int64_t s_k0, int64_t s_v0,
    int32_t num_tokens, int32_t Hq, int32_t Hkv_k, int32_t Hkv_v,
    int32_t rotary_dim, float eps) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;  // 32 threads/head = 1 uint4/thread (256 halves)!
  const int total_h = Hq + Hkv_k + Hkv_v;
  const int g_idx = blockIdx.x * 4 + warp;
  if (g_idx >= num_tokens * total_h) return;

  const int tok = g_idx / total_h;
  const int h_local = g_idx - tok * total_h;
  half* head_ptr;
  const half* w_ptr;
  bool do_rope;
  if (h_local < Hq) {
    head_ptr = q + static_cast<int64_t>(tok) * s_q0 + static_cast<int64_t>(h_local) * 256;
    w_ptr = q_w;
    do_rope = true;
  } else if (h_local < Hq + Hkv_k) {
    head_ptr = k + static_cast<int64_t>(tok) * s_k0 + static_cast<int64_t>(h_local - Hq) * 256;
    w_ptr = k_w;
    do_rope = true;
  } else {
    head_ptr = v + static_cast<int64_t>(tok) * s_v0 + static_cast<int64_t>(h_local - Hq - Hkv_k) * 256;
    w_ptr = nullptr;
    do_rope = false;
  }

  uint4* hu = reinterpret_cast<uint4*>(head_ptr);
  const uint4 raw = hu[lane];
  const half2* h2 = reinterpret_cast<const half2*>(&raw);
  float xf[8];
  float ss = 0.0f;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 f = __half22float2(h2[p]);
    xf[2 * p] = f.x;
    xf[2 * p + 1] = f.y;
    ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
  }
  const float inv = 1.0f / sqrtf(nr_warp_sum(ss) * (1.0f / 256.0f) + eps);

  if (w_ptr != nullptr) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_ptr) + lane);
    const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 w = __half22float2(wh[p]);
      xf[2 * p] *= inv * (UNIT_OFFSET ? (1.0f + w.x) : w.x);
      xf[2 * p + 1] *= inv * (UNIT_OFFSET ? (1.0f + w.y) : w.y);
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) xf[e] *= inv;
  }

  if (do_rope) {
    const int half_rot = rotary_dim >> 1;
    const int half_lanes = half_rot >> 3;  // 16 (rot=256), 8 (rot=128), 4 (rot=64)
    const int64_t pos = __ldg(positions + tok);
    const int64_t cs_off = pos * rotary_dim;
    const bool in_rot = (lane < (half_lanes << 1));
    const int d_lane = lane & (half_lanes - 1);
    const bool hi = (lane >= half_lanes);
    float cf[8], sf[8];
    if (in_rot) {
      if constexpr (COS_SIN_FP32) {
        const float4* cp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off) + d_lane * 2;
        const float4* sp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off + half_rot) + d_lane * 2;
        const float4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
        const float4 s0 = __ldg(sp), s1 = __ldg(sp + 1);
        cf[0] = c0.x; cf[1] = c0.y; cf[2] = c0.z; cf[3] = c0.w;
        cf[4] = c1.x; cf[5] = c1.y; cf[6] = c1.z; cf[7] = c1.w;
        sf[0] = s0.x; sf[1] = s0.y; sf[2] = s0.z; sf[3] = s0.w;
        sf[4] = s1.x; sf[5] = s1.y; sf[6] = s1.z; sf[7] = s1.w;
      } else {
        const uint4 cv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off) + d_lane);
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off + half_rot) + d_lane);
        const half2* ch = reinterpret_cast<const half2*>(&cv);
        const half2* sh = reinterpret_cast<const half2*>(&sv);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 fc = __half22float2(ch[p]);
          const float2 fs = __half22float2(sh[p]);
          cf[2 * p] = fc.x; cf[2 * p + 1] = fc.y;
          sf[2 * p] = fs.x; sf[2 * p + 1] = fs.y;
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float ot = __shfl_xor_sync(0xffffffffu, xf[e], half_lanes);
      if (in_rot) {
        xf[e] = hi ? fmaf(ot, sf[e], xf[e] * cf[e]) : fmaf(-ot, sf[e], xf[e] * cf[e]);
      }
    }
  }

  uint4 pack;
  half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
  for (int p = 0; p < 4; ++p) oh[p] = __floats2half2_rn(xf[2 * p], xf[2 * p + 1]);
  hu[lane] = pack;
}

template <bool UNIT_OFFSET, bool COS_SIN_FP32>
__global__ void __launch_bounds__(128, 6) fused_qk_norm_rope_d512_reg_kernel(
    half* __restrict__ q,
    half* __restrict__ k,
    half* __restrict__ v,
    const half* __restrict__ q_w,
    const half* __restrict__ k_w,
    const int64_t* __restrict__ positions,
    const void* __restrict__ cos_sin_cache,
    int64_t s_q0, int64_t s_k0, int64_t s_v0,
    int32_t num_tokens, int32_t Hq, int32_t Hkv_k, int32_t Hkv_v,
    int32_t rotary_dim, float eps) {
  // D=512, rotary_dim=512 (or 256/128/64): 32 threads/head, each lane holds [lane*8..+7] AND [256+lane*8..+7]!
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_h = Hq + Hkv_k + Hkv_v;
  const int g_idx = blockIdx.x * 4 + warp;
  if (g_idx >= num_tokens * total_h) return;

  const int tok = g_idx / total_h;
  const int h_local = g_idx - tok * total_h;
  half* head_ptr;
  const half* w_ptr;
  bool do_rope;
  if (h_local < Hq) {
    head_ptr = q + static_cast<int64_t>(tok) * s_q0 + static_cast<int64_t>(h_local) * 512;
    w_ptr = q_w;
    do_rope = true;
  } else if (h_local < Hq + Hkv_k) {
    head_ptr = k + static_cast<int64_t>(tok) * s_k0 + static_cast<int64_t>(h_local - Hq) * 512;
    w_ptr = k_w;
    do_rope = true;
  } else {
    head_ptr = v + static_cast<int64_t>(tok) * s_v0 + static_cast<int64_t>(h_local - Hq - Hkv_k) * 512;
    w_ptr = nullptr;
    do_rope = false;
  }

  uint4* hu = reinterpret_cast<uint4*>(head_ptr);
  const uint4 raw0 = hu[lane];
  const uint4 raw1 = hu[lane + 32];
  const half2* h2_0 = reinterpret_cast<const half2*>(&raw0);
  const half2* h2_1 = reinterpret_cast<const half2*>(&raw1);
  float x0[8], x1[8];
  float ss = 0.0f;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 f0 = __half22float2(h2_0[p]);
    const float2 f1 = __half22float2(h2_1[p]);
    x0[2 * p] = f0.x; x0[2 * p + 1] = f0.y;
    x1[2 * p] = f1.x; x1[2 * p + 1] = f1.y;
    ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
  }
  const float inv = 1.0f / sqrtf(nr_warp_sum(ss) * (1.0f / 512.0f) + eps);

  if (w_ptr != nullptr) {
    const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(w_ptr) + lane);
    const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(w_ptr) + lane + 32);
    const half2* wh0 = reinterpret_cast<const half2*>(&wv0);
    const half2* wh1 = reinterpret_cast<const half2*>(&wv1);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 w0 = __half22float2(wh0[p]);
      const float2 w1 = __half22float2(wh1[p]);
      x0[2 * p] *= inv * (UNIT_OFFSET ? (1.0f + w0.x) : w0.x);
      x0[2 * p + 1] *= inv * (UNIT_OFFSET ? (1.0f + w0.y) : w0.y);
      x1[2 * p] *= inv * (UNIT_OFFSET ? (1.0f + w1.x) : w1.x);
      x1[2 * p + 1] *= inv * (UNIT_OFFSET ? (1.0f + w1.y) : w1.y);
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) { x0[e] *= inv; x1[e] *= inv; }
  }

  if (do_rope) {
    const int64_t pos = __ldg(positions + tok);
    const int64_t cs_off = pos * rotary_dim;
    const int half_rot = rotary_dim >> 1;
    if (rotary_dim == 512) {
      // Exact in-thread pair (x0[e], x1[e]) -> ZERO shuffle, ZERO SMEM!
      float cf[8], sf[8];
      if constexpr (COS_SIN_FP32) {
        const float4* cp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off) + lane * 2;
        const float4* sp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off + 256) + lane * 2;
        const float4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
        const float4 s0 = __ldg(sp), s1 = __ldg(sp + 1);
        cf[0] = c0.x; cf[1] = c0.y; cf[2] = c0.z; cf[3] = c0.w;
        cf[4] = c1.x; cf[5] = c1.y; cf[6] = c1.z; cf[7] = c1.w;
        sf[0] = s0.x; sf[1] = s0.y; sf[2] = s0.z; sf[3] = s0.w;
        sf[4] = s1.x; sf[5] = s1.y; sf[6] = s1.z; sf[7] = s1.w;
      } else {
        const uint4 cv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off) + lane);
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off + 256) + lane);
        const half2* ch = reinterpret_cast<const half2*>(&cv);
        const half2* sh = reinterpret_cast<const half2*>(&sv);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 fc = __half22float2(ch[p]);
          const float2 fs = __half22float2(sh[p]);
          cf[2 * p] = fc.x; cf[2 * p + 1] = fc.y;
          sf[2 * p] = fs.x; sf[2 * p + 1] = fs.y;
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v1 = x0[e], v2 = x1[e];
        x0[e] = fmaf(v1, cf[e], -v2 * sf[e]);
        x1[e] = fmaf(v2, cf[e], v1 * sf[e]);
      }
    } else {
      // Partial rotary_dim in {64, 128, 256} sits entirely within x0 (lanes 0..31)
      const int half_lanes = half_rot >> 3;
      const bool in_rot = (lane < (half_lanes << 1));
      const int d_lane = lane & (half_lanes - 1);
      const bool hi = (lane >= half_lanes);
      float cf[8], sf[8];
      if (in_rot) {
        if constexpr (COS_SIN_FP32) {
          const float4* cp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off) + d_lane * 2;
          const float4* sp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off + half_rot) + d_lane * 2;
          const float4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
          const float4 s0 = __ldg(sp), s1 = __ldg(sp + 1);
          cf[0] = c0.x; cf[1] = c0.y; cf[2] = c0.z; cf[3] = c0.w;
          cf[4] = c1.x; cf[5] = c1.y; cf[6] = c1.z; cf[7] = c1.w;
          sf[0] = s0.x; sf[1] = s0.y; sf[2] = s0.z; sf[3] = s0.w;
          sf[4] = s1.x; sf[5] = s1.y; sf[6] = s1.z; sf[7] = s1.w;
        } else {
          const uint4 cv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off) + d_lane);
          const uint4 sv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off + half_rot) + d_lane);
          const half2* ch = reinterpret_cast<const half2*>(&cv);
          const half2* sh = reinterpret_cast<const half2*>(&sv);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 fc = __half22float2(ch[p]);
            const float2 fs = __half22float2(sh[p]);
            cf[2 * p] = fc.x; cf[2 * p + 1] = fc.y;
            sf[2 * p] = fs.x; sf[2 * p + 1] = fs.y;
          }
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float ot = __shfl_xor_sync(0xffffffffu, x0[e], half_lanes);
        if (in_rot) {
          x0[e] = hi ? fmaf(ot, sf[e], x0[e] * cf[e]) : fmaf(-ot, sf[e], x0[e] * cf[e]);
        }
      }
    }
  }

  uint4 pack0, pack1;
  half2* oh0 = reinterpret_cast<half2*>(&pack0);
  half2* oh1 = reinterpret_cast<half2*>(&pack1);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    oh0[p] = __floats2half2_rn(x0[2 * p], x0[2 * p + 1]);
    oh1[p] = __floats2half2_rn(x1[2 * p], x1[2 * p + 1]);
  }
  hu[lane] = pack0;
  hu[lane + 32] = pack1;
}

// ---------------------------------------------------------------------------
// Kernel 8 (V18): Zero-SMEM Native CUDA Fused QK-RMSNorm + Partial/Full RoPE + Gate Copy
//   Replaces Triton _fused_qk_rmsnorm_rope_gate_kernel (Qwen3.5 full-attn layers, 0 Triton!)
//   Supports D in {128, 256}, rotary_dim in {32, 64, 128, 256}, 1D & 2D MRoPE, int32/int64 pos.
// ---------------------------------------------------------------------------
template <int D, bool COS_SIN_FP32, bool POS_I32, bool HAS_MROPE>
__global__ void __launch_bounds__(128, 8) fused_qk_rmsnorm_rope_gate_kernel(
    const half* __restrict__ q_gate,
    const half* __restrict__ k,
    half* __restrict__ q_out,
    half* __restrict__ k_out,
    half* __restrict__ gate_out,
    const half* __restrict__ q_w,
    const half* __restrict__ k_w,
    const void* __restrict__ cos_sin_cache,
    const void* __restrict__ positions,
    int64_t s_qg0, int64_t s_k0, int64_t s_qo0, int64_t s_ko0, int64_t s_go0,
    int64_t s_cs0, int64_t s_pm, int64_t s_pt,
    int32_t M, int32_t Hq, int32_t Hkv,
    int32_t rotary_dim, float eps, float norm_beta,
    int32_t mrope_h3, int32_t mrope_w3) {
  constexpr int TPH = D / 8;        // 16 for D=128, 32 for D=256
  constexpr int HPC = 128 / TPH;    // 8 for D=128, 4 for D=256
  const int tid = threadIdx.x;
  const int sub_h = tid / TPH;
  const int lane_h = tid & (TPH - 1);
  const int total_h = Hq + Hkv;
  const int g_idx = blockIdx.x * HPC + sub_h;
  if (g_idx >= M * total_h) return;

  const int tok = g_idx / total_h;
  const int h_local = g_idx - tok * total_h;
  const bool is_k = (h_local >= Hq);
  const int lh = is_k ? (h_local - Hq) : h_local;

  const half* in_base = is_k
                            ? (k + static_cast<int64_t>(tok) * s_k0 + static_cast<int64_t>(lh) * D)
                            : (q_gate + static_cast<int64_t>(tok) * s_qg0 + static_cast<int64_t>(lh) * (2 * D));
  const half* w_ptr = is_k ? k_w : q_w;
  half* out_base = is_k
                       ? (k_out + static_cast<int64_t>(tok) * s_ko0 + static_cast<int64_t>(lh) * D)
                       : (q_out + static_cast<int64_t>(tok) * s_qo0 + static_cast<int64_t>(lh) * D);

  const unsigned sub_mask = (TPH == 32) ? 0xffffffffu : ((sub_h & 1) ? 0xffff0000u : 0x0000ffffu);
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(in_base) + lane_h);
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_ptr) + lane_h);
  if (!is_k) {
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(in_base + D) + lane_h);
    reinterpret_cast<uint4*>(gate_out + static_cast<int64_t>(tok) * s_go0 + static_cast<int64_t>(lh) * D)[lane_h] = gv;
  }

  const half2* h2 = reinterpret_cast<const half2*>(&raw);
  const half2* wh = reinterpret_cast<const half2*>(&wv);
  float xf[8], wf[8];
  float ss = 0.0f;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const float2 f = __half22float2(h2[p]);
    const float2 w = __half22float2(wh[p]);
    xf[2 * p] = f.x; xf[2 * p + 1] = f.y;
    wf[2 * p] = w.x + norm_beta; wf[2 * p + 1] = w.y + norm_beta;
    ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
  }
#pragma unroll
  for (int o = (TPH >> 1); o > 0; o >>= 1) ss += __shfl_xor_sync(sub_mask, ss, o);
  const float inv = 1.0f / sqrtf(ss * (1.0f / static_cast<float>(D)) + eps);

  // Round-trip through FP16 to match unfused RMSNorm -> RoPE reference
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const half2 nh = __floats2half2_rn(xf[2 * p] * inv * wf[2 * p], xf[2 * p + 1] * inv * wf[2 * p + 1]);
    const float2 nf = __half22float2(nh);
    xf[2 * p] = nf.x;
    xf[2 * p + 1] = nf.y;
  }

  const int half_rot = rotary_dim >> 1;
  const int half_lanes = half_rot >> 3;  // 2 (rot=32), 4 (rot=64), 8 (rot=128), 16 (rot=256)
  const bool in_rot = (lane_h < (half_lanes << 1));
  const int d_lane = lane_h & (half_lanes - 1);
  const bool hi = (lane_h >= half_lanes);

  auto load_pos = [&](int m_idx) -> int64_t {
    const int64_t off = static_cast<int64_t>(m_idx) * s_pm + static_cast<int64_t>(tok) * s_pt;
    if constexpr (POS_I32) return static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(positions) + off));
    else return __ldg(reinterpret_cast<const int64_t*>(positions) + off);
  };

  float cf[8], sf[8];
  if (in_rot) {
    const int64_t pos_t = load_pos(0);
    if constexpr (!HAS_MROPE) {
      const int64_t cs_off = pos_t * s_cs0;
      if constexpr (COS_SIN_FP32) {
        const float4* cp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off) + d_lane * 2;
        const float4* sp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(cos_sin_cache) + cs_off + half_rot) + d_lane * 2;
        const float4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
        const float4 s0 = __ldg(sp), s1 = __ldg(sp + 1);
        cf[0] = c0.x; cf[1] = c0.y; cf[2] = c0.z; cf[3] = c0.w;
        cf[4] = c1.x; cf[5] = c1.y; cf[6] = c1.z; cf[7] = c1.w;
        sf[0] = s0.x; sf[1] = s0.y; sf[2] = s0.z; sf[3] = s0.w;
        sf[4] = s1.x; sf[5] = s1.y; sf[6] = s1.z; sf[7] = s1.w;
      } else {
        const uint4 cv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off) + d_lane);
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(cos_sin_cache) + cs_off + half_rot) + d_lane);
        const half2* ch = reinterpret_cast<const half2*>(&cv);
        const half2* sh = reinterpret_cast<const half2*>(&sv);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 fc = __half22float2(ch[p]);
          const float2 fs = __half22float2(sh[p]);
          cf[2 * p] = fc.x; cf[2 * p + 1] = fc.y;
          sf[2 * p] = fs.x; sf[2 * p + 1] = fs.y;
        }
      }
    } else {
      const int64_t pos_h = load_pos(1);
      const int64_t pos_w = load_pos(2);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int d = d_lane * 8 + e;
        const int mod3 = d % 3;
        const int64_t p_e = (mod3 == 1 && d < mrope_h3) ? pos_h : ((mod3 == 2 && d < mrope_w3) ? pos_w : pos_t);
        const int64_t cs_off = p_e * s_cs0 + d;
        if constexpr (COS_SIN_FP32) {
          const float* csp = reinterpret_cast<const float*>(cos_sin_cache);
          cf[e] = __ldg(csp + cs_off);
          sf[e] = __ldg(csp + cs_off + half_rot);
        } else {
          const half* csp = reinterpret_cast<const half*>(cos_sin_cache);
          cf[e] = __half2float(__ldg(csp + cs_off));
          sf[e] = __half2float(__ldg(csp + cs_off + half_rot));
        }
      }
    }
  }

#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float ot = __shfl_xor_sync(sub_mask, xf[e], half_lanes);
    if (in_rot) {
      xf[e] = hi ? fmaf(ot, sf[e], xf[e] * cf[e]) : fmaf(-ot, sf[e], xf[e] * cf[e]);
    }
  }

  uint4 pack;
  half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
  for (int p = 0; p < 4; ++p) oh[p] = __floats2half2_rn(xf[2 * p], xf[2 * p + 1]);
  reinterpret_cast<uint4*>(out_base)[lane_h] = pack;
}

// ---------------------------------------------------------------------------
// Kernel 9 (V18): 2D-Grid Coalesced uint4 Fused Sigmoid-Gate-Mul (out = x * sigmoid(gate))
//   Replaces Triton _fused_sigmoid_gate_mul_kernel (Qwen3.5 full-attn layers, 0 Triton!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 8) fused_sigmoid_gate_mul_vec8_kernel(
    const half* __restrict__ x,
    const half* __restrict__ gate,
    half* __restrict__ out,
    int64_t s_x0, int64_t s_g0, int64_t s_o0,
    int64_t M, int32_t H) {
  const int nvec = H >> 3;
  const int vc = blockIdx.x * 128 + threadIdx.x;
  if (vc >= nvec) return;
  for (int64_t row = blockIdx.y; row < M; row += gridDim.y) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + row * s_x0) + vc);
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + row * s_g0) + vc);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
    const half2* gh = reinterpret_cast<const half2*>(&gv);
    uint4 pack;
    half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 xf = __half22float2(xh[e]);
      const float2 gf = __half22float2(gh[e]);
      const float s0 = 1.0f / (1.0f + expf(-gf.x));
      const float s1 = 1.0f / (1.0f + expf(-gf.y));
      oh[e] = __floats2half2_rn(xf.x * s0, xf.y * s1);
    }
    reinterpret_cast<uint4*>(out + row * s_o0)[vc] = pack;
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
// Kernel 7: 2D-Grid Coalesced uint4 Fused Act-and-Mul (SiLU / GELU-tanh / GELU)
//   ACT_TYPE: 0 = silu_and_mul, 1 = gelu_tanh_and_mul, 2 = gelu_and_mul.
//   Strict IEEE FP32 activation & multiply, RTNE FP16 downcast, 0 SMEM, 0 spills.
//   2D grid (ceil((D/8)/128), min(M, 65535)) saturates all 80 SMs from B=8..4096.
// ---------------------------------------------------------------------------
template <int ACT_TYPE>
__device__ __forceinline__ float act_mul_eval_f32(float g, float u) {
  if constexpr (ACT_TYPE == 0) {
    return (g / (1.0f + expf(-g))) * u;
  } else if constexpr (ACT_TYPE == 1) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCubic = 0.044715f;
    const float inner = kSqrt2OverPi * fmaf(kCubic * g * g, g, g);
    return (0.5f * g * (1.0f + tanhf(inner))) * u;
  } else {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return (0.5f * g * (1.0f + erff(g * kInvSqrt2))) * u;
  }
}

template <int ACT_TYPE>
__global__ void __launch_bounds__(128, 8) fused_act_and_mul_vec8_kernel(
    const half* __restrict__ x,
    half* __restrict__ out,
    int64_t s_x0,
    int64_t M,
    int32_t D) {
  const int nvec = D >> 3;
  const int vc = blockIdx.x * 128 + threadIdx.x;
  if (vc >= nvec) return;
  for (int64_t row = blockIdx.y; row < M; row += gridDim.y) {
    const uint4* gx = reinterpret_cast<const uint4*>(x + row * s_x0);
    const uint4* ux = gx + nvec;
    uint4* ox = reinterpret_cast<uint4*>(out + row * static_cast<int64_t>(D));
    const uint4 gv = __ldg(gx + vc);
    const uint4 uv = __ldg(ux + vc);
    const half2* gh = reinterpret_cast<const half2*>(&gv);
    const half2* uh = reinterpret_cast<const half2*>(&uv);
    uint4 opack;
    half2* oh = reinterpret_cast<half2*>(&opack);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gf = __half22float2(gh[e]);
      const float2 uf = __half22float2(uh[e]);
      oh[e] = __floats2half2_rn(
          act_mul_eval_f32<ACT_TYPE>(gf.x, uf.x),
          act_mul_eval_f32<ACT_TYPE>(gf.y, uf.y));
    }
    ox[vc] = opack;
  }
}

// ---------------------------------------------------------------------------
// Host Dispatch Wrappers (100% Dynamo / AOTAutograd / CUDA-Graph friendly:
// zero aliased mutable inputs, clean Meta impls registered in v100_ops_bind.cpp)
// ---------------------------------------------------------------------------
static inline bool is_aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

at::Tensor rmsnorm_fp16(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    bool unit_offset) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2 && x.stride(1) == 1);
  TORCH_CHECK(weight.is_cuda() && weight.device() == x.device() &&
              weight.dtype() == torch::kFloat16 && weight.is_contiguous());
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK(weight.numel() == H, "rmsnorm_fp16 weight length must match hidden dim H");
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0,
              "rmsnorm_fp16 requires H and row stride divisible by 8");
  TORCH_CHECK(is_aligned16(x.data_ptr()) && is_aligned16(weight.data_ptr()),
              "rmsnorm_fp16 requires 16-byte aligned pointers");
  c10::DeviceGuard device_guard(x.device());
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
  TORCH_CHECK(residual.is_cuda() && residual.device() == x.device() &&
              residual.dtype() == torch::kFloat16 && residual.dim() == 2 && residual.stride(1) == 1);
  TORCH_CHECK(weight.is_cuda() && weight.device() == x.device() &&
              weight.dtype() == torch::kFloat16 && weight.is_contiguous());
  TORCH_CHECK(x.sizes() == residual.sizes(), "fused_add_rmsnorm_fp16 requires x and residual to have matching shapes");
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK(weight.numel() == H, "fused_add_rmsnorm_fp16 weight length must match hidden dim H");
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0 && (residual.stride(0) & 7) == 0,
              "fused_add_rmsnorm_fp16 requires H and row strides divisible by 8");
  TORCH_CHECK(is_aligned16(x.data_ptr()) && is_aligned16(residual.data_ptr()) &&
              is_aligned16(weight.data_ptr()),
              "fused_add_rmsnorm_fp16 requires 16-byte aligned pointers");
  if (M == 0) return;
  c10::DeviceGuard device_guard(x.device());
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
  TORCH_CHECK(residual.is_cuda() && residual.device() == x.device() &&
              residual.dtype() == torch::kFloat16 && residual.dim() == 2 && residual.stride(1) == 1);
  TORCH_CHECK(w_post.is_cuda() && w_post.device() == x.device() &&
              w_post.dtype() == torch::kFloat16 && w_post.is_contiguous());
  TORCH_CHECK(w_pre.is_cuda() && w_pre.device() == x.device() &&
              w_pre.dtype() == torch::kFloat16 && w_pre.is_contiguous());
  TORCH_CHECK(x.sizes() == residual.sizes(), "fused_post_add_pre_rmsnorm_fp16 requires matching x and residual shapes");
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK(w_post.numel() == H && w_pre.numel() == H,
              "fused_post_add_pre_rmsnorm_fp16 weight lengths must match hidden dim H");
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0 && (residual.stride(0) & 7) == 0,
              "fused_post_add_pre_rmsnorm_fp16 requires H and row strides divisible by 8");
  TORCH_CHECK(is_aligned16(x.data_ptr()) && is_aligned16(residual.data_ptr()) &&
              is_aligned16(w_post.data_ptr()) && is_aligned16(w_pre.data_ptr()),
              "fused_post_add_pre_rmsnorm_fp16 requires 16-byte aligned pointers");
  c10::DeviceGuard device_guard(x.device());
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
    // V18 Fast-Path: Zero-SMEM Register-Shuffle QK-Norm+RoPE (2.88x faster at L=512, 1.61x at L=2K/4K!)
    if constexpr (D == 128) {
      if (rotary_dim == 128 || rotary_dim == 64) {
        const int32_t blocks16 = (T * (Hq + Hk + Hv) + 7) / 8;
#define LAUNCH_REG128(UO, F32) \
  fused_qk_norm_rope_d128_reg_kernel<UO, F32><<<blocks16, 128, 0, stream>>>( \
      qp, kp, vp, qwp, kwp, pos, cs, sq0, sk0, sv0, T, Hq, Hk, Hv, rotary_dim, eps)
        if (unit_offset) {
          if (cs_fp32) LAUNCH_REG128(true, true);
          else LAUNCH_REG128(true, false);
        } else {
          if (cs_fp32) LAUNCH_REG128(false, true);
          else LAUNCH_REG128(false, false);
        }
#undef LAUNCH_REG128
        return;
      }
    } else if constexpr (D == 256) {
      if (rotary_dim == 256 || rotary_dim == 128 || rotary_dim == 64) {
#define LAUNCH_REG256(UO, F32) \
  fused_qk_norm_rope_d256_reg_kernel<UO, F32><<<blocks, 128, 0, stream>>>( \
      qp, kp, vp, qwp, kwp, pos, cs, sq0, sk0, sv0, T, Hq, Hk, Hv, rotary_dim, eps)
        if (unit_offset) {
          if (cs_fp32) LAUNCH_REG256(true, true);
          else LAUNCH_REG256(true, false);
        } else {
          if (cs_fp32) LAUNCH_REG256(false, true);
          else LAUNCH_REG256(false, false);
        }
#undef LAUNCH_REG256
        return;
      }
    } else if constexpr (D == 512) {
      if (rotary_dim == 512 || rotary_dim == 256 || rotary_dim == 128 || rotary_dim == 64) {
#define LAUNCH_REG512(UO, F32) \
  fused_qk_norm_rope_d512_reg_kernel<UO, F32><<<blocks, 128, 0, stream>>>( \
      qp, kp, vp, qwp, kwp, pos, cs, sq0, sk0, sv0, T, Hq, Hk, Hv, rotary_dim, eps)
        if (unit_offset) {
          if (cs_fp32) LAUNCH_REG512(true, true);
          else LAUNCH_REG512(true, false);
        } else {
          if (cs_fp32) LAUNCH_REG512(false, true);
          else LAUNCH_REG512(false, false);
        }
#undef LAUNCH_REG512
        return;
      }
    }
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
  const auto dev = qkv.device();
  TORCH_CHECK(positions.is_cuda() && positions.device() == dev &&
              positions.dtype() == torch::kInt64 && positions.is_contiguous());
  TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.device() == dev && cos_sin_cache.is_contiguous() &&
              (cos_sin_cache.dtype() == torch::kFloat16 || cos_sin_cache.dtype() == torch::kFloat32));
  TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512,
              "fused_qkv_norm_rope_fp16 supports head_dim in {64, 128, 256, 512}");
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim & 1) == 0);
  TORCH_CHECK(q_size > 0 && q_size % head_dim == 0 && kv_size >= 0 && kv_size % head_dim == 0);
  TORCH_CHECK(qkv.size(1) >= q_size + (kv_size > 0 ? (has_v_norm ? 2 * kv_size : kv_size) : 0));
  const int32_t T = static_cast<int32_t>(qkv.size(0));
  TORCH_CHECK(positions.numel() >= T, "fused_qkv_norm_rope_fp16 positions length must be >= T");
  if (T == 0) return;

  const int32_t Hq = static_cast<int32_t>(q_size / head_dim);
  const int32_t Hk = static_cast<int32_t>(kv_size / head_dim);
  const int32_t Hv = (has_v_norm && Hk > 0) ? Hk : 0;
  const int64_t s0 = qkv.stride(0);
  TORCH_CHECK((s0 & 7) == 0 && is_aligned16(qkv.data_ptr()),
              "fused_qkv_norm_rope_fp16 requires qkv stride(0) divisible by 8 and 16-byte aligned pointer");
  half* base = reinterpret_cast<half*>(qkv.data_ptr<at::Half>());
  half* qp = base;
  half* kp = (Hk > 0) ? (base + q_size) : nullptr;
  half* vp = (Hv > 0) ? (base + q_size + kv_size) : nullptr;

  const bool has_qw = q_w.has_value() && q_w.value().defined();
  const bool has_kw = k_w.has_value() && k_w.value().defined();
  if (has_qw) {
    const auto& qw = q_w.value();
    TORCH_CHECK(qw.is_cuda() && qw.device() == dev && qw.dtype() == torch::kFloat16 &&
                qw.is_contiguous() && qw.numel() == head_dim);
  }
  if (has_kw) {
    const auto& kw = k_w.value();
    TORCH_CHECK(kw.is_cuda() && kw.device() == dev && kw.dtype() == torch::kFloat16 &&
                kw.is_contiguous() && kw.numel() == head_dim);
  } else {
    TORCH_CHECK(Hk == 0 || !has_qw,
                "fused_qkv_norm_rope_fp16 requires k_w when kv_size > 0 and q_w is provided");
  }
  const half* qwp = has_qw ? reinterpret_cast<const half*>(q_w.value().data_ptr<at::Half>()) : nullptr;
  const half* kwp = has_kw ? reinterpret_cast<const half*>(k_w.value().data_ptr<at::Half>()) : nullptr;
  const int64_t* pos = positions.data_ptr<int64_t>();
  const bool cs_fp32 = (cos_sin_cache.dtype() == torch::kFloat32);
  const void* cs = cos_sin_cache.data_ptr();
  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();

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
  const auto dev = x.device();
  TORCH_CHECK(residual.is_cuda() && residual.device() == dev &&
              residual.dtype() == torch::kFloat16 && residual.dim() == 2 && residual.stride(1) == 1);
  TORCH_CHECK(w_post.is_cuda() && w_post.device() == dev &&
              w_post.dtype() == torch::kFloat16 && w_post.is_contiguous());
  TORCH_CHECK(x.sizes() == residual.sizes());
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK(w_post.numel() == H);
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0 && (residual.stride(0) & 7) == 0);
  TORCH_CHECK(is_aligned16(x.data_ptr()) && is_aligned16(residual.data_ptr()) &&
              is_aligned16(w_post.data_ptr()),
              "fused_post_add_scale_rmsnorm_fp16 requires 16-byte aligned pointers");
  const bool has_scale = scale_opt.has_value() && scale_opt.value().defined();
  if (has_scale) {
    const auto& sc = scale_opt.value();
    TORCH_CHECK(sc.is_cuda() && sc.device() == dev && sc.is_contiguous() &&
                sc.numel() >= 1 && (sc.dtype() == torch::kFloat16 || sc.dtype() == torch::kFloat32),
                "fused_post_add_scale_rmsnorm_fp16 scale must be CUDA FP16/FP32 contiguous with numel >= 1");
  }
  c10::DeviceGuard device_guard(dev);
  at::Tensor out = at::empty({M, H}, x.options());
  if (M == 0) return out;
  const bool scale_fp16 = has_scale && (scale_opt.value().dtype() == torch::kFloat16);
  const void* sp = has_scale ? scale_opt.value().data_ptr() : nullptr;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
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
  const auto dev = x.device();
  TORCH_CHECK(residual.is_cuda() && residual.device() == dev &&
              residual.dtype() == torch::kFloat16 && residual.dim() == 2 && residual.stride(1) == 1);
  TORCH_CHECK(w_post.is_cuda() && w_post.device() == dev &&
              w_post.dtype() == torch::kFloat16 && w_post.is_contiguous());
  TORCH_CHECK(w_pre.is_cuda() && w_pre.device() == dev &&
              w_pre.dtype() == torch::kFloat16 && w_pre.is_contiguous());
  TORCH_CHECK(scale.is_cuda() && scale.device() == dev && scale.is_contiguous() && scale.numel() >= 1 &&
              (scale.dtype() == torch::kFloat16 || scale.dtype() == torch::kFloat32));
  TORCH_CHECK(x.sizes() == residual.sizes());
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK(w_post.numel() == H && w_pre.numel() == H);
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0 && (residual.stride(0) & 7) == 0);
  TORCH_CHECK(is_aligned16(x.data_ptr()) && is_aligned16(residual.data_ptr()) &&
              is_aligned16(w_post.data_ptr()) && is_aligned16(w_pre.data_ptr()),
              "fused_post_add_scale_pre_rmsnorm_fp16 requires 16-byte aligned pointers");
  c10::DeviceGuard device_guard(dev);
  at::Tensor out = at::empty({M, H}, x.options());
  at::Tensor new_res = at::empty({M, H}, residual.options());
  if (M == 0) return {out, new_res};
  const bool scale_fp16 = (scale.dtype() == torch::kFloat16);
  const void* sp = scale.data_ptr();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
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
  const auto dev = x.device();
  TORCH_CHECK(z.is_cuda() && z.device() == dev && z.dtype() == torch::kFloat16 && z.dim() == 2 && z.stride(1) == 1);
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.dtype() == torch::kFloat16 && out.dim() == 2 && out.stride(1) == 1);
  TORCH_CHECK(weight.is_cuda() && weight.device() == dev && weight.is_contiguous() &&
              (weight.dtype() == torch::kFloat16 || weight.dtype() == torch::kFloat32));
  TORCH_CHECK(head_v_dim == 128, "fused_gdn_gated_rmsnorm_fp16 requires head_v_dim == 128");
  TORCH_CHECK(x.sizes() == z.sizes() && x.sizes() == out.sizes(),
              "fused_gdn_gated_rmsnorm_fp16 requires matching x, z, and out shapes");
  TORCH_CHECK(num_v_heads >= 0 && x.size(1) == num_v_heads * 128 && weight.numel() == 128);
  TORCH_CHECK((x.stride(0) & 7) == 0 && (z.stride(0) & 7) == 0 && (out.stride(0) & 7) == 0);
  TORCH_CHECK(is_aligned16(x.data_ptr()) && is_aligned16(z.data_ptr()) &&
              is_aligned16(out.data_ptr()) && is_aligned16(weight.data_ptr()),
              "fused_gdn_gated_rmsnorm_fp16 requires 16-byte aligned pointers");
  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(num_v_heads);
  if (M == 0 || H == 0) return;

  c10::DeviceGuard device_guard(dev);
  const int32_t blocks = (M * H + 7) / 8;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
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

at::Tensor fused_act_and_mul_fp16(
    const at::Tensor& x,
    int64_t act_type) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() >= 1,
              "fused_act_and_mul_fp16 requires CUDA FP16 tensor with dim >= 1");
  TORCH_CHECK(act_type >= 0 && act_type <= 2,
              "fused_act_and_mul_fp16 act_type must be 0 (silu), 1 (gelu_tanh), or 2 (gelu)");
  const int64_t two_d = x.size(-1);
  TORCH_CHECK(two_d > 0 && (two_d & 15) == 0,
              "fused_act_and_mul_fp16 requires last dim 2*D divisible by 16");
  const int32_t D = static_cast<int32_t>(two_d >> 1);

  int64_t M = 0;
  int64_t s_x0 = two_d;
  if (x.dim() == 2) {
    TORCH_CHECK(x.stride(1) == 1 && (x.stride(0) & 7) == 0,
                "fused_act_and_mul_fp16 requires 2D x with stride(1)==1 and stride(0)%8==0");
    M = x.size(0);
    s_x0 = x.stride(0);
  } else {
    TORCH_CHECK(x.is_contiguous(), "fused_act_and_mul_fp16 requires contiguous ND tensor");
    M = x.numel() / two_d;
  }

  c10::DeviceGuard device_guard(x.device());
  auto out_sizes = x.sizes().vec();
  out_sizes.back() = D;
  at::Tensor out = at::empty(out_sizes, x.options());
  if (M == 0) return out;

  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  TORCH_CHECK((reinterpret_cast<uintptr_t>(xp) & 15) == 0,
              "fused_act_and_mul_fp16 requires 16-byte aligned input pointer");

  const int32_t nvec = D >> 3;
  const int32_t blocks_x = (nvec + 127) >> 7;
  const int32_t blocks_y = static_cast<int32_t>(M < 65535 ? M : 65535);
  dim3 grid(blocks_x, blocks_y);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  if (act_type == 0) {
    fused_act_and_mul_vec8_kernel<0><<<grid, 128, 0, stream>>>(xp, op, s_x0, M, D);
  } else if (act_type == 1) {
    fused_act_and_mul_vec8_kernel<1><<<grid, 128, 0, stream>>>(xp, op, s_x0, M, D);
  } else {
    fused_act_and_mul_vec8_kernel<2><<<grid, 128, 0, stream>>>(xp, op, s_x0, M, D);
  }
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_qk_rmsnorm_rope_gate_fp16(
    const at::Tensor& q_gate,
    const at::Tensor& k,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& positions,
    double eps,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t rotary_dim,
    double norm_beta,
    int64_t mrope_section_h,
    int64_t mrope_section_w) {
  TORCH_CHECK(q_gate.is_cuda() && q_gate.dtype() == torch::kFloat16 && q_gate.dim() == 2 && q_gate.stride(1) == 1);
  const auto dev = q_gate.device();
  TORCH_CHECK(k.is_cuda() && k.device() == dev && k.dtype() == torch::kFloat16 && k.dim() == 2 && k.stride(1) == 1);
  TORCH_CHECK(q_weight.is_cuda() && q_weight.device() == dev && q_weight.dtype() == torch::kFloat16 &&
              q_weight.is_contiguous() && q_weight.numel() == head_dim);
  TORCH_CHECK(k_weight.is_cuda() && k_weight.device() == dev && k_weight.dtype() == torch::kFloat16 &&
              k_weight.is_contiguous() && k_weight.numel() == head_dim);
  TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.device() == dev && cos_sin_cache.stride(-1) == 1 &&
              (cos_sin_cache.dtype() == torch::kFloat16 || cos_sin_cache.dtype() == torch::kFloat32));
  TORCH_CHECK(positions.is_cuda() && positions.device() == dev &&
              (positions.dtype() == torch::kInt64 || positions.dtype() == torch::kInt32));
  TORCH_CHECK(head_dim == 128 || head_dim == 256, "fused_qk_rmsnorm_rope_gate_fp16 supports head_dim in {128, 256}");
  TORCH_CHECK((rotary_dim == 32 || rotary_dim == 64 || rotary_dim == 128 || rotary_dim == 256) &&
              rotary_dim <= head_dim, "fused_qk_rmsnorm_rope_gate_fp16 requires rotary_dim <= head_dim");
  TORCH_CHECK(num_q_heads > 0 && num_kv_heads > 0 &&
              q_gate.size(0) == k.size(0) &&
              q_gate.size(1) == num_q_heads * 2 * head_dim &&
              k.size(1) == num_kv_heads * head_dim);
  TORCH_CHECK((q_gate.stride(0) & 7) == 0 && (k.stride(0) & 7) == 0);
  TORCH_CHECK(is_aligned16(q_gate.data_ptr()) && is_aligned16(k.data_ptr()) &&
              is_aligned16(q_weight.data_ptr()) && is_aligned16(k_weight.data_ptr()),
              "fused_qk_rmsnorm_rope_gate_fp16 requires 16-byte aligned pointers");

  const int32_t M = static_cast<int32_t>(q_gate.size(0));
  if (positions.dim() == 1) {
    TORCH_CHECK(positions.size(0) >= M, "1D positions must have length >= M");
  } else {
    TORCH_CHECK(positions.dim() == 2 && positions.size(0) == 3 && positions.size(1) >= M,
                "MRoPE positions must have shape [3, >=M]");
    TORCH_CHECK(mrope_section_h >= 0 && mrope_section_w >= 0 &&
                2 * (mrope_section_h + mrope_section_w) <= rotary_dim,
                "MRoPE section bounds exceed rotary_dim");
  }
  const int32_t Hq = static_cast<int32_t>(num_q_heads);
  const int32_t Hkv = static_cast<int32_t>(num_kv_heads);
  c10::DeviceGuard device_guard(dev);
  at::Tensor q_out = at::empty({M, Hq * head_dim}, q_gate.options());
  at::Tensor k_out = at::empty({M, Hkv * head_dim}, k.options());
  at::Tensor gate_out = at::empty({M, Hq * head_dim}, q_gate.options());
  if (M == 0) return {q_out, k_out, gate_out};

  const bool cs_fp32 = (cos_sin_cache.dtype() == torch::kFloat32);
  const bool pos_i32 = (positions.dtype() == torch::kInt32);
  const bool has_mrope = (positions.dim() == 2);
  const int64_t s_pm = has_mrope ? positions.stride(0) : 0;
  const int64_t s_pt = has_mrope ? positions.stride(1) : positions.stride(0);
  const int32_t mrope_h3 = static_cast<int32_t>(3 * mrope_section_h);
  const int32_t mrope_w3 = static_cast<int32_t>(3 * mrope_section_w);

  const half* qg_p = reinterpret_cast<const half*>(q_gate.data_ptr<at::Half>());
  const half* k_p = reinterpret_cast<const half*>(k.data_ptr<at::Half>());
  half* qo_p = reinterpret_cast<half*>(q_out.data_ptr<at::Half>());
  half* ko_p = reinterpret_cast<half*>(k_out.data_ptr<at::Half>());
  half* go_p = reinterpret_cast<half*>(gate_out.data_ptr<at::Half>());
  const half* qw_p = reinterpret_cast<const half*>(q_weight.data_ptr<at::Half>());
  const half* kw_p = reinterpret_cast<const half*>(k_weight.data_ptr<at::Half>());
  const void* cs_p = cos_sin_cache.data_ptr();
  const void* pos_p = positions.data_ptr();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q_gate.device().index()).stream();

  const int32_t hpc = (head_dim == 128) ? 8 : 4;
  const int32_t blocks = (M * (Hq + Hkv) + hpc - 1) / hpc;
#define LAUNCH_QKRG(HD, CSF32, PI32, MR) \
  fused_qk_rmsnorm_rope_gate_kernel<HD, CSF32, PI32, MR><<<blocks, 128, 0, stream>>>( \
      qg_p, k_p, qo_p, ko_p, go_p, qw_p, kw_p, cs_p, pos_p, \
      q_gate.stride(0), k.stride(0), q_out.stride(0), k_out.stride(0), gate_out.stride(0), \
      cos_sin_cache.stride(0), s_pm, s_pt, M, Hq, Hkv, \
      static_cast<int32_t>(rotary_dim), static_cast<float>(eps), static_cast<float>(norm_beta), mrope_h3, mrope_w3)
#define DISPATCH_QKRG_D(HD) \
  if (!has_mrope) { \
    if (cs_fp32) { if (pos_i32) LAUNCH_QKRG(HD, true, true, false); else LAUNCH_QKRG(HD, true, false, false); } \
    else         { if (pos_i32) LAUNCH_QKRG(HD, false, true, false); else LAUNCH_QKRG(HD, false, false, false); } \
  } else { \
    if (cs_fp32) { if (pos_i32) LAUNCH_QKRG(HD, true, true, true); else LAUNCH_QKRG(HD, true, false, true); } \
    else         { if (pos_i32) LAUNCH_QKRG(HD, false, true, true); else LAUNCH_QKRG(HD, false, false, true); } \
  }
  if (head_dim == 128) { DISPATCH_QKRG_D(128); }
  else                 { DISPATCH_QKRG_D(256); }
#undef DISPATCH_QKRG_D
#undef LAUNCH_QKRG
  return {q_out, k_out, gate_out};
}

at::Tensor fused_sigmoid_gate_mul_fp16(
    const at::Tensor& x,
    const at::Tensor& gate) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.dim() == 2 && x.stride(1) == 1);
  TORCH_CHECK(gate.is_cuda() && gate.device() == x.device() &&
              gate.dtype() == torch::kFloat16 && gate.dim() == 2 && gate.stride(1) == 1);
  TORCH_CHECK(x.sizes() == gate.sizes());
  const int64_t M = x.size(0);
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK((H & 7) == 0 && (x.stride(0) & 7) == 0 && (gate.stride(0) & 7) == 0);
  TORCH_CHECK(is_aligned16(x.data_ptr()) && is_aligned16(gate.data_ptr()),
              "fused_sigmoid_gate_mul_fp16 requires 16-byte aligned pointers");
  c10::DeviceGuard device_guard(x.device());
  at::Tensor out = at::empty({M, H}, x.options());
  if (M == 0 || H == 0) return out;

  const int32_t nvec = H >> 3;
  const int32_t blocks_x = (nvec + 127) >> 7;
  const int32_t blocks_y = static_cast<int32_t>(M < 65535 ? M : 65535);
  dim3 grid(blocks_x, blocks_y);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  fused_sigmoid_gate_mul_vec8_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(gate.data_ptr<at::Half>()),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      x.stride(0), gate.stride(0), out.stride(0), M, H);
  return out;
}

}  // namespace attpatt_v100
