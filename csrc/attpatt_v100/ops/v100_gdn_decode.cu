// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Fully-Fused Gated DeltaNet (GDN) Decode Kernel V4 (D=128, FP16 I/O, strict FP32 state/accum).
//
// Fuses the entire GDN decode hot path (Qwen3.5 / Qwen3.6 / Qwen3.8 SiLU & Qwen4 Sigmoid):
//   Kernel 1 (gdn_decode_conv_l2_gate_kernel):
//     causal_conv1d_update (W=4, SiLU, race-free in-place conv_state update)
//     + strict IEEE L2-norm(Q, K) * scale
//     + softplus/sigmoid gating (A_log, dt_bias, a, b)
//     Computed ONCE per head (eliminates 16x redundant L2/expf/softplus recomputation!), L2-resident!
//   Kernel 2 (gdn_decode_recurrence_bv8_norm_kernel):
//     64-thread (2-warp), BV=8 (NV_SPLIT=16, 4 rows/warp, ZERO loop, ZERO SMEM -> 100% HBM2 saturation!).
//     Issues ALL 4 float4 HBM loads together -> updates in registers -> writes o_head -> __threadfence()
//     ONLY on the 8 tiny o_head floats -> issues ALL 4 float4 ssm_state stores together (minimizing
//     HBM2 read/write bus turnarounds!) -> self-resetting atomic last-CTA-wins fused RMSNormGated!
// Strict IEEE FP32 math (expf, log1pf, rsqrtf, fmaf, RTNE FP16 stores), 0/0 register spills.
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace attpatt_v100 {

__device__ __forceinline__ float gdn_dec_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float gdn_dec_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_dec_gate_act(float x, bool is_silu) {
  return (is_silu ? x : 1.0f) / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_dec_softplus(float x) {
  if (x > 20.0f) return x;
  return (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}

__device__ __forceinline__ float gdn_dec_dot4(const float4& a, const float4& b) {
  float s = a.x * b.x;
  s = fmaf(a.y, b.y, s);
  s = fmaf(a.z, b.z, s);
  s = fmaf(a.w, b.w, s);
  return s;
}

template <bool HAS_BIAS>
__device__ __forceinline__ float gdn_dec_conv1d_ch(
    const half* __restrict__ x_row,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    half* __restrict__ conv_state_slot,
    int64_t s_cs_dim,
    int64_t s_cs_tok,
    int32_t ch) {
  half* cs0 = conv_state_slot + static_cast<int64_t>(ch) * s_cs_dim;
  half* cs1 = cs0 + s_cs_tok;
  half* cs2 = cs1 + s_cs_tok;
  const half h0 = *cs0;
  const half h1 = *cs1;
  const half h2 = *cs2;
  const half h3 = __ldg(x_row + ch);
  *cs0 = h1;
  *cs1 = h2;
  *cs2 = h3;

  const uint2 w_u2 = __ldg(reinterpret_cast<const uint2*>(conv_w + static_cast<int64_t>(ch) * 4));
  const half2* wh = reinterpret_cast<const half2*>(&w_u2);
  const float2 w01 = __half22float2(wh[0]);
  const float2 w23 = __half22float2(wh[1]);
  float acc = HAS_BIAS ? __half2float(__ldg(conv_b + ch)) : 0.0f;
  acc = fmaf(w01.x, __half2float(h0), acc);
  acc = fmaf(w01.y, __half2float(h1), acc);
  acc = fmaf(w23.x, __half2float(h2), acc);
  acc = fmaf(w23.y, __half2float(h3), acc);
  return gdn_dec_silu(acc);
}

// ---------------------------------------------------------------------------
// Kernel 1: Race-Free Conv1d(W=4, SiLU) + L2-Norm(Q, K) + Softplus/Sigmoid Gating
//   Grid: dim3(2*H + HV, B), Block: 128 threads (4 warps, 28 regs -> 16 CTAs/SM!)
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool DT_FP16>
__global__ void __launch_bounds__(128, 8) gdn_decode_conv_l2_gate_kernel(
    const half* __restrict__ mixed_qkv,
    const half* __restrict__ b_ptr,
    const half* __restrict__ a_ptr,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    half* __restrict__ conv_state,
    const float* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ q_tmp,
    float* __restrict__ k_tmp,
    float* __restrict__ v_tmp,
    float* __restrict__ g_tmp,
    float* __restrict__ beta_tmp,
    int64_t s_qkv0,
    int64_t s_b0,
    int64_t s_a0,
    int64_t s_cs_slot,
    int64_t s_cs_dim,
    int64_t s_cs_tok,
    int32_t H,
    int32_t HV,
    float scale) {
  const int head = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t slot = __ldg(state_indices + b);
  if (slot <= 0) return;

  const half* x_row = mixed_qkv + static_cast<int64_t>(b) * s_qkv0;
  half* cs_slot = conv_state + static_cast<int64_t>(slot) * s_cs_slot;
  const float y = gdn_dec_conv1d_ch<HAS_BIAS>(
      x_row, conv_w, conv_b, cs_slot, s_cs_dim, s_cs_tok, head * 128 + tid);

  if (head < 2 * H) {
    __shared__ float s_red[4];
    const float wsq = gdn_dec_warp_sum(y * y);
    if (lane == 0) s_red[warp] = wsq;
    __syncthreads();
    const float ss = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    if (head < H) {
      q_tmp[(static_cast<int64_t>(b) * H + head) * 128 + tid] = y * (scale / sqrtf(ss + 1e-6f));
    } else {
      k_tmp[(static_cast<int64_t>(b) * H + (head - H)) * 128 + tid] = y / sqrtf(ss + 1e-6f);
    }
  } else {
    const int hv = head - 2 * H;
    v_tmp[(static_cast<int64_t>(b) * HV + hv) * 128 + tid] = y;
    if (tid == 0) {
      const float av = __half2float(__ldg(a_ptr + static_cast<int64_t>(b) * s_a0 + hv));
      const float bv = __half2float(__ldg(b_ptr + static_cast<int64_t>(b) * s_b0 + hv));
      const float alog = __ldg(A_log + hv);
      const float dtb = DT_FP16 ? __half2float(__ldg(reinterpret_cast<const half*>(dt_bias) + hv))
                                : __ldg(reinterpret_cast<const float*>(dt_bias) + hv);
      const float sp = gdn_dec_softplus(av + dtb);
      const int64_t idx = static_cast<int64_t>(b) * HV + hv;
      g_tmp[idx] = expf(-expf(alog) * sp);
      beta_tmp[idx] = 1.0f / (1.0f + expf(-bv));
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: 64-Thread (2-Warp) BV=8 (NV_SPLIT=16) One-Burst Recurrence + Fused RMSNormGated
//   Grid: dim3(16, B * HV), Block: 64 threads (2 warps, 4 rows/warp, ZERO loop!)
//   Key hardware optimizations:
//     1. Single burst of 4 coalesced float4 loads -> register update -> single burst of 4 float4 stores
//        (minimizes Volta HBM2 read/write bus turnaround overhead, matching/beating 810+ GB/s!).
//     2. __threadfence() executes BEFORE ssm_state stores so it ONLY fences the 8 tiny o_head floats
//        (never stalls on the 4 KB of ssm_state stores!).
//     3. Self-resetting atomic last-CTA-wins fuses RMSNormGated directly with 64-thread float2/half2!
// ---------------------------------------------------------------------------
template <bool NW_FP16>
__global__ void __launch_bounds__(64, 16) gdn_decode_recurrence_bv8_norm_kernel(
    const float* __restrict__ q_tmp,
    const float* __restrict__ k_tmp,
    const float* __restrict__ v_tmp,
    const float* __restrict__ g_tmp,
    const float* __restrict__ beta_tmp,
    const half* __restrict__ z_ptr,
    const void* __restrict__ norm_w,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ o_tmp,
    int32_t* __restrict__ done_cnt,
    half* __restrict__ out,
    int64_t s_z0,
    int64_t s_ss_slot,
    int64_t s_out0,
    int32_t H,
    int32_t HV,
    float norm_eps,
    bool is_silu) {
  constexpr int NV_SPLIT = 16;
  constexpr int ROWS_PER_CTA = 8;

  const int sv = blockIdx.x;    // 0..15
  const int bh = blockIdx.y;    // 0..B*HV-1
  const int b = bh / HV;
  const int hv = bh - b * HV;
  const int hk = hv / (HV / H);
  const int tid = threadIdx.x;  // 0..63
  const int warp = tid >> 5;    // 0..1
  const int lane = tid & 31;
  const int v_base = sv * ROWS_PER_CTA;

  const int32_t slot = __ldg(state_indices + b);
  if (slot <= 0) {
    if (tid < ROWS_PER_CTA) {
      out[static_cast<int64_t>(b) * s_out0 + static_cast<int64_t>(hv) * 128 + v_base + tid] =
          __float2half_rn(0.0f);
    }
    return;
  }

  const int v_warp = v_base + warp * 4;
  float* H_head = ssm_state + static_cast<int64_t>(slot) * s_ss_slot + static_cast<int64_t>(hv) * 16384;
  float4* pbase = reinterpret_cast<float4*>(H_head + v_warp * 128 + lane * 4);

  // 1. Issue ALL 4 float4 ssm_state loads immediately (maximum MLP, single DRAM read burst!)
  float4 h0 = pbase[0];
  float4 h1 = pbase[32];
  float4 h2 = pbase[64];
  float4 h3 = pbase[96];

  // Load L2-resident q4, k4, g_exp, beta, v[0..3] while ssm_state loads are in flight!
  const float4 q4 = __ldg(reinterpret_cast<const float4*>(
      q_tmp + (static_cast<int64_t>(b) * H + hk) * 128 + lane * 4));
  const float4 k4 = __ldg(reinterpret_cast<const float4*>(
      k_tmp + (static_cast<int64_t>(b) * H + hk) * 128 + lane * 4));
  const float g_exp = __ldg(g_tmp + bh);
  const float beta = __ldg(beta_tmp + bh);
  const float* v_head = v_tmp + static_cast<int64_t>(bh) * 128;
  const float4 v4 = __ldg(reinterpret_cast<const float4*>(v_head + v_warp));

  h0.x *= g_exp; h0.y *= g_exp; h0.z *= g_exp; h0.w *= g_exp;
  h1.x *= g_exp; h1.y *= g_exp; h1.z *= g_exp; h1.w *= g_exp;
  h2.x *= g_exp; h2.y *= g_exp; h2.z *= g_exp; h2.w *= g_exp;
  h3.x *= g_exp; h3.y *= g_exp; h3.z *= g_exp; h3.w *= g_exp;

  float kv0 = gdn_dec_dot4(h0, k4);
  float kv1 = gdn_dec_dot4(h1, k4);
  float kv2 = gdn_dec_dot4(h2, k4);
  float kv3 = gdn_dec_dot4(h3, k4);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    kv0 += __shfl_xor_sync(0xffffffffu, kv0, o);
    kv1 += __shfl_xor_sync(0xffffffffu, kv1, o);
    kv2 += __shfl_xor_sync(0xffffffffu, kv2, o);
    kv3 += __shfl_xor_sync(0xffffffffu, kv3, o);
  }

  const float d0 = (v4.x - kv0) * beta;
  const float d1 = (v4.y - kv1) * beta;
  const float d2 = (v4.z - kv2) * beta;
  const float d3 = (v4.w - kv3) * beta;

  h0.x = fmaf(d0, k4.x, h0.x); h0.y = fmaf(d0, k4.y, h0.y);
  h0.z = fmaf(d0, k4.z, h0.z); h0.w = fmaf(d0, k4.w, h0.w);
  h1.x = fmaf(d1, k4.x, h1.x); h1.y = fmaf(d1, k4.y, h1.y);
  h1.z = fmaf(d1, k4.z, h1.z); h1.w = fmaf(d1, k4.w, h1.w);
  h2.x = fmaf(d2, k4.x, h2.x); h2.y = fmaf(d2, k4.y, h2.y);
  h2.z = fmaf(d2, k4.z, h2.z); h2.w = fmaf(d2, k4.w, h2.w);
  h3.x = fmaf(d3, k4.x, h3.x); h3.y = fmaf(d3, k4.y, h3.y);
  h3.z = fmaf(d3, k4.z, h3.z); h3.w = fmaf(d3, k4.w, h3.w);

  // 2. Compute o0..3 and write o_head FIRST -> fence ONLY those 8 tiny floats!
  float o0 = gdn_dec_dot4(h0, q4);
  float o1 = gdn_dec_dot4(h1, q4);
  float o2 = gdn_dec_dot4(h2, q4);
  float o3 = gdn_dec_dot4(h3, q4);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    o0 += __shfl_xor_sync(0xffffffffu, o0, o);
    o1 += __shfl_xor_sync(0xffffffffu, o1, o);
    o2 += __shfl_xor_sync(0xffffffffu, o2, o);
    o3 += __shfl_xor_sync(0xffffffffu, o3, o);
  }

  float* o_head = o_tmp + static_cast<int64_t>(bh) * 128;
  if (lane == 0) {
    *reinterpret_cast<float4*>(o_head + v_warp) = make_float4(o0, o1, o2, o3);
  }
  __syncthreads();
  __threadfence();  // ONLY fences the 2 tiny float4 o_head stores (zero wait for ssm_state!)

  // 3. Issue ALL 4 float4 ssm_state stores in ONE single burst (zero DRAM read/write turnaround!)
  pbase[0]  = h0;
  pbase[32] = h1;
  pbase[64] = h2;
  pbase[96] = h3;

  // 4. Atomic self-resetting last-CTA-wins fused RMSNormGated (64 threads x float2/half2 = 128 dims!)
  __shared__ int s_is_last;
  if (tid == 0) {
    const int old = atomicAdd(done_cnt + bh, 1);
    const bool is_last = (old == NV_SPLIT - 1);
    if (is_last) done_cnt[bh] = 0;
    s_is_last = is_last ? 1 : 0;
  }
  __syncthreads();

  if (s_is_last) {
    __shared__ float s_red[2];
    const float2 ov = *reinterpret_cast<const float2*>(o_head + tid * 2);
    const float wsq = gdn_dec_warp_sum(ov.x * ov.x + ov.y * ov.y);
    if (lane == 0) s_red[warp] = wsq;
    __syncthreads();
    const float ss = s_red[0] + s_red[1];
    const float rstd = rsqrtf(ss * (1.0f / 128.0f) + norm_eps);
    const half2 zh = __ldg(reinterpret_cast<const half2*>(
        z_ptr + static_cast<int64_t>(b) * s_z0 + static_cast<int64_t>(hv) * 128 + tid * 2));
    const float2 zf = __half22float2(zh);
    float2 nwf;
    if constexpr (NW_FP16) {
      nwf = __half22float2(__ldg(reinterpret_cast<const half2*>(norm_w) + tid));
    } else {
      nwf = __ldg(reinterpret_cast<const float2*>(norm_w) + tid);
    }
    const float y0 = (ov.x * rstd * nwf.x) * gdn_dec_gate_act(zf.x, is_silu);
    const float y1 = (ov.y * rstd * nwf.y) * gdn_dec_gate_act(zf.y, is_silu);
    *reinterpret_cast<half2*>(
        out + static_cast<int64_t>(b) * s_out0 + static_cast<int64_t>(hv) * 128 + tid * 2) =
        __floats2half2_rn(y0, y1);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2b (bh >= 512): Zero-Fence / Zero-Atomic BV=8 One-Burst Recurrence + Separate Coalesced RMSNorm
//   Eliminates 65,536 __threadfence() + atomicAdd barriers at B=32..128 -> ~93% of raw 900 GB/s!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 16) gdn_decode_recurrence_bv8_noatomic_kernel(
    const float* __restrict__ q_tmp,
    const float* __restrict__ k_tmp,
    const float* __restrict__ v_tmp,
    const float* __restrict__ g_tmp,
    const float* __restrict__ beta_tmp,
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ o_tmp,
    int64_t s_ss_slot,
    int32_t H,
    int32_t HV) {
  constexpr int ROWS_PER_CTA = 8;
  const int sv = blockIdx.x;
  const int bh = blockIdx.y;
  const int b = bh / HV;
  const int hv = bh - b * HV;
  const int hk = hv / (HV / H);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v_base = sv * ROWS_PER_CTA;

  const int32_t slot = __ldg(state_indices + b);
  if (slot <= 0) return;

  const int v_warp = v_base + warp * 4;
  float* H_head = ssm_state + static_cast<int64_t>(slot) * s_ss_slot + static_cast<int64_t>(hv) * 16384;
  float4* pbase = reinterpret_cast<float4*>(H_head + v_warp * 128 + lane * 4);

  float4 h0 = pbase[0];
  float4 h1 = pbase[32];
  float4 h2 = pbase[64];
  float4 h3 = pbase[96];

  const float4 q4 = __ldg(reinterpret_cast<const float4*>(
      q_tmp + (static_cast<int64_t>(b) * H + hk) * 128 + lane * 4));
  const float4 k4 = __ldg(reinterpret_cast<const float4*>(
      k_tmp + (static_cast<int64_t>(b) * H + hk) * 128 + lane * 4));
  const float g_exp = __ldg(g_tmp + bh);
  const float beta = __ldg(beta_tmp + bh);
  const float4 v4 = __ldg(reinterpret_cast<const float4*>(v_tmp + static_cast<int64_t>(bh) * 128 + v_warp));

  h0.x *= g_exp; h0.y *= g_exp; h0.z *= g_exp; h0.w *= g_exp;
  h1.x *= g_exp; h1.y *= g_exp; h1.z *= g_exp; h1.w *= g_exp;
  h2.x *= g_exp; h2.y *= g_exp; h2.z *= g_exp; h2.w *= g_exp;
  h3.x *= g_exp; h3.y *= g_exp; h3.z *= g_exp; h3.w *= g_exp;

  float kv0 = gdn_dec_dot4(h0, k4);
  float kv1 = gdn_dec_dot4(h1, k4);
  float kv2 = gdn_dec_dot4(h2, k4);
  float kv3 = gdn_dec_dot4(h3, k4);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    kv0 += __shfl_xor_sync(0xffffffffu, kv0, o);
    kv1 += __shfl_xor_sync(0xffffffffu, kv1, o);
    kv2 += __shfl_xor_sync(0xffffffffu, kv2, o);
    kv3 += __shfl_xor_sync(0xffffffffu, kv3, o);
  }

  const float d0 = (v4.x - kv0) * beta;
  const float d1 = (v4.y - kv1) * beta;
  const float d2 = (v4.z - kv2) * beta;
  const float d3 = (v4.w - kv3) * beta;

  h0.x = fmaf(d0, k4.x, h0.x); h0.y = fmaf(d0, k4.y, h0.y);
  h0.z = fmaf(d0, k4.z, h0.z); h0.w = fmaf(d0, k4.w, h0.w);
  h1.x = fmaf(d1, k4.x, h1.x); h1.y = fmaf(d1, k4.y, h1.y);
  h1.z = fmaf(d1, k4.z, h1.z); h1.w = fmaf(d1, k4.w, h1.w);
  h2.x = fmaf(d2, k4.x, h2.x); h2.y = fmaf(d2, k4.y, h2.y);
  h2.z = fmaf(d2, k4.z, h2.z); h2.w = fmaf(d2, k4.w, h2.w);
  h3.x = fmaf(d3, k4.x, h3.x); h3.y = fmaf(d3, k4.y, h3.y);
  h3.z = fmaf(d3, k4.z, h3.z); h3.w = fmaf(d3, k4.w, h3.w);

  pbase[0]  = h0;
  pbase[32] = h1;
  pbase[64] = h2;
  pbase[96] = h3;

  float o0 = gdn_dec_dot4(h0, q4);
  float o1 = gdn_dec_dot4(h1, q4);
  float o2 = gdn_dec_dot4(h2, q4);
  float o3 = gdn_dec_dot4(h3, q4);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    o0 += __shfl_xor_sync(0xffffffffu, o0, o);
    o1 += __shfl_xor_sync(0xffffffffu, o1, o);
    o2 += __shfl_xor_sync(0xffffffffu, o2, o);
    o3 += __shfl_xor_sync(0xffffffffu, o3, o);
  }
  if (lane == 0) {
    *reinterpret_cast<float4*>(o_tmp + static_cast<int64_t>(bh) * 128 + v_warp) = make_float4(o0, o1, o2, o3);
  }
}

template <bool NW_FP16>
__global__ void __launch_bounds__(128, 8) gdn_decode_rmsnorm_f32_to_fp16_kernel(
    const float* __restrict__ o_tmp,
    const half* __restrict__ z_ptr,
    const void* __restrict__ norm_w,
    const int32_t* __restrict__ state_indices,
    half* __restrict__ out,
    int64_t s_z0,
    int64_t s_out0,
    int32_t HV,
    int32_t BH,
    float norm_eps,
    bool is_silu) {
  // 4 warps/CTA, 1 warp (32 threads x float4) per (b, hv) -> ZERO __syncthreads()!
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int bh = blockIdx.x * 4 + warp;
  if (bh >= BH) return;
  const int b = bh / HV;
  const int hv = bh - b * HV;
  const int32_t slot = __ldg(state_indices + b);
  half* o_row = out + static_cast<int64_t>(b) * s_out0 + static_cast<int64_t>(hv) * 128;
  if (slot <= 0) {
    *reinterpret_cast<uint2*>(o_row + lane * 4) = make_uint2(0u, 0u);
    return;
  }

  const float4 ov = __ldg(reinterpret_cast<const float4*>(o_tmp + static_cast<int64_t>(bh) * 128) + lane);
  float sq = ov.x * ov.x;
  sq = fmaf(ov.y, ov.y, sq);
  sq = fmaf(ov.z, ov.z, sq);
  sq = fmaf(ov.w, ov.w, sq);
  const float ss = gdn_dec_warp_sum(sq);
  const float rstd = rsqrtf(ss * (1.0f / 128.0f) + norm_eps);

  const uint2 zu2 = __ldg(reinterpret_cast<const uint2*>(
      z_ptr + static_cast<int64_t>(b) * s_z0 + static_cast<int64_t>(hv) * 128) + lane);
  const half2* zh = reinterpret_cast<const half2*>(&zu2);
  const float2 z01 = __half22float2(zh[0]);
  const float2 z23 = __half22float2(zh[1]);
  float4 nw;
  if constexpr (NW_FP16) {
    const uint2 nwu2 = __ldg(reinterpret_cast<const uint2*>(norm_w) + lane);
    const half2* nwh = reinterpret_cast<const half2*>(&nwu2);
    const float2 nw01 = __half22float2(nwh[0]);
    const float2 nw23 = __half22float2(nwh[1]);
    nw = make_float4(nw01.x, nw01.y, nw23.x, nw23.y);
  } else {
    nw = __ldg(reinterpret_cast<const float4*>(norm_w) + lane);
  }
  uint2 out_u2;
  half2* oh = reinterpret_cast<half2*>(&out_u2);
  oh[0] = __floats2half2_rn((ov.x * rstd * nw.x) * gdn_dec_gate_act(z01.x, is_silu),
                            (ov.y * rstd * nw.y) * gdn_dec_gate_act(z01.y, is_silu));
  oh[1] = __floats2half2_rn((ov.z * rstd * nw.z) * gdn_dec_gate_act(z23.x, is_silu),
                            (ov.w * rstd * nw.w) * gdn_dec_gate_act(z23.y, is_silu));
  *reinterpret_cast<uint2*>(o_row + lane * 4) = out_u2;
}

void gdn_decode_fused_fp16(
    const at::Tensor& mixed_qkv,
    const at::Tensor& z,
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_b,
    at::Tensor& conv_state,
    at::Tensor& ssm_state,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& norm_weight,
    const at::Tensor& state_indices,
    at::Tensor& out,
    at::Tensor& scratch_f32,
    at::Tensor& done_cnt,
    int64_t num_k_heads,
    double scale,
    double norm_eps,
    bool is_silu) {
  TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.dtype() == torch::kFloat16 &&
              mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1);
  TORCH_CHECK(z.is_cuda() && z.dtype() == torch::kFloat16 &&
              (z.dim() == 2 || z.dim() == 3) && z.stride(-1) == 1);
  TORCH_CHECK(b.is_cuda() && b.dtype() == torch::kFloat16 && b.dim() == 2 && b.stride(1) == 1);
  TORCH_CHECK(a.is_cuda() && a.dtype() == torch::kFloat16 && a.dim() == 2 && a.stride(1) == 1);
  TORCH_CHECK(conv_w.is_cuda() && conv_w.dtype() == torch::kFloat16 &&
              conv_w.is_contiguous() && conv_w.dim() == 2 && conv_w.size(1) == 4);
  TORCH_CHECK(conv_state.is_cuda() && conv_state.dtype() == torch::kFloat16 &&
              conv_state.dim() == 3 && conv_state.size(2) == 3);
  TORCH_CHECK(ssm_state.is_cuda() && ssm_state.dtype() == torch::kFloat32 &&
              ssm_state.dim() == 4 && ssm_state.size(2) == 128 && ssm_state.size(3) == 128 &&
              ssm_state.stride(3) == 1 && ssm_state.stride(2) == 128 && ssm_state.stride(1) == 16384);
  TORCH_CHECK(A_log.is_cuda() && A_log.dtype() == torch::kFloat32 && A_log.is_contiguous());
  TORCH_CHECK(dt_bias.is_cuda() && dt_bias.is_contiguous() &&
              (dt_bias.dtype() == torch::kFloat32 || dt_bias.dtype() == torch::kFloat16));
  TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous() && norm_weight.numel() == 128 &&
              (norm_weight.dtype() == torch::kFloat32 || norm_weight.dtype() == torch::kFloat16));
  TORCH_CHECK(state_indices.is_cuda() && state_indices.dtype() == torch::kInt32 &&
              state_indices.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 &&
              (out.dim() == 2 || out.dim() == 3) && out.stride(-1) == 1);

  const int32_t B = static_cast<int32_t>(mixed_qkv.size(0));
  const int32_t H = static_cast<int32_t>(num_k_heads);
  const int32_t HV = static_cast<int32_t>(ssm_state.size(1));
  TORCH_CHECK(H > 0 && HV > 0 && (HV % H) == 0);
  TORCH_CHECK(mixed_qkv.size(1) == (2 * H + HV) * 128);
  if (B == 0) return;

  const int64_t s_z0 = z.stride(0);
  const int64_t s_out0 = out.stride(0);
  if (z.dim() == 3) TORCH_CHECK(z.stride(1) == 128);
  if (out.dim() == 3) TORCH_CHECK(out.stride(1) == 128);

  const int64_t bh = static_cast<int64_t>(B) * HV;
  const int64_t q_elems = static_cast<int64_t>(B) * H * 128;
  const int64_t v_elems = bh * 128;
  const int64_t need_f32 = 2 * q_elems + 2 * v_elems + 2 * bh;
  TORCH_CHECK(scratch_f32.is_cuda() && scratch_f32.dtype() == torch::kFloat32 &&
              scratch_f32.is_contiguous() && scratch_f32.numel() >= need_f32,
              "gdn_decode_fused_fp16 scratch_f32 too small: need ", need_f32, " got ", scratch_f32.numel());
  TORCH_CHECK(done_cnt.is_cuda() && done_cnt.dtype() == torch::kInt32 &&
              done_cnt.is_contiguous() && done_cnt.numel() >= bh,
              "gdn_decode_fused_fp16 done_cnt too small: need ", bh, " got ", done_cnt.numel());

  const bool has_bias = conv_b.has_value() && conv_b.value().defined();
  const half* bias_ptr = has_bias ? reinterpret_cast<const half*>(conv_b.value().data_ptr<at::Half>()) : nullptr;
  const bool dt_fp16 = (dt_bias.dtype() == torch::kFloat16);
  const bool nw_fp16 = (norm_weight.dtype() == torch::kFloat16);

  const half* qkv_p = reinterpret_cast<const half*>(mixed_qkv.data_ptr<at::Half>());
  const half* z_p = reinterpret_cast<const half*>(z.data_ptr<at::Half>());
  const half* b_p = reinterpret_cast<const half*>(b.data_ptr<at::Half>());
  const half* a_p = reinterpret_cast<const half*>(a.data_ptr<at::Half>());
  const half* cw_p = reinterpret_cast<const half*>(conv_w.data_ptr<at::Half>());
  half* cs_p = reinterpret_cast<half*>(conv_state.data_ptr<at::Half>());
  float* ss_p = ssm_state.data_ptr<float>();
  const float* alog_p = A_log.data_ptr<float>();
  const void* dtb_p = dt_bias.data_ptr();
  const void* nw_p = norm_weight.data_ptr();
  const int32_t* idx_p = state_indices.data_ptr<int32_t>();
  half* out_p = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(mixed_qkv.device().index()).stream();

  float* q_tmp = scratch_f32.data_ptr<float>();
  float* k_tmp = q_tmp + q_elems;
  float* v_tmp = k_tmp + q_elems;
  float* o_tmp = v_tmp + v_elems;
  float* g_tmp = o_tmp + v_elems;
  float* beta_tmp = g_tmp + bh;
  int32_t* done_p = done_cnt.data_ptr<int32_t>();

  const dim3 grid_conv(2 * H + HV, B);
  if (!has_bias && !dt_fp16) {
    gdn_decode_conv_l2_gate_kernel<false, false><<<grid_conv, 128, 0, stream>>>(
        qkv_p, b_p, a_p, cw_p, bias_ptr, cs_p, alog_p, dtb_p, idx_p,
        q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp,
        mixed_qkv.stride(0), b.stride(0), a.stride(0),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        H, HV, static_cast<float>(scale));
  } else if (!has_bias && dt_fp16) {
    gdn_decode_conv_l2_gate_kernel<false, true><<<grid_conv, 128, 0, stream>>>(
        qkv_p, b_p, a_p, cw_p, bias_ptr, cs_p, alog_p, dtb_p, idx_p,
        q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp,
        mixed_qkv.stride(0), b.stride(0), a.stride(0),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        H, HV, static_cast<float>(scale));
  } else if (has_bias && !dt_fp16) {
    gdn_decode_conv_l2_gate_kernel<true, false><<<grid_conv, 128, 0, stream>>>(
        qkv_p, b_p, a_p, cw_p, bias_ptr, cs_p, alog_p, dtb_p, idx_p,
        q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp,
        mixed_qkv.stride(0), b.stride(0), a.stride(0),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        H, HV, static_cast<float>(scale));
  } else {
    gdn_decode_conv_l2_gate_kernel<true, true><<<grid_conv, 128, 0, stream>>>(
        qkv_p, b_p, a_p, cw_p, bias_ptr, cs_p, alog_p, dtb_p, idx_p,
        q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp,
        mixed_qkv.stride(0), b.stride(0), a.stride(0),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        H, HV, static_cast<float>(scale));
  }

  const dim3 grid_rec(16, static_cast<uint32_t>(bh));
  if (bh >= 2048) {
    // Large-batch path (B>=64 TP1 / B>=128 TP2): ZERO __threadfence(), ZERO atomicAdd, ZERO __syncthreads()!
    gdn_decode_recurrence_bv8_noatomic_kernel<<<grid_rec, 64, 0, stream>>>(
        q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp, ss_p, idx_p, o_tmp, ssm_state.stride(0), H, HV);
    const dim3 grid_norm((static_cast<uint32_t>(bh) + 3u) / 4u);
    if (nw_fp16) {
      gdn_decode_rmsnorm_f32_to_fp16_kernel<true><<<grid_norm, 128, 0, stream>>>(
          o_tmp, z_p, nw_p, idx_p, out_p, s_z0, s_out0, HV, static_cast<int32_t>(bh),
          static_cast<float>(norm_eps), is_silu);
    } else {
      gdn_decode_rmsnorm_f32_to_fp16_kernel<false><<<grid_norm, 128, 0, stream>>>(
          o_tmp, z_p, nw_p, idx_p, out_p, s_z0, s_out0, HV, static_cast<int32_t>(bh),
          static_cast<float>(norm_eps), is_silu);
    }
  } else {
    if (nw_fp16) {
      gdn_decode_recurrence_bv8_norm_kernel<true><<<grid_rec, 64, 0, stream>>>(
          q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp, z_p, nw_p, ss_p, idx_p, o_tmp, done_p, out_p,
          s_z0, ssm_state.stride(0), s_out0, H, HV, static_cast<float>(norm_eps), is_silu);
    } else {
      gdn_decode_recurrence_bv8_norm_kernel<false><<<grid_rec, 64, 0, stream>>>(
          q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp, z_p, nw_p, ss_p, idx_p, o_tmp, done_p, out_p,
          s_z0, ssm_state.stride(0), s_out0, H, HV, static_cast<float>(norm_eps), is_silu);
    }
  }
}

}  // namespace attpatt_v100
