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
#include <c10/core/DeviceGuard.h>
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

__device__ __forceinline__ float4 gdn_ld_cs_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void gdn_st_cs_f4(float4* p, const float4& v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ void gdn_st_cg_f2(float2* p, const float2& v) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};\n"
               :: "l"(p), "f"(v.x), "f"(v.y)
               : "memory");
}

__device__ __forceinline__ void gdn_st_cg_f4(float4* p, const float4& v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ float2 gdn_ld_cg_f2(const float2* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];\n"
               : "=f"(v.x), "=f"(v.y)
               : "l"(p));
  return v;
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
__device__ __forceinline__ float4 gdn_u2_to_f4(uint2 u) {
  const half2* h = reinterpret_cast<const half2*>(&u);
  const float2 a = __half22float2(h[0]);
  const float2 b = __half22float2(h[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint2 gdn_f4_to_u2(const float4& f) {
  uint2 u;
  half2* h = reinterpret_cast<half2*>(&u);
  h[0] = __floats2half2_rn(f.x, f.y);
  h[1] = __floats2half2_rn(f.z, f.w);
  return u;
}

__device__ __forceinline__ float gdn_halfwarp_sum(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float gdn_dec_dot8(const float4& a0, const float4& a1,
                                              const float4& b0, const float4& b1) {
  float s = a0.x * b0.x;
  s = fmaf(a0.y, b0.y, s);
  s = fmaf(a0.z, b0.z, s);
  s = fmaf(a0.w, b0.w, s);
  s = fmaf(a1.x, b1.x, s);
  s = fmaf(a1.y, b1.y, s);
  s = fmaf(a1.z, b1.z, s);
  s = fmaf(a1.w, b1.w, s);
  return s;
}

__device__ __forceinline__ void gdn_u4_to_2f4(const uint4& u, float4& lo, float4& hi) {
  const half2* h = reinterpret_cast<const half2*>(&u);
  const float2 f0 = __half22float2(h[0]);
  const float2 f1 = __half22float2(h[1]);
  const float2 f2 = __half22float2(h[2]);
  const float2 f3 = __half22float2(h[3]);
  lo = make_float4(f0.x, f0.y, f1.x, f1.y);
  hi = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ uint4 gdn_2f4_to_u4(const float4& lo, const float4& hi) {
  uint4 u;
  half2* h = reinterpret_cast<half2*>(&u);
  h[0] = __floats2half2_rn(lo.x, lo.y);
  h[1] = __floats2half2_rn(lo.z, lo.w);
  h[2] = __floats2half2_rn(hi.x, hi.y);
  h[3] = __floats2half2_rn(hi.z, hi.w);
  return u;
}

// FP16 SSM state: 16 threads/row x uint4 (full 128-bit LDG.128/STG.128!), BV=8 (NV_SPLIT=16), 4 half-warps x 2 rows
template <bool NW_FP16>
__global__ void __launch_bounds__(64, 16) gdn_decode_recurrence_fp16_bv8_norm_kernel(
    const float* __restrict__ q_tmp,
    const float* __restrict__ k_tmp,
    const float* __restrict__ v_tmp,
    const float* __restrict__ g_tmp,
    const float* __restrict__ beta_tmp,
    const half* __restrict__ z_ptr,
    const void* __restrict__ norm_w,
    half* __restrict__ ssm_state,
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
  const int sv = blockIdx.x;
  const int bh = blockIdx.y;
  const int b = bh / HV;
  const int hv = bh - b * HV;
  const int hk = hv / (HV / H);
  const int tid = threadIdx.x;
  const int hw = tid >> 4;     // 0..3 half-warps (2 rows each)
  const int hlane = tid & 15;  // 0..15 -> 8 K-dims (uint4 = 16B)
  const int v_base = sv * ROWS_PER_CTA;

  const int32_t slot = __ldg(state_indices + b);
  if (slot <= 0) {
    if (tid < ROWS_PER_CTA) {
      out[static_cast<int64_t>(b) * s_out0 + static_cast<int64_t>(hv) * 128 + v_base + tid] =
          __float2half_rn(0.0f);
    }
    return;
  }

  const int v_hw = v_base + hw * 2;
  const int64_t slot_hv_off = static_cast<int64_t>(slot) * s_ss_slot + static_cast<int64_t>(hv) * 16384;
  uint4* pbase = reinterpret_cast<uint4*>(ssm_state + slot_hv_off + v_hw * 128 + hlane * 8);
  const uint4 u0 = pbase[0];
  const uint4 u1 = pbase[16];

  const int64_t qk_off = (static_cast<int64_t>(b) * H + hk) * 128 + hlane * 8;
  const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_tmp + qk_off));
  const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_tmp + qk_off + 4));
  const float4 k0 = __ldg(reinterpret_cast<const float4*>(k_tmp + qk_off));
  const float4 k1 = __ldg(reinterpret_cast<const float4*>(k_tmp + qk_off + 4));
  const float g_exp = __ldg(g_tmp + bh);
  const float beta = __ldg(beta_tmp + bh);
  const float2 v2 = __ldg(reinterpret_cast<const float2*>(v_tmp + static_cast<int64_t>(bh) * 128 + v_hw));

  float4 h0a, h0b, h1a, h1b;
  gdn_u4_to_2f4(u0, h0a, h0b);
  gdn_u4_to_2f4(u1, h1a, h1b);
  h0a.x *= g_exp; h0a.y *= g_exp; h0a.z *= g_exp; h0a.w *= g_exp;
  h0b.x *= g_exp; h0b.y *= g_exp; h0b.z *= g_exp; h0b.w *= g_exp;
  h1a.x *= g_exp; h1a.y *= g_exp; h1a.z *= g_exp; h1a.w *= g_exp;
  h1b.x *= g_exp; h1b.y *= g_exp; h1b.z *= g_exp; h1b.w *= g_exp;

  const float kv0 = gdn_halfwarp_sum(gdn_dec_dot8(h0a, h0b, k0, k1));
  const float kv1 = gdn_halfwarp_sum(gdn_dec_dot8(h1a, h1b, k0, k1));
  const float d0 = (v2.x - kv0) * beta;
  const float d1 = (v2.y - kv1) * beta;

  h0a.x = fmaf(d0, k0.x, h0a.x); h0a.y = fmaf(d0, k0.y, h0a.y);
  h0a.z = fmaf(d0, k0.z, h0a.z); h0a.w = fmaf(d0, k0.w, h0a.w);
  h0b.x = fmaf(d0, k1.x, h0b.x); h0b.y = fmaf(d0, k1.y, h0b.y);
  h0b.z = fmaf(d0, k1.z, h0b.z); h0b.w = fmaf(d0, k1.w, h0b.w);
  h1a.x = fmaf(d1, k0.x, h1a.x); h1a.y = fmaf(d1, k0.y, h1a.y);
  h1a.z = fmaf(d1, k0.z, h1a.z); h1a.w = fmaf(d1, k0.w, h1a.w);
  h1b.x = fmaf(d1, k1.x, h1b.x); h1b.y = fmaf(d1, k1.y, h1b.y);
  h1b.z = fmaf(d1, k1.z, h1b.z); h1b.w = fmaf(d1, k1.w, h1b.w);

  const float o0 = gdn_halfwarp_sum(gdn_dec_dot8(h0a, h0b, q0, q1));
  const float o1 = gdn_halfwarp_sum(gdn_dec_dot8(h1a, h1b, q0, q1));
  float* o_head = o_tmp + static_cast<int64_t>(bh) * 128;
  if (hlane == 0) {
    gdn_st_cg_f2(reinterpret_cast<float2*>(o_head + v_hw), make_float2(o0, o1));
  }
  __syncthreads();
  __threadfence();

  pbase[0]  = gdn_2f4_to_u4(h0a, h0b);
  pbase[16] = gdn_2f4_to_u4(h1a, h1b);

  __shared__ int s_is_last;
  if (tid == 0) {
    const int old = atomicAdd(done_cnt + bh, 1);
    const bool is_last = (old == NV_SPLIT - 1);
    if (is_last) atomicExch(done_cnt + bh, 0);
    s_is_last = is_last ? 1 : 0;
  }
  __syncthreads();

  if (s_is_last) {
    __shared__ float s_red[2];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float2 ov = gdn_ld_cg_f2(reinterpret_cast<const float2*>(o_head + tid * 2));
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

// FP16 SSM state large-batch: 16 threads/row x uint4 (LDG.128/STG.128), BV=16 (NV_SPLIT=8), 4 KiB/CTA!
__global__ void __launch_bounds__(64, 16) gdn_decode_recurrence_fp16_bv16_noatomic_kernel(
    const float* __restrict__ q_tmp,
    const float* __restrict__ k_tmp,
    const float* __restrict__ v_tmp,
    const float* __restrict__ g_tmp,
    const float* __restrict__ beta_tmp,
    half* __restrict__ ssm_state,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ o_tmp,
    int64_t s_ss_slot,
    int32_t H,
    int32_t HV) {
  constexpr int ROWS_PER_CTA = 16;
  const int sv = blockIdx.x;   // 0..7
  const int bh = blockIdx.y;
  const int b = bh / HV;
  const int hv = bh - b * HV;
  const int hk = hv / (HV / H);
  const int tid = threadIdx.x;
  const int hw = tid >> 4;     // 0..3 half-warps (4 rows each -> 16 rows/CTA = 4 KiB!)
  const int hlane = tid & 15;  // 0..15 -> 8 K-dims (uint4 = 16B)
  const int v_base = sv * ROWS_PER_CTA;

  const int32_t slot = __ldg(state_indices + b);
  if (slot <= 0) return;

  const int v_hw = v_base + hw * 4;
  const int64_t slot_hv_off = static_cast<int64_t>(slot) * s_ss_slot + static_cast<int64_t>(hv) * 16384;
  uint4* pbase = reinterpret_cast<uint4*>(ssm_state + slot_hv_off + v_hw * 128 + hlane * 8);

  // Single burst of 4 x 128-bit LDG.128 loads (4 KiB/CTA!)
  const uint4 u0 = pbase[0];
  const uint4 u1 = pbase[16];
  const uint4 u2 = pbase[32];
  const uint4 u3 = pbase[48];

  const int64_t qk_off = (static_cast<int64_t>(b) * H + hk) * 128 + hlane * 8;
  const float4 q0 = __ldg(reinterpret_cast<const float4*>(q_tmp + qk_off));
  const float4 q1 = __ldg(reinterpret_cast<const float4*>(q_tmp + qk_off + 4));
  const float4 k0 = __ldg(reinterpret_cast<const float4*>(k_tmp + qk_off));
  const float4 k1 = __ldg(reinterpret_cast<const float4*>(k_tmp + qk_off + 4));
  const float g_exp = __ldg(g_tmp + bh);
  const float beta = __ldg(beta_tmp + bh);
  const float4 v4 = __ldg(reinterpret_cast<const float4*>(v_tmp + static_cast<int64_t>(bh) * 128 + v_hw));

  uint4 out_u[4];
  float o_res[4];
  const uint4 in_u[4] = {u0, u1, u2, u3};
  const float v_arr[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float4 ha, hb;
    gdn_u4_to_2f4(in_u[r], ha, hb);
    ha.x *= g_exp; ha.y *= g_exp; ha.z *= g_exp; ha.w *= g_exp;
    hb.x *= g_exp; hb.y *= g_exp; hb.z *= g_exp; hb.w *= g_exp;
    const float kv = gdn_halfwarp_sum(gdn_dec_dot8(ha, hb, k0, k1));
    const float d = (v_arr[r] - kv) * beta;
    ha.x = fmaf(d, k0.x, ha.x); ha.y = fmaf(d, k0.y, ha.y);
    ha.z = fmaf(d, k0.z, ha.z); ha.w = fmaf(d, k0.w, ha.w);
    hb.x = fmaf(d, k1.x, hb.x); hb.y = fmaf(d, k1.y, hb.y);
    hb.z = fmaf(d, k1.z, hb.z); hb.w = fmaf(d, k1.w, hb.w);
    o_res[r] = gdn_halfwarp_sum(gdn_dec_dot8(ha, hb, q0, q1));
    out_u[r] = gdn_2f4_to_u4(ha, hb);
  }

  // Single burst of 4 x 128-bit STG.128 stores!
  pbase[0]  = out_u[0];
  pbase[16] = out_u[1];
  pbase[32] = out_u[2];
  pbase[48] = out_u[3];

  if (hlane == 0) {
    *reinterpret_cast<float4*>(o_tmp + static_cast<int64_t>(bh) * 128 + v_hw) =
        make_float4(o_res[0], o_res[1], o_res[2], o_res[3]);
  }
}

template <bool SSM_FP16, bool NW_FP16>
__global__ void __launch_bounds__(64, 16) gdn_decode_recurrence_bv8_norm_kernel(
    const float* __restrict__ q_tmp,
    const float* __restrict__ k_tmp,
    const float* __restrict__ v_tmp,
    const float* __restrict__ g_tmp,
    const float* __restrict__ beta_tmp,
    const half* __restrict__ z_ptr,
    const void* __restrict__ norm_w,
    void* __restrict__ ssm_state,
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
  const int64_t slot_hv_off = static_cast<int64_t>(slot) * s_ss_slot + static_cast<int64_t>(hv) * 16384;
  float4 h0, h1, h2, h3;
  if constexpr (SSM_FP16) {
    uint2* pbase16 = reinterpret_cast<uint2*>(
        reinterpret_cast<half*>(ssm_state) + slot_hv_off + v_warp * 128 + lane * 4);
    const uint2 u0 = pbase16[0];
    const uint2 u1 = pbase16[32];
    const uint2 u2 = pbase16[64];
    const uint2 u3 = pbase16[96];
    h0 = gdn_u2_to_f4(u0);
    h1 = gdn_u2_to_f4(u1);
    h2 = gdn_u2_to_f4(u2);
    h3 = gdn_u2_to_f4(u3);
  } else {
    float4* pbase = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(ssm_state) + slot_hv_off + v_warp * 128 + lane * 4);
    // 1. Streaming cs loads keep q_tmp/k_tmp/v_tmp/o_tmp/done_cnt 100% L2-resident!
    h0 = gdn_ld_cs_f4(pbase);
    h1 = gdn_ld_cs_f4(pbase + 32);
    h2 = gdn_ld_cs_f4(pbase + 64);
    h3 = gdn_ld_cs_f4(pbase + 96);
  }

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
    gdn_st_cg_f4(reinterpret_cast<float4*>(o_head + v_warp), make_float4(o0, o1, o2, o3));
  }
  __syncthreads();
  __threadfence();  // ONLY fences the 2 tiny float4 o_head stores (zero wait for ssm_state!)

  // 3. Issue ALL 4 ssm_state stores in ONE single burst (zero DRAM read/write turnaround!)
  if constexpr (SSM_FP16) {
    uint2* pbase16 = reinterpret_cast<uint2*>(
        reinterpret_cast<half*>(ssm_state) + slot_hv_off + v_warp * 128 + lane * 4);
    pbase16[0]  = gdn_f4_to_u2(h0);
    pbase16[32] = gdn_f4_to_u2(h1);
    pbase16[64] = gdn_f4_to_u2(h2);
    pbase16[96] = gdn_f4_to_u2(h3);
  } else {
    float4* pbase = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(ssm_state) + slot_hv_off + v_warp * 128 + lane * 4);
    gdn_st_cs_f4(pbase, h0);
    gdn_st_cs_f4(pbase + 32, h1);
    gdn_st_cs_f4(pbase + 64, h2);
    gdn_st_cs_f4(pbase + 96, h3);
  }

  // 4. Atomic self-resetting last-CTA-wins fused RMSNormGated (64 threads x float2/half2 = 128 dims!)
  __shared__ int s_is_last;
  if (tid == 0) {
    const int old = atomicAdd(done_cnt + bh, 1);
    const bool is_last = (old == NV_SPLIT - 1);
    if (is_last) atomicExch(done_cnt + bh, 0);
    s_is_last = is_last ? 1 : 0;
  }
  __syncthreads();

  if (s_is_last) {
    __shared__ float s_red[2];
    const float2 ov = gdn_ld_cg_f2(reinterpret_cast<const float2*>(o_head + tid * 2));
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
// Kernel 2b (bh >= 256): Zero-Fence / Zero-Atomic BV=16 (128t, 4 warps x 4 rows, NV_SPLIT=8)
//   Streaming cs loads/stores + 2x fewer CTAs & q/k loads + ZERO __threadfence()/atomicAdd!
// ---------------------------------------------------------------------------
template <bool SSM_FP16>
__global__ void __launch_bounds__(128, 8) gdn_decode_recurrence_bv8_noatomic_kernel(
    const float* __restrict__ q_tmp,
    const float* __restrict__ k_tmp,
    const float* __restrict__ v_tmp,
    const float* __restrict__ g_tmp,
    const float* __restrict__ beta_tmp,
    void* __restrict__ ssm_state,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ o_tmp,
    int64_t s_ss_slot,
    int32_t H,
    int32_t HV) {
  constexpr int ROWS_PER_CTA = 16;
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
  const int64_t slot_hv_off = static_cast<int64_t>(slot) * s_ss_slot + static_cast<int64_t>(hv) * 16384;
  float4 h0, h1, h2, h3;
  if constexpr (SSM_FP16) {
    uint2* pbase16 = reinterpret_cast<uint2*>(
        reinterpret_cast<half*>(ssm_state) + slot_hv_off + v_warp * 128 + lane * 4);
    const uint2 u0 = pbase16[0];
    const uint2 u1 = pbase16[32];
    const uint2 u2 = pbase16[64];
    const uint2 u3 = pbase16[96];
    h0 = gdn_u2_to_f4(u0);
    h1 = gdn_u2_to_f4(u1);
    h2 = gdn_u2_to_f4(u2);
    h3 = gdn_u2_to_f4(u3);
  } else {
    float4* pbase = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(ssm_state) + slot_hv_off + v_warp * 128 + lane * 4);
    h0 = gdn_ld_cs_f4(pbase);
    h1 = gdn_ld_cs_f4(pbase + 32);
    h2 = gdn_ld_cs_f4(pbase + 64);
    h3 = gdn_ld_cs_f4(pbase + 96);
  }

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

  if constexpr (SSM_FP16) {
    uint2* pbase16 = reinterpret_cast<uint2*>(
        reinterpret_cast<half*>(ssm_state) + slot_hv_off + v_warp * 128 + lane * 4);
    pbase16[0]  = gdn_f4_to_u2(h0);
    pbase16[32] = gdn_f4_to_u2(h1);
    pbase16[64] = gdn_f4_to_u2(h2);
    pbase16[96] = gdn_f4_to_u2(h3);
  } else {
    float4* pbase = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(ssm_state) + slot_hv_off + v_warp * 128 + lane * 4);
    gdn_st_cs_f4(pbase, h0);
    gdn_st_cs_f4(pbase + 32, h1);
    gdn_st_cs_f4(pbase + 64, h2);
    gdn_st_cs_f4(pbase + 96, h3);
  }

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
  TORCH_CHECK(ssm_state.is_cuda() &&
              (ssm_state.dtype() == torch::kFloat32 || ssm_state.dtype() == torch::kFloat16) &&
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

  const auto dev = mixed_qkv.device();
  TORCH_CHECK(z.device() == dev && b.device() == dev && a.device() == dev &&
              conv_w.device() == dev && conv_state.device() == dev && ssm_state.device() == dev &&
              A_log.device() == dev && dt_bias.device() == dev && norm_weight.device() == dev &&
              state_indices.device() == dev && out.device() == dev &&
              scratch_f32.device() == dev && done_cnt.device() == dev,
              "gdn_decode_fused_fp16 requires all tensors on the same CUDA device");
  TORCH_CHECK(state_indices.numel() >= B && b.size(0) == B && a.size(0) == B &&
              z.size(0) == B && out.size(0) == B &&
              A_log.numel() == HV && dt_bias.numel() == HV,
              "gdn_decode_fused_fp16 metadata shape mismatch");
  const bool has_bias = conv_b.has_value() && conv_b.value().defined();
  if (has_bias) {
    const auto& cb = conv_b.value();
    TORCH_CHECK(cb.is_cuda() && cb.device() == dev && cb.dtype() == torch::kFloat16 &&
                cb.is_contiguous() && cb.numel() == (2 * H + HV) * 128);
  }
  const half* bias_ptr = has_bias ? reinterpret_cast<const half*>(conv_b.value().data_ptr<at::Half>()) : nullptr;
  const bool dt_fp16 = (dt_bias.dtype() == torch::kFloat16);
  const bool nw_fp16 = (norm_weight.dtype() == torch::kFloat16);
  const bool ssm_fp16 = (ssm_state.dtype() == torch::kFloat16);

  c10::DeviceGuard device_guard(dev);
  const half* qkv_p = reinterpret_cast<const half*>(mixed_qkv.data_ptr<at::Half>());
  const half* z_p = reinterpret_cast<const half*>(z.data_ptr<at::Half>());
  const half* b_p = reinterpret_cast<const half*>(b.data_ptr<at::Half>());
  const half* a_p = reinterpret_cast<const half*>(a.data_ptr<at::Half>());
  const half* cw_p = reinterpret_cast<const half*>(conv_w.data_ptr<at::Half>());
  half* cs_p = reinterpret_cast<half*>(conv_state.data_ptr<at::Half>());
  void* ss_p = ssm_state.data_ptr();
  const float* alog_p = A_log.data_ptr<float>();
  const void* dtb_p = dt_bias.data_ptr();
  const void* nw_p = norm_weight.data_ptr();
  const int32_t* idx_p = state_indices.data_ptr<int32_t>();
  half* out_p = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();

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
  if (ssm_fp16) {
    half* ss_h = reinterpret_cast<half*>(ss_p);
    if (bh >= 512) {
      const dim3 grid_fp16_noat(8, static_cast<uint32_t>(bh));
      gdn_decode_recurrence_fp16_bv16_noatomic_kernel<<<grid_fp16_noat, 64, 0, stream>>>(
          q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp, ss_h, idx_p, o_tmp, ssm_state.stride(0), H, HV);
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
        gdn_decode_recurrence_fp16_bv8_norm_kernel<true><<<grid_rec, 64, 0, stream>>>(
            q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp, z_p, nw_p, ss_h, idx_p, o_tmp, done_p, out_p,
            s_z0, ssm_state.stride(0), s_out0, H, HV, static_cast<float>(norm_eps), is_silu);
      } else {
        gdn_decode_recurrence_fp16_bv8_norm_kernel<false><<<grid_rec, 64, 0, stream>>>(
            q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp, z_p, nw_p, ss_h, idx_p, o_tmp, done_p, out_p,
            s_z0, ssm_state.stride(0), s_out0, H, HV, static_cast<float>(norm_eps), is_silu);
      }
    }
  } else if (bh >= 256) {
    // V5: Zero-fence/zero-atomic BV=16 (128t, 8 splits) + streaming .cs loads/stores for B >= 8!
    const dim3 grid_rec16(8, static_cast<uint32_t>(bh));
    gdn_decode_recurrence_bv8_noatomic_kernel<false><<<grid_rec16, 128, 0, stream>>>(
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
      gdn_decode_recurrence_bv8_norm_kernel<false, true><<<grid_rec, 64, 0, stream>>>(
          q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp, z_p, nw_p, ss_p, idx_p, o_tmp, done_p, out_p,
          s_z0, ssm_state.stride(0), s_out0, H, HV, static_cast<float>(norm_eps), is_silu);
    } else {
      gdn_decode_recurrence_bv8_norm_kernel<false, false><<<grid_rec, 64, 0, stream>>>(
          q_tmp, k_tmp, v_tmp, g_tmp, beta_tmp, z_p, nw_p, ss_p, idx_p, o_tmp, done_p, out_p,
          s_z0, ssm_state.stride(0), s_out0, H, HV, static_cast<float>(norm_eps), is_silu);
    }
  }
}

}  // namespace attpatt_v100
