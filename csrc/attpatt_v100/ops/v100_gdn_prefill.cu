// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Volta Native HMMA.884 (mma.sync.aligned.m8n8k4) Fused GDN Prefill V5
// (K=128, V=128, BT=64, FP16 I/O, strict FP32 state/accum):
//   1. fused_conv1d_post_conv_prefill_fp16 (NEW!): single-pass zero-SMEM 16-threads/head uint4
//      kernel fusing causal_conv1d_fn (W=4, SiLU, race-free conv_state read/update) +
//      fused_post_conv_prep (split Q/K/V + strict IEEE L2-norm Q/K + softplus/sigmoid gating).
//      Eliminates full mixed_qkv conv_out HBM round-trip (~270 MB/layer).
//   2. gdn_kkt_wu_qk_kernel V5 (256 threads = 8 warps, 40 KiB SMEM -> 2 CTAs/SM = 16 warps/SM):
//      native mma.m8n8k4 + zero-bank-conflict XOR swizzle, direct register->HBM Aqk/w/u writes
//      (zero sm1.A staging, single-pass 128-col w/u), overflow-safe s_fast_exp guard.
//   3. gdn_fused_h_o_kernel V5 (256 threads = 8 warps, BV=64, 40 KiB SMEM -> 2 CTAs/SM):
//      native mma.m8n8k4.{row.col,row.row,col.row} + XOR swizzle, ZERO sm1.C staging via
//      store_acc_swz_h2 & direct register->HBM out/h0/ht, accepts pre-allocated scratch_f16.
// Strict IEEE math (expf, 1.0f/sqrtf, FP32 accum, RTNE downcasts), 0 register spills.
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <atomic>
#include <stdint.h>

namespace attpatt_v100 {

__device__ __forceinline__ int gdn_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
}

__device__ __forceinline__ void gdn_mma_rc(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_mma_rr(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_mma_cr(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Store a 16x16 m8n8k4 accumulator directly as swizzled half2 into uint4 SMEM rows (ZERO float staging!)
__device__ __forceinline__ void gdn_store_acc_swz_h2(
    uint4* row0, uint4* row2, int u4_base, int cc_in16, int swz0, int swz2, const float (&a)[8]) {
  const int u4_c = u4_base + (cc_in16 >> 3);
  const int h2_lo = (cc_in16 & 7) >> 1;
  const int h2_hi = h2_lo + 2;
  half2* r0p = reinterpret_cast<half2*>(&row0[u4_c ^ swz0]);
  half2* r2p = reinterpret_cast<half2*>(&row2[u4_c ^ swz2]);
  r0p[h2_lo] = __floats2half2_rn(a[0], a[1]);
  r0p[h2_hi] = __floats2half2_rn(a[4], a[5]);
  r2p[h2_lo] = __floats2half2_rn(a[2], a[3]);
  r2p[h2_hi] = __floats2half2_rn(a[6], a[7]);
}

// ---------------------------------------------------------------------------
// Kernel 1 (V5): 256-thread MMA884 Fused Q@K^T + K@K^T + 64x64 Block-Tri Inv + w, u
// Grid: dim3(B * H, NT), Block: 256 threads (8 warps, 40 KiB SMEM -> 2 CTAs/SM = 16 warps/SM)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) gdn_kkt_wu_qk_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ g,
    half* __restrict__ w_out,
    half* __restrict__ u_out,
    half* __restrict__ Aqk_out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    int32_t T_total,
    int32_t H,
    int32_t Hg) {
  constexpr int BT = 64;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w_t = warp >> 1;  // 0..3 (16 T-rows each)
  const int w_c = warp & 1;   // 0..1 (32/64 C-cols each)

  const int i_bh = blockIdx.x;
  const int i_t_global = blockIdx.y;
  const int i_b = i_bh / H;
  const int i_h = i_bh - i_b * H;
  const int i_hg = i_h / (H / Hg);

  int bos, seq_T, local_t;
  if (cu_seqlens != nullptr) {
    const int i_n = __ldg(chunk_indices + i_t_global * 2);
    local_t = __ldg(chunk_indices + i_t_global * 2 + 1);
    bos = __ldg(cu_seqlens + i_n);
    seq_T = __ldg(cu_seqlens + i_n + 1) - bos;
  } else {
    local_t = i_t_global;
    bos = i_b * T_total;
    seq_T = T_total;
  }
  const int t0 = local_t * BT;
  const int valid_t = min(BT, seq_T - t0);
  if (valid_t <= 0) return;

  __shared__ __align__(16) uint4 sK[BT][16];    // 16 KiB
  __shared__ __align__(16) uint4 sAi[BT][8];    //  8 KiB
  __shared__ __align__(16) union {
    uint4 Q[BT][16];                            // 16 KiB
    float A[BT][64];                            // 16 KiB
  } sm1;                                        // Total = 40 KiB -> 2 CTAs/SM!
  __shared__ float s_g[BT];
  __shared__ float s_beta[BT];
  __shared__ float s_eg[BT];
  __shared__ float s_emg[BT];
  __shared__ float s_bg[BT];
  __shared__ int s_fast_exp;

  const int64_t tok_base = static_cast<int64_t>(bos + t0);
  const int64_t h_s16 = static_cast<int64_t>(H) << 4;
  const int64_t hg_s16 = static_cast<int64_t>(Hg) << 4;
  const int r16 = tid >> 4;
  const int c16 = tid & 15;

  // 1. Load K -> sK, Q -> sm1.Q, AND warp 0 computes g/beta/eg/emg/bg + overflow-safe fast_exp flag!
  const uint4* k_base = reinterpret_cast<const uint4*>(k) + (tok_base * Hg + i_hg) * 16;
  const uint4* q_base = reinterpret_cast<const uint4*>(q) + (tok_base * Hg + i_hg) * 16;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int r = r16 + t * 16;
    const int cs = c16 ^ gdn_swz_row(r);
    if (r < valid_t) {
      sK[r][cs] = __ldg(k_base + static_cast<int64_t>(r) * hg_s16 + c16);
      sm1.Q[r][cs] = __ldg(q_base + static_cast<int64_t>(r) * hg_s16 + c16);
    } else {
      sK[r][cs] = make_uint4(0, 0, 0, 0);
      sm1.Q[r][cs] = make_uint4(0, 0, 0, 0);
    }
  }
  if (warp == 0) {
    const int64_t off0 = (tok_base + lane) * H + i_h;
    const int64_t off1 = (tok_base + lane + 32) * H + i_h;
    const float g0 = (lane < valid_t) ? __ldg(g + off0) : 0.0f;
    const float b0 = (lane < valid_t) ? __ldg(beta + off0) : 0.0f;
    const float g1 = (lane + 32 < valid_t) ? __ldg(g + off1) : 0.0f;
    const float b1 = (lane + 32 < valid_t) ? __ldg(beta + off1) : 0.0f;
    s_g[lane] = g0;
    s_beta[lane] = b0;
    s_bg[lane] = b0 * expf(g0);
    s_g[lane + 32] = g1;
    s_beta[lane + 32] = b1;
    s_bg[lane + 32] = b1 * expf(g1);

    const float g_ref = __shfl_sync(0xffffffffu, g0, 0);
    float gmn = fminf((lane < valid_t) ? g0 : g_ref, (lane + 32 < valid_t) ? g1 : g_ref);
    float gmx = fmaxf((lane < valid_t) ? g0 : g_ref, (lane + 32 < valid_t) ? g1 : g_ref);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      gmn = fminf(gmn, __shfl_xor_sync(0xffffffffu, gmn, o));
      gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
    }
    const float span = gmx - gmn;
    const float mid = 0.5f * (gmx + gmn);
    if (lane == 0) s_fast_exp = (span <= 140.0f) ? 1 : 0;
    if (span <= 140.0f) {
      s_eg[lane] = expf(g0 - mid);
      s_emg[lane] = expf(mid - g0);
      s_eg[lane + 32] = expf(g1 - mid);
      s_emg[lane + 32] = expf(mid - g1);
    }
  }
  __syncthreads();

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = gdn_swz_row(a_r);
  const int swz_b = gdn_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const bool fast_exp = (s_fast_exp != 0);

  // 2. Causal Q @ K^T -> direct register-to-HBM write to Aqk_out (ZERO sm1.A staging!)
  {
    float qk[2][8];
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) qk[p][e] = 0.0f;

#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 qa = sm1.Q[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 kb0 = sK[w_c * 32 + b_r][ks ^ swz_b];
      const uint4 kb1 = sK[w_c * 32 + 16 + b_r][ks ^ swz_b];
      gdn_mma_rc(qk[0], qa.x, qa.y, kb0.x, kb0.y);
      gdn_mma_rc(qk[1], qa.x, qa.y, kb1.x, kb1.y);
      gdn_mma_rc(qk[0], qa.z, qa.w, kb0.z, kb0.w);
      gdn_mma_rc(qk[1], qa.z, qa.w, kb1.z, kb1.w);
    }

    const int rr0 = w_t * 16 + r_d;
    const int rr1 = rr0 + 2;
    const float g_r0 = s_g[rr0];
    const float g_r1 = s_g[rr1];
    const float eg0 = s_eg[rr0];
    const float eg1 = s_eg[rr1];
    auto mask_e = [&](int r, int c, float val, float gr, float egr) -> float {
      return (c <= r) ? (val * (fast_exp ? (egr * s_emg[c]) : expf(gr - s_g[c]))) : 0.0f;
    };
    if (rr0 < valid_t) {
      half* aqk_r0 = Aqk_out + ((tok_base + rr0) * H + i_h) * 64 + w_c * 32;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int cc = p * 16 + c_d;
        const int gc = w_c * 32 + cc;
        *reinterpret_cast<half2*>(aqk_r0 + cc) =
            __floats2half2_rn(mask_e(rr0, gc, qk[p][0], g_r0, eg0),
                              mask_e(rr0, gc + 1, qk[p][1], g_r0, eg0));
        *reinterpret_cast<half2*>(aqk_r0 + cc + 4) =
            __floats2half2_rn(mask_e(rr0, gc + 4, qk[p][4], g_r0, eg0),
                              mask_e(rr0, gc + 5, qk[p][5], g_r0, eg0));
      }
    }
    if (rr1 < valid_t) {
      half* aqk_r1 = Aqk_out + ((tok_base + rr1) * H + i_h) * 64 + w_c * 32;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int cc = p * 16 + c_d;
        const int gc = w_c * 32 + cc;
        *reinterpret_cast<half2*>(aqk_r1 + cc) =
            __floats2half2_rn(mask_e(rr1, gc, qk[p][2], g_r1, eg1),
                              mask_e(rr1, gc + 1, qk[p][3], g_r1, eg1));
        *reinterpret_cast<half2*>(aqk_r1 + cc + 4) =
            __floats2half2_rn(mask_e(rr1, gc + 4, qk[p][6], g_r1, eg1),
                              mask_e(rr1, gc + 5, qk[p][7], g_r1, eg1));
      }
    }
  }
  __syncthreads();

  // 3. K @ K^T [64, 64] -> sm1.A -> causal scale + 4-warp exact FP32 16x16 diag inv + block-tri merge
  {
    float kk[2][8];
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) kk[p][e] = 0.0f;

#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 ka = sK[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 kb0 = sK[w_c * 32 + b_r][ks ^ swz_b];
      const uint4 kb1 = sK[w_c * 32 + 16 + b_r][ks ^ swz_b];
      gdn_mma_rc(kk[0], ka.x, ka.y, kb0.x, kb0.y);
      gdn_mma_rc(kk[1], ka.x, ka.y, kb1.x, kb1.y);
      gdn_mma_rc(kk[0], ka.z, ka.w, kb0.z, kb0.w);
      gdn_mma_rc(kk[1], ka.z, ka.w, kb1.z, kb1.w);
    }

    const int rr0 = w_t * 16 + r_d;
    const int rr1 = rr0 + 2;
    const float br0 = s_beta[rr0];
    const float br1 = s_beta[rr1];
    const float gr0 = s_g[rr0];
    const float gr1 = s_g[rr1];
    const float b_eg0 = br0 * s_eg[rr0];
    const float b_eg1 = br1 * s_eg[rr1];
    auto sc = [&](int r, int c, float val, float br, float gr, float b_eg) -> float {
      if (r > c && r < valid_t && c < valid_t) {
        return val * (fast_exp ? (b_eg * s_emg[c]) : (br * expf(gr - s_g[c])));
      }
      return (r == c) ? 1.0f : 0.0f;
    };
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int gc = w_c * 32 + p * 16 + c_d;
      sm1.A[rr0][gc]     = sc(rr0, gc,     kk[p][0], br0, gr0, b_eg0);
      sm1.A[rr0][gc + 1] = sc(rr0, gc + 1, kk[p][1], br0, gr0, b_eg0);
      sm1.A[rr1][gc]     = sc(rr1, gc,     kk[p][2], br1, gr1, b_eg1);
      sm1.A[rr1][gc + 1] = sc(rr1, gc + 1, kk[p][3], br1, gr1, b_eg1);
      sm1.A[rr0][gc + 4] = sc(rr0, gc + 4, kk[p][4], br0, gr0, b_eg0);
      sm1.A[rr0][gc + 5] = sc(rr0, gc + 5, kk[p][5], br0, gr0, b_eg0);
      sm1.A[rr1][gc + 4] = sc(rr1, gc + 4, kk[p][6], br1, gr1, b_eg1);
      sm1.A[rr1][gc + 5] = sc(rr1, gc + 5, kk[p][7], br1, gr1, b_eg1);
    }
  }
  __syncthreads();

  if (warp < 4) {
    const int base = warp * 16;
    const int c = lane & 15;
    const bool act = (lane < 16);
    for (int r = 1; r < 16; ++r) {
      float val = 0.0f;
      if (act && c < r) {
        float s = sm1.A[base + r][base + c];
        for (int m = c + 1; m < r; ++m) {
          s = fmaf(sm1.A[base + r][base + m], sm1.A[base + m][base + c], s);
        }
        val = -s;
      }
      __syncwarp();
      if (act && c < r) sm1.A[base + r][base + c] = val;
      __syncwarp();
    }
  }
  __syncthreads();

  for (int idx = tid; idx < 512; idx += 256) {
    const int r = idx >> 3;
    const int vc = idx & 7;
    const float* src = &sm1.A[r][vc * 8];
    uint4 pk;
    half2* h2 = reinterpret_cast<half2*>(&pk);
#pragma unroll
    for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
    sAi[r][vc ^ gdn_swz_row(r)] = pk;
  }
  __syncthreads();

  // Step 3b (2 warps) + Step 3c (4 warps) via mma_rr (direct half2 write into sAi -> ZERO sm1.A roundtrip!)
  if (warp < 2) {
    const int bc = warp * 32;
    const int br = bc + 16;
    const int sc_u4 = 4 + warp * 2;
    float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint4 av = sAi[br + a_r][(bc / 8 + ks) ^ swz_a];
      const int vr0 = bc + ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const uint2 b0 = reinterpret_cast<const uint2*>(&sAi[vr0][0])[((bc / 8 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
      const uint2 b1 = reinterpret_cast<const uint2*>(&sAi[vr1][0])[((bc / 8 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
      gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
      gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fc[e] = -fc[e];
    gdn_store_acc_swz_h2(sAi[r_d], sAi[r_d + 2], sc_u4, c_d, gdn_swz_row(r_d), gdn_swz_row(r_d + 2), fc);
  }
  __syncthreads();

  if (warp < 2) {
    const int bc = warp * 32;
    const int br = bc + 16;
    const int sc_u4 = 4 + warp * 2;
    float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint4 av = sAi[br + a_r][(br / 8 + ks) ^ swz_a];
      const int vr0 = ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const uint2 b0 = reinterpret_cast<const uint2*>(&sAi[vr0][0])[((sc_u4 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
      const uint2 b1 = reinterpret_cast<const uint2*>(&sAi[vr1][0])[((sc_u4 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
      gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
      gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
    }
    gdn_store_acc_swz_h2(sAi[br + r_d], sAi[br + r_d + 2], bc / 8, c_d, gdn_swz_row(br + r_d), gdn_swz_row(br + r_d + 2), fc);
  }
  __syncthreads();

  if (warp < 4) {
    const int wm = warp >> 1;
    const int wn = warp & 1;
    float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint4 av = sAi[32 + wm * 16 + a_r][ks ^ swz_a];
      const int vr0 = ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const uint2 b0 = reinterpret_cast<const uint2*>(&sAi[vr0][0])[((wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
      const uint2 b1 = reinterpret_cast<const uint2*>(&sAi[vr1][0])[((wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
      gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
      gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fc[e] = -fc[e];
    const int rr = wm * 16 + r_d;
    gdn_store_acc_swz_h2(sAi[rr], sAi[rr + 2], 4 + wn * 2, c_d, gdn_swz_row(rr), gdn_swz_row(rr + 2), fc);
  }
  __syncthreads();

  if (warp < 4) {
    const int wm = warp >> 1;
    const int wn = warp & 1;
    float fc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint4 av = sAi[32 + wm * 16 + a_r][(4 + ks) ^ swz_a];
      const int vr0 = ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const uint2 b0 = reinterpret_cast<const uint2*>(&sAi[vr0][0])[((4 + wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr0)) * 2 + vc_half_off];
      const uint2 b1 = reinterpret_cast<const uint2*>(&sAi[vr1][0])[((4 + wn * 2 + vc_u4_bit) ^ gdn_swz_row(vr1)) * 2 + vc_half_off];
      gdn_mma_rr(fc, av.x, av.y, b0.x, b0.y);
      gdn_mma_rr(fc, av.z, av.w, b1.x, b1.y);
    }
    const int rr = 32 + wm * 16 + r_d;
    gdn_store_acc_swz_h2(sAi[rr], sAi[rr + 2], wn * 2, c_d, gdn_swz_row(rr), gdn_swz_row(rr + 2), fc);
  }
  __syncthreads();

  // Zero upper-right scratch sAi[0..31][32..63] AND scale sK by s_bg AND load V*beta into sm1.Q ALL IN PARALLEL!
  if (tid < 128) {
    const int r = tid >> 2;
    const int vc = 4 + (tid & 3);
    sAi[r][vc ^ gdn_swz_row(r)] = make_uint4(0, 0, 0, 0);
  }
  if (valid_t < BT) {
    for (int idx = tid; idx < 512; idx += 256) {
      const int r = idx >> 3;
      const int vc = idx & 7;
      if (r >= valid_t) sAi[r][vc ^ gdn_swz_row(r)] = make_uint4(0, 0, 0, 0);
    }
  }
  const uint4* v_base = reinterpret_cast<const uint4*>(v) + (tok_base * H + i_h) * 16;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int r = r16 + t * 16;
    const int cs = c16 ^ gdn_swz_row(r);
    if (r < valid_t) {
      uint4 rk = sK[r][cs];
      const float sk = s_bg[r];
      half2* kh = reinterpret_cast<half2*>(&rk);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __half22float2(kh[e]);
        kh[e] = __floats2half2_rn(f.x * sk, f.y * sk);
      }
      sK[r][cs] = rk;

      uint4 rv = __ldg(v_base + static_cast<int64_t>(r) * h_s16 + c16);
      const float sv = s_beta[r];
      half2* vh = reinterpret_cast<half2*>(&rv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __half22float2(vh[e]);
        vh[e] = __floats2half2_rn(f.x * sv, f.y * sv);
      }
      sm1.Q[r][cs] = rv;
    } else {
      sK[r][cs] = make_uint4(0, 0, 0, 0);
      sm1.Q[r][cs] = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  // 4. Single-pass w = sAi @ sK AND u = sAi @ sm1.Q -> direct register-to-HBM write!
  const int rr0 = w_t * 16 + r_d;
  const int rr1 = rr0 + 2;
  for (int pass = 0; pass < 2; ++pass) {
    uint4 (*sB)[16] = (pass == 0) ? sK : sm1.Q;
    float acc[4][8];
#pragma unroll
    for (int p = 0; p < 4; ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[p][e] = 0.0f;

#pragma unroll 4
    for (int ks = 0; ks < 8; ++ks) {
      const uint4 av = sAi[w_t * 16 + a_r][ks ^ swz_a];
      const int vr0 = ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const int sw0 = gdn_swz_row(vr0);
      const int sw1 = gdn_swz_row(vr1);
      const uint2* b0_row = reinterpret_cast<const uint2*>(&sB[vr0][0]);
      const uint2* b1_row = reinterpret_cast<const uint2*>(&sB[vr1][0]);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int dc = w_c * 8 + p * 2 + vc_u4_bit;
        const uint2 b0 = b0_row[(dc ^ sw0) * 2 + vc_half_off];
        const uint2 b1 = b1_row[(dc ^ sw1) * 2 + vc_half_off];
        gdn_mma_rr(acc[p], av.x, av.y, b0.x, b0.y);
        gdn_mma_rr(acc[p], av.z, av.w, b1.x, b1.y);
      }
    }

    half* dst = (pass == 0) ? w_out : u_out;
    if (rr0 < valid_t) {
      half* r0_ptr = dst + ((tok_base + rr0) * H + i_h) * 128 + w_c * 64;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int cc = p * 16 + c_d;
        *reinterpret_cast<half2*>(r0_ptr + cc)     = __floats2half2_rn(acc[p][0], acc[p][1]);
        *reinterpret_cast<half2*>(r0_ptr + cc + 4) = __floats2half2_rn(acc[p][4], acc[p][5]);
      }
    }
    if (rr1 < valid_t) {
      half* r1_ptr = dst + ((tok_base + rr1) * H + i_h) * 128 + w_c * 64;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int cc = p * 16 + c_d;
        *reinterpret_cast<half2*>(r1_ptr + cc)     = __floats2half2_rn(acc[p][2], acc[p][3]);
        *reinterpret_cast<half2*>(r1_ptr + cc + 4) = __floats2half2_rn(acc[p][6], acc[p][7]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2 (V5): MMA884 Fused chunk_h + chunk_o (BV=64, 256t, 40 KiB SMEM -> 2 CTAs/SM!)
// ZERO sm1.C roundtrips — direct register->swizzled SMEM for H & v_new, direct HBM for h0/ht/out!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) gdn_fused_h_o_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ w,
    const half* __restrict__ u,
    const half* __restrict__ Aqk,
    const float* __restrict__ g,
    const float* __restrict__ h0,
    half* __restrict__ out,
    float* __restrict__ ht,
    const int32_t* __restrict__ cu_seqlens,
    float scale,
    int32_t T_total,
    int32_t H,
    int32_t Hg) {
  constexpr int BT = 64;
  constexpr int BV = 64;
  constexpr int KDIM = 128;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int w_v = warp >> 2;  // 0..1 (32 V-rows each)
  const int w_k = warp & 3;   // 0..3 (32 K-cols each)
  const int w_t = warp >> 1;  // 0..3 (16 T-rows each)
  const int w_c = warp & 1;   // 0..1 (32 V-cols each)

  const int i_v = blockIdx.x;
  const int v0 = i_v * BV;
  const int i_nh = blockIdx.y;
  const int i_n = i_nh / H;
  const int i_h = i_nh - i_n * H;
  const int i_hg = i_h / (H / Hg);

  int bos, seq_T, NT_seq;
  if (cu_seqlens != nullptr) {
    bos = __ldg(cu_seqlens + i_n);
    seq_T = __ldg(cu_seqlens + i_n + 1) - bos;
    NT_seq = (seq_T + BT - 1) / BT;
  } else {
    bos = i_n * T_total;
    seq_T = T_total;
    NT_seq = (seq_T + BT - 1) / BT;
  }

  __shared__ __align__(16) union {
    uint4 H[BV][16];          // 16 KiB
    uint4 A[BT][8];           //  8 KiB
  } sm0;
  __shared__ __align__(16) uint4 sV[BT][8];    //  8 KiB
  __shared__ __align__(16) uint4 sX[BT][16];   // 16 KiB -> Total = 40 KiB, ZERO sm1.C!
  __shared__ float s_eg[BT];
  __shared__ float s_edec[BT];

  const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
  const int swz_a = gdn_swz_row(a_r);
  const int swz_b = gdn_swz_row(b_r);
  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);
  const int vk_off = lane & 3;
  const int vc_u4_bit = (lane & 8) >> 3;
  const int vc_half_off = (lane & 16) >> 4;
  const int am_u4_bit = (lane & 4) >> 2;
  const int r16 = tid >> 4;
  const int c16 = tid & 15;

  // Register-resident FP32 state h_acc[2][2][8]: warp owns V=(w_v*32 + i*16), K=(w_k*32 + j*16)
  float h_acc[2][2][8];
  if (h0 != nullptr) {
    const float* h0_base = h0 + (static_cast<int64_t>(i_nh) * 128 + v0) * KDIM;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float* r0p = h0_base + static_cast<int64_t>((w_v * 2 + i) * 16 + r_d) * KDIM;
      const float* r1p = h0_base + static_cast<int64_t>((w_v * 2 + i) * 16 + r_d + 2) * KDIM;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int cc = (w_k * 2 + j) * 16 + c_d;
        const float2 v00 = __ldg(reinterpret_cast<const float2*>(r0p + cc));
        const float2 v04 = __ldg(reinterpret_cast<const float2*>(r0p + cc + 4));
        const float2 v10 = __ldg(reinterpret_cast<const float2*>(r1p + cc));
        const float2 v14 = __ldg(reinterpret_cast<const float2*>(r1p + cc + 4));
        h_acc[i][j][0] = v00.x; h_acc[i][j][1] = v00.y;
        h_acc[i][j][2] = v10.x; h_acc[i][j][3] = v10.y;
        h_acc[i][j][4] = v04.x; h_acc[i][j][5] = v04.y;
        h_acc[i][j][6] = v14.x; h_acc[i][j][7] = v14.y;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) h_acc[i][j][e] = 0.0f;
  }

  const int64_t h_s16 = static_cast<int64_t>(H) << 4;
  const int64_t hg_s16 = static_cast<int64_t>(Hg) << 4;
  const int64_t h_s8 = static_cast<int64_t>(H) << 3;
  const int rr0 = w_t * 16 + r_d;
  const int rr1 = rr0 + 2;
  const int sw_rr0 = gdn_swz_row(rr0);
  const int sw_rr1 = gdn_swz_row(rr1);

  for (int i_t = 0; i_t < NT_seq; ++i_t) {
    const int t0 = i_t * BT;
    const int valid_t = min(BT, seq_T - t0);
    const int last_idx = t0 + valid_t - 1;
    const int64_t tok_base = static_cast<int64_t>(bos + t0);

    // 1. Direct register h_acc -> swizzled sm0.H AND load w -> sX AND load g ALL IN PARALLEL (1 sync!)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int rr = (w_v * 2 + i) * 16 + r_d;
      const int sw0 = gdn_swz_row(rr);
      const int sw2 = gdn_swz_row(rr + 2);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        gdn_store_acc_swz_h2(sm0.H[rr], sm0.H[rr + 2], w_k * 4 + j * 2, c_d, sw0, sw2, h_acc[i][j]);
      }
    }
    const uint4* w_base = reinterpret_cast<const uint4*>(w) + (tok_base * H + i_h) * 16;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      sX[r][c16 ^ gdn_swz_row(r)] = (r < valid_t)
                                        ? __ldg(w_base + static_cast<int64_t>(r) * h_s16 + c16)
                                        : make_uint4(0, 0, 0, 0);
    }
    const float g_last = __ldg(g + static_cast<int64_t>(bos + last_idx) * H + i_h);
    if (tid < BT) {
      const float gv = (tid < valid_t) ? __ldg(g + (tok_base + tid) * H + i_h) : 0.0f;
      s_eg[tid] = (tid < valid_t) ? expf(gv) : 0.0f;
      s_edec[tid] = (tid < valid_t) ? expf(g_last - gv) : 0.0f;
    }
    __syncthreads();

    // 2. vp = w @ H^T, then directly subtract from u and store into sV (ZERO sm1.C!)
    float oa[2][8];
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) oa[p][e] = 0.0f;

#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 wa = sX[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 hb0 = sm0.H[w_c * 32 + b_r][ks ^ swz_b];
      const uint4 hb1 = sm0.H[w_c * 32 + 16 + b_r][ks ^ swz_b];
      gdn_mma_rc(oa[0], wa.x, wa.y, hb0.x, hb0.y);
      gdn_mma_rc(oa[1], wa.x, wa.y, hb1.x, hb1.y);
      gdn_mma_rc(oa[0], wa.z, wa.w, hb0.z, hb0.w);
      gdn_mma_rc(oa[1], wa.z, wa.w, hb1.z, hb1.w);
    }

    const bool v_r0 = (rr0 < valid_t);
    const bool v_r1 = (rr1 < valid_t);
    const half* u_r0 = u + ((tok_base + rr0) * H + i_h) * 128 + v0 + w_c * 32;
    const half* u_r1 = u + ((tok_base + rr1) * H + i_h) * 128 + v0 + w_c * 32;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int cc = p * 16 + c_d;
      float vn[8];
      if (v_r0) {
        const float2 u00 = __half22float2(__ldg(reinterpret_cast<const half2*>(u_r0 + cc)));
        const float2 u04 = __half22float2(__ldg(reinterpret_cast<const half2*>(u_r0 + cc + 4)));
        vn[0] = u00.x - oa[p][0]; vn[1] = u00.y - oa[p][1];
        vn[4] = u04.x - oa[p][4]; vn[5] = u04.y - oa[p][5];
      } else {
        vn[0] = 0.0f; vn[1] = 0.0f; vn[4] = 0.0f; vn[5] = 0.0f;
      }
      if (v_r1) {
        const float2 u10 = __half22float2(__ldg(reinterpret_cast<const half2*>(u_r1 + cc)));
        const float2 u14 = __half22float2(__ldg(reinterpret_cast<const half2*>(u_r1 + cc + 4)));
        vn[2] = u10.x - oa[p][2]; vn[3] = u10.y - oa[p][3];
        vn[6] = u14.x - oa[p][6]; vn[7] = u14.y - oa[p][7];
      } else {
        vn[2] = 0.0f; vn[3] = 0.0f; vn[6] = 0.0f; vn[7] = 0.0f;
      }
      gdn_store_acc_swz_h2(sV[rr0], sV[rr1], w_c * 4 + p * 2, c_d, sw_rr0, sw_rr1, vn);
    }

    const uint4* q_base = reinterpret_cast<const uint4*>(q) + (tok_base * Hg + i_hg) * 16;
    uint4 rq[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      rq[t] = (r < valid_t) ? __ldg(q_base + static_cast<int64_t>(r) * hg_s16 + c16)
                            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      sX[r][c16 ^ gdn_swz_row(r)] = rq[t];
    }
    __syncthreads();

    // 3. o_inter = q @ H^T * exp(g), prefetch Aqk into registers while computing!
    const uint4* aqk_base = reinterpret_cast<const uint4*>(Aqk) + (tok_base * H + i_h) * 8;
    const int r0a = tid >> 3;
    const int ca = tid & 7;
    const uint4 raqk0 = (r0a < valid_t) ? __ldg(aqk_base + static_cast<int64_t>(r0a) * h_s8 + ca)
                                        : make_uint4(0, 0, 0, 0);
    const uint4 raqk1 = (r0a + 32 < valid_t)
                            ? __ldg(aqk_base + static_cast<int64_t>(r0a + 32) * h_s8 + ca)
                            : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) oa[p][e] = 0.0f;

#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const uint4 qa = sX[w_t * 16 + a_r][ks ^ swz_a];
      const uint4 hb0 = sm0.H[w_c * 32 + b_r][ks ^ swz_b];
      const uint4 hb1 = sm0.H[w_c * 32 + 16 + b_r][ks ^ swz_b];
      gdn_mma_rc(oa[0], qa.x, qa.y, hb0.x, hb0.y);
      gdn_mma_rc(oa[1], qa.x, qa.y, hb1.x, hb1.y);
      gdn_mma_rc(oa[0], qa.z, qa.w, hb0.z, hb0.w);
      gdn_mma_rc(oa[1], qa.z, qa.w, hb1.z, hb1.w);
    }
    const float eg0 = s_eg[rr0];
    const float eg1 = s_eg[rr1];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      oa[p][0] *= eg0; oa[p][1] *= eg0; oa[p][4] *= eg0; oa[p][5] *= eg0;
      oa[p][2] *= eg1; oa[p][3] *= eg1; oa[p][6] *= eg1; oa[p][7] *= eg1;
    }

    const uint4* k_base = reinterpret_cast<const uint4*>(k) + (tok_base * Hg + i_hg) * 16;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      rq[t] = (r < valid_t) ? __ldg(k_base + static_cast<int64_t>(r) * hg_s16 + c16)
                            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    sm0.A[r0a][ca ^ gdn_swz_row(r0a)] = raqk0;
    sm0.A[r0a + 32][ca ^ gdn_swz_row(r0a + 32)] = raqk1;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int r = r16 + t * 16;
      sX[r][c16 ^ gdn_swz_row(r)] = rq[t];
    }
    __syncthreads();

    // 4. oa += Aqk @ sV -> direct register-to-HBM write to out!
#pragma unroll 4
    for (int ks = 0; ks < 8; ++ks) {
      const uint4 av = sm0.A[w_t * 16 + a_r][ks ^ swz_a];
      const int vr0 = ks * 8 + vk_off;
      const int vr1 = vr0 + 4;
      const int sw0 = gdn_swz_row(vr0);
      const int sw1 = gdn_swz_row(vr1);
      const uint2* v0_u2 = reinterpret_cast<const uint2*>(&sV[vr0][0]);
      const uint2* v1_u2 = reinterpret_cast<const uint2*>(&sV[vr1][0]);
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int dc = w_c * 4 + p * 2 + vc_u4_bit;
        const uint2 b0 = v0_u2[(dc ^ sw0) * 2 + vc_half_off];
        const uint2 b1 = v1_u2[(dc ^ sw1) * 2 + vc_half_off];
        gdn_mma_rr(oa[p], av.x, av.y, b0.x, b0.y);
        gdn_mma_rr(oa[p], av.z, av.w, b1.x, b1.y);
      }
    }
    if (v_r0) {
      half* o_r0 = out + ((tok_base + rr0) * H + i_h) * 128 + v0 + w_c * 32;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int cc = p * 16 + c_d;
        *reinterpret_cast<half2*>(o_r0 + cc)     = __floats2half2_rn(oa[p][0] * scale, oa[p][1] * scale);
        *reinterpret_cast<half2*>(o_r0 + cc + 4) = __floats2half2_rn(oa[p][4] * scale, oa[p][5] * scale);
      }
    }
    if (v_r1) {
      half* o_r1 = out + ((tok_base + rr1) * H + i_h) * 128 + v0 + w_c * 32;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int cc = p * 16 + c_d;
        *reinterpret_cast<half2*>(o_r1 + cc)     = __floats2half2_rn(oa[p][2] * scale, oa[p][3] * scale);
        *reinterpret_cast<half2*>(o_r1 + cc + 4) = __floats2half2_rn(oa[p][6] * scale, oa[p][7] * scale);
      }
    }

    // 5. Decay sV in-place & decay h_acc, h_acc += sV^T @ k (k already in sX!)
    __syncthreads();
    const float decay_last = expf(g_last);
    for (int idx = tid; idx < 512; idx += 256) {
      const int r = idx >> 3;
      const int vc = idx & 7;
      if (r < valid_t) {
        const int cs = vc ^ gdn_swz_row(r);
        uint4 raw = sV[r][cs];
        const float sc = s_edec[r];
        half2* h2 = reinterpret_cast<half2*>(&raw);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 vf = __half22float2(h2[e]);
          h2[e] = __floats2half2_rn(vf.x * sc, vf.y * sc);
        }
        sV[r][cs] = raw;
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) h_acc[i][j][e] *= decay_last;
    __syncthreads();

#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const int r = ks * 4 + vk_off;
      const int sw = gdn_swz_row(r);
      const uint2* v_u2 = reinterpret_cast<const uint2*>(&sV[r][0]);
      const uint2* k_u2 = reinterpret_cast<const uint2*>(&sX[r][0]);
      const uint2 a0 = v_u2[((w_v * 4 + 0 + am_u4_bit) ^ sw) * 2 + vc_half_off];
      const uint2 a1 = v_u2[((w_v * 4 + 2 + am_u4_bit) ^ sw) * 2 + vc_half_off];
      const uint2 b0 = k_u2[((w_k * 4 + 0 + vc_u4_bit) ^ sw) * 2 + vc_half_off];
      const uint2 b1 = k_u2[((w_k * 4 + 2 + vc_u4_bit) ^ sw) * 2 + vc_half_off];
      gdn_mma_cr(h_acc[0][0], a0.x, a0.y, b0.x, b0.y);
      gdn_mma_cr(h_acc[0][1], a0.x, a0.y, b1.x, b1.y);
      gdn_mma_cr(h_acc[1][0], a1.x, a1.y, b0.x, b0.y);
      gdn_mma_cr(h_acc[1][1], a1.x, a1.y, b1.x, b1.y);
    }
    __syncthreads();
  }

  // Epilogue: store final FP32 state [N, H, V=128, K=128] directly from registers!
  if (ht != nullptr) {
    float* ht_base = ht + (static_cast<int64_t>(i_nh) * 128 + v0) * KDIM;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float* r0p = ht_base + static_cast<int64_t>((w_v * 2 + i) * 16 + r_d) * KDIM;
      float* r1p = ht_base + static_cast<int64_t>((w_v * 2 + i) * 16 + r_d + 2) * KDIM;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int cc = (w_k * 2 + j) * 16 + c_d;
        *reinterpret_cast<float2*>(r0p + cc)     = make_float2(h_acc[i][j][0], h_acc[i][j][1]);
        *reinterpret_cast<float2*>(r0p + cc + 4) = make_float2(h_acc[i][j][4], h_acc[i][j][5]);
        *reinterpret_cast<float2*>(r1p + cc)     = make_float2(h_acc[i][j][2], h_acc[i][j][3]);
        *reinterpret_cast<float2*>(r1p + cc + 4) = make_float2(h_acc[i][j][6], h_acc[i][j][7]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Single-Pass Zero-SMEM Fused Causal Conv1d (W=4, SiLU) + Conv-State
//           Read/Update + Post-Conv Prep (Split Q/K/V + L2-Norm Q/K + Gating)
//   16 threads/head (uint4 = 8 halves/thread x 16 = 128), 8 heads/CTA (128 threads),
//   0 SMEM, 0 __syncthreads(), race-free conv_state update on local_chunk == 0!
// ---------------------------------------------------------------------------
template <bool HAS_BIAS, bool DT_BIAS_FP16, bool CS_DIM_CONTIG>
__global__ void __launch_bounds__(128, 4) fused_conv1d_post_conv_prefill_kernel(
    const half* __restrict__ x,              // [L, qkv_dim], stride(0)=s_x0, stride(1)=1
    const half* __restrict__ conv_w,         // [qkv_dim, 4] contiguous
    const half* __restrict__ conv_b,         // [qkv_dim] or nullptr
    half* __restrict__ conv_state,           // [num_lines, qkv_dim, 3], arbitrary strides
    const uint8_t* __restrict__ has_init_st, // [num_seqs] bool/uint8 or nullptr
    const int32_t* __restrict__ cache_idx_p, // [num_seqs] int32 or nullptr
    const int32_t* __restrict__ cu_seqlens,  // [num_seqs + 1] int32
    const int32_t* __restrict__ chunk_idx_p, // [num_chunks, 2] int32
    const half* __restrict__ a,              // [L, HV], stride(0)=s_a0, stride(1)=1
    const half* __restrict__ b,              // [L, HV], stride(0)=s_b0, stride(1)=1
    const float* __restrict__ A_log,         // [HV] fp32
    const void* __restrict__ dt_bias,        // [HV] fp32 or fp16
    half* __restrict__ q_out,                // [L, H, 128]
    half* __restrict__ k_out,                // [L, H, 128]
    half* __restrict__ v_out,                // [L, HV, 128]
    float* __restrict__ g_out,               // [L, HV]
    float* __restrict__ beta_out,            // [L, HV]
    int64_t s_x0,
    int64_t s_a0,
    int64_t s_b0,
    int64_t s_cs_seq,
    int64_t s_cs_dim,
    int64_t s_cs_tok,
    int32_t H,
    int32_t HV) {
  constexpr int BT = 64;
  const int tid = threadIdx.x;
  const int sub_head = tid >> 4;   // 0..7 heads/CTA
  const int sub_lane = tid & 15;   // 0..15 threads/head (8 elements each -> 128)
  const int head = blockIdx.x * 8 + sub_head;
  const int tot_heads = 2 * H + HV;
  if (head >= tot_heads) return;

  const int chunk_id = blockIdx.y;
  const int seq_id = __ldg(chunk_idx_p + chunk_id * 2);
  const int local_chunk = __ldg(chunk_idx_p + chunk_id * 2 + 1);
  const int bos = __ldg(cu_seqlens + seq_id);
  const int eos = __ldg(cu_seqlens + seq_id + 1);
  const int seqlen = eos - bos;
  const int t0 = bos + local_chunk * BT;
  const int t1 = min(t0 + BT, eos);
  if (t0 >= t1) return;

  const int f0 = head * 128 + sub_lane * 8;
  const int cache_idx = (cache_idx_p != nullptr) ? __ldg(cache_idx_p + seq_id) : -1;
  // vLLM reserves PAD_SLOT_ID (-1) and NULL_BLOCK_ID (0) as non-cacheable padding slots.
  const bool valid_cache = (cache_idx > 0);
  const bool has_init = (has_init_st != nullptr && valid_cache) ? (__ldg(has_init_st + seq_id) != 0) : false;

  // Load 8 channels x 4 taps conv weights in 16 half2 registers (uint2[8])
  uint2 cw[8];
#pragma unroll
  for (int ch = 0; ch < 8; ++ch) {
    cw[ch] = __ldg(reinterpret_cast<const uint2*>(conv_w + (f0 + ch) * 4));
  }
  uint4 cb_u4 = make_uint4(0, 0, 0, 0);
  if constexpr (HAS_BIAS) {
    cb_u4 = __ldg(reinterpret_cast<const uint4*>(conv_b + f0));
  }

  auto load_cs = [&](int slot) -> uint4 {
    if constexpr (CS_DIM_CONTIG) {
      return __ldg(reinterpret_cast<const uint4*>(
          conv_state + static_cast<int64_t>(cache_idx) * s_cs_seq +
          static_cast<int64_t>(slot) * s_cs_tok + f0));
    } else {
      uint4 res;
      half* dst = reinterpret_cast<half*>(&res);
      const half* base = conv_state + static_cast<int64_t>(cache_idx) * s_cs_seq +
                         static_cast<int64_t>(slot) * s_cs_tok;
#pragma unroll
      for (int ch = 0; ch < 8; ++ch) dst[ch] = __ldg(base + static_cast<int64_t>(f0 + ch) * s_cs_dim);
      return res;
    }
  };
  auto store_cs = [&](int slot, const uint4& val) {
    if constexpr (CS_DIM_CONTIG) {
      *reinterpret_cast<uint4*>(
          conv_state + static_cast<int64_t>(cache_idx) * s_cs_seq +
          static_cast<int64_t>(slot) * s_cs_tok + f0) = val;
    } else {
      const half* src = reinterpret_cast<const half*>(&val);
      half* base = conv_state + static_cast<int64_t>(cache_idx) * s_cs_seq +
                   static_cast<int64_t>(slot) * s_cs_tok;
#pragma unroll
      for (int ch = 0; ch < 8; ++ch) base[static_cast<int64_t>(f0 + ch) * s_cs_dim] = src[ch];
    }
  };

  uint4 s0_u4, s1_u4, s2_u4;
  if (local_chunk == 0) {
    if (has_init) {
      s0_u4 = load_cs(0);
      s1_u4 = load_cs(1);
      s2_u4 = load_cs(2);
    } else {
      s0_u4 = make_uint4(0, 0, 0, 0);
      s1_u4 = make_uint4(0, 0, 0, 0);
      s2_u4 = make_uint4(0, 0, 0, 0);
    }
    // Race-free conv_state update for seqlen >= 3: only local_chunk == 0 touches conv_state!
    if (valid_cache && seqlen >= 3) {
      store_cs(0, __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(eos - 3) * s_x0 + f0)));
      store_cs(1, __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(eos - 2) * s_x0 + f0)));
      store_cs(2, __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(eos - 1) * s_x0 + f0)));
    }
  } else {
    s0_u4 = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 - 3) * s_x0 + f0));
    s1_u4 = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 - 2) * s_x0 + f0));
    s2_u4 = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 - 1) * s_x0 + f0));
  }

  const bool is_qk = (head < 2 * H);
  const int hv = head - 2 * H;
  float neg_exp_A = 0.0f;
  float dtb = 0.0f;
  if (!is_qk && sub_lane == 0) {
    neg_exp_A = -expf(__ldg(A_log + hv));
    if constexpr (DT_BIAS_FP16) {
      dtb = __half2float(__ldg(reinterpret_cast<const half*>(dt_bias) + hv));
    } else {
      dtb = __ldg(reinterpret_cast<const float*>(dt_bias) + hv);
    }
  }

  half* dst_base = is_qk
                       ? ((head < H) ? (q_out + head * 128 + sub_lane * 8)
                                     : (k_out + (head - H) * 128 + sub_lane * 8))
                       : (v_out + hv * 128 + sub_lane * 8);
  const int64_t dst_stride = is_qk ? (static_cast<int64_t>(H) * 128) : (static_cast<int64_t>(HV) * 128);
  const unsigned sub_mask = (sub_head & 1) ? 0xffff0000u : 0x0000ffffu;

  for (int t = t0; t < t1; ++t) {
    const uint4 s3_u4 = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * s_x0 + f0));
    const half2* h0 = reinterpret_cast<const half2*>(&s0_u4);
    const half2* h1 = reinterpret_cast<const half2*>(&s1_u4);
    const half2* h2 = reinterpret_cast<const half2*>(&s2_u4);
    const half2* h3 = reinterpret_cast<const half2*>(&s3_u4);
    const half2* bh = reinterpret_cast<const half2*>(&cb_u4);
    float y[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 f0v = __half22float2(h0[p]);
      const float2 f1v = __half22float2(h1[p]);
      const float2 f2v = __half22float2(h2[p]);
      const float2 f3v = __half22float2(h3[p]);
      const float2 bf = HAS_BIAS ? __half22float2(bh[p]) : make_float2(0.0f, 0.0f);
      {
        const half2* wh = reinterpret_cast<const half2*>(&cw[2 * p]);
        const float2 w01 = __half22float2(wh[0]);
        const float2 w23 = __half22float2(wh[1]);
        float acc = bf.x;
        acc = fmaf(w01.x, f0v.x, acc);
        acc = fmaf(w01.y, f1v.x, acc);
        acc = fmaf(w23.x, f2v.x, acc);
        acc = fmaf(w23.y, f3v.x, acc);
        y[2 * p] = acc / (1.0f + expf(-acc));
      }
      {
        const half2* wh = reinterpret_cast<const half2*>(&cw[2 * p + 1]);
        const float2 w01 = __half22float2(wh[0]);
        const float2 w23 = __half22float2(wh[1]);
        float acc = bf.y;
        acc = fmaf(w01.x, f0v.y, acc);
        acc = fmaf(w01.y, f1v.y, acc);
        acc = fmaf(w23.x, f2v.y, acc);
        acc = fmaf(w23.y, f3v.y, acc);
        y[2 * p + 1] = acc / (1.0f + expf(-acc));
      }
    }
    s0_u4 = s1_u4;
    s1_u4 = s2_u4;
    s2_u4 = s3_u4;

    if (is_qk) {
      float sq = 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) sq = fmaf(y[e], y[e], sq);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) sq += __shfl_xor_sync(sub_mask, sq, o);
      const float inv = 1.0f / sqrtf(sq + 1e-6f);
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] *= inv;
    } else if (sub_lane == 0) {
      const float av = __half2float(__ldg(a + static_cast<int64_t>(t) * s_a0 + hv)) + dtb;
      const float bv = __half2float(__ldg(b + static_cast<int64_t>(t) * s_b0 + hv));
      const float sp = (av > 20.0f) ? av : ((av > 0.0f) ? (av + log1pf(expf(-av))) : log1pf(expf(av)));
      g_out[static_cast<int64_t>(t) * HV + hv] = neg_exp_A * sp;
      beta_out[static_cast<int64_t>(t) * HV + hv] = 1.0f / (1.0f + expf(-bv));
    }

    uint4 out4;
    half2* oh = reinterpret_cast<half2*>(&out4);
#pragma unroll
    for (int p = 0; p < 4; ++p) oh[p] = __floats2half2_rn(y[2 * p], y[2 * p + 1]);
    *reinterpret_cast<uint4*>(dst_base + static_cast<int64_t>(t) * dst_stride) = out4;
  }

  // Race-free conv_state update for short sequences (seqlen < 3)
  if (local_chunk == 0 && valid_cache && seqlen < 3) {
    store_cs(0, s0_u4);
    store_cs(1, s1_u4);
    store_cs(2, s2_u4);
  }
}

void gdn_chunk_prefill_fp16(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const c10::optional<at::Tensor>& initial_state,
    const c10::optional<at::Tensor>& cu_seqlens,
    const c10::optional<at::Tensor>& chunk_indices,
    const c10::optional<at::Tensor>& chunk_offsets,
    at::Tensor& out,
    const c10::optional<at::Tensor>& final_state,
    const c10::optional<at::Tensor>& scratch_f16,
    double scale) {
  (void)chunk_offsets;
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat16 && q.is_contiguous());
  TORCH_CHECK(k.is_cuda() && k.dtype() == torch::kFloat16 && k.is_contiguous());
  TORCH_CHECK(v.is_cuda() && v.dtype() == torch::kFloat16 && v.is_contiguous());
  TORCH_CHECK(g.is_cuda() && g.dtype() == torch::kFloat32 && g.is_contiguous());
  TORCH_CHECK(beta.is_cuda() && beta.dtype() == torch::kFloat32 && beta.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous());

  const int32_t B = static_cast<int32_t>(q.size(0));
  const int32_t T = static_cast<int32_t>(q.size(1));
  const int32_t Hg = static_cast<int32_t>(q.size(2));
  const int32_t K = static_cast<int32_t>(q.size(3));
  const int32_t H = static_cast<int32_t>(v.size(2));
  const int32_t V = static_cast<int32_t>(v.size(3));
  TORCH_CHECK(K == 128 && V == 128 && H % Hg == 0, "gdn_chunk_prefill_fp16 requires K=128, V=128, H % Hg == 0");

  const bool is_varlen = cu_seqlens.has_value() && cu_seqlens.value().defined();
  const int32_t* cu_ptr = is_varlen ? cu_seqlens.value().data_ptr<int32_t>() : nullptr;
  const int32_t* ci_ptr = (is_varlen && chunk_indices.has_value() && chunk_indices.value().defined())
                              ? chunk_indices.value().data_ptr<int32_t>()
                              : nullptr;
  const int32_t N = is_varlen ? static_cast<int32_t>(cu_seqlens.value().size(0) - 1) : B;
  const int32_t NT = is_varlen ? static_cast<int32_t>(chunk_indices.value().size(0)) : ((T + 63) / 64);
  if (N == 0 || T == 0 || NT == 0) return;

  const int64_t bth = static_cast<int64_t>(B) * T * H;
  const int64_t need_f16 = bth * (128 + 128 + 64);
  at::Tensor tmp_ws;
  half* ws_base = nullptr;
  if (scratch_f16.has_value() && scratch_f16.value().defined() &&
      scratch_f16.value().dtype() == torch::kFloat16 &&
      scratch_f16.value().is_contiguous() &&
      scratch_f16.value().numel() >= need_f16) {
    ws_base = reinterpret_cast<half*>(scratch_f16.value().data_ptr<at::Half>());
  } else {
    tmp_ws = at::empty({need_f16}, q.options());
    ws_base = reinterpret_cast<half*>(tmp_ws.data_ptr<at::Half>());
  }
  half* w_ptr = ws_base;
  half* u_ptr = ws_base + bth * 128;
  half* aqk_ptr = ws_base + bth * 256;

  const float* h0_ptr = (initial_state.has_value() && initial_state.value().defined())
                            ? initial_state.value().data_ptr<float>()
                            : nullptr;
  float* ht_ptr = (final_state.has_value() && final_state.value().defined())
                      ? final_state.value().data_ptr<float>()
                      : nullptr;

  const int dev_idx = q.device().index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  static std::atomic<uint32_t> carveout_mask{0};
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (bit && !(carveout_mask.load(std::memory_order_relaxed) & bit)) {
    cudaFuncSetAttribute(gdn_kkt_wu_qk_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gdn_fused_h_o_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    carveout_mask.fetch_or(bit, std::memory_order_relaxed);
  }

  const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
  const half* k_ptr = reinterpret_cast<const half*>(k.data_ptr<at::Half>());
  const half* v_ptr = reinterpret_cast<const half*>(v.data_ptr<at::Half>());
  const float* g_ptr = g.data_ptr<float>();
  const float* b_ptr = beta.data_ptr<float>();
  half* o_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

  gdn_kkt_wu_qk_kernel<<<dim3(B * H, NT), 256, 0, stream>>>(
      q_ptr, k_ptr, v_ptr, b_ptr, g_ptr, w_ptr, u_ptr, aqk_ptr, cu_ptr, ci_ptr, T, H, Hg);
  gdn_fused_h_o_kernel<<<dim3(2, N * H), 256, 0, stream>>>(
      q_ptr, k_ptr, w_ptr, u_ptr, aqk_ptr, g_ptr, h0_ptr, o_ptr, ht_ptr, cu_ptr,
      static_cast<float>(scale), T, H, Hg);
}

void fused_conv1d_post_conv_prefill_fp16(
    const at::Tensor& mixed_qkv,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_b,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& has_initial_state,
    const c10::optional<at::Tensor>& cache_indices,
    const at::Tensor& query_start_loc,
    const at::Tensor& chunk_indices,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    at::Tensor& g_out,
    at::Tensor& beta_out) {
  TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.dtype() == torch::kFloat16 &&
              mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1 && (mixed_qkv.stride(0) & 7) == 0);
  TORCH_CHECK(conv_w.is_cuda() && conv_w.dtype() == torch::kFloat16 &&
              conv_w.is_contiguous() && conv_w.dim() == 2 && conv_w.size(1) == 4);
  TORCH_CHECK(conv_state.is_cuda() && conv_state.dtype() == torch::kFloat16 &&
              conv_state.dim() == 3 && conv_state.size(2) == 3);
  TORCH_CHECK(query_start_loc.is_cuda() && query_start_loc.dtype() == torch::kInt32 &&
              query_start_loc.is_contiguous());
  TORCH_CHECK(chunk_indices.is_cuda() && chunk_indices.dtype() == torch::kInt32 &&
              chunk_indices.is_contiguous() && chunk_indices.dim() == 2 && chunk_indices.size(1) == 2);
  TORCH_CHECK(a.is_cuda() && a.dtype() == torch::kFloat16 && a.dim() == 2 && a.stride(1) == 1);
  TORCH_CHECK(b.is_cuda() && b.dtype() == torch::kFloat16 && b.dim() == 2 && b.stride(1) == 1);
  TORCH_CHECK(A_log.is_cuda() && A_log.dtype() == torch::kFloat32 && A_log.is_contiguous());
  TORCH_CHECK(dt_bias.is_cuda() && dt_bias.is_contiguous() &&
              (dt_bias.dtype() == torch::kFloat32 || dt_bias.dtype() == torch::kFloat16));
  TORCH_CHECK(q_out.is_cuda() && q_out.dtype() == torch::kFloat16 && q_out.is_contiguous() && q_out.size(2) == 128);
  TORCH_CHECK(k_out.is_cuda() && k_out.dtype() == torch::kFloat16 && k_out.is_contiguous() && k_out.size(2) == 128);
  TORCH_CHECK(v_out.is_cuda() && v_out.dtype() == torch::kFloat16 && v_out.is_contiguous() && v_out.size(2) == 128);
  TORCH_CHECK(g_out.is_cuda() && g_out.dtype() == torch::kFloat32 && g_out.is_contiguous());
  TORCH_CHECK(beta_out.is_cuda() && beta_out.dtype() == torch::kFloat32 && beta_out.is_contiguous());

  const int32_t L = static_cast<int32_t>(mixed_qkv.size(0));
  const int32_t H = static_cast<int32_t>(q_out.size(1));
  const int32_t HV = static_cast<int32_t>(v_out.size(1));
  const int32_t num_chunks = static_cast<int32_t>(chunk_indices.size(0));
  TORCH_CHECK(mixed_qkv.size(1) == (2 * H + HV) * 128);
  if (L == 0 || num_chunks == 0) return;

  const bool has_bias = conv_b.has_value() && conv_b.value().defined();
  const half* bias_ptr = has_bias ? reinterpret_cast<const half*>(conv_b.value().data_ptr<at::Half>()) : nullptr;
  const uint8_t* init_ptr = (has_initial_state.has_value() && has_initial_state.value().defined())
                                ? reinterpret_cast<const uint8_t*>(has_initial_state.value().data_ptr())
                                : nullptr;
  const int32_t* ci_ptr = (cache_indices.has_value() && cache_indices.value().defined())
                              ? cache_indices.value().data_ptr<int32_t>()
                              : nullptr;

  const bool dt_fp16 = (dt_bias.dtype() == torch::kFloat16);
  const bool cs_contig = (conv_state.stride(1) == 1) && ((conv_state.stride(0) & 7) == 0) &&
                         ((conv_state.stride(2) & 7) == 0);
  const dim3 grid((2 * H + HV + 7) / 8, num_chunks);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(mixed_qkv.device().index()).stream();

  const half* x_ptr = reinterpret_cast<const half*>(mixed_qkv.data_ptr<at::Half>());
  const half* w_ptr = reinterpret_cast<const half*>(conv_w.data_ptr<at::Half>());
  half* cs_ptr = reinterpret_cast<half*>(conv_state.data_ptr<at::Half>());
  const half* a_ptr = reinterpret_cast<const half*>(a.data_ptr<at::Half>());
  const half* b_ptr = reinterpret_cast<const half*>(b.data_ptr<at::Half>());
  const float* alog_ptr = A_log.data_ptr<float>();
  const void* dtb_ptr = dt_bias.data_ptr();
  half* qo_ptr = reinterpret_cast<half*>(q_out.data_ptr<at::Half>());
  half* ko_ptr = reinterpret_cast<half*>(k_out.data_ptr<at::Half>());
  half* vo_ptr = reinterpret_cast<half*>(v_out.data_ptr<at::Half>());
  float* go_ptr = g_out.data_ptr<float>();
  float* bo_ptr = beta_out.data_ptr<float>();

#define LAUNCH_FCONV(HB, DTF16, CSC)                                                            \
  fused_conv1d_post_conv_prefill_kernel<HB, DTF16, CSC><<<grid, 128, 0, stream>>>(              \
      x_ptr, w_ptr, bias_ptr, cs_ptr, init_ptr, ci_ptr, query_start_loc.data_ptr<int32_t>(),    \
      chunk_indices.data_ptr<int32_t>(), a_ptr, b_ptr, alog_ptr, dtb_ptr, qo_ptr, ko_ptr,       \
      vo_ptr, go_ptr, bo_ptr, mixed_qkv.stride(0), a.stride(0), b.stride(0),                    \
      conv_state.stride(0), conv_state.stride(1), conv_state.stride(2), H, HV)
  if (!has_bias) {
    if (!dt_fp16) {
      if (cs_contig) LAUNCH_FCONV(false, false, true);
      else           LAUNCH_FCONV(false, false, false);
    } else {
      if (cs_contig) LAUNCH_FCONV(false, true, true);
      else           LAUNCH_FCONV(false, true, false);
    }
  } else {
    if (!dt_fp16) {
      if (cs_contig) LAUNCH_FCONV(true, false, true);
      else           LAUNCH_FCONV(true, false, false);
    } else {
      if (cs_contig) LAUNCH_FCONV(true, true, true);
      else           LAUNCH_FCONV(true, true, false);
    }
  }
#undef LAUNCH_FCONV
}

}  // namespace attpatt_v100
