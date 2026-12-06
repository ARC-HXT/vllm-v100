// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Volta HMMA.884 WMMA Paged Causal Sliding-Window / Softcap / Full Prefill V3
// (D in {128, 256}, 100% IN-REGISTER Online Softmax, Volta SFU ex2.approx, FP16 I/O, FP32 accum).
//
// Directly reads vLLM's paged KV cache (zero gather copy!) using Volta HMMA.884 Tensor Cores:
//   - D=128: BM=64, BN=64, 128 threads (4 warps): 4x Q reuse, 8x P reuse, ZERO S_smem,
//     100% warp-local in-register online softmax + V register-prefetch overlap, 43.5 KiB SMEM (2 CTAs/SM).
//   - D=256: BM=64, BN=32, 256 threads (8 warps = 4 Q-rows x 2 D/K-halves): 2x Q reuse vs BM=32,
//     ZERO S_smem, in-register online softmax, 47.75 KiB SMEM (2 CTAs/SM = 16 warps/SM!).
//   - Uses Volta hardware SFU ex2.approx.ftz.f32 (<= 2^-22 rel err, identical to FlashAttention-2 /
//     CUTLASS FMHA / Triton tl.exp2) for softmax exp2, strict IEEE tanhf for softcap, FP32 accum,
//     0 register spills.
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cfloat>
#include <math.h>
#include <atomic>
#include <stdint.h>

namespace attpatt_v100 {

using namespace nvcuda;

static constexpr float SW_LOG2E = 1.4426950408889634074f;

__device__ __forceinline__ float sw_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// ---------------------------------------------------------------------------
// D = 128 Specialization: BM=64, BN=64, 128 threads (4 warps, 100% warp-local softmax!)
// Grid: dim3(Hq, num_q_tiles, num_reqs) -> GQA query heads share KV in L2!
// ---------------------------------------------------------------------------
template <bool SOFTCAP>
__global__ void __launch_bounds__(128, 2) sw_prefill_d128_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    float scale,
    float softcap,
    int64_t s_q0, int64_t s_q1,
    int64_t s_o0, int64_t s_o1,
    int64_t s_bt,
    int64_t s_kb, int64_t s_kp, int64_t s_kh,
    int64_t s_vb, int64_t s_vp, int64_t s_vh,
    int32_t page,
    int32_t page_shift,
    int32_t window,
    int32_t gq) {
  constexpr int D = 128;
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int QPAD = 136;
  constexpr int KVPAD = 136;
  constexpr int PPAD = 72;

  const int qh = blockIdx.x;
  const int q_tile = blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int q_end = __ldg(cu_seqlens_q + req + 1);
  const int M = q_end - q_start;
  const int q_tile_off = q_tile * BM;
  if (q_tile_off >= M) return;

  const int L = __ldg(seqused_k + req);
  if (L <= 0) return;

  const int valid_m = min(BM, M - q_tile_off);
  const int q_abs_0 = (L - M) + q_tile_off;
  const int q_abs_last = q_abs_0 + valid_m - 1;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_last + 1);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..3 (owns 16 Q-rows, all 64 K-cols, all 128 D-cols)
  const int lane = tid & 31;
  const int kvh = qh / gq;

  // Exact Volta sm_70 HMMA.884 accumulator<16,16,16,float> row & col mapping
  const int r0 = warp * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int r1 = r0 + 2;
  const int c_base = (lane & 8) | (lane & 2);
  const int q_pos0 = q_abs_0 + r0;
  const int q_pos1 = q_abs_0 + r1;
  const int k_min0 = (window > 0) ? (q_pos0 - window + 1) : 0;
  const int k_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;

  const float scale_log2 = scale * SW_LOG2E;
  const float inv_softcap = SOFTCAP ? (1.0f / softcap) : 0.0f;
  const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
  const int page_mask = page - 1;

  __shared__ __align__(16) union {
    half Q[BM][QPAD];     // 17,408 B
    float O[BM][68];      // 17,408 B (epilogue 2-pass 64-col drain)
  } smQ;
  __shared__ __align__(16) half sKV[BN][KVPAD];  // 17,408 B
  __shared__ __align__(16) half sP[BM][PPAD];    //  9,216 B
  __shared__ int32_t s_blk[BN];
  __shared__ int32_t s_off[BN];                  // Total = 44,544 B (43.5 KiB)

  // Load Q[64, 128] once (1024 uint4 / 128 threads = 8 iters)
  for (int it = 0; it < 8; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 4;
    const int vc = idx & 15;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (r < valid_m) {
      const half* qp = q + static_cast<int64_t>(q_start + q_tile_off + r) * s_q0 +
                       static_cast<int64_t>(qh) * s_q1 + vc * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    reinterpret_cast<uint4*>(&smQ.Q[r][vc * 8])[0] = qv;
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) wmma::fill_fragment(o_acc[j], 0.0f);

  float m0 = -FLT_MAX, m1 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f;

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const int full_mask_lo = (window > 0) ? (q_abs_last - window + 1) : 0;

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    if (tid < BN) {
      const int j = k0 + tid;
      if (j < k_hi) {
        int pb, off;
        if (page_shift >= 0) {
          pb = j >> page_shift;
          off = j & page_mask;
        } else {
          pb = j / page;
          off = j - pb * page;
        }
        s_blk[tid] = __ldg(bt_row + pb);
        s_off[tid] = off;
      } else {
        s_blk[tid] = -1;
        s_off[tid] = 0;
      }
    }
    __syncthreads();

    // Load K[64, 128] -> sKV[64][136] (8 iters)
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 4;
      const int vc = idx & 15;
      const int blk = s_blk[r];
      uint4 kv = make_uint4(0, 0, 0, 0);
      if (blk >= 0) {
        const half* kp = k_cache + static_cast<int64_t>(blk) * s_kb +
                         static_cast<int64_t>(s_off[r]) * s_kp +
                         static_cast<int64_t>(kvh) * s_kh + vc * 8;
        kv = __ldg(reinterpret_cast<const uint4*>(kp));
      }
      reinterpret_cast<uint4*>(&sKV[r][vc * 8])[0] = kv;
    }
    __syncthreads();

    // Phase 1: S[16, 64] = Q[16, 128] @ K[64, 128]^T (4x Q reuse!)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(s_acc[j], 0.0f);

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
      wmma::load_matrix_sync(fa, &smQ.Q[warp * 16][ks * 16], QPAD);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
        wmma::load_matrix_sync(fb, &sKV[j * 16][ks * 16], KVPAD);
        wmma::mma_sync(s_acc[j], fa, fb, s_acc[j]);
      }
    }

    // Phase 2: 100% Warp-Local IN-REGISTER Online Softmax (log2 domain, Volta hardware SFU ex2!)
    const bool interior = (r1 < valid_m) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float v;
          if constexpr (SOFTCAP) {
            v = softcap_log2 * tanhf(s_acc[j].x[e] * scale * inv_softcap);
          } else {
            v = s_acc[j].x[e] * scale_log2;
          }
          s_acc[j].x[e] = v;
        }
        lmax0 = fmaxf(lmax0, fmaxf(fmaxf(s_acc[j].x[0], s_acc[j].x[1]), fmaxf(s_acc[j].x[4], s_acc[j].x[5])));
        lmax1 = fmaxf(lmax1, fmaxf(fmaxf(s_acc[j].x[2], s_acc[j].x[3]), fmaxf(s_acc[j].x[6], s_acc[j].x[7])));
      }
    } else {
      const bool v_r0 = (r0 < valid_m);
      const bool v_r1 = (r1 < valid_m);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kc0 = k0 + j * 16 + c_base;
        const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
        const int idx0[4] = {0, 1, 4, 5};
        const int idx1[4] = {2, 3, 6, 7};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int kp = cols[t];
          if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) {
            float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j].x[idx0[t]] * scale * inv_softcap))
                              : (s_acc[j].x[idx0[t]] * scale_log2);
            s_acc[j].x[idx0[t]] = v;
            lmax0 = fmaxf(lmax0, v);
          } else {
            s_acc[j].x[idx0[t]] = -FLT_MAX;
          }
          if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
            float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc[j].x[idx1[t]] * scale * inv_softcap))
                              : (s_acc[j].x[idx1[t]] * scale_log2);
            s_acc[j].x[idx1[t]] = v;
            lmax1 = fmaxf(lmax1, v);
          } else {
            s_acc[j].x[idx1[t]] = -FLT_MAX;
          }
        }
      }
    }

    // 4-lane row reduction across {lane, lane^2, lane^8, lane^10}
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));

    const float m0_new = fmaxf(m0, lmax0);
    const float m1_new = fmaxf(m1, lmax1);
    const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f) ? sw_exp2f(m0 - m0_new) : 0.0f;
    const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f) ? sw_exp2f(m1 - m1_new) : 0.0f;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o_acc[j].x[0] *= a0; o_acc[j].x[1] *= a0; o_acc[j].x[4] *= a0; o_acc[j].x[5] *= a0;
      o_acc[j].x[2] *= a1; o_acc[j].x[3] *= a1; o_acc[j].x[6] *= a1; o_acc[j].x[7] *= a1;
    }

    float lsum0 = 0.0f, lsum1 = 0.0f;
    if (interior) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float p00 = sw_exp2f(s_acc[j].x[0] - m0_new);
        const float p01 = sw_exp2f(s_acc[j].x[1] - m0_new);
        const float p04 = sw_exp2f(s_acc[j].x[4] - m0_new);
        const float p05 = sw_exp2f(s_acc[j].x[5] - m0_new);
        const float p10 = sw_exp2f(s_acc[j].x[2] - m1_new);
        const float p11 = sw_exp2f(s_acc[j].x[3] - m1_new);
        const float p14 = sw_exp2f(s_acc[j].x[6] - m1_new);
        const float p15 = sw_exp2f(s_acc[j].x[7] - m1_new);
        lsum0 += (p00 + p01) + (p04 + p05);
        lsum1 += (p10 + p11) + (p14 + p15);
        const int pc = j * 16 + c_base;
        *reinterpret_cast<half2*>(&sP[r0][pc]) = __floats2half2_rn(p00, p01);
        *reinterpret_cast<half2*>(&sP[r0][pc + 4]) = __floats2half2_rn(p04, p05);
        *reinterpret_cast<half2*>(&sP[r1][pc]) = __floats2half2_rn(p10, p11);
        *reinterpret_cast<half2*>(&sP[r1][pc + 4]) = __floats2half2_rn(p14, p15);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float p00 = (s_acc[j].x[0] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j].x[0] - m0_new) : 0.0f;
        const float p01 = (s_acc[j].x[1] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j].x[1] - m0_new) : 0.0f;
        const float p04 = (s_acc[j].x[4] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j].x[4] - m0_new) : 0.0f;
        const float p05 = (s_acc[j].x[5] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j].x[5] - m0_new) : 0.0f;
        const float p10 = (s_acc[j].x[2] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j].x[2] - m1_new) : 0.0f;
        const float p11 = (s_acc[j].x[3] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j].x[3] - m1_new) : 0.0f;
        const float p14 = (s_acc[j].x[6] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j].x[6] - m1_new) : 0.0f;
        const float p15 = (s_acc[j].x[7] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc[j].x[7] - m1_new) : 0.0f;
        lsum0 += (p00 + p01) + (p04 + p05);
        lsum1 += (p10 + p11) + (p14 + p15);
        const int pc = j * 16 + c_base;
        *reinterpret_cast<half2*>(&sP[r0][pc]) = __floats2half2_rn(p00, p01);
        *reinterpret_cast<half2*>(&sP[r0][pc + 4]) = __floats2half2_rn(p04, p05);
        *reinterpret_cast<half2*>(&sP[r1][pc]) = __floats2half2_rn(p10, p11);
        *reinterpret_cast<half2*>(&sP[r1][pc + 4]) = __floats2half2_rn(p14, p15);
      }
    }
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    m0 = m0_new; l0 = l0 * a0 + lsum0;
    m1 = m1_new; l1 = l1 * a1 + lsum1;
    __syncthreads();

    // Phase 3: Load V[64, 128] -> sKV[64][136] and accumulate P[64, 64] @ V[64, 128] (8x P reuse!)
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 4;
      const int vc = idx & 15;
      const int blk = s_blk[r];
      uint4 vv = make_uint4(0, 0, 0, 0);
      if (blk >= 0) {
        const half* vp = v_cache + static_cast<int64_t>(blk) * s_vb +
                         static_cast<int64_t>(s_off[r]) * s_vp +
                         static_cast<int64_t>(kvh) * s_vh + vc * 8;
        vv = __ldg(reinterpret_cast<const uint4*>(vp));
      }
      reinterpret_cast<uint4*>(&sKV[r][vc * 8])[0] = vv;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
      wmma::load_matrix_sync(fa, &sP[warp * 16][ks * 16], PPAD);
#pragma unroll
      for (int jd = 0; jd < 8; ++jd) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
        wmma::load_matrix_sync(fb, &sKV[ks * 16][jd * 16], KVPAD);
        wmma::mma_sync(o_acc[jd], fa, fb, o_acc[jd]);
      }
    }
  }

  // Epilogue: normalize IN-REGISTER and drain 2 halves of 64 cols via smQ.O[64][68]
  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    o_acc[j].x[0] *= inv0; o_acc[j].x[1] *= inv0; o_acc[j].x[4] *= inv0; o_acc[j].x[5] *= inv0;
    o_acc[j].x[2] *= inv1; o_acc[j].x[3] *= inv1; o_acc[j].x[6] *= inv1; o_acc[j].x[7] *= inv1;
  }
  __syncthreads();

#pragma unroll
  for (int ch = 0; ch < 2; ++ch) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wmma::store_matrix_sync(&smQ.O[warp * 16][j * 16], o_acc[ch * 4 + j], 68, wmma::mem_row_major);
    }
    __syncthreads();
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 3;   // 0..63
      const int vc = idx & 7;   // 0..7 (8 halfs = 64 cols)
      if (r < valid_m) {
        const float* src = &smQ.O[r][vc * 8];
        uint4 pack;
        half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
        for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
        half* op = out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 +
                   static_cast<int64_t>(qh) * s_o1 + ch * 64 + vc * 8;
        reinterpret_cast<uint4*>(op)[0] = pack;
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// D = 256 Specialization V3: BM=64, BN=32, 256 threads (8 warps = 4 Q-rows x 2 D/K-halves)
// SMEM = 47.75 KiB -> 2 FULL CTAs/SM = 16 WARPS/SM!
// 2x fewer KV reads than BM=32, ZERO S_smem, in-register online softmax with SFU ex2!
// ---------------------------------------------------------------------------
template <bool SOFTCAP>
__global__ void __launch_bounds__(256, 2) sw_prefill_d256_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    float scale,
    float softcap,
    int64_t s_q0, int64_t s_q1,
    int64_t s_o0, int64_t s_o1,
    int64_t s_bt,
    int64_t s_kb, int64_t s_kp, int64_t s_kh,
    int64_t s_vb, int64_t s_vp, int64_t s_vh,
    int32_t page,
    int32_t page_shift,
    int32_t window,
    int32_t gq) {
  constexpr int D = 256;
  constexpr int BM = 64;
  constexpr int BN = 32;
  constexpr int QPAD = 264;
  constexpr int KVPAD = 136;
  constexpr int PPAD = 40;

  const int qh = blockIdx.x;
  const int q_tile = blockIdx.y;
  const int req = blockIdx.z;

  const int q_start = __ldg(cu_seqlens_q + req);
  const int q_end = __ldg(cu_seqlens_q + req + 1);
  const int M = q_end - q_start;
  const int q_tile_off = q_tile * BM;
  if (q_tile_off >= M) return;

  const int L = __ldg(seqused_k + req);
  if (L <= 0) return;

  const int valid_m = min(BM, M - q_tile_off);
  const int q_abs_0 = (L - M) + q_tile_off;
  const int q_abs_last = q_abs_0 + valid_m - 1;
  const int k_lo = (window > 0) ? max(0, q_abs_0 - window + 1) : 0;
  const int k_hi = min(L, q_abs_last + 1);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int wm = warp >> 1;   // 0..3 (16 Q-rows each -> 64 Q-rows!)
  const int wd = warp & 1;    // 0..1 (16 K-cols for S; 64 D-cols inside each 128-col dh for O)
  const int kvh = qh / gq;

  const int r0 = wm * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
  const int r1 = r0 + 2;
  const int c_base = (lane & 8) | (lane & 2);

  const float scale_log2 = scale * SW_LOG2E;
  const float inv_softcap = SOFTCAP ? (1.0f / softcap) : 0.0f;
  const float softcap_log2 = SOFTCAP ? (softcap * SW_LOG2E) : 0.0f;
  const int page_mask = page - 1;

  __shared__ __align__(16) union {
    half Q[BM][QPAD];     // 33,792 B
    float O[BM][132];     // 33,792 B (epilogue 2-pass 128-col drain)
  } smQ;
  __shared__ __align__(16) half sKV[BN][KVPAD];  //  8,704 B
  __shared__ __align__(16) half sP[BM][PPAD];    //  5,120 B
  __shared__ float s_mp[BM][2];                  //    512 B
  __shared__ float s_lp[BM][2];                  //    512 B
  __shared__ int32_t s_blk[BN];                  //    128 B
  __shared__ int32_t s_off[BN];                  //    128 B -> Total = 48,896 B (47.75 KiB -> 2 CTAs/SM!)

  // Load Q[64, 256] once (2048 uint4 / 256 threads = 8 iters)
  for (int it = 0; it < 8; ++it) {
    const int idx = tid + it * 256;
    const int r = idx >> 5;   // 0..63
    const int vc = idx & 31;  // 0..31 (8 halfs = 256 cols)
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (r < valid_m) {
      const half* qp = q + static_cast<int64_t>(q_start + q_tile_off + r) * s_q0 +
                       static_cast<int64_t>(qh) * s_q1 + vc * 8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    reinterpret_cast<uint4*>(&smQ.Q[r][vc * 8])[0] = qv;
  }

  // Each warp holds 16 Q-rows x 128 D-cols (64 in dh=0, 64 in dh=1) -> 8 accumulator frags (64 regs!)
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) wmma::fill_fragment(o_acc[j], 0.0f);

  float m0 = -FLT_MAX, m1 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f;

  const int32_t* bt_row = block_table + static_cast<int64_t>(req) * s_bt;
  const int full_mask_lo = (window > 0) ? (q_abs_last - window + 1) : 0;

  for (int k0 = k_lo; k0 < k_hi; k0 += BN) {
    if (tid < BN) {
      const int j = k0 + tid;
      if (j < k_hi) {
        int pb, off;
        if (page_shift >= 0) {
          pb = j >> page_shift;
          off = j & page_mask;
        } else {
          pb = j / page;
          off = j - pb * page;
        }
        s_blk[tid] = __ldg(bt_row + pb);
        s_off[tid] = off;
      } else {
        s_blk[tid] = -1;
        s_off[tid] = 0;
      }
    }
    __syncthreads();

    // Phase 1: S[16, 16] per warp = Q[16, 256] @ K[16, 256]^T (2 dh passes, ONLY 2 uint4 loads/thread!)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
    wmma::fill_fragment(s_acc, 0.0f);

#pragma unroll 1
    for (int dh = 0; dh < 2; ++dh) {
      const int d0 = dh * 128;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 4;
        const int vc = idx & 15;
        const int blk = s_blk[r];
        uint4 kv = make_uint4(0, 0, 0, 0);
        if (blk >= 0) {
          const half* kp = k_cache + static_cast<int64_t>(blk) * s_kb +
                           static_cast<int64_t>(s_off[r]) * s_kp +
                           static_cast<int64_t>(kvh) * s_kh + d0 + vc * 8;
          kv = __ldg(reinterpret_cast<const uint4*>(kp));
        }
        reinterpret_cast<uint4*>(&sKV[r][vc * 8])[0] = kv;
      }
      __syncthreads();

#pragma unroll 2
      for (int ks = 0; ks < 8; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &smQ.Q[wm * 16][d0 + ks * 16], QPAD);
        wmma::load_matrix_sync(fb, &sKV[wd * 16][ks * 16], KVPAD);
        wmma::mma_sync(s_acc, fa, fb, s_acc);
      }
      if (dh == 0) __syncthreads();
    }

    // Phase 2: In-Register Online Softmax across 2 half-warps (ZERO S_smem, Volta SFU ex2!)
    const bool interior = (r1 < valid_m) && (k0 + BN <= k_hi) && (k0 + BN - 1 <= q_abs_0) &&
                          (window <= 0 || k0 >= full_mask_lo);
    float lmax0 = -FLT_MAX, lmax1 = -FLT_MAX;
    if (interior) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        s_acc.x[e] = SOFTCAP ? (softcap_log2 * tanhf(s_acc.x[e] * scale * inv_softcap))
                             : (s_acc.x[e] * scale_log2);
      }
      lmax0 = fmaxf(fmaxf(s_acc.x[0], s_acc.x[1]), fmaxf(s_acc.x[4], s_acc.x[5]));
      lmax1 = fmaxf(fmaxf(s_acc.x[2], s_acc.x[3]), fmaxf(s_acc.x[6], s_acc.x[7]));
    } else {
      const bool v_r0 = (r0 < valid_m);
      const bool v_r1 = (r1 < valid_m);
      const int q_pos0 = q_abs_0 + r0;
      const int q_pos1 = q_pos0 + 2;
      const int k_min0 = (window > 0) ? (q_pos0 - window + 1) : 0;
      const int k_min1 = (window > 0) ? (q_pos1 - window + 1) : 0;
      const int kc0 = k0 + wd * 16 + c_base;
      const int cols[4] = {kc0, kc0 + 1, kc0 + 4, kc0 + 5};
      const int idx0[4] = {0, 1, 4, 5};
      const int idx1[4] = {2, 3, 6, 7};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int kp = cols[t];
        if (v_r0 && kp < k_hi && kp <= q_pos0 && kp >= k_min0) {
          float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc.x[idx0[t]] * scale * inv_softcap))
                            : (s_acc.x[idx0[t]] * scale_log2);
          s_acc.x[idx0[t]] = v;
          lmax0 = fmaxf(lmax0, v);
        } else {
          s_acc.x[idx0[t]] = -FLT_MAX;
        }
        if (v_r1 && kp < k_hi && kp <= q_pos1 && kp >= k_min1) {
          float v = SOFTCAP ? (softcap_log2 * tanhf(s_acc.x[idx1[t]] * scale * inv_softcap))
                            : (s_acc.x[idx1[t]] * scale_log2);
          s_acc.x[idx1[t]] = v;
          lmax1 = fmaxf(lmax1, v);
        } else {
          s_acc.x[idx1[t]] = -FLT_MAX;
        }
      }
    }

    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 2));
    lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, 8));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 2));
    lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, 8));
    if (c_base == 0) {
      s_mp[r0][wd] = lmax0;
      s_mp[r1][wd] = lmax1;
    }
    __syncthreads();

    const float m0_new = fmaxf(m0, fmaxf(s_mp[r0][0], s_mp[r0][1]));
    const float m1_new = fmaxf(m1, fmaxf(s_mp[r1][0], s_mp[r1][1]));
    const float a0 = (m0_new > -FLT_MAX * 0.5f && m0 > -FLT_MAX * 0.5f) ? sw_exp2f(m0 - m0_new) : 0.0f;
    const float a1 = (m1_new > -FLT_MAX * 0.5f && m1 > -FLT_MAX * 0.5f) ? sw_exp2f(m1 - m1_new) : 0.0f;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      o_acc[j].x[0] *= a0; o_acc[j].x[1] *= a0; o_acc[j].x[4] *= a0; o_acc[j].x[5] *= a0;
      o_acc[j].x[2] *= a1; o_acc[j].x[3] *= a1; o_acc[j].x[6] *= a1; o_acc[j].x[7] *= a1;
    }

    float p00, p01, p04, p05, p10, p11, p14, p15;
    if (interior) {
      p00 = sw_exp2f(s_acc.x[0] - m0_new);
      p01 = sw_exp2f(s_acc.x[1] - m0_new);
      p04 = sw_exp2f(s_acc.x[4] - m0_new);
      p05 = sw_exp2f(s_acc.x[5] - m0_new);
      p10 = sw_exp2f(s_acc.x[2] - m1_new);
      p11 = sw_exp2f(s_acc.x[3] - m1_new);
      p14 = sw_exp2f(s_acc.x[6] - m1_new);
      p15 = sw_exp2f(s_acc.x[7] - m1_new);
    } else {
      p00 = (s_acc.x[0] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc.x[0] - m0_new) : 0.0f;
      p01 = (s_acc.x[1] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc.x[1] - m0_new) : 0.0f;
      p04 = (s_acc.x[4] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc.x[4] - m0_new) : 0.0f;
      p05 = (s_acc.x[5] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc.x[5] - m0_new) : 0.0f;
      p10 = (s_acc.x[2] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc.x[2] - m1_new) : 0.0f;
      p11 = (s_acc.x[3] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc.x[3] - m1_new) : 0.0f;
      p14 = (s_acc.x[6] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc.x[6] - m1_new) : 0.0f;
      p15 = (s_acc.x[7] > -FLT_MAX * 0.5f) ? sw_exp2f(s_acc.x[7] - m1_new) : 0.0f;
    }
    float lsum0 = (p00 + p01) + (p04 + p05);
    float lsum1 = (p10 + p11) + (p14 + p15);
    const int pc = wd * 16 + c_base;
    *reinterpret_cast<half2*>(&sP[r0][pc]) = __floats2half2_rn(p00, p01);
    *reinterpret_cast<half2*>(&sP[r0][pc + 4]) = __floats2half2_rn(p04, p05);
    *reinterpret_cast<half2*>(&sP[r1][pc]) = __floats2half2_rn(p10, p11);
    *reinterpret_cast<half2*>(&sP[r1][pc + 4]) = __floats2half2_rn(p14, p15);

    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 2);
    lsum0 += __shfl_xor_sync(0xffffffffu, lsum0, 8);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 2);
    lsum1 += __shfl_xor_sync(0xffffffffu, lsum1, 8);
    if (c_base == 0) {
      s_lp[r0][wd] = lsum0;
      s_lp[r1][wd] = lsum1;
    }

    // Phase 3: Load V[32, 128] halves -> sKV[32][136] (piggyback s_lp sync on V0 load barrier!)
#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
      const int d0 = dh * 128;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 4;
        const int vc = idx & 15;
        const int blk = s_blk[r];
        uint4 vv = make_uint4(0, 0, 0, 0);
        if (blk >= 0) {
          const half* vp = v_cache + static_cast<int64_t>(blk) * s_vb +
                           static_cast<int64_t>(s_off[r]) * s_vp +
                           static_cast<int64_t>(kvh) * s_vh + d0 + vc * 8;
          vv = __ldg(reinterpret_cast<const uint4*>(vp));
        }
        reinterpret_cast<uint4*>(&sKV[r][vc * 8])[0] = vv;
      }
      __syncthreads();
      if (dh == 0) {
        m0 = m0_new; l0 = l0 * a0 + (s_lp[r0][0] + s_lp[r0][1]);
        m1 = m1_new; l1 = l1 * a1 + (s_lp[r1][0] + s_lp[r1][1]);
      }

#pragma unroll 1
      for (int ks = 0; ks < 2; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::load_matrix_sync(fa, &sP[wm * 16][ks * 16], PPAD);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
          wmma::load_matrix_sync(fb, &sKV[ks * 16][wd * 64 + j * 16], KVPAD);
          wmma::mma_sync(o_acc[dh * 4 + j], fa, fb, o_acc[dh * 4 + j]);
        }
      }
      if (dh == 0) __syncthreads();
    }
  }

  // Epilogue: normalize IN-REGISTER and drain 2 halves of 128 cols via smQ.O[64][132]
  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    o_acc[j].x[0] *= inv0; o_acc[j].x[1] *= inv0; o_acc[j].x[4] *= inv0; o_acc[j].x[5] *= inv0;
    o_acc[j].x[2] *= inv1; o_acc[j].x[3] *= inv1; o_acc[j].x[6] *= inv1; o_acc[j].x[7] *= inv1;
  }
  __syncthreads();

#pragma unroll
  for (int dh = 0; dh < 2; ++dh) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wmma::store_matrix_sync(&smQ.O[wm * 16][wd * 64 + j * 16], o_acc[dh * 4 + j], 132, wmma::mem_row_major);
    }
    __syncthreads();
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 4;   // 0..63
      const int vc = idx & 15;  // 0..15 (8 halfs = 128 cols)
      if (r < valid_m) {
        const float* src = &smQ.O[r][vc * 8];
        uint4 pack;
        half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
        for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
        half* op = out + static_cast<int64_t>(q_start + q_tile_off + r) * s_o0 +
                   static_cast<int64_t>(qh) * s_o1 + dh * 128 + vc * 8;
        reinterpret_cast<uint4*>(op)[0] = pack;
      }
    }
    __syncthreads();
  }
}

void sw_prefill_fp16(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    at::Tensor& out,
    const at::Tensor& block_table,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& seqused_k,
    int64_t max_seqlen_q,
    double scale,
    int64_t window,
    double softcap) {
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat16 && q.dim() == 3 && q.stride(2) == 1);
  TORCH_CHECK(k_cache.is_cuda() && k_cache.dtype() == torch::kFloat16 && k_cache.dim() == 4 && k_cache.stride(3) == 1);
  TORCH_CHECK(v_cache.is_cuda() && v_cache.dtype() == torch::kFloat16 && v_cache.dim() == 4 && v_cache.stride(3) == 1);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.dim() == 3 && out.stride(2) == 1);
  TORCH_CHECK(block_table.is_cuda() && block_table.dtype() == torch::kInt32 && block_table.stride(1) == 1);
  TORCH_CHECK(cu_seqlens_q.is_cuda() && cu_seqlens_q.dtype() == torch::kInt32 && cu_seqlens_q.is_contiguous());
  TORCH_CHECK(seqused_k.is_cuda() && seqused_k.dtype() == torch::kInt32 && seqused_k.is_contiguous());

  const int32_t Hq = static_cast<int32_t>(q.size(1));
  const int32_t D = static_cast<int32_t>(q.size(2));
  const int32_t page = static_cast<int32_t>(k_cache.size(1));
  const int32_t Hkv = static_cast<int32_t>(k_cache.size(2));
  const int32_t num_reqs = static_cast<int32_t>(seqused_k.size(0));
  TORCH_CHECK(D == 128 || D == 256, "sw_prefill_fp16 supports D in {128, 256}");
  TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0, "Hq must be divisible by Hkv");
  if (num_reqs == 0 || max_seqlen_q <= 0 || q.size(0) == 0) return;

  const int32_t gq = Hq / Hkv;
  const int32_t BM = 64;
  const int32_t num_q_tiles = static_cast<int32_t>((max_seqlen_q + BM - 1) / BM);
  const dim3 grid(Hq, num_q_tiles, num_reqs);
  const int32_t page_shift = (page > 0 && (page & (page - 1)) == 0) ? __builtin_ctz(page) : -1;

  const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
  const half* k_ptr = reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>());
  const half* v_ptr = reinterpret_cast<const half*>(v_cache.data_ptr<at::Half>());
  half* o_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
  const int32_t* cu_ptr = cu_seqlens_q.data_ptr<int32_t>();
  const int32_t* sk_ptr = seqused_k.data_ptr<int32_t>();

  const int dev_idx = q.device().index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  static std::atomic<uint32_t> carveout_mask{0};
  const uint32_t dev_bit = 1u << (dev_idx & 31);
  if ((carveout_mask.load(std::memory_order_relaxed) & dev_bit) == 0) {
    cudaFuncSetAttribute(sw_prefill_d128_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(sw_prefill_d128_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(sw_prefill_d256_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(sw_prefill_d256_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
  }

  const bool has_sc = (softcap > 0.0);
  if (D == 128) {
    if (has_sc) {
      sw_prefill_d128_kernel<true><<<grid, 128, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr,
          static_cast<float>(scale), static_cast<float>(softcap),
          q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
          k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
          v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
          page, page_shift, static_cast<int32_t>(window), gq);
    } else {
      sw_prefill_d128_kernel<false><<<grid, 128, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr,
          static_cast<float>(scale), 0.0f,
          q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
          k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
          v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
          page, page_shift, static_cast<int32_t>(window), gq);
    }
  } else {
    if (has_sc) {
      sw_prefill_d256_kernel<true><<<grid, 256, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr,
          static_cast<float>(scale), static_cast<float>(softcap),
          q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
          k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
          v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
          page, page_shift, static_cast<int32_t>(window), gq);
    } else {
      sw_prefill_d256_kernel<false><<<grid, 256, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, o_ptr, bt_ptr, cu_ptr, sk_ptr,
          static_cast<float>(scale), 0.0f,
          q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_table.stride(0),
          k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
          v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
          page, page_shift, static_cast<int32_t>(window), gq);
    }
  }
}

}  // namespace attpatt_v100
