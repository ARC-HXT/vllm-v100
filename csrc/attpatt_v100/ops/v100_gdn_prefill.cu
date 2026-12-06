// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Volta HMMA.884 WMMA 2-Kernel Fused GDN Chunked Prefill V3
// (K=128, V=128, BT=64, FP16 I/O, strict FP32 state/accum).
//
// Replaces all 5 Triton FLA kernels in flash_linear_attention/ops/chunk.py on SM70 with 2 kernels:
//   1. gdn_kkt_wu_qk_kernel (128 threads, dim3(B*H, NT) L2-grouped):
//      loads K once -> WMMA K@K^T -> 4-warp exact FP32 16x16 diag inv + WMMA block-tri merge ->
//      WMMA causal Q@K^T -> looped WMMA w, u (compact I-cache, <= 44 KiB SMEM, 2 CTAs/SM).
//   2. gdn_fused_h_o_kernel (256 threads = 8 warps, BV=64, dim3(2, N*H)):
//      register-resident FP32 state h_acc[2][2] (32 regs/thread) with fused chunk_h + chunk_o
//      (zero h_buf and zero v_new HBM roundtrips, half the w/q/k/Aqk reads, 16 warps/SM).
// Strict IEEE math (expf, FP32 accum, RTNE downcasts), <= 45 KiB SMEM, 0 register spills.
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <atomic>
#include <stdint.h>

namespace attpatt_v100 {

using namespace nvcuda;

// ---------------------------------------------------------------------------
// Kernel 1: Fused K@K^T + WMMA block-triangular inv + causal Q@K^T + w, u
// Grid: dim3(B * H, NT) — groups heads sharing Hg on the same chunk for L2 reuse!
// Block: 128 threads (WM=2, WN=2)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2) gdn_kkt_wu_qk_kernel(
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
  constexpr int KDIM = 128;
  constexpr int KPAD = 136;
  constexpr int APAD = 68;
  constexpr int AIPAD = 72;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  const int i_bh = blockIdx.x;
  const int i_t_global = blockIdx.y;
  const int i_b = i_bh / H;
  const int i_h = i_bh - i_b * H;
  const int i_hg = i_h / (H / Hg);

  int bos, seq_T, local_t;
  if (cu_seqlens != nullptr) {
    const int i_n = chunk_indices[i_t_global * 2];
    local_t = chunk_indices[i_t_global * 2 + 1];
    bos = cu_seqlens[i_n];
    seq_T = cu_seqlens[i_n + 1] - bos;
  } else {
    local_t = i_t_global;
    bos = i_b * T_total;
    seq_T = T_total;
  }
  const int t0 = local_t * BT;
  const int valid_t = min(BT, seq_T - t0);
  if (valid_t <= 0) return;

  __shared__ __align__(16) half sK[BT][KPAD];    // 17,408 B
  __shared__ __align__(16) half sAi[BT][AIPAD];  //  9,216 B
  __shared__ __align__(16) union {
    half Q[BT][KPAD];                            // 17,408 B
    float A[BT][APAD];                           // 17,408 B
  } sm1;                                         // Total = 44,032 B
  __shared__ float s_beta[BT];
  __shared__ float s_g[BT];
  __shared__ float s_eg[BT];
  __shared__ float s_emg[BT];
  __shared__ float s_bg[BT];
  __shared__ int s_fast_exp;

  const int64_t hg_stride_u4 = static_cast<int64_t>(Hg) * (KDIM / 8);
  const int64_t h_stride_u4 = static_cast<int64_t>(H) * (KDIM / 8);

  // 1. Load K[64, 128] once into sK, plus g, beta
  const uint4* k_base = reinterpret_cast<const uint4*>(k) +
      (static_cast<int64_t>(bos + t0) * Hg + i_hg) * (KDIM / 8);
  for (int it = 0; it < 8; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 4;
    const int c = idx & 15;
    const uint4 val = (r < valid_t) ? __ldg(k_base + static_cast<int64_t>(r) * hg_stride_u4 + c)
                                    : make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(&sK[r][c * 8])[0] = val;
  }
  if (tid < BT) {
    const int64_t off = static_cast<int64_t>(bos + t0 + tid) * H + i_h;
    const float gv = (tid < valid_t) ? __ldg(g + off) : 0.0f;
    const float bv = (tid < valid_t) ? __ldg(beta + off) : 0.0f;
    s_g[tid] = gv;
    s_beta[tid] = bv;
    s_bg[tid] = bv * expf(gv);
  }
  __syncthreads();

  if (warp == 0) {
    float g0 = (lane < valid_t) ? s_g[lane] : s_g[0];
    float g1 = (lane + 32 < valid_t) ? s_g[lane + 32] : s_g[0];
    float gmn = fminf(g0, g1);
    float gmx = fmaxf(g0, g1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      gmn = fminf(gmn, __shfl_xor_sync(0xffffffffu, gmn, o));
      gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
    }
    const float span = gmx - gmn;
    const float mid = 0.5f * (gmx + gmn);
    if (lane == 0) s_fast_exp = (span <= 140.0f) ? 1 : 0;
    if (span <= 140.0f) {
      s_eg[lane] = expf(s_g[lane] - mid);
      s_emg[lane] = expf(mid - s_g[lane]);
      s_eg[lane + 32] = expf(s_g[lane + 32] - mid);
      s_emg[lane + 32] = expf(mid - s_g[lane + 32]);
    }
  }

  // 2. WMMA K @ K^T [64, 64]
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  for (int ks = 0; ks < 8; ++ks) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[2];
    wmma::load_matrix_sync(fa[0], &sK[(wm * 2) * 16][ks * 16], KPAD);
    wmma::load_matrix_sync(fa[1], &sK[(wm * 2 + 1) * 16][ks * 16], KPAD);
    wmma::load_matrix_sync(fb[0], &sK[(wn * 2) * 16][ks * 16], KPAD);
    wmma::load_matrix_sync(fb[1], &sK[(wn * 2 + 1) * 16][ks * 16], KPAD);
    wmma::mma_sync(acc[0][0], fa[0], fb[0], acc[0][0]);
    wmma::mma_sync(acc[0][1], fa[0], fb[1], acc[0][1]);
    wmma::mma_sync(acc[1][0], fa[1], fb[0], acc[1][0]);
    wmma::mma_sync(acc[1][1], fa[1], fb[1], acc[1][1]);
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      wmma::store_matrix_sync(&sm1.A[(wm * 2 + i) * 16][(wn * 2 + j) * 16], acc[i][j], APAD, wmma::mem_row_major);
  __syncthreads();

  const bool fast_exp = (s_fast_exp != 0);
  for (int idx = tid; idx < BT * BT; idx += 128) {
    const int r = idx >> 6;
    const int c = idx & 63;
    if (r > c && r < valid_t && c < valid_t) {
      const float e = fast_exp ? (s_eg[r] * s_emg[c]) : expf(s_g[r] - s_g[c]);
      sm1.A[r][c] = sm1.A[r][c] * s_beta[r] * e;
    } else if (r == c) {
      sm1.A[r][c] = 1.0f;
    } else {
      sm1.A[r][c] = 0.0f;
    }
  }
  __syncthreads();

  // 3. Fast 4-Warp Exact FP32 16x16 Diag Inversion + WMMA Block-Triangular Merge (64x64)
  // Step 3a: All 4 warps invert their 16x16 diagonal blocks M_ww in exact IEEE FP32
  {
    const int base = warp * 16;
    const int c = lane & 15;
    const bool active = (lane < 16);
    for (int r = 1; r < 16; ++r) {
      float val = 0.0f;
      if (active && c < r) {
        float sum = sm1.A[base + r][base + c];
        for (int m = c + 1; m < r; ++m) {
          sum = fmaf(sm1.A[base + r][base + m], sm1.A[base + m][base + c], sum);
        }
        val = -sum;
      }
      __syncwarp();
      if (active && c < r) sm1.A[base + r][base + c] = val;
      __syncwarp();
    }
  }
  __syncthreads();

  // Copy M (off-diag blocks) and D_w (16x16 diag inverses) into sAi (FP16) for WMMA merge!
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 3;
    const int vc = idx & 7;
    const int c0 = vc * 8;
    const float* src = &sm1.A[r][c0];
    uint4 pack;
    half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
    for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
    reinterpret_cast<uint4*>(&sAi[r][c0])[0] = pack;
  }
  __syncthreads();

  // Step 3b: WMMA 16x16 off-diagonal merge:
  //   warp 0: T_10 = M_10 @ D_0 -> sm1.A[0..15][32..47], then I_10 = -D_1 @ T_10 -> sAi[16..31][0..15]
  //   warp 1: T_32 = M_32 @ D_2 -> sm1.A[0..15][48..63], then I_32 = -D_3 @ T_32 -> sAi[48..63][32..47]
  if (warp < 2) {
    const int b_col = warp * 32;
    const int b_row = b_col + 16;
    const int scr_c = 32 + warp * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    wmma::load_matrix_sync(fa, &sAi[b_row][b_col], AIPAD);
    wmma::load_matrix_sync(fb, &sAi[b_col][b_col], AIPAD);
    wmma::mma_sync(fc, fa, fb, fc);
    wmma::store_matrix_sync(&sm1.A[0][scr_c], fc, APAD, wmma::mem_row_major);
  }
  __syncthreads();
  // Convert T_10, T_32 to FP16 in upper-right of sAi[0..15][32..63]
  if (tid < 64) {
    const int r = tid >> 2;
    const int vc = tid & 3;  // 0..3 -> 32 cols = cols 32..63
    const float* src = &sm1.A[r][32 + vc * 8];
    uint4 pack;
    half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
    for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(-src[2 * e], -src[2 * e + 1]);
    reinterpret_cast<uint4*>(&sAi[r][32 + vc * 8])[0] = pack;
  }
  __syncthreads();
  if (warp < 2) {
    const int b_col = warp * 32;
    const int b_row = b_col + 16;
    const int scr_c = 32 + warp * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    wmma::load_matrix_sync(fa, &sAi[b_row][b_row], AIPAD);
    wmma::load_matrix_sync(fb, &sAi[0][scr_c], AIPAD);
    wmma::mma_sync(fc, fa, fb, fc);
    wmma::store_matrix_sync(&sm1.A[b_row][b_col], fc, APAD, wmma::mem_row_major);
  }
  __syncthreads();
  // Write I_10 -> sAi[16..31][0..15] and I_32 -> sAi[48..63][32..47]
  if (tid < 64) {
    const int pair = tid >> 5;
    const int l = tid & 31;
    const int r = pair * 32 + 16 + (l >> 1);
    const int c0 = pair * 32 + (l & 1) * 8;
    const float* src = &sm1.A[r][c0];
    uint4 pack;
    half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
    for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
    reinterpret_cast<uint4*>(&sAi[r][c0])[0] = pack;
  }
  __syncthreads();

  // Step 3c: All 4 warps WMMA 32x32 bottom-left merge:
  //   T = M_B10 @ B_0 -> sm1.A[0..31][32..63] -> negated FP16 sAi[0..31][32..63]
  //   I_B10 = B_1 @ (-T) -> sm1.A[32..63][0..31] -> FP16 sAi[32..63][0..31]
  {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
      wmma::load_matrix_sync(fa, &sAi[32 + wm * 16][ks * 16], AIPAD);
      wmma::load_matrix_sync(fb, &sAi[ks * 16][wn * 16], AIPAD);
      wmma::mma_sync(fc, fa, fb, fc);
    }
    wmma::store_matrix_sync(&sm1.A[wm * 16][32 + wn * 16], fc, APAD, wmma::mem_row_major);
  }
  __syncthreads();
  {
    const int r = tid >> 2;  // 0..31
    const int vc = tid & 3;  // 0..3 -> 32 cols
    const float* src = &sm1.A[r][32 + vc * 8];
    uint4 pack;
    half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
    for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(-src[2 * e], -src[2 * e + 1]);
    reinterpret_cast<uint4*>(&sAi[r][32 + vc * 8])[0] = pack;
  }
  __syncthreads();
  {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
      wmma::load_matrix_sync(fa, &sAi[32 + wm * 16][32 + ks * 16], AIPAD);
      wmma::load_matrix_sync(fb, &sAi[ks * 16][32 + wn * 16], AIPAD);
      wmma::mma_sync(fc, fa, fb, fc);
    }
    wmma::store_matrix_sync(&sm1.A[32 + wm * 16][wn * 16], fc, APAD, wmma::mem_row_major);
  }
  __syncthreads();
  // Write I_B10 -> sAi[32..63][0..31] AND zero upper-right scratch sAi[0..31][32..63] + out-of-bounds rows!
  {
    const int r = tid >> 2;  // 0..31
    const int vc = tid & 3;
    reinterpret_cast<uint4*>(&sAi[r][32 + vc * 8])[0] = make_uint4(0, 0, 0, 0);
    uint4 pack = make_uint4(0, 0, 0, 0);
    if (32 + r < valid_t) {
      const float* src = &sm1.A[32 + r][vc * 8];
      half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
      for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
    }
    reinterpret_cast<uint4*>(&sAi[32 + r][vc * 8])[0] = pack;
  }
  if (valid_t < BT) {
    __syncthreads();
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 3;
      const int vc = idx & 7;
      if (r >= valid_t) reinterpret_cast<uint4*>(&sAi[r][vc * 8])[0] = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  // 4. Load Q[64, 128] into sm1.Q, compute causal Aqk = tril(Q @ K^T * exp(g[r] - g[c])) -> HBM
  const uint4* q_base = reinterpret_cast<const uint4*>(q) +
      (static_cast<int64_t>(bos + t0) * Hg + i_hg) * (KDIM / 8);
  for (int it = 0; it < 8; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 4;
    const int c = idx & 15;
    const uint4 val = (r < valid_t) ? __ldg(q_base + static_cast<int64_t>(r) * hg_stride_u4 + c)
                                    : make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(&sm1.Q[r][c * 8])[0] = val;
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  for (int ks = 0; ks < 8; ++ks) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[2];
    wmma::load_matrix_sync(fa[0], &sm1.Q[(wm * 2) * 16][ks * 16], KPAD);
    wmma::load_matrix_sync(fa[1], &sm1.Q[(wm * 2 + 1) * 16][ks * 16], KPAD);
    wmma::load_matrix_sync(fb[0], &sK[(wn * 2) * 16][ks * 16], KPAD);
    wmma::load_matrix_sync(fb[1], &sK[(wn * 2 + 1) * 16][ks * 16], KPAD);
    wmma::mma_sync(acc[0][0], fa[0], fb[0], acc[0][0]);
    wmma::mma_sync(acc[0][1], fa[0], fb[1], acc[0][1]);
    wmma::mma_sync(acc[1][0], fa[1], fb[0], acc[1][0]);
    wmma::mma_sync(acc[1][1], fa[1], fb[1], acc[1][1]);
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      wmma::store_matrix_sync(&sm1.A[(wm * 2 + i) * 16][(wn * 2 + j) * 16], acc[i][j], APAD, wmma::mem_row_major);
  __syncthreads();

  const int64_t aqk_stride_u4 = static_cast<int64_t>(H) * (BT / 8);
  uint4* aqk_base = reinterpret_cast<uint4*>(Aqk_out) +
      (static_cast<int64_t>(bos + t0) * H + i_h) * (BT / 8);
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 3;
    const int vc = idx & 7;
    if (r < valid_t) {
      const int c0 = vc * 8;
      uint4 pack = make_uint4(0, 0, 0, 0);
      if (c0 <= r) {
        const float* src = &sm1.A[r][c0];
        const float gr = s_g[r];
        const float egr = s_eg[r];
        half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ca = c0 + 2 * e;
          const int cb = ca + 1;
          float va = 0.0f, vb = 0.0f;
          if (ca <= r) va = src[2 * e] * (fast_exp ? (egr * s_emg[ca]) : expf(gr - s_g[ca]));
          if (cb <= r) vb = src[2 * e + 1] * (fast_exp ? (egr * s_emg[cb]) : expf(gr - s_g[cb]));
          h2[e] = __floats2half2_rn(va, vb);
        }
      }
      aqk_base[static_cast<int64_t>(r) * aqk_stride_u4 + vc] = pack;
    }
  }
  __syncthreads();

  // 5. Looped pass 0 (w = Ai @ K*bg) and pass 1 (u = Ai @ V*beta) — compact I-cache!
  const uint4* v_base = reinterpret_cast<const uint4*>(v) + (static_cast<int64_t>(bos + t0) * H + i_h) * (KDIM / 8);
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 0) {
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 4;
        const int vc = idx & 15;
        if (r < valid_t) {
          uint4 raw = reinterpret_cast<uint4*>(&sK[r][vc * 8])[0];
          const float sc = s_bg[r];
          half2* h2 = reinterpret_cast<half2*>(&raw);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(h2[e]);
            h2[e] = __floats2half2_rn(f.x * sc, f.y * sc);
          }
          reinterpret_cast<uint4*>(&sK[r][vc * 8])[0] = raw;
        }
      }
    } else {
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 4;
        const int vc = idx & 15;
        uint4 pack = make_uint4(0, 0, 0, 0);
        if (r < valid_t) {
          const uint4 raw = __ldg(v_base + static_cast<int64_t>(r) * h_stride_u4 + vc);
          const float sc = s_beta[r];
          const half2* ih = reinterpret_cast<const half2*>(&raw);
          half2* oh = reinterpret_cast<half2*>(&pack);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 f = __half22float2(ih[e]);
            oh[e] = __floats2half2_rn(f.x * sc, f.y * sc);
          }
        }
        reinterpret_cast<uint4*>(&sK[r][vc * 8])[0] = pack;
      }
    }
    __syncthreads();

    uint4* dst_base = reinterpret_cast<uint4*>((pass == 0) ? w_out : u_out) +
        (static_cast<int64_t>(bos + t0) * H + i_h) * (KDIM / 8);

    // Two 64-col halves (saves half the accumulator regs -> stays <= 128 regs!)
    for (int col_half = 0; col_half < 2; ++col_half) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

      for (int ks = 0; ks < 4; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb[2];
        wmma::load_matrix_sync(fa[0], &sAi[(wm * 2) * 16][ks * 16], AIPAD);
        wmma::load_matrix_sync(fa[1], &sAi[(wm * 2 + 1) * 16][ks * 16], AIPAD);
        wmma::load_matrix_sync(fb[0], &sK[ks * 16][col_half * 64 + (wn * 2) * 16], KPAD);
        wmma::load_matrix_sync(fb[1], &sK[ks * 16][col_half * 64 + (wn * 2 + 1) * 16], KPAD);
        wmma::mma_sync(acc[0][0], fa[0], fb[0], acc[0][0]);
        wmma::mma_sync(acc[0][1], fa[0], fb[1], acc[0][1]);
        wmma::mma_sync(acc[1][0], fa[1], fb[0], acc[1][0]);
        wmma::mma_sync(acc[1][1], fa[1], fb[1], acc[1][1]);
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
          wmma::store_matrix_sync(&sm1.A[(wm * 2 + i) * 16][(wn * 2 + j) * 16], acc[i][j], APAD, wmma::mem_row_major);
      __syncthreads();
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 3;
        const int vc = idx & 7;
        if (r < valid_t) {
          const float* src = &sm1.A[r][vc * 8];
          uint4 pack;
          half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
          for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
          dst_base[static_cast<int64_t>(r) * h_stride_u4 + col_half * 8 + vc] = pack;
        }
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused WMMA chunk_h + chunk_o (BV=64, 256 threads = 8 warps, 2 CTAs/SM!)
// Grid: dim3(2, N * H) -> HALF the w/q/k/Aqk reads vs BV=32, 16 warps/SM!
// SMEM: 44.3 KiB -> 2 CTAs/SM on V100 96 KiB SMEM, ~115 regs, ZERO h_buf & v_new HBM!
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
  constexpr int KPAD = 136;
  constexpr int VPAD = 72;
  constexpr int CPAD = 68;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..7
  // State h_acc layout (2 V-rows x 4 K-cols):
  const int w_v = warp >> 2;  // 0..1 (32 V-rows each)
  const int w_k = warp & 3;   // 0..3 (32 K-cols each)

  const int i_v = blockIdx.x;  // 0 or 1
  const int v0 = i_v * BV;
  const int i_nh = blockIdx.y;
  const int i_n = i_nh / H;
  const int i_h = i_nh - i_n * H;
  const int i_hg = i_h / (H / Hg);

  int bos, seq_T, NT_seq;
  if (cu_seqlens != nullptr) {
    bos = cu_seqlens[i_n];
    seq_T = cu_seqlens[i_n + 1] - bos;
    NT_seq = (seq_T + BT - 1) / BT;
  } else {
    bos = i_n * T_total;
    seq_T = T_total;
    NT_seq = (seq_T + BT - 1) / BT;
  }

  __shared__ __align__(16) union {
    half H_tile[BV][KPAD];    // 17,408 B
    half A_tile[BT][VPAD];    //  9,216 B
  } sm0;
  __shared__ __align__(16) half sV[BT][VPAD];  // 9,216 B
  __shared__ __align__(16) union {
    half X[BT][KPAD];         // 17,408 B (loads w, q, k)
    float C[BT][CPAD];        // 17,408 B (64x64 float transfer)
  } sm1;                      // Total = 44,032 B
  __shared__ float s_eg[BT];
  __shared__ float s_edec[BT];

  // Register-resident FP32 state h_acc[2][2]: warp owns V=(w_v*32 + i*16), K=(w_k*32 + j*16) -> 32 regs!
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> h_acc[2][2];
  if (h0 != nullptr) {
    const float4* h0_base = reinterpret_cast<const float4*>(
        h0 + (static_cast<int64_t>(i_nh) * 128 + v0) * KDIM);
    for (int kh = 0; kh < 2; ++kh) {
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 4;   // 0..63
        const int vc = idx & 15;  // 0..15 (4 floats = 64 cols)
        reinterpret_cast<float4*>(&sm1.C[r][vc * 4])[0] =
            __ldg(h0_base + static_cast<int64_t>(r) * (KDIM / 4) + kh * 16 + vc);
      }
      __syncthreads();
      if ((w_k >> 1) == kh) {
        const int j_base = (w_k & 1) * 32;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            wmma::load_matrix_sync(h_acc[i][j], &sm1.C[(w_v * 2 + i) * 16][j_base + j * 16], CPAD, wmma::mem_row_major);
      }
      __syncthreads();
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) wmma::fill_fragment(h_acc[i][j], 0.0f);
  }

  const int32_t h_s16 = H << 4;
  const int32_t hg_s16 = Hg << 4;
  const int32_t h_s8 = H << 3;

  for (int i_t = 0; i_t < NT_seq; ++i_t) {
    const int t0 = i_t * BT;
    const int valid_t = min(BT, seq_T - t0);
    const int last_idx = t0 + valid_t - 1;
    const int64_t tok_base = static_cast<int64_t>(bos + t0);

    // Step 1: Convert register FP32 h_acc[64, 128] -> sm0.H_tile[64, 136] FP16 (2 halves, ZERO HBM!)
    for (int kh = 0; kh < 2; ++kh) {
      if ((w_k >> 1) == kh) {
        const int j_base = (w_k & 1) * 32;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&sm1.C[(w_v * 2 + i) * 16][j_base + j * 16], h_acc[i][j], CPAD, wmma::mem_row_major);
      }
      __syncthreads();
#pragma unroll 1
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 3;
        const int vc = idx & 7;
        const float* src = &sm1.C[r][vc * 8];
        uint4 pack;
        half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
        for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e], src[2 * e + 1]);
        reinterpret_cast<uint4*>(&sm0.H_tile[r][(kh * 8 + vc) * 8])[0] = pack;
      }
      __syncthreads();
    }
    const float g_last = __ldg(g + static_cast<int64_t>(bos + last_idx) * H + i_h);
    if (tid < BT) {
      const float gv = (tid < valid_t) ? __ldg(g + (tok_base + tid) * H + i_h) : 0.0f;
      s_eg[tid] = (tid < valid_t) ? expf(gv) : 0.0f;
      s_edec[tid] = (tid < valid_t) ? expf(g_last - gv) : 0.0f;
    }

    // Step 2: Load w[64, 128] -> sm1.X, compute vp[64, 64] = w @ H_tile^T
    {
      const uint4* w_base = reinterpret_cast<const uint4*>(w) + (tok_base * H + i_h) * 16;
#pragma unroll 2
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 4;
        const int c = idx & 15;
        const uint4 val = (r < valid_t) ? __ldg(w_base + static_cast<int64_t>(r) * h_s16 + c)
                                        : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&sm1.X[r][c * 8])[0] = val;
      }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oa[2];
    wmma::fill_fragment(oa[0], 0.0f);
    wmma::fill_fragment(oa[1], 0.0f);
    {
      const int w_t = warp >> 1;
      const int w_c = warp & 1;
#pragma unroll 2
      for (int ks = 0; ks < 8; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &sm1.X[w_t * 16][ks * 16], KPAD);
        wmma::load_matrix_sync(fb, &sm0.H_tile[w_c * 32][ks * 16], KPAD);
        wmma::mma_sync(oa[0], fa, fb, oa[0]);
        wmma::load_matrix_sync(fb, &sm0.H_tile[w_c * 32 + 16][ks * 16], KPAD);
        wmma::mma_sync(oa[1], fa, fb, oa[1]);
      }
      __syncthreads();
      wmma::store_matrix_sync(&sm1.C[w_t * 16][w_c * 32], oa[0], CPAD, wmma::mem_row_major);
      wmma::store_matrix_sync(&sm1.C[w_t * 16][w_c * 32 + 16], oa[1], CPAD, wmma::mem_row_major);
    }
    __syncthreads();

    // Step 3: Compute v_new = u - vp -> sV[64, 72] FP16
    {
      const uint4* u_base = reinterpret_cast<const uint4*>(u) + (tok_base * H + i_h) * 16 + (v0 / 8);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 3;
        const int vc = idx & 7;
        uint4 pack = make_uint4(0, 0, 0, 0);
        if (r < valid_t) {
          const uint4 u_raw = __ldg(u_base + static_cast<int64_t>(r) * h_s16 + vc);
          const half2* uh = reinterpret_cast<const half2*>(&u_raw);
          const float* vps = &sm1.C[r][vc * 8];
          half2* vnh = reinterpret_cast<half2*>(&pack);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 uf = __half22float2(uh[e]);
            vnh[e] = __floats2half2_rn(uf.x - vps[2 * e], uf.y - vps[2 * e + 1]);
          }
        }
        reinterpret_cast<uint4*>(&sV[r][vc * 8])[0] = pack;
      }
    }
    __syncthreads();

    // Step 4: Load q[64, 128] -> sm1.X, compute o_inter[64, 64] = q @ H_tile^T
    {
      const uint4* q_base = reinterpret_cast<const uint4*>(q) + (tok_base * Hg + i_hg) * 16;
#pragma unroll 2
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 4;
        const int c = idx & 15;
        const uint4 val = (r < valid_t) ? __ldg(q_base + static_cast<int64_t>(r) * hg_s16 + c)
                                        : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&sm1.X[r][c * 8])[0] = val;
      }
    }
    __syncthreads();

    wmma::fill_fragment(oa[0], 0.0f);
    wmma::fill_fragment(oa[1], 0.0f);
    {
      const int w_t = warp >> 1;
      const int w_c = warp & 1;
#pragma unroll 2
      for (int ks = 0; ks < 8; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &sm1.X[w_t * 16][ks * 16], KPAD);
        wmma::load_matrix_sync(fb, &sm0.H_tile[w_c * 32][ks * 16], KPAD);
        wmma::mma_sync(oa[0], fa, fb, oa[0]);
        wmma::load_matrix_sync(fb, &sm0.H_tile[w_c * 32 + 16][ks * 16], KPAD);
        wmma::mma_sync(oa[1], fa, fb, oa[1]);
      }

      const int lane = tid & 31;
      const int r_wmma0 = w_t * 16 + (((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1));
      const float eg0 = s_eg[r_wmma0];
      const float eg1 = s_eg[r_wmma0 + 2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        oa[p].x[0] *= eg0; oa[p].x[1] *= eg0; oa[p].x[4] *= eg0; oa[p].x[5] *= eg0;
        oa[p].x[2] *= eg1; oa[p].x[3] *= eg1; oa[p].x[6] *= eg1; oa[p].x[7] *= eg1;
      }
    }
    __syncthreads();

    // Load Aqk -> sm0.A_tile (H_tile is done!) and accumulate oa += Aqk @ sV directly
    {
      const uint4* aqk_base = reinterpret_cast<const uint4*>(Aqk) + (tok_base * H + i_h) * 8;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 3;
        const int vc = idx & 7;
        const uint4 av = (r < valid_t) ? __ldg(aqk_base + static_cast<int64_t>(r) * h_s8 + vc)
                                       : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&sm0.A_tile[r][vc * 8])[0] = av;
      }
    }
    __syncthreads();

    {
      const int w_t = warp >> 1;
      const int w_c = warp & 1;
#pragma unroll 2
      for (int ks = 0; ks < 4; ++ks) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
        wmma::load_matrix_sync(fa, &sm0.A_tile[w_t * 16][ks * 16], VPAD);
        wmma::load_matrix_sync(fb, &sV[ks * 16][w_c * 32], VPAD);
        wmma::mma_sync(oa[0], fa, fb, oa[0]);
        wmma::load_matrix_sync(fb, &sV[ks * 16][w_c * 32 + 16], VPAD);
        wmma::mma_sync(oa[1], fa, fb, oa[1]);
      }
      __syncthreads();
      wmma::store_matrix_sync(&sm1.C[w_t * 16][w_c * 32], oa[0], CPAD, wmma::mem_row_major);
      wmma::store_matrix_sync(&sm1.C[w_t * 16][w_c * 32 + 16], oa[1], CPAD, wmma::mem_row_major);
    }
    __syncthreads();

    {
      uint4* o_base = reinterpret_cast<uint4*>(out) + (tok_base * H + i_h) * 16 + (v0 / 8);
#pragma unroll 1
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 3;
        const int vc = idx & 7;
        if (r < valid_t) {
          const float* src = &sm1.C[r][vc * 8];
          uint4 pack;
          half2* h2 = reinterpret_cast<half2*>(&pack);
#pragma unroll
          for (int e = 0; e < 4; ++e) h2[e] = __floats2half2_rn(src[2 * e] * scale, src[2 * e + 1] * scale);
          o_base[static_cast<int64_t>(r) * h_s16 + vc] = pack;
        }
      }
    }

    // Step 6: Decay sV in-place using precomputed s_edec[r], decay h_acc, load k -> h_acc += V_dec^T @ k
    const float decay_last = expf(g_last);
#pragma unroll 1
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 3;
      const int vc = idx & 7;
      if (r < valid_t) {
        uint4 raw = reinterpret_cast<uint4*>(&sV[r][vc * 8])[0];
        const float sc = s_edec[r];
        half2* h2 = reinterpret_cast<half2*>(&raw);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 vf = __half22float2(h2[e]);
          h2[e] = __floats2half2_rn(vf.x * sc, vf.y * sc);
        }
        reinterpret_cast<uint4*>(&sV[r][vc * 8])[0] = raw;
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < h_acc[i][j].num_elements; ++e) h_acc[i][j].x[e] *= decay_last;
    __syncthreads();

    {
      const uint4* k_base = reinterpret_cast<const uint4*>(k) + (tok_base * Hg + i_hg) * 16;
#pragma unroll 2
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 4;
        const int c = idx & 15;
        const uint4 val = (r < valid_t) ? __ldg(k_base + static_cast<int64_t>(r) * hg_s16 + c)
                                        : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&sm1.X[r][c * 8])[0] = val;
      }
    }
    __syncthreads();

#pragma unroll 2
    for (int ks = 0; ks < 4; ++ks) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> fa[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
      wmma::load_matrix_sync(fa[0], &sV[ks * 16][w_v * 32], VPAD);
      wmma::load_matrix_sync(fa[1], &sV[ks * 16][w_v * 32 + 16], VPAD);
      wmma::load_matrix_sync(fb, &sm1.X[ks * 16][(w_k * 2) * 16], KPAD);
      wmma::mma_sync(h_acc[0][0], fa[0], fb, h_acc[0][0]);
      wmma::mma_sync(h_acc[1][0], fa[1], fb, h_acc[1][0]);
      wmma::load_matrix_sync(fb, &sm1.X[ks * 16][(w_k * 2 + 1) * 16], KPAD);
      wmma::mma_sync(h_acc[0][1], fa[0], fb, h_acc[0][1]);
      wmma::mma_sync(h_acc[1][1], fa[1], fb, h_acc[1][1]);
    }
    __syncthreads();
  }

  // Epilogue: store final FP32 state [N, H, V=128, K=128]
  if (ht != nullptr) {
    float4* ht4 = reinterpret_cast<float4*>(ht + (static_cast<int64_t>(i_nh) * 128 + v0) * KDIM);
    for (int kh = 0; kh < 2; ++kh) {
      if ((w_k >> 1) == kh) {
        const int j_base = (w_k & 1) * 32;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&sm1.C[(w_v * 2 + i) * 16][j_base + j * 16], h_acc[i][j], CPAD, wmma::mem_row_major);
      }
      __syncthreads();
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 4;
        const int vc = idx & 15;
        ht4[static_cast<int64_t>(r) * (KDIM / 4) + kh * 16 + vc] =
            reinterpret_cast<const float4*>(&sm1.C[r][vc * 4])[0];
      }
      __syncthreads();
    }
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

  auto opts_f16 = q.options();
  at::Tensor w = at::empty({B, T, H, 128}, opts_f16);
  at::Tensor u = at::empty({B, T, H, 128}, opts_f16);
  at::Tensor Aqk = at::empty({B, T, H, 64}, opts_f16);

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
  half* w_ptr = reinterpret_cast<half*>(w.data_ptr<at::Half>());
  half* u_ptr = reinterpret_cast<half*>(u.data_ptr<at::Half>());
  half* aqk_ptr = reinterpret_cast<half*>(Aqk.data_ptr<at::Half>());
  half* o_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

  gdn_kkt_wu_qk_kernel<<<dim3(B * H, NT), 128, 0, stream>>>(
      q_ptr, k_ptr, v_ptr, b_ptr, g_ptr, w_ptr, u_ptr, aqk_ptr, cu_ptr, ci_ptr, T, H, Hg);
  gdn_fused_h_o_kernel<<<dim3(2, N * H), 256, 0, stream>>>(
      q_ptr, k_ptr, w_ptr, u_ptr, aqk_ptr, g_ptr, h0_ptr, o_ptr, ht_ptr, cu_ptr,
      static_cast<float>(scale), T, H, Hg);
}

}  // namespace attpatt_v100
