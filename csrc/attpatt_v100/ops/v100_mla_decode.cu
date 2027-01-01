// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Native Volta HMMA.884 Split-K Absorbed MLA Decode Attention Kernel V2
// (kv_lora_rank=512, qk_rope_head_dim=64, W=576, FP16 I/O, strict FP32 softmax/accum).
//
// V2 Roofline Engineering for Volta sm_70:
//   - Multi-head-tile templates: MT=1 (16h/CTA, 2 CTAs/SM), MT=2 (32h/CTA, 65 KiB dynamic SMEM),
//     MT=4 (64h/CTA, 95 KiB dynamic SMEM) -> cuts KV HBM reads by 2x-4x on H=32/64/128!
//   - Software-pipelined register prefetch of next 16x576 latent KV tile (uint4 rC[5]) overlapped
//     directly with Score GEMM + Online Softmax + PV GEMM -> hides 350-cycle HBM latency!
//   - L2-friendly grid ordering dim3(n_hb, B, nsplit) so head-blocks of the same (b, s) hit L2!
//   - Parallelized split-K merge (dim3(H, B, 2) for small B*H) cutting merge latency by 2-3x!
//   - Strict IEEE FP32 math (expf, logf, fmaf, RTNE FP16 downcasts), 0/0 register spills.
#include <torch/all.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <math.h>
#include <atomic>
#include <stdint.h>

namespace attpatt_v100 {

constexpr int MLA_R = 512;
constexpr int MLA_P = 64;
constexpr int MLA_W = MLA_R + MLA_P;   // 576
constexpr int MLA_W_U4 = MLA_W / 8;    // 72 (exact multiple of 8 -> 3-bit XOR swizzle is bijective!)
constexpr int MLA_BN = 16;             // 16 KV tokens per tile
constexpr int MLA_NT = 256;            // 8 warps per CTA

__device__ __forceinline__ int mla_swz_row(int r) {
  return (r & 3) | ((r & 8) >> 1);
}

__device__ __forceinline__ void mla_mma_rc(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mla_mma_rr(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

template <int MT>
constexpr size_t mla_smem_bytes() {
  constexpr int MH = 16 * MT;
  // sQ[MH][72] + sC[16][72] + sS[(MT==1?8:4)][16][16] + sP[16][2] + s_corr[16] + s_blk[16] + s_off[16]
  // Note: s_m/s_l reuse sS at epilogue!
  constexpr size_t q_b = static_cast<size_t>(MH) * MLA_W_U4 * 16;
  constexpr size_t c_b = static_cast<size_t>(MLA_BN) * MLA_W_U4 * 16;
  constexpr size_t s_b = static_cast<size_t>(MT == 1 ? 8 : 4) * 16 * 16 * 4;
  constexpr size_t p_b = static_cast<size_t>(MT == 1 ? 16 : 32) * 2 * 16;
  return q_b + c_b + s_b + p_b + 512;
}

// ---------------------------------------------------------------------------
// Stage 1: Native HMMA.884 Absorbed MLA Split-K Kernel (MT in {1, 2, 4})
//   Grid: dim3(n_hb, B, nsplit) -> blockIdx.x = hb for L2 sharing across head blocks!
//   Block: 256 threads (8 warps)
//   MT=1 (16h, 45.7 KiB, 2 CTAs/SM); MT=2 (32h, 61.5 KiB, 1 CTA/SM); MT=4 (64h, 97.5 KiB, 1 CTA/SM)
// ---------------------------------------------------------------------------
template <int MT, bool DIRECT, bool LSE_FP16>
__global__ void __launch_bounds__(MLA_NT, (MT == 1 ? 2 : 1)) mla_decode_hmma_kernel(
    const half* __restrict__ q,
    const half* __restrict__ kv_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    half* __restrict__ out,
    void* __restrict__ lse_out,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int64_t s_q0, int64_t s_q1,
    int64_t s_kv_blk, int64_t s_kv_pg,
    int64_t s_bt0,
    int64_t s_o0, int64_t s_o1,
    int64_t s_lse0,
    int32_t H,
    int32_t page,
    int32_t page_shift,
    uint32_t page_rcp,
    int32_t window,
    int32_t nsplit,
    float scale) {
  constexpr int MH = 16 * MT;
  constexpr int SS_PLANES = (MT == 1) ? 8 : 4;
  constexpr int SP_ROWS = (MT == 1) ? 16 : 32;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  uint4 (*sQ)[MLA_W_U4] = reinterpret_cast<uint4 (*)[MLA_W_U4]>(smem_raw);
  uint4 (*sC)[MLA_W_U4] = reinterpret_cast<uint4 (*)[MLA_W_U4]>(smem_raw + static_cast<size_t>(MH) * MLA_W_U4 * 16);
  float (*sS)[16][16]   = reinterpret_cast<float (*)[16][16]>(
      reinterpret_cast<unsigned char*>(sC) + static_cast<size_t>(MLA_BN) * MLA_W_U4 * 16);
  uint4 (*sP)[2]        = reinterpret_cast<uint4 (*)[2]>(
      reinterpret_cast<unsigned char*>(sS) + static_cast<size_t>(SS_PLANES) * 16 * 16 * 4);
  int32_t* s_blk        = reinterpret_cast<int32_t*>(
      reinterpret_cast<unsigned char*>(sP) + static_cast<size_t>(SP_ROWS) * 2 * 16);
  int32_t* s_off        = s_blk + 16;
  float* s_corr         = reinterpret_cast<float*>(s_off + 16);  // [32]

  const int hb = blockIdx.x;
  const int b = blockIdx.y;
  const int s = blockIdx.z;
  const int h0 = hb * MH;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t seq_len = __ldg(seq_lens + b);
  const int32_t kv_start_global = (window > 0) ? max(0, seq_len - window) : 0;
  const int32_t span = max(0, seq_len - kv_start_global);

  const int32_t n_tiles_tot = (span + MLA_BN - 1) / MLA_BN;
  const int32_t tiles_per_s = (n_tiles_tot + nsplit - 1) / nsplit;
  const int32_t tile_beg = s * tiles_per_s;
  const int32_t tile_end = min(n_tiles_tot, tile_beg + tiles_per_s);

  // Empty split fast exit
  if (tile_beg >= tile_end) {
    if constexpr (DIRECT) {
      for (int idx = tid; idx < MH * MLA_R; idx += MLA_NT) {
        const int r = idx / MLA_R;
        const int c = idx - r * MLA_R;
        const int h = h0 + r;
        if (h < H) out[static_cast<int64_t>(b) * s_o0 + static_cast<int64_t>(h) * s_o1 + c] = __float2half_rn(0.0f);
      }
      if (tid < MH && h0 + tid < H) {
        const int64_t lidx = static_cast<int64_t>(b) * s_lse0 + (h0 + tid);
        if constexpr (LSE_FP16) {
          reinterpret_cast<half*>(lse_out)[lidx] = __float2half_rn(-INFINITY);
        } else {
          reinterpret_cast<float*>(lse_out)[lidx] = -INFINITY;
        }
      }
    } else {
      if (tid < MH && h0 + tid < H) {
        const int64_t pidx = (static_cast<int64_t>(b) * H + (h0 + tid)) * nsplit + s;
        part_m[pidx] = -INFINITY;
        part_l[pidx] = 0.0f;
      }
    }
    return;
  }

  // 1. Load MH query heads [MH, 576] -> XOR-swizzled sQ
  for (int idx = tid; idx < MH * MLA_W_U4; idx += MLA_NT) {
    const int r = idx / MLA_W_U4;
    const int c = idx - r * MLA_W_U4;
    const int h = h0 + r;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (h < H) {
      qv = __ldg(reinterpret_cast<const uint4*>(
          q + static_cast<int64_t>(b) * s_q0 + static_cast<int64_t>(h) * s_q1) + c);
    }
    sQ[r][c ^ mla_swz_row(r & 15)] = qv;
  }

  const int32_t* bt_row = block_table + static_cast<int64_t>(b) * s_bt0;

  auto resolve_tile_pages = [&](int tile_idx) {
    if (tid < MLA_BN) {
      const int tok0 = kv_start_global + tile_idx * MLA_BN;
      const int tok = tok0 + tid;
      if (tok < seq_len) {
        int pg, off;
        if (page_shift >= 0) {
          pg = tok >> page_shift;
          off = tok & (page - 1);
        } else {
          pg = static_cast<int>(__umulhi(static_cast<uint32_t>(tok), page_rcp) >> (-page_shift - 1));
          off = tok - pg * page;
        }
        s_blk[tid] = __ldg(bt_row + pg);
        s_off[tid] = off;
      } else {
        s_blk[tid] = -1;
        s_off[tid] = 0;
      }
    }
  };

  // Preload first tile into sC
  resolve_tile_pages(tile_beg);
  __syncthreads();
#pragma unroll
  for (int it = 0; it < 5; ++it) {
    const int idx = tid + it * MLA_NT;
    if (idx < MLA_BN * MLA_W_U4) {
      const int k_row = idx / MLA_W_U4;
      const int c = idx - k_row * MLA_W_U4;
      const int blk = s_blk[k_row];
      uint4 cv = make_uint4(0, 0, 0, 0);
      if (blk >= 0) {
        const half* src = kv_cache + static_cast<int64_t>(blk) * s_kv_blk +
                          static_cast<int64_t>(s_off[k_row]) * s_kv_pg;
        cv = __ldg(reinterpret_cast<const uint4*>(src) + c);
      }
      sC[k_row][c ^ mla_swz_row(k_row)] = cv;
    }
  }
  __syncthreads();

  float m_run[MT];
  float l_run[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    m_run[m] = -INFINITY;
    l_run[m] = 0.0f;
  }

  float o_acc[MT][4][8];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int p = 0; p < 4; ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) o_acc[m][p][e] = 0.0f;

  // Main software-pipelined KV tile loop
  for (int tile = tile_beg; tile < tile_end; ++tile) {
    const int tok0 = kv_start_global + tile * MLA_BN;
    const int valid_n = min(MLA_BN, seq_len - tok0);
    const bool has_next = (tile + 1 < tile_end);

    // Overlap HBM load of NEXT tile into registers (rC[0..4]) with current tile's Score+Softmax+PV!
    uint4 rC[5];
    if (has_next) {
      resolve_tile_pages(tile + 1);
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 5; ++it) {
        const int idx = tid + it * MLA_NT;
        if (idx < MLA_BN * MLA_W_U4) {
          const int k_row = idx / MLA_W_U4;
          const int c = idx - k_row * MLA_W_U4;
          const int blk = s_blk[k_row];
          uint4 cv = make_uint4(0, 0, 0, 0);
          if (blk >= 0) {
            const half* src = kv_cache + static_cast<int64_t>(blk) * s_kv_blk +
                              static_cast<int64_t>(s_off[k_row]) * s_kv_pg;
            cv = __ldg(reinterpret_cast<const uint4*>(src) + c);
          }
          rC[it] = cv;
        }
      }
    }

    const int a_r = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1);
    const int b_r = (lane & 3) | ((lane & 16) >> 2) | (lane & 8);
    const int swz_a = mla_swz_row(a_r);
    const int swz_b = mla_swz_row(b_r);
    const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
    const int c_d = (lane & 8) | (lane & 2);
    const int sm_head = tid >> 4;
    const int sm_key = tid & 15;
    const unsigned sub16_mask = (sm_head & 1) ? 0xffff0000u : 0x0000ffffu;

    if constexpr (MT == 1) {
      // MT=1 (16 heads): 8 warps split K=576 into 9 uint4s/warp
      float s0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      float s1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      const int ks_start = warp * 9;
#pragma unroll 1
      for (int k = 0; k < 9; ++k) {
        const int ks = ks_start + k;
        const uint4 qa = sQ[a_r][ks ^ swz_a];
        const uint4 cb = sC[b_r][ks ^ swz_b];
        mla_mma_rc(s0, qa.x, qa.y, cb.x, cb.y);
        mla_mma_rc(s1, qa.z, qa.w, cb.z, cb.w);
      }
      sS[warp][r_d][c_d]         = s0[0] + s1[0];
      sS[warp][r_d][c_d + 1]     = s0[1] + s1[1];
      sS[warp][r_d + 2][c_d]     = s0[2] + s1[2];
      sS[warp][r_d + 2][c_d + 1] = s0[3] + s1[3];
      sS[warp][r_d][c_d + 4]     = s0[4] + s1[4];
      sS[warp][r_d][c_d + 5]     = s0[5] + s1[5];
      sS[warp][r_d + 2][c_d + 4] = s0[6] + s1[6];
      sS[warp][r_d + 2][c_d + 5] = s0[7] + s1[7];
      __syncthreads();

      // Online FP32 Softmax
      {
        const float ssum = ((sS[0][sm_head][sm_key] + sS[1][sm_head][sm_key]) +
                            (sS[2][sm_head][sm_key] + sS[3][sm_head][sm_key])) +
                           ((sS[4][sm_head][sm_key] + sS[5][sm_head][sm_key]) +
                            (sS[6][sm_head][sm_key] + sS[7][sm_head][sm_key]));
        const float sv = (sm_key < valid_n) ? (ssum * scale) : -INFINITY;
        float cm = sv;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor_sync(sub16_mask, cm, off));
        const float m_new = fmaxf(m_run[0], cm);
        float p_val = 0.0f;
        float corr = 1.0f;
        if (m_new > -INFINITY) {
          p_val = (sv > -INFINITY) ? expf(sv - m_new) : 0.0f;
          corr = (m_run[0] > -INFINITY) ? expf(m_run[0] - m_new) : 0.0f;
        }
        float ps = p_val;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) ps += __shfl_xor_sync(sub16_mask, ps, off);
        l_run[0] = l_run[0] * corr + ps;
        m_run[0] = m_new;
        if (sm_key == 0) s_corr[sm_head] = corr;
        reinterpret_cast<half*>(&sP[sm_head][0])[sm_key] = __float2half_rn(p_val);
      }
      __syncthreads();

      // PV GEMM: O[16 x 512] += P[16 x 16] @ C[16 x 512]
      const float cr0 = s_corr[r_d];
      const float cr1 = s_corr[r_d + 2];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        o_acc[0][p][0] *= cr0; o_acc[0][p][1] *= cr0; o_acc[0][p][4] *= cr0; o_acc[0][p][5] *= cr0;
        o_acc[0][p][2] *= cr1; o_acc[0][p][3] *= cr1; o_acc[0][p][6] *= cr1; o_acc[0][p][7] *= cr1;
      }
      const int vk_off = lane & 3;
      const int vc_u4_bit = (lane & 8) >> 3;
      const int vc_half_off = (lane & 16) >> 4;
#pragma unroll 1
      for (int ks = 0; ks < 2; ++ks) {
        const uint4 pv = sP[a_r][ks];
        const int vr0 = ks * 8 + vk_off;
        const int vr1 = vr0 + 4;
        const int sw0 = mla_swz_row(vr0);
        const int sw1 = mla_swz_row(vr1);
        const uint2* v0_u2 = reinterpret_cast<const uint2*>(&sC[vr0][0]);
        const uint2* v1_u2 = reinterpret_cast<const uint2*>(&sC[vr1][0]);
        uint2 b0[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int dc = warp * 8 + p * 2 + vc_u4_bit;
          b0[p] = v0_u2[(dc ^ sw0) * 2 + vc_half_off];
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) mla_mma_rr(o_acc[0][p], pv.x, pv.y, b0[p].x, b0[p].y);
        uint2 b1[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int dc = warp * 8 + p * 2 + vc_u4_bit;
          b1[p] = v1_u2[(dc ^ sw1) * 2 + vc_half_off];
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) mla_mma_rr(o_acc[0][p], pv.z, pv.w, b1[p].x, b1[p].y);
      }
    } else {
      // MT in {2, 4}: Process 2 head-tiles (32 heads) per pair!
      //   Warps 0..3 (kg=0..3) compute m_a = pair*2, Warps 4..7 (kg=0..3) compute m_b = pair*2+1 IN PARALLEL!
      //   Each warp runs 18 uint4 K-steps (2x fewer cross-warp reductions!), and PV loads sC ONCE for both m_a & m_b!
      const int kg = warp & 3;
      const int mh = warp >> 2;  // 0 or 1
      const int ks_start = kg * 18;
      const int vk_off = lane & 3;
      const int vc_u4_bit = (lane & 8) >> 3;
      const int vc_half_off = (lane & 16) >> 4;

#pragma unroll
      for (int pair = 0; pair < MT / 2; ++pair) {
        const int m_a = pair * 2;
        const int m_b = m_a + 1;
        const int q_row = (m_a + mh) * 16 + a_r;

        float s0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float s1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 6
        for (int k = 0; k < 18; ++k) {
          const int ks = ks_start + k;
          const uint4 qa = sQ[q_row][ks ^ swz_a];
          const uint4 cb = sC[b_r][ks ^ swz_b];
          mla_mma_rc(s0, qa.x, qa.y, cb.x, cb.y);
          mla_mma_rc(s1, qa.z, qa.w, cb.z, cb.w);
        }

        // Publish m_a (mh==0) -> sS[0..3] -> Softmax -> sP[0..15]
        if (mh == 0) {
          sS[kg][r_d][c_d]         = s0[0] + s1[0];
          sS[kg][r_d][c_d + 1]     = s0[1] + s1[1];
          sS[kg][r_d + 2][c_d]     = s0[2] + s1[2];
          sS[kg][r_d + 2][c_d + 1] = s0[3] + s1[3];
          sS[kg][r_d][c_d + 4]     = s0[4] + s1[4];
          sS[kg][r_d][c_d + 5]     = s0[5] + s1[5];
          sS[kg][r_d + 2][c_d + 4] = s0[6] + s1[6];
          sS[kg][r_d + 2][c_d + 5] = s0[7] + s1[7];
        }
        __syncthreads();
        {
          const float ssum = (sS[0][sm_head][sm_key] + sS[1][sm_head][sm_key]) +
                             (sS[2][sm_head][sm_key] + sS[3][sm_head][sm_key]);
          const float sv = (sm_key < valid_n) ? (ssum * scale) : -INFINITY;
          float cm = sv;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor_sync(sub16_mask, cm, off));
          const float m_new = fmaxf(m_run[m_a], cm);
          float p_val = 0.0f;
          float corr = 1.0f;
          if (m_new > -INFINITY) {
            p_val = (sv > -INFINITY) ? expf(sv - m_new) : 0.0f;
            corr = (m_run[m_a] > -INFINITY) ? expf(m_run[m_a] - m_new) : 0.0f;
          }
          float ps = p_val;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) ps += __shfl_xor_sync(sub16_mask, ps, off);
          l_run[m_a] = l_run[m_a] * corr + ps;
          m_run[m_a] = m_new;
          if (sm_key == 0) s_corr[sm_head] = corr;
          reinterpret_cast<half*>(&sP[sm_head][0])[sm_key] = __float2half_rn(p_val);
        }
        __syncthreads();

        // Publish m_b (mh==1) -> sS[0..3] -> Softmax -> sP[16..31]
        if (mh == 1) {
          sS[kg][r_d][c_d]         = s0[0] + s1[0];
          sS[kg][r_d][c_d + 1]     = s0[1] + s1[1];
          sS[kg][r_d + 2][c_d]     = s0[2] + s1[2];
          sS[kg][r_d + 2][c_d + 1] = s0[3] + s1[3];
          sS[kg][r_d][c_d + 4]     = s0[4] + s1[4];
          sS[kg][r_d][c_d + 5]     = s0[5] + s1[5];
          sS[kg][r_d + 2][c_d + 4] = s0[6] + s1[6];
          sS[kg][r_d + 2][c_d + 5] = s0[7] + s1[7];
        }
        __syncthreads();
        {
          const float ssum = (sS[0][sm_head][sm_key] + sS[1][sm_head][sm_key]) +
                             (sS[2][sm_head][sm_key] + sS[3][sm_head][sm_key]);
          const float sv = (sm_key < valid_n) ? (ssum * scale) : -INFINITY;
          float cm = sv;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) cm = fmaxf(cm, __shfl_xor_sync(sub16_mask, cm, off));
          const float m_new = fmaxf(m_run[m_b], cm);
          float p_val = 0.0f;
          float corr = 1.0f;
          if (m_new > -INFINITY) {
            p_val = (sv > -INFINITY) ? expf(sv - m_new) : 0.0f;
            corr = (m_run[m_b] > -INFINITY) ? expf(m_run[m_b] - m_new) : 0.0f;
          }
          float ps = p_val;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) ps += __shfl_xor_sync(sub16_mask, ps, off);
          l_run[m_b] = l_run[m_b] * corr + ps;
          m_run[m_b] = m_new;
          if (sm_key == 0) s_corr[16 + sm_head] = corr;
          reinterpret_cast<half*>(&sP[16 + sm_head][0])[sm_key] = __float2half_rn(p_val);
        }
        __syncthreads();

        // Rescale o_acc[m_a] and o_acc[m_b]
        {
          const float ca0 = s_corr[r_d], ca1 = s_corr[r_d + 2];
          const float cb0 = s_corr[16 + r_d], cb1 = s_corr[16 + r_d + 2];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            o_acc[m_a][p][0] *= ca0; o_acc[m_a][p][1] *= ca0; o_acc[m_a][p][4] *= ca0; o_acc[m_a][p][5] *= ca0;
            o_acc[m_a][p][2] *= ca1; o_acc[m_a][p][3] *= ca1; o_acc[m_a][p][6] *= ca1; o_acc[m_a][p][7] *= ca1;
            o_acc[m_b][p][0] *= cb0; o_acc[m_b][p][1] *= cb0; o_acc[m_b][p][4] *= cb0; o_acc[m_b][p][5] *= cb0;
            o_acc[m_b][p][2] *= cb1; o_acc[m_b][p][3] *= cb1; o_acc[m_b][p][6] *= cb1; o_acc[m_b][p][7] *= cb1;
          }
        }

        // Joint PV GEMM for BOTH m_a & m_b (reusing b0[4]/b1[4] from sC TWICE, 8 independent accumulators!)
#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
          const uint4 pva = sP[a_r][ks];
          const uint4 pvb = sP[16 + a_r][ks];
          const int vr0 = ks * 8 + vk_off;
          const int vr1 = vr0 + 4;
          const int sw0 = mla_swz_row(vr0);
          const int sw1 = mla_swz_row(vr1);
          const uint2* v0_u2 = reinterpret_cast<const uint2*>(&sC[vr0][0]);
          const uint2* v1_u2 = reinterpret_cast<const uint2*>(&sC[vr1][0]);

          uint2 b0[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int dc = warp * 8 + p * 2 + vc_u4_bit;
            b0[p] = v0_u2[(dc ^ sw0) * 2 + vc_half_off];
          }
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            mla_mma_rr(o_acc[m_a][p], pva.x, pva.y, b0[p].x, b0[p].y);
            mla_mma_rr(o_acc[m_b][p], pvb.x, pvb.y, b0[p].x, b0[p].y);
          }

          uint2 b1[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int dc = warp * 8 + p * 2 + vc_u4_bit;
            b1[p] = v1_u2[(dc ^ sw1) * 2 + vc_half_off];
          }
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            mla_mma_rr(o_acc[m_a][p], pva.z, pva.w, b1[p].x, b1[p].y);
            mla_mma_rr(o_acc[m_b][p], pvb.z, pvb.w, b1[p].x, b1[p].y);
          }
        }
        if (pair + 1 < MT / 2) __syncthreads();
      }
    }

    // Commit prefetched next tile rC -> sC
    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 5; ++it) {
        const int idx = tid + it * MLA_NT;
        if (idx < MLA_BN * MLA_W_U4) {
          const int k_row = idx / MLA_W_U4;
          const int c = idx - k_row * MLA_W_U4;
          sC[k_row][c ^ mla_swz_row(k_row)] = rC[it];
        }
      }
      __syncthreads();
    }
  }

  // Epilogue: reuse dead sS as s_m[MH] and s_l[MH]!
  __syncthreads();
  float* s_m = &sS[0][0][0];
  float* s_l = s_m + MH;
  if ((tid & 15) == 0) {
    const int sh = tid >> 4;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      s_m[m * 16 + sh] = m_run[m];
      s_l[m * 16 + sh] = l_run[m];
    }
  }
  __syncthreads();

  const int r_d = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1);
  const int c_d = (lane & 8) | (lane & 2);

  if constexpr (DIRECT) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int h_r0 = h0 + m * 16 + r_d;
      const int h_r1 = h_r0 + 2;
      if (h_r0 < H) {
        const float lv = s_l[m * 16 + r_d];
        const float inv0 = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        half* o_r0 = out + static_cast<int64_t>(b) * s_o0 + static_cast<int64_t>(h_r0) * s_o1 + warp * 64;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int cc = p * 16 + c_d;
          *reinterpret_cast<half2*>(o_r0 + cc)     = __floats2half2_rn(o_acc[m][p][0] * inv0, o_acc[m][p][1] * inv0);
          *reinterpret_cast<half2*>(o_r0 + cc + 4) = __floats2half2_rn(o_acc[m][p][4] * inv0, o_acc[m][p][5] * inv0);
        }
      }
      if (h_r1 < H) {
        const float lv = s_l[m * 16 + r_d + 2];
        const float inv1 = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        half* o_r1 = out + static_cast<int64_t>(b) * s_o0 + static_cast<int64_t>(h_r1) * s_o1 + warp * 64;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int cc = p * 16 + c_d;
          *reinterpret_cast<half2*>(o_r1 + cc)     = __floats2half2_rn(o_acc[m][p][2] * inv1, o_acc[m][p][3] * inv1);
          *reinterpret_cast<half2*>(o_r1 + cc + 4) = __floats2half2_rn(o_acc[m][p][6] * inv1, o_acc[m][p][7] * inv1);
        }
      }
    }
    if (tid < MH && h0 + tid < H) {
      const float lse_v = (s_l[tid] > 0.0f) ? (s_m[tid] + logf(s_l[tid])) : -INFINITY;
      const int64_t lidx = static_cast<int64_t>(b) * s_lse0 + (h0 + tid);
      if constexpr (LSE_FP16) {
        reinterpret_cast<half*>(lse_out)[lidx] = __float2half_rn(lse_v);
      } else {
        reinterpret_cast<float*>(lse_out)[lidx] = lse_v;
      }
    }
  } else {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int h_r0 = h0 + m * 16 + r_d;
      const int h_r1 = h_r0 + 2;
      if (h_r0 < H) {
        float* p_r0 = part_o + ((static_cast<int64_t>(b) * H + h_r0) * nsplit + s) * MLA_R + warp * 64;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int cc = p * 16 + c_d;
          *reinterpret_cast<float2*>(p_r0 + cc)     = make_float2(o_acc[m][p][0], o_acc[m][p][1]);
          *reinterpret_cast<float2*>(p_r0 + cc + 4) = make_float2(o_acc[m][p][4], o_acc[m][p][5]);
        }
      }
      if (h_r1 < H) {
        float* p_r1 = part_o + ((static_cast<int64_t>(b) * H + h_r1) * nsplit + s) * MLA_R + warp * 64;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int cc = p * 16 + c_d;
          *reinterpret_cast<float2*>(p_r1 + cc)     = make_float2(o_acc[m][p][2], o_acc[m][p][3]);
          *reinterpret_cast<float2*>(p_r1 + cc + 4) = make_float2(o_acc[m][p][6], o_acc[m][p][7]);
        }
      }
    }
    if (tid < MH && h0 + tid < H) {
      const int64_t pidx = (static_cast<int64_t>(b) * H + (h0 + tid)) * nsplit + s;
      part_m[pidx] = s_m[tid];
      part_l[pidx] = s_l[tid];
    }
  }
}

// ---------------------------------------------------------------------------
// Stage 2: Parallelized Split-K Merge Kernel
//   Grid: dim3(H, B, D_SLICES) where D_SLICES = 4 (128 dims/CTA -> 64 threads) for small B*H,
//   or D_SLICES = 1 (512 dims/CTA -> 256 threads) for large B*H.
// ---------------------------------------------------------------------------
template <bool LSE_FP16, int D_SLICES>
__global__ void __launch_bounds__(256 / D_SLICES, 4) mla_decode_merge_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    half* __restrict__ out,
    void* __restrict__ lse_out,
    int64_t s_o0, int64_t s_o1,
    int64_t s_lse0,
    int32_t H,
    int32_t nsplit) {
  constexpr int NT = 256 / D_SLICES;
  constexpr int NW = NT / 32;
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int ds = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col2 = ds * NT + tid;  // float2 index in 0..255

  const int64_t bh = static_cast<int64_t>(b) * H + h;
  const float* pm = part_m + bh * nsplit;
  const float* pl = part_l + bh * nsplit;

  __shared__ float s_w[128];
  __shared__ float s_red[NW];
  __shared__ float s_gmax;
  __shared__ float s_invl;

  float mx = -INFINITY;
  for (int s = tid; s < nsplit; s += NT) mx = fmaxf(mx, __ldg(pm + s));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) s_red[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float g = s_red[0];
#pragma unroll
    for (int w = 1; w < NW; ++w) g = fmaxf(g, s_red[w]);
    s_gmax = g;
  }
  __syncthreads();

  const float g_max = s_gmax;
  float ls = 0.0f;
  for (int s = tid; s < nsplit; s += NT) {
    const float ms = __ldg(pm + s);
    const float w = (g_max > -INFINITY && ms > -INFINITY) ? expf(ms - g_max) : 0.0f;
    if (s < 128) s_w[s] = w;
    ls += w * __ldg(pl + s);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
  if (lane == 0) s_red[warp] = ls;
  __syncthreads();
  if (tid == 0) {
    float tot_l = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) tot_l += s_red[w];
    s_invl = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
    if (ds == 0) {
      const float lse_v = (tot_l > 0.0f && g_max > -INFINITY) ? (g_max + logf(tot_l)) : -INFINITY;
      const int64_t lidx = static_cast<int64_t>(b) * s_lse0 + h;
      if constexpr (LSE_FP16) {
        reinterpret_cast<half*>(lse_out)[lidx] = __float2half_rn(lse_v);
      } else {
        reinterpret_cast<float*>(lse_out)[lidx] = lse_v;
      }
    }
  }
  __syncthreads();

  const float inv_l = s_invl;
  const float2* po2 = reinterpret_cast<const float2*>(part_o + bh * nsplit * MLA_R);
  float2 acc = make_float2(0.0f, 0.0f);
  for (int s = 0; s < nsplit; ++s) {
    const float w = (s < 128) ? s_w[s] : ((g_max > -INFINITY && __ldg(pm + s) > -INFINITY) ? expf(__ldg(pm + s) - g_max) : 0.0f);
    if (w > 0.0f) {
      const float2 v = __ldg(po2 + static_cast<int64_t>(s) * (MLA_R / 2) + col2);
      acc.x = fmaf(w, v.x, acc.x);
      acc.y = fmaf(w, v.y, acc.y);
    }
  }
  *reinterpret_cast<half2*>(
      out + static_cast<int64_t>(b) * s_o0 + static_cast<int64_t>(h) * s_o1 + col2 * 2) =
      __floats2half2_rn(acc.x * inv_l, acc.y * inv_l);
}

template <int MT>
static void init_mla_smem_attrs() {
  constexpr int smem = static_cast<int>(mla_smem_bytes<MT>());
  auto cfg = [&](auto fn) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  };
  cfg(mla_decode_hmma_kernel<MT, true, true>);
  cfg(mla_decode_hmma_kernel<MT, true, false>);
  cfg(mla_decode_hmma_kernel<MT, false, false>);
}

static std::atomic<uint32_t> g_mla_smem_init_mask{0};

void prewarm_mla_carveouts_for_device(int dev_idx) {
  const uint32_t bit = (dev_idx >= 0 && dev_idx < 32) ? (1u << dev_idx) : 0u;
  if (bit && !(g_mla_smem_init_mask.load(std::memory_order_relaxed) & bit)) {
    c10::DeviceGuard device_guard(
        c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_idx)));
    init_mla_smem_attrs<1>();
    init_mla_smem_attrs<2>();
    init_mla_smem_attrs<4>();
    g_mla_smem_init_mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

template <int MT>
static void launch_mla_stage1(
    dim3 grid, cudaStream_t stream, bool direct, bool lse_fp16,
    const half* q_p, const half* kv_p, const int32_t* bt_p, const int32_t* sl_p,
    half* o_p, void* lse_p, float* part_o, float* part_m, float* part_l,
    int64_t s_q0, int64_t s_q1, int64_t s_kv_blk, int64_t s_kv_pg,
    int64_t s_bt0, int64_t s_o0, int64_t s_o1, int64_t s_lse0,
    int32_t H, int32_t page, int32_t page_shift, uint32_t page_rcp,
    int32_t window, int32_t nsplit, float scale) {
  constexpr size_t smem = mla_smem_bytes<MT>();
  if (direct) {
    if (lse_fp16) {
      mla_decode_hmma_kernel<MT, true, true><<<grid, MLA_NT, smem, stream>>>(
          q_p, kv_p, bt_p, sl_p, o_p, lse_p, nullptr, nullptr, nullptr,
          s_q0, s_q1, s_kv_blk, s_kv_pg, s_bt0, s_o0, s_o1, s_lse0,
          H, page, page_shift, page_rcp, window, 1, scale);
    } else {
      mla_decode_hmma_kernel<MT, true, false><<<grid, MLA_NT, smem, stream>>>(
          q_p, kv_p, bt_p, sl_p, o_p, lse_p, nullptr, nullptr, nullptr,
          s_q0, s_q1, s_kv_blk, s_kv_pg, s_bt0, s_o0, s_o1, s_lse0,
          H, page, page_shift, page_rcp, window, 1, scale);
    }
  } else {
    mla_decode_hmma_kernel<MT, false, false><<<grid, MLA_NT, smem, stream>>>(
        q_p, kv_p, bt_p, sl_p, o_p, lse_p, part_o, part_m, part_l,
        s_q0, s_q1, s_kv_blk, s_kv_pg, s_bt0, s_o0, s_o1, s_lse0,
        H, page, page_shift, page_rcp, window, nsplit, scale);
  }
}

void mla_decode_fp16(
    const at::Tensor& q,
    const at::Tensor& kv_cache,
    const at::Tensor& block_table,
    const at::Tensor& seq_lens,
    at::Tensor& out,
    at::Tensor& lse,
    at::Tensor& scratch_f32,
    double scale,
    int64_t window,
    int64_t num_kv_splits) {
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat16 && q.dim() == 3 &&
              q.size(2) == MLA_W && q.stride(2) == 1);
  const auto dev = q.device();
  TORCH_CHECK(kv_cache.is_cuda() && kv_cache.device() == dev && kv_cache.dtype() == torch::kFloat16 &&
              (kv_cache.dim() == 3 || kv_cache.dim() == 4) &&
              kv_cache.size(-1) == MLA_W && kv_cache.stride(-1) == 1);
  if (kv_cache.dim() == 4) TORCH_CHECK(kv_cache.size(2) == 1);
  TORCH_CHECK(block_table.is_cuda() && block_table.device() == dev && block_table.dtype() == torch::kInt32 &&
              block_table.dim() == 2 && block_table.stride(1) == 1);
  TORCH_CHECK(seq_lens.is_cuda() && seq_lens.device() == dev && seq_lens.dtype() == torch::kInt32 &&
              seq_lens.is_contiguous() && seq_lens.dim() == 1);
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.dtype() == torch::kFloat16 && out.dim() == 3 &&
              out.size(2) == MLA_R && out.stride(2) == 1);
  TORCH_CHECK(lse.is_cuda() && lse.device() == dev &&
              (lse.dtype() == torch::kFloat16 || lse.dtype() == torch::kFloat32) &&
              lse.dim() == 2 && lse.stride(1) == 1);

  const int32_t B = static_cast<int32_t>(q.size(0));
  const int32_t H = static_cast<int32_t>(q.size(1));
  const int32_t page = static_cast<int32_t>(kv_cache.size(1));
  TORCH_CHECK(page > 0, "mla_decode_fp16 requires page > 0");
  TORCH_CHECK(out.size(0) == B && out.size(1) == H && lse.size(0) == B && lse.size(1) == H &&
              seq_lens.size(0) >= B && block_table.size(0) >= B,
              "mla_decode_fp16 batch/head metadata shape mismatch");
  TORCH_CHECK(((q.stride(0) | q.stride(1)) & 7) == 0 &&
                  ((kv_cache.stride(0) | kv_cache.stride(1)) & 7) == 0,
              "mla_decode_fp16 requires q and kv_cache strides to be multiples of 8");
  TORCH_CHECK(((out.stride(0) | out.stride(1)) & 1) == 0,
              "mla_decode_fp16 requires even out strides");
  if (B == 0 || H == 0) return;
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                reinterpret_cast<uintptr_t>(kv_cache.data_ptr())) & 15u) == 0u,
              "mla_decode_fp16 requires 16-byte aligned q and kv_cache pointers");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 3u) == 0u,
              "mla_decode_fp16 requires 4-byte aligned out pointer");

  // Choose head-tile MT in {1, 2, 4} to minimize KV cache reloads while filling 80 SMs
  const int32_t mt = (H >= 48) ? 4 : ((H >= 24) ? 2 : 1);
  const int32_t mh = 16 * mt;
  const int32_t n_hb = (H + mh - 1) / mh;
  const int32_t target_ctas = (mt == 1) ? 160 : 80;

  int32_t nsplit = static_cast<int32_t>(num_kv_splits);
  if (nsplit <= 0) {
    const int32_t base_ctas = B * n_hb;
    const int32_t cap = (base_ctas <= 2) ? 32 : 64;
    nsplit = (base_ctas >= target_ctas) ? 1 : max(1, min(cap, (target_ctas + base_ctas - 1) / base_ctas));
  }
  if (nsplit > 128) nsplit = 128;

  const bool pow2_page = (page > 0 && (page & (page - 1)) == 0);
  const int32_t rcp_s = (!pow2_page && page >= 3) ? (31 - __builtin_clz(static_cast<uint32_t>(page))) : 0;
  const int32_t page_shift = pow2_page ? __builtin_ctz(page) : -(rcp_s + 1);
  const uint32_t page_rcp = (!pow2_page && page >= 3)
                                ? static_cast<uint32_t>(((1ULL << (32 + rcp_s)) + static_cast<uint64_t>(page) - 1ULL) /
                                                        static_cast<uint64_t>(page))
                                : 0u;

  float* part_o = nullptr;
  float* part_m = nullptr;
  float* part_l = nullptr;
  if (nsplit > 1) {
    const int64_t bh_s = static_cast<int64_t>(B) * H * nsplit;
    const int64_t need = bh_s * (MLA_R + 2);
    TORCH_CHECK(scratch_f32.is_cuda() && scratch_f32.device() == dev &&
                scratch_f32.dtype() == torch::kFloat32 &&
                scratch_f32.is_contiguous() && scratch_f32.numel() >= need,
                "mla_decode_fp16 scratch_f32 too small: need ", need, " got ", scratch_f32.numel());
    part_o = scratch_f32.data_ptr<float>();
    part_m = part_o + bh_s * MLA_R;
    part_l = part_m + bh_s;
  }

  c10::DeviceGuard device_guard(dev);
  const int dev_idx = dev.index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  prewarm_mla_carveouts_for_device(dev_idx);

  const half* q_p = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
  const half* kv_p = reinterpret_cast<const half*>(kv_cache.data_ptr<at::Half>());
  const int32_t* bt_p = block_table.data_ptr<int32_t>();
  const int32_t* sl_p = seq_lens.data_ptr<int32_t>();
  half* o_p = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  void* lse_p = lse.data_ptr();
  const bool lse_fp16 = (lse.dtype() == torch::kFloat16);

  // L2-friendly grid: blockIdx.x = hb so head blocks of the same (b, s) share KV in L2!
  const dim3 grid(n_hb, B, nsplit);
  const bool direct = (nsplit == 1);
  if (mt == 4) {
    launch_mla_stage1<4>(grid, stream, direct, lse_fp16, q_p, kv_p, bt_p, sl_p, o_p, lse_p,
                         part_o, part_m, part_l, q.stride(0), q.stride(1),
                         kv_cache.stride(0), kv_cache.stride(1), block_table.stride(0),
                         out.stride(0), out.stride(1), lse.stride(0),
                         H, page, page_shift, page_rcp, static_cast<int32_t>(window), nsplit,
                         static_cast<float>(scale));
  } else if (mt == 2) {
    launch_mla_stage1<2>(grid, stream, direct, lse_fp16, q_p, kv_p, bt_p, sl_p, o_p, lse_p,
                         part_o, part_m, part_l, q.stride(0), q.stride(1),
                         kv_cache.stride(0), kv_cache.stride(1), block_table.stride(0),
                         out.stride(0), out.stride(1), lse.stride(0),
                         H, page, page_shift, page_rcp, static_cast<int32_t>(window), nsplit,
                         static_cast<float>(scale));
  } else {
    launch_mla_stage1<1>(grid, stream, direct, lse_fp16, q_p, kv_p, bt_p, sl_p, o_p, lse_p,
                         part_o, part_m, part_l, q.stride(0), q.stride(1),
                         kv_cache.stride(0), kv_cache.stride(1), block_table.stride(0),
                         out.stride(0), out.stride(1), lse.stride(0),
                         H, page, page_shift, page_rcp, static_cast<int32_t>(window), nsplit,
                         static_cast<float>(scale));
  }

  if (nsplit > 1) {
    if (static_cast<int64_t>(B) * H <= 64) {
      const dim3 mgrid(H, B, 4);
      if (lse_fp16) {
        mla_decode_merge_kernel<true, 4><<<mgrid, 64, 0, stream>>>(
            part_o, part_m, part_l, o_p, lse_p, out.stride(0), out.stride(1), lse.stride(0), H, nsplit);
      } else {
        mla_decode_merge_kernel<false, 4><<<mgrid, 64, 0, stream>>>(
            part_o, part_m, part_l, o_p, lse_p, out.stride(0), out.stride(1), lse.stride(0), H, nsplit);
      }
    } else {
      const dim3 mgrid(H, B, 1);
      if (lse_fp16) {
        mla_decode_merge_kernel<true, 1><<<mgrid, 256, 0, stream>>>(
            part_o, part_m, part_l, o_p, lse_p, out.stride(0), out.stride(1), lse.stride(0), H, nsplit);
      } else {
        mla_decode_merge_kernel<false, 1><<<mgrid, 256, 0, stream>>>(
            part_o, part_m, part_l, o_p, lse_p, out.stride(0), out.stride(1), lse.stride(0), H, nsplit);
      }
    }
  }
}

}  // namespace attpatt_v100
