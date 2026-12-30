// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Native BF16 Linear, Audited In-Place Packing, and Packed Embedding Lookup.
// Directly delegates to third_party/volta-bf16/volta_bf16/core/{format.cuh,kernels.cuh}
// (single numerical source of truth, zero duplicate TORCH_LIBRARY, zero wheel dependency).

#include "format.cuh"
#include "kernels.cuh"

#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace attpatt_v100 {
namespace {

static_assert(
    sizeof(unsigned long long) == sizeof(uint64_t),
    "uint64_t atomicAdd size mismatch");

inline void check_bf16_cuda(cudaError_t err, const char* op) {
  TORCH_CHECK(
      err == cudaSuccess,
      "attpatt_v100::", op, " CUDA error: ", cudaGetErrorString(err));
}

inline void check_bf16_cublas(cublasStatus_t st, const char* op) {
  TORCH_CHECK(
      st == CUBLAS_STATUS_SUCCESS,
      "attpatt_v100::", op, " cuBLAS error: ", static_cast<int>(st));
}

struct Bf16CublasKey {
  int dev_idx;
  uintptr_t stream;
  bool operator==(const Bf16CublasKey& o) const {
    return dev_idx == o.dev_idx && stream == o.stream;
  }
};

struct Bf16CublasKeyHash {
  size_t operator()(const Bf16CublasKey& k) const {
    return std::hash<int>()(k.dev_idx) ^
           (std::hash<uintptr_t>()(k.stream) * 0x9E3779B97F4A7C15ULL);
  }
};

struct Bf16CublasEntry {
  cublasHandle_t handle = nullptr;
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
  cudaEvent_t done_event = nullptr;
  uint64_t last_used = 0;
  bool captured = false;
  int active_leases = 0;
};

struct ScopedCudaPtr {
  void* ptr = nullptr;
  ~ScopedCudaPtr() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
};

struct ScopedCublasEntry {
  Bf16CublasEntry entry;
  ~ScopedCublasEntry() {
    if (entry.done_event != nullptr) {
      cudaEventDestroy(entry.done_event);
    }
    if (entry.handle != nullptr) {
      cublasDestroy(entry.handle);
    }
    if (entry.workspace != nullptr) {
      cudaFree(entry.workspace);
    }
  }
  Bf16CublasEntry release() {
    Bf16CublasEntry out = entry;
    entry.handle = nullptr;
    entry.workspace = nullptr;
    entry.workspace_bytes = 0;
    entry.done_event = nullptr;
    return out;
  }
};

constexpr size_t kBf16CublasWorkspaceBytes = 4ULL * 1024ULL * 1024ULL;
constexpr int kBf16CublasCaptureSparePool = 8;
constexpr size_t kBf16CublasMaxStreamsPerDevice = 32;

Bf16CublasEntry create_prewarmed_cublas_entry(int dev_idx, cudaStream_t stream) {
  (void)dev_idx;
  ScopedCublasEntry guard;
  check_bf16_cublas(cublasCreate(&guard.entry.handle), "cublasCreate");
  check_bf16_cublas(
      cublasSetMathMode(guard.entry.handle, CUBLAS_TENSOR_OP_MATH),
      "cublasSetMathMode");
  check_bf16_cuda(
      cudaMalloc(&guard.entry.workspace, kBf16CublasWorkspaceBytes),
      "cudaMalloc cublas workspace");
  guard.entry.workspace_bytes = kBf16CublasWorkspaceBytes;
  check_bf16_cublas(
      cublasSetWorkspace(
          guard.entry.handle, guard.entry.workspace, guard.entry.workspace_bytes),
      "cublasSetWorkspace");
  check_bf16_cuda(
      cudaEventCreateWithFlags(&guard.entry.done_event, cudaEventDisableTiming),
      "cudaEventCreateWithFlags cublas done_event");
  check_bf16_cublas(cublasSetStream(guard.entry.handle, stream), "cublasSetStream");

  // Run a tiny 16x16x16 FP16->FP32 dummy GEMM outside graph capture so cuBLAS
  // finishes internal heuristic/plan init without touching cudaMalloc later.
  ScopedCudaPtr d_a;
  ScopedCudaPtr d_b;
  ScopedCudaPtr d_c;
  const size_t ab_bytes = 16ULL * 16ULL * sizeof(__half);
  const size_t c_bytes = 16ULL * 16ULL * sizeof(float);
  check_bf16_cuda(cudaMalloc(&d_a.ptr, ab_bytes), "cudaMalloc warmup a");
  check_bf16_cuda(cudaMalloc(&d_b.ptr, ab_bytes), "cudaMalloc warmup b");
  check_bf16_cuda(cudaMalloc(&d_c.ptr, c_bytes), "cudaMalloc warmup c");
  check_bf16_cuda(cudaMemsetAsync(d_a.ptr, 0, ab_bytes, stream), "memset warmup a");
  check_bf16_cuda(cudaMemsetAsync(d_b.ptr, 0, ab_bytes, stream), "memset warmup b");
  check_bf16_cuda(cudaMemsetAsync(d_c.ptr, 0, c_bytes, stream), "memset warmup c");
  check_bf16_cublas(
      volta_bf16::core::cublas_gemm_16f_to_32f(
          guard.entry.handle, false, true, 16, 16, 16,
          reinterpret_cast<const __half*>(d_b.ptr), 16,
          reinterpret_cast<const __half*>(d_a.ptr), 16,
          reinterpret_cast<float*>(d_c.ptr), 16, 1.0f),
      "warmup cublas_gemm_16f_to_32f");
  check_bf16_cuda(cudaStreamSynchronize(stream), "sync warmup cublas");
  return guard.release();
}

struct Bf16CublasPool {
  std::mutex mu;
  std::unordered_map<Bf16CublasKey, Bf16CublasEntry, Bf16CublasKeyHash> by_stream;
  std::array<std::vector<Bf16CublasEntry>, 64> spares;
  uint64_t clock = 0;
};

Bf16CublasPool& bf16_cublas_pool() {
  static Bf16CublasPool* pool = new Bf16CublasPool();
  return *pool;
}

void refill_spares_locked(Bf16CublasPool& pool, int dev_idx, cudaStream_t stream) {
  while (static_cast<int>(pool.spares[dev_idx].size()) <
         kBf16CublasCaptureSparePool) {
    pool.spares[dev_idx].push_back(
        create_prewarmed_cublas_entry(dev_idx, stream));
  }
}

bool try_recycle_lru_stream_entry_locked(
    Bf16CublasPool& pool,
    int dev_idx,
    uintptr_t exclude_stream,
    Bf16CublasEntry& out_entry) {
  // Caller MUST NOT be in CUDA stream capture (cudaEventQuery is non-capture only)
  // and MUST hold pool.mu with current CUDA device set to dev_idx.
  size_t non_captured_count = 0;
  auto victim = pool.by_stream.end();
  for (auto it = pool.by_stream.begin(); it != pool.by_stream.end(); ++it) {
    if (it->first.dev_idx != dev_idx) continue;
    if (it->second.captured) continue;
    ++non_captured_count;
    if (it->first.stream == 0 || it->first.stream == exclude_stream) continue;
    if (it->second.active_leases > 0 || it->second.done_event == nullptr) continue;
    if (cudaEventQuery(it->second.done_event) != cudaSuccess) continue;
    if (victim == pool.by_stream.end() ||
        it->second.last_used < victim->second.last_used) {
      victim = it;
    }
  }
  if (non_captured_count < kBf16CublasMaxStreamsPerDevice ||
      victim == pool.by_stream.end()) {
    return false;
  }
  out_entry = victim->second;
  pool.by_stream.erase(victim);
  return true;
}

struct CublasHandleLease {
  Bf16CublasPool* pool = nullptr;
  Bf16CublasKey key{0, 0};
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  cudaEvent_t done_event = nullptr;
  bool capturing = false;

  CublasHandleLease() = default;
  CublasHandleLease(
      Bf16CublasPool* pool_,
      Bf16CublasKey key_,
      cudaStream_t stream_,
      cublasHandle_t handle_,
      cudaEvent_t done_event_,
      bool capturing_)
      : pool(pool_),
        key(key_),
        stream(stream_),
        handle(handle_),
        done_event(done_event_),
        capturing(capturing_) {}
  CublasHandleLease(const CublasHandleLease&) = delete;
  CublasHandleLease& operator=(const CublasHandleLease&) = delete;
  CublasHandleLease(CublasHandleLease&& o) noexcept
      : pool(o.pool),
        key(o.key),
        stream(o.stream),
        handle(o.handle),
        done_event(o.done_event),
        capturing(o.capturing) {
    o.pool = nullptr;
    o.handle = nullptr;
    o.done_event = nullptr;
  }
  ~CublasHandleLease() {
    if (pool == nullptr) return;
    if (!capturing && done_event != nullptr) {
      (void)cudaEventRecord(done_event, stream);
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    auto it = pool->by_stream.find(key);
    if (it != pool->by_stream.end() && it->second.active_leases > 0) {
      --it->second.active_leases;
      it->second.last_used = ++pool->clock;
    }
  }
};

void prewarm_bf16_cublas_for_device(int dev_idx, cudaStream_t stream) {
  TORCH_CHECK(
      dev_idx >= 0 && dev_idx < 64,
      "attpatt_v100: invalid CUDA device index: ", dev_idx);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
      cap != cudaStreamCaptureStatusNone) {
    return;
  }
  auto& pool = bf16_cublas_pool();
  std::lock_guard<std::mutex> lock(pool.mu);
  const Bf16CublasKey key{dev_idx, reinterpret_cast<uintptr_t>(stream)};
  if (pool.by_stream.find(key) == pool.by_stream.end()) {
    Bf16CublasEntry entry;
    if (!try_recycle_lru_stream_entry_locked(pool, dev_idx, key.stream, entry)) {
      entry = create_prewarmed_cublas_entry(dev_idx, stream);
    }
    entry.last_used = ++pool.clock;
    entry.captured = false;
    entry.active_leases = 0;
    pool.by_stream.emplace(key, entry);
  }
  refill_spares_locked(pool, dev_idx, stream);
}

CublasHandleLease acquire_bf16_cublas_handle(int dev_idx, cudaStream_t stream) {
  TORCH_CHECK(
      dev_idx >= 0 && dev_idx < 64,
      "attpatt_v100: invalid CUDA device index: ", dev_idx);
  auto& pool = bf16_cublas_pool();
  const Bf16CublasKey key{dev_idx, reinterpret_cast<uintptr_t>(stream)};
  cublasHandle_t handle = nullptr;
  cudaEvent_t done_event = nullptr;
  bool capturing = false;
  {
    std::lock_guard<std::mutex> lock(pool.mu);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    capturing =
        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone);
    auto it = pool.by_stream.find(key);
    if (it != pool.by_stream.end()) {
      it->second.last_used = ++pool.clock;
      if (capturing) it->second.captured = true;
      ++it->second.active_leases;
      handle = it->second.handle;
      done_event = it->second.done_event;
      if (!capturing) {
        refill_spares_locked(pool, dev_idx, stream);
      }
    } else if (capturing) {
      TORCH_CHECK(
          !pool.spares[dev_idx].empty(),
          "attpatt_v100: exhausted pre-warmed cuBLAS handles during CUDA graph "
          "capture on device ", dev_idx,
          "; run at least one eager weight pack or forward pass on this stream first");
      Bf16CublasEntry entry = pool.spares[dev_idx].back();
      pool.spares[dev_idx].pop_back();
      entry.last_used = ++pool.clock;
      entry.captured = true;
      entry.active_leases = 1;
      handle = entry.handle;
      done_event = entry.done_event;
      pool.by_stream.emplace(key, entry);
    } else {
      Bf16CublasEntry entry;
      if (!try_recycle_lru_stream_entry_locked(
              pool, dev_idx, key.stream, entry)) {
        entry = create_prewarmed_cublas_entry(dev_idx, stream);
      }
      entry.last_used = ++pool.clock;
      entry.captured = false;
      entry.active_leases = 1;
      handle = entry.handle;
      done_event = entry.done_event;
      pool.by_stream.emplace(key, entry);
      refill_spares_locked(pool, dev_idx, stream);
    }
  }
  CublasHandleLease lease(&pool, key, stream, handle, done_event, capturing);
  check_bf16_cublas(cublasSetStream(handle, stream), "cublasSetStream");
  return lease;
}

__device__ __forceinline__ float ro_fmax_and_nonfinite_bf16x2(
    float amax, uint32_t b2_bits, uint32_t& nonfinite) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  if ((u0 & 0x7F80u) == 0x7F80u) {
    nonfinite = 1u;
  } else {
    amax = fmaxf(amax, fabsf(volta_bf16::core::bf16_to_f32_fast(u0)));
  }
  if ((u1 & 0x7F80u) == 0x7F80u) {
    nonfinite = 1u;
  } else {
    amax = fmaxf(amax, fabsf(volta_bf16::core::bf16_to_f32_fast(u1)));
  }
  return amax;
}

__device__ __forceinline__ uint32_t bf16x2_ldexp_to_half2_bits(
    uint32_t b2_bits, int shift) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  const float f0 = volta_bf16::core::bf16_to_f32_fast(u0);
  const float f1 = volta_bf16::core::bf16_to_f32_fast(u1);
  const __half2 h2 = __floats2half2_rn(ldexpf(f0, shift), ldexpf(f1, shift));
  uint32_t out_bits;
  std::memcpy(&out_bits, &h2, sizeof(out_bits));
  return out_bits;
}

__device__ __forceinline__ uint64_t ro_count_lossy_bf16x2(uint32_t b2_bits, int shift) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  const float f0 = volta_bf16::core::bf16_to_f32_fast(u0);
  const float f1 = volta_bf16::core::bf16_to_f32_fast(u1);
  const __half2 h2 = __floats2half2_rn(ldexpf(f0, shift), ldexpf(f1, shift));
  const float2 hf = __half22float2(h2);
  const __nv_bfloat162 r2 = __floats2bfloat162_rn(
      ldexpf(hf.x, -shift), ldexpf(hf.y, -shift));
  uint32_t r2_bits;
  std::memcpy(&r2_bits, &r2, sizeof(r2_bits));
  const uint16_t r0 = static_cast<uint16_t>(r2_bits & 0xFFFFu);
  const uint16_t r1 = static_cast<uint16_t>(r2_bits >> 16);
  const bool loss0 = ((u0 & 0x7F80u) == 0x7F80u) || (r0 != u0);
  const bool loss1 = ((u1 & 0x7F80u) == 0x7F80u) || (r1 != u1);
  return static_cast<uint64_t>(loss0) + static_cast<uint64_t>(loss1);
}

// ---------------------------------------------------------------------------
// Read-only pre-check kernels: NEVER mutate w_buf before validating finite & loss
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) bf16_ro_amax_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ max_bits_ws,
    uint32_t* __restrict__ nonfinite_flag,
    int64_t numel8) {
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  float amax = 0.0f;
  uint32_t nonfinite = 0u;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel8;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint4 v = __ldg(xv + i);
    amax = ro_fmax_and_nonfinite_bf16x2(amax, v.x, nonfinite);
    amax = ro_fmax_and_nonfinite_bf16x2(amax, v.y, nonfinite);
    amax = ro_fmax_and_nonfinite_bf16x2(amax, v.z, nonfinite);
    amax = ro_fmax_and_nonfinite_bf16x2(amax, v.w, nonfinite);
  }
  if (__any_sync(0xFFFFFFFFu, nonfinite != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(nonfinite_flag, 1u);
  }
  __shared__ float smem[32];
  amax = volta_bf16::core::block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.0f) {
    atomicMax(max_bits_ws, __float_as_uint(amax));
  }
}

__global__ void __launch_bounds__(256) bf16_ro_amax_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ max_bits_ws,
    uint32_t* __restrict__ nonfinite_flag,
    int64_t numel) {
  float amax = 0.0f;
  uint32_t nonfinite = 0u;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint16_t u = volta_bf16::core::bf16_to_u16(__ldg(x + i));
    if ((u & 0x7F80u) == 0x7F80u) {
      nonfinite = 1u;
    } else {
      amax = fmaxf(amax, fabsf(volta_bf16::core::bf16_to_f32_fast(u)));
    }
  }
  if (__any_sync(0xFFFFFFFFu, nonfinite != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(nonfinite_flag, 1u);
  }
  __shared__ float smem[32];
  amax = volta_bf16::core::block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.0f) {
    atomicMax(max_bits_ws, __float_as_uint(amax));
  }
}

// Single-pass in-place per-tensor conversion reusing Pass 1 ew_tensor directly.
// Single __restrict__ buffer avoids dual-pointer restrict aliasing UB.
__global__ void __launch_bounds__(256) bf16_tensor_convert_inplace_vec_kernel(
    uint4* __restrict__ buf,
    const int16_t* __restrict__ tensor_exp,
    int64_t numel8) {
  const int shift = -static_cast<int>(__ldg(tensor_exp));
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel8;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint4 v = buf[i];
    uint4 out;
    out.x = bf16x2_ldexp_to_half2_bits(v.x, shift);
    out.y = bf16x2_ldexp_to_half2_bits(v.y, shift);
    out.z = bf16x2_ldexp_to_half2_bits(v.z, shift);
    out.w = bf16x2_ldexp_to_half2_bits(v.w, shift);
    buf[i] = out;
  }
}

__global__ void __launch_bounds__(256) bf16_tensor_convert_inplace_general_kernel(
    uint16_t* __restrict__ buf,
    const int16_t* __restrict__ tensor_exp,
    int64_t numel) {
  const int shift = -static_cast<int>(__ldg(tensor_exp));
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float f = volta_bf16::core::bf16_to_f32_fast(buf[i]);
    const __half h = __float2half_rn(ldexpf(f, shift));
    uint16_t out_bits;
    std::memcpy(&out_bits, &h, sizeof(out_bits));
    buf[i] = out_bits;
  }
}

// Read-only per-row max_abs_err audit for tiny subnormal-rounded elements.
__global__ void __launch_bounds__(256) bf16_ro_rows_max_err_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ max_err_bits_out,
    int64_t N,
    int64_t K,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= N) return;
  const __nv_bfloat16* row_ptr = x + row * K;
  float amax = 0.0f;
  for (int64_t c = threadIdx.x; c < K; c += blockDim.x) {
    const float f = __bfloat162float(__ldg(row_ptr + c));
    if (volta_bf16::core::is_finite_f32(f)) amax = fmaxf(amax, fabsf(f));
  }
  __shared__ float smem[32];
  amax = volta_bf16::core::block_max_f32(amax, smem);
  __shared__ int s_shift;
  if (threadIdx.x == 0) {
    s_shift = -volta_bf16::core::compute_scale_exp(amax, target_exp);
  }
  __syncthreads();
  const int shift = s_shift;
  float max_err = 0.0f;
  for (int64_t c = threadIdx.x; c < K; c += blockDim.x) {
    const __nv_bfloat16 bx = __ldg(row_ptr + c);
    const __half h = volta_bf16::core::bf16_ldexp_to_half(bx, shift);
    const __nv_bfloat16 recon = volta_bf16::core::half_ldexp_to_bf16(h, -shift);
    if (volta_bf16::core::bf16_to_u16(recon) != volta_bf16::core::bf16_to_u16(bx)) {
      const float err = fabsf(__bfloat162float(bx) - __bfloat162float(recon));
      max_err = fmaxf(max_err, err);
    }
  }
  max_err = volta_bf16::core::block_max_f32(max_err, smem);
  if (threadIdx.x == 0 && max_err > 0.0f) {
    atomicMax(max_err_bits_out, __float_as_uint(max_err));
  }
}

__global__ void __launch_bounds__(32) bf16_ro_finalize_exp_kernel(
    const uint32_t* __restrict__ max_bits_ws,
    int16_t* __restrict__ tensor_exp_out,
    int target_exp) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const float amax = __uint_as_float(*max_bits_ws);
    *tensor_exp_out = static_cast<int16_t>(
        volta_bf16::core::compute_scale_exp(amax, target_exp));
  }
}

__global__ void __launch_bounds__(256) bf16_ro_audit_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ tensor_exp,
    uint64_t* __restrict__ loss_count_out,
    int64_t numel8) {
  const int shift = -static_cast<int>(__ldg(tensor_exp));
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  uint64_t local_loss = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel8;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint4 v = __ldg(xv + i);
    local_loss += ro_count_lossy_bf16x2(v.x, shift);
    local_loss += ro_count_lossy_bf16x2(v.y, shift);
    local_loss += ro_count_lossy_bf16x2(v.z, shift);
    local_loss += ro_count_lossy_bf16x2(v.w, shift);
  }
  __shared__ uint64_t smem[32];
  const uint64_t block_loss = volta_bf16::core::block_sum_u64(local_loss, smem);
  if (threadIdx.x == 0 && block_loss != 0ULL) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(loss_count_out),
        static_cast<unsigned long long>(block_loss));
  }
}

__global__ void __launch_bounds__(256) bf16_ro_audit_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ tensor_exp,
    uint64_t* __restrict__ loss_count_out,
    int64_t numel) {
  const int shift = -static_cast<int>(__ldg(tensor_exp));
  uint64_t local_loss = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    local_loss += volta_bf16::core::is_bf16_pack_lossy(__ldg(x + i), shift)
                      ? 1ULL
                      : 0ULL;
  }
  __shared__ uint64_t smem[32];
  const uint64_t block_loss = volta_bf16::core::block_sum_u64(local_loss, smem);
  if (threadIdx.x == 0 && block_loss != 0ULL) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(loss_count_out),
        static_cast<unsigned long long>(block_loss));
  }
}

// ---------------------------------------------------------------------------
// FP32 output ldexp epilogue (for head_dtype=float32 / DLM exact logits)
// ---------------------------------------------------------------------------
template <bool BIAS_IS_FP32>
__global__ void __launch_bounds__(256) bf16_epilogue_ldexp_2d_f32_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    const void* __restrict__ bias_v,
    float* __restrict__ out,
    int64_t M,
    int64_t Nc,
    int64_t out_sm,
    int eb_scalar) {
  const int64_t total = M * Nc;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc;
    const int64_t n = idx - m * Nc;
    const int e = static_cast<int>(__ldg(ea + m)) +
                  (eb != nullptr ? static_cast<int>(__ldg(eb + n)) : eb_scalar);
    float v = ldexpf(c_fp32[idx], e);
    if (bias_v != nullptr) {
      if constexpr (BIAS_IS_FP32) {
        v += __ldg(reinterpret_cast<const float*>(bias_v) + n);
      } else {
        v += __bfloat162float(
            __ldg(reinterpret_cast<const __nv_bfloat16*>(bias_v) + n));
      }
    }
    out[m * out_sm + n] = v;
  }
}

template <bool OUT_FP32>
at::Tensor bf16_linear_rowcol_impl(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb) {
  TORCH_CHECK(
      x_bf16.is_cuda() && x_bf16.dtype() == torch::kBFloat16 && x_bf16.dim() >= 1,
      "bf16_linear_rowcol expects CUDA bfloat16 input with dim >= 1");
  const auto dev = x_bf16.device();
  TORCH_CHECK(
      w16.is_cuda() && w16.device() == dev && w16.dtype() == torch::kFloat16 &&
          w16.dim() == 2 && w16.stride(1) == 1 && w16.stride(0) >= w16.size(1),
      "bf16_linear_rowcol expects row-major 2D CUDA float16 packed weight on same device");
  const int64_t N = w16.size(0);
  const int64_t K = w16.size(1);
  TORCH_CHECK(
      x_bf16.size(-1) == K,
      "bf16_linear_rowcol K mismatch: x.size(-1)=", x_bf16.size(-1), " vs w.size(1)=", K);

  const bool has_ew_rows = ew_rows.has_value() && ew_rows->defined();
  at::Tensor ew_rows_c;
  const int16_t* eb_base = nullptr;
  if (has_ew_rows) {
    TORCH_CHECK(
        ew_rows->is_cuda() && ew_rows->device() == dev &&
            ew_rows->dtype() == torch::kInt16 && ew_rows->dim() == 1 &&
            ew_rows->size(0) == N,
        "bf16_linear_rowcol ew_rows must be 1D CUDA int16 of length N");
    ew_rows_c = ew_rows->contiguous();
    eb_base = ew_rows_c.data_ptr<int16_t>();
  }

  const bool has_bias = bias.has_value() && bias->defined();
  at::Tensor bias_c;
  bool bias_is_f32 = false;
  if (has_bias) {
    const auto& b = bias.value();
    TORCH_CHECK(
        b.is_cuda() && b.device() == dev && b.dim() == 1 && b.size(0) == N,
        "bf16_linear_rowcol bias must be 1D CUDA tensor of length N on same device");
    if constexpr (OUT_FP32) {
      TORCH_CHECK(
          b.dtype() == torch::kBFloat16 || b.dtype() == torch::kFloat32,
          "bf16_linear_rowcol_f32 bias must be bfloat16 or float32");
      bias_is_f32 = (b.dtype() == torch::kFloat32);
    } else {
      TORCH_CHECK(
          b.dtype() == torch::kBFloat16,
          "bf16_linear_rowcol bias must be bfloat16");
    }
    bias_c = b.contiguous();
  }

  auto out_sizes = x_bf16.sizes().vec();
  out_sizes.back() = N;
  const auto out_dtype = OUT_FP32 ? torch::kFloat32 : torch::kBFloat16;
  at::Tensor out = at::empty(out_sizes, x_bf16.options().dtype(out_dtype));
  const int64_t M = (K > 0) ? (x_bf16.numel() / K) : (out.numel() / std::max<int64_t>(1, N));
  if (M == 0 || N == 0) {
    return out;
  }
  if (K == 0) {
    if (has_bias) {
      out.view({M, N}).copy_(bias_c.to(out_dtype).unsqueeze(0).expand({M, N}));
    } else {
      out.zero_();
    }
    return out;
  }

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();

  at::Tensor x2;
  if (x_bf16.dim() == 2 && x_bf16.stride(1) == 1 && x_bf16.stride(0) >= K) {
    x2 = x_bf16;
  } else {
    x2 = x_bf16.contiguous().view({M, K});
  }

  at::Tensor a16 = at::empty({M, K}, x_bf16.options().dtype(torch::kFloat16));
  at::Tensor ea = at::empty({M}, x_bf16.options().dtype(torch::kInt16));
  check_bf16_cuda(
      volta_bf16::core::quantize_rows(
          reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr()),
          reinterpret_cast<__half*>(a16.data_ptr()),
          ea.data_ptr<int16_t>(),
          M, K, x2.stride(0), x2.stride(1), K,
          volta_bf16::core::kDefaultTargetExp, stream),
      "quantize_rows");

  const int64_t chunk_bytes =
      std::max<int64_t>(16, chunk_mb) * 1024LL * 1024LL;
  const int64_t total_fp32_bytes = M * N * static_cast<int64_t>(sizeof(float));
  int64_t n_chunk = N;
  int64_t m_chunk = M;
  if (total_fp32_bytes > chunk_bytes) {
    const int64_t max_elems = chunk_bytes / static_cast<int64_t>(sizeof(float));
    const int64_t nc = max_elems / std::max<int64_t>(1, M);
    if (nc >= 128) {
      n_chunk = std::min<int64_t>(N, (nc / 128) * 128);
    } else {
      n_chunk = std::min<int64_t>(N, 128);
      const int64_t mc = max_elems / std::max<int64_t>(1, n_chunk);
      m_chunk = std::max<int64_t>(
          1, std::min<int64_t>(M, (mc >= 64) ? ((mc / 64) * 64) : mc));
    }
  }

  at::Tensor scratch = at::empty({m_chunk, n_chunk}, x_bf16.options().dtype(torch::kFloat32));
  CublasHandleLease cublas_lease = acquire_bf16_cublas_handle(dev.index(), stream);
  cublasHandle_t handle = cublas_lease.handle;
  const __half* a_base = reinterpret_cast<const __half*>(a16.data_ptr());
  const __half* w_base = reinterpret_cast<const __half*>(w16.data_ptr());
  const int64_t ldw = w16.stride(0);
  const int16_t* ea_base = ea.data_ptr<int16_t>();
  const int eb_s = has_ew_rows ? 0 : static_cast<int>(ew_scalar);

  for (int64_t m0 = 0; m0 < M; m0 += m_chunk) {
    const int64_t mc = std::min<int64_t>(m_chunk, M - m0);
    for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
      const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
      float* c_ptr = scratch.data_ptr<float>();
      check_bf16_cublas(
          volta_bf16::core::cublas_gemm_16f_to_32f(
              handle,
              /*b_is_row_major=*/false,
              /*a_is_row_major=*/true,
              mc, nc, K,
              w_base + n0 * ldw, ldw,
              a_base + m0 * K, K,
              c_ptr, nc,
              1.0f),
          "cublas_gemm_16f_to_32f");

      const int16_t* eb_slice = eb_base ? (eb_base + n0) : nullptr;
      if constexpr (OUT_FP32) {
        float* out_ptr = out.data_ptr<float>() + m0 * N + n0;
        const int64_t total = mc * nc;
        const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
        if (has_bias && bias_is_f32) {
          bf16_epilogue_ldexp_2d_f32_kernel<true><<<blocks, 256, 0, stream>>>(
              c_ptr, ea_base + m0, eb_slice,
              bias_c.data_ptr<float>() + n0,
              out_ptr, mc, nc, N, eb_s);
        } else {
          const void* b_ptr = has_bias
              ? static_cast<const void*>(
                    reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr()) + n0)
              : nullptr;
          bf16_epilogue_ldexp_2d_f32_kernel<false><<<blocks, 256, 0, stream>>>(
              c_ptr, ea_base + m0, eb_slice,
              b_ptr, out_ptr, mc, nc, N, eb_s);
        }
        check_bf16_cuda(cudaGetLastError(), "epilogue_ldexp_2d_f32");
      } else {
        const __nv_bfloat16* b_ptr = has_bias
            ? (reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr()) + n0)
            : nullptr;
        __nv_bfloat16* out_ptr =
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) + m0 * N + n0;
        check_bf16_cuda(
            volta_bf16::core::epilogue_ldexp_2d(
                c_ptr,
                ea_base + m0,
                eb_slice,
                b_ptr,
                /*bias_sm=*/0,
                /*bias_sn=*/has_bias ? 1 : 0,
                out_ptr,
                mc, nc,
                /*out_sm=*/N,
                /*out_sn=*/1,
                /*alpha=*/1.0f,
                /*beta=*/has_bias ? 1.0f : 0.0f,
                stream,
                eb_s),
            "epilogue_ldexp_2d");
      }
    }
  }
  return out;
}

}  // namespace

std::tuple<at::Tensor, int64_t, int64_t, double> bf16_pack_weight_inplace_auto(
    at::Tensor& w_buf,
    at::Tensor& max_bits_ws,
    int64_t target_exp) {
  TORCH_CHECK(
      w_buf.is_cuda() && w_buf.dtype() == torch::kBFloat16 &&
          w_buf.dim() == 2 && w_buf.is_contiguous(),
      "bf16_pack_weight_inplace_auto expects contiguous 2D CUDA bfloat16 tensor");
  const auto dev = w_buf.device();
  TORCH_CHECK(
      max_bits_ws.is_cuda() && max_bits_ws.device() == dev &&
          (max_bits_ws.dtype() == torch::kInt32 || max_bits_ws.dtype() == torch::kUInt32) &&
          max_bits_ws.is_contiguous() && max_bits_ws.numel() >= 1,
      "bf16_pack_weight_inplace_auto expects contiguous CUDA int32/uint32 max_bits_ws (>=1 elem)");
  TORCH_CHECK(
      target_exp >= -1000 && target_exp <= 1000,
      "bf16_pack_weight_inplace_auto target_exp out of range: ", target_exp);

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  // Pre-warm per-device cuBLAS handle + capture spare pool at weight load time.
  prewarm_bf16_cublas_for_device(dev.index(), stream);

  const int64_t N = w_buf.size(0);
  const int64_t K = w_buf.size(1);
  const int64_t numel = N * K;
  at::Tensor ew_tensor = at::empty({1}, w_buf.options().dtype(torch::kInt16));
  if (numel == 0) {
    ew_tensor.zero_();
    w_buf.unsafeGetTensorImpl()->bump_version();
    return {ew_tensor, 0, 0, 0.0};
  }

  // [0]: loss_u64, [1]: nonfinite_u32 (low 32b), [2]: max_err_bits_u32 (low 32b)
  at::Tensor audit_dev = at::zeros({3}, w_buf.options().dtype(torch::kInt64));
  uint64_t* audit_u64 = reinterpret_cast<uint64_t*>(audit_dev.data_ptr<int64_t>());
  uint64_t* loss_u64 = audit_u64;
  uint32_t* nonfinite_u32 = reinterpret_cast<uint32_t*>(audit_u64 + 1);
  uint32_t* max_err_bits_u32 = reinterpret_cast<uint32_t*>(audit_u64 + 2);
  uint32_t* max_bits = reinterpret_cast<uint32_t*>(max_bits_ws.data_ptr());
  const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(w_buf.data_ptr());
  __half* y_ptr = reinterpret_cast<__half*>(w_buf.data_ptr());

  // Read-only Pass 1 (amax + non-finite check) + Pass 2 (per-tensor loss precheck).
  check_bf16_cuda(cudaMemsetAsync(max_bits, 0, sizeof(uint32_t), stream), "memset max_bits");
  const bool vec_ok = ((numel & 7) == 0) && volta_bf16::core::is_aligned16(x_ptr);
  if (vec_ok) {
    const int64_t numel8 = numel >> 3;
    const int blocks = static_cast<int>(std::min<int64_t>((numel8 + 255) / 256, 2048));
    bf16_ro_amax_vec_kernel<<<blocks, 256, 0, stream>>>(
        x_ptr, max_bits, nonfinite_u32, numel8);
    bf16_ro_finalize_exp_kernel<<<1, 32, 0, stream>>>(
        max_bits, ew_tensor.data_ptr<int16_t>(), static_cast<int>(target_exp));
    bf16_ro_audit_vec_kernel<<<blocks, 256, 0, stream>>>(
        x_ptr, ew_tensor.data_ptr<int16_t>(), loss_u64, numel8);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((numel + 255) / 256, 2048));
    bf16_ro_amax_general_kernel<<<blocks, 256, 0, stream>>>(
        x_ptr, max_bits, nonfinite_u32, numel);
    bf16_ro_finalize_exp_kernel<<<1, 32, 0, stream>>>(
        max_bits, ew_tensor.data_ptr<int16_t>(), static_cast<int>(target_exp));
    bf16_ro_audit_general_kernel<<<blocks, 256, 0, stream>>>(
        x_ptr, ew_tensor.data_ptr<int16_t>(), loss_u64, numel);
  }
  check_bf16_cuda(cudaGetLastError(), "bf16_ro_precheck");

  uint64_t host_audit[3] = {0ULL, 0ULL, 0ULL};
  check_bf16_cuda(
      cudaMemcpyAsync(
          host_audit, audit_u64, sizeof(host_audit), cudaMemcpyDeviceToHost, stream),
      "memcpy precheck_audit");
  check_bf16_cuda(cudaStreamSynchronize(stream), "sync precheck_audit");

  const uint64_t precheck_loss = host_audit[0];
  const uint32_t nonfinite = static_cast<uint32_t>(host_audit[1] & 0xFFFFFFFFULL);
  TORCH_CHECK(
      nonfinite == 0u,
      "bf16_pack_weight_inplace_auto: non-finite (NaN/Inf) weight detected; "
      "refusing in-place pack so original BF16 tensor remains intact");

  if (precheck_loss == 0ULL) {
    // Single-pass in-place conversion reusing Pass 1 ew_tensor directly (no re-scan).
    if (vec_ok) {
      const int64_t numel8 = numel >> 3;
      const int blocks = static_cast<int>(std::min<int64_t>((numel8 + 255) / 256, 2048));
      bf16_tensor_convert_inplace_vec_kernel<<<blocks, 256, 0, stream>>>(
          reinterpret_cast<uint4*>(w_buf.data_ptr()),
          ew_tensor.data_ptr<int16_t>(),
          numel8);
    } else {
      const int blocks = static_cast<int>(std::min<int64_t>((numel + 255) / 256, 2048));
      bf16_tensor_convert_inplace_general_kernel<<<blocks, 256, 0, stream>>>(
          reinterpret_cast<uint16_t*>(w_buf.data_ptr()),
          ew_tensor.data_ptr<int16_t>(),
          numel);
    }
    check_bf16_cuda(cudaGetLastError(), "bf16_tensor_convert_inplace");
    w_buf.unsafeGetTensorImpl()->bump_version();
    return {ew_tensor, 0, 0, 0.0};
  }

  // Per-row fallback on 100% intact BF16 bytes (already verified NaN/Inf-free):
  // measure exact max_abs_err of any subnormal-rounded elements before overwrite.
  if (N > 0 && K > 0) {
    bf16_ro_rows_max_err_kernel<<<static_cast<int>(N), 256, 0, stream>>>(
        x_ptr, max_err_bits_u32, N, K, static_cast<int>(target_exp));
    check_bf16_cuda(cudaGetLastError(), "bf16_ro_rows_max_err");
  }
  at::Tensor ew_rows = at::empty({N}, w_buf.options().dtype(torch::kInt16));
  check_bf16_cuda(
      volta_bf16::core::pack_rows_bf16_to_fp16_audit(
          x_ptr, y_ptr, ew_rows.data_ptr<int16_t>(), loss_u64,
          N, K, K, 1, K, static_cast<int>(target_exp), stream),
      "pack_rows_bf16_to_fp16_audit");
  check_bf16_cuda(
      cudaMemcpyAsync(
          host_audit, audit_u64, sizeof(host_audit), cudaMemcpyDeviceToHost, stream),
      "memcpy row_audit");
  check_bf16_cuda(cudaStreamSynchronize(stream), "sync row_audit");
  const uint64_t row_loss = host_audit[0];
  const uint32_t max_err_bits = static_cast<uint32_t>(host_audit[2] & 0xFFFFFFFFULL);
  float max_err_f = 0.0f;
  std::memcpy(&max_err_f, &max_err_bits, sizeof(max_err_f));
  w_buf.unsafeGetTensorImpl()->bump_version();
  return {ew_rows, 1, static_cast<int64_t>(row_loss), static_cast<double>(max_err_f)};
}

at::Tensor bf16_unpack_fp16_embedding(
    const at::Tensor& w16,
    const at::Tensor& ew_i16,
    const at::Tensor& indices,
    int64_t padding_idx) {
  TORCH_CHECK(
      w16.is_cuda() && w16.dtype() == torch::kFloat16 &&
          w16.dim() == 2 && w16.stride(1) == 1,
      "bf16_unpack_fp16_embedding expects 2D row-major CUDA float16 w16");
  const auto dev = w16.device();
  const int64_t vocab_size = w16.size(0);
  const int64_t hidden_size = w16.size(1);
  TORCH_CHECK(
      ew_i16.is_cuda() && ew_i16.device() == dev &&
          ew_i16.dtype() == torch::kInt16 && ew_i16.dim() == 1 &&
          (ew_i16.numel() == 1 || ew_i16.numel() == vocab_size),
      "bf16_unpack_fp16_embedding expects 1D CUDA int16 ew_i16 of length 1 or vocab_size");
  TORCH_CHECK(
      indices.is_cuda() && indices.device() == dev &&
          (indices.dtype() == torch::kInt32 || indices.dtype() == torch::kInt64),
      "bf16_unpack_fp16_embedding expects CUDA int32 or int64 indices");

  auto out_sizes = indices.sizes().vec();
  out_sizes.push_back(hidden_size);
  at::Tensor out = at::empty(out_sizes, w16.options().dtype(torch::kBFloat16));
  const int64_t num_indices = indices.numel();
  if (num_indices == 0 || hidden_size == 0) {
    return out;
  }

  c10::DeviceGuard device_guard(dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
  at::Tensor ew_c = ew_i16.contiguous();
  at::Tensor idx_c = indices.contiguous();
  const bool per_row_exp = (ew_c.numel() != 1);

  if (idx_c.dtype() == torch::kInt32) {
    check_bf16_cuda(
        volta_bf16::core::unpack_fp16_embedding_rows_i32(
            reinterpret_cast<const __half*>(w16.data_ptr()),
            ew_c.data_ptr<int16_t>(),
            idx_c.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            num_indices, vocab_size, hidden_size,
            w16.stride(0), hidden_size, per_row_exp, padding_idx, stream),
        "unpack_fp16_embedding_rows_i32");
  } else {
    check_bf16_cuda(
        volta_bf16::core::unpack_fp16_embedding_rows_i64(
            reinterpret_cast<const __half*>(w16.data_ptr()),
            ew_c.data_ptr<int16_t>(),
            idx_c.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            num_indices, vocab_size, hidden_size,
            w16.stride(0), hidden_size, per_row_exp, padding_idx, stream),
        "unpack_fp16_embedding_rows_i64");
  }
  return out;
}

at::Tensor bf16_linear_rowcol(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb) {
  return bf16_linear_rowcol_impl<false>(x_bf16, w16, ew_rows, ew_scalar, bias, chunk_mb);
}

at::Tensor bf16_linear_rowcol_f32(
    const at::Tensor& x_bf16,
    const at::Tensor& w16,
    const c10::optional<at::Tensor>& ew_rows,
    int64_t ew_scalar,
    const c10::optional<at::Tensor>& bias,
    int64_t chunk_mb) {
  return bf16_linear_rowcol_impl<true>(x_bf16, w16, ew_rows, ew_scalar, bias, chunk_mb);
}

}  // namespace attpatt_v100
