// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Zero-Table Prefill GEMM Dispatcher via cuBLASLt (M >= 512, FP16 I/O, strict FP32 accum).
//
// PyTorch's default cuBLAS heuristic on V100 selects suboptimal 128x128 tiles for large prefill GEMMs
// (79-87 TFLOPS vs 90-92.4 TFLOPS at 300W TDP with cuBLASLt algo id=21 256x128 / 128x256 / 128x128).
// Uses an analytical zero-table rule verified via cublasLtMatmulAlgoCheck and cached in-memory per
// (device, M, N, K, has_bias). Strictly CUBLAS_COMPUTE_32F (FP32 accum), zero offline tables,
// zero workspace (splitK=1), and safe fallback (returns false) if AlgoCheck does not accept.
#include <torch/all.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <climits>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace attpatt_v100 {

bool hmma_bm64_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y);

namespace {

struct PrefillKey {
  int32_t dev;
  int64_t M;
  int64_t N;
  int64_t K;
  bool has_bias;
  bool operator==(const PrefillKey& o) const {
    return dev == o.dev && M == o.M && N == o.N && K == o.K && has_bias == o.has_bias;
  }
};

struct PrefillKeyHash {
  size_t operator()(const PrefillKey& k) const {
    size_t h = std::hash<int64_t>{}(k.M);
    h ^= std::hash<int64_t>{}(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>((k.dev << 1) | (k.has_bias ? 1 : 0));
    return h;
  }
};

struct CachedPlan {
  bool valid = false;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  cublasLtMatmulAlgo_t algo{};
};

static std::mutex g_plan_mu;
static std::unordered_map<PrefillKey, std::unique_ptr<CachedPlan>, PrefillKeyHash> g_plans;
static cublasLtHandle_t g_lt_handles[32] = {};

static cublasLtHandle_t get_lt_handle(int32_t dev, bool capturing) {
  if (dev < 0 || dev >= 32) return nullptr;
  std::lock_guard<std::mutex> lock(g_plan_mu);
  if (g_lt_handles[dev] == nullptr) {
    if (capturing) return nullptr;
    if (cublasLtCreate(&g_lt_handles[dev]) != CUBLAS_STATUS_SUCCESS) {
      g_lt_handles[dev] = nullptr;
    }
  }
  return g_lt_handles[dev];
}

struct AlgoSpec {
  int32_t id;
  uint32_t tile;
  uint32_t swz;
  uint32_t stages;
};

static bool try_init_algo(
    cublasLtHandle_t lt,
    cublasLtMatmulDesc_t op,
    cublasLtMatrixLayout_t a,
    cublasLtMatrixLayout_t b,
    cublasLtMatrixLayout_t c,
    const AlgoSpec& spec,
    cublasLtMatmulAlgo_t& out_algo) {
  cublasLtMatmulAlgo_t algo;
  if (cublasLtMatmulAlgoInit(
          lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
          CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F,
          spec.id, &algo) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  uint32_t tile = spec.tile;
  uint32_t stages = spec.stages;
  uint32_t swz = spec.swz;
  uint32_t sk = 1;
  uint32_t red = CUBLASLT_REDUCTION_SCHEME_NONE;
  uint32_t cust = 0;
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
  cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cust, sizeof(cust));

  cublasLtMatmulHeuristicResult_t res{};
  if (cublasLtMatmulAlgoCheck(lt, op, a, b, c, c, &algo, &res) == CUBLAS_STATUS_SUCCESS &&
      res.state == CUBLAS_STATUS_SUCCESS &&
      res.workspaceSize == 0) {
    out_algo = algo;
    return true;
  }
  return false;
}

static const CachedPlan* get_or_build_plan(
    cublasLtHandle_t lt, int32_t dev, int64_t M, int64_t N, int64_t K, bool has_bias, bool capturing) {
  const PrefillKey key{dev, M, N, K, has_bias};
  std::lock_guard<std::mutex> lock(g_plan_mu);
  auto it = g_plans.find(key);
  if (it != g_plans.end()) return it->second.get();
  if (capturing) return nullptr;

  auto plan = std::make_unique<CachedPlan>();
  if (cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    CachedPlan* raw = plan.get();
    g_plans.emplace(key, std::move(plan));
    return raw;
  }
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (has_bias) {
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    cudaDataType_t bt = CUDA_R_16F;
    cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt));
  }
  cublasLtMatrixLayoutCreate(&plan->a, CUDA_R_16F, K, N, K);
  cublasLtMatrixLayoutCreate(&plan->b, CUDA_R_16F, K, M, K);
  cublasLtMatrixLayoutCreate(&plan->c, CUDA_R_16F, N, M, N);

  // V8.2 Strictly-Winning Zero-Workspace Analytical Rules (300W TDP random-data sweep vs cublasGemmEx,
  // ALL sk=1, red=0, strict FP32 accum, 100% bitwise deterministic, zero workspace!).
  // Keep in sync with prefill_gemm_eligible(M, N, K) in vllm/attpatt_v100/ops.py.
  AlgoSpec specs[4];
  int nspec = 0;
  constexpr uint32_t STG_UNDEF = CUBLASLT_MATMUL_STAGES_UNDEFINED;
  if (M <= 192) {
    // Mid-batch wide-N decode (129 <= M <= 192, N >= 12288): algo 21 128x128
    specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
  } else if (M <= 384) {
    if (N == 4608 && K == 3584) {
      // Dream-7B QKV B=1 (4608x3584, bias): id=21 256x128 swz=1
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    }
  } else if (M >= 512 && M < 1024) {
    if (N == 12288 && K == 4096) {
      // LLaDA-8B QKV L=568/576 (12288x4096): id=21 256x128 swz=1
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4096 && K >= 10000) {
      // Qwen3-8B / LLaDA-8B Down L=512..576 (4096x12288): id=21 256x128 swz=0 (-0.73 ms vs swz=1)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    } else if (N >= 5120 && N <= 8192 && K == 4096) {
      // Qwen3-8B QKV L=512 (6144x4096): id=3 128x128 swz=1 stg=7 (-1.15 ms)
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N == 4096 && K == 4096) {
      // Qwen3-8B / LLaDA-8B O-proj L=512..576 (4096x4096): id=21 256x128 swz=1 (-0.40 ms vs swz=0)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (K <= 3072 && N >= 12288 && N <= 19456) {
      // Qwen3.5-4B GDNin (12288/12352x2560) & GU (18432x2560) L=512: id=21 128x128 swz=0
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (K <= 3072 && N >= 2048 && N <= 2560) {
      // Gemma-4-E4B Shared Q L=512 (2048x2560): id=3 128x64 swz=0 (-0.14 ms)
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x64, 0, STG_UNDEF};
    }
  } else if (M >= 1024 && M < 3072) {
    if (N >= 20480 && K == 4096) {
      // Qwen3-8B GU L=2048 (24576x4096): id=3 128x128 swz=1 stg=7 (-1.14 ms)
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N == 12288 && K == 4096) {
      // LLaDA-8B QKV B=4/B=8 (12288x4096): id=21 256x128 swz=1
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4096 && K >= 10000) {
      // LLaDA-8B / Qwen3-8B Down (4096x12288): id=21 256x128 swz=1 (-1.8 to -4.4 ms vs PyTorch 128x128)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4608 && K == 3584) {
      // Dream-7B QKV B=4 (4608x3584, bias): id=3 128x128 swz=1 (-1.5 ms E2E vs PyTorch heuristic)
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N == 3584 && K == 3584) {
      // Dream-7B O-proj B=4 (3584x3584): id=21 256x128 swz=0
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    } else if (N >= 32768 && K == 3584 && M >= 2048) {
      // Dream-7B GU B=8 (37888x3584): id=21 256x128 swz=1 (-2.1 ms)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4096 && K == 4096) {
      // LLaDA-8B / Qwen3-8B O-proj (4096x4096): id=21 256x128 swz=1 (-0.49 to -1.45 ms)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (K <= 3072 && N >= 12288) {
      // Qwen3.5-4B GDNin (12288/12352), GU (18432), Gemma-4 GU (20480) L=2048: id=21 128x128 swz=0 (-0.4 to -2.4 ms)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (N <= 3072 && K >= 9000 && K <= 9728) {
      // Qwen3.5-4B Down L=2048 (2560x9216): id=21 256x128 swz=0 (90.0 TF, -1.44 ms!)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    } else if (N <= 3072 && K >= 10000 && K <= 11264) {
      // Gemma-4 Down L=2048 (2560x10240): id=21 128x128 swz=0 (-0.92 ms)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (N <= 3072 && K == 4096) {
      // Qwen3.5 GDNo & Gemma-4 O_FULL L=2048 (2560x4096): id=21 256x128 swz=0 (90.5 TF, -0.31 ms)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    } else if (N <= 3072 && K == 2048) {
      // Gemma-4 O_SW L=2048 (2560x2048): id=21 256x128 swz=1 (-0.32 ms)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (K <= 3072 && N >= 3072 && N <= 4096) {
      // Gemma-4 QKV_SW L=2048 (3072x2560): id=3 128x128 swz=0 stg=7 (-0.12 ms)
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 0, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    }
  } else if (M >= 3072) {
    if (N >= 20480 && K == 4096) {
      // Qwen3-8B GU L=4096 (24576x4096): id=21 256x128 swz=1 (88.6 TF, -6.20 ms!)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4096 && K == 4096) {
      // Qwen3-8B O-proj L=4096 (4096x4096): id=3 128x128 swz=1 stg=7 (-2.66 ms)
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N >= 5120 && N <= 8192 && K == 4096) {
      // Qwen3-8B QKV L=4096 (6144x4096): id=21 128x128 swz=0 (-0.29 ms)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (K <= 3072 && N >= 16384) {
      // Qwen3.5 GU (18432) & Gemma-4 GU (20480) L=4096: id=3 256x128 swz=1 (-2.81 / -5.35 ms!)
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (K <= 3072 && N >= 10240 && N < 16384) {
      // Qwen3.5 GDNin (12288/12352) & QKV (10240) L=4096: id=21 128x128 swz=0 (-1.27 / -0.28 ms!)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (K <= 3072 && N >= 2048 && N <= 2560) {
      // Gemma-4 Shared Q L=4096 (2048x2560): id=3 128x128 swz=1 stg=7 (-1.16 ms!)
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N <= 3072 && K >= 10000 && K <= 11264) {
      // Gemma-4 Down L=4096 (2560x10240): id=21 128x128 swz=0 (-1.74 ms!)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (N <= 3072 && (K == 4096 || K == 2048)) {
      // Qwen3.5 GDNo, Gemma-4 O_SW & O_FULL L=4096: id=21 256x128 swz=0 (-0.46 / -0.26 / -0.12 ms)
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    }
  }
  // All other shapes fall back cleanly to cublasGemmEx with zero overhead!

  for (int i = 0; i < nspec; ++i) {
    if (try_init_algo(lt, plan->op, plan->a, plan->b, plan->c, specs[i], plan->algo)) {
      plan->valid = true;
      break;
    }
  }
  if (!plan->valid) {
    cublasLtMatrixLayoutDestroy(plan->a);
    cublasLtMatrixLayoutDestroy(plan->b);
    cublasLtMatrixLayoutDestroy(plan->c);
    cublasLtMatmulDescDestroy(plan->op);
    plan->op = nullptr;
    plan->a = plan->b = plan->c = nullptr;
  }
  CachedPlan* raw = plan.get();
  g_plans.emplace(key, std::move(plan));
  return raw;
}

}  // namespace

bool prefill_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y) {
  if (!x.is_cuda() || !w.is_cuda() || !y.is_cuda()) return false;
  if (x.device() != w.device() || x.device() != y.device()) return false;
  if (x.dtype() != torch::kFloat16 || w.dtype() != torch::kFloat16 || y.dtype() != torch::kFloat16) return false;
  if (!x.is_contiguous() || !w.is_contiguous() || !y.is_contiguous()) return false;
  if (x.dim() != 2 || w.dim() != 2 || y.dim() != 2) return false;
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w.size(0);
  if (w.size(1) != K || y.size(0) != M || y.size(1) != N) return false;
  if (M <= 0 || N <= 0 || K <= 0 || M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) return false;
  // Hand-written BM=64 BN=128 BK=64 Volta HMMA.884 GEMM for non-128-multiple M
  // (beats F.linear 1.06x-1.45x across LLaDA-8B / Dream-7B B=1 shapes, zero Memset/split-K!).
  if ((N & 127) == 0 && (K & 63) == 0) {
    const bool bm64_hit =
        (M >= 193 && M <= 384 &&
         ((N == 4096 && K >= 10000) ||
          (N == 4096 && K == 4096 && M > 256) ||
          (N == 12288 && K == 4096) ||
          (N == 24576 && K == 4096) ||
          (N == 3584 && K == 3584 && M > 256) ||
          (N == 3584 && K >= 16384 && M > 256))) ||
        (M > 512 && M <= 640 && N == 4608 && K == 3584);
    if (bm64_hit) {
      if (hmma_bm64_gemm_fp16(x, w, bias, y)) return true;
    }
  }
  const bool mid_m_ok =
      (M >= 129 && M <= 192 && N >= 12288) ||
      (M >= 193 && M <= 384 && N == 4608 && K == 3584);
  if ((M < 512 && !mid_m_ok) || (N & 7) != 0 || (K & 7) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(y.data_ptr()) & 15) != 0) {
    return false;
  }
  const bool has_bias = bias.has_value() && bias.value().defined();
  const void* bias_ptr = nullptr;
  if (has_bias) {
    const auto& b = bias.value();
    if (!b.is_cuda() || b.device() != x.device() || b.dtype() != torch::kFloat16 ||
        !b.is_contiguous() || b.numel() != N) {
      return false;
    }
    bias_ptr = b.data_ptr();
    if ((reinterpret_cast<uintptr_t>(bias_ptr) & 15) != 0) return false;
  }

  c10::DeviceGuard device_guard(x.device());
  const int32_t dev = x.device().index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
  cublasLtHandle_t lt = get_lt_handle(dev, capturing);
  if (lt == nullptr) return false;
  const CachedPlan* plan_ptr = get_or_build_plan(lt, dev, M, N, K, has_bias, capturing);
  if (plan_ptr == nullptr || !plan_ptr->valid) return false;
  const CachedPlan& plan = *plan_ptr;

  if (has_bias) {
    std::lock_guard<std::mutex> lock(g_plan_mu);
    cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        lt, plan.op, &alpha, w.data_ptr(), plan.a, x.data_ptr(), plan.b,
        &beta, y.data_ptr(), plan.c, y.data_ptr(), plan.c,
        &plan.algo, nullptr, 0, stream);
    return st == CUBLAS_STATUS_SUCCESS;
  }
  float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, plan.op, &alpha, w.data_ptr(), plan.a, x.data_ptr(), plan.b,
      &beta, y.data_ptr(), plan.c, y.data_ptr(), plan.c,
      &plan.algo, nullptr, 0, stream);
  return st == CUBLAS_STATUS_SUCCESS;
}

}  // namespace attpatt_v100
