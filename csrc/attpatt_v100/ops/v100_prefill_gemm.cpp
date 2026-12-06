// SPDX-License-Identifier: Apache-2.0
// V100 (sm_70) Zero-Table Prefill GEMM Dispatcher via cuBLASLt (M >= 512, FP16 I/O, strict FP32 accum).
//
// PyTorch's default cuBLAS heuristic on V100 selects suboptimal 128x128 tiles for large prefill GEMMs
// (79-87 TFLOPS vs 90-92.4 TFLOPS at 300W TDP with cuBLASLt algo id=21 256x128 / 128x256 / 128x128).
// Uses an analytical zero-table rule verified via cublasLtMatmulAlgoCheck and cached in-memory per
// (device, M, N, K, has_bias). Strictly CUBLAS_COMPUTE_32F (FP32 accum), zero offline tables,
// zero workspace (splitK=1), and safe fallback (returns false) if AlgoCheck does not accept.
#include <torch/all.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace attpatt_v100 {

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
static std::unordered_map<PrefillKey, CachedPlan, PrefillKeyHash> g_plans;
static cublasLtHandle_t g_lt_handles[32] = {};

static cublasLtHandle_t get_lt_handle(int32_t dev) {
  if (dev < 0 || dev >= 32) return nullptr;
  std::lock_guard<std::mutex> lock(g_plan_mu);
  if (g_lt_handles[dev] == nullptr) {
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
  uint32_t stages = CUBLASLT_MATMUL_STAGES_UNDEFINED;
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

static const CachedPlan& get_or_build_plan(
    cublasLtHandle_t lt, int32_t dev, int64_t M, int64_t N, int64_t K, bool has_bias) {
  const PrefillKey key{dev, M, N, K, has_bias};
  std::lock_guard<std::mutex> lock(g_plan_mu);
  auto it = g_plans.find(key);
  if (it != g_plans.end()) return it->second;

  CachedPlan plan;
  if (cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return g_plans.emplace(key, plan).first->second;
  }
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if (has_bias) {
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    cudaDataType_t bt = CUDA_R_16F;
    cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
    cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt));
  }
  cublasLtMatrixLayoutCreate(&plan.a, CUDA_R_16F, K, N, K);
  cublasLtMatrixLayoutCreate(&plan.b, CUDA_R_16F, K, M, K);
  cublasLtMatrixLayoutCreate(&plan.c, CUDA_R_16F, N, M, N);

  // Analytical V100 sm_70 tile priority (measured 90.2-92.4 TFLOPS @ 300W TDP across all 4 models):
  //   tile 24 = 256x128 (N x M), tile 20 = 128x256 (N x M), tile 23 = 128x128
  AlgoSpec specs[4];
  int nspec = 0;
  if (K <= 3072 && N >= 16384) {
    specs[nspec++] = {3, 24, 1};
    specs[nspec++] = {21, 24, 0};
  } else if (N <= 3072 && K >= 4096) {
    specs[nspec++] = {21, 20, 0};
    specs[nspec++] = {21, 24, 0};
    specs[nspec++] = {21, 23, 0};
  } else if (N <= 6144 && K <= 5120) {
    specs[nspec++] = {21, 24, 0};
    specs[nspec++] = {21, 20, 0};
    specs[nspec++] = {21, 23, 0};
  } else {
    specs[nspec++] = {21, 24, 0};
    specs[nspec++] = {21, 20, 0};
    specs[nspec++] = {21, 23, 0};
  }

  for (int i = 0; i < nspec; ++i) {
    if (try_init_algo(lt, plan.op, plan.a, plan.b, plan.c, specs[i], plan.algo)) {
      plan.valid = true;
      break;
    }
  }
  if (!plan.valid) {
    cublasLtMatrixLayoutDestroy(plan.a);
    cublasLtMatrixLayoutDestroy(plan.b);
    cublasLtMatrixLayoutDestroy(plan.c);
    cublasLtMatmulDescDestroy(plan.op);
    plan.op = nullptr;
    plan.a = plan.b = plan.c = nullptr;
  }
  return g_plans.emplace(key, plan).first->second;
}

}  // namespace

bool prefill_gemm_fp16(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y) {
  if (!x.is_cuda() || !w.is_cuda() || !y.is_cuda()) return false;
  if (x.dtype() != torch::kFloat16 || w.dtype() != torch::kFloat16 || y.dtype() != torch::kFloat16) return false;
  if (!x.is_contiguous() || !w.is_contiguous() || !y.is_contiguous()) return false;
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w.size(0);
  if (M < 512 || (N & 7) != 0 || (K & 7) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(y.data_ptr()) & 15) != 0) {
    return false;
  }
  const bool has_bias = bias.has_value() && bias.value().defined();
  const void* bias_ptr = nullptr;
  if (has_bias) {
    const auto& b = bias.value();
    if (!b.is_cuda() || b.dtype() != torch::kFloat16 || !b.is_contiguous() || b.numel() != N) return false;
    bias_ptr = b.data_ptr();
    if ((reinterpret_cast<uintptr_t>(bias_ptr) & 15) != 0) return false;
  }

  const int32_t dev = x.device().index();
  cublasLtHandle_t lt = get_lt_handle(dev);
  if (lt == nullptr) return false;
  const CachedPlan& plan = get_or_build_plan(lt, dev, M, N, K, has_bias);
  if (!plan.valid) return false;

  if (has_bias) {
    std::lock_guard<std::mutex> lock(g_plan_mu);
    cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
    float alpha = 1.0f, beta = 0.0f;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    cublasStatus_t st = cublasLtMatmul(
        lt, plan.op, &alpha, w.data_ptr(), plan.a, x.data_ptr(), plan.b,
        &beta, y.data_ptr(), plan.c, y.data_ptr(), plan.c,
        &plan.algo, nullptr, 0, stream);
    return st == CUBLAS_STATUS_SUCCESS;
  }
  float alpha = 1.0f, beta = 0.0f;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  cublasStatus_t st = cublasLtMatmul(
      lt, plan.op, &alpha, w.data_ptr(), plan.a, x.data_ptr(), plan.b,
      &beta, y.data_ptr(), plan.c, y.data_ptr(), plan.c,
      &plan.algo, nullptr, 0, stream);
  return st == CUBLAS_STATUS_SUCCESS;
}

}  // namespace attpatt_v100
