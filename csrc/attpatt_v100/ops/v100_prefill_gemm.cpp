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

  CachedPlan() = default;
  CachedPlan(const CachedPlan&) = delete;
  CachedPlan& operator=(const CachedPlan&) = delete;
  ~CachedPlan() {
    if (a != nullptr) cublasLtMatrixLayoutDestroy(a);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    if (op != nullptr) cublasLtMatmulDescDestroy(op);
  }
};

struct F32Key {
  int32_t dev;
  int64_t M, N, K;
  int64_t lda, ldb, ldc;
  uint8_t align_mask;
  bool operator==(const F32Key& o) const {
    return dev == o.dev && M == o.M && N == o.N && K == o.K &&
           lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
           align_mask == o.align_mask;
  }
};

struct F32KeyHash {
  size_t operator()(const F32Key& k) const {
    size_t h = std::hash<int64_t>{}(k.M);
    auto mix = [&](int64_t v) {
      h ^= std::hash<int64_t>{}(v) + 0x9e3779b9 + (h << 6) + (h >> 2);
    };
    mix(k.N);
    mix(k.K);
    mix(k.lda);
    mix(k.ldb);
    mix(k.ldc);
    h ^= static_cast<size_t>((k.dev << 4) | k.align_mask);
    return h;
  }
};

constexpr size_t kMaxCachedPlans = 2048;
static std::mutex g_plan_mu;
static auto& g_plans =
    *new std::unordered_map<PrefillKey, std::shared_ptr<CachedPlan>, PrefillKeyHash>();
static auto& g_f32_plans =
    *new std::unordered_map<F32Key, std::shared_ptr<CachedPlan>, F32KeyHash>();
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
    cublasLtMatmulAlgo_t& out_algo,
    cudaDataType_t out_type = CUDA_R_16F) {
  cublasLtMatmulAlgo_t algo;
  if (cublasLtMatmulAlgoInit(
          lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
          CUDA_R_16F, CUDA_R_16F, out_type, out_type,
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

static int select_v82_specs(int64_t M, int64_t N, int64_t K, AlgoSpec (&specs)[4]) {
  int nspec = 0;
  constexpr uint32_t STG_UNDEF = CUBLASLT_MATMUL_STAGES_UNDEFINED;
  if (M <= 192) {
    if (M >= 129 && N >= 12288) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    }
  } else if (M <= 384) {
    if (N == 4608 && K == 3584) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    }
  } else if (M >= 512 && M < 1024) {
    if (N == 12288 && K == 4096) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4096 && K >= 10000) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    } else if (N >= 5120 && N <= 8192 && K == 4096) {
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N == 4096 && K == 4096) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (K <= 3072 && N >= 12288 && N <= 19456) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (K <= 3072 && N >= 2048 && N <= 2560) {
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x64, 0, STG_UNDEF};
    }
  } else if (M >= 1024 && M < 3072) {
    if (N >= 20480 && K == 4096) {
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N == 12288 && K == 4096) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4096 && K >= 10000) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4608 && K == 3584) {
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N == 3584 && K == 3584) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    } else if (N >= 32768 && K == 3584 && M >= 2048) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4096 && K == 4096) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (K <= 3072 && N >= 12288) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (N <= 3072 && K >= 9000 && K <= 9728) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    } else if (N <= 3072 && K >= 10000 && K <= 11264) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (N <= 3072 && K == 4096) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    } else if (N <= 3072 && K == 2048) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (K <= 3072 && N >= 3072 && N <= 4096) {
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 0, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    }
  } else if (M >= 3072) {
    if (N >= 20480 && K == 4096) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (N == 4096 && K == 4096) {
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N >= 5120 && N <= 8192 && K == 4096) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (K <= 3072 && N >= 16384) {
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF};
    } else if (K <= 3072 && N >= 10240 && N < 16384) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (K <= 3072 && N >= 2048 && N <= 2560) {
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, 7};
      specs[nspec++] = {3, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (N <= 3072 && K >= 10000 && K <= 11264) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (N <= 3072 && (K == 4096 || K == 2048)) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF};
    }
  }
  return nspec;
}

static std::shared_ptr<CachedPlan> get_or_build_plan(
    cublasLtHandle_t lt, int32_t dev, int64_t M, int64_t N, int64_t K, bool has_bias, bool capturing) {
  const PrefillKey key{dev, M, N, K, has_bias};
  std::lock_guard<std::mutex> lock(g_plan_mu);
  auto it = g_plans.find(key);
  if (it != g_plans.end()) return it->second;
  if (capturing) return nullptr;

  if (g_plans.size() >= kMaxCachedPlans) {
    g_plans.clear();
  }
  auto plan = std::make_shared<CachedPlan>();
  if (cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    g_plans.emplace(key, plan);
    return plan;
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

  AlgoSpec specs[4];
  const int nspec = select_v82_specs(M, N, K, specs);
  for (int i = 0; i < nspec; ++i) {
    if (try_init_algo(lt, plan->op, plan->a, plan->b, plan->c, specs[i], plan->algo, CUDA_R_16F)) {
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
  g_plans.emplace(key, plan);
  return plan;
}

static std::shared_ptr<CachedPlan> get_or_build_f32_plan(
    cublasLtHandle_t lt,
    int32_t dev,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    uint8_t align_mask,
    bool capturing) {
  const F32Key key{dev, M, N, K, lda, ldb, ldc, align_mask};
  std::lock_guard<std::mutex> lock(g_plan_mu);
  auto it = g_f32_plans.find(key);
  if (it != g_f32_plans.end()) return it->second;

  if (!capturing && g_f32_plans.size() >= kMaxCachedPlans) {
    g_f32_plans.clear();
  }
  auto plan = std::make_shared<CachedPlan>();
  if (cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    g_f32_plans.emplace(key, plan);
    return plan;
  }
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&plan->a, CUDA_R_16F, K, N, lda);
  cublasLtMatrixLayoutCreate(&plan->b, CUDA_R_16F, K, M, ldb);
  cublasLtMatrixLayoutCreate(&plan->c, CUDA_R_32F, N, M, ldc);

  if (align_mask == 7 && (N & 7) == 0 && (K & 7) == 0 &&
      (lda & 7) == 0 && (ldb & 7) == 0 && (ldc & 3) == 0) {
    constexpr uint32_t STG_UNDEF = CUBLASLT_MATMUL_STAGES_UNDEFINED;
    AlgoSpec specs[4];
    int nspec = 0;
    if (M >= 1024 && M < 3072 && N == 6144 && K == 2560) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (M >= 3072 && N == 6144 && K == 2560) {
      specs[nspec++] = {21, CUBLASLT_MATMUL_TILE_128x128, 1, STG_UNDEF};
    } else if (M >= 3072 && N <= 3072 && K >= 9000 && K <= 9728) {
      specs[nspec++] = (M >= 6144)
          ? AlgoSpec{21, CUBLASLT_MATMUL_TILE_256x128, 1, STG_UNDEF}
          : AlgoSpec{21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    } else if (M >= 3072 && N == 2560 && K == 4096) {
      specs[nspec++] = (M >= 6144)
          ? AlgoSpec{21, CUBLASLT_MATMUL_TILE_256x128, 0, STG_UNDEF}
          : AlgoSpec{21, CUBLASLT_MATMUL_TILE_128x128, 0, STG_UNDEF};
    }
    if (nspec == 0) {
      nspec = select_v82_specs(M, N, K, specs);
    }
    for (int i = 0; i < nspec; ++i) {
      if (try_init_algo(lt, plan->op, plan->a, plan->b, plan->c, specs[i], plan->algo, CUDA_R_32F)) {
        plan->valid = true;
        break;
      }
    }
  }
  if (!plan->valid) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
      size_t ws_zero = 0;
      uint32_t align_a = (align_mask & 1) ? 16u : 2u;
      uint32_t align_b = (align_mask & 2) ? 16u : 2u;
      uint32_t align_c = (align_mask & 4) ? 16u : 4u;
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_zero, sizeof(ws_zero));
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align_a, sizeof(align_a));
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align_b, sizeof(align_b));
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &align_c, sizeof(align_c));
      cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &align_c, sizeof(align_c));
      cublasLtMatmulHeuristicResult_t res{};
      int found = 0;
      if (cublasLtMatmulAlgoGetHeuristic(
              lt, plan->op, plan->a, plan->b, plan->c, plan->c, pref, 1, &res, &found) ==
              CUBLAS_STATUS_SUCCESS &&
          found > 0 && res.state == CUBLAS_STATUS_SUCCESS && res.workspaceSize == 0) {
        plan->algo = res.algo;
        plan->valid = true;
      }
      cublasLtMatmulPreferenceDestroy(pref);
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
  g_f32_plans.emplace(key, plan);
  return plan;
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
  auto plan_ptr = get_or_build_plan(lt, dev, M, N, K, has_bias, capturing);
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

void prewarm_cublaslt_for_device(int32_t dev) {
  if (dev < 0 || dev >= 32) return;
  c10::DeviceGuard device_guard(
      c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev)));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
       cap_status != cudaStreamCaptureStatusNone);
  (void)get_lt_handle(dev, capturing);
}

bool cublaslt_gemm_f16_to_f32(
    const at::Tensor& x16,
    const at::Tensor& w16,
    at::Tensor& c_f32) {
  if (!x16.is_cuda() || !w16.is_cuda() || !c_f32.is_cuda()) return false;
  if (x16.device() != w16.device() || x16.device() != c_f32.device()) return false;
  if (x16.dtype() != torch::kFloat16 || w16.dtype() != torch::kFloat16 ||
      c_f32.dtype() != torch::kFloat32) {
    return false;
  }
  if (x16.dim() != 2 || w16.dim() != 2 || c_f32.dim() != 2) return false;
  if (x16.stride(1) != 1 || w16.stride(1) != 1 || c_f32.stride(1) != 1) return false;
  const int64_t M = x16.size(0);
  const int64_t K = x16.size(1);
  const int64_t N = w16.size(0);
  if (w16.size(1) != K || c_f32.size(0) != M || c_f32.size(1) != N) return false;
  if (M <= 0 || N <= 0 || K <= 0 || M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) {
    return false;
  }
  const int64_t lda = w16.stride(0);
  const int64_t ldb = x16.stride(0);
  const int64_t ldc = c_f32.stride(0);
  if (lda < K || ldb < K || ldc < N) return false;

  c10::DeviceGuard device_guard(x16.device());
  const int32_t dev = x16.device().index();
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
       cap_status != cudaStreamCaptureStatusNone);
  cublasLtHandle_t lt = get_lt_handle(dev, capturing);
  if (lt == nullptr) return false;

  const uint8_t align_mask =
      static_cast<uint8_t>(((reinterpret_cast<uintptr_t>(w16.data_ptr()) & 15) == 0 ? 1 : 0) |
                           ((reinterpret_cast<uintptr_t>(x16.data_ptr()) & 15) == 0 ? 2 : 0) |
                           ((reinterpret_cast<uintptr_t>(c_f32.data_ptr()) & 15) == 0 ? 4 : 0));
  auto plan_ptr =
      get_or_build_f32_plan(lt, dev, M, N, K, lda, ldb, ldc, align_mask, capturing);
  if (plan_ptr == nullptr || !plan_ptr->valid) return false;

  float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasLtMatmul(
      lt, plan_ptr->op, &alpha, w16.data_ptr(), plan_ptr->a, x16.data_ptr(), plan_ptr->b,
      &beta, c_f32.data_ptr(), plan_ptr->c, c_f32.data_ptr(), plan_ptr->c,
      &plan_ptr->algo, nullptr, 0, stream);
  return st == CUBLAS_STATUS_SUCCESS;
}

}  // namespace attpatt_v100
