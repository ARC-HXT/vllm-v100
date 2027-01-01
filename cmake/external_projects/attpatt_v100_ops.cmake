# V100 (sm_70) hand-written decode CUDA kernels (MoE, Skinny-GEMM, Page-Aware Decode Attention)
# Built as vllm._attpatt_v100_ops_C when sm70 is in CUDA_ARCHS; a no-op otherwise.
cuda_archs_loose_intersection(ATTPATT_V100_OPS_ARCHS "7.0" "${CUDA_ARCHS}")
if(NOT ATTPATT_V100_OPS_ARCHS)
  message(STATUS "[attpatt_v100_ops] skipped: no sm70 in CUDA_ARCHS (${CUDA_ARCHS})")
  return()
endif()

set(ATTPATT_V100_OPS_SOURCES
  csrc/attpatt_v100/ops/v100_ops_bind.cpp
  csrc/attpatt_v100/ops/v100_moe_decode.cu
  csrc/attpatt_v100/ops/v100_skinny_gemm.cu
  csrc/attpatt_v100/ops/v100_decode_attn.cu
  csrc/attpatt_v100/ops/v100_sample_topk.cu
  csrc/attpatt_v100/ops/v100_gdn_prefill.cu
  csrc/attpatt_v100/ops/v100_gdn_decode.cu
  csrc/attpatt_v100/ops/v100_mla_decode.cu
  csrc/attpatt_v100/ops/v100_sw_prefill.cu
  csrc/attpatt_v100/ops/v100_prefill_gemm.cpp
  csrc/attpatt_v100/ops/v100_fused_norm_rope.cu
  csrc/attpatt_v100/ops/v100_dlm_ops.cu
  csrc/attpatt_v100/ops/v100_bf16_linear.cu
  third_party/volta-bf16/volta_bf16/core/pack.cu
  third_party/volta-bf16/volta_bf16/core/act_pack.cu
  third_party/volta-bf16/volta_bf16/core/epilogue.cu)

set_gencode_flags_for_srcs(
  SRCS "${ATTPATT_V100_OPS_SOURCES}"
  CUDA_ARCHS "${ATTPATT_V100_OPS_ARCHS}")

define_extension_target(
  _attpatt_v100_ops_C
  DESTINATION vllm
  LANGUAGE ${VLLM_GPU_LANG}
  SOURCES ${ATTPATT_V100_OPS_SOURCES}
  COMPILE_FLAGS ${VLLM_GPU_FLAGS}
  ARCHITECTURES ${VLLM_GPU_ARCHES}
  INCLUDE_DIRECTORIES
    ${CMAKE_CURRENT_LIST_DIR}/../../csrc
    ${CMAKE_CURRENT_LIST_DIR}/../../csrc/attpatt_v100/ops
    ${CMAKE_CURRENT_LIST_DIR}/../../third_party/volta-bf16/volta_bf16/core
  USE_SABI 3
  WITH_SOABI)

target_compile_definitions(_attpatt_v100_ops_C PRIVATE ATTPATT_V100_CMAKE_EXT=1)
if(TARGET CUDA::cublas)
  target_link_libraries(_attpatt_v100_ops_C PRIVATE CUDA::cublas)
else()
  target_link_libraries(_attpatt_v100_ops_C PRIVATE cublas)
endif()
if(TARGET CUDA::cublasLt)
  target_link_libraries(_attpatt_v100_ops_C PRIVATE CUDA::cublasLt)
else()
  target_link_libraries(_attpatt_v100_ops_C PRIVATE cublasLt)
endif()
set_property(SOURCE ${ATTPATT_V100_OPS_SOURCES} APPEND PROPERTY COMPILE_OPTIONS
  $<$<COMPILE_LANGUAGE:CXX>:-fvisibility=hidden>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden --expt-relaxed-constexpr --expt-extended-lambda --ftz=false --prec-div=true --prec-sqrt=true -O3>)
