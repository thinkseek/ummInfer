# SPDX-License-Identifier: Apache-2.0
# Standalone native DeepSeek-V4.1-Flash C++/CUDA foundation build.
# Host library (config, multi-shard safetensors, 203GB Engram engine, BPE
# tokenizer + 1214 chat template + DSML parser) builds without CUDA.
# Vision ViT + TP4 device weight loader build when UMM_DSV41_CUDA=ON.
cmake_minimum_required(VERSION 3.24)
project(umm_deepseek_v41 LANGUAGES CXX)

option(UMM_DSV41_CUDA "Build CUDA Vision ViT and TP4 weight loader" ON)
option(UMM_DSV41_TIERVQ "Build backend-agnostic TierVQ-MoE dual-tier backend bridge" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)
find_path(NLOHMANN_JSON_INCLUDE nlohmann/json.hpp)
if(NOT NLOHMANN_JSON_INCLUDE)
  message(FATAL_ERROR "nlohmann/json.hpp not found")
endif()

add_library(dsv41_host STATIC
  dsv41_safetensors.cpp
  dsv41_engram.cpp
  dsv41_tokenizer.cpp
)
target_include_directories(dsv41_host PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  ${NLOHMANN_JSON_INCLUDE}
)
target_link_libraries(dsv41_host PUBLIC Threads::Threads)

enable_testing()

add_executable(dsv41_host_tests test_dsv41_host.cpp)
target_link_libraries(dsv41_host_tests PRIVATE dsv41_host)

if(UMM_DSV41_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(dsv41_vision STATIC
    dsv41_vision.cu
  )
  set_target_properties(dsv41_vision PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
  )
  target_include_directories(dsv41_vision PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${NLOHMANN_JSON_INCLUDE}
  )
  target_compile_options(dsv41_vision PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  target_link_libraries(dsv41_vision PUBLIC
    dsv41_host
    CUDA::cudart
    CUDA::cublasLt
  )

  add_library(dsv41_kernels STATIC
    kernels/dsv41_dense_fp8_sm90.cu
    kernels/dsv41_humming_dense_sm90.cu
    kernels/dsv41_moe_sm90.cu
    kernels/dsv41_humming_moe_w13_sm90.cu
    kernels/dsv41_humming_moe_w2_sm90.cu
    kernels/dsv41_tiervq_sm90.cu
    kernels/dsv41_mla_indexer_sm90.cu
    kernels/dsv41_mhc_ar_sm90.cu
    kernels/dsv41_dspark_sm90.cu
  )
  set_target_properties(dsv41_kernels PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
  )
  target_include_directories(dsv41_kernels PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/humming/include
    ${NLOHMANN_JSON_INCLUDE}
  )
  target_compile_options(dsv41_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  target_link_libraries(dsv41_kernels PUBLIC
    CUDA::cudart
    CUDA::cublasLt
  )

  add_library(dsv41_weights STATIC
    dsv41_weights.cpp
  )
  target_include_directories(dsv41_weights PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${NLOHMANN_JSON_INCLUDE}
  )
  target_link_libraries(dsv41_weights PUBLIC
    dsv41_host
    dsv41_kernels
    CUDA::cudart
  )

  add_executable(dsv41_vision_test test_dsv41_vision.cu)
  set_target_properties(dsv41_vision_test PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20
  )
  target_link_libraries(dsv41_vision_test PRIVATE dsv41_vision)

  add_executable(dsv41_weights_test test_dsv41_weights.cpp)
  target_link_libraries(dsv41_weights_test PRIVATE dsv41_weights)

  add_executable(test_dsv41_kernels_sm90 kernels/test_dsv41_kernels_sm90.cu)
  set_target_properties(test_dsv41_kernels_sm90 PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20
  )
  target_compile_options(test_dsv41_kernels_sm90 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  target_link_libraries(test_dsv41_kernels_sm90 PRIVATE dsv41_kernels)

  add_executable(umm-dsv41-bench
    dsv41_bench_e2e.cpp
    engine.cu
  )
  set_target_properties(umm-dsv41-bench PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
  )
  target_include_directories(umm-dsv41-bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${NLOHMANN_JSON_INCLUDE}
  )
  target_compile_options(umm-dsv41-bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  target_link_libraries(umm-dsv41-bench PRIVATE
    dsv41_weights
    dsv41_vision
    dsv41_kernels
    dsv41_host
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
  )
endif()

if(UMM_DSV41_TIERVQ)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../tiervq ${CMAKE_CURRENT_BINARY_DIR}/tiervq_build)
  add_executable(test_dsv41_tiervq test_dsv41_tiervq.cpp)
  target_include_directories(test_dsv41_tiervq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(test_dsv41_tiervq PRIVATE tiervq_backend)
  add_test(NAME test_dsv41_tiervq COMMAND test_dsv41_tiervq)
endif()
