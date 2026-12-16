# SPDX-License-Identifier: Apache-2.0
# 3-Tier Hierarchical PagedAttention KV Cache (L1 HBM3 -> L2 Pinned RAM -> L3 NVMe).
# Always builds pure-C++ host library `umm_kv_cache_host` + `kv_cache_host_tests`
# with zero CUDA dependency (runs on macOS & Ubuntu 24.04 CI).
# When a CUDA compiler is available and UMM_KV_CACHE_CUDA=ON, also builds
# Hopper SM90 library `umm_kv_cache` and benchmark/parity binary `test_paged_kv_sm90`.
cmake_minimum_required(VERSION 3.24)
project(umm_kv_cache LANGUAGES CXX)

option(UMM_KV_CACHE_CUDA "Build Hopper SM90 CUDA KV cache library and tests when CUDA is available" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)

# ---- Pure-C++ Host Library (zero CUDA required) -----------------------------
add_library(umm_kv_cache_host STATIC
  tiered_kv_cache.cpp
)
target_include_directories(umm_kv_cache_host PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_link_libraries(umm_kv_cache_host PUBLIC Threads::Threads)

enable_testing()

add_executable(kv_cache_host_tests
  kv_cache_host_test.cpp
)
target_link_libraries(kv_cache_host_tests PRIVATE umm_kv_cache_host)
# Lock IEEE rounding for the host oracle TU: the dot uses explicit std::fmaf
# matching __fmaf_rn in the kernel, and plain mul/add must not be contracted.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(kv_cache_host_tests PRIVATE -ffp-contract=off)
endif()
add_test(NAME kv_cache_host_tests COMMAND kv_cache_host_tests)

add_executable(visual_shared_kv_test
  visual_shared_kv_test.cpp
)
target_include_directories(visual_shared_kv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME visual_shared_kv_test COMMAND visual_shared_kv_test)

# ---- Optional Hopper SM90 CUDA Library & Benchmarks -------------------------
if(UMM_KV_CACHE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    add_library(umm_kv_cache STATIC
      tiered_kv_cache.cpp
      paged_attention.cu
    )
    target_compile_definitions(umm_kv_cache PUBLIC UMM_KV_CACHE_HAS_CUDA=1)
    set_target_properties(umm_kv_cache PROPERTIES
      CUDA_ARCHITECTURES 90
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
    )
    target_include_directories(umm_kv_cache PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/..
    )
    target_link_libraries(umm_kv_cache PUBLIC
      CUDA::cudart
      Threads::Threads
    )
    target_compile_options(umm_kv_cache PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-lineinfo>
    )

    add_executable(test_paged_kv_sm90
      test_paged_kv_sm90.cu
    )
    set_target_properties(test_paged_kv_sm90 PROPERTIES
      CUDA_ARCHITECTURES 90
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
    )
    target_link_libraries(test_paged_kv_sm90 PRIVATE umm_kv_cache)
    add_test(NAME test_paged_kv_sm90 COMMAND test_paged_kv_sm90)

    # ---- SI-4 fused sparse indexer ---------------------------------------
    add_library(umm_fused_indexer STATIC
      fused_indexer.cu
    )
    set_target_properties(umm_fused_indexer PROPERTIES
      CUDA_ARCHITECTURES 90
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
    )
    target_include_directories(umm_fused_indexer PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/..
      ${CUDAToolkit_INCLUDE_DIRS}
      ${CUDAToolkit_INCLUDE_DIRS}/cccl
    )
    target_link_libraries(umm_fused_indexer PUBLIC CUDA::cudart)
    target_compile_options(umm_fused_indexer PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )

    add_executable(test_fused_indexer_sm90
      test_fused_indexer_sm90.cu
    )
    set_target_properties(test_fused_indexer_sm90 PROPERTIES
      CUDA_ARCHITECTURES 90
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
    )
    target_link_libraries(test_fused_indexer_sm90 PRIVATE umm_fused_indexer)
    # Host oracle must not contract mul+add into FMA.
    target_compile_options(test_fused_indexer_sm90 PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
    )
    add_test(NAME test_fused_indexer_sm90 COMMAND test_fused_indexer_sm90)
  else()
    message(STATUS "umm_kv_cache: CUDA compiler not found; building host-only targets.")
  endif()
endif()
