# SPDX-License-Identifier: Apache-2.0
# Standalone Pure C++/CUDA Native Vision Encoder for Inkling-2-Mini.
# Pure-C++ preprocessing & host unit tests build with zero CUDA on macOS & Linux.
# Hopper SM90 CUDA library (umm_inkling2_vision) and benchmark/parity CLI
# (inkling2_vision_bench) are built when UMM_INKLING2_VISION_CUDA=ON.
cmake_minimum_required(VERSION 3.24)
project(umm_inkling2_vision_project LANGUAGES CXX)

option(UMM_INKLING2_VISION_CUDA
       "Build the Hopper SM90 CUDA vision encoder library and CLI" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(umm_inkling2_vision_host STATIC
  vision_preprocess.cpp
)
target_include_directories(umm_inkling2_vision_host PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_compile_options(umm_inkling2_vision_host PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3 -Wall -Wextra>
)

enable_testing()

add_executable(inkling2_vision_host_tests
  test_vision_host.cpp
)
target_link_libraries(inkling2_vision_host_tests PRIVATE
  umm_inkling2_vision_host
)
add_test(NAME inkling2_vision_host_tests COMMAND inkling2_vision_host_tests)

if(UMM_INKLING2_VISION_CUDA OR UMM_INKLING2_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(umm_inkling2_vision STATIC
    vision_kernels.cu
    vision_encoder.cu
  )
  set_target_properties(umm_inkling2_vision PROPERTIES
    CUDA_ARCHITECTURES 90
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
  )
  target_include_directories(umm_inkling2_vision PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
  )
  target_compile_options(umm_inkling2_vision PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
  )
  target_link_libraries(umm_inkling2_vision PUBLIC
    umm_inkling2_vision_host
    CUDA::cudart
    CUDA::cublasLt
    CUDA::cublas
  )

  add_executable(inkling2_vision_bench
    vision_bench.cu
  )
  set_target_properties(inkling2_vision_bench PROPERTIES
    CUDA_ARCHITECTURES 90
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
  )
  target_link_libraries(inkling2_vision_bench PRIVATE
    umm_inkling2_vision
    CUDA::cudart
  )
endif()
