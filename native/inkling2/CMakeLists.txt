# SPDX-License-Identifier: Apache-2.0
# Standalone native Inkling-2-Mini project. Host code (tokenizer, safetensors
# mmap loader, NVFP4/MXFP8 dequant) builds without CUDA; the CUDA engine and
# the umm-inkling2-native CLI are added when UMM_INKLING2_CUDA=ON.
cmake_minimum_required(VERSION 3.24)
project(umm_inkling2 LANGUAGES CXX)

option(UMM_INKLING2_CUDA "Build the CUDA inference engine" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_path(NLOHMANN_JSON_INCLUDE nlohmann/json.hpp)
if(NOT NLOHMANN_JSON_INCLUDE)
  message(FATAL_ERROR "nlohmann/json.hpp not found")
endif()

add_library(inkling2_host STATIC
  inkling2_tokenizer.cpp
  inkling2_safetensors.cpp
  inkling2_weights.cpp
)
target_include_directories(inkling2_host PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include
  ${NLOHMANN_JSON_INCLUDE}
)

enable_testing()

set(INKLING2_TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../inkling2_tests)

add_executable(inkling2_host_tests ${INKLING2_TEST_DIR}/test_host.cpp)
target_link_libraries(inkling2_host_tests PRIVATE inkling2_host)
target_compile_definitions(inkling2_host_tests PRIVATE
  INKLING2_GOLDEN_DIR="${INKLING2_TEST_DIR}/golden")
add_test(NAME inkling2_host_tests COMMAND inkling2_host_tests)

add_executable(inkling2_model_asset_tests ${INKLING2_TEST_DIR}/test_model_assets.cpp)
target_link_libraries(inkling2_model_asset_tests PRIVATE inkling2_host)
add_test(NAME inkling2_model_asset_tests COMMAND inkling2_model_asset_tests)

add_executable(inkling2_opt1_host_tests test_opt1_host.cpp)
target_link_libraries(inkling2_opt1_host_tests PRIVATE inkling2_host)
add_test(NAME inkling2_opt1_host_tests COMMAND inkling2_opt1_host_tests)

if(UMM_INKLING2_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(inkling2_cuda STATIC
    inkling2_kernels.cu
    engine.cu
  )
  set_target_properties(inkling2_cuda PROPERTIES
    CUDA_ARCHITECTURES 90
    CUDA_STANDARD 20)
  target_include_directories(inkling2_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${NLOHMANN_JSON_INCLUDE}
  )
  target_link_libraries(inkling2_cuda PUBLIC
    inkling2_host
    CUDA::cudart
    CUDA::cublas
    ${CMAKE_DL_LIBS}
  )

  add_executable(umm-inkling2-native
    ${CMAKE_CURRENT_SOURCE_DIR}/../inkling2_cli/main.cpp
  )
  target_link_libraries(umm-inkling2-native PRIVATE inkling2_cuda)
endif()
