# SPDX-License-Identifier: Apache-2.0
# Standalone native Inkling-2-Mini project. Host code (tokenizer, safetensors
# mmap loader, NVFP4/MXFP8 dequant) builds without CUDA; the CUDA engine and
# the umm-inkling2-native CLI are added when UMM_INKLING2_CUDA=ON.
cmake_minimum_required(VERSION 3.24)
project(umm_inkling2 LANGUAGES CXX)

option(UMM_INKLING2_CUDA "Build the CUDA inference engine" OFF)
option(UMM_INKLING2_VISION "Link pure C++/CUDA Inkling2VisionEncoder when CUDA is enabled" ON)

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

add_executable(inkling2_logic_plugin_test
  test_logic_plugin_hotreload.cpp
  inkling2_logic_plugin.cpp
)
target_link_libraries(inkling2_logic_plugin_test PRIVATE ${CMAKE_DL_LIBS})
target_compile_definitions(inkling2_logic_plugin_test PRIVATE
  UMM_INKLING2_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME inkling2_logic_plugin_test COMMAND inkling2_logic_plugin_test)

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

  set(INKLING2_VISION_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../inkling2_vision)
  if(UMM_INKLING2_VISION AND EXISTS "${INKLING2_VISION_DIR}/vision_encoder.cu")
    add_library(inkling2_vision_bundled STATIC
      ${INKLING2_VISION_DIR}/vision_preprocess.cpp
      ${INKLING2_VISION_DIR}/vision_kernels.cu
      ${INKLING2_VISION_DIR}/vision_encoder.cu
    )
    set_target_properties(inkling2_vision_bundled PROPERTIES
      CUDA_ARCHITECTURES 90
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
    )
    target_include_directories(inkling2_vision_bundled PUBLIC
      ${INKLING2_VISION_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/..
    )
    target_compile_options(inkling2_vision_bundled PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
    )
    target_link_libraries(inkling2_vision_bundled PUBLIC
      CUDA::cudart
      CUDA::cublas
      CUDA::cublasLt
    )
    target_compile_definitions(inkling2_cuda PUBLIC UMM_INKLING2_HAS_VISION=1)
    target_link_libraries(inkling2_cuda PUBLIC inkling2_vision_bundled)
  endif()

  add_executable(umm-inkling2-native
    ${CMAKE_CURRENT_SOURCE_DIR}/../inkling2_cli/main.cpp
  )
  target_link_libraries(umm-inkling2-native PRIVATE inkling2_cuda)

  add_executable(inkling2_rsi_verify
    inkling2_rsi_verify.cpp
  )
  target_link_libraries(inkling2_rsi_verify PRIVATE inkling2_cuda)
endif()
