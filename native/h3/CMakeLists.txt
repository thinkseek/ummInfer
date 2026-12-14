# SPDX-License-Identifier: Apache-2.0
# Native MiniMax-H3-Image vertical slice. Self-contained under native/h3 so it
# does not disturb sibling builds. The host math (scheduler, packed layout,
# embeddings, tokenizer, PNG) builds without CUDA; the engine and
# umm-h3-image-native need UMM_H3_CUDA=ON.
cmake_minimum_required(VERSION 3.24)
project(umm_h3_native LANGUAGES CXX)

option(UMM_H3_CUDA "Build the CUDA inference engine" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(ZLIB REQUIRED)

add_library(umm_h3_host STATIC
  scheduler.cpp
  layout.cpp
  embeddings.cpp
  png.cpp
  tokenizer.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../common/qwen_bpe_tokenizer.cpp
)
target_include_directories(umm_h3_host PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_link_libraries(umm_h3_host PUBLIC ZLIB::ZLIB)
find_package(nlohmann_json QUIET)
if(nlohmann_json_FOUND)
  target_link_libraries(umm_h3_host PUBLIC nlohmann_json::nlohmann_json)
else()
  find_path(NLOHMANN_JSON_INCLUDE nlohmann/json.hpp)
  if(NLOHMANN_JSON_INCLUDE)
    target_include_directories(umm_h3_host PUBLIC ${NLOHMANN_JSON_INCLUDE})
  else()
    message(FATAL_ERROR "nlohmann/json.hpp not found")
  endif()
endif()

enable_testing()
add_executable(h3_host_tests ${CMAKE_CURRENT_SOURCE_DIR}/../h3_tests/test_host.cpp)
target_link_libraries(h3_host_tests PRIVATE umm_h3_host)
add_test(NAME h3_host_tests COMMAND h3_host_tests)

add_executable(h3_tokenizer_test
  ${CMAKE_CURRENT_SOURCE_DIR}/../h3_tests/test_tokenizer.cpp)
target_link_libraries(h3_tokenizer_test PRIVATE umm_h3_host)
add_test(NAME h3_tokenizer_test COMMAND h3_tokenizer_test)

if(UMM_H3_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(umm_h3_cuda STATIC
    device.cu
    kernels.cu
    weights.cu
    dit.cu
    text_encoder.cu
    vae.cu
    engine.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/safetensors_shard.cpp
  )
  target_include_directories(umm_h3_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
  target_link_libraries(umm_h3_cuda PUBLIC umm_h3_host
    CUDA::cudart CUDA::cublas CUDA::cublasLt curand ${CMAKE_DL_LIBS})
  set_target_properties(umm_h3_cuda PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)

  add_executable(umm-h3-image-native
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3_cli/main.cpp)
  target_link_libraries(umm-h3-image-native PRIVATE umm_h3_cuda)
  set_target_properties(umm-h3-image-native PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)

  add_executable(h3_hotreload_verify
    ${CMAKE_CURRENT_SOURCE_DIR}/h3_hotreload_verify.cpp)
  target_link_libraries(h3_hotreload_verify PRIVATE umm_h3_cuda)
  set_target_properties(h3_hotreload_verify PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)

  add_executable(h3_text_parity
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3_tests/test_text_parity.cu)
  target_link_libraries(h3_text_parity PRIVATE umm_h3_cuda)
  set_target_properties(h3_text_parity PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)
  add_test(NAME h3_text_parity COMMAND h3_text_parity)

  add_executable(h3_dit_vae_parity
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3_tests/test_dit_vae_parity.cu)
  target_link_libraries(h3_dit_vae_parity PRIVATE umm_h3_cuda)
  set_target_properties(h3_dit_vae_parity PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)
  add_test(NAME h3_dit_vae_parity COMMAND h3_dit_vae_parity)

  # W122-2 reference-image edit gate (VAE encoder / edit DiT step-0 parity /
  # real 1024^2 e2e + latency / P3b cubin hot-reload cos=1). Not a ctest on
  # CI: requires real weights + SM90 GPUs; run manually on the Hopper host.
  add_executable(h3_image_edit_sm90
    ${CMAKE_CURRENT_SOURCE_DIR}/test_h3_image_edit_sm90.cu)
  target_link_libraries(h3_image_edit_sm90 PRIVATE umm_h3_cuda)
  set_target_properties(h3_image_edit_sm90 PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)
endif()
