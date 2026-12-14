# SPDX-License-Identifier: Apache-2.0
# Native MiniMax-H3 Video+Audio engine. Self-contained under native/h3_video,
# reusing native/h3 and native/common as read-only sources.
# Host math (dual scheduler, 3-modality packed layout, 3D VAE RoPE, WAV writer)
# builds without CUDA (-DUMM_H3_VIDEO_CUDA=OFF); the SM90 CUDA engine and
# umm-h3-video-native require -DUMM_H3_VIDEO_CUDA=ON.
cmake_minimum_required(VERSION 3.24)
project(umm_h3_video_native LANGUAGES CXX)

option(UMM_H3_VIDEO_CUDA "Build the SM90 CUDA Video+Audio inference engine" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(umm_h3_video_host STATIC
  video_scheduler.cpp
  video_layout.cpp
  wav_writer.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../h3/embeddings.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../h3/tokenizer.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../common/qwen_bpe_tokenizer.cpp
)
target_include_directories(umm_h3_video_host PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include)

find_package(nlohmann_json QUIET)
if(nlohmann_json_FOUND)
  target_link_libraries(umm_h3_video_host PUBLIC nlohmann_json::nlohmann_json)
else()
  find_path(NLOHMANN_JSON_INCLUDE nlohmann/json.hpp)
  if(NLOHMANN_JSON_INCLUDE)
    target_include_directories(umm_h3_video_host PUBLIC ${NLOHMANN_JSON_INCLUDE})
  else()
    message(FATAL_ERROR "nlohmann/json.hpp not found")
  endif()
endif()

enable_testing()
add_executable(h3_video_host_tests
  ${CMAKE_CURRENT_SOURCE_DIR}/../h3_video_tests/test_host.cpp)
target_link_libraries(h3_video_host_tests PRIVATE umm_h3_video_host)
add_test(NAME h3_video_host_tests COMMAND h3_video_host_tests)

if(UMM_H3_VIDEO_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(umm_h3_video_cuda STATIC
    video_kernels.cu
    video_dit.cu
    video_vae.cu
    audio_vae.cu
    video_engine.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3/device.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3/kernels.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3/weights.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3/text_encoder.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/safetensors_shard.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/image_preprocess_common.cpp
  )
  target_include_directories(umm_h3_video_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
  target_link_libraries(umm_h3_video_cuda PUBLIC umm_h3_video_host
    CUDA::cudart CUDA::cublas CUDA::cublasLt curand ${CMAKE_DL_LIBS})
  set_target_properties(umm_h3_video_cuda PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)

  add_executable(umm-h3-video-native
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3_video_cli/main.cpp)
  target_link_libraries(umm-h3-video-native PRIVATE umm_h3_video_cuda)
  set_target_properties(umm-h3-video-native PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)

  add_executable(h3_video_parity
    ${CMAKE_CURRENT_SOURCE_DIR}/../h3_video_tests/test_video_parity.cu)
  target_link_libraries(h3_video_parity PRIVATE umm_h3_video_cuda)
  set_target_properties(h3_video_parity PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)
  add_test(NAME h3_video_parity COMMAND h3_video_parity)

  add_executable(h3_video_i2v_sm90 test_h3_video_i2v_sm90.cu)
  target_link_libraries(h3_video_i2v_sm90 PRIVATE umm_h3_video_cuda)
  set_target_properties(h3_video_i2v_sm90 PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20)
endif()
