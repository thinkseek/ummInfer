# SPDX-License-Identifier: Apache-2.0
# MiniCPM-o 4.5 native slice (W129). Standalone project:
#   host: cmake -S native/minicpmo -B build-host -DUMM_MINICPMO_CUDA=OFF
#   CUDA: cmake -S native/minicpmo -B build-cuda -DUMM_MINICPMO_CUDA=ON \
#         -DCMAKE_CUDA_ARCHITECTURES=90a
cmake_minimum_required(VERSION 3.24)
project(minicpmo_native LANGUAGES CXX)

option(UMM_MINICPMO_CUDA "Build the MiniCPM-o CUDA LLM engine and parity bench" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(NATIVE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
  find_path(NLOHMANN_JSON_INCLUDE nlohmann/json.hpp
    HINTS /opt/homebrew/include /usr/local/include /usr/include)
  if(NOT NLOHMANN_JSON_INCLUDE)
    message(FATAL_ERROR "nlohmann/json.hpp not found")
  endif()
endif()

# Host library: shared safetensors readers + Qwen BPE tokenizer + the
# MiniCPM-o tokenizer.json loader.
add_library(minicpmo_host STATIC
  ${NATIVE_DIR}/common/safetensors_mmap.cpp
  ${NATIVE_DIR}/common/safetensors_shard.cpp
  ${NATIVE_DIR}/common/qwen_bpe_tokenizer.cpp
  minicpmo_tokenizer.cpp
)
target_include_directories(minicpmo_host PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${NATIVE_DIR}
)
if(nlohmann_json_FOUND)
  target_link_libraries(minicpmo_host PUBLIC nlohmann_json::nlohmann_json)
else()
  target_include_directories(minicpmo_host PUBLIC ${NLOHMANN_JSON_INCLUDE})
endif()

enable_testing()
foreach(t IN ITEMS
    minicpmo_host_test:test_minicpmo_host.cpp
    minicpmo_audio_host_test:test_minicpmo_audio_host.cpp
    minicpmo_vision_host_test:test_minicpmo_vision_host.cpp
    minicpmo_tts_host_test:test_minicpmo_tts_host.cpp
    minicpmo_duplex_host_test:test_minicpmo_duplex_host.cpp)
  string(REPLACE ":" ";" pair "${t}")
  list(GET pair 0 tgt)
  list(GET pair 1 src)
  add_executable(${tgt} ${src})
  target_link_libraries(${tgt} PRIVATE minicpmo_host)
  add_test(NAME ${tgt} COMMAND ${tgt})
endforeach()

if(UMM_MINICPMO_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "UMM_MINICPMO_CUDA=ON but no CUDA compiler was found")
  endif()
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 90a)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(minicpmo_cuda STATIC
    minicpmo_llm.cu
    minicpmo_audio.cu
    minicpmo_vision.cu
    minicpmo_tts.cu
    minicpmo_token2wav.cu
    minicpmo_duplex.cu
  )
  target_link_libraries(minicpmo_cuda PUBLIC minicpmo_host CUDA::cudart CUDA::cublas)
  set_target_properties(minicpmo_cuda PROPERTIES
    CUDA_STANDARD 20
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")

  add_executable(minicpmo_parity_bench minicpmo_parity_bench.cu)
  target_link_libraries(minicpmo_parity_bench PRIVATE minicpmo_cuda)
  set_target_properties(minicpmo_parity_bench PROPERTIES
    CUDA_STANDARD 20
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")

  # W130-2 tokenizer parity + Mode B voice synthesis/abort bench.
  add_executable(minicpmo_duplex_bench minicpmo_duplex_bench.cu)
  target_link_libraries(minicpmo_duplex_bench PRIVATE minicpmo_cuda)
  target_compile_definitions(minicpmo_duplex_bench PRIVATE
    UMM_MINICPMO_DEFAULT_PROMPT="${CMAKE_CURRENT_SOURCE_DIR}/assets/default_prompt.bin")
  set_target_properties(minicpmo_duplex_bench PROPERTIES
    CUDA_STANDARD 20
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()
