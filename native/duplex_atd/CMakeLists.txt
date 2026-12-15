# Fish Audio Realtime1-Mini-ATD pure C++20/CUDA streaming turn detector.
#
# Zero-CUDA host build (macOS / Ubuntu CI):
#   cmake -S native/duplex_atd -B build -G Ninja -DUMM_DUPLEX_ATD_CUDA=OFF
#   cmake --build build && ctest --test-dir build --output-on-failure
#
# SM90 CUDA parity build (Hopper container):
#   cmake -S native/duplex_atd -B build -DUMM_DUPLEX_ATD_CUDA=ON \
#     -DCMAKE_CUDA_ARCHITECTURES=90a
cmake_minimum_required(VERSION 3.20)
project(fish_atd_duplex LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(UMM_DUPLEX_ATD_CUDA "Build the CUDA SM90 engine and parity bench" OFF)

add_library(fish_atd_headers INTERFACE)
target_include_directories(fish_atd_headers INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR})
if (NOT MSVC)
  target_compile_options(fish_atd_headers INTERFACE -Wall -Wextra -Wno-unused-parameter)
endif()

enable_testing()

add_executable(test_fish_atd_host test_fish_atd_host.cpp)
target_link_libraries(test_fish_atd_host PRIVATE fish_atd_headers)
target_compile_definitions(test_fish_atd_host PRIVATE
  FISH_ATD_TESTDATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/testdata")
add_test(NAME fish_atd_host COMMAND test_fish_atd_host)

if (UMM_DUPLEX_ATD_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  # Reuse the verified Qwen3.5-family Gated DeltaNet / GQA / norm / conv
  # kernels from native/qwen38 (same 3:1 architecture and constants).
  set(QWEN38_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../qwen38)
  add_library(fish_atd_cuda STATIC
    fish_atd_audio.cu
    fish_atd_engine.cu
    ${QWEN38_DIR}/qwen38_kernels.cu)
  target_include_directories(fish_atd_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${QWEN38_DIR})
  target_link_libraries(fish_atd_cuda PUBLIC
    fish_atd_headers CUDA::cudart CUDA::cublas)
  set_target_properties(fish_atd_cuda PROPERTIES
    CUDA_STANDARD 20
    CUDA_ARCHITECTURES 90a
    POSITION_INDEPENDENT_CODE ON)

  add_executable(fish_atd_parity_bench fish_atd_parity_bench.cu)
  target_link_libraries(fish_atd_parity_bench PRIVATE fish_atd_cuda)
  set_target_properties(fish_atd_parity_bench PROPERTIES
    CUDA_STANDARD 20
    CUDA_ARCHITECTURES 90a)
endif()
