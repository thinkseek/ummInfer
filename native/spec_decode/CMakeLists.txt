# SPDX-License-Identifier: Apache-2.0
#
# Standalone build for the pure-C++/CUDA speculative decoding library.
#
#   Host only (macOS / Linux):
#     cmake -S native/spec_decode -B /tmp/si5-mac -DUMM_SPEC_DECODE_CUDA=OFF
#     cmake --build /tmp/si5-mac -j
#     ctest --test-dir /tmp/si5-mac --output-on-failure
#
#   SM90 GPU tests:
#     cmake -S native/spec_decode -B build -DUMM_SPEC_DECODE_CUDA=ON
#     cmake --build build -j

cmake_minimum_required(VERSION 3.20)
project(umm_spec_decode LANGUAGES CXX)

option(UMM_SPEC_DECODE_CUDA "Build CUDA SM90 kernels and GPU parity test" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The math SSOT is evaluated with the same operation order on host and device.
# Disable FMA contraction so a shared expression rounds identically.
add_library(umm_spec_decode_interface INTERFACE)
target_include_directories(umm_spec_decode_interface INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(umm_spec_decode_interface INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)

if(MSVC)
  target_compile_options(umm_spec_decode_interface INTERFACE /W4)
else()
  target_compile_options(umm_spec_decode_interface INTERFACE
      -Wall -Wextra -Wpedantic)
endif()

add_executable(test_spec_decode_host test_spec_decode_host.cpp)
target_link_libraries(test_spec_decode_host PRIVATE umm_spec_decode_interface)

enable_testing()
add_test(NAME spec_decode_host COMMAND test_spec_decode_host)

if(UMM_SPEC_DECODE_CUDA)
  enable_language(CUDA)

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 90)
  endif()

  add_library(umm_spec_decode_kernels STATIC dflash_kernels.cu)
  target_link_libraries(umm_spec_decode_kernels PUBLIC
      umm_spec_decode_interface)
  set_target_properties(umm_spec_decode_kernels PROPERTIES
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
      POSITION_INDEPENDENT_CODE ON)
  target_compile_options(umm_spec_decode_kernels PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
      $<$<COMPILE_LANGUAGE:CUDA>:-Wall>
      $<$<COMPILE_LANGUAGE:CUDA>:-Wextra>)

  add_executable(test_spec_decode_sm90 test_spec_decode_sm90.cu)
  target_link_libraries(test_spec_decode_sm90 PRIVATE
      umm_spec_decode_kernels umm_spec_decode_interface)
  set_target_properties(test_spec_decode_sm90 PROPERTIES
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON)
  target_compile_options(test_spec_decode_sm90 PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)

  add_test(NAME spec_decode_sm90 COMMAND test_spec_decode_sm90)
endif()
