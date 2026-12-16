# Pure C++20/CUDA real-time audio front-end:
#   - GTCRN DNS3 causal 16 kHz speech enhancement (191 KiB)
#   - 3D-Speaker CAM++ 192-dim neural speaker verification (27 MiB)
cmake_minimum_required(VERSION 3.20)
project(umm_audio_front LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(UMM_AUDIO_FRONT_CUDA "Build CUDA CAM++ engine and SM90 parity bench" OFF)

set(UMM_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)

add_library(umm_audio_front_host STATIC
  gtcrn_denoiser.cpp
)
target_include_directories(umm_audio_front_host PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${UMM_ROOT}/include
)
if (EXISTS "/opt/homebrew/include")
  target_include_directories(umm_audio_front_host PUBLIC /opt/homebrew/include)
endif()
if (EXISTS "/opt/umm-deps/include")
  target_include_directories(umm_audio_front_host PUBLIC /opt/umm-deps/include)
endif()
if (EXISTS "/opt/umminfer/include")
  target_include_directories(umm_audio_front_host PUBLIC /opt/umminfer/include)
endif()

enable_testing()
add_executable(test_audio_front_host test_audio_front_host.cpp)
target_link_libraries(test_audio_front_host PRIVATE umm_audio_front_host)
add_test(NAME audio_front_host COMMAND test_audio_front_host)

if (UMM_AUDIO_FRONT_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(umm_audio_front_cuda STATIC
    gtcrn_denoiser.cpp
    campplus_verifier.cu
  )
  target_include_directories(umm_audio_front_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${UMM_ROOT}/include
  )
  if (EXISTS "/opt/umm-deps/include")
    target_include_directories(umm_audio_front_cuda PRIVATE /opt/umm-deps/include)
  endif()
  target_link_libraries(umm_audio_front_cuda PUBLIC CUDA::cudart CUDA::cublas)
  set_target_properties(umm_audio_front_cuda PROPERTIES
    CUDA_STANDARD 20
    CUDA_ARCHITECTURES 90a
    POSITION_INDEPENDENT_CODE ON
  )

  add_executable(audio_front_parity_bench audio_front_parity_bench.cu)
  target_link_libraries(audio_front_parity_bench PRIVATE umm_audio_front_cuda)
  set_target_properties(audio_front_parity_bench PROPERTIES
    CUDA_STANDARD 20
    CUDA_ARCHITECTURES 90a
  )
endif()
