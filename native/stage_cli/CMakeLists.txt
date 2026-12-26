# SPDX-License-Identifier: Apache-2.0
# Native stage executables: one accepted engine behind the existing C++ Stage
# protocol. Each kind is a separate executable because native/umm_asr_native
# and native/tts both define umminfer::native::SafeTensors/TensorInfo.
#
# Host build (parsing tests only):
#   cmake -S native/stage_cli -B build-host && cmake --build build-host
#   ctest --test-dir build-host
# CUDA build (GPU host):
#   cmake -S native/stage_cli -B build -DUMM_STAGE_CUDA=ON
#     -DCMAKE_BUILD_TYPE=Release
cmake_minimum_required(VERSION 3.24)
project(umm_stage_native LANGUAGES CXX)

option(UMM_STAGE_CUDA "Build the native stage executables" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(UMM_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
set(NATIVE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

# Homebrew installs icu4c keg-only; honor ICU_ROOT, then the opt path.
if(NOT DEFINED ICU_ROOT AND EXISTS "/opt/homebrew/opt/icu4c/include/unicode/unistr.h")
  set(ICU_ROOT "/opt/homebrew/opt/icu4c")
endif()
find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
  find_path(NLOHMANN_JSON_INCLUDE nlohmann/json.hpp REQUIRED)
endif()
find_path(ZMQ_INCLUDE_DIR zmq.h REQUIRED)
find_library(ZMQ_LIBRARY NAMES zmq REQUIRED)
find_path(MSGPACK_INCLUDE_DIR msgpack.h REQUIRED)
find_library(MSGPACK_LIBRARY NAMES msgpackc REQUIRED)

# Optional in-process FFmpeg (libav*) fast path for qwen38 video decode. When
# all libraries are present, video_input.cpp decodes uniform frames inside the
# stage (no ffprobe/ffmpeg fork); the subprocess pipeline stays as fallback.
find_path(UMM_LIBAV_INCLUDE_DIR NAMES libavformat/avformat.h
  HINTS /usr/include/x86_64-linux-gnu /usr/local/include /opt/homebrew/include)
find_library(UMM_AVFORMAT_LIBRARY NAMES avformat)
find_library(UMM_AVCODEC_LIBRARY NAMES avcodec)
find_library(UMM_AVUTIL_LIBRARY NAMES avutil)
find_library(UMM_AVFILTER_LIBRARY NAMES avfilter)
find_library(UMM_SWSCALE_LIBRARY NAMES swscale)
add_library(umm_video_native INTERFACE)
if(UMM_LIBAV_INCLUDE_DIR AND UMM_AVFORMAT_LIBRARY AND UMM_AVCODEC_LIBRARY
   AND UMM_AVUTIL_LIBRARY AND UMM_AVFILTER_LIBRARY AND UMM_SWSCALE_LIBRARY)
  target_compile_definitions(umm_video_native INTERFACE UMM_HAVE_LIBAV=1)
  target_include_directories(umm_video_native INTERFACE ${UMM_LIBAV_INCLUDE_DIR})
  target_link_libraries(umm_video_native INTERFACE
    ${UMM_AVFORMAT_LIBRARY} ${UMM_AVCODEC_LIBRARY} ${UMM_AVUTIL_LIBRARY}
    ${UMM_AVFILTER_LIBRARY} ${UMM_SWSCALE_LIBRARY})
  message(STATUS "UMM video: in-process libav decode enabled")
else()
  message(STATUS "UMM video: libav dev libraries not found; ffmpeg subprocess fallback only")
endif()

# The Stage/Coordinator subset of the C++ runtime: no HTTP, no client library.
add_library(umm_stage_core STATIC
  ${UMM_ROOT}/src/util/codec.cpp
  ${UMM_ROOT}/src/proto/wire.cpp
  ${UMM_ROOT}/src/proto/messages.cpp
  ${UMM_ROOT}/src/obs/metrics.cpp
  ${UMM_ROOT}/src/obs/request_telemetry.cpp
  ${UMM_ROOT}/src/obs/behavior_evidence.cpp
  ${UMM_ROOT}/src/pipeline/narrative_parser.cpp
  ${UMM_ROOT}/src/relay/relay.cpp
  ${UMM_ROOT}/src/relay/gdr_transport.cpp
  ${UMM_ROOT}/src/relay/gdr_rdma_relay.cpp
  ${UMM_ROOT}/src/comm/comm.cpp
  ${UMM_ROOT}/src/scheduling/simple_scheduler.cpp
  ${UMM_ROOT}/src/pipeline/pipeline.cpp
)
target_include_directories(umm_stage_core PUBLIC
  ${UMM_ROOT}/include ${UMM_ROOT}/src
  ${ZMQ_INCLUDE_DIR} ${MSGPACK_INCLUDE_DIR})
# The metrics module dlopen()s libnvidia-ml; CMAKE_DL_LIBS is empty on macOS,
# where dlopen lives in libSystem.
target_link_libraries(umm_stage_core PUBLIC ${ZMQ_LIBRARY} ${MSGPACK_LIBRARY}
  ${CMAKE_DL_LIBS})
if(nlohmann_json_FOUND)
  target_link_libraries(umm_stage_core PUBLIC nlohmann_json::nlohmann_json)
else()
  target_include_directories(umm_stage_core PUBLIC ${NLOHMANN_JSON_INCLUDE})
endif()

add_library(umm_stage_common STATIC
  stage_common.cpp
  native_identity.cpp
  request_telemetry_stage.cpp
  ${NATIVE_DIR}/umm_asr_native/wav.cpp
)
target_include_directories(umm_stage_common PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${NATIVE_DIR})
target_link_libraries(umm_stage_common PUBLIC umm_stage_core)

# Shared native core consolidated from the per-stage duplicated readers,
# tokenizers and image preprocessing. One static library keeps the image
# executable's two backend OBJECT libraries from defining these symbols twice.
add_library(umm_native_common STATIC
  ${NATIVE_DIR}/common/cuda_kernel_hotload.cpp
  ${NATIVE_DIR}/common/safetensors_mmap.cpp
  ${NATIVE_DIR}/common/safetensors_shard.cpp
  ${NATIVE_DIR}/common/qwen_bpe_tokenizer.cpp
  ${NATIVE_DIR}/common/image_bpe_tokenizer.cpp
  ${NATIVE_DIR}/common/image_preprocess_common.cpp
)
target_include_directories(umm_native_common PUBLIC ${NATIVE_DIR})
target_link_libraries(umm_native_common PUBLIC ${CMAKE_DL_LIBS})
if(nlohmann_json_FOUND)
  target_link_libraries(umm_native_common PUBLIC nlohmann_json::nlohmann_json)
else()
  target_include_directories(umm_native_common PUBLIC ${NLOHMANN_JSON_INCLUDE})
endif()

# Trailing-noise trim self-check. No CUDA, so it runs on any host.
enable_testing()
add_executable(firered_asr2_kaldi_fbank_test
  ${NATIVE_DIR}/firered_asr2/test_kaldi_fbank.cpp
  ${NATIVE_DIR}/firered_asr2/kaldi_fbank.cpp
)
target_include_directories(firered_asr2_kaldi_fbank_test PRIVATE ${NATIVE_DIR})
add_test(NAME firered_asr2_kaldi_fbank_test COMMAND firered_asr2_kaldi_fbank_test)

add_executable(tts_tail_trim_test
  ${NATIVE_DIR}/tts/tail_trim_test.cpp
  ${NATIVE_DIR}/tts/tail_trim.cpp
)
target_include_directories(tts_tail_trim_test PRIVATE ${NATIVE_DIR}/tts)
add_test(NAME tts_tail_trim_test COMMAND tts_tail_trim_test)

add_executable(stage_video_common_test
  video_stage_common_test.cpp
)
target_link_libraries(stage_video_common_test PRIVATE umm_stage_common)
add_test(NAME stage_video_common_test COMMAND stage_video_common_test)

add_executable(request_telemetry_test
  request_telemetry_test.cpp
)
target_link_libraries(request_telemetry_test PRIVATE umm_stage_common)
add_test(NAME request_telemetry_test COMMAND request_telemetry_test)

add_executable(image_request_telemetry_test
  image_request_telemetry_test.cpp
)
target_link_libraries(image_request_telemetry_test PRIVATE umm_stage_common)
add_test(NAME image_request_telemetry_test COMMAND image_request_telemetry_test)

add_executable(stage_common_test
  stage_common_test.cpp
)
target_link_libraries(stage_common_test PRIVATE umm_stage_common)
add_test(NAME stage_common_test COMMAND stage_common_test)

add_executable(native_identity_test
  native_identity_test.cpp
)
target_link_libraries(native_identity_test PRIVATE umm_stage_common)
add_test(NAME native_identity_test COMMAND native_identity_test)

add_executable(first_audio_scheduler_test
  first_audio_scheduler_test.cpp
)
target_link_libraries(first_audio_scheduler_test PRIVATE umm_stage_core)
add_test(NAME first_audio_scheduler_test COMMAND first_audio_scheduler_test)

add_executable(kernel_reload_server_test
  kernel_reload_server_test.cpp
)
target_link_libraries(kernel_reload_server_test PRIVATE umm_stage_core)
add_test(NAME kernel_reload_server_test COMMAND kernel_reload_server_test)

# Stage CLI hooks. Links video_stage.cpp, so the checks run against the same
# parse_stage_flag the executable uses, on a host with no CUDA.
add_executable(stage_flag_test
  stage_flag_test.cpp
  video_stage.cpp
  ${NATIVE_DIR}/video/config.cpp
  ${NATIVE_DIR}/video/scheduler.cpp
  ${NATIVE_DIR}/video/mp4_encoder.cpp
  ${NATIVE_DIR}/video/engine.cpp
)
target_include_directories(stage_flag_test PRIVATE ${NATIVE_DIR})
target_link_libraries(stage_flag_test PRIVATE umm_stage_common)
add_test(NAME stage_flag_test COMMAND stage_flag_test)

# h3-unified flag contract is CUDA-free: the test includes the parser section of
# h3_unified_main.cpp with UMM_H3_UNIFIED_FLAG_TEST, so it runs on macOS/CI.
add_executable(h3_unified_flag_test h3_unified_flag_test.cpp)
target_link_libraries(h3_unified_flag_test PRIVATE umm_stage_common)
add_test(NAME h3_unified_flag_test COMMAND h3_unified_flag_test)

# Inkling-2 stage flag + P3c ZMQ control protocol test (CUDA-free).
add_executable(inkling2_p3c_stage_test
  inkling2_p3c_stage_test.cpp
  ${NATIVE_DIR}/inkling2/inkling2_logic_plugin.cpp
)
target_include_directories(inkling2_p3c_stage_test PRIVATE
  ${NATIVE_DIR} ${NATIVE_DIR}/inkling2)
target_compile_definitions(inkling2_p3c_stage_test PRIVATE
  UMM_INKLING2_SRC_DIR="${NATIVE_DIR}/inkling2")
target_link_libraries(inkling2_p3c_stage_test PRIVATE umm_stage_common)
add_test(NAME inkling2_p3c_stage_test COMMAND inkling2_p3c_stage_test)

# NS-05 multi-frame video_url wiring for Inkling-2: host-only checks of the
# frame_selection mapping, raw-frame -> ImageInput conversion, N-placeholder
# chat rendering, and a real bounded FFmpeg decode of a synthetic MP4. No CUDA.
add_executable(inkling2_video_input_test
  inkling2_video_input_test.cpp
  ${NATIVE_DIR}/qwen38/video_input.cpp
  ${NATIVE_DIR}/qwen38/video_sampling.cpp
  ${NATIVE_DIR}/qwen38/image_preprocess.cpp
  ${NATIVE_DIR}/common/image_preprocess_common.cpp
)
target_include_directories(inkling2_video_input_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${NATIVE_DIR} ${NATIVE_DIR}/inkling2)
target_link_libraries(inkling2_video_input_test PRIVATE umm_stage_common umm_video_native)
add_test(NAME inkling2_video_input_test COMMAND inkling2_video_input_test)

# DeepSeek-V4.1-Flash-1214 stage flag + 1214 reasoning control test (CUDA-free).
add_executable(deepseek_v41_stage_test
  deepseek_v41_stage_test.cpp
  ${NATIVE_DIR}/qwen38/video_input.cpp
  ${NATIVE_DIR}/qwen38/video_sampling.cpp
  ${NATIVE_DIR}/qwen38/image_preprocess.cpp
  ${NATIVE_DIR}/common/image_preprocess_common.cpp
)
target_include_directories(deepseek_v41_stage_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR} ${NATIVE_DIR} ${NATIVE_DIR}/deepseek_v41)
target_link_libraries(deepseek_v41_stage_test PRIVATE umm_stage_common umm_video_native)
add_test(NAME deepseek_v41_stage_test COMMAND deepseek_v41_stage_test)

# ---- Video (host contract-stub always available; CUDA kernels when UMM_STAGE_CUDA=ON) ----
add_executable(umm-native-stage-video
  main.cpp video_stage.cpp
  ${NATIVE_DIR}/video/config.cpp
  ${NATIVE_DIR}/video/scheduler.cpp
  ${NATIVE_DIR}/video/mp4_encoder.cpp
  ${NATIVE_DIR}/video/engine.cpp
)
target_include_directories(umm-native-stage-video PRIVATE ${NATIVE_DIR})
target_link_libraries(umm-native-stage-video PRIVATE umm_stage_common)

# Process-level checks: --help exits 0, and a flag of another stage exits
# non-zero before any model load.
add_test(NAME stage_video_help COMMAND umm-native-stage-video --help)
add_test(NAME stage_video_rejects_image_backend
  COMMAND umm-native-stage-video --kind video --image-backend 2512)
add_test(NAME stage_video_rejects_batch_size
  COMMAND umm-native-stage-video --kind video --batch-size 4)
set_tests_properties(stage_video_rejects_image_backend stage_video_rejects_batch_size
  PROPERTIES WILL_FAIL TRUE)


if(UMM_STAGE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_executable(tts_request_allocator_test
    tts_request_allocator_test.cpp
    ${NATIVE_DIR}/common/cuda_request_allocator.cpp
  )
  target_include_directories(tts_request_allocator_test PRIVATE ${NATIVE_DIR})
  target_compile_definitions(tts_request_allocator_test PRIVATE
    UMM_NATIVE_REQUEST_ALLOCATOR=1)
  target_link_libraries(tts_request_allocator_test PRIVATE
    umm_stage_core CUDA::cudart)
  set_target_properties(tts_request_allocator_test PROPERTIES CUDA_ARCHITECTURES 90)
  add_test(NAME tts_request_allocator_test COMMAND tts_request_allocator_test)

  add_executable(asr_request_allocator_test
    asr_request_allocator_test.cpp
    ${NATIVE_DIR}/common/cuda_request_allocator.cpp
  )
  target_include_directories(asr_request_allocator_test PRIVATE ${NATIVE_DIR})
  target_compile_definitions(asr_request_allocator_test PRIVATE
    UMM_NATIVE_REQUEST_ALLOCATOR=1)
  target_link_libraries(asr_request_allocator_test PRIVATE
    umm_stage_core CUDA::cudart)
  set_target_properties(asr_request_allocator_test PROPERTIES CUDA_ARCHITECTURES 90)
  add_test(NAME asr_request_allocator_test COMMAND asr_request_allocator_test)

  target_sources(umm-native-stage-video PRIVATE
    ${NATIVE_DIR}/common/cuda_request_allocator.cpp
    ${NATIVE_DIR}/video/safetensors_mmap.cpp
    ${NATIVE_DIR}/video/umt5_tokenizer.cpp
    ${NATIVE_DIR}/video/umt5_encoder.cpp
    ${NATIVE_DIR}/video/wan_vae.cpp
    ${NATIVE_DIR}/video/wan_dit.cpp
    ${NATIVE_DIR}/video/cuda_kernels.cu
    ${NATIVE_DIR}/video/wan_vae_kernels.cu
    ${NATIVE_DIR}/video/umt5_kernels.cu
    ${NATIVE_DIR}/video/wan_dit_kernels.cu
  )
  target_compile_definitions(umm-native-stage-video PRIVATE UMM_VIDEO_CUDA=1 UMM_VIDEO_WAN_FULL=1 UMM_NATIVE_REQUEST_ALLOCATOR=1)
  target_link_libraries(umm-native-stage-video PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
  set_target_properties(umm-native-stage-video PROPERTIES CUDA_ARCHITECTURES 90)

  # ---- ASR (FireRedASR2-LLM 8.3B + Qwen3-ASR) ----
  add_executable(umm-native-stage-asr
    main.cpp asr_stage.cpp
    ${NATIVE_DIR}/common/cuda_request_allocator.cpp
    ${NATIVE_DIR}/firered_asr2/kaldi_fbank.cpp
    ${NATIVE_DIR}/firered_asr2/engine.cu
    ${NATIVE_DIR}/umm_asr_native/feature_frontend.cpp
    ${NATIVE_DIR}/umm_asr_native/tokenizer.cpp
    ${NATIVE_DIR}/umm_asr_native/safetensors.cpp
    ${NATIVE_DIR}/umm_asr_native/engine.cpp
    ${NATIVE_DIR}/umm_asr_native/cuda_kernels.cu
  )
  target_compile_definitions(umm-native-stage-asr PRIVATE
    UMM_NATIVE_REQUEST_ALLOCATOR=1)
  target_link_libraries(umm-native-stage-asr PRIVATE umm_stage_common CUDA::cudart CUDA::cublas)
  set_target_properties(umm-native-stage-asr PROPERTIES CUDA_ARCHITECTURES 90)

  # ---- Omni ----
  add_executable(umm-native-stage-omni
    main.cpp omni_stage.cpp
    ${NATIVE_DIR}/omni/image_preprocess.cpp
    ${NATIVE_DIR}/omni/tokenizer.cpp
    ${NATIVE_DIR}/omni/mrope.cpp
    ${NATIVE_DIR}/omni/cuda_kernels_omni.cu
    ${NATIVE_DIR}/omni/omni_gemm.cu
    ${NATIVE_DIR}/omni/vision_forward.cu
    ${NATIVE_DIR}/omni/merger.cu
    ${NATIVE_DIR}/omni/text_decoder.cu
    ${NATIVE_DIR}/omni/omni_engine.cu
  )
  target_link_libraries(umm-native-stage-omni PRIVATE umm_stage_common umm_native_common CUDA::cudart)
  set_target_properties(umm-native-stage-omni PROPERTIES CUDA_ARCHITECTURES 90)

  # ---- Qwen3.8-27B ----
  add_executable(umm-native-stage-qwen38
    main.cpp qwen38_stage.cpp
    ${NATIVE_DIR}/common/cuda_request_allocator.cpp
    ${NATIVE_DIR}/qwen38/image_preprocess.cpp
    ${NATIVE_DIR}/qwen38/video_sampling.cpp
    ${NATIVE_DIR}/qwen38/video_input.cpp
    ${NATIVE_DIR}/qwen38/prompt.cpp
    ${NATIVE_DIR}/qwen38/engine.cu
    ${NATIVE_DIR}/qwen38/qwen38_kernels.cu
    ${NATIVE_DIR}/qwen38/qwen38_gemm.cu
  )
  target_include_directories(umm-native-stage-qwen38 PRIVATE ${NATIVE_DIR})
  target_compile_definitions(umm-native-stage-qwen38 PRIVATE UMM_NATIVE_REQUEST_ALLOCATOR=1)
  target_link_libraries(umm-native-stage-qwen38 PRIVATE umm_stage_common umm_native_common umm_video_native CUDA::cudart)
  set_target_properties(umm-native-stage-qwen38 PROPERTIES CUDA_ARCHITECTURES 90)

  # ---- TTS ----
  find_package(ICU QUIET COMPONENTS uc i18n)
  if(NOT TARGET ICU::uc)
    find_path(ICU_INCLUDE_DIR unicode/unistr.h REQUIRED)
    find_library(ICU_UC_LIBRARY NAMES icuuc REQUIRED)
    find_library(ICU_I18N_LIBRARY NAMES icui18n REQUIRED)
    add_library(ICU::uc UNKNOWN IMPORTED)
    set_target_properties(ICU::uc PROPERTIES IMPORTED_LOCATION "${ICU_UC_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${ICU_INCLUDE_DIR}")
    add_library(ICU::i18n UNKNOWN IMPORTED)
    set_target_properties(ICU::i18n PROPERTIES IMPORTED_LOCATION "${ICU_I18N_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${ICU_INCLUDE_DIR}")
  endif()

  add_executable(umm-native-stage-tts
    main.cpp tts_stage.cpp
    ${NATIVE_DIR}/common/cuda_request_allocator.cpp
    ${NATIVE_DIR}/tts/wav_io.cpp
    ${NATIVE_DIR}/tts/safetensors.cpp
    ${NATIVE_DIR}/tts/bpe_tokenizer.cpp
    ${NATIVE_DIR}/tts/prompt.cpp
    ${NATIVE_DIR}/tts/engine.cpp
    ${NATIVE_DIR}/tts/codec.cpp
    ${NATIVE_DIR}/tts/tail_trim.cpp
    ${NATIVE_DIR}/tts/cuda_kernels.cu
  )
  target_include_directories(umm-native-stage-tts PRIVATE
    ${NATIVE_DIR} ${NATIVE_DIR}/tts)
  target_compile_definitions(umm-native-stage-tts PRIVATE
    UMM_NATIVE_REQUEST_ALLOCATOR=1)
  target_link_libraries(umm-native-stage-tts PRIVATE
    umm_stage_common ICU::uc ICU::i18n CUDA::cudart)
  set_target_properties(umm-native-stage-tts PROPERTIES CUDA_ARCHITECTURES 90)

  # ---- MiniCPM-o 4.5 CosyVoice2 TTS (W130-2, pure C++/CUDA) ----
  add_executable(umm-native-stage-minicpmo-tts
    main.cpp minicpmo_tts_stage.cpp
    ${NATIVE_DIR}/minicpmo/minicpmo_tokenizer.cpp
    ${NATIVE_DIR}/minicpmo/minicpmo_tts.cu
    ${NATIVE_DIR}/minicpmo/minicpmo_token2wav.cu
    ${NATIVE_DIR}/minicpmo/minicpmo_duplex.cu
    ${NATIVE_DIR}/minicpmo/minicpmo_llm.cu
    ${NATIVE_DIR}/minicpmo/minicpmo_audio.cu
    ${NATIVE_DIR}/minicpmo/minicpmo_vision.cu
    ${NATIVE_DIR}/tts/wav_io.cpp
  )
  target_include_directories(umm-native-stage-minicpmo-tts PRIVATE
    ${NATIVE_DIR} ${NATIVE_DIR}/minicpmo ${NATIVE_DIR}/tts)
  target_compile_definitions(umm-native-stage-minicpmo-tts PRIVATE
    UMM_MINICPMO_DEFAULT_PROMPT="${CMAKE_CURRENT_SOURCE_DIR}/../minicpmo/assets/default_prompt.bin")
  target_link_libraries(umm-native-stage-minicpmo-tts PRIVATE
    umm_stage_common umm_native_common CUDA::cudart CUDA::cublas)
  set_target_properties(umm-native-stage-minicpmo-tts PROPERTIES
    CUDA_ARCHITECTURES 90a)

  # ---- Image (Qwen-Image-2512 + Qwen-Image-2.1) ----
  find_package(ZLIB REQUIRED)
  add_library(umm_image2512_backend OBJECT
    ${NATIVE_DIR}/image/scheduler.cpp
    ${NATIVE_DIR}/image/png.cpp
    ${NATIVE_DIR}/image/tokenizer.cpp
    ${NATIVE_DIR}/image/packing.cpp
    ${NATIVE_DIR}/image/tensor.cpp
    ${NATIVE_DIR}/image/weights.cpp
    ${NATIVE_DIR}/image/text_encoder.cpp
    ${NATIVE_DIR}/image/dit.cpp
    ${NATIVE_DIR}/image/vae.cpp
    ${NATIVE_DIR}/image/engine.cpp
    ${NATIVE_DIR}/image/cuda_kernels.cu
  )
  target_include_directories(umm_image2512_backend PRIVATE
    ${NATIVE_DIR}/image ${NATIVE_DIR} ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(umm_image2512_backend PRIVATE
    umm_native_common CUDA::cudart CUDA::cublas CUDA::cublasLt ZLIB::ZLIB)
  if(nlohmann_json_FOUND)
    target_link_libraries(umm_image2512_backend PRIVATE nlohmann_json::nlohmann_json)
  else()
    target_include_directories(umm_image2512_backend PRIVATE ${NLOHMANN_JSON_INCLUDE})
  endif()
  set_target_properties(umm_image2512_backend PROPERTIES CUDA_ARCHITECTURES 90)

  add_library(umm_image21_backend OBJECT
    ${NATIVE_DIR}/image2/scheduler.cpp
    ${NATIVE_DIR}/image2/png.cpp
    ${NATIVE_DIR}/image2/tokenizer.cpp
    ${NATIVE_DIR}/image2/tensor.cpp
    ${NATIVE_DIR}/image2/weights.cpp
    ${NATIVE_DIR}/image2/text_encoder.cpp
    ${NATIVE_DIR}/image2/dit.cpp
    ${NATIVE_DIR}/image2/vae.cpp
    ${NATIVE_DIR}/image2/engine.cpp
    ${NATIVE_DIR}/image2/cuda_kernels.cu
  )
  target_include_directories(umm_image21_backend PRIVATE
    ${NATIVE_DIR}/image2 ${NATIVE_DIR} ${UMM_ROOT}/include ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_definitions(umm_image21_backend PRIVATE
    UMM_NATIVE_REQUEST_ALLOCATOR=1)
  target_link_libraries(umm_image21_backend PRIVATE
    umm_native_common CUDA::cudart CUDA::cublas CUDA::cublasLt ZLIB::ZLIB)
  if(nlohmann_json_FOUND)
    target_link_libraries(umm_image21_backend PRIVATE nlohmann_json::nlohmann_json)
  else()
    target_include_directories(umm_image21_backend PRIVATE ${NLOHMANN_JSON_INCLUDE})
  endif()
  set_target_properties(umm_image21_backend PROPERTIES CUDA_ARCHITECTURES 90)

  add_executable(image2_request_allocator_test
    image2_request_allocator_test.cpp
    ${NATIVE_DIR}/common/cuda_request_allocator.cpp
  )
  target_include_directories(image2_request_allocator_test PRIVATE
    ${NATIVE_DIR} ${UMM_ROOT}/include ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_definitions(image2_request_allocator_test PRIVATE
    UMM_NATIVE_REQUEST_ALLOCATOR=1)
  target_link_libraries(image2_request_allocator_test PRIVATE
    umm_image21_backend umm_stage_core CUDA::cudart CUDA::cublas CUDA::cublasLt)
  set_target_properties(image2_request_allocator_test PROPERTIES CUDA_ARCHITECTURES 90)
  add_test(NAME image2_request_allocator_test COMMAND image2_request_allocator_test)

  add_executable(umm-native-stage-image
    main.cpp image_stage.cpp
    ${NATIVE_DIR}/common/cuda_request_allocator.cpp
    $<TARGET_OBJECTS:umm_image2512_backend>
    $<TARGET_OBJECTS:umm_image21_backend>
  )
  target_include_directories(umm-native-stage-image PRIVATE ${NATIVE_DIR})
  target_compile_definitions(umm-native-stage-image PRIVATE
    UMM_NATIVE_REQUEST_ALLOCATOR=1)
  target_link_libraries(umm-native-stage-image PRIVATE
    umm_stage_common umm_native_common CUDA::cudart CUDA::cublas CUDA::cublasLt ZLIB::ZLIB)
  set_target_properties(umm-native-stage-image PROPERTIES CUDA_ARCHITECTURES 90)

  # ---- Flagship MiniMax-H3-Image (100% Pure C++/CUDA) ----
  add_executable(umm-native-stage-h3-image
    main.cpp h3_image_stage.cpp
    ${NATIVE_DIR}/h3/scheduler.cpp
    ${NATIVE_DIR}/h3/layout.cpp
    ${NATIVE_DIR}/h3/embeddings.cpp
    ${NATIVE_DIR}/h3/tokenizer.cpp
    ${NATIVE_DIR}/h3/png.cpp
    ${NATIVE_DIR}/h3/device.cu
    ${NATIVE_DIR}/h3/weights.cu
    ${NATIVE_DIR}/h3/kernels.cu
    ${NATIVE_DIR}/h3/text_encoder.cu
    ${NATIVE_DIR}/h3/dit.cu
    ${NATIVE_DIR}/h3/vae.cu
    ${NATIVE_DIR}/h3/engine.cu
  )
  target_include_directories(umm-native-stage-h3-image PRIVATE
    ${NATIVE_DIR} ${NATIVE_DIR}/h3)
  target_link_libraries(umm-native-stage-h3-image PRIVATE
    umm_stage_common umm_native_common CUDA::cudart CUDA::cublas CUDA::cublasLt ZLIB::ZLIB)
  set_target_properties(umm-native-stage-h3-image PROPERTIES CUDA_ARCHITECTURES 90a)

  # ---- Flagship Inkling-2-Mini Loop Transformer + Vision (100% Pure C++/CUDA) ----
  add_executable(umm-native-stage-inkling2
    main.cpp inkling2_stage.cpp
    ${NATIVE_DIR}/inkling2/inkling2_safetensors.cpp
    ${NATIVE_DIR}/inkling2/inkling2_tokenizer.cpp
    ${NATIVE_DIR}/inkling2/inkling2_weights.cpp
    ${NATIVE_DIR}/inkling2/inkling2_kernels.cu
    ${NATIVE_DIR}/inkling2/engine.cu
    ${NATIVE_DIR}/inkling2_vision/vision_preprocess.cpp
    ${NATIVE_DIR}/inkling2_vision/vision_kernels.cu
    ${NATIVE_DIR}/inkling2_vision/vision_encoder.cu
    ${NATIVE_DIR}/kv_cache/tiered_kv_cache.cpp
    ${NATIVE_DIR}/kv_cache/fused_indexer.cu
    # NS-05: shared bounded FFmpeg frame extractor (uniform/temporal) plus its
    # Qwen preprocessing dependency; zero duplicate decoder code.
    ${NATIVE_DIR}/qwen38/video_input.cpp
    ${NATIVE_DIR}/qwen38/video_sampling.cpp
    ${NATIVE_DIR}/qwen38/image_preprocess.cpp
  )
  target_include_directories(umm-native-stage-inkling2 PRIVATE
    ${NATIVE_DIR} ${NATIVE_DIR}/inkling2 ${NATIVE_DIR}/inkling2_vision
    ${NATIVE_DIR}/kv_cache ${UMM_ROOT}/include)
  target_compile_definitions(umm-native-stage-inkling2 PRIVATE
    UMM_KV_CACHE_CUDA=1 UMM_INKLING2_HAS_VISION=1
    UMM_INKLING2_HAS_FUSED_INDEXER=1)
  target_link_libraries(umm-native-stage-inkling2 PRIVATE
    umm_stage_common umm_native_common umm_video_native CUDA::cudart CUDA::cublas CUDA::cublasLt)
  find_library(UMM_IBVERBS_LIB ibverbs)
  find_path(UMM_IBVERBS_INCLUDE infiniband/verbs.h)
  if(UMM_IBVERBS_LIB AND UMM_IBVERBS_INCLUDE)
    target_sources(umm-native-stage-inkling2 PRIVATE ${UMM_ROOT}/src/relay/gdr_transport.cpp)
    target_include_directories(umm-native-stage-inkling2 PRIVATE ${UMM_IBVERBS_INCLUDE})
    target_compile_definitions(umm-native-stage-inkling2 PRIVATE UMMINFER_WITH_GDR_RDMA=1)
    target_link_libraries(umm-native-stage-inkling2 PRIVATE ${UMM_IBVERBS_LIB})
  endif()
  set_target_properties(umm-native-stage-inkling2 PROPERTIES CUDA_ARCHITECTURES 90a)

  # ---- Flagship DeepSeek-V4.1-Flash-1214 TP=4 + Vision + Engram + DSpark (100% Pure C++/CUDA) ----
  add_executable(umm-native-stage-deepseek-v41
    umm_native_stage_deepseek_v41.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_safetensors.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_engram.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_tokenizer.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_weights.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_vision.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_dense_fp8_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_humming_dense_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_moe_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_humming_moe_w13_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_humming_moe_w2_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_tiervq_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_mla_indexer_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_mhc_ar_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_dspark_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/engine.cu
    ${NATIVE_DIR}/qwen38/video_input.cpp
    ${NATIVE_DIR}/qwen38/video_sampling.cpp
    ${NATIVE_DIR}/qwen38/image_preprocess.cpp
  )
  target_include_directories(umm-native-stage-deepseek-v41 PRIVATE
    ${NATIVE_DIR} ${NATIVE_DIR}/deepseek_v41 ${NATIVE_DIR}/deepseek_v41/third_party/humming/include ${NATIVE_DIR}/kv_cache ${UMM_ROOT}/include)
  target_compile_options(umm-native-stage-deepseek-v41 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -diag-suppress=161,177>)
  target_link_libraries(umm-native-stage-deepseek-v41 PRIVATE
    umm_stage_common umm_native_common umm_video_native
    CUDA::cudart CUDA::cublas CUDA::cublasLt)
  set_target_properties(umm-native-stage-deepseek-v41 PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON)

  add_executable(umm-dsv41-bench
    ${NATIVE_DIR}/deepseek_v41/dsv41_bench_e2e.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_safetensors.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_engram.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_tokenizer.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_weights.cpp
    ${NATIVE_DIR}/deepseek_v41/dsv41_vision.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_dense_fp8_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_humming_dense_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_moe_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_humming_moe_w13_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_humming_moe_w2_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_tiervq_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_mla_indexer_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_mhc_ar_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/kernels/dsv41_dspark_sm90.cu
    ${NATIVE_DIR}/deepseek_v41/engine.cu
  )
  target_include_directories(umm-dsv41-bench PRIVATE
    ${NATIVE_DIR} ${NATIVE_DIR}/deepseek_v41 ${NATIVE_DIR}/deepseek_v41/third_party/humming/include ${UMM_ROOT}/include)
  target_compile_options(umm-dsv41-bench PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -diag-suppress=161,177>)
  target_link_libraries(umm-dsv41-bench PRIVATE
    umm_native_common CUDA::cudart CUDA::cublas CUDA::cublasLt)
  set_target_properties(umm-dsv41-bench PROPERTIES
    CUDA_ARCHITECTURES 90a
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON)

  # ---- Flagship MiniMax-H3 Video+Audio (100% Pure C++/CUDA) ----
  add_executable(umm-native-stage-h3-video
    main.cpp h3_video_stage.cpp
    ${NATIVE_DIR}/h3/scheduler.cpp
    ${NATIVE_DIR}/h3/layout.cpp
    ${NATIVE_DIR}/h3/embeddings.cpp
    ${NATIVE_DIR}/h3/tokenizer.cpp
    ${NATIVE_DIR}/h3/png.cpp
    ${NATIVE_DIR}/h3/device.cu
    ${NATIVE_DIR}/h3/weights.cu
    ${NATIVE_DIR}/h3/kernels.cu
    ${NATIVE_DIR}/h3/text_encoder.cu
    ${NATIVE_DIR}/h3_video/video_scheduler.cpp
    ${NATIVE_DIR}/h3_video/video_layout.cpp
    ${NATIVE_DIR}/h3_video/wav_writer.cpp
    ${NATIVE_DIR}/h3_video/video_kernels.cu
    ${NATIVE_DIR}/h3_video/video_dit.cu
    ${NATIVE_DIR}/h3_video/video_vae.cu
    ${NATIVE_DIR}/h3_video/audio_vae.cu
    ${NATIVE_DIR}/h3_video/video_engine.cu
  )
  target_include_directories(umm-native-stage-h3-video PRIVATE
    ${NATIVE_DIR} ${NATIVE_DIR}/h3 ${NATIVE_DIR}/h3_video)
  target_link_libraries(umm-native-stage-h3-video PRIVATE
    umm_stage_common umm_native_common CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::curand ZLIB::ZLIB)
  set_target_properties(umm-native-stage-h3-video PROPERTIES CUDA_ARCHITECTURES 90a)

  # ---- Flagship co-resident H3-Image + H3-Video sharing one Qwen3VL-32B ----
  # The main TU is compiled by nvcc so the inline SharedH3TextEncoder bodies in
  # h3/engine.hpp are visible to the host parser/runtime. Sources are the exact
  # union of the h3-image and h3-video target lists, each compiled once.
  set_source_files_properties(h3_unified_main.cpp PROPERTIES LANGUAGE CUDA)
  add_executable(umm-native-stage-h3-unified
    h3_unified_main.cpp
    ${NATIVE_DIR}/h3/scheduler.cpp
    ${NATIVE_DIR}/h3/layout.cpp
    ${NATIVE_DIR}/h3/embeddings.cpp
    ${NATIVE_DIR}/h3/tokenizer.cpp
    ${NATIVE_DIR}/h3/png.cpp
    ${NATIVE_DIR}/h3/device.cu
    ${NATIVE_DIR}/h3/weights.cu
    ${NATIVE_DIR}/h3/kernels.cu
    ${NATIVE_DIR}/h3/text_encoder.cu
    ${NATIVE_DIR}/h3/dit.cu
    ${NATIVE_DIR}/h3/vae.cu
    ${NATIVE_DIR}/h3/engine.cu
    ${NATIVE_DIR}/h3_video/video_scheduler.cpp
    ${NATIVE_DIR}/h3_video/video_layout.cpp
    ${NATIVE_DIR}/h3_video/wav_writer.cpp
    ${NATIVE_DIR}/h3_video/video_kernels.cu
    ${NATIVE_DIR}/h3_video/video_dit.cu
    ${NATIVE_DIR}/h3_video/video_vae.cu
    ${NATIVE_DIR}/h3_video/audio_vae.cu
    ${NATIVE_DIR}/h3_video/video_engine.cu
  )
  target_include_directories(umm-native-stage-h3-unified PRIVATE
    ${NATIVE_DIR} ${NATIVE_DIR}/h3 ${NATIVE_DIR}/h3_video)
  target_link_libraries(umm-native-stage-h3-unified PRIVATE
    umm_stage_common umm_native_common CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::curand ZLIB::ZLIB)
  set_target_properties(umm-native-stage-h3-unified PROPERTIES CUDA_ARCHITECTURES 90a)

  # ---- Fish Audio Realtime1-Mini ATD + GTCRN Denoiser + CAM++ Speaker Verifier ----
  add_executable(umm-native-stage-atd
    atd_stage_main.cpp
    ${NATIVE_DIR}/duplex_atd/fish_atd_audio.cu
    ${NATIVE_DIR}/duplex_atd/fish_atd_engine.cu
    ${NATIVE_DIR}/qwen38/qwen38_kernels.cu
    ${NATIVE_DIR}/audio_front/gtcrn_denoiser.cpp
    ${NATIVE_DIR}/audio_front/campplus_verifier.cu
  )
  target_include_directories(umm-native-stage-atd PRIVATE
    ${NATIVE_DIR}/duplex_atd ${NATIVE_DIR}/qwen38
    ${NATIVE_DIR}/audio_front ${UMM_ROOT}/include)
  target_link_libraries(umm-native-stage-atd PRIVATE
    umm_stage_common CUDA::cudart CUDA::cublas)
  set_target_properties(umm-native-stage-atd PROPERTIES CUDA_ARCHITECTURES 90a)
endif()
