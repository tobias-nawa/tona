# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Native audio models (models/audio/): shared DSP frontend, CPU ops (Q8_0/F16/Conv/Attn), model registry,
# and Parakeet Ultra FastConformer + TDT + VAD. Included from engine/CMakeLists.txt after cpu/module.cmake.
set(TONA_AUDIO_MODEL_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/registry.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dsp/fft.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dsp/mel.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dsp/sp_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ops/gemm_q8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ops/gemm_f16.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ops/conv.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ops/norm_act.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ops/attn.cpp
    ${CMAKE_CURRENT_LIST_DIR}/parakeet/model.cpp
    ${CMAKE_CURRENT_LIST_DIR}/parakeet/encoder_cpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/parakeet/vad.cpp
    ${CMAKE_CURRENT_LIST_DIR}/parakeet/tdt_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cohere_v2/model.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cohere_v2/chunker.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cohere_v2/coverage.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cohere_v2/span_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cohere_v2/encoder_cpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cohere_v2/decoder_cpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cohere_v2/timestamps.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nemotron_diar/model.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nemotron_diar/encoder_cpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nemotron_diar/aosc.cpp)

if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    list(APPEND TONA_AUDIO_MODEL_SOURCES ${CMAKE_CURRENT_LIST_DIR}/ops/gemm_q8_avx512.cpp)
endif()

add_library(tona_audio_models ${TONA_AUDIO_MODEL_SOURCES})
target_include_directories(tona_audio_models PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_audio_models PUBLIC tona_cpu tona_model)

if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/ops/gemm_q8.cpp PROPERTIES
        COMPILE_OPTIONS -ffp-contract=off)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/ops/gemm_q8_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "-ffp-contract=off;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni")
endif()

tona_unit_test(audio_dsp SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_dsp.cpp LIBS tona_audio_models)
tona_unit_test(audio_ops SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_ops.cpp LIBS tona_audio_models)
tona_unit_test(parakeet_mini SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_parakeet_mini.cpp LIBS tona_audio_models)
tona_unit_test(cohere_mini SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cohere_mini.cpp LIBS tona_audio_models)
tona_unit_test(cohere_coverage SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cohere_coverage.cpp
               LIBS tona_audio_models)
tona_unit_test(nemotron_diar_mini SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_nemotron_diar_mini.cpp
               LIBS tona_audio_models)
tona_unit_test(audio_gguf_validation SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_gguf_validation.cpp
               LIBS tona_audio_models)
