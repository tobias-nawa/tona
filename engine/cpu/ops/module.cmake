# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Shared CPU kernels of the native models (cpu/ops/): Q8_0, F16 and F32 GEMM with runtime SIMD dispatch, conv, norms,
# activations, attention (tona_cpu_ops). Included from engine/CMakeLists.txt after cpu/module.cmake.
set(TONA_CPU_OPS_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/gemm_q8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gemm_f16.cpp
    ${CMAKE_CURRENT_LIST_DIR}/conv.cpp
    ${CMAKE_CURRENT_LIST_DIR}/norm_act.cpp
    ${CMAKE_CURRENT_LIST_DIR}/attn.cpp)

if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    list(APPEND TONA_CPU_OPS_SOURCES ${CMAKE_CURRENT_LIST_DIR}/gemm_q8_avx512.cpp)
endif()

add_library(tona_cpu_ops ${TONA_CPU_OPS_SOURCES})
target_include_directories(tona_cpu_ops PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_cpu_ops PUBLIC tona_cpu tona_model)

if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/gemm_q8.cpp PROPERTIES
        COMPILE_OPTIONS -ffp-contract=off)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/gemm_q8_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "-ffp-contract=off;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni")
endif()
