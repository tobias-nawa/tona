# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Shared CPU kernels of the native models (cpu/ops/): Q8_0, F16 and F32 GEMM with runtime SIMD dispatch, conv, norms,
# activations, attention (tona_cpu_ops). Included from engine/CMakeLists.txt after cpu/module.cmake.
set(TONA_CPU_OPS_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/gemm_q8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gemm_f16.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gemm_f16_avx2.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gemm_blocked.cpp
    ${CMAKE_CURRENT_LIST_DIR}/conv.cpp
    ${CMAKE_CURRENT_LIST_DIR}/norm_act.cpp
    ${CMAKE_CURRENT_LIST_DIR}/exp_f32.cpp
    ${CMAKE_CURRENT_LIST_DIR}/attn.cpp)

if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    list(APPEND TONA_CPU_OPS_SOURCES ${CMAKE_CURRENT_LIST_DIR}/gemm_q8_avx512.cpp
         ${CMAKE_CURRENT_LIST_DIR}/gemm_dot_avx512.cpp ${CMAKE_CURRENT_LIST_DIR}/exp_avx512.cpp)
elseif(MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|ARM64|aarch64)$")
    # The blocked GEMM of the document reader. Not the Q8 VNNI tile (needs -mavx512vnni) and not exp_avx512, which
    # reproduces glibc's expf and would change the numbers of MSVC's expf.
    list(APPEND TONA_CPU_OPS_SOURCES ${CMAKE_CURRENT_LIST_DIR}/gemm_dot_avx512.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/gemm_dot_avx512.cpp PROPERTIES COMPILE_OPTIONS
        "/arch:AVX2;/fp:precise")
elseif(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    list(APPEND TONA_CPU_OPS_SOURCES ${CMAKE_CURRENT_LIST_DIR}/gemm_neon.cpp)
    # a product and its sum round separately in the k tail (the reference of tests/test_gemm_neon.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/gemm_neon.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()

if(MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|ARM64|aarch64)$")
    # The AVX2 F16/F32 tiles. MSVC has no per-CPU default, so this one file gets /arch:AVX2 and gemm_f16.cpp calls it only
    # when CPUID says AVX2, FMA and F16C. Elsewhere the file takes the project's -march (and only builds its kernels when
    # that includes them), which keeps Linux and macOS bit-identical.
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/gemm_f16_avx2.cpp PROPERTIES COMPILE_OPTIONS
        "/arch:AVX2;/fp:precise")
    # The attention and the Q8_0 GEMM of the speech models guard their AVX2 code at compile time; AVX2 is the baseline of the Linux build too (x86-64-v3)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/attn.cpp ${CMAKE_CURRENT_LIST_DIR}/gemm_q8.cpp
                                PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
endif()

add_library(tona_cpu_ops ${TONA_CPU_OPS_SOURCES})
target_include_directories(tona_cpu_ops PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_cpu_ops PUBLIC tona_cpu tona_model)
if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    # gemm_blocked.cpp (MinerU only) picks the blocked kernel when the CPU has AVX-512 at run time
    target_compile_definitions(tona_cpu_ops PRIVATE TONA_CPU_OPS_DOT_AVX512 TONA_CPU_OPS_EXP_AVX512)
elseif(MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|ARM64|aarch64)$")
    target_compile_definitions(tona_cpu_ops PRIVATE TONA_CPU_OPS_DOT_AVX512)
endif()

if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/gemm_q8.cpp PROPERTIES
        COMPILE_OPTIONS -ffp-contract=off)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/exp_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "-ffp-contract=off;-mavx2;-mfma;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/gemm_dot_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "-ffp-contract=off;-mavx2;-mfma;-mf16c;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/gemm_q8_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "-ffp-contract=off;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni")
endif()

tona_unit_test(gemm_dot SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_gemm_dot.cpp LIBS tona_cpu_ops)
tona_unit_test(exp SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_exp.cpp LIBS tona_cpu_ops)
tona_unit_test(gemm_neon SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_gemm_neon.cpp LIBS tona_cpu_ops)

# Development tool: GFLOP/s of the GEMMs on the shapes of the MinerU vision encoder
add_executable(bench_gemm EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/tests/bench_gemm.cpp)
target_link_libraries(bench_gemm PRIVATE tona_cpu_ops)
