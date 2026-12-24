# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# CPU part (cpu/): the shared expert kernels and the f32 oracles of the models (tona_cpu); included by
# engine/CMakeLists.txt after models/module.cmake.
set(TONA_REF_REGISTER_DECLS "")
set(TONA_REF_REGISTER_CALLS "")
foreach(m IN LISTS TONA_MODEL_MODULES)
    string(APPEND TONA_REF_REGISTER_DECLS "void register_${m}();\n")
    string(APPEND TONA_REF_REGISTER_CALLS "    register_${m}();\n")
endforeach()
configure_file(${PROJECT_SOURCE_DIR}/models/ref/register_all.cpp.in ${CMAKE_BINARY_DIR}/models_ref_register_all.cpp
               @ONLY)

set(TONA_CPU_COMMON_SOURCES
    ${PROJECT_SOURCE_DIR}/models/ref/ref_factory.cpp
    ${CMAKE_BINARY_DIR}/models_ref_register_all.cpp
    ${PROJECT_SOURCE_DIR}/models/ref/ref_ops.cpp
    ${PROJECT_SOURCE_DIR}/models/ref/ref_blocks.cpp
    ${PROJECT_SOURCE_DIR}/models/ref/ref_helper.cpp
    ${TONA_MODEL_REF_SOURCES}
    ${CMAKE_CURRENT_LIST_DIR}/team_pool.cpp
    ${CMAKE_CURRENT_LIST_DIR}/wait_class.cpp)

# CPU experts must round bit-identically to the GPU (cpu/detmath.h): explicit fma only
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    # experts/experts.cpp / experts/experts_avx2.cpp use x86 SIMD intrinsics; on arm64 every entry point throws
    # team_pool.cpp and wait_class.cpp are portable: the CUDA backend parks its CPU expert threads through them on every system
    add_library(tona_cpu ${TONA_CPU_COMMON_SOURCES} ${CMAKE_CURRENT_LIST_DIR}/experts/experts_unsupported.cpp)
elseif(MSVC)
    # Windows MSVC x64: the portable AVX2+FMA+BMI2+F16C expert kernels (/arch:AVX2 /fp:precise) and the AVX-512 ones.
    # MSVC takes AVX-512 intrinsics without an ISA flag, so experts.cpp is built at the AVX2 level like every other file
    # and runs only where cpu/x86_features.h finds the CPU and the OS ready (the same run-time dispatch as on Linux).
    add_library(tona_cpu ${TONA_CPU_COMMON_SOURCES}
        ${CMAKE_CURRENT_LIST_DIR}/experts/experts_dispatch.cpp
        ${CMAKE_CURRENT_LIST_DIR}/experts/experts.cpp
        ${CMAKE_CURRENT_LIST_DIR}/experts/experts_avx2.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/experts/experts.cpp
        ${CMAKE_CURRENT_LIST_DIR}/experts/experts_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
else()
    add_library(tona_cpu ${TONA_CPU_COMMON_SOURCES}
        ${CMAKE_CURRENT_LIST_DIR}/experts/experts_dispatch.cpp
        ${CMAKE_CURRENT_LIST_DIR}/experts/experts.cpp
        ${CMAKE_CURRENT_LIST_DIR}/experts/experts_avx2.cpp)
endif()
if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/experts/experts.cpp PROPERTIES COMPILE_OPTIONS
        -ffp-contract=off)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/experts/experts_avx2.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-march=x86-64-v3")
    if(TONA_PORTABLE_X86 OR NOT TONA_MARCH STREQUAL "znver5")
        # experts/experts.cpp uses AVX-512 intrinsics (F, BW, DQ, VL, VNNI, VBMI) directly; compile only this TU with those
        # extensions so the binary runs on any x86-64-v3 CPU and dispatches here at runtime.
        set_property(SOURCE ${CMAKE_CURRENT_LIST_DIR}/experts/experts.cpp APPEND PROPERTY COMPILE_OPTIONS
            -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mavx512vbmi)
    endif()
endif()
find_package(Threads REQUIRED)
target_link_libraries(tona_cpu PUBLIC tona_model Threads::Threads)
if(WIN32 AND NOT MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # __builtin_cpu_supports (experts_dispatch.cpp, cpu/ops/gemm_*_avx512.cpp) calls __cpu_model and __cpu_indicator_init of
    # the compiler-rt builtins; the Windows link command here has no default libraries, so every executable that links
    # tona_cpu (the unit tests without tona_gpu) needs them explicitly, as tona_gpu does for the HIP build
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-resource-dir OUTPUT_VARIABLE _TONA_CPU_CLANG_RES
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    file(TO_CMAKE_PATH "${_TONA_CPU_CLANG_RES}" _TONA_CPU_CLANG_RES)
    set(_TONA_CPU_BUILTINS "${_TONA_CPU_CLANG_RES}/lib/windows/clang_rt.builtins-x86_64.lib")
    if(_TONA_CPU_CLANG_RES AND EXISTS "${_TONA_CPU_BUILTINS}")
        target_link_libraries(tona_cpu PUBLIC "${_TONA_CPU_BUILTINS}")
    endif()
endif()
tona_unit_test(cpu_experts_avx2 SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cpu_experts_avx2.cpp LIBS tona_cpu)
add_executable(test_cpu_experts ${CMAKE_CURRENT_LIST_DIR}/tests/test_cpu_experts.cpp)
target_link_libraries(test_cpu_experts PRIVATE tona_cpu)
tona_unit_test(cpu_x86_features SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cpu_x86_features.cpp)
tona_unit_test(stall_guard SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_stall_guard.cpp)
tona_unit_test(cpu_straggler SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cpu_straggler.cpp)
tona_unit_test(cpu_wait_budget SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cpu_wait_budget.cpp)
tona_unit_test(cpu_wait_class SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cpu_wait_class.cpp LIBS tona_cpu)
if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    tona_unit_test(cpu_team_pool SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cpu_team_pool.cpp LIBS tona_cpu)
    if(NOT APPLE)
        find_package(OpenMP QUIET COMPONENTS CXX)
        if(OpenMP_CXX_FOUND)
            add_executable(bench_team_pool ${CMAKE_CURRENT_LIST_DIR}/tests/bench_team_pool.cpp)
            target_include_directories(bench_team_pool PRIVATE ${PROJECT_SOURCE_DIR})
            target_link_libraries(bench_team_pool PRIVATE tona_cpu OpenMP::OpenMP_CXX)
            # A short run as a unit test: the bench instantiates the loops of team_pool.h too, and without a run its instances
            # count as uncovered lines
            add_test(NAME cpu_team_pool_bench COMMAND bench_team_pool 0 20 pool)
            set_tests_properties(cpu_team_pool_bench PROPERTIES LABELS unit)
        endif()
    endif()
endif()
