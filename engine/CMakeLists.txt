# Tona, the inference engine for exactly one machine (gfx1200). Build:
#   cmake -S engine -B work/build/engine -G Ninja && cmake --build work/build/engine && ctest --test-dir work/build/engine
# The GPU part needs the toolchain: `source toolchain/env.sh` first.
cmake_minimum_required(VERSION 3.28)
project(tona LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
# Set before any target exists: unit tests that compile server sources which the GPU part below marks as HIP would
# otherwise get an empty HIP_ARCHITECTURES (it is initialized when the target is created)
if(DEFINED ENV{ROCM_PATH} AND DEFINED ENV{TONA_HIPCXX})
    set(TONA_HIP_ARCHS "gfx1200" CACHE STRING "HIP GPU offload targets (semicolon-separated, e.g. gfx1200;gfx1201)")
    set(CMAKE_HIP_ARCHITECTURES ${TONA_HIP_ARCHS})
endif()
# GCC objects are also linked by the HIP linker (lld), which expects PIE
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
# One platform: Zen 5 with AVX-512. Only CI runners and contributors without a Zen 5 CPU change TONA_MARCH, e.g. to
# x86-64-v3; the default leaves every compiler command of the reference build as it was.
# Apple silicon (docs/use/macos.md): clang takes the CPU there through -mcpu, and x86 target names do not exist. The x86 branch is
# the reference line unchanged.
if(MSVC)
    add_compile_options(/W4 /utf-8 /EHsc /bigobj /Zc:preprocessor /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_WIN32_WINNT=0x0A00)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set(TONA_MCPU apple-m1 CACHE STRING "CPU target of the host code on arm64 (-mcpu)")
    add_compile_options(-mcpu=${TONA_MCPU} -Wall -Wextra -Werror)
else()
    set(TONA_MARCH znver5 CACHE STRING "CPU target of the host code (-march)")
    option(TONA_PORTABLE_X86 "Portable x86-64-v3 host binaries with runtime AVX-512 dispatch for CPU experts" OFF)
    if(TONA_PORTABLE_X86)
        add_compile_options(-march=x86-64-v3 -mtune=znver5 -Wall -Wextra -Werror)
    else()
        add_compile_options(-march=${TONA_MARCH} -Wall -Wextra -Werror)
    endif()
endif()
# macOS and Windows have no io_uring: the same DirectRows interface over pread / ReadFile
if(WIN32)
    set(TONA_ROWS_SOURCE base/io/uring_win32.cpp)
elseif(APPLE)
    set(TONA_ROWS_SOURCE base/io/uring_pread.cpp)
else()
    set(TONA_ROWS_SOURCE base/io/uring.cpp)
endif()

# Release build (scripts/release-build.sh): the programs contain no absolute path, so that the same commit gives
# bit-identical programs in any checkout directory, and they find the ROCm runtime in ../lib next to bin/ (the install
# layout of docs/maintain/release.md). Without the option nothing below changes a compiler or linker command.
option(TONA_RELEASE "Release build: no absolute paths in the programs, ROCm runtime found through $ORIGIN/../lib" OFF)
if(TONA_RELEASE)
    get_filename_component(TONA_SOURCE_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. ABSOLUTE)
    if(MSVC)
        # Reproducible PE/PDB builds: strip absolute source roots and build timestamps
        add_compile_options(/experimental:deterministic /pathmap:${TONA_SOURCE_ROOT}=.)
        add_link_options(/Brepro /PDBALTPATH:%_PDB%)
    else()
        # When prefixes overlap, the last matching map wins (GCC and Clang): the build directory therefore comes after
        # the source tree it may lie in
        # -Wdate-time (with -Werror): __DATE__ and __TIME__ would make the programs differ from build to build
        add_compile_options(-ffile-prefix-map=${TONA_SOURCE_ROOT}=. -ffile-prefix-map=${CMAKE_BINARY_DIR}=build -Wdate-time)
        # The toolchain directory shows up through the header paths in the debug info and differs between machines; the
        # ROCm path lies inside the venv and comes after it
        if(DEFINED ENV{VIRTUAL_ENV})
            add_compile_options(-ffile-prefix-map=$ENV{VIRTUAL_ENV}=/toolchain)
        endif()
        if(DEFINED ENV{ROCM_PATH})
            add_compile_options(-ffile-prefix-map=$ENV{ROCM_PATH}=/rocm)
        endif()
        # Content-derived build id instead of a random one
        add_link_options(-Wl,--build-id=sha1)
        # --hip-link would add an absolute rpath to the toolchain's lib directory (clang HIP driver)
        add_link_options($<$<LINK_LANGUAGE:HIP>:-fno-rtlib-add-rpath>)
        # -fopenmp (HIP link of tona_gpu) would add the toolchain's lib directories the same way
        add_link_options($<$<LINK_LANGUAGE:HIP>:-fno-openmp-implicit-rpath>)
        set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
        set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
    endif()
endif()

# Hardening of the host code (engine/cmake/hardening.cmake); the release build always has it. Not part of the
# development build: the reference build keeps every compiler and linker command as it was.
option(TONA_HARDEN "Harden the host code: FORTIFY_SOURCE=3, stack protector, CET, PIE, full RELRO" OFF)
if(TONA_RELEASE OR TONA_HARDEN)
    include(cmake/hardening.cmake)
endif()

# Test builds (never the reference build): sanitizers, and line coverage at -O0 (gcov is only reliable unoptimized)
option(TONA_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(TONA_COVERAGE "Build with gcov instrumentation at -O0" OFF)
if(TONA_SANITIZE)
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()
if(TONA_COVERAGE)
    # atomic counter updates: threads in the tests otherwise corrupt gcov counters (negative hits stop gcovr, GCC bug 68080)
    add_compile_options(-O0 --coverage -fprofile-update=atomic)
    add_link_options(--coverage)
endif()

add_library(tona_model gguf/gguf.cpp gguf/quant.cpp gguf/quant_tile.cpp models/qwen4exp/qwen4exp.cpp models/qwen35moe/qwen35moe.cpp models/nemotron_h/nemotron_h_moe.cpp models/arch.cpp models/binder.cpp models/blocks.cpp models/model_registry.cpp gguf/tokenizer.cpp gguf/pretok_pixtral.cpp base/progress.cpp ${TONA_ROWS_SOURCE})
target_include_directories(tona_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# The reference must match ggml bit for bit: no FMA contraction
if(NOT MSVC)
    set_source_files_properties(gguf/quant.cpp gguf/quant_tile.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
# CPU experts must round bit-identically to the GPU (cpu/detmath.h): explicit fma only

if(APPLE)
    # Apple clang ships no OpenMP runtime; Homebrew's libomp provides it (docs/use/macos.md)
    include(macos_openmp.cmake)
endif()
find_package(OpenMP REQUIRED)
include(openmp_pragmas.cmake)  # tona_openmp_for_pragmas(): -fopenmp for HIP sources that have a pragma
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$" OR MSVC)
    # experts.cpp / experts_avx2.cpp use x86 SIMD intrinsics (GCC/Clang syntax); on arm64 and MSVC every entry point throws
    add_library(tona_cpu models/ref/ref_factory.cpp models/ref/ref_ops.cpp models/ref/ref_blocks.cpp models/ref/ref_helper.cpp models/qwen4exp/ref/ref_qwen4exp.cpp models/qwen35moe/ref/ref_qwen35moe.cpp models/nemotron_h/ref/ref_mamba2.cpp models/nemotron_h/ref/ref_nemotron_h.cpp cpu/dflash.cpp models/nemotron_h/ref/lilicorr.cpp cpu/experts/experts_unsupported.cpp)
else()
    add_library(tona_cpu models/ref/ref_factory.cpp models/ref/ref_ops.cpp models/ref/ref_blocks.cpp models/ref/ref_helper.cpp models/qwen4exp/ref/ref_qwen4exp.cpp models/qwen35moe/ref/ref_qwen35moe.cpp models/nemotron_h/ref/ref_mamba2.cpp models/nemotron_h/ref/ref_nemotron_h.cpp cpu/dflash.cpp models/nemotron_h/ref/lilicorr.cpp cpu/experts/experts_dispatch.cpp cpu/experts/experts.cpp cpu/experts/experts_avx2.cpp)
endif()
if(NOT MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    set_source_files_properties(cpu/experts/experts.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
    set_source_files_properties(cpu/experts/experts_avx2.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-march=x86-64-v3")
    if(TONA_PORTABLE_X86 OR NOT TONA_MARCH STREQUAL "znver5")
        # experts.cpp uses AVX-512 intrinsics (F, BW, DQ, VL, VNNI, VBMI) directly; compile only this TU with those
        # extensions so the binary runs on any x86-64-v3 CPU and dispatches here at runtime.
        set_property(SOURCE cpu/experts/experts.cpp APPEND PROPERTY COMPILE_OPTIONS
            -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mavx512vbmi -mtune=znver5)
    endif()
endif()
target_link_libraries(tona_cpu PUBLIC tona_model OpenMP::OpenMP_CXX)

if(WIN32)
    set(TONA_THREAD_LIB "")
    set(TONA_NET_LIB ws2_32)
else()
    set(TONA_THREAD_LIB pthread)
    set(TONA_NET_LIB "")
endif()

add_executable(tona-ple-io apps/tona_ple_io.cpp)
target_link_libraries(tona-ple-io PRIVATE tona_model OpenMP::OpenMP_CXX)
add_executable(tona-gguf apps/tona_gguf.cpp)
target_link_libraries(tona-gguf PRIVATE tona_model)
add_executable(tona-model apps/tona_model.cpp)
target_link_libraries(tona-model PRIVATE tona_model)
add_executable(tona-tokenize apps/tona_tokenize.cpp)
target_link_libraries(tona-tokenize PRIVATE tona_model)
add_executable(tona-ref apps/tona_ref.cpp)
target_link_libraries(tona-ref PRIVATE tona_cpu)
add_executable(tona-layer-skip apps/tona_layer_skip.cpp)
target_link_libraries(tona-layer-skip PRIVATE tona_cpu)

add_library(tona_spec core/spec/suffix.cpp)
target_include_directories(tona_spec PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
add_executable(tona-sfx-policy apps/tona_sfx_policy.cpp server/suffix.cpp)
target_link_libraries(tona-sfx-policy PRIVATE tona_model)
add_executable(tona-spec-sim apps/tona_spec_sim.cpp)
target_link_libraries(tona-spec-sim PRIVATE tona_spec tona_model)

enable_testing()
# Unit tests: no model, no GPU, no network. The label `unit` is what CI and `just coverage` run (ctest -L unit).
function(tona_unit_test name)
    cmake_parse_arguments(T "" "" "SOURCES;LIBS;ARGS" ${ARGN})
    add_executable(test_${name} ${T_SOURCES})
    target_include_directories(test_${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_${name} PRIVATE ${T_LIBS})
    add_test(NAME ${name} COMMAND test_${name} ${T_ARGS})
    set_tests_properties(${name} PROPERTIES LABELS unit)
endfunction()

add_executable(test_gguf gguf/tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE tona_model)
add_test(NAME gguf COMMAND test_gguf)
# Offer data shared with tona setup (installer/CMakeLists.txt includes the same file)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
include(${CMAKE_CURRENT_SOURCE_DIR}/offer/offer.cmake)
tona_unit_test(offer SOURCES offer/tests/test_offer.cpp LIBS tona_offer)
tona_unit_test(model_arch SOURCES models/tests/test_model_arch.cpp LIBS tona_model)
tona_unit_test(ref_ops SOURCES models/tests/test_ref_ops.cpp LIBS tona_cpu)
tona_unit_test(qwen35moe SOURCES models/qwen35moe/tests/test_qwen35moe.cpp LIBS tona_cpu)
tona_unit_test(nemotron_h SOURCES models/nemotron_h/tests/test_nemotron_h.cpp LIBS tona_cpu)
tona_unit_test(cpu_experts_avx2 SOURCES cpu/tests/test_cpu_experts_avx2.cpp LIBS tona_cpu)
tona_unit_test(lilicorr
               SOURCES models/nemotron_h/tests/test_lilicorr.cpp server/drafter_factory.cpp server/generator.cpp server/prefill.cpp
                       server/prefill_warm.cpp server/prompt_cache.cpp server/checkpoint_file.cpp server/draft.cpp
                       server/verify.cpp server/sampling.cpp server/suffix.cpp
               LIBS tona_cpu tona_chat_lib)
# When ROCm is active, TONA_SERVER_SOURCES (including server/verify.cpp with #pragma omp) are compiled as HIP
target_link_options(test_lilicorr PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(preempt
               SOURCES server/tests/test_preempt.cpp server/engine.cpp server/engine_report.cpp server/hold_controller.cpp
                       server/http_util.cpp server/job.cpp server/generator.cpp server/prefill.cpp
                       server/prefill_warm.cpp server/prompt_cache.cpp server/checkpoint_file.cpp server/draft.cpp
                       server/verify.cpp server/sampling.cpp server/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_preempt PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
add_executable(test_suffix core/spec/tests/test_suffix.cpp)
target_link_libraries(test_suffix PRIVATE tona_spec)
add_test(NAME suffix COMMAND test_suffix)
add_executable(test_suffix_index server/tests/test_suffix_index.cpp server/suffix.cpp)
target_include_directories(test_suffix_index PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME suffix_index COMMAND test_suffix_index)
add_executable(test_draft_calib core/spec/tests/test_draft_calib.cpp)
target_include_directories(test_draft_calib PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME draft_calib COMMAND test_draft_calib)

# Tests with the pinned model (tools/get_model.py coder-iq1_m), if present
set(TONA_MODEL ${CMAKE_CURRENT_SOURCE_DIR}/../work/models/coder-iq1_m/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
    CACHE FILEPATH "Part 1 of the model for tests")
add_library(tona_chat_lib server/chat.cpp server/chat_format.cpp server/chat_qwen3_render.cpp server/chat_qwen3_parser.cpp server/chat_nemotron_render.cpp server/api.cpp
    server/api_anthropic.cpp server/api_openai.cpp)
target_include_directories(tona_chat_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# Fuzz entry (scripts/fuzz.sh builds the fuzzer with clang): an object target only, so the gates see the file
add_library(tona_fuzz_api OBJECT EXCLUDE_FROM_ALL testing/fuzz/fuzz_api.cpp)
target_link_libraries(tona_fuzz_api PRIVATE tona_chat_lib)
add_library(tona_fuzz_gguf OBJECT EXCLUDE_FROM_ALL testing/fuzz/fuzz_gguf.cpp)
target_link_libraries(tona_fuzz_gguf PRIVATE tona_model)
add_executable(tona-chat apps/tona_chat.cpp)
target_link_libraries(tona-chat PRIVATE tona_chat_lib tona_model)
add_executable(test_chat server/tests/test_chat.cpp)
target_link_libraries(test_chat PRIVATE tona_chat_lib)
add_test(NAME chat COMMAND test_chat)
set_tests_properties(gguf suffix suffix_index draft_calib chat PROPERTIES LABELS unit)
tona_unit_test(mtp_scorer SOURCES core/tests/test_mtp_scorer.cpp core/spec/mtp_scorer.cpp LIBS tona_model OpenMP::OpenMP_CXX)
tona_unit_test(api_anthropic SOURCES server/tests/test_api_anthropic.cpp LIBS tona_chat_lib)
tona_unit_test(api_openai SOURCES server/tests/test_api_openai.cpp LIBS tona_chat_lib)
tona_unit_test(api_common SOURCES server/tests/test_api_common.cpp LIBS tona_chat_lib)
if(NOT MSVC)  # HIP megakernel wait_clock.h uses GCC/Clang __ATOMIC_* builtins
    tona_unit_test(wait_clock SOURCES backends/hip/tests/test_wait_clock.cpp)
    tona_unit_test(evict_counter SOURCES backends/hip/tests/test_evict_counter.cpp)
endif()
if(NOT APPLE AND NOT WIN32)  # KFD and CLOCK_BOOTTIME are Linux only
    tona_unit_test(kfd_smi SOURCES backends/hip/tests/test_kfd_smi.cpp backends/hip/platform/kfd_smi.cpp backends/hip/platform/trace_path.cpp)
    tona_unit_test(hip_probe SOURCES backends/hip/tests/test_hip_probe.cpp backends/hip/platform/device_probe.cpp backends/hip/platform/cu_mask.cpp)
endif()
tona_unit_test(runtime_env SOURCES base/tests/test_runtime_env.cpp)
tona_unit_test(gtt_budget SOURCES backends/hip/tests/test_gtt_budget.cpp)
tona_unit_test(kv_place SOURCES backends/hip/tests/test_kv_place.cpp)
tona_unit_test(kv_dynamic SOURCES core/tests/test_kv_dynamic.cpp)
tona_unit_test(kv_pool
               SOURCES server/tests/test_kv_pool.cpp server/engine.cpp server/engine_report.cpp server/hold_controller.cpp
                       server/http_util.cpp server/job.cpp server/generator.cpp server/prefill.cpp
                       server/prefill_warm.cpp server/prompt_cache.cpp server/checkpoint_file.cpp server/draft.cpp
                       server/verify.cpp server/sampling.cpp server/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_kv_pool PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(slot_patch SOURCES core/tests/test_slot_patch.cpp)
tona_unit_test(prefill_order SOURCES backends/hip/tests/test_prefill_order.cpp)
tona_unit_test(cu_mask SOURCES backends/hip/tests/test_cu_mask.cpp backends/hip/platform/cu_mask.cpp)
tona_unit_test(omp_guard SOURCES base/tests/test_omp_guard.cpp LIBS OpenMP::OpenMP_CXX)
tona_unit_test(pcie_link SOURCES backends/hip/tests/test_pcie_link.cpp backends/hip/platform/pcie_link.cpp)
tona_unit_test(cpu_cost SOURCES core/tests/test_cpu_cost.cpp)
if(NOT MSVC)  # backends/hip/kernels/prefill_check.h uses __builtin_inff
    tona_unit_test(pf_check SOURCES backends/hip/tests/test_pf_check.cpp)
endif()
tona_unit_test(class_lru SOURCES backends/hip/tests/test_class_lru.cpp)
tona_unit_test(route_rank SOURCES core/tests/test_route_rank.cpp)
tona_unit_test(expert_layout SOURCES core/tests/test_expert_layout.cpp)
tona_unit_test(expert_parts SOURCES backends/hip/tests/test_expert_parts.cpp LIBS tona_model)
tona_unit_test(mega_extra SOURCES backends/hip/tests/test_mega_extra.cpp backends/hip/runtime/mega_extra.cpp)
tona_unit_test(tokenizer SOURCES gguf/tests/test_tokenizer.cpp LIBS tona_model)
tona_unit_test(sampling SOURCES server/tests/test_sampling.cpp server/sampling.cpp)
tona_unit_test(nan_guard SOURCES base/tests/test_nan_guard.cpp server/sampling.cpp)
tona_unit_test(quant SOURCES gguf/tests/test_quant.cpp LIBS tona_model)
tona_unit_test(shared_host SOURCES core/tests/test_shared_host.cpp LIBS tona_model)
tona_unit_test(mtp_shared SOURCES core/tests/test_mtp_shared.cpp)
tona_unit_test(ple_prefetch SOURCES models/qwen4exp/tests/test_ple_prefetch.cpp)
tona_unit_test(expert_route SOURCES core/tests/test_expert_route.cpp ARGS default)
add_test(NAME expert_route_variants COMMAND test_expert_route variants)
set_tests_properties(expert_route_variants PROPERTIES LABELS unit)
tona_unit_test(expert_host SOURCES core/tests/test_expert_host.cpp)
tona_unit_test(expert_tiers SOURCES core/tests/test_expert_tiers.cpp)
tona_unit_test(vram_governor SOURCES core/tests/test_vram_governor.cpp)
tona_unit_test(quant_tile SOURCES gguf/tests/test_quant_tile.cpp LIBS tona_model)
tona_unit_test(http_util SOURCES server/tests/test_http_util.cpp server/http_util.cpp LIBS ${TONA_THREAD_LIB} ${TONA_NET_LIB})
tona_unit_test(request_guard SOURCES server/tests/test_request_guard.cpp server/request_guard.cpp)
tona_unit_test(env_budget SOURCES core/tests/test_env_budget.cpp ARGS limited)
add_test(NAME env_budget_unlimited COMMAND test_env_budget unlimited)
tona_unit_test(ram_governor SOURCES core/tests/test_ram_governor.cpp)
set_tests_properties(env_budget_unlimited PROPERTIES LABELS unit)
tona_unit_test(stall SOURCES base/tests/test_stall.cpp)
tona_unit_test(hold_policy SOURCES server/tests/test_hold_policy.cpp)
tona_unit_test(trace_path SOURCES backends/hip/tests/test_trace_path.cpp backends/hip/platform/trace_path.cpp)
tona_unit_test(prompt_list SOURCES backends/hip/tests/test_prompt_list.cpp backends/hip/tools/tona_prompt_list.cpp)
tona_unit_test(rope_yarn SOURCES models/tests/test_rope_yarn.cpp ARGS ${CMAKE_CURRENT_SOURCE_DIR}/testing/data/yarn_ref.txt)
tona_unit_test(route_policy SOURCES models/nemotron_h/tests/test_route_policy.cpp ARGS ${CMAKE_CURRENT_SOURCE_DIR}/testing/data/route_ref.txt)
tona_unit_test(progress SOURCES base/tests/test_progress.cpp base/progress.cpp LIBS ${TONA_THREAD_LIB})
tona_unit_test(uring SOURCES base/tests/test_uring.cpp ${TONA_ROWS_SOURCE} LIBS ${TONA_THREAD_LIB})
set_tests_properties(uring PROPERTIES SKIP_RETURN_CODE 77)
tona_unit_test(pyjson SOURCES server/tests/test_pyjson.cpp LIBS tona_chat_lib)
tona_unit_test(checkpoint_file SOURCES server/tests/test_checkpoint_file.cpp server/checkpoint_file.cpp)
tona_unit_test(run_split SOURCES server/tests/test_run_split.cpp)
tona_unit_test(drafter_options SOURCES server/tests/test_drafter_options.cpp LIBS tona_model)
tona_unit_test(job SOURCES server/tests/test_job.cpp server/job.cpp LIBS ${TONA_THREAD_LIB} ${TONA_NET_LIB})
# Environment read once per process: two scenarios as two processes
tona_unit_test(request_options SOURCES server/tests/test_request_options.cpp server/request_options.cpp LIBS tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB}
             ARGS defaults)
add_test(NAME request_options_temperature COMMAND test_request_options temperature)
set_tests_properties(request_options_temperature PROPERTIES LABELS unit)
add_executable(test_cpu_experts cpu/tests/test_cpu_experts.cpp)
target_link_libraries(test_cpu_experts PRIVATE tona_cpu)
if(EXISTS ${TONA_MODEL})
    add_test(NAME model_shapes COMMAND tona-model ${TONA_MODEL})
    add_test(NAME cpu_experts COMMAND test_cpu_experts)
    # jinja2 from the system Python (the toolchain Python does not have it)
    find_program(TONA_SYS_PYTHON python3 PATHS /usr/bin NO_DEFAULT_PATH)
    if(TONA_SYS_PYTHON)
        add_test(NAME chat_vs_jinja COMMAND ${TONA_SYS_PYTHON} -I ${CMAKE_CURRENT_SOURCE_DIR}/server/tests/chat_vs_jinja.py
                 $<TARGET_FILE:tona-chat> ${TONA_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/testing/data/chat_cases.json)
    endif()
    add_test(NAME chat_tokens COMMAND tona-chat --tokens ${CMAKE_CURRENT_SOURCE_DIR}/testing/data/chat_cases.json ${TONA_MODEL})
    set_tests_properties(cpu_experts PROPERTIES ENVIRONMENT TONA_MODEL=${TONA_MODEL})
else()
    # otherwise `just test` is green with few tests and the core paths go unchecked
    message(WARNING "Model missing (${TONA_MODEL}): model_shapes, cpu_experts, chat_vs_jinja, chat_tokens, tokenizer_llamacpp "
                    "and dequant_ggml_model are skipped")
endif()

# Tests with the Bolt file (nemotron_h_moe), if present: the module binds every tensor, the chat format equals the GGUF's
# template byte for byte, the pieces tokenize like the whole text
set(TONA_BOLT_MODEL ${CMAKE_CURRENT_SOURCE_DIR}/../work/models/nemotron-bolt-74b-a9b-24gb/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf
    CACHE FILEPATH "Nemotron 3.5 Bolt GGUF for tests")
if(EXISTS ${TONA_BOLT_MODEL})
    find_program(TONA_SYS_PYTHON python3 PATHS /usr/bin NO_DEFAULT_PATH)
    add_test(NAME model_shapes_bolt COMMAND tona-model ${TONA_BOLT_MODEL})
    if(TONA_SYS_PYTHON)
        add_test(NAME chat_vs_jinja_nemotron COMMAND ${TONA_SYS_PYTHON} -I ${CMAKE_CURRENT_SOURCE_DIR}/server/tests/chat_vs_jinja.py
                 $<TARGET_FILE:tona-chat> ${TONA_BOLT_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/testing/data/chat_cases_nemotron.json)
    endif()
    add_test(NAME chat_tokens_nemotron COMMAND tona-chat --model ${TONA_BOLT_MODEL} --tokens
             ${CMAKE_CURRENT_SOURCE_DIR}/testing/data/chat_cases_nemotron.json ${TONA_BOLT_MODEL})
endif()

# Ornith's file: its chat template against ours, byte for byte (the family comes from the model)
set(TONA_ORNITH_MODEL ${CMAKE_CURRENT_SOURCE_DIR}/../work/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf
    CACHE FILEPATH "Ornith model for tests")
if(EXISTS ${TONA_ORNITH_MODEL})
    find_program(TONA_SYS_PYTHON python3 PATHS /usr/bin NO_DEFAULT_PATH)
    if(TONA_SYS_PYTHON)
        add_test(NAME chat_vs_jinja_ornith COMMAND ${TONA_SYS_PYTHON} -I ${CMAKE_CURRENT_SOURCE_DIR}/server/tests/chat_vs_jinja.py
                 $<TARGET_FILE:tona-chat> ${TONA_ORNITH_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/testing/data/chat_cases.json)
    endif()
    add_test(NAME chat_tokens_ornith COMMAND tona-chat --model ${TONA_ORNITH_MODEL} --tokens
             ${CMAKE_CURRENT_SOURCE_DIR}/testing/data/chat_cases.json ${TONA_ORNITH_MODEL})
endif()

# Cross-check against ggml from the pinned llama.cpp build (scripts/build-llamacpp.sh), tests only
set(TONA_LLAMACPP_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../work/src/llama.cpp CACHE PATH "llama.cpp sources")
set(TONA_LLAMACPP_BUILD ${CMAKE_CURRENT_SOURCE_DIR}/../work/build/llama.cpp-vulkan CACHE PATH "llama.cpp build")
if(EXISTS ${TONA_LLAMACPP_BUILD}/bin/libggml-base.so)
    add_executable(test_dequant_ggml gguf/tests/test_dequant_ggml.cpp)
    target_include_directories(test_dequant_ggml PRIVATE ${TONA_LLAMACPP_SRC}/ggml/include)
    target_link_libraries(test_dequant_ggml PRIVATE tona_model ${TONA_LLAMACPP_BUILD}/bin/libggml-base.so)
    set_target_properties(test_dequant_ggml PROPERTIES BUILD_RPATH ${TONA_LLAMACPP_BUILD}/bin)
    add_test(NAME dequant_ggml COMMAND test_dequant_ggml)
    find_package(Python3 COMPONENTS Interpreter)
    if(EXISTS ${TONA_MODEL} AND Python3_FOUND AND EXISTS ${TONA_LLAMACPP_BUILD}/bin/llama-tokenize)
        add_test(NAME tokenizer_llamacpp COMMAND ${Python3_EXECUTABLE} -I
                 ${CMAKE_CURRENT_SOURCE_DIR}/gguf/tests/tokenizer_vs_llamacpp.py $<TARGET_FILE:tona-tokenize>
                 ${TONA_LLAMACPP_BUILD}/bin/llama-tokenize ${TONA_MODEL}
                 ${CMAKE_CURRENT_SOURCE_DIR}/../bench/corpus/python-stdlib-3.14.txt --fuzz 40)
        set_tests_properties(tokenizer_llamacpp PROPERTIES TIMEOUT 600)
    endif()
    if(EXISTS ${TONA_MODEL})
        add_test(NAME dequant_ggml_model COMMAND test_dequant_ggml)
        set_tests_properties(dequant_ggml_model PROPERTIES ENVIRONMENT TONA_MODEL=${TONA_MODEL})
    endif()
else()
    message(WARNING "llama.cpp build missing, test_dequant_ggml and tokenizer_llamacpp are skipped (scripts/build-llamacpp.sh vulkan)")
endif()

# Backend selection (core/registry.h): every program that creates a backend links this and registers its backends
add_library(tona_backend core/registry.cpp)
target_include_directories(tona_backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tona_backend PUBLIC tona_model)
tona_unit_test(backend_registry SOURCES core/tests/test_backend_registry.cpp LIBS tona_backend)
option(TONA_BACKEND_METAL "Metal backend for Apple silicon (tier 3, engine/backends/metal/AGENTS.md)" OFF)
if(APPLE AND TONA_BACKEND_METAL)
    add_subdirectory(backends/metal)
endif()
set(TONA_SERVER_SOURCES
    server/server_main.cpp server/drafter_factory.cpp server/routes_common.cpp server/routes_status.cpp
    server/routes_anthropic.cpp server/routes_openai.cpp server/http_util.cpp server/request_guard.cpp server/job.cpp
    server/request_options.cpp server/system_status.cpp server/engine.cpp server/hold_controller.cpp server/engine_report.cpp
    server/generator.cpp server/prefill.cpp server/prefill_warm.cpp server/prompt_cache.cpp server/checkpoint_file.cpp server/draft.cpp server/verify.cpp
    server/sampling.cpp)

# GPU part (HIP, gfx1200): only with the toolchain active (source toolchain/env.sh)
if(DEFINED ENV{ROCM_PATH} AND DEFINED ENV{TONA_HIPCXX})
    set(CMAKE_HIP_COMPILER $ENV{TONA_HIPCXX})
    set(CMAKE_HIP_ARCHITECTURES ${TONA_HIP_ARCHS})
    set(CMAKE_HIP_STANDARD 23)
    list(APPEND CMAKE_PREFIX_PATH $ENV{ROCM_PATH})
    enable_language(HIP)
    if(COMMAND tona_harden_hip_runtime)
        tona_harden_hip_runtime()
    endif()
    # Fedora's /usr/include/hip (7.1) must never be picked up
    set(TONA_HIP_ISYSTEM -isystem $ENV{ROCM_PATH}/include)
    add_library(tona_gpu backends/hip/kernels/matvec/matvec.hip backends/hip/kernels/ops.hip backends/hip/kernels/forward.hip backends/hip/kernels/forward_moe.hip backends/hip/models/qwen4exp/kernel.hip backends/hip/models/qwen4exp/kernel_512.hip backends/hip/models/qwen35moe/kernel.hip backends/hip/kernels/mega_weight_kernels.hip backends/hip/kernels/gemm/gemm_f16.hip backends/hip/kernels/gemm/gemm_q.hip backends/hip/kernels/gemm/gemm_fp8.hip backends/hip/kernels/gemm/gemm_dequant.hip backends/hip/models/nemotron_h/gemm_dequant_bolt.hip backends/hip/models/nemotron_h/gemm_q_bolt.hip backends/hip/models/qwen4exp/prefill_hc.hip backends/hip/kernels/prefill_res.hip backends/hip/models/qwen4exp/prefill_dn.hip backends/hip/models/qwen4exp/prefill_qsa.hip backends/hip/models/qwen4exp/prefill_topk.hip backends/hip/kernels/prefill_attn.hip backends/hip/kernels/prefill_fattn.hip backends/hip/kernels/prefill_moe.hip backends/hip/models/nemotron_h/prefill_route_sig.hip backends/hip/models/qwen4exp/prefill_ple.hip backends/hip/kernels/prefill_head.hip backends/hip/runtime/mega_dump.cpp backends/hip/runtime/mega_launch.cpp backends/hip/runtime/prefill_plan.cpp backends/hip/runtime/prefill_entry.cpp backends/hip/runtime/prefill_run.cpp backends/hip/runtime/prefill_dense.cpp backends/hip/models/qwen4exp/prefill_layer.cpp backends/hip/models/qwen4exp/prefill_residual.cpp backends/hip/models/qwen4exp/prefill_mtp.cpp backends/hip/models/qwen35moe/prefill_layer.cpp backends/hip/models/qwen35moe/prefill_mtp.cpp backends/hip/runtime/prefill_moe_run.cpp backends/hip/runtime/prefill_mtp.cpp
        backends/hip/runtime/mega_alloc.cpp backends/hip/runtime/alloc_trace.cpp backends/hip/platform/trace_path.cpp backends/hip/platform/kfd_smi.cpp backends/hip/runtime/kv_vmm.cpp backends/hip/runtime/mega_kv_dyn.cpp backends/hip/runtime/mega_seq.cpp backends/hip/runtime/mega_init.cpp backends/hip/platform/cu_mask.cpp backends/hip/platform/pcie_link.cpp backends/hip/platform/gtt.cpp backends/hip/runtime/mega_build_ops.cpp backends/hip/runtime/mega_build_bufs.cpp backends/hip/runtime/mega_build_slots.cpp backends/hip/runtime/mega_extra.cpp backends/hip/runtime/mega_elastic.cpp backends/hip/runtime/mega_vram.cpp backends/hip/models/qwen4exp/layer.cpp backends/hip/models/qwen4exp/moe.cpp core/spec/mtp_scorer.cpp backends/hip/models/qwen4exp/mtp.cpp backends/hip/models/qwen4exp/mtp_dyn.cpp backends/hip/models/qwen4exp/mega_mtp_dyn.cpp backends/hip/models/qwen4exp/draft.cpp backends/hip/runtime/mega_build.cpp backends/hip/models/qwen4exp/program.cpp backends/hip/models/qwen4exp/buffers.cpp backends/hip/models/qwen35moe/program.cpp backends/hip/models/qwen35moe/buffers.cpp backends/hip/models/qwen35moe/layers.cpp backends/hip/models/qwen35moe/moe.cpp backends/hip/models/qwen35moe/mtp.cpp backends/hip/models/qwen4exp/residual.cpp backends/hip/runtime/mega_upload.cpp backends/hip/runtime/mega_select.cpp backends/hip/runtime/mega_select_cpu.cpp backends/hip/runtime/mega_experts.cpp backends/hip/runtime/mega_prefetch.cpp backends/hip/runtime/mega_serve.cpp backends/hip/runtime/mega_tap.cpp backends/hip/runtime/evict_counter.cpp backends/hip/runtime/mega_abort.cpp backends/hip/models/qwen4exp/mega_mtp.cpp backends/hip/runtime/mega_state.cpp backends/hip/platform/guarded_copy.cpp backends/hip/platform/clock_hold.cpp backends/hip/register.cpp backends/hip/platform/device_probe.cpp)
    set_source_files_properties(backends/hip/runtime/mega_dump.cpp backends/hip/runtime/mega_launch.cpp backends/hip/runtime/prefill_plan.cpp backends/hip/runtime/prefill_entry.cpp backends/hip/runtime/prefill_run.cpp backends/hip/runtime/prefill_dense.cpp backends/hip/models/qwen4exp/prefill_layer.cpp backends/hip/models/qwen4exp/prefill_residual.cpp backends/hip/models/qwen4exp/prefill_mtp.cpp backends/hip/models/qwen35moe/prefill_layer.cpp backends/hip/models/qwen35moe/prefill_mtp.cpp backends/hip/runtime/prefill_moe_run.cpp backends/hip/runtime/prefill_mtp.cpp backends/hip/runtime/mega_alloc.cpp backends/hip/runtime/alloc_trace.cpp backends/hip/runtime/kv_vmm.cpp backends/hip/runtime/mega_kv_dyn.cpp backends/hip/runtime/mega_seq.cpp backends/hip/runtime/mega_init.cpp backends/hip/platform/cu_mask.cpp backends/hip/platform/pcie_link.cpp backends/hip/platform/gtt.cpp backends/hip/runtime/mega_build_ops.cpp backends/hip/runtime/mega_build_bufs.cpp backends/hip/runtime/mega_build_slots.cpp backends/hip/runtime/mega_extra.cpp backends/hip/runtime/mega_elastic.cpp backends/hip/runtime/mega_vram.cpp backends/hip/models/qwen4exp/layer.cpp backends/hip/models/qwen4exp/moe.cpp backends/hip/models/qwen4exp/mtp.cpp backends/hip/models/qwen4exp/mtp_dyn.cpp backends/hip/models/qwen4exp/mega_mtp_dyn.cpp backends/hip/models/qwen4exp/draft.cpp backends/hip/runtime/mega_build.cpp backends/hip/models/qwen4exp/program.cpp backends/hip/models/qwen4exp/buffers.cpp backends/hip/models/qwen35moe/program.cpp backends/hip/models/qwen35moe/buffers.cpp backends/hip/models/qwen35moe/layers.cpp backends/hip/models/qwen35moe/moe.cpp backends/hip/models/qwen35moe/mtp.cpp backends/hip/models/qwen4exp/residual.cpp backends/hip/runtime/mega_upload.cpp backends/hip/runtime/mega_select.cpp backends/hip/runtime/mega_select_cpu.cpp backends/hip/runtime/mega_experts.cpp backends/hip/runtime/mega_prefetch.cpp backends/hip/runtime/mega_serve.cpp backends/hip/runtime/mega_tap.cpp backends/hip/runtime/evict_counter.cpp backends/hip/runtime/mega_abort.cpp backends/hip/models/qwen4exp/mega_mtp.cpp backends/hip/runtime/mega_state.cpp backends/hip/platform/guarded_copy.cpp backends/hip/platform/clock_hold.cpp backends/hip/register.cpp backends/hip/platform/device_probe.cpp PROPERTIES LANGUAGE HIP)
    # Bolt (nemotron_h_moe): Mamba-2 prefill kernels and the layer state
    target_sources(tona_gpu PRIVATE backends/hip/models/nemotron_h/prefill_mamba.hip backends/hip/models/nemotron_h/prefill_mamba_ssd.hip backends/hip/models/nemotron_h/state.cpp)
    set_source_files_properties(backends/hip/models/nemotron_h/state.cpp PROPERTIES LANGUAGE HIP)
    # Bolt (nemotron_h_moe): latent MoE block and its prefill kernels
    target_sources(tona_gpu PRIVATE backends/hip/models/nemotron_h/prefill_moe_latent.hip backends/hip/models/nemotron_h/moe_prefill.cpp backends/hip/models/nemotron_h/moe.cpp)
    # Bolt (nemotron_h_moe): the architecture module (program, blocks, kernel unit, prefill sequence, DFlash/LiLiCorr)
    target_sources(tona_gpu PRIVATE backends/hip/models/nemotron_h/kernel.hip backends/hip/models/nemotron_h/draft_kernel.hip backends/hip/models/nemotron_h/prefill_kvstore.hip backends/hip/models/nemotron_h/program.cpp backends/hip/models/nemotron_h/blocks.cpp backends/hip/models/nemotron_h/buffers.cpp backends/hip/models/nemotron_h/draft.cpp backends/hip/models/nemotron_h/prefill_layer.cpp backends/hip/models/nemotron_h/lilicorr_gpu.cpp backends/hip/models/nemotron_h/lilicorr_gpu_kernels.hip)
    set_source_files_properties(backends/hip/models/nemotron_h/program.cpp backends/hip/models/nemotron_h/blocks.cpp backends/hip/models/nemotron_h/buffers.cpp backends/hip/models/nemotron_h/draft.cpp backends/hip/models/nemotron_h/prefill_layer.cpp backends/hip/models/nemotron_h/lilicorr_gpu.cpp PROPERTIES LANGUAGE HIP)
    set_source_files_properties(backends/hip/models/nemotron_h/moe_prefill.cpp backends/hip/models/nemotron_h/moe.cpp PROPERTIES LANGUAGE HIP)
    target_include_directories(tona_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(tona_gpu PUBLIC $<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>)
    # Line tables in GPU code: on a hang rocgdb shows the source line of every wave (scripts/gpu-watch.sh)
    target_compile_options(tona_gpu PUBLIC $<$<COMPILE_LANGUAGE:HIP>:-gline-tables-only>)
    target_link_libraries(tona_gpu PUBLIC tona_model tona_cpu OpenMP::OpenMP_CXX)
    # The probe compares the GPUs of the KFD topology with the targets this build has code for (backends/hip/platform/device_probe.h)
    string(REPLACE ";" "," TONA_HIP_TARGET_LIST "${TONA_HIP_ARCHS}")
    set_property(SOURCE backends/hip/platform/device_probe.cpp APPEND PROPERTY COMPILE_DEFINITIONS "TONA_HIP_TARGETS=\"${TONA_HIP_TARGET_LIST}\"")
    set_property(GLOBAL APPEND PROPERTY TONA_REGISTERED_BACKENDS tona::gpu)
    set_property(GLOBAL APPEND PROPERTY TONA_BACKEND_LIBS tona_gpu)
    tona_openmp_for_pragmas(tona_gpu)
    # The HIP link of the executables needs the OpenMP runtime of the toolchain: find_package(OpenMP) names the one of the
    # system compiler, and the host code of the HIP sources now calls __kmpc_*
    target_link_options(tona_gpu PUBLIC $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
    # Register cap of the matvec chain (amdgpu_waves_per_eu), measured in research/measurements/2026-10-23-megakernel
    set(TONA_CHAIN_WAVES 8 CACHE STRING "Waves per SIMD for k_chain_* and k_mega (measurements/2026-10-23-megakernel)")
    target_compile_definitions(tona_gpu PRIVATE CHAIN_WAVES=${TONA_CHAIN_WAVES})
    option(TONA_WAIT_DIAG "Diagnostics of the megakernel waits (TONA_MEGA_GAP_HIST, TONA_TEST_FREEZE_*); costs registers" OFF)
    if(TONA_WAIT_DIAG)
        target_compile_definitions(tona_gpu PRIVATE TONA_WAIT_DIAG)
    endif()
    set(TONA_GPU_GEN_SOURCES backends/hip/tools/tona_hip_gen.cpp backends/hip/tools/tona_hip_gen_teacher.cpp backends/hip/tools/tona_hip_gen_tail.cpp backends/hip/tools/tona_hip_gen_batch.cpp
        backends/hip/tools/tona_hip_gen_multi.cpp backends/hip/tools/tona_hip_gen_spec.cpp backends/hip/tools/tona_hip_gen_spec_report.cpp
        backends/hip/tools/tona_hip_gen_plain.cpp backends/hip/tools/tona_prompt_list.cpp)
    add_executable(tona-hip-gen ${TONA_GPU_GEN_SOURCES})
    set_source_files_properties(${TONA_GPU_GEN_SOURCES} PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-hip-gen PRIVATE tona_gpu tona_cpu)
    add_executable(tona-server ${TONA_SERVER_SOURCES} server/suffix.cpp)
    set_source_files_properties(${TONA_SERVER_SOURCES} PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-server PRIVATE tona_gpu tona_cpu tona_chat_lib tona_backend)
    tona_openmp_for_pragmas(tona-server)
    tona_openmp_for_pragmas(test_lilicorr)
    target_link_options(test_lilicorr PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
    tona_openmp_for_pragmas(test_preempt)
    target_link_options(test_preempt PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
    tona_openmp_for_pragmas(test_kv_pool)
    target_link_options(test_kv_pool PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
    target_link_libraries(tona-server PRIVATE tona_backends)
    # The same backend check as on macOS, here against the reference: its output is the golden file other backends
    # compare with where cpu/ref has no counterpart (the MTP head)
    add_executable(tona-check apps/tona_check.cpp apps/tona_check_mtp.cpp)
    set_source_files_properties(apps/tona_check.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-check PRIVATE tona_gpu tona_cpu tona_backend)
    target_link_libraries(tona-check PRIVATE tona_backends)
    # Greedy generation through the Backend interface, any backend the build links
    add_executable(tona-gen apps/tona_gen.cpp)
    target_link_libraries(tona-gen PRIVATE tona_cpu tona_backends)
    # The logits of a fixed token sequence, to compare with another engine's (tools/logits_compare.py)
    add_executable(tona-logits-dump apps/tona_logits_dump.cpp)
    set_source_files_properties(apps/tona_logits_dump.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-logits-dump PRIVATE tona_gpu tona_cpu tona_backend)
    target_link_libraries(tona-logits-dump PRIVATE tona_backends)
    # N2c of Bolt: every block of the GPU program against the oracle's trace (needs the model and the GPU)
    add_executable(tona-hip-layers backends/hip/tools/tona_hip_layers.cpp)
    set_source_files_properties(backends/hip/tools/tona_hip_layers.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-hip-layers PRIVATE tona_gpu tona_cpu tona_backend)
    target_link_libraries(tona-hip-layers PRIVATE tona_backends)
    # Speed of prefill and decode through the generic backend interface (any architecture), with the step profile
    add_executable(tona-hip-bench backends/hip/tools/tona_hip_bench.cpp)
    set_source_files_properties(backends/hip/tools/tona_hip_bench.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-hip-bench PRIVATE tona_gpu tona_cpu tona_backend)
    target_link_libraries(tona-hip-bench PRIVATE tona_backends)
    add_executable(tona-hip-chain backends/hip/tools/tona_hip_chain.hip)
    target_link_libraries(tona-hip-chain PRIVATE tona_gpu tona_model)
    add_executable(tona-hip-matvec backends/hip/tools/tona_hip_matvec.hip)
    target_link_libraries(tona-hip-matvec PRIVATE tona_gpu tona_model OpenMP::OpenMP_CXX)
    tona_openmp_for_pragmas(tona-hip-matvec)
    add_executable(tona-hip-expert-check backends/hip/tools/tona_expert_check.hip)
    target_link_libraries(tona-hip-expert-check PRIVATE tona_gpu tona_cpu tona_model)
    # CPU and GPU experts bit-identical; needs the GPU (small kernels, no megakernel)
    if(EXISTS ${TONA_MODEL})
        add_test(NAME expert_bitexact COMMAND tona-hip-expert-check ${TONA_MODEL})
    endif()
    # k_topk against a CPU reference of the selection rule (cells and ncells byte for byte); needs the GPU, no model
    add_executable(test_gpu_topk backends/hip/tests/test_gpu_topk.hip)
    target_include_directories(test_gpu_topk PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_gpu_topk PRIVATE tona_gpu)
    add_test(NAME gpu_topk COMMAND test_gpu_topk)
    set_tests_properties(gpu_topk PROPERTIES LABELS gpu)
    # k_route with NaN, +inf and mixed rows: experts in range, counts add up, NaN rows counted; needs the GPU
    add_executable(test_gpu_route backends/hip/tests/test_gpu_route.hip)
    target_include_directories(test_gpu_route PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_gpu_route PRIVATE tona_gpu)
    add_test(NAME gpu_route COMMAND test_gpu_route)
    set_tests_properties(gpu_route PROPERTIES LABELS gpu)
    # The sigmoid routing policy on the GPU (step and prefill kernel) against the CPU side and the float64 reference
    add_library(tona_gpu_probe_route STATIC backends/hip/probe/route_sig_step.hip)
    target_include_directories(tona_gpu_probe_route PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(tona_gpu_probe_route PUBLIC $<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>)
    target_compile_definitions(tona_gpu_probe_route PRIVATE CHAIN_WAVES=${TONA_CHAIN_WAVES})
    target_link_libraries(tona_gpu_probe_route PUBLIC tona_gpu)
    add_executable(test_gpu_route_sig backends/hip/tests/test_gpu_route_sig.hip)
    target_include_directories(test_gpu_route_sig PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_route_sig PRIVATE tona_gpu_probe_route)
    add_test(NAME gpu_route_sig COMMAND test_gpu_route_sig ${CMAKE_CURRENT_SOURCE_DIR}/testing/data/route_ref.txt)
    set_tests_properties(gpu_route_sig PROPERTIES LABELS gpu)
    # op_mtp_pick and op_route of the megakernel with NaN and inf logits; needs the GPU, no model
    add_executable(test_gpu_mtp_nan backends/hip/tests/test_gpu_mtp_nan.hip)
    target_include_directories(test_gpu_mtp_nan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_gpu_mtp_nan PRIVATE tona_gpu)
    add_test(NAME gpu_mtp_nan COMMAND test_gpu_mtp_nan)
    set_tests_properties(gpu_mtp_nan PROPERTIES LABELS gpu)
    # steps of the dynamic MTP head rows (projection, scores and selection, gather) against a CPU reference
    add_executable(test_gpu_mtp_dyn backends/hip/tests/test_gpu_mtp_dyn.hip)
    target_include_directories(test_gpu_mtp_dyn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_gpu_mtp_dyn PRIVATE tona_gpu)
    add_test(NAME gpu_mtp_dyn COMMAND test_gpu_mtp_dyn)
    set_tests_properties(gpu_mtp_dyn PROPERTIES LABELS gpu)
    # op_idx_score of the megakernel against the loop it replaced (scores bit for bit); needs the GPU, no model
    add_executable(test_gpu_idx_score backends/hip/tests/test_gpu_idx_score.hip)
    target_include_directories(test_gpu_idx_score PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_gpu_idx_score PRIVATE tona_gpu)
    add_test(NAME gpu_idx_score COMMAND test_gpu_idx_score)
    set_tests_properties(gpu_idx_score PROPERTIES LABELS gpu)
    # k_attn_wmma against its frozen predecessor, byte for byte (backends/hip/tests/attn_wmma_ref.h); needs the GPU, no model
    add_executable(test_gpu_attn_wmma backends/hip/tests/test_gpu_attn_wmma.hip)
    target_include_directories(test_gpu_attn_wmma PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_attn_wmma PRIVATE tona_gpu)
    add_test(NAME gpu_attn_wmma COMMAND test_gpu_attn_wmma)
    set_tests_properties(gpu_attn_wmma PROPERTIES LABELS gpu)

    # The real k_mega with test-only profiles (backends/hip/probe/), as KernelSets; only tests link this
    add_library(tona_gpu_probes STATIC backends/hip/probe/fattn_kernels.hip backends/hip/probe/resnorm_kernels.hip backends/hip/probe/quant_matvec_kernels.hip backends/hip/probe/mamba_kernels.hip backends/hip/probe/latent_moe_kernels.hip)
    target_include_directories(tona_gpu_probes PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(tona_gpu_probes PUBLIC $<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>)
    target_compile_definitions(tona_gpu_probes PRIVATE CHAIN_WAVES=${TONA_CHAIN_WAVES})
    target_link_libraries(tona_gpu_probes PUBLIC tona_gpu)
    # Full-context attention (mega_op_fattn.h, prefill_fattn.hip) against the oracle's primitives, inside the real k_mega
    # with a test-only profile; needs the GPU, no model
    add_executable(test_gpu_fattn backends/hip/tests/test_gpu_fattn.hip)
    target_include_directories(test_gpu_fattn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_fattn PRIVATE tona_gpu_probes tona_cpu)
    add_test(NAME gpu_fattn COMMAND test_gpu_fattn)
    set_tests_properties(gpu_fattn PROPERTIES LABELS gpu)
    # The plain residual step (mega_op_resnorm.h, prefill_res.hip) against float64; needs the GPU, no model
    add_executable(test_gpu_resnorm backends/hip/tests/test_gpu_resnorm.hip)
    target_include_directories(test_gpu_resnorm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_resnorm PRIVATE tona_gpu_probes)
    add_test(NAME gpu_resnorm COMMAND test_gpu_resnorm)
    set_tests_properties(gpu_resnorm PROPERTIES LABELS gpu)
    # NVFP4 and IQ2_XXS (matvec in k_mega, wide pass, dequant_f16, gemm_q) against the CPU dequantization; needs the GPU;
    # with TONA_MODEL also the Bolt file's own tensors
    add_executable(test_gpu_bolt_quant backends/hip/tests/test_gpu_bolt_quant.hip)
    target_include_directories(test_gpu_bolt_quant PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_bolt_quant PRIVATE tona_gpu_probes tona_cpu tona_model)
    add_test(NAME gpu_bolt_quant COMMAND test_gpu_bolt_quant)
    set_tests_properties(gpu_bolt_quant PROPERTIES LABELS gpu)
    # The Mamba-2 steps (mega_op_mamba.h, prefill_mamba.hip) against the oracle's state-space step, the replay commit
    add_executable(test_gpu_mamba backends/hip/tests/test_gpu_mamba.hip)
    target_include_directories(test_gpu_mamba PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_mamba PRIVATE tona_gpu_probes tona_cpu)
    add_test(NAME gpu_mamba COMMAND test_gpu_mamba)
    set_tests_properties(gpu_mamba PROPERTIES LABELS gpu)
    # The latent MoE steps (mega_op_moe_latent.h, prefill_moe_latent.hip) against the oracle's formulas; needs the GPU
    add_executable(test_gpu_moe_latent backends/hip/tests/test_gpu_moe_latent.hip)
    target_include_directories(test_gpu_moe_latent PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_moe_latent PRIVATE tona_gpu_probes tona_cpu)
    add_test(NAME gpu_moe_latent COMMAND test_gpu_moe_latent)
    set_tests_properties(gpu_moe_latent PROPERTIES LABELS gpu)
    # Standalone GPU LiLiCorr scorer kernels against CPU ref::LiLiCorr (F32 + NVFP4 weights, NaN logits); needs the GPU
    add_executable(test_gpu_lilicorr backends/hip/tests/test_gpu_lilicorr.hip)
    target_include_directories(test_gpu_lilicorr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_lilicorr PRIVATE tona_gpu tona_cpu)
    add_test(NAME gpu_lilicorr COMMAND test_gpu_lilicorr)
    set_tests_properties(gpu_lilicorr PROPERTIES LABELS gpu)
    add_executable(tona-hip-gemm-check backends/hip/tools/tona_gemm_check.hip)
    target_link_libraries(tona-hip-gemm-check PRIVATE tona_gpu tona_model)
    add_executable(tona-hip-gemm-q-bench backends/hip/tools/tona_gemm_q_bench.hip)
    target_link_libraries(tona-hip-gemm-q-bench PRIVATE tona_gpu tona_model)
    add_executable(tona-hip-wide-probe backends/hip/tools/tona_wide_probe.hip)
    target_link_libraries(tona-hip-wide-probe PRIVATE tona_gpu tona_model)
    # Reproducible builds: clang derives the HIP compilation-unit id from the output path, so two build directories
    # give different binaries. A fixed id per source file (hash of its path in the tree) makes them bit-identical.
    get_property(TONA_TARGETS DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(t IN LISTS TONA_TARGETS)
        get_target_property(srcs ${t} SOURCES)
        foreach(src IN LISTS srcs)
            get_source_file_property(lang ${src} LANGUAGE)
            get_source_file_property(done ${src} TONA_CUID)
            if((lang STREQUAL "HIP" OR src MATCHES "\\.hip$") AND NOT done)
                string(MD5 cuid "${src}")
                string(SUBSTRING ${cuid} 0 16 cuid)
                set_property(SOURCE ${src} APPEND PROPERTY COMPILE_OPTIONS -cuid=${cuid})
                set_property(SOURCE ${src} PROPERTY TONA_CUID ${cuid})
            endif()
        endforeach()
    endforeach()
else()
    message(STATUS "ROCM_PATH/TONA_HIPCXX missing: GPU part skipped (source toolchain/env.sh)")
endif()

# macOS: the same server as plain C++; its backends link in below (docs/use/macos.md)
if(APPLE)
    add_executable(tona-server ${TONA_SERVER_SOURCES} server/suffix.cpp)
    target_link_libraries(tona-server PRIVATE tona_cpu tona_chat_lib tona_backend)
    if(TONA_BACKEND_METAL)
        target_link_libraries(tona-server PRIVATE tona_backends)
        # Any backend against the CPU reference, step by step (docs/backends/README.md#checks)
        add_executable(tona-check apps/tona_check.cpp apps/tona_check_mtp.cpp)
        target_link_libraries(tona-check PRIVATE tona_cpu tona_backends)
        # Speed through the Backend interface alone (research/measurements/2026-11-11-mac-synth.md)
        add_executable(tona-bench apps/tona_bench.cpp)
        target_link_libraries(tona-bench PRIVATE tona_cpu tona_backends)
        add_executable(tona-gen apps/tona_gen.cpp)
        target_link_libraries(tona-gen PRIVATE tona_cpu tona_backends)
        # Quality of a lossy pass variant, teacher-forced against passes of 1 token (docs/backends/README.md#checks)
        add_executable(tona-width-nll apps/tona_width_nll.cpp)
        target_link_libraries(tona-width-nll PRIVATE tona_cpu tona_backends)
    endif()
endif()


# Windows: the server and backend tools as plain C++; backends (CUDA) link in once added
if(WIN32)
    add_executable(tona-server ${TONA_SERVER_SOURCES} server/suffix.cpp)
    target_link_libraries(tona-server PRIVATE tona_cpu tona_chat_lib tona_backends ws2_32)
    add_executable(tona-check apps/tona_check.cpp apps/tona_check_mtp.cpp)
    target_link_libraries(tona-check PRIVATE tona_cpu tona_backends)
    add_executable(tona-bench apps/tona_bench.cpp)
    target_link_libraries(tona-bench PRIVATE tona_cpu tona_backends)
    add_executable(tona-gen apps/tona_gen.cpp)
    target_link_libraries(tona-gen PRIVATE tona_cpu tona_backends)
endif()

# register_builtin() of the programs that create a backend (backends/builtin.h): one call per backend this build links,
# in no order of their own; "auto" ranks the usable ones by tier, then by backends/auto_order.txt
get_property(TONA_REGISTERED_BACKENDS GLOBAL PROPERTY TONA_REGISTERED_BACKENDS)
get_property(TONA_BACKEND_LIBS GLOBAL PROPERTY TONA_BACKEND_LIBS)
set(TONA_REGISTER_DECLS "")
set(TONA_REGISTER_CALLS "")
foreach(ns IN LISTS TONA_REGISTERED_BACKENDS)
    string(APPEND TONA_REGISTER_DECLS "namespace ${ns} {\nvoid register_backend();\n}\n")
    string(APPEND TONA_REGISTER_CALLS "    ${ns}::register_backend();\n")
endforeach()
file(STRINGS backends/auto_order.txt TONA_AUTO_ORDER_NAMES REGEX "^[^#]")
list(TRANSFORM TONA_AUTO_ORDER_NAMES REPLACE "^(.+)$" "\"\\1\"")
list(JOIN TONA_AUTO_ORDER_NAMES ", " TONA_AUTO_ORDER)
configure_file(backends/register_all.cpp.in ${CMAKE_CURRENT_BINARY_DIR}/register_all.cpp @ONLY)
add_library(tona_backends STATIC ${CMAKE_CURRENT_BINARY_DIR}/register_all.cpp)
target_link_libraries(tona_backends PUBLIC tona_backend ${TONA_BACKEND_LIBS})

# The commit a build was made from, next to the binary (scripts/ab_plan.py reads tona-server.commit)
if(TARGET tona-server)
    add_custom_command(TARGET tona-server POST_BUILD
        COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=$<TARGET_FILE:tona-server>.commit
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/commit_stamp.cmake
        VERBATIM)
endif()

# Updater (docs/use/update.md): signature check, download, install. Needs OpenSSL for HTTPS and Ed25519; only `tona` and
# the update tests link it, so no other program of the reference build gains the dependency. The httplib macro is
# PUBLIC on purpose: every translation unit of one program must see httplib.h with the same macros.
find_package(OpenSSL REQUIRED)

include(update/sources.cmake)  # the source list is shared with the installer project (installer/CMakeLists.txt)
add_library(tona_update ${TONA_UPDATE_SOURCES})
target_include_directories(tona_update PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(tona_update PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
target_link_libraries(tona_update PUBLIC OpenSSL::SSL OpenSSL::Crypto ${TONA_THREAD_LIB} ${TONA_NET_LIB})
if(APPLE)
    # httplib takes the trusted roots from the macOS keychain (as from the system CA store on Linux)
    target_link_libraries(tona_update PUBLIC "-framework CoreFoundation" "-framework Security")
endif()
set(TONA_UPDATE_DATA ${CMAKE_CURRENT_SOURCE_DIR}/update/tests/data)
tona_unit_test(update_minisig SOURCES update/tests/test_update_minisig.cpp LIBS tona_update ARGS ${TONA_UPDATE_DATA})
tona_unit_test(update_manifest SOURCES update/tests/test_update_manifest.cpp LIBS tona_update ARGS ${TONA_UPDATE_DATA})
tona_unit_test(update_fetch SOURCES update/tests/test_update_fetch.cpp LIBS tona_update)
tona_unit_test(update_install SOURCES update/tests/test_update_install.cpp LIBS tona_update)
tona_unit_test(update_switch SOURCES update/tests/test_update_switch.cpp LIBS tona_update)
tona_unit_test(update_updater SOURCES update/tests/test_update_updater.cpp LIBS tona_update)
add_executable(fake_tona_server client/tests/fake_tona_server.cpp)
target_include_directories(fake_tona_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(fake_tona_server PRIVATE ${TONA_THREAD_LIB} ${TONA_NET_LIB})
tona_unit_test(update_script_service SOURCES update/tests/test_update_script_service.cpp LIBS tona_update
               ARGS $<TARGET_FILE:fake_tona_server>)
add_dependencies(test_update_script_service fake_tona_server)

# The program `tona`: control centre (ANSI, no UI library), the guided setup (FTXUI), commands without a screen, coding
# agents, background server. It reads and writes the settings with the installer's core (installer/core.cmake), so one
# parser, one catalog and one model download serve the installer and the client.
set(TONA_INSTALLER_CORE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../installer)
include(${TONA_INSTALLER_CORE_DIR}/core.cmake)
include(${TONA_INSTALLER_CORE_DIR}/setup.cmake)  # `tona setup` and FTXUI
set(TONA_CLIENT_SOURCES client/views/text.cpp client/views/format.cpp client/views/server_view.cpp client/views/languages.cpp client/offer.cpp
    client/env.cpp client/control.cpp client/commands/doctor.cpp client/settings.cpp client/views/ui.cpp client/views/keys.cpp
    client/views/keys_pages.cpp client/views/view.cpp client/views/view_util.cpp client/views/view_start.cpp client/views/view_states.cpp
    client/views/view_models.cpp client/views/view_agents.cpp client/views/view_settings.cpp client/views/view_modal.cpp client/views/screen.cpp
    client/history.cpp client/commands/commands.cpp client/commands/commands_more.cpp client/feed.cpp client/app.cpp
    client/app_actions.cpp client/views/term.cpp client/poller.cpp client/agents/agent.cpp client/agents/agent_claude.cpp
    client/agents/agent_opencode.cpp client/agents/agent_junie.cpp client/agents/agent_pi.cpp client/agents/agent_server.cpp
    client/agents/agent_launch.cpp client/commands/service_cmd.cpp client/foreground.cpp client/commands/update_cmd.cpp client/commands/manage_cmd.cpp)
add_library(tona_client STATIC ${TONA_CLIENT_SOURCES})
target_include_directories(tona_client PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tona_client PUBLIC tona_install_core tona_update ${TONA_THREAD_LIB} ${TONA_NET_LIB})
add_executable(tona apps/tona.cpp)
target_link_libraries(tona PRIVATE tona_client tona_setup)
tona_unit_test(client_update SOURCES client/tests/test_client_update.cpp LIBS tona_client)
tona_unit_test(agent_commands SOURCES client/tests/test_agent_commands.cpp LIBS tona_client)
tona_unit_test(agent_launch SOURCES client/tests/test_agent_launch.cpp LIBS tona_client)
tona_unit_test(service_cmd SOURCES client/tests/test_service_cmd.cpp LIBS tona_client)
tona_unit_test(update_cmd SOURCES client/tests/test_update_cmd.cpp LIBS tona_client)
tona_unit_test(tona_main SOURCES client/tests/test_tona_main.cpp LIBS tona_client ARGS $<TARGET_FILE:tona>)
add_dependencies(test_tona_main tona)
tona_unit_test(client_text SOURCES client/tests/test_client_text.cpp LIBS tona_client)
tona_unit_test(client_state SOURCES client/tests/test_client_state.cpp LIBS tona_client
               ARGS ${CMAKE_CURRENT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_views SOURCES client/tests/test_client_views.cpp LIBS tona_client
               ARGS ${CMAKE_CURRENT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_commands SOURCES client/tests/test_client_commands.cpp LIBS tona_client
               ARGS ${CMAKE_CURRENT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_center SOURCES client/tests/test_client_center.cpp LIBS tona_client)
tona_unit_test(client_stub SOURCES client/tests/test_client_stub.cpp LIBS tona_client
               ARGS ${CMAKE_CURRENT_SOURCE_DIR}/client/tests/data)
# Fuzz entry (scripts/fuzz.sh builds the fuzzer with clang): an object target only, so the gates see the file
add_library(tona_fuzz_minisig OBJECT EXCLUDE_FROM_ALL testing/fuzz/fuzz_minisig.cpp)
target_link_libraries(tona_fuzz_minisig PRIVATE tona_update)
