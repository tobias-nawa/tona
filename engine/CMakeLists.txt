# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Tona engine. One CMake file per module (<module>/module.cmake), included below in dependency order. Build:
#   cmake -S engine -B work/build/engine -G Ninja && cmake --build work/build/engine && ctest --test-dir work/build/engine
# The GPU part needs the toolchain: `source toolchain/env.sh` first.
cmake_minimum_required(VERSION 3.28)
project(tona LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
# GCC objects are also linked by GPU linkers (lld), which expect PIE
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
# Portable x86-64-v3 host binaries by default with runtime AVX-512 dispatch for CPU experts (cpu/experts/experts_dispatch.cpp).
# Pass -DTONA_PORTABLE_X86=OFF -DTONA_MARCH=native (or znver5) for local tuning on a specific CPU.
# Apple silicon (docs/use/macos.md): clang takes the CPU through -mcpu.
if(MSVC)
    add_compile_options(/W4 /utf-8 /bigobj $<$<COMPILE_LANGUAGE:CXX>:/EHsc> $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
                        /D_CRT_SECURE_NO_WARNINGS /D_WIN32_WINNT=0x0A00)
    # Definitions, not options: a directory that clears COMPILE_OPTIONS (backends/cuda, for nvcc) keeps them, so no
    # windows.h min/max macro reaches std::min or std::max in any target, whatever the include order
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
    if(APPLE)
        set(TONA_MCPU apple-m1 CACHE STRING "CPU target of the host code on arm64 (-mcpu)")
    else()
        set(TONA_MCPU native CACHE STRING "CPU target of the host code on arm64 (-mcpu)")
    endif()
    add_compile_options(-mcpu=${TONA_MCPU} -Wall -Wextra -Werror)
else()
    set(TONA_MARCH native CACHE STRING "CPU target of the host code (-march) when TONA_PORTABLE_X86=OFF")
    option(TONA_PORTABLE_X86 "Portable x86-64-v3 host binaries with runtime AVX-512 dispatch for CPU experts" ON)
    if(TONA_PORTABLE_X86)
        add_compile_options(-march=x86-64-v3 -mtune=generic -Wall -Wextra -Werror)
    else()
        add_compile_options(-march=${TONA_MARCH} -Wall -Wextra -Werror)
    endif()
endif()
# Catch unreachable returns on Clang/AppleClang without false positives on template/constexpr branches
add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang,AppleClang>>:-Wunreachable-code-return>)
# macOS and Windows have no io_uring: the same DirectRows interface over pread / ReadFile
if(WIN32 AND NOT MSVC)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
endif()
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
set(TONA_VERSION "" CACHE STRING "Compile-time release version fallback for tona --version and tona-server --version")
if(TONA_VERSION)
    add_compile_definitions(TONA_BUILD_VERSION="${TONA_VERSION}")
endif()
# End-to-end test build (tools/e2e_cpu.py): trusts one more release key, a throw-away key of the test run, may read the
# model catalog from another file and the model download address from TONA_E2E_MODEL_BASE. Never in a release.
set(TONA_E2E_PUBLIC_KEY "" CACHE STRING "Minisign public key (base64) of the end-to-end test; refused with TONA_RELEASE")
set(TONA_E2E_MODELS "" CACHE FILEPATH "Model catalog (models.toml format) for the end-to-end test; refused with TONA_RELEASE")
if((TONA_E2E_PUBLIC_KEY OR TONA_E2E_MODELS) AND TONA_RELEASE)
    message(FATAL_ERROR "TONA_E2E_PUBLIC_KEY and TONA_E2E_MODELS are for the end-to-end test builds, never for TONA_RELEASE")
endif()
if(TONA_RELEASE)
    add_compile_definitions(TONA_RELEASE_BUILD=1)  # engine/update/keys.cpp stops the compilation if the test key is in it
endif()
if(TONA_RELEASE)
    get_filename_component(TONA_SOURCE_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. ABSOLUTE)
    if(MSVC)
        # Reproducible PE/PDB builds: strip absolute source roots and build timestamps
        add_compile_options(/experimental:deterministic /pathmap:${TONA_SOURCE_ROOT}=.)
        # Static C runtime: the release ships no MSVC runtime DLL (docs/maintain/release.md); CUDA's host compile follows
        set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
        add_link_options(/Brepro /PDBALTPATH:%_PDB%)
    else()
        # When prefixes overlap, the last matching map wins (GCC and Clang): the build directory therefore comes after
        # the source tree it may lie in
        # -Wdate-time (with -Werror): __DATE__ and __TIME__ would make the programs differ from build to build
        add_compile_options(-ffile-prefix-map=${TONA_SOURCE_ROOT}=. -ffile-prefix-map=${CMAKE_BINARY_DIR}=build -Wdate-time)
        if(WIN32)
            # Static C/C++ runtime (equivalent to MSVC /MT): no VCRUNTIME140.dll or MSVCP140.dll in release binaries
            set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
            add_link_options(-Wl,/Brepro)
        endif()
        if(NOT APPLE)
            if(NOT WIN32)
                # The toolchain directory shows up through the header paths in the debug info and differs between machines; the
                # ROCm path lies inside the venv and comes after it
                if(DEFINED ENV{VIRTUAL_ENV})
                    add_compile_options(-ffile-prefix-map=$ENV{VIRTUAL_ENV}=/toolchain)
                endif()
                if(DEFINED ENV{ROCM_PATH})
                    add_compile_options(-ffile-prefix-map=$ENV{ROCM_PATH}=/rocm)
                endif()
                if(OPENSSL_ROOT_DIR)
                    add_compile_options(-ffile-prefix-map=${OPENSSL_ROOT_DIR}=/openssl)
                elseif(DEFINED ENV{OPENSSL_ROOT_DIR})
                    add_compile_options(-ffile-prefix-map=$ENV{OPENSSL_ROOT_DIR}=/openssl)
                endif()
                # Content-derived build id instead of a random one (ELF linkers only; Apple ld64 rejects --build-id)
                add_link_options(-Wl,--build-id=sha1)
                set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
                set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
            endif()
        endif()
    endif()
endif()

# Hardening of the host code (engine/cmake/hardening.cmake); the release build always has it. Not part of the
# development build: the reference build keeps every compiler and linker command as it was.
option(TONA_HARDEN "Harden the host code: FORTIFY_SOURCE=3, stack protector, CET, PIE, full RELRO" OFF)
if(TONA_RELEASE OR TONA_HARDEN)
    include(cmake/hardening.cmake)
endif()

# Test builds (never the reference build): sanitizers, and line coverage at -Og (gcov tracks lines accurately at -Og
# while running 4-10x faster than -O0)
option(TONA_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(TONA_COVERAGE "Build with gcov instrumentation at -Og" OFF)
if(TONA_SANITIZE)
    # GCC leaves float-cast-overflow out of `undefined` (GCC manual, Instrumentation Options)
    add_compile_options(-fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=undefined,float-cast-overflow -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined,float-cast-overflow)
endif()
if(TONA_COVERAGE)
    # atomic counter updates: threads in the tests otherwise corrupt gcov counters (negative hits stop gcovr, GCC bug 68080)
    add_compile_definitions(TONA_COVERAGE=1)
    add_compile_options(-Og --coverage -fprofile-update=atomic)
    add_link_options(--coverage)
endif()

if(WIN32)
    set(TONA_THREAD_LIB "")
    set(TONA_NET_LIB ws2_32)
else()
    set(TONA_THREAD_LIB pthread)
    set(TONA_NET_LIB "")
endif()

# Embed the UTF-8 activeCodePage manifest in Windows executables for both MSVC and Clang/HIP builds (WIN32 without MSVC).
function(tona_embed_win32_manifest target)
    if(MSVC)
        target_sources(${target} PRIVATE ${PROJECT_SOURCE_DIR}/base/utf8.manifest)
    elseif(WIN32)
        target_link_options(${target} PRIVATE
            "-Wl,/MANIFEST:EMBED"
            "-Wl,/MANIFESTINPUT:${PROJECT_SOURCE_DIR}/base/utf8.manifest")
    endif()
endfunction()

enable_testing()
include(cmake/unit_test.cmake)

# Tests with the pinned model (tools/get_model.py coder-iq1_m), if present
set(TONA_MODEL ${CMAKE_CURRENT_SOURCE_DIR}/../work/models/coder-iq1_m/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
    CACHE FILEPATH "Part 1 of the model for tests")

# One file per module, in dependency order
include(models/module.cmake)
include(cpu/module.cmake)
include(cpu/ops/module.cmake)
include(models/qwen3_embed/module.cmake)
include(models/audio/module.cmake)
include(models/mineru/module.cmake)
include(offer/module.cmake)
include(gguf/module.cmake)
include(watermark/module.cmake)
include(base/module.cmake)
include(core/module.cmake)
include(media/image/module.cmake)
include(media/audio/module.cmake)
include(context/module.cmake)
include(server/module.cmake)
include(testing/module.cmake)
include(backends/module.cmake)
include(apps/module.cmake)
include(update/module.cmake)
include(client/module.cmake)
if(TONA_E2E_PUBLIC_KEY)
    # Scope to the four translation units that inspect TONA_E2E_PUBLIC_KEY so end-to-end runs do not miss ccache on 300+ files.
    set_source_files_properties(
        ${PROJECT_SOURCE_DIR}/update/install.cpp
        ${PROJECT_SOURCE_DIR}/update/keys.cpp
        ${PROJECT_SOURCE_DIR}/update/tests/test_update_minisig.cpp
        ${PROJECT_SOURCE_DIR}/../installer/core/release/model_fetch.cpp
        PROPERTIES COMPILE_DEFINITIONS "TONA_E2E_PUBLIC_KEY=\"${TONA_E2E_PUBLIC_KEY}\"")
endif()

# Standard POSIX/GNU installation variables (CMAKE_INSTALL_PREFIX, CMAKE_INSTALL_BINDIR, DESTDIR)
include(GNUInstallDirs)
set(TONA_INSTALL_TARGETS)
foreach(t IN ITEMS tona tona-server)
    if(TARGET ${t})
        list(APPEND TONA_INSTALL_TARGETS ${t})
    endif()
endforeach()
if(TONA_INSTALL_TARGETS)
    install(TARGETS ${TONA_INSTALL_TARGETS} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# No test without a GPU reaches the developer's own home (#1339)
add_test(NAME test_home_sandbox COMMAND ${CMAKE_COMMAND} -DEXPECT=${CMAKE_BINARY_DIR}/test-home -P
                                        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/test_home_check.cmake)
set_tests_properties(test_home_sandbox PROPERTIES LABELS unit)
include(cmake/test_home.cmake)
tona_sandbox_tests(${CMAKE_CURRENT_SOURCE_DIR})
