# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Program mains (apps/): tools without a backend, the programs that create one through the registry (tona-server,
# tona-check, tona-gen, tona-logits-dump; per platform), and the commit stamp next to tona-server
add_executable(tona-ple-io ${CMAKE_CURRENT_LIST_DIR}/tona_ple_io.cpp)
target_link_libraries(tona-ple-io PRIVATE tona_model OpenMP::OpenMP_CXX)
add_executable(tona-gguf ${CMAKE_CURRENT_LIST_DIR}/tona_gguf.cpp)
target_link_libraries(tona-gguf PRIVATE tona_model)
add_executable(tona-model ${CMAKE_CURRENT_LIST_DIR}/tona_model.cpp)
target_link_libraries(tona-model PRIVATE tona_model)
add_executable(tona-tokenize ${CMAKE_CURRENT_LIST_DIR}/tona_tokenize.cpp)
target_link_libraries(tona-tokenize PRIVATE tona_model)
add_executable(tona-ref ${CMAKE_CURRENT_LIST_DIR}/tona_ref.cpp)
target_link_libraries(tona-ref PRIVATE tona_cpu)
add_executable(tona-ref-dump ${CMAKE_CURRENT_LIST_DIR}/tona_ref_dump.cpp)
target_link_libraries(tona-ref-dump PRIVATE tona_cpu)
add_executable(tona-layer-skip ${CMAKE_CURRENT_LIST_DIR}/tona_layer_skip.cpp)
target_link_libraries(tona-layer-skip PRIVATE tona_cpu)
add_executable(tona-sfx-policy ${CMAKE_CURRENT_LIST_DIR}/tona_sfx_policy.cpp ${PROJECT_SOURCE_DIR}/server/suffix.cpp)
target_link_libraries(tona-sfx-policy PRIVATE tona_model)
add_executable(tona-spec-sim ${CMAKE_CURRENT_LIST_DIR}/tona_spec_sim.cpp)
target_link_libraries(tona-spec-sim PRIVATE tona_spec tona_model)
add_executable(tona-chat ${CMAKE_CURRENT_LIST_DIR}/tona_chat.cpp)
target_link_libraries(tona-chat PRIVATE tona_chat_lib tona_model)
add_executable(tona-embed ${CMAKE_CURRENT_LIST_DIR}/tona_embed.cpp)
target_link_libraries(tona-embed PRIVATE tona_qwen3_embed tona_backends)

if(TARGET tona_gpu)
    add_executable(tona-server ${TONA_SERVER_SOURCES} ${PROJECT_SOURCE_DIR}/server/suffix.cpp)
    target_link_libraries(tona-server PRIVATE tona_gpu tona_cpu tona_chat_lib tona_context tona_backend tona_qwen3_embed ${TONA_THREAD_LIB} ${TONA_NET_LIB})
    tona_openmp_for_pragmas(tona-server)
    target_link_libraries(tona-server PRIVATE tona_backends)
    # The same backend check as on macOS, here against the HIP backend: its output is the golden file other backends
    # compare with where cpu/ref has no counterpart (the MTP head)
    add_executable(tona-check ${CMAKE_CURRENT_LIST_DIR}/tona_check.cpp ${CMAKE_CURRENT_LIST_DIR}/tona_check_mtp.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/tona_check.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-check PRIVATE tona_gpu tona_cpu tona_backend)
    target_link_libraries(tona-check PRIVATE tona_backends)
    # Greedy generation through the Backend interface, any backend the build links
    add_executable(tona-gen ${CMAKE_CURRENT_LIST_DIR}/tona_gen.cpp)
    target_link_libraries(tona-gen PRIVATE tona_cpu tona_backends)
    # The logits of a fixed token sequence, to compare with another engine's (tools/logits_compare.py)
    add_executable(tona-logits-dump ${CMAKE_CURRENT_LIST_DIR}/tona_logits_dump.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/tona_logits_dump.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-logits-dump PRIVATE tona_gpu tona_cpu tona_backend)
    target_link_libraries(tona-logits-dump PRIVATE tona_backends)
endif()

# macOS: the same server as plain C++; its backends link in below (docs/use/macos.md)
if(APPLE)
    add_executable(tona-server ${TONA_SERVER_SOURCES} ${PROJECT_SOURCE_DIR}/server/suffix.cpp)
    target_link_libraries(tona-server PRIVATE tona_cpu tona_chat_lib tona_context tona_backend tona_qwen3_embed tona_backends)
    if(TONA_BACKEND_METAL)
        # Any backend against the CPU reference, step by step (docs/backends/README.md#checks)
        add_executable(tona-check ${CMAKE_CURRENT_LIST_DIR}/tona_check.cpp ${CMAKE_CURRENT_LIST_DIR}/tona_check_mtp.cpp)
        target_link_libraries(tona-check PRIVATE tona_cpu tona_backends)
        # Speed through the Backend interface alone (research/measurements/2026-11-11-mac-synth.md)
        add_executable(tona-bench ${CMAKE_CURRENT_LIST_DIR}/tona_bench.cpp)
        target_link_libraries(tona-bench PRIVATE tona_cpu tona_backends)
        add_executable(tona-gen ${CMAKE_CURRENT_LIST_DIR}/tona_gen.cpp)
        target_link_libraries(tona-gen PRIVATE tona_cpu tona_backends)
        # Quality of a lossy pass variant, teacher-forced against passes of 1 token (docs/backends/README.md#checks)
        add_executable(tona-width-nll ${CMAKE_CURRENT_LIST_DIR}/tona_width_nll.cpp)
        target_link_libraries(tona-width-nll PRIVATE tona_cpu tona_backends)
    endif()
endif()

# Windows: the server and backend tools as plain C++; backends (CUDA) link in once added
if(WIN32 AND NOT TARGET tona-server)
    add_executable(tona-server ${TONA_SERVER_SOURCES} ${PROJECT_SOURCE_DIR}/server/suffix.cpp)
    target_link_libraries(tona-server PRIVATE tona_cpu tona_chat_lib tona_context tona_qwen3_embed tona_backends ws2_32)
    if(MSVC)
        target_sources(tona-server PRIVATE ${PROJECT_SOURCE_DIR}/base/utf8.manifest)
    endif()
    add_executable(tona-check ${CMAKE_CURRENT_LIST_DIR}/tona_check.cpp ${CMAKE_CURRENT_LIST_DIR}/tona_check_mtp.cpp)
    target_link_libraries(tona-check PRIVATE tona_cpu tona_backends)
    add_executable(tona-bench ${CMAKE_CURRENT_LIST_DIR}/tona_bench.cpp)
    target_link_libraries(tona-bench PRIVATE tona_cpu tona_backends)
    add_executable(tona-gen ${CMAKE_CURRENT_LIST_DIR}/tona_gen.cpp)
    target_link_libraries(tona-gen PRIVATE tona_cpu tona_backends)
endif()

# CUDA on Linux without ROCm: the generic programs; with ROCm or on Windows the CUDA backend links into those above
# through tona_backends
if(TONA_BACKEND_CUDA AND NOT TARGET tona-server)
    add_executable(tona-server ${TONA_SERVER_SOURCES} ${PROJECT_SOURCE_DIR}/server/suffix.cpp)
    target_link_libraries(tona-server PRIVATE tona_cpu tona_chat_lib tona_context tona_qwen3_embed tona_backends ${TONA_THREAD_LIB} ${TONA_NET_LIB})
    add_executable(tona-check ${CMAKE_CURRENT_LIST_DIR}/tona_check.cpp ${CMAKE_CURRENT_LIST_DIR}/tona_check_mtp.cpp)
    target_link_libraries(tona-check PRIVATE tona_cpu tona_backends)
    add_executable(tona-gen ${CMAKE_CURRENT_LIST_DIR}/tona_gen.cpp)
    target_link_libraries(tona-gen PRIVATE tona_cpu tona_backends)
    # Speed of prefill and decode through the Backend interface alone: the source of tona-hip-bench without its HIP part
    add_executable(tona-cuda-bench ${PROJECT_SOURCE_DIR}/backends/hip/tools/tona_hip_bench.cpp)
    target_link_libraries(tona-cuda-bench PRIVATE tona_cpu tona_backends)
    # Quality of a prefill variant: the same text prefilled and teacher-forced under two environments
    add_executable(tona-prefill-ab ${CMAKE_CURRENT_LIST_DIR}/tona_prefill_ab.cpp)
    target_link_libraries(tona-prefill-ab PRIVATE tona_cpu tona_backends)
endif()

# Linux without the ROCm toolchain: the same server with the cpu backend (and CUDA, when built) only
if(NOT APPLE AND NOT WIN32 AND NOT TARGET tona-server)
    add_executable(tona-server ${TONA_SERVER_SOURCES} ${PROJECT_SOURCE_DIR}/server/suffix.cpp)
    target_link_libraries(tona-server PRIVATE tona_cpu tona_chat_lib tona_context tona_backend tona_qwen3_embed tona_backends)
    add_executable(tona-check ${CMAKE_CURRENT_LIST_DIR}/tona_check.cpp ${CMAKE_CURRENT_LIST_DIR}/tona_check_mtp.cpp)
    target_link_libraries(tona-check PRIVATE tona_cpu tona_backend tona_backends)
    add_executable(tona-gen ${CMAKE_CURRENT_LIST_DIR}/tona_gen.cpp)
    target_link_libraries(tona-gen PRIVATE tona_cpu tona_backends)
endif()

# The cpu backend against the CPU reference on the mini models (tools/cpu_backend_check.py): the test of the backend,
# which `tona-check --backend cpu` runs through every pass shape: the Coder (the oracle has a snapshot) and Ornith (it
# has none, the tokens are run again), two steps because the coverage build is unoptimized (-O0 with gcov: about 4 min per model). Built from the committed
# headers, no model needed; just test runs all three models with 16 steps.
if(TARGET tona-check)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME cpu_backend COMMAND ${Python3_EXECUTABLE} -I ${PROJECT_SOURCE_DIR}/../tools/cpu_backend_check.py
        --build $<TARGET_FILE_DIR:tona-check> --models ${CMAKE_BINARY_DIR}/mini-models --only coder,ornith --steps 2)
    set_tests_properties(cpu_backend PROPERTIES LABELS unit TIMEOUT 1500)
endif()

# The commit a build was made from, next to the binary (scripts/ab_plan.py reads tona-server.commit)
if(TARGET tona-server)
    tona_unit_test(embed_cli SOURCES ${PROJECT_SOURCE_DIR}/server/tests/test_embed_cli.cpp LIBS tona_model
        ${TONA_THREAD_LIB} ${TONA_NET_LIB} ARGS $<TARGET_FILE:tona-embed> $<TARGET_FILE:tona-server>)
    add_custom_command(TARGET tona-server POST_BUILD
        COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=$<TARGET_FILE:tona-server>.commit
                -P ${PROJECT_SOURCE_DIR}/cmake/commit_stamp.cmake
        VERBATIM)
endif()
