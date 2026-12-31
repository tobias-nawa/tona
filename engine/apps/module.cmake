# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Program mains (apps/): tools without a backend, the programs that create one through the registry (tona-server,
# tona-check, tona-gen, tona-logits-dump; per platform), and the commit stamp next to tona-server
add_executable(tona-ple-io ${CMAKE_CURRENT_LIST_DIR}/tona_ple_io.cpp)
target_link_libraries(tona-ple-io PRIVATE tona_cpu)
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
add_executable(tona-loop-scan ${CMAKE_CURRENT_LIST_DIR}/tona_loop_scan.cpp)
target_link_libraries(tona-loop-scan PRIVATE tona_model)
target_include_directories(tona-loop-scan PRIVATE ${PROJECT_SOURCE_DIR})
add_executable(tona-spec-sim ${CMAKE_CURRENT_LIST_DIR}/tona_spec_sim.cpp)
target_link_libraries(tona-spec-sim PRIVATE tona_spec tona_model)
add_executable(tona-chat ${CMAKE_CURRENT_LIST_DIR}/tona_chat.cpp)
target_link_libraries(tona-chat PRIVATE tona_chat_lib tona_model)
add_executable(tona-embed ${CMAKE_CURRENT_LIST_DIR}/tona_embed.cpp)
target_link_libraries(tona-embed PRIVATE tona_qwen3_embed tona_backends)

# Development tool: whole pages through the page reader, CPU path against the card
add_executable(tona-reader-pages EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/tona_reader_pages.cpp
               ${PROJECT_SOURCE_DIR}/server/ocr/mineru_reader.cpp ${PROJECT_SOURCE_DIR}/server/ocr/standalone_host.cpp ${PROJECT_SOURCE_DIR}/server/ocr/ocr_service.cpp)
target_link_libraries(tona-reader-pages PRIVATE tona_mineru_pipeline tona_mineru_models tona_vision tona_cpu tona_backend
                      tona_backends ${TONA_THREAD_LIB})

# Server and backend tools: plain C++ across all platforms; compiled-in backends link through tona_backends
add_executable(tona-server ${TONA_SERVER_SOURCES} ${PROJECT_SOURCE_DIR}/server/suffix.cpp)
target_link_libraries(tona-server PRIVATE tona_cpu tona_chat_lib tona_context tona_backend tona_qwen3_embed
    tona_backends ${TONA_THREAD_LIB} ${TONA_NET_LIB})

if(NOT APPLE OR TONA_BACKEND_METAL)
    add_executable(tona-check ${CMAKE_CURRENT_LIST_DIR}/tona_check.cpp ${CMAKE_CURRENT_LIST_DIR}/tona_check_mtp.cpp
        ${CMAKE_CURRENT_LIST_DIR}/tona_check_mtp_switch.cpp)
    target_link_libraries(tona-check PRIVATE tona_cpu tona_backend tona_backends)
    add_executable(tona-gen ${CMAKE_CURRENT_LIST_DIR}/tona_gen.cpp)
    target_link_libraries(tona-gen PRIVATE tona_cpu tona_backends)
    # The logits of a fixed token sequence, to compare with another engine's (tools/logits_compare.py)
    add_executable(tona-logits-dump ${CMAKE_CURRENT_LIST_DIR}/tona_logits_dump.cpp)
    target_link_libraries(tona-logits-dump PRIVATE tona_cpu tona_backend tona_backends)
    # What the phrase tables of project memory make of a labeled set (#1642)
    add_executable(tona-memory-gate ${CMAKE_CURRENT_LIST_DIR}/tona_memory_gate.cpp)
    target_link_libraries(tona-memory-gate PRIVATE tona_context)
    # Judgments by option probabilities over a prompt template (#1642): one forward pass per line
    add_executable(tona-option-probs ${CMAKE_CURRENT_LIST_DIR}/tona_option_probs.cpp)
    target_link_libraries(tona-option-probs PRIVATE tona_cpu tona_backend tona_backends tona_chat_lib)
endif()

if(TARGET tona_gpu)
    # Speed of prefill and decode through the generic Backend interface (any architecture)
    add_executable(tona-hip-bench ${CMAKE_CURRENT_LIST_DIR}/tona_backend_bench.cpp)
    target_link_libraries(tona-hip-bench PRIVATE tona_cpu tona_backends)
endif()

if(TONA_BACKEND_CUDA)
    # Speed of prefill and decode through the generic Backend interface (shared source with tona-hip-bench)
    add_executable(tona-cuda-bench ${CMAKE_CURRENT_LIST_DIR}/tona_backend_bench.cpp)
    target_link_libraries(tona-cuda-bench PRIVATE tona_cpu tona_backends)
    # Quality of a prefill variant: the same text prefilled and teacher-forced under two environments
    add_executable(tona-prefill-ab ${CMAKE_CURRENT_LIST_DIR}/tona_prefill_ab.cpp)
    target_link_libraries(tona-prefill-ab PRIVATE tona_cpu tona_backends)
endif()

if(WIN32 OR (APPLE AND TONA_BACKEND_METAL))
    add_executable(tona-bench ${CMAKE_CURRENT_LIST_DIR}/tona_bench.cpp)
    target_link_libraries(tona-bench PRIVATE tona_cpu tona_backends)
endif()

if(TONA_BACKEND_CUDA OR (APPLE AND TONA_BACKEND_METAL))
    # Quality of a lossy pass variant, teacher-forced against passes of 1 token (docs/backends/README.md#checks); the
    # sequential --prefill mode keeps one backend resident at a time, which the models that tona-prefill-ab does not
    # handle (Inkling, Ministral) need on a 16 GB card
    add_executable(tona-width-nll ${CMAKE_CURRENT_LIST_DIR}/tona_width_nll.cpp)
    target_link_libraries(tona-width-nll PRIVATE tona_cpu tona_backends)
endif()

# The cpu backend against the CPU reference on the mini models (tools/cpu_backend_check.py): the test of the backend,
# which `tona-check --backend cpu` runs through every pass shape: the Coder (the oracle has a snapshot) and Ornith (it
# has none, the tokens are run again), two steps because the coverage build is unoptimized (-O0 with gcov: about 4 min per model). Built from the committed
# headers, no model needed; just test runs all three models with 16 steps.
if(TARGET tona-check)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME cpu_backend COMMAND ${Python3_EXECUTABLE} -I ${PROJECT_SOURCE_DIR}/../tools/cpu_backend_check.py
        --build $<TARGET_FILE_DIR:tona-check> --models ${CMAKE_BINARY_DIR}/mini-models --only coder,ornith --steps 2
        --prompt "f(x)")
    # it also writes the mini models that bench_mini reads. PROCESSORS: its team of 4 threads spins while it waits, which
    # slows neighbors on the same cores. The prompt has four tokens: every token is computed several times; at -O0 with
    # gcov (plus the MTP prompt-switch check) it exceeds 1500 s on CI runners.
    set_tests_properties(cpu_backend PROPERTIES LABELS unit TIMEOUT 3000 PROCESSORS 4 FIXTURES_SETUP mini_models)
endif()

# tona-bench's prompt and picks stay inside the tokenizer's tokens; then the bench itself on the mini Coder, on the cpu
# backend so that it runs without a GPU
tona_unit_test(bench_tokens SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_bench_tokens.cpp)
if(TARGET tona-bench)
    add_test(NAME bench_mini COMMAND tona-bench ${CMAKE_BINARY_DIR}/mini-models/mini/mini.gguf --backend cpu -p 48 -d 2
        -r 1 --ctx 128)
    set_tests_properties(bench_mini PROPERTIES LABELS unit TIMEOUT 600 FIXTURES_REQUIRED mini_models)
    # -r 0, the warmup round alone (one prefill of -p tokens): the summary of no rounds read past an empty list
    add_test(NAME bench_mini_warmup_only COMMAND tona-bench ${CMAKE_BINARY_DIR}/mini-models/mini/mini.gguf --backend
        cpu -p 48 -d 2 -r 0 --ctx 128)
    set_tests_properties(bench_mini_warmup_only PROPERTIES LABELS unit TIMEOUT 600 FIXTURES_REQUIRED mini_models
        PASS_REGULAR_EXPRESSION "prefill: no rounds counted")
endif()

# The commit a build was made from, next to the binary (scripts/ab_plan.py reads tona-server.commit)
if(TARGET tona-server)
    tona_embed_win32_manifest(tona-server)
    tona_unit_test(embed_cli SOURCES ${PROJECT_SOURCE_DIR}/server/tests/test_embed_cli.cpp LIBS tona_model
        ${TONA_THREAD_LIB} ${TONA_NET_LIB} ARGS $<TARGET_FILE:tona-embed> $<TARGET_FILE:tona-server>)
    add_custom_command(TARGET tona-server POST_BUILD
        COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=$<TARGET_FILE:tona-server>.commit
                -P ${PROJECT_SOURCE_DIR}/cmake/commit_stamp.cmake
        VERBATIM)
endif()
