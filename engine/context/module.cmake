# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Engine-side context compaction (Lookback v2, #74): pure C++ library, unit tests, and replay tool.
add_library(tona_context
    ${CMAKE_CURRENT_LIST_DIR}/text.cpp
    ${CMAKE_CURRENT_LIST_DIR}/words.cpp
    ${CMAKE_CURRENT_LIST_DIR}/section.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ledger/ledger.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ledger/ledger_diff.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ledger/ledger_privacy.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ledger/secrets.cpp
    ${CMAKE_CURRENT_LIST_DIR}/extractor.cpp
    ${CMAKE_CURRENT_LIST_DIR}/agent_text.cpp
    ${CMAKE_CURRENT_LIST_DIR}/summary.cpp
    ${CMAKE_CURRENT_LIST_DIR}/features.cpp
    ${CMAKE_CURRENT_LIST_DIR}/rank.cpp
    ${CMAKE_CURRENT_LIST_DIR}/session/persist.cpp
    ${CMAKE_CURRENT_LIST_DIR}/session/session_budget.cpp
    ${CMAKE_CURRENT_LIST_DIR}/session/session.cpp
    ${CMAKE_CURRENT_LIST_DIR}/session/session_locate.cpp
    ${CMAKE_CURRENT_LIST_DIR}/session/session_archive.cpp
    ${CMAKE_CURRENT_LIST_DIR}/session/session_partial.cpp
    ${CMAKE_CURRENT_LIST_DIR}/client_compact.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ledger/ledger_guard.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ledger/ledger_budget.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ledger/ledger_dup.cpp
    ${CMAKE_CURRENT_LIST_DIR}/compact_notes.cpp
    ${CMAKE_CURRENT_LIST_DIR}/compact_guard.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tool_digest.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tool_mask.cpp
    ${CMAKE_CURRENT_LIST_DIR}/shape.cpp
    ${CMAKE_CURRENT_LIST_DIR}/last_resort.cpp
    ${CMAKE_CURRENT_LIST_DIR}/compact_head.cpp
    ${CMAKE_CURRENT_LIST_DIR}/compact_passage.cpp
    ${CMAKE_CURRENT_LIST_DIR}/compactor.cpp
    ${CMAKE_CURRENT_LIST_DIR}/session/private_file.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_types.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_filters.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_words.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_phrases.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_phrases_more.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_phrases_extra.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_phrases_extra2.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_judge_queue.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_gate.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_overlap.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_semantic.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_corrections.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_store.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_store_forget.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_store_io.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_select.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_marker.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/memory_nomem.cpp
    ${CMAKE_CURRENT_LIST_DIR}/memory/project_memory.cpp)
target_include_directories(tona_context PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_context PUBLIC tona_base_project_key tona_base_host_mem)

tona_unit_test(context_v2
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_context_v2.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(recall_words
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_recall_words.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(context_prod
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_context_prod.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(lookback_v25
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_lookback_v25.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(chat_forget
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_chat_forget.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(compact_notes
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_compact_notes.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(ledger_dup
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_ledger_dup.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(lookback_shape
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_lookback_shape.cpp
               LIBS tona_context ${TONA_THREAD_LIB})
set_tests_properties(lookback_shape PROPERTIES COST 400)

tona_unit_test(lookback_longtext
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_lookback_longtext.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(lookback_ladder
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_lookback_ladder.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(ledger_privacy
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_ledger_privacy.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(session_isolation
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_session_isolation.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(client_compact
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_compact.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(replay_v2
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_replay_v2.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tools/compact_replay/replay_io.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tools/compact_replay/replay_variants.cpp
               LIBS tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})

add_executable(tona-compact-replay
    ${CMAKE_CURRENT_LIST_DIR}/tools/tona_compact_replay.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tools/compact_replay/replay_io.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tools/compact_replay/replay_variants.cpp)
target_link_libraries(tona-compact-replay PRIVATE tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})

add_executable(tona-recall-probe
    ${CMAKE_CURRENT_LIST_DIR}/tools/tona_recall_probe.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tools/compact_replay/replay_io.cpp)
target_link_libraries(tona-recall-probe PRIVATE tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})

add_executable(tona-ledger-probe
    ${CMAKE_CURRENT_LIST_DIR}/tools/tona_ledger_probe.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tools/compact_replay/replay_io.cpp)
target_link_libraries(tona-ledger-probe PRIVATE tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME compact_replay_cli
         COMMAND ${Python3_EXECUTABLE} -I ${PROJECT_SOURCE_DIR}/../tools/compaction/run_b3_ab.py
                 --cpu-only --replay $<TARGET_FILE:tona-compact-replay>
                 --out ${CMAKE_BINARY_DIR}/compact-replay-test --seeds 1 --budgets 4000 --turns 12 --result-chars 300)
set_tests_properties(compact_replay_cli PROPERTIES LABELS unit)

tona_unit_test(memory_gate
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_memory_gate.cpp
               LIBS tona_context ${TONA_THREAD_LIB}
               ARGS ${CMAKE_CURRENT_LIST_DIR}/tests/data)

tona_unit_test(memory_oneoff
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_memory_oneoff.cpp
               LIBS tona_context ${TONA_THREAD_LIB}
               ARGS ${CMAKE_CURRENT_LIST_DIR}/tests/data)

tona_unit_test(memory_paste
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_memory_paste.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(memory_store
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_memory_store.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(memory_select
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_memory_select.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(memory_thresholds
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_memory_thresholds.cpp
               LIBS tona_context ${TONA_THREAD_LIB}
               ARGS ${CMAKE_CURRENT_LIST_DIR}/tests/data)

tona_unit_test(memory_semantic
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_memory_semantic.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(memory_corrections
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_memory_corrections.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(project_memory
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_project_memory.cpp
               LIBS tona_context ${TONA_THREAD_LIB})

tona_unit_test(project_memory_shape
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_project_memory_shape.cpp
               LIBS tona_context ${TONA_THREAD_LIB})
