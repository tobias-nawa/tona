# Context module (context/): sections, session store, ranking and the compaction rewrite of Lookback (#74); pure
# logic, no GPU. The server hook is server/context_hook.cpp; tona-compact-replay replays recorded sessions
add_library(tona_context ${CMAKE_CURRENT_LIST_DIR}/text.cpp ${CMAKE_CURRENT_LIST_DIR}/section.cpp
    ${CMAKE_CURRENT_LIST_DIR}/evergreen.cpp ${CMAKE_CURRENT_LIST_DIR}/session.cpp ${CMAKE_CURRENT_LIST_DIR}/summary.cpp
    ${CMAKE_CURRENT_LIST_DIR}/rank.cpp ${CMAKE_CURRENT_LIST_DIR}/compactor.cpp ${CMAKE_CURRENT_LIST_DIR}/features.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ledger_graph.cpp)
target_include_directories(tona_context PUBLIC ${PROJECT_SOURCE_DIR})
tona_unit_test(context SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_context.cpp LIBS tona_context)
tona_unit_test(ledger SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_ledger.cpp LIBS tona_context
               ARGS ${PROJECT_SOURCE_DIR}/testing/data)
tona_unit_test(replay_cache
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_replay_cache.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/tools/compact_replay/replay_io.cpp
               LIBS tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
add_executable(tona-compact-replay ${CMAKE_CURRENT_LIST_DIR}/tools/tona_compact_replay.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tools/compact_replay/replay_io.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tools/compact_replay/replay_variants.cpp)
target_include_directories(tona-compact-replay PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(tona-compact-replay PRIVATE tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
# The digest variant on the synthetic session must compact it and write events (no model needed)
add_test(NAME compact_replay
    COMMAND sh -c "$<TARGET_FILE:tona-compact-replay> --messages ${PROJECT_SOURCE_DIR}/testing/data/compaction/synth-small.json --out ${CMAKE_CURRENT_BINARY_DIR}/compact_replay --variant digest --n-ctx 12000 --overhead 500 --stride 10 && test -f ${CMAKE_CURRENT_BINARY_DIR}/compact_replay/event-0000.json")
set_tests_properties(compact_replay PROPERTIES LABELS unit)
