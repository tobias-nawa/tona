# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Backend-neutral runtime (core/): the registry (tona_backend), suffix speculation (tona_spec) and the tests of the
# memory, expert and speculation logic
# Backend selection (core/registry.h): every program that creates a backend links this and registers its backends
add_library(tona_backend ${CMAKE_CURRENT_LIST_DIR}/registry.cpp ${CMAKE_CURRENT_LIST_DIR}/option_probs.cpp ${CMAKE_CURRENT_LIST_DIR}/memory/vram_reserve.cpp)
target_include_directories(tona_backend PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_backend PUBLIC tona_model)
tona_unit_test(backend_registry SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_backend_registry.cpp
    LIBS tona_backend tona_audio_models)
tona_unit_test(backend_facets SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_backend_facets.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tests/test_backend_types_standalone.cpp)

add_library(tona_spec ${CMAKE_CURRENT_LIST_DIR}/spec/suffix.cpp)
target_include_directories(tona_spec PUBLIC ${PROJECT_SOURCE_DIR})
add_executable(test_suffix ${CMAKE_CURRENT_LIST_DIR}/spec/tests/test_suffix.cpp)
target_link_libraries(test_suffix PRIVATE tona_spec)
add_test(NAME suffix COMMAND test_suffix)
add_executable(test_draft_calib ${CMAKE_CURRENT_LIST_DIR}/spec/tests/test_draft_calib.cpp)
target_include_directories(test_draft_calib PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME draft_calib COMMAND test_draft_calib)
add_executable(test_cycle_gate ${CMAKE_CURRENT_LIST_DIR}/tests/test_cycle_gate.cpp)
target_include_directories(test_cycle_gate PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME cycle_gate COMMAND test_cycle_gate)
set_tests_properties(suffix draft_calib cycle_gate PROPERTIES LABELS unit)
tona_unit_test(mtp_scorer SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mtp_scorer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/spec/mtp_scorer.cpp LIBS tona_cpu)
tona_unit_test(kv_dynamic SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_dynamic.cpp)
tona_unit_test(chunk_backup SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_chunk_backup.cpp)
tona_unit_test(kv_place_core SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_place.cpp)
tona_unit_test(slot_patch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_slot_patch.cpp)
tona_unit_test(cpu_cost SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cpu_cost.cpp)
tona_unit_test(shared_expert_rules SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_shared_expert_rules.cpp)
tona_unit_test(route_rank SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_route_rank.cpp)
tona_unit_test(expert_layout SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_expert_layout.cpp)
tona_unit_test(shared_host SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_shared_host.cpp LIBS tona_model)
tona_unit_test(mtp_shared SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mtp_shared.cpp)
tona_unit_test(expert_route SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_expert_route.cpp ARGS default)
add_test(NAME expert_route_variants COMMAND test_expert_route variants)
set_tests_properties(expert_route_variants PROPERTIES LABELS unit)
tona_unit_test(expert_host SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_expert_host.cpp)
tona_unit_test(expert_tiers SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_expert_tiers.cpp)
tona_unit_test(vram_governor SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vram_governor.cpp)
tona_unit_test(vram_reserve SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vram_reserve.cpp LIBS tona_backend)
tona_unit_test(kv_fit SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_fit.cpp LIBS tona_backend)
tona_unit_test(memory_refusal SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_memory_refusal.cpp LIBS tona_backend)
tona_unit_test(vram_monitor SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vram_monitor.cpp LIBS tona_backend)
tona_unit_test(env_budget SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_env_budget.cpp ARGS limited)
add_test(NAME env_budget_unlimited COMMAND test_env_budget unlimited)
tona_unit_test(ram_governor SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_ram_governor.cpp)
set_tests_properties(env_budget_unlimited PROPERTIES LABELS unit)
tona_unit_test(route_policy SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_route_policy.cpp ARGS
    ${PROJECT_SOURCE_DIR}/testing/data/route_ref.txt)
tona_unit_test(option_probs SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_option_probs.cpp)
