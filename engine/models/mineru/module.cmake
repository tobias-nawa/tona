# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# MinerU 2.5 Pro (models/mineru/): Qwen2-VL vision encoder and Qwen2-0.5B language model on the CPU, for reading
# document pages. Included from engine/CMakeLists.txt after cpu/module.cmake.
set(TONA_MINERU_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/hparams.cpp
    ${CMAKE_CURRENT_LIST_DIR}/image_prep.cpp
    ${CMAKE_CURRENT_LIST_DIR}/prompt.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sampler.cpp
    ${CMAKE_CURRENT_LIST_DIR}/generate.cpp
    ${CMAKE_CURRENT_LIST_DIR}/generate_many.cpp
    ${CMAKE_CURRENT_LIST_DIR}/oracle_ops.cpp
    ${CMAKE_CURRENT_LIST_DIR}/fast_ops.cpp
    ${CMAKE_CURRENT_LIST_DIR}/fast_attention.cpp
    ${CMAKE_CURRENT_LIST_DIR}/oracle_vision.cpp
    ${CMAKE_CURRENT_LIST_DIR}/oracle_lm.cpp
    ${CMAKE_CURRENT_LIST_DIR}/oracle_engine.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gpu_plan.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gpu_engine.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gpu_leased_engine.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model.cpp)

add_library(tona_mineru_models ${TONA_MINERU_SOURCES})
target_include_directories(tona_mineru_models PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_mineru_models PUBLIC tona_cpu_ops tona_cpu tona_model)

tona_unit_test(mineru_prep SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_prep.cpp LIBS tona_mineru_models)
tona_unit_test(mineru_ngram SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_ngram.cpp LIBS tona_mineru_models)
tona_unit_test(mineru_load SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_load.cpp LIBS tona_mineru_models)
tona_unit_test(mineru_oracle SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_oracle.cpp LIBS tona_mineru_models)
# Needs the GGUF files (about a minute on 8 threads in a release build); without them it reports a skip (77), so it is
# still built and linted everywhere
tona_unit_test(mineru_gpu SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_gpu.cpp LIBS tona_mineru_models)
tona_unit_test(mineru_pieces SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_pieces.cpp LIBS tona_mineru_models)
tona_unit_test(mineru_leased SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_leased.cpp LIBS tona_mineru_models)
tona_unit_test(mineru_parity SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_parity.cpp LIBS tona_mineru_models)
# Needs the real model files: label `model`, so `ctest -L unit` (CI, coverage) leaves it out; built always for tidy
set_tests_properties(mineru_parity PROPERTIES LABELS model TIMEOUT 1800 SKIP_RETURN_CODE 77)

# Development tool: parity of the preprocessing against transformers and PIL (tests/compare_prep_pages.py)
add_executable(mineru_prep_dump EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/tests/prep_dump.cpp)
target_link_libraries(mineru_prep_dump PRIVATE tona_mineru_models)

# Development tool: one request on a raw RGB file with timings
add_executable(mineru_run EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/tests/run_page.cpp)
target_link_libraries(mineru_run PRIVATE tona_mineru_models)
