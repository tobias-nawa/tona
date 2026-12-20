# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# MinerU 2.5 Pro (models/mineru/): Qwen2-VL vision encoder and Qwen2-0.5B language model on the CPU, for reading
# document pages. Included from engine/CMakeLists.txt after cpu/module.cmake.
set(TONA_MINERU_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/hparams.cpp
    ${CMAKE_CURRENT_LIST_DIR}/image_prep.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model.cpp)

add_library(tona_mineru_models ${TONA_MINERU_SOURCES})
target_include_directories(tona_mineru_models PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_mineru_models PUBLIC tona_cpu tona_model)

tona_unit_test(mineru_prep SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_prep.cpp LIBS tona_mineru_models)
tona_unit_test(mineru_ngram SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_ngram.cpp LIBS tona_mineru_models)
tona_unit_test(mineru_load SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_load.cpp LIBS tona_mineru_models)

# Development tool: parity of the preprocessing against transformers and PIL (tests/compare_prep_pages.py)
add_executable(mineru_prep_dump EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/tests/prep_dump.cpp)
target_link_libraries(mineru_prep_dump PRIVATE tona_mineru_models)
