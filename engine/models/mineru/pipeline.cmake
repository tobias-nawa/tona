# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Page-reading pipeline of MinerU 2.5 Pro (models/mineru/): layout parsing, crops, post-processing and Markdown. It
# depends on nothing but the standard library; the model plugs in through BlockReader. Included from models/module.cmake.
add_library(tona_mineru_pipeline STATIC
    ${CMAKE_CURRENT_LIST_DIR}/image_ops.cpp
    ${CMAKE_CURRENT_LIST_DIR}/latex_fix.cpp
    ${CMAKE_CURRENT_LIST_DIR}/latex_lr.cpp
    ${CMAKE_CURRENT_LIST_DIR}/layout.cpp
    ${CMAKE_CURRENT_LIST_DIR}/otsl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/page_reader.cpp
    ${CMAKE_CURRENT_LIST_DIR}/post_process.cpp)
target_include_directories(tona_mineru_pipeline PUBLIC ${PROJECT_SOURCE_DIR})
tona_unit_test(mineru_image_ops SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_image_ops.cpp
               LIBS tona_mineru_pipeline ARGS ${CMAKE_CURRENT_LIST_DIR}/tests/data)
tona_unit_test(mineru_pipeline SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mineru_pipeline.cpp
               LIBS tona_mineru_pipeline
               ARGS ${CMAKE_CURRENT_LIST_DIR}/tests/data ${PROJECT_SOURCE_DIR}/testing/data)
