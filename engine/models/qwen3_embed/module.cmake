# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Embedding model (Qwen3-Embedding): own module, CPU reference always; GPU backends register themselves via
# qwen3_embed::register_backend(). Included from engine/CMakeLists.txt after cpu/module.cmake.
add_library(tona_qwen3_embed
    ${CMAKE_CURRENT_LIST_DIR}/model.cpp
    ${CMAKE_CURRENT_LIST_DIR}/embedder.cpp
    ${CMAKE_CURRENT_LIST_DIR}/q8.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cpu.cpp
    ${CMAKE_CURRENT_LIST_DIR}/service.cpp)
target_include_directories(tona_qwen3_embed PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_qwen3_embed PUBLIC tona_cpu tona_model OpenMP::OpenMP_CXX)
if(NOT MSVC)
    # The CUDA kernels reproduce this arithmetic bit for bit (explicit fma only)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/q8.cpp ${CMAKE_CURRENT_LIST_DIR}/cpu.cpp PROPERTIES
        COMPILE_OPTIONS -ffp-contract=off)
endif()
tona_unit_test(qwen3_embed SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_qwen3_embed.cpp LIBS tona_qwen3_embed)
