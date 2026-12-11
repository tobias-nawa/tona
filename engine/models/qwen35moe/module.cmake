# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
list(APPEND TONA_MODEL_MODULES qwen35moe)
list(APPEND TONA_MODEL_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/qwen35moe.cpp
    ${CMAKE_CURRENT_LIST_DIR}/register.cpp)
list(APPEND TONA_MODEL_REF_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_qwen35moe.cpp)
list(APPEND TONA_MODEL_CHAT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/chat_register.cpp)
tona_unit_test(qwen35moe SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_qwen35moe.cpp LIBS tona_cpu)
