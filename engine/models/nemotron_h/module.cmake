# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
list(APPEND TONA_MODEL_MODULES nemotron_h)
list(APPEND TONA_MODEL_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/nemotron_h_moe.cpp
    ${CMAKE_CURRENT_LIST_DIR}/register.cpp)
list(APPEND TONA_MODEL_REF_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_mamba2.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_nemotron_h.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dflash.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ref/lilicorr.cpp)
list(APPEND TONA_MODEL_CHAT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/chat/chat_nemotron_render.cpp)
tona_unit_test(nemotron_h SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_nemotron_h.cpp LIBS tona_cpu tona_chat_lib)
tona_unit_test(dflash_bounds SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_dflash_bounds.cpp LIBS tona_cpu)
