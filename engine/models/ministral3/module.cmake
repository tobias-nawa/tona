# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
list(APPEND TONA_MODEL_MODULES ministral3)
list(APPEND TONA_MODEL_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ministral3.cpp
    ${CMAKE_CURRENT_LIST_DIR}/register.cpp)
list(APPEND TONA_MODEL_REF_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_ministral3.cpp)
list(APPEND TONA_MODEL_CHAT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/chat/chat_ministral3_render.cpp)
tona_unit_test(ministral3 SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_ministral3.cpp LIBS tona_cpu tona_chat_lib)
tona_unit_test(ministral3_kv_format SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_format.cpp LIBS tona_model)
