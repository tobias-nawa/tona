# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
list(APPEND TONA_MODEL_MODULES kolibri1)
list(APPEND TONA_MODEL_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/kolibri1.cpp
    ${CMAKE_CURRENT_LIST_DIR}/register.cpp)
list(APPEND TONA_MODEL_REF_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_kolibri1.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_kolibri1_select.cpp)
list(APPEND TONA_MODEL_CHAT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/chat/chat_kolibri_render.cpp)
tona_unit_test(kolibri1 SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kolibri1.cpp LIBS tona_cpu)
tona_unit_test(nvfp4_round SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_nvfp4_round.cpp LIBS tona_cpu)
tona_unit_test(chat_kolibri SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_chat_kolibri.cpp LIBS tona_chat_lib)
