# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
list(APPEND TONA_MODEL_MODULES granite_docling)
list(APPEND TONA_MODEL_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/hparams.cpp
    ${CMAKE_CURRENT_LIST_DIR}/granite_docling.cpp
    ${CMAKE_CURRENT_LIST_DIR}/vision.cpp
    ${CMAKE_CURRENT_LIST_DIR}/doclang.cpp
    ${CMAKE_CURRENT_LIST_DIR}/doclang_json.cpp
    ${CMAKE_CURRENT_LIST_DIR}/register.cpp)
list(APPEND TONA_MODEL_REF_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_granite_docling.cpp)
list(APPEND TONA_MODEL_CHAT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/chat/chat_granite_docling.cpp)
tona_unit_test(granite_docling SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_granite_docling.cpp LIBS tona_cpu tona_chat_lib)
tona_unit_test(granite_docling_bounds SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_granite_docling_bounds.cpp
               LIBS tona_cpu tona_chat_lib)
tona_unit_test(doclang SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_doclang.cpp LIBS tona_model)
