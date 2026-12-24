# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
list(APPEND TONA_MODEL_MODULES inkling)
list(APPEND TONA_MODEL_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/inkling2_loop.cpp
    ${CMAKE_CURRENT_LIST_DIR}/register.cpp)
list(APPEND TONA_MODEL_REF_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_inkling_ops.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_inkling2_loop.cpp)
list(APPEND TONA_MODEL_CHAT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/chat/chat_inkling_render.cpp
    ${CMAKE_CURRENT_LIST_DIR}/chat/chat_inkling_parser.cpp)
tona_unit_test(ref_inkling_ops SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_ref_inkling_ops.cpp LIBS tona_cpu)
tona_unit_test(inkling2_loop SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_inkling2_loop.cpp LIBS tona_cpu)
tona_unit_test(kv_format SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_format.cpp LIBS tona_model)
tona_unit_test(host_ring SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_host_ring.cpp LIBS tona_model)
tona_unit_test(host_ring_split SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_host_ring_split.cpp LIBS tona_model)
tona_unit_test(kv_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_plan.cpp LIBS tona_model)
tona_unit_test(chat_inkling SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_chat_inkling.cpp LIBS tona_chat_lib)
tona_unit_test(vram_speed SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vram_speed.cpp LIBS tona_model)
