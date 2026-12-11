# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
list(APPEND TONA_MODEL_MODULES qwen4exp)
list(APPEND TONA_MODEL_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/qwen4exp.cpp
    ${CMAKE_CURRENT_LIST_DIR}/register.cpp)
list(APPEND TONA_MODEL_REF_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ref/ref_qwen4exp.cpp)
list(APPEND TONA_MODEL_CHAT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/chat_register.cpp)
tona_unit_test(ple_prefetch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_ple_prefetch.cpp)
tona_unit_test(qwen4exp_hparams SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_qwen4exp_hparams.cpp LIBS tona_model)
