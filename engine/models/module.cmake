# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Model layer (models/), file formats (gguf/) and the platform utilities (base/) in one library, tona_model; included by
# engine/CMakeLists.txt. Paths: ${CMAKE_CURRENT_LIST_DIR} is this module, ${PROJECT_SOURCE_DIR} is engine/.
add_library(tona_model ${PROJECT_SOURCE_DIR}/gguf/gguf.cpp ${PROJECT_SOURCE_DIR}/gguf/quant.cpp
    ${PROJECT_SOURCE_DIR}/gguf/quant_iq1.cpp ${PROJECT_SOURCE_DIR}/gguf/quant_tile.cpp
    ${CMAKE_CURRENT_LIST_DIR}/qwen4exp/qwen4exp.cpp
    ${CMAKE_CURRENT_LIST_DIR}/qwen35moe/qwen35moe.cpp ${CMAKE_CURRENT_LIST_DIR}/nemotron_h/nemotron_h_moe.cpp
    ${CMAKE_CURRENT_LIST_DIR}/inkling/inkling2_loop.cpp ${CMAKE_CURRENT_LIST_DIR}/kolibri1/kolibri1.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ministral3/ministral3.cpp
    ${CMAKE_CURRENT_LIST_DIR}/granite_docling/hparams.cpp
    ${CMAKE_CURRENT_LIST_DIR}/granite_docling/granite_docling.cpp
    ${CMAKE_CURRENT_LIST_DIR}/granite_docling/vision.cpp
    ${CMAKE_CURRENT_LIST_DIR}/granite_docling/doclang.cpp
    ${CMAKE_CURRENT_LIST_DIR}/granite_docling/doclang_json.cpp
    ${CMAKE_CURRENT_LIST_DIR}/arch.cpp ${CMAKE_CURRENT_LIST_DIR}/binder.cpp ${CMAKE_CURRENT_LIST_DIR}/blocks.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model_registry.cpp ${PROJECT_SOURCE_DIR}/gguf/tokenizer.cpp
    ${PROJECT_SOURCE_DIR}/gguf/pretok_pixtral.cpp ${PROJECT_SOURCE_DIR}/base/mem_pressure.cpp
    ${PROJECT_SOURCE_DIR}/base/core_layout.cpp
    ${PROJECT_SOURCE_DIR}/base/progress.cpp ${TONA_ROWS_SOURCE})
target_include_directories(tona_model PUBLIC ${PROJECT_SOURCE_DIR})
if(TONA_THREAD_LIB)
    target_link_libraries(tona_model PUBLIC ${TONA_THREAD_LIB})
endif()
# The reference must match ggml bit for bit: no FMA contraction
if(NOT MSVC)
    set_source_files_properties(${PROJECT_SOURCE_DIR}/gguf/quant.cpp ${PROJECT_SOURCE_DIR}/gguf/quant_iq1.cpp
        ${PROJECT_SOURCE_DIR}/gguf/quant_tile.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
tona_unit_test(model_arch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_model_arch.cpp LIBS tona_model)
tona_unit_test(ref_ops SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_ref_ops.cpp LIBS tona_cpu)
tona_unit_test(ref_inkling_ops SOURCES ${CMAKE_CURRENT_LIST_DIR}/inkling/tests/test_ref_inkling_ops.cpp LIBS tona_cpu)
tona_unit_test(qwen35moe SOURCES ${CMAKE_CURRENT_LIST_DIR}/qwen35moe/tests/test_qwen35moe.cpp LIBS tona_cpu)
tona_unit_test(nemotron_h SOURCES ${CMAKE_CURRENT_LIST_DIR}/nemotron_h/tests/test_nemotron_h.cpp LIBS tona_cpu)
tona_unit_test(inkling2_loop SOURCES ${CMAKE_CURRENT_LIST_DIR}/inkling/tests/test_inkling2_loop.cpp LIBS tona_cpu)
tona_unit_test(kolibri1 SOURCES ${CMAKE_CURRENT_LIST_DIR}/kolibri1/tests/test_kolibri1.cpp LIBS tona_cpu)
tona_unit_test(ministral3 SOURCES ${CMAKE_CURRENT_LIST_DIR}/ministral3/tests/test_ministral3.cpp LIBS tona_cpu tona_chat_lib)
tona_unit_test(granite_docling SOURCES ${CMAKE_CURRENT_LIST_DIR}/granite_docling/tests/test_granite_docling.cpp LIBS tona_cpu tona_chat_lib)
tona_unit_test(doclang SOURCES ${CMAKE_CURRENT_LIST_DIR}/granite_docling/tests/test_doclang.cpp LIBS tona_model)
tona_unit_test(nvfp4_round SOURCES ${CMAKE_CURRENT_LIST_DIR}/kolibri1/tests/test_nvfp4_round.cpp LIBS tona_cpu)
tona_unit_test(ple_prefetch SOURCES ${CMAKE_CURRENT_LIST_DIR}/qwen4exp/tests/test_ple_prefetch.cpp)
tona_unit_test(qwen4exp_hparams SOURCES ${CMAKE_CURRENT_LIST_DIR}/qwen4exp/tests/test_qwen4exp_hparams.cpp LIBS tona_model)
tona_unit_test(rope_yarn SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_rope_yarn.cpp ARGS
    ${PROJECT_SOURCE_DIR}/testing/data/yarn_ref.txt)
