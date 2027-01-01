# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Model layer (models/), file formats (gguf/) and the platform utilities (base/) in one library, tona_model; included by
# engine/CMakeLists.txt. Each model architecture lives in its own <arch>/module.cmake and registers its ModelDescriptor,
# CPU oracle, and chat format via generated register_all.cpp files.
set(TONA_MODEL_MODULES "")
set(TONA_MODEL_SOURCES "")
set(TONA_MODEL_REF_SOURCES "")
set(TONA_MODEL_CHAT_SOURCES "")

foreach(m IN ITEMS qwen4exp qwen35moe nemotron_h inkling kolibri1 ministral3 granite_docling)
    include(${CMAKE_CURRENT_LIST_DIR}/${m}/module.cmake)
endforeach()

include(${CMAKE_CURRENT_LIST_DIR}/mineru/pipeline.cmake)

set(TONA_MODEL_REGISTER_DECLS "")
set(TONA_MODEL_REGISTER_CALLS "")
foreach(m IN LISTS TONA_MODEL_MODULES)
    string(APPEND TONA_MODEL_REGISTER_DECLS "namespace tona::models::${m} {\nvoid register_model();\n}\n")
    string(APPEND TONA_MODEL_REGISTER_CALLS "    models::${m}::register_model();\n")
endforeach()
configure_file(${CMAKE_CURRENT_LIST_DIR}/register_all.cpp.in ${CMAKE_BINARY_DIR}/models_register_all.cpp @ONLY)

add_library(tona_model ${PROJECT_SOURCE_DIR}/gguf/gguf.cpp ${PROJECT_SOURCE_DIR}/gguf/quant.cpp
    ${PROJECT_SOURCE_DIR}/gguf/quant_iq1.cpp ${PROJECT_SOURCE_DIR}/gguf/quant_tile.cpp
    ${TONA_MODEL_SOURCES}
    ${CMAKE_CURRENT_LIST_DIR}/arch.cpp ${CMAKE_CURRENT_LIST_DIR}/binder.cpp ${CMAKE_CURRENT_LIST_DIR}/blocks.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model_registry.cpp ${CMAKE_BINARY_DIR}/models_register_all.cpp
    ${PROJECT_SOURCE_DIR}/gguf/tokenizer.cpp
    ${PROJECT_SOURCE_DIR}/gguf/pretok_pixtral.cpp ${PROJECT_SOURCE_DIR}/base/mem_pressure.cpp
    ${PROJECT_SOURCE_DIR}/base/core_layout.cpp
    ${PROJECT_SOURCE_DIR}/base/progress.cpp ${TONA_ROWS_SOURCE})
target_include_directories(tona_model PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_model PUBLIC tona_base_host_mem)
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
tona_unit_test(kv_int8 SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_int8.cpp)
tona_unit_test(kv_packed SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_packed.cpp)
tona_unit_test(kv_choice SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_choice.cpp LIBS tona_model)
tona_unit_test(rope_yarn SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_rope_yarn.cpp ARGS
    ${PROJECT_SOURCE_DIR}/testing/data/yarn_ref.txt)
