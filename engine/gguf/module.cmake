# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Tests of the file formats, quantization and the tokenizer (gguf/; the sources are part of tona_model), and the
# cross-check against ggml of the pinned llama.cpp build
add_executable(test_gguf ${CMAKE_CURRENT_LIST_DIR}/tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE tona_model)
add_test(NAME gguf COMMAND test_gguf)
set_tests_properties(gguf PROPERTIES LABELS unit)
tona_unit_test(tokenizer SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_tokenizer.cpp LIBS tona_model)
tona_unit_test(quant SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_quant.cpp LIBS tona_model)
tona_unit_test(quant_tile SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_quant_tile.cpp LIBS tona_model)

# Cross-check against ggml from the pinned llama.cpp build (scripts/build-llamacpp.sh), tests only
set(TONA_LLAMACPP_SRC ${PROJECT_SOURCE_DIR}/../work/src/llama.cpp CACHE PATH "llama.cpp sources")
set(TONA_LLAMACPP_BUILD ${PROJECT_SOURCE_DIR}/../work/build/llama.cpp-vulkan CACHE PATH "llama.cpp build")
if(EXISTS ${TONA_LLAMACPP_BUILD}/bin/libggml-base.so)
    add_executable(test_dequant_ggml ${CMAKE_CURRENT_LIST_DIR}/tests/test_dequant_ggml.cpp)
    target_include_directories(test_dequant_ggml PRIVATE ${TONA_LLAMACPP_SRC}/ggml/include)
    target_link_libraries(test_dequant_ggml PRIVATE tona_model ${TONA_LLAMACPP_BUILD}/bin/libggml-base.so)
    set_target_properties(test_dequant_ggml PROPERTIES BUILD_RPATH ${TONA_LLAMACPP_BUILD}/bin)
    add_test(NAME dequant_ggml COMMAND test_dequant_ggml)
    find_package(Python3 COMPONENTS Interpreter)
    if(EXISTS ${TONA_MODEL} AND Python3_FOUND AND EXISTS ${TONA_LLAMACPP_BUILD}/bin/llama-tokenize)
        add_test(NAME tokenizer_llamacpp COMMAND ${Python3_EXECUTABLE} -I
                 ${PROJECT_SOURCE_DIR}/gguf/tests/tokenizer_vs_llamacpp.py $<TARGET_FILE:tona-tokenize>
                 ${TONA_LLAMACPP_BUILD}/bin/llama-tokenize ${TONA_MODEL}
                 ${PROJECT_SOURCE_DIR}/../bench/corpus/python-stdlib-3.14.txt --fuzz 40)
        set_tests_properties(tokenizer_llamacpp PROPERTIES TIMEOUT 600)
    endif()
    if(EXISTS ${TONA_MODEL})
        add_test(NAME dequant_ggml_model COMMAND test_dequant_ggml)
        set_tests_properties(dequant_ggml_model PROPERTIES ENVIRONMENT TONA_MODEL=${TONA_MODEL})
    endif()
else()
    message(WARNING "llama.cpp build missing, test_dequant_ggml and tokenizer_llamacpp are skipped (scripts/build-llamacpp.sh vulkan)")
endif()
