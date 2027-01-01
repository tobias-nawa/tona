# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Fuzz entries (scripts/fuzz.sh builds the fuzzers with clang; object targets only, so the gates see the files) and
# the tests that need a model file under work/models/ (skipped when it is missing)
# Fuzz entry (scripts/fuzz.sh builds the fuzzer with clang): an object target only, so the gates see the file
add_library(tona_fuzz_api OBJECT EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/fuzz/fuzz_api.cpp)
target_link_libraries(tona_fuzz_api PRIVATE tona_chat_lib)
add_library(tona_fuzz_gguf OBJECT EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/fuzz/fuzz_gguf.cpp)
target_link_libraries(tona_fuzz_gguf PRIVATE tona_model)
# Fuzz entry (scripts/fuzz.sh builds the fuzzer with clang): an object target only, so the gates see the file
add_library(tona_fuzz_minisig OBJECT EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/fuzz/fuzz_minisig.cpp)
target_link_libraries(tona_fuzz_minisig PRIVATE tona_update)

# Fuzz entry for the image decoder (scripts/fuzz.sh)
add_library(tona_fuzz_image OBJECT EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/fuzz/fuzz_image.cpp)
target_link_libraries(tona_fuzz_image PRIVATE tona_vision)

# Fuzz entries for JSON schema automaton, WAV decoder, and checkpoint parser (scripts/fuzz.sh)
add_library(tona_fuzz_schema OBJECT EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/fuzz/fuzz_schema.cpp)
target_link_libraries(tona_fuzz_schema PRIVATE tona_chat_lib)
add_library(tona_fuzz_wav OBJECT EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/fuzz/fuzz_wav.cpp)
target_link_libraries(tona_fuzz_wav PRIVATE tona_audio)
add_library(tona_fuzz_audio OBJECT EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/fuzz/fuzz_audio.cpp)
target_link_libraries(tona_fuzz_audio PRIVATE tona_audio)
add_library(tona_fuzz_checkpoint OBJECT EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/fuzz/fuzz_checkpoint.cpp)
target_link_libraries(tona_fuzz_checkpoint PRIVATE tona_chat_lib tona_core_mem)

if(EXISTS ${TONA_MODEL})
    add_test(NAME model_shapes COMMAND tona-model ${TONA_MODEL})
    add_test(NAME cpu_experts COMMAND test_cpu_experts)
    # jinja2 from the system Python (the toolchain Python does not have it)
    find_program(TONA_SYS_PYTHON python3 PATHS /usr/bin NO_DEFAULT_PATH)
    if(TONA_SYS_PYTHON)
        add_test(NAME chat_vs_jinja COMMAND ${TONA_SYS_PYTHON} -I ${PROJECT_SOURCE_DIR}/server/tests/chat_vs_jinja.py
                 $<TARGET_FILE:tona-chat> ${TONA_MODEL} ${PROJECT_SOURCE_DIR}/testing/data/chat_cases.json)
    endif()
    add_test(NAME chat_tokens COMMAND tona-chat --tokens ${PROJECT_SOURCE_DIR}/testing/data/chat_cases.json
        ${TONA_MODEL})
    set_tests_properties(cpu_experts PROPERTIES ENVIRONMENT TONA_MODEL=${TONA_MODEL})
else()
    # otherwise `just test` is green with few tests and the core paths go unchecked
    message(WARNING "Model missing (${TONA_MODEL}): model_shapes, cpu_experts, chat_vs_jinja, chat_tokens, tokenizer_llamacpp "
                    "and dequant_ggml_model are skipped")
endif()

# Tests with the Bolt file (nemotron_h_moe), if present: the module binds every tensor, the chat format equals the GGUF's
# template byte for byte, the pieces tokenize like the whole text
set(TONA_BOLT_MODEL
    ${PROJECT_SOURCE_DIR}/../work/models/nemotron-bolt-74b-a9b-24gb/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf
    CACHE FILEPATH "Nemotron 3.5 Bolt GGUF for tests")
if(EXISTS ${TONA_BOLT_MODEL})
    find_program(TONA_SYS_PYTHON python3 PATHS /usr/bin NO_DEFAULT_PATH)
    add_test(NAME model_shapes_bolt COMMAND tona-model ${TONA_BOLT_MODEL})
    if(TONA_SYS_PYTHON)
        add_test(NAME chat_vs_jinja_nemotron COMMAND ${TONA_SYS_PYTHON} -I
            ${PROJECT_SOURCE_DIR}/server/tests/chat_vs_jinja.py
                 $<TARGET_FILE:tona-chat> ${TONA_BOLT_MODEL}
                 ${PROJECT_SOURCE_DIR}/testing/data/chat_cases_nemotron.json)
    endif()
    add_test(NAME chat_tokens_nemotron COMMAND tona-chat --model ${TONA_BOLT_MODEL} --tokens
             ${PROJECT_SOURCE_DIR}/testing/data/chat_cases_nemotron.json ${TONA_BOLT_MODEL})
endif()

# Ornith's file: its chat template against ours, byte for byte (the family comes from the model)
set(TONA_ORNITH_MODEL ${PROJECT_SOURCE_DIR}/../work/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf
    CACHE FILEPATH "Ornith model for tests")
if(EXISTS ${TONA_ORNITH_MODEL})
    find_program(TONA_SYS_PYTHON python3 PATHS /usr/bin NO_DEFAULT_PATH)
    if(TONA_SYS_PYTHON)
        add_test(NAME chat_vs_jinja_ornith COMMAND ${TONA_SYS_PYTHON} -I
            ${PROJECT_SOURCE_DIR}/server/tests/chat_vs_jinja.py
                 $<TARGET_FILE:tona-chat> ${TONA_ORNITH_MODEL} ${PROJECT_SOURCE_DIR}/testing/data/chat_cases.json)
    endif()
    add_test(NAME chat_tokens_ornith COMMAND tona-chat --model ${TONA_ORNITH_MODEL} --tokens
             ${PROJECT_SOURCE_DIR}/testing/data/chat_cases.json ${TONA_ORNITH_MODEL})
endif()

# Inkling-2-Mini's file: the tokenizer against ids from the model's own tokenizer.json (gguf/tests/tokenizer_vs_hf.py)
set(TONA_INKLING_MODEL ${PROJECT_SOURCE_DIR}/../work/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
    CACHE FILEPATH "Inkling-2-Mini GGUF for tests")
set(TONA_INKLING_DRAFTER ${PROJECT_SOURCE_DIR}/../work/models/draft/dspark-Inkling-2-Mini-Q8_0.gguf
    CACHE FILEPATH "DSpark drafter of Inkling-2-Mini for tests")
# Built without the file so that CI compiles and lints it; only the test needs the model
add_executable(test_inkling_tokens ${PROJECT_SOURCE_DIR}/gguf/tests/test_inkling_tokens.cpp)
target_include_directories(test_inkling_tokens PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_inkling_tokens PRIVATE tona_model)
if(EXISTS ${TONA_INKLING_MODEL})
    add_test(NAME inkling_tokens COMMAND test_inkling_tokens ${TONA_INKLING_MODEL}
             ${PROJECT_SOURCE_DIR}/testing/data/inkling_tokens.json)
    # The chat format against the GGUF's own template (byte for byte) and the pieces against the whole text
    find_program(TONA_SYS_PYTHON python3 PATHS /usr/bin NO_DEFAULT_PATH)
    if(TONA_SYS_PYTHON)
        add_test(NAME chat_vs_jinja_inkling COMMAND ${TONA_SYS_PYTHON} -I
            ${PROJECT_SOURCE_DIR}/server/tests/chat_vs_jinja.py
                 $<TARGET_FILE:tona-chat> ${TONA_INKLING_MODEL} ${PROJECT_SOURCE_DIR}/testing/data/chat_cases_inkling.json)
    endif()
    add_test(NAME chat_tokens_inkling COMMAND tona-chat --model ${TONA_INKLING_MODEL} --tokens
             ${PROJECT_SOURCE_DIR}/testing/data/chat_cases_inkling.json ${TONA_INKLING_MODEL})
endif()
