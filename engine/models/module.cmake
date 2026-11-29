# Model layer (models/), file formats (gguf/) and the platform utilities (base/) in one library, tona_model; included by
# engine/CMakeLists.txt. Paths: ${CMAKE_CURRENT_LIST_DIR} is this module, ${PROJECT_SOURCE_DIR} is engine/.
add_library(tona_model ${PROJECT_SOURCE_DIR}/gguf/gguf.cpp ${PROJECT_SOURCE_DIR}/gguf/quant.cpp
    ${PROJECT_SOURCE_DIR}/gguf/quant_tile.cpp ${CMAKE_CURRENT_LIST_DIR}/qwen4exp/qwen4exp.cpp
    ${CMAKE_CURRENT_LIST_DIR}/qwen35moe/qwen35moe.cpp ${CMAKE_CURRENT_LIST_DIR}/nemotron_h/nemotron_h_moe.cpp
    ${CMAKE_CURRENT_LIST_DIR}/arch.cpp ${CMAKE_CURRENT_LIST_DIR}/binder.cpp ${CMAKE_CURRENT_LIST_DIR}/blocks.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model_registry.cpp ${PROJECT_SOURCE_DIR}/gguf/tokenizer.cpp
    ${PROJECT_SOURCE_DIR}/gguf/pretok_pixtral.cpp ${PROJECT_SOURCE_DIR}/base/progress.cpp ${TONA_ROWS_SOURCE})
target_include_directories(tona_model PUBLIC ${PROJECT_SOURCE_DIR})
# The reference must match ggml bit for bit: no FMA contraction
if(NOT MSVC)
    set_source_files_properties(${PROJECT_SOURCE_DIR}/gguf/quant.cpp ${PROJECT_SOURCE_DIR}/gguf/quant_tile.cpp
        PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
tona_unit_test(model_arch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_model_arch.cpp LIBS tona_model)
tona_unit_test(ref_ops SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_ref_ops.cpp LIBS tona_cpu)
tona_unit_test(qwen35moe SOURCES ${CMAKE_CURRENT_LIST_DIR}/qwen35moe/tests/test_qwen35moe.cpp LIBS tona_cpu)
tona_unit_test(nemotron_h SOURCES ${CMAKE_CURRENT_LIST_DIR}/nemotron_h/tests/test_nemotron_h.cpp LIBS tona_cpu)
tona_unit_test(lilicorr
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/nemotron_h/tests/test_lilicorr.cpp
               ${PROJECT_SOURCE_DIR}/server/drafter_factory.cpp ${PROJECT_SOURCE_DIR}/server/generator.cpp
               ${PROJECT_SOURCE_DIR}/server/prefill.cpp
                       ${PROJECT_SOURCE_DIR}/server/prefill_warm.cpp ${PROJECT_SOURCE_DIR}/server/prompt_cache.cpp
                       ${PROJECT_SOURCE_DIR}/server/checkpoint_file.cpp ${PROJECT_SOURCE_DIR}/server/draft.cpp
                       ${PROJECT_SOURCE_DIR}/server/verify.cpp ${PROJECT_SOURCE_DIR}/server/sampling.cpp
                       ${PROJECT_SOURCE_DIR}/server/suffix.cpp
               LIBS tona_cpu tona_chat_lib)
# When ROCm is active, TONA_SERVER_SOURCES (including server/verify.cpp with #pragma omp) are compiled as HIP
target_link_options(test_lilicorr PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(ple_prefetch SOURCES ${CMAKE_CURRENT_LIST_DIR}/qwen4exp/tests/test_ple_prefetch.cpp)
tona_unit_test(rope_yarn SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_rope_yarn.cpp ARGS
    ${PROJECT_SOURCE_DIR}/testing/data/yarn_ref.txt)
tona_unit_test(route_policy SOURCES ${CMAKE_CURRENT_LIST_DIR}/nemotron_h/tests/test_route_policy.cpp ARGS
    ${PROJECT_SOURCE_DIR}/testing/data/route_ref.txt)
