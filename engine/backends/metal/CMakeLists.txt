# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Metal backend (Apple silicon), included by engine/CMakeLists.txt with -DTONA_BACKEND_METAL=ON (off by
# default). One static library; tona-server and tona-check link it. The kernels are compiled at build time into
# tona.metallib next to the programs (xcrun metal; needs `xcodebuild -downloadComponent MetalToolchain`).
enable_language(OBJCXX)
add_library(tona_backend_metal STATIC
    arena.mm arena_cold.mm arena_govern.mm arena_purge.mm backend.mm device.mm keepalive.mm matmul.mm mtp_vocab.mm
    profile.mm register.mm weights.mm
    models/qwen4exp/backend.mm models/qwen4exp/pass.mm models/qwen4exp/pass_layers.mm models/qwen4exp/pass_mtp.mm
    models/qwen4exp/runner.mm models/qwen4exp/runner_cold.mm models/qwen4exp/runner_prefill.mm models/qwen4exp/runner_mtp.mm models/qwen4exp/seq.mm
    models/qwen35moe/backend.mm models/qwen35moe/pass.mm models/qwen35moe/pass_attend.mm models/qwen35moe/pass_mtp.mm models/qwen35moe/runner.mm
    models/qwen35moe/runner_mtp.mm models/qwen35moe/runner_slots.mm
    models/nemotron_h/backend.mm models/nemotron_h/pass.mm models/nemotron_h/pass_blocks.mm models/nemotron_h/runner.mm
    models/nemotron_h/dflash.mm models/nemotron_h/lilicorr.mm models/nemotron_h/runner_slots.mm
    models/kolibri1/backend.mm models/kolibri1/pass.mm models/kolibri1/runner.mm
    models/inkling2/backend.mm models/inkling2/dspark.mm models/inkling2/kv_step.mm models/inkling2/pass.mm
    models/inkling2/runner.mm models/inkling2/runner_stop.mm
    models/ministral3/backend.mm models/ministral3/pass.mm models/ministral3/runner.mm
    models/granite_docling/backend.mm models/granite_docling/pass.mm models/granite_docling/runner.mm
    models/granite_docling/vision_metal.mm models/mineru/reader.mm models/mineru/text.mm models/mineru/tower.mm
    vision/encoder_metal.mm)
target_include_directories(tona_backend_metal PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_options(tona_backend_metal PRIVATE -fobjc-arc)
target_link_libraries(tona_backend_metal PUBLIC tona_model tona_mineru_models tona_vision "-framework Metal" "-framework Foundation" "-framework IOKit")
set_property(GLOBAL APPEND PROPERTY TONA_REGISTERED_BACKENDS tona::metal)
set_property(GLOBAL APPEND PROPERTY TONA_BACKEND_LIBS tona_backend_metal)

set(TONA_METAL_KERNELS all.metal params.h models/params_mineru.h decode.metal decode_dot.metal decode_dot_k.metal decode_dot_bolt.metal decode_dot_iq.metal matvec.metal matvec_mma.metal gemm_load.metal gemm_load_iq.metal gemm_moe.metal gemm.metal dequant_f16.metal moe_table.metal ops.metal models/deltanet.metal models/qsa.metal models/qsa_prefill.metal models/qsa_gather.metal moe.metal
    models/ple.metal mtp_pick.metal dense.metal attend_group.metal attend_prefill.metal attend_prefill_f16.metal attend_prefill_g4_k64.metal models/mamba2.metal models/mamba2_ssd.metal models/dflash.metal
    models/lilicorr.metal models/kolibri.metal models/kolibri_attn.metal models/kolibri_prefill.metal models/inkling.metal models/inkling_attend_q.metal models/inkling_kv.metal models/inkling_prefill.metal models/dspark.metal models/ministral3.metal models/ministral3_kv8.metal kv_q8.metal kv_tile.metal attend_group_q8.metal
    models/granite_docling.metal models/granite_docling_vision.metal models/mineru_text.metal models/mineru_tower.metal)
list(TRANSFORM TONA_METAL_KERNELS PREPEND ${CMAKE_CURRENT_SOURCE_DIR}/kernels/)
set(TONA_METAL_GEN ${CMAKE_CURRENT_BINARY_DIR}/metal-gen)
add_custom_command(
    OUTPUT ${TONA_METAL_GEN}/quant_tables.metal
    COMMAND ${CMAKE_COMMAND} -DIN=${PROJECT_SOURCE_DIR}/gguf/quant_tables.h -DOUT=${TONA_METAL_GEN}/quant_tables.metal
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tables.cmake
    DEPENDS ${PROJECT_SOURCE_DIR}/gguf/quant_tables.h ${CMAKE_CURRENT_SOURCE_DIR}/tables.cmake)
add_custom_command(
    OUTPUT ${TONA_METAL_GEN}/quant_tables_iq2xs.metal
    COMMAND ${CMAKE_COMMAND} -DIN=${PROJECT_SOURCE_DIR}/gguf/quant_tables_iq2xs.h
            -DOUT=${TONA_METAL_GEN}/quant_tables_iq2xs.metal -P ${CMAKE_CURRENT_SOURCE_DIR}/tables.cmake
    DEPENDS ${PROJECT_SOURCE_DIR}/gguf/quant_tables_iq2xs.h ${CMAKE_CURRENT_SOURCE_DIR}/tables.cmake)
add_custom_command(
    OUTPUT ${TONA_METAL_GEN}/quant_tables_iq1s.metal
    COMMAND ${CMAKE_COMMAND} -DIN=${PROJECT_SOURCE_DIR}/gguf/quant_tables_iq1s.h
            -DOUT=${TONA_METAL_GEN}/quant_tables_iq1s.metal -P ${CMAKE_CURRENT_SOURCE_DIR}/tables.cmake
    DEPENDS ${PROJECT_SOURCE_DIR}/gguf/quant_tables_iq1s.h ${CMAKE_CURRENT_SOURCE_DIR}/tables.cmake)
# Without fast math, so that every pass width is bit-identical (kernels/all.metal); fast math only as a measurement arm
option(TONA_METAL_FAST_MATH "Compile the Metal kernels with fast math (measurements only; breaks width bit-identity)" OFF)
if(TONA_METAL_FAST_MATH)
    set(TONA_METAL_MATH -ffast-math)
else()
    set(TONA_METAL_MATH -fno-fast-math)
endif()
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/tona.metallib
    COMMAND xcrun metal -std=metal3.2 -O2 ${TONA_METAL_MATH} -I ${TONA_METAL_GEN} -I ${CMAKE_CURRENT_SOURCE_DIR}/kernels
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels/all.metal -o ${CMAKE_BINARY_DIR}/tona.metallib
    DEPENDS ${TONA_METAL_KERNELS} ${TONA_METAL_GEN}/quant_tables.metal ${TONA_METAL_GEN}/quant_tables_iq2xs.metal
            ${TONA_METAL_GEN}/quant_tables_iq1s.metal)
add_custom_target(tona_metallib ALL DEPENDS ${CMAKE_BINARY_DIR}/tona.metallib)
add_dependencies(tona_backend_metal tona_metallib)

# Host parts without a GPU (RoPE table, n-gram rows, indexer cells)
tona_unit_test(metal_host SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_metal_host.cpp LIBS tona_model)
tona_unit_test(gpu_gaps SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gpu_gaps.cpp LIBS tona_model)
tona_unit_test(keepalive SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_keepalive.mm
    ${CMAKE_CURRENT_SOURCE_DIR}/keepalive.mm LIBS tona_model "-framework Metal" "-framework Foundation" "-framework IOKit")
target_compile_options(test_keepalive PRIVATE -fobjc-arc)

add_executable(test_dflash_metal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dflash_metal.cpp)
target_include_directories(test_dflash_metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_dflash_metal PRIVATE tona_cpu tona_backend tona_backend_metal)
set_target_properties(test_dflash_metal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME dflash_metal COMMAND test_dflash_metal)
set_tests_properties(dflash_metal PROPERTIES LABELS gpu)

add_executable(test_kolibri1_metal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kolibri1_metal.cpp)
target_include_directories(test_kolibri1_metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_kolibri1_metal PRIVATE tona_cpu tona_backend tona_backend_metal)
set_target_properties(test_kolibri1_metal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME kolibri1_metal COMMAND test_kolibri1_metal)
set_tests_properties(kolibri1_metal PROPERTIES LABELS gpu)

add_executable(test_ministral3_metal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ministral3_metal.cpp)
target_include_directories(test_ministral3_metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_ministral3_metal PRIVATE tona_cpu tona_backend tona_backend_metal)
set_target_properties(test_ministral3_metal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME ministral3_metal COMMAND test_ministral3_metal)
add_test(NAME ministral3_metal_f16 COMMAND test_ministral3_metal f16)
add_executable(test_ministral3_stop ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ministral3_stop.cpp)
target_include_directories(test_ministral3_stop PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_ministral3_stop PRIVATE tona_cpu tona_backend tona_backend_metal)
set_target_properties(test_ministral3_stop PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME ministral3_stop COMMAND test_ministral3_stop)
set_tests_properties(ministral3_metal ministral3_metal_f16 ministral3_stop PROPERTIES LABELS gpu)

# The stop inside a chunk on the mini Bolt model (the model file is written by tools/make_mini_model.py into the
# build directory by the fixture test)
add_executable(test_bolt_stop ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_bolt_stop.cpp)
target_include_directories(test_bolt_stop PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_bolt_stop PRIVATE tona_cpu tona_backend tona_backend_metal)
set_target_properties(test_bolt_stop PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME bolt_stop_file
         COMMAND python3 ${PROJECT_SOURCE_DIR}/../tools/make_mini_model.py --arch nemotron_h_moe
                 --from-header ${PROJECT_SOURCE_DIR}/../data/mini-models/bolt.header.gguf.xz
                 --out ${CMAKE_CURRENT_BINARY_DIR}/mini-bolt)
add_test(NAME bolt_stop COMMAND test_bolt_stop ${CMAKE_CURRENT_BINARY_DIR}/mini-bolt/mini-bolt.gguf)
set_tests_properties(bolt_stop_file PROPERTIES FIXTURES_SETUP mini_bolt LABELS gpu)
set_tests_properties(bolt_stop PROPERTIES FIXTURES_REQUIRED mini_bolt LABELS gpu)

# A second conversation on the mini Ornith and Bolt models: made on first use, K and V in steps, parked
add_executable(test_slots_metal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_slots_metal.cpp)
target_include_directories(test_slots_metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_slots_metal PRIVATE tona_cpu tona_backend tona_backend_metal)
set_target_properties(test_slots_metal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME ornith_mini_file
         COMMAND python3 ${PROJECT_SOURCE_DIR}/../tools/make_mini_model.py --arch qwen35moe
                 --from-header ${PROJECT_SOURCE_DIR}/../data/mini-models/ornith.header.gguf.xz
                 --out ${CMAKE_CURRENT_BINARY_DIR}/mini-ornith)
add_test(NAME slots_metal COMMAND test_slots_metal ${CMAKE_CURRENT_BINARY_DIR}/mini-ornith/mini-ornith.gguf
                                  ${CMAKE_CURRENT_BINARY_DIR}/mini-bolt/mini-bolt.gguf)
set_tests_properties(ornith_mini_file PROPERTIES FIXTURES_SETUP mini_ornith LABELS gpu)
set_tests_properties(slots_metal PROPERTIES FIXTURES_REQUIRED "mini_ornith;mini_bolt" LABELS gpu)

# The MTP head stashed with a conversation: A, B, A back drafts as A alone, without catching up
add_executable(test_mtp_stash_metal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mtp_stash_metal.cpp)
target_include_directories(test_mtp_stash_metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_mtp_stash_metal PRIVATE tona_cpu tona_backend tona_backend_metal)
set_target_properties(test_mtp_stash_metal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME coder_mini_file
         COMMAND python3 ${PROJECT_SOURCE_DIR}/../tools/make_mini_model.py
                 --from-header ${PROJECT_SOURCE_DIR}/../data/mini-models/coder.header.gguf.xz
                 --out ${CMAKE_CURRENT_BINARY_DIR}/mini-coder)
add_test(NAME mtp_stash_metal
         COMMAND test_mtp_stash_metal ${CMAKE_CURRENT_BINARY_DIR}/mini-ornith/mini-ornith.gguf
                 ${CMAKE_CURRENT_BINARY_DIR}/mini-coder/mini.gguf ${CMAKE_CURRENT_BINARY_DIR}/mini-coder/mini-mtp.gguf)
set_tests_properties(coder_mini_file PROPERTIES FIXTURES_SETUP mini_coder LABELS gpu)
set_tests_properties(mtp_stash_metal PROPERTIES FIXTURES_REQUIRED "mini_ornith;mini_coder" LABELS gpu)

add_executable(test_metal_fp16_audit ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_metal_fp16_audit.mm)
target_include_directories(test_metal_fp16_audit PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_metal_fp16_audit PRIVATE -fobjc-arc)
target_link_libraries(test_metal_fp16_audit PRIVATE tona_backend_metal "-framework Metal" "-framework Foundation")
set_target_properties(test_metal_fp16_audit PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME metal_fp16_audit COMMAND test_metal_fp16_audit)
set_tests_properties(metal_fp16_audit PROPERTIES LABELS gpu)

# The prefill attention of Ministral 3 alone: variants against today's kernel; --bench times them at depth 45K
add_executable(test_attend_prefill_g4 ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_attend_prefill_g4.mm)
target_include_directories(test_attend_prefill_g4 PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_attend_prefill_g4 PRIVATE -fobjc-arc)
target_link_libraries(test_attend_prefill_g4 PRIVATE tona_backend_metal "-framework Metal" "-framework Foundation")
set_target_properties(test_attend_prefill_g4 PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME attend_prefill_g4 COMMAND test_attend_prefill_g4)
set_tests_properties(attend_prefill_g4 PROPERTIES LABELS gpu)

add_executable(test_kv_q8 ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kv_q8.mm)
target_include_directories(test_kv_q8 PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_kv_q8 PRIVATE -fobjc-arc)
target_link_libraries(test_kv_q8 PRIVATE tona_backend_metal "-framework Metal" "-framework Foundation")
set_target_properties(test_kv_q8 PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME kv_q8 COMMAND test_kv_q8)
set_tests_properties(kv_q8 PROPERTIES LABELS gpu)

add_executable(test_qsa_gather ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qsa_gather.mm)
target_include_directories(test_qsa_gather PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_qsa_gather PRIVATE -fobjc-arc)
target_link_libraries(test_qsa_gather PRIVATE tona_backend_metal "-framework Metal" "-framework Foundation")
set_target_properties(test_qsa_gather PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME qsa_gather COMMAND test_qsa_gather)
set_tests_properties(qsa_gather PROPERTIES LABELS gpu)

add_executable(test_ple_ahead ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ple_ahead.mm)
target_include_directories(test_ple_ahead PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_ple_ahead PRIVATE -fobjc-arc)
target_link_libraries(test_ple_ahead PRIVATE tona_backend_metal "-framework Metal" "-framework Foundation")
set_target_properties(test_ple_ahead PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME ple_ahead COMMAND test_ple_ahead)
set_tests_properties(ple_ahead PROPERTIES LABELS gpu)

add_executable(test_inkling2_metal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_inkling2_metal.cpp)
target_include_directories(test_inkling2_metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_inkling2_metal PRIVATE tona_cpu tona_backends)
set_target_properties(test_inkling2_metal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME inkling2_metal COMMAND test_inkling2_metal)
add_executable(test_inkling2_stop ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_inkling2_stop.cpp)
target_include_directories(test_inkling2_stop PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_inkling2_stop PRIVATE tona_cpu tona_backends)
set_target_properties(test_inkling2_stop PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME inkling2_stop COMMAND test_inkling2_stop)
# No int4 run: on the random mini model 15 levels move the logits by a relative 1.4, so top-1 against the oracle cannot
# separate right from wrong; the int4 row is proven by test_ink_kv_row and by NLL on the real model
set_tests_properties(inkling2_metal inkling2_stop PROPERTIES LABELS gpu)

add_executable(test_ink_kv_row ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ink_kv_row.mm)
target_include_directories(test_ink_kv_row PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_ink_kv_row PRIVATE -fobjc-arc)
target_link_libraries(test_ink_kv_row PRIVATE tona_backend_metal "-framework Metal" "-framework Foundation")
set_target_properties(test_ink_kv_row PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME ink_kv_row COMMAND test_ink_kv_row)
set_tests_properties(ink_kv_row PROPERTIES LABELS gpu)

add_executable(test_dspark_metal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dspark_metal.cpp)
target_include_directories(test_dspark_metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_dspark_metal PRIVATE tona_cpu tona_backends)
set_target_properties(test_dspark_metal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME dspark_metal COMMAND test_dspark_metal)
set_tests_properties(dspark_metal PROPERTIES LABELS gpu)

add_executable(test_granite_docling_metal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_granite_docling_metal.cpp)
target_include_directories(test_granite_docling_metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_granite_docling_metal PRIVATE tona_cpu tona_backend tona_backend_metal)
set_target_properties(test_granite_docling_metal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME granite_docling_metal COMMAND test_granite_docling_metal)
set_tests_properties(granite_docling_metal PROPERTIES LABELS gpu)

add_executable(test_qwen4exp_mtp_kv_metal ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_qwen4exp_mtp_kv_metal.cpp)
target_include_directories(test_qwen4exp_mtp_kv_metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_qwen4exp_mtp_kv_metal PRIVATE tona_cpu tona_backend tona_backend_metal)
set_target_properties(test_qwen4exp_mtp_kv_metal PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
add_test(NAME qwen4exp_mtp_kv_metal COMMAND test_qwen4exp_mtp_kv_metal)
set_tests_properties(qwen4exp_mtp_kv_metal PROPERTIES LABELS gpu)

# One page through the page reader on the CPU path and on the GPU: text comparison and stage times; needs the GPU and
# the reader's model files
add_executable(tona-reader-metal tools/tona_reader_metal.cpp)
target_include_directories(tona-reader-metal PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(tona-reader-metal PRIVATE tona_backend tona_backend_metal)
