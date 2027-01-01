# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# CUDA backend (NVIDIA sm_80, sm_86, sm_89, sm_120), included by engine/CMakeLists.txt with -DTONA_BACKEND_CUDA=ON
# (off by default). One static library; the programs link it through tona_backends (backends/module.cmake).
# Keep the engine's host C++ compile options (warnings, -march, hardening, -ffile-prefix-map, /pathmap, sanitizers)
# for all C++ translation units and test targets in this directory without letting bare host flags leak to nvcc.
get_directory_property(_cuda_parent_opts COMPILE_OPTIONS)
set_directory_properties(PROPERTIES COMPILE_OPTIONS "")
foreach(_opt IN LISTS _cuda_parent_opts)
    if(_opt MATCHES "^\\$<\\$<COMPILE_LANGUAGE:CXX>:")
        add_compile_options("${_opt}")
    elseif(_opt MATCHES "COMPILE_LANGUAGE:(HIP|C)>")
        # Skip C- and HIP-only parent options in the CUDA directory
    elseif(NOT _opt STREQUAL "")
        add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${_opt}>")
    endif()
endforeach()
set(TONA_CUDA_ARCHS "80;86;89;120" CACHE STRING "CUDA SM architectures for tona_backend_cuda")
set(CMAKE_CUDA_ARCHITECTURES ${TONA_CUDA_ARCHS})
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
enable_language(CUDA)
# 12.6: oldest toolkit verified with the CUDA test suite (docs/backends/cuda.md)
find_package(CUDAToolkit 12.6 REQUIRED)

add_library(tona_backend_cuda STATIC
    host_read.cu
    weights.cpp
    vmm/weights_pool.cpp
    vmm/page_pool.cpp
    vmm/slot_pool.cpp
    vmm/kv_pages.cpp
    vmm/seq_pages.cpp
    seq.cpp
    offload/offload.cpp
    mtp.cu
    prefill/prefill.cu
    prefill/prefill_chunk.cu
    prefill/prefill_moe.cu
    prefill/prefill_early.cpp
    prefill/prefill_nll.cu
    prefill/prefill_yield.cpp
    gemm/dense_gemm.cu
    gemm/grouped_experts.cu
    gemm/expert_ring.cpp
    gemm/ikx_gate_up.cu
    gemm/ikx_mixed.cu
    gemm/ikx_relu2.cu
    gemm/ikx_down.cu
    kernels/tu/attn.cu
    kernels/tu/decode_fast.cu
    kernels/tu/dequant_q8_launch.cu
    kernels/tu/deltanet.cu
    kernels/tu/draft_ops.cu
    kernels/tu/flash_attn_tc.cu
    kernels/tu/ik_mix.cu
    kernels/tu/lc_ops.cu
    kernels/tu/matvec_iq.cu
    kernels/tu/matvec_std.cu
    kernels/tu/matvec_wide.cu
    kernels/tu/moe_ops.cu
    kernels/tu/moe_tc_gemm.cu
    kernels/tu/nh_fattn_128.cu
    kernels/tu/nh_ops.cu
    kernels/tu/ops.cu
    kernels/tu/prefill_dequant.cu
    kernels/tu/prefill_ops.cu
    kernels/tu/q4_ops.cu
    kernels/tu/q4_qsa_attn.cu
    kernels/tu/q4_qsa_ops.cu
    models/qwen35moe/runner.cu
    models/qwen35moe/runner_state.cu
    models/qwen35moe/mtp_slots.cpp
    models/qwen35moe/mtp_stash.cpp
    attn_calib.cu
    backend.cpp
    models/qwen35moe/backend.cpp
    models/qwen4exp/q4_weights.cpp
    models/qwen4exp/q4_weights_pool.cpp
    models/qwen4exp/q4_seq.cu
    models/qwen4exp/q4_seq_pages.cpp
    models/qwen4exp/q4_seq_snap.cpp
    models/qwen4exp/q4_seq_promote.cpp
    models/qwen4exp/q4_mtp.cu
    models/qwen4exp/q4_mtp_slots.cu
    models/qwen4exp/q4_mtp_stash.cpp
    models/qwen4exp/q4_runner_stash.cpp
    models/qwen4exp/q4_prefill.cu
    models/qwen4exp/q4_prefill_moe.cu
    models/qwen4exp/q4_prefill_ring.cpp
    models/qwen4exp/q4_prefill_run.cu
    models/qwen4exp/q4_prefill_tail.cu
    models/qwen4exp/q4_prefill_yield.cpp
    models/qwen4exp/q4_prefill_qsa.cu
    models/qwen4exp/q4_runner.cu
    models/qwen4exp/q4_runner_state.cu
    models/qwen4exp/q4_runner_slots.cpp
    models/qwen4exp/q4_runner_moe.cu
    models/qwen4exp/q4_backend.cpp
    models/nemotron_h/nh_weights.cpp
    models/nemotron_h/nh_weights_pool.cpp
    models/nemotron_h/nh_seq.cu
    models/nemotron_h/nh_seq_pages.cpp
    models/nemotron_h/nh_seq_prefetch.cpp
    models/nemotron_h/nh_prefill.cu
    models/nemotron_h/nh_prefill_moe.cu
    models/nemotron_h/nh_prefill_yield.cpp
    models/nemotron_h/nh_runner.cu
    models/nemotron_h/nh_runner_state.cu
    models/nemotron_h/nh_backend.cu
    models/nemotron_h/nh_draft.cu
    models/nemotron_h/nh_draft_pass.cu
    models/nemotron_h/lilicorr.cu
    models/inkling2/ik_forward.cu
    models/inkling2/ik_visit.cu
    models/inkling2/ik_state.cu
    models/inkling2/ik_region.cu
    models/inkling2/ik_make_plan.cpp
    models/inkling2/ik_prefill.cu
    models/inkling2/ik_host_ring.cu
    models/inkling2/ik_host_probe.cu
    models/inkling2/ik_draft.cu
    models/inkling2/ik_backend.cu
    models/kolibri1/weights.cpp
    models/kolibri1/offload.cpp
    models/kolibri1/state.cpp
    models/kolibri1/prefill.cu
    models/kolibri1/runner.cu
    models/kolibri1/runner_slots.cpp
    models/kolibri1/backend.cu
    kv/kv_pieces.cpp
    models/ministral3/forward.cu
    models/ministral3/forward_kv.cu
    models/ministral3/backend.cu
    models/granite_docling/vision.cu
    vision/encoder_cuda.cu
    models/granite_docling/forward.cu
    models/granite_docling/forward_vision.cu
    models/granite_docling/backend.cu
    models/qwen3_embed/embedder.cu
    pin/host_exps_tier.cpp
    models/mineru/tower.cu
    models/mineru/text.cu
    register.cpp)
# --fmad=false: a multiply and an add stay two roundings, as in the CPU reference; the kernels write fmaf where the
# reference has std::fma
set_source_files_properties(models/qwen3_embed/embedder.cu PROPERTIES COMPILE_OPTIONS --fmad=false)
target_include_directories(tona_backend_cuda PUBLIC ${PROJECT_SOURCE_DIR})
# Release builds link the CUDA runtime statically (no cudart shared library or DLL to ship; EULA Attachment A lists
# cudart_static.lib and libcudart_static.a)
if(TONA_RELEASE)
    set(TONA_CUDART CUDA::cudart_static)
else()
    set(TONA_CUDART CUDA::cudart)
endif()
target_link_libraries(tona_backend_cuda PUBLIC tona_backend tona_model tona_cpu tona_qwen3_embed tona_vision
                      tona_mineru_models ${TONA_CUDART})
target_compile_definitions(tona_backend_cuda PRIVATE TONA_CUDA_BACKEND_TU=1)
set_property(GLOBAL APPEND PROPERTY TONA_REGISTERED_BACKENDS tona::cuda)
set_property(GLOBAL APPEND PROPERTY TONA_BACKEND_LIBS tona_backend_cuda)
set_target_properties(tona_backend_cuda PROPERTIES
    CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}"
    CUDA_SEPARABLE_COMPILATION OFF)
# Host compiler flags of the CUDA sources: GCC/Clang warnings on Linux; MSVC with the engine's source and preprocessor
# switches on Windows (docs/use/windows.md). The directory options above are scoped to CXX so host flags stay away from nvcc.
if(MSVC)
    target_compile_options(tona_backend_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=/W3,/utf-8,/bigobj,/Zc:preprocessor,/D_CRT_SECURE_NO_WARNINGS>)
else()
    target_compile_options(tona_backend_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=-Wall,-Wextra,-fPIC>)
endif()

# One page through the page reader on the CPU path and on the card: text comparison and stage times; needs the GPU and
# the reader's model files
add_executable(tona-reader-cuda tools/tona_reader_cuda.cu)
target_include_directories(tona-reader-cuda PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(tona-reader-cuda PRIVATE tona_backend_cuda)
set_target_properties(tona-reader-cuda PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")

# Time of the decode attention over split count, context and width (the data of the split model)
add_executable(tona-attn-sweep tools/attn_sweep.cu)
target_link_libraries(tona-attn-sweep PRIVATE tona_backend_cuda)
set_target_properties(tona-attn-sweep PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")

# LiLiCorr scorer against ref::LiLiCorr (F32 + NVFP4 weights, ties, NaN logits); needs the GPU, no model file
add_executable(test_cuda_lilicorr tests/test_cuda_lilicorr.cu)
target_include_directories(test_cuda_lilicorr PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_lilicorr PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_lilicorr PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_lilicorr COMMAND test_cuda_lilicorr)
set_tests_properties(cuda_lilicorr PROPERTIES LABELS gpu)

# Tensor-Core and multi-row matvecs against the kernels they replace, bit for bit; needs the GPU, no model file
add_executable(test_cuda_matvec tests/test_cuda_matvec.cu)
target_link_libraries(test_cuda_matvec PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_matvec PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_matvec COMMAND test_cuda_matvec)
# Q8_0 matrix products of the reader's text model against a CPU product; needs the GPU, no model file
add_executable(test_cuda_reader_q8 tests/reader/test_cuda_reader_q8.cu)
target_include_directories(test_cuda_reader_q8 PRIVATE ${PROJECT_SOURCE_DIR})
set_target_properties(test_cuda_reader_q8 PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_reader_q8 COMMAND test_cuda_reader_q8)
set_tests_properties(cuda_reader_q8 PROPERTIES LABELS gpu)
add_executable(test_cuda_reader_text tests/reader/test_cuda_reader_text.cu)
target_include_directories(test_cuda_reader_text PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_reader_text PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_reader_text PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_reader_text COMMAND test_cuda_reader_text)
set_tests_properties(cuda_reader_text PROPERTIES LABELS gpu)
add_executable(test_cuda_reader_tower tests/reader/test_cuda_reader_tower.cu)
target_include_directories(test_cuda_reader_tower PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_reader_tower PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_reader_tower PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_reader_tower COMMAND test_cuda_reader_tower)
set_tests_properties(cuda_reader_tower PROPERTIES LABELS gpu)
add_executable(test_cuda_deltanet tests/test_cuda_deltanet.cu)
target_link_libraries(test_cuda_deltanet PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_deltanet PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_deltanet COMMAND test_cuda_deltanet)
add_executable(test_cuda_mamba_ssd tests/scan/test_cuda_mamba_ssd.cu)
target_link_libraries(test_cuda_mamba_ssd PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_mamba_ssd PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_mamba_ssd COMMAND test_cuda_mamba_ssd)

# Types of the grouped expert call follow the layer they belong to (no device needed)
add_executable(test_cuda_moe_tc_types tests/test_cuda_moe_tc_types.cu)
target_include_directories(test_cuda_moe_tc_types PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_moe_tc_types PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_moe_tc_types PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_moe_tc_types COMMAND test_cuda_moe_tc_types)
set_tests_properties(cuda_matvec PROPERTIES LABELS gpu)
set_tests_properties(cuda_deltanet PROPERTIES LABELS gpu)

# The own tensor-core GEMMs of the prefill (dense matrices and grouped experts) against a host computation; need the GPU
foreach(t ik_gemm ik_ring ik_expert_gemm)
    add_executable(test_cuda_${t} tests/inkling/test_cuda_${t}.cu)
    target_include_directories(test_cuda_${t} PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_cuda_${t} PRIVATE tona_backend_cuda)
    set_target_properties(test_cuda_${t} PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
    add_test(NAME cuda_${t} COMMAND test_cuda_${t})
    set_tests_properties(cuda_${t} PROPERTIES LABELS gpu)
endforeach()
foreach(t dense_gemm kv_split kv_split_q4 kv_int8 kv_int8_state)
    add_executable(test_cuda_${t} tests/test_cuda_${t}.cu)
    target_include_directories(test_cuda_${t} PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_cuda_${t} PRIVATE tona_backend_cuda)
    set_target_properties(test_cuda_${t} PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
    add_test(NAME cuda_${t} COMMAND test_cuda_${t})
    set_tests_properties(cuda_${t} PROPERTIES LABELS gpu)
endforeach()

# The host-expert ring on the mini Inkling model: forced host experts, a non-identity expert order, ring off against
# on (the model file is written by tools/make_mini_model.py into the build directory by the fixture test)
add_executable(test_cuda_ik_ring_model tests/inkling/test_cuda_ik_ring_model.cpp)
target_include_directories(test_cuda_ik_ring_model PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_ik_ring_model PRIVATE tona_backend_cuda)
add_test(NAME cuda_ik_ring_model_file
         COMMAND python3 ${PROJECT_SOURCE_DIR}/../tools/make_mini_model.py
                 --from-header ${PROJECT_SOURCE_DIR}/../data/mini-models/inkling.header.gguf.xz
                 --out ${CMAKE_CURRENT_BINARY_DIR}/mini-inkling)
set(RING_MODEL_FILE ${CMAKE_CURRENT_BINARY_DIR}/mini-inkling/mini-inkling.gguf)
add_test(NAME cuda_ik_ring_model_off COMMAND test_cuda_ik_ring_model run ${RING_MODEL_FILE} ring_model_off.f32)
add_test(NAME cuda_ik_ring_model_on COMMAND test_cuda_ik_ring_model run ${RING_MODEL_FILE} ring_model_on.f32)
add_test(NAME cuda_ik_ring_model COMMAND test_cuda_ik_ring_model compare ring_model_off.f32 ring_model_on.f32)
set_tests_properties(cuda_ik_ring_model_file PROPERTIES FIXTURES_SETUP mini_inkling LABELS gpu)
set_tests_properties(cuda_ik_ring_model_off PROPERTIES FIXTURES_REQUIRED mini_inkling LABELS gpu RESOURCE_LOCK ring_model
                     ENVIRONMENT TONA_IK_HOST_RING=0 FAIL_REGULAR_EXPRESSION "ik host ring:")
# The ring must start, with the width it takes and the expert tensors it covers (the log line of ik_host_ring.cu)
set_tests_properties(cuda_ik_ring_model_on PROPERTIES FIXTURES_REQUIRED mini_inkling LABELS gpu RESOURCE_LOCK ring_model
                     ENVIRONMENT TONA_IK_HOST_RING=1
                     PASS_REGULAR_EXPRESSION "ik host ring: .* from [0-9]+ tokens.*covers [0-9]+ of [0-9]+ expert tensors")
set_tests_properties(cuda_ik_ring_model PROPERTIES DEPENDS "cuda_ik_ring_model_off;cuda_ik_ring_model_on" LABELS gpu
                     RESOURCE_LOCK ring_model)

# Two conversations in the caches of Inkling on the mini model (the proof is shared with the HIP backend)
add_executable(test_cuda_inkling_slots tests/slots/test_cuda_inkling_slots.cpp)
target_include_directories(test_cuda_inkling_slots PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_inkling_slots PRIVATE tona_backend_cuda)
add_test(NAME cuda_inkling_slots COMMAND test_cuda_inkling_slots ${RING_MODEL_FILE})
set_tests_properties(cuda_inkling_slots PROPERTIES FIXTURES_REQUIRED mini_inkling LABELS gpu RESOURCE_LOCK ring_model
                     ENVIRONMENT "TONA_IK_HOST_RING=0")

# Inkling short convolution against the CPU reference and across call widths; needs the GPU, no model file
add_executable(test_cuda_ik_conv tests/inkling/test_cuda_ik_conv.cu)
target_link_libraries(test_cuda_ik_conv PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_ik_conv PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_ik_conv COMMAND test_cuda_ik_conv)
set_tests_properties(cuda_ik_conv PROPERTIES LABELS gpu)

# Inkling attention kernels (clips, windowed and global attention with sink) against the CPU reference; needs the GPU
add_executable(bench_cuda_ik_attn tests/inkling/bench_cuda_ik_attn.cu)
target_link_libraries(bench_cuda_ik_attn PRIVATE tona_backend_cuda)
set_target_properties(bench_cuda_ik_attn PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_executable(test_cuda_ik_attn tests/inkling/test_cuda_ik_attn.cu)
target_include_directories(test_cuda_ik_attn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/inkling)
target_link_libraries(test_cuda_ik_attn PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_ik_attn PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_ik_attn COMMAND test_cuda_ik_attn)
set_tests_properties(cuda_ik_attn PROPERTIES LABELS gpu)
add_executable(test_cuda_ik_tile tests/inkling/test_cuda_ik_tile.cu)
target_link_libraries(test_cuda_ik_tile PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_ik_tile PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_ik_tile COMMAND test_cuda_ik_tile)
set_tests_properties(cuda_ik_tile PROPERTIES LABELS gpu)
add_executable(test_cuda_lend_ministral3 tests/lend/test_cuda_lend_ministral3.cu)
target_include_directories(test_cuda_lend_ministral3 PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_lend_ministral3 PRIVATE tona_backend_cuda tona_model)
set_target_properties(test_cuda_lend_ministral3 PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_lend_ministral3 COMMAND test_cuda_lend_ministral3)
set_tests_properties(cuda_lend_ministral3 PROPERTIES LABELS gpu)
add_executable(test_cuda_lend_kolibri tests/lend/test_cuda_lend_kolibri.cu)
target_include_directories(test_cuda_lend_kolibri PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_lend_kolibri PRIVATE tona_backend_cuda tona_model)
set_target_properties(test_cuda_lend_kolibri PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_lend_kolibri COMMAND test_cuda_lend_kolibri)
set_tests_properties(cuda_lend_kolibri PROPERTIES LABELS gpu)
add_executable(test_cuda_lend_inkling tests/lend/test_cuda_lend_inkling.cu)
target_include_directories(test_cuda_lend_inkling PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_lend_inkling PRIVATE tona_backend_cuda tona_model)
set_target_properties(test_cuda_lend_inkling PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_lend_inkling COMMAND test_cuda_lend_inkling)
set_tests_properties(cuda_lend_inkling PROPERTIES LABELS gpu)
add_executable(test_cuda_ministral3_kv8 tests/test_cuda_ministral3_kv8.cu)
target_link_libraries(test_cuda_ministral3_kv8 PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_ministral3_kv8 PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_ministral3_kv8 COMMAND test_cuda_ministral3_kv8)
set_tests_properties(cuda_ministral3_kv8 PROPERTIES LABELS gpu)
add_executable(test_cuda_ministral3_slots tests/slots/test_cuda_ministral3_slots.cpp)
target_link_libraries(test_cuda_ministral3_slots PRIVATE tona_backend_cuda)
add_test(NAME cuda_ministral3_slots COMMAND test_cuda_ministral3_slots)
set_tests_properties(cuda_ministral3_slots PROPERTIES LABELS gpu)

# Inkling depth attention and loop controller against the CPU reference; needs the GPU, no model file
add_executable(test_cuda_ik_mix tests/inkling/test_cuda_ik_mix.cu)
target_link_libraries(test_cuda_ik_mix PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_ik_mix PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_ik_mix COMMAND test_cuda_ik_mix)
set_tests_properties(cuda_ik_mix PROPERTIES LABELS gpu)

# Weight types of the Inkling file on the GPU against the CPU dequantization; needs the GPU, no model file
add_executable(test_cuda_ik_quant tests/inkling/test_cuda_ik_quant.cu)
target_include_directories(test_cuda_ik_quant PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_ik_quant PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_ik_quant PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_ik_quant COMMAND test_cuda_ik_quant)
set_tests_properties(cuda_ik_quant PROPERTIES LABELS gpu)

# Inkling MoE: router, SITU and the expert block with the weight types of the file; needs the GPU, no model file
add_executable(test_cuda_ik_moe tests/inkling/test_cuda_ik_moe.cu)
target_include_directories(test_cuda_ik_moe PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests/inkling)
target_link_libraries(test_cuda_ik_moe PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_ik_moe PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_ik_moe COMMAND test_cuda_ik_moe)
set_tests_properties(cuda_ik_moe PROPERTIES LABELS gpu)

# Inkling RMS norm and LM head with soft cap against the CPU reference; needs the GPU, no model file
add_executable(test_cuda_ik_head tests/inkling/test_cuda_ik_head.cu)
target_include_directories(test_cuda_ik_head PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_ik_head PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_ik_head PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_ik_head COMMAND test_cuda_ik_head)
set_tests_properties(cuda_ik_head PROPERTIES LABELS gpu)

# Inkling forward on CUDA: logits and traces in the formats of tona-logits-dump, for the comparison with the oracle
add_executable(tona-ik-dump tools/tona_ik_dump.cu)
target_include_directories(tona-ik-dump PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(tona-ik-dump PRIVATE tona_backend_cuda)
set_target_properties(tona-ik-dump PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")

# Each CUDA kernel of the Qwen3 embedder against its CPU primitive; needs a CUDA GPU
add_executable(test_qwen3_embed_cuda tests/test_qwen3_embed_cuda.cu)
target_include_directories(test_qwen3_embed_cuda PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_qwen3_embed_cuda PRIVATE tona_backend_cuda)
set_target_properties(test_qwen3_embed_cuda PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
if(MSVC)
    target_compile_options(test_qwen3_embed_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
else()
    target_compile_options(test_qwen3_embed_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;-Xcompiler=-ffp-contract=off>)
endif()
add_test(NAME qwen3_embed_cuda COMMAND test_qwen3_embed_cuda)
set_tests_properties(qwen3_embed_cuda PROPERTIES LABELS gpu)

# Granite Docling V2 (500M and 2B shapes) CUDA forward + SigLIP2 vision + DeepStack vs CPU oracle; needs a CUDA GPU
add_executable(test_cuda_granite_docling tests/test_cuda_granite_docling.cu)
target_include_directories(test_cuda_granite_docling PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_granite_docling PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_granite_docling PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_granite_docling COMMAND test_cuda_granite_docling)
set_tests_properties(cuda_granite_docling PROPERTIES LABELS gpu)

# Tower encoder of the images against the CPU reference on a tiny hand-written tower; needs the GPU, no model file.
# tona-vision-cuda compares it on a real mmproj file and one picture.
add_executable(tona-vision-cuda tools/tona_vision_cuda.cu)
target_link_libraries(tona-vision-cuda PRIVATE tona_backend_cuda)
set_target_properties(tona-vision-cuda PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_executable(test_cuda_vision tests/test_cuda_vision.cu)
target_link_libraries(test_cuda_vision PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_vision PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_vision COMMAND test_cuda_vision)
set_tests_properties(cuda_vision PROPERTIES LABELS gpu)
