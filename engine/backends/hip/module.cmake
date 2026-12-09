# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# HIP backend (backends/hip/): the library tona_gpu, its tools (tona-hip-*) and GPU tests. Only with the toolchain
# active (source toolchain/env.sh). The programs that link it are in apps/module.cmake.
if(TONA_USE_HIP)
    set(CMAKE_HIP_COMPILER $ENV{TONA_HIPCXX})
    set(CMAKE_HIP_ARCHITECTURES ${TONA_HIP_ARCHS})
    if(WIN32)
        set(CMAKE_HIP_STANDARD 20)
    else()
        set(CMAKE_HIP_STANDARD 23)
    endif()
    list(APPEND CMAKE_PREFIX_PATH $ENV{ROCM_PATH})
    enable_language(HIP)
    if(COMMAND tona_harden_hip_runtime)
        tona_harden_hip_runtime()
    endif()
    # Fedora's /usr/include/hip (7.1) must never be picked up
    set(TONA_HIP_ISYSTEM -isystem $ENV{ROCM_PATH}/include)
    add_library(tona_gpu ${CMAKE_CURRENT_LIST_DIR}/kernels/matvec/matvec.hip ${CMAKE_CURRENT_LIST_DIR}/kernels/ops.hip
        ${CMAKE_CURRENT_LIST_DIR}/kernels/forward.hip ${CMAKE_CURRENT_LIST_DIR}/kernels/forward_moe.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/kernel.hip ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/kernel_512.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/kernel.hip ${CMAKE_CURRENT_LIST_DIR}/kernels/mega_weight_kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/kernels/gemm/gemm_f16.hip ${CMAKE_CURRENT_LIST_DIR}/kernels/gemm/gemm_q.hip
        ${CMAKE_CURRENT_LIST_DIR}/kernels/gemm/gemm_fp8.hip ${CMAKE_CURRENT_LIST_DIR}/kernels/gemm/gemm_dequant.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/attend.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/attend_tile.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/ctl_fused.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/decode_fused.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/dspark_kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/dspark.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/moe_kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/moe.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/weights.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/forward.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/decode.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/expert_mv.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/visit.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/inkling/backend.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/ministral3/kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/ministral3/decode_kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/ministral3/prefill_fattn.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/ministral3/forward.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/ministral3/backend.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/granite_docling/kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/granite_docling/decode_kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/granite_docling/prefill_fattn.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/granite_docling/vision_hip.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/granite_docling/forward.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/granite_docling/forward_vision.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/granite_docling/backend.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/inkling/gemm_dequant_inkling.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/inkling/gemm_q_inkling.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/gemm_dequant_bolt.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/gemm_q_bolt.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_hc.hip ${CMAKE_CURRENT_LIST_DIR}/kernels/prefill_res.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_dn.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_dn_wy.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_qsa.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_topk.hip ${CMAKE_CURRENT_LIST_DIR}/kernels/prefill_attn.hip
        ${CMAKE_CURRENT_LIST_DIR}/kernels/prefill_fattn.hip ${CMAKE_CURRENT_LIST_DIR}/kernels/prefill_moe.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/prefill_route_sig.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_ple.hip ${CMAKE_CURRENT_LIST_DIR}/kernels/prefill_head.hip
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_dump.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_launch.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_plan.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_entry.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_run.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill/yield.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_dense.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_layer.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_residual.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_mtp.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/prefill_layer.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/prefill_mtp.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_moe_run.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_mtp.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_alloc.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/alloc_trace.cpp
        ${CMAKE_CURRENT_LIST_DIR}/platform/trace_path.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/kfd_smi.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/kv_vmm.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_kv_dyn.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_seq.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_init.cpp
        ${CMAKE_CURRENT_LIST_DIR}/platform/cu_mask.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/pcie_link.cpp
        ${CMAKE_CURRENT_LIST_DIR}/platform/gtt.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_build_ops.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_build_bufs.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_build_slots.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_extra.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_elastic.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_vram.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/layer.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/moe.cpp ${PROJECT_SOURCE_DIR}/core/spec/mtp_scorer.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/mtp.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/mtp_dyn.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_mtp_dyn.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/draft.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_build.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/program.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/buffers.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/program.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/buffers.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/layers.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/moe.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/mtp.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/residual.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_upload.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_select.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_select_cpu.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_experts.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_prefetch.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_serve.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_tap.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/evict_counter.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_abort.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/mega_mtp.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_state.cpp
        ${CMAKE_CURRENT_LIST_DIR}/platform/guarded_copy.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/clock_hold.cpp
        ${CMAKE_CURRENT_LIST_DIR}/register.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/device_probe.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/runtime/mega_dump.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_launch.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_plan.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_entry.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_run.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill/yield.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_dense.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_layer.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_residual.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/prefill_mtp.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/prefill_layer.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/prefill_mtp.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_moe_run.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/prefill_mtp.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_alloc.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/alloc_trace.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/kv_vmm.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_kv_dyn.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_seq.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_init.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/cu_mask.cpp
        ${CMAKE_CURRENT_LIST_DIR}/platform/pcie_link.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/gtt.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_build_ops.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_build_bufs.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_build_slots.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_extra.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_elastic.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_vram.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/layer.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/moe.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/mtp.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/mtp_dyn.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_mtp_dyn.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/draft.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_build.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/program.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/buffers.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/program.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/buffers.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/layers.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/moe.cpp ${CMAKE_CURRENT_LIST_DIR}/models/qwen35moe/mtp.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/residual.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_upload.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_select.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_select_cpu.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_experts.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_prefetch.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_serve.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_tap.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/evict_counter.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_abort.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/qwen4exp/mega_mtp.cpp ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_state.cpp
        ${CMAKE_CURRENT_LIST_DIR}/platform/guarded_copy.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/clock_hold.cpp
        ${CMAKE_CURRENT_LIST_DIR}/register.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/device_probe.cpp PROPERTIES LANGUAGE
        HIP)
    # Bolt (nemotron_h_moe): Mamba-2 prefill kernels and the layer state
    target_sources(tona_gpu PRIVATE ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/prefill_mamba.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/prefill_mamba_ssd.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/state.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/state.cpp PROPERTIES LANGUAGE HIP)
    # Bolt (nemotron_h_moe): latent MoE block and its prefill kernels
    target_sources(tona_gpu PRIVATE ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/prefill_moe_latent.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/moe_prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/moe.cpp)
    # Bolt (nemotron_h_moe): the architecture module (program, blocks, kernel unit, prefill sequence, DFlash/LiLiCorr)
    target_sources(tona_gpu PRIVATE ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/kernel.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/draft_kernel.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/prefill_kvstore.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/program.cpp ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/blocks.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/buffers.cpp ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/draft.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/prefill_layer.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/lilicorr_gpu.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/lilicorr_gpu_kernels.hip)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/program.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/blocks.cpp ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/buffers.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/draft.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/prefill_layer.cpp
        ${CMAKE_CURRENT_LIST_DIR}/runtime/lilicorr_gpu.cpp PROPERTIES LANGUAGE HIP)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/moe_prefill.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/nemotron_h/moe.cpp PROPERTIES LANGUAGE HIP)
    # Kolibri 1.1 (kolibri1): sandwich norms, sliding-window ring, NVFP4 sparse attention, raw-logit sigmoid MoE
    target_sources(tona_gpu PRIVATE ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/kernel.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/prefill_kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/prefill_attn_wmma.hip
        ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/program.cpp ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/buffers.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/layers.cpp ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/moe.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/prefill_layer.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/program.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/buffers.cpp ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/layers.cpp
        ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/moe.cpp ${CMAKE_CURRENT_LIST_DIR}/models/kolibri1/prefill_layer.cpp
        PROPERTIES LANGUAGE HIP)
    # The architectures this backend serves: one register.cpp per model module, called by the generated
    # register_models() (runtime/arch_registry.h)
    set(TONA_HIP_MODELS qwen4exp qwen35moe nemotron_h kolibri1)
    set(TONA_HIP_MODEL_DECLS "")
    set(TONA_HIP_MODEL_CALLS "")
    foreach(m IN LISTS TONA_HIP_MODELS)
        string(APPEND TONA_HIP_MODEL_DECLS "void register_${m}();\n")
        string(APPEND TONA_HIP_MODEL_CALLS "    register_${m}();\n")
        target_sources(tona_gpu PRIVATE ${CMAKE_CURRENT_LIST_DIR}/models/${m}/register.cpp)
        set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/models/${m}/register.cpp PROPERTIES LANGUAGE HIP)
    endforeach()
    configure_file(${CMAKE_CURRENT_LIST_DIR}/models/register_models.cpp.in ${CMAKE_BINARY_DIR}/hip_register_models.cpp
                   @ONLY)
    target_sources(tona_gpu PRIVATE ${CMAKE_CURRENT_LIST_DIR}/runtime/arch_registry.cpp
                                    ${CMAKE_BINARY_DIR}/hip_register_models.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/runtime/arch_registry.cpp PROPERTIES LANGUAGE HIP)
    if(WIN32)
        set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/platform/device_probe.cpp PROPERTIES LANGUAGE HIP)
    endif()
    target_include_directories(tona_gpu PUBLIC ${PROJECT_SOURCE_DIR})
    target_compile_options(tona_gpu PUBLIC $<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>)
    # Line tables in GPU code: on a hang rocgdb shows the source line of every wave (scripts/gpu-watch.sh)
    target_compile_options(tona_gpu PUBLIC $<$<COMPILE_LANGUAGE:HIP>:-gline-tables-only>)
    target_link_libraries(tona_gpu PUBLIC tona_backend tona_model tona_cpu OpenMP::OpenMP_CXX)
    if(WIN32)
        target_link_libraries(tona_gpu PUBLIC "$ENV{ROCM_PATH}/lib/amdhip64.lib")
        execute_process(COMMAND "${CMAKE_HIP_COMPILER}" -print-resource-dir
            OUTPUT_VARIABLE _TONA_HIP_CLANG_RES OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(_TONA_HIP_CLANG_RES)
            file(TO_CMAKE_PATH "${_TONA_HIP_CLANG_RES}" _TONA_HIP_CLANG_RES)
            set(_TONA_HIP_BUILTINS "${_TONA_HIP_CLANG_RES}/lib/windows/clang_rt.builtins-x86_64.lib")
            if(EXISTS "${_TONA_HIP_BUILTINS}")
                target_link_libraries(tona_gpu PUBLIC "${_TONA_HIP_BUILTINS}")
            endif()
        endif()
    endif()
    # The probe compares the GPUs of the KFD topology with the targets this build has code for (backends/hip/platform/device_probe.h)
    string(REPLACE ";" "," TONA_HIP_TARGET_LIST "${TONA_HIP_ARCHS}")
    set_property(SOURCE ${CMAKE_CURRENT_LIST_DIR}/platform/device_probe.cpp APPEND PROPERTY COMPILE_DEFINITIONS "TONA_HIP_TARGETS=\"${TONA_HIP_TARGET_LIST}\"")
    set_property(GLOBAL APPEND PROPERTY TONA_REGISTERED_BACKENDS tona::gpu)
    set_property(GLOBAL APPEND PROPERTY TONA_BACKEND_LIBS tona_gpu)
    tona_openmp_for_pragmas(tona_gpu)
    # The HIP link of the executables needs the OpenMP runtime of the toolchain on Linux: find_package(OpenMP) names
    # the system compiler's, and HIP host code calls __kmpc_*. On Windows, OpenMP::OpenMP_CXX supplies the pinned
    # upstream libomp.lib so amdclang++ never pulls in MSVC's non-redistributable libomp140.x86_64.dll.
    if(NOT WIN32)
        target_link_options(tona_gpu PUBLIC $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
    endif()
    # Register cap of the matvec chain (amdgpu_waves_per_eu), measured in research/measurements/2026-10-23-megakernel
    set(TONA_CHAIN_WAVES 8 CACHE STRING "Waves per SIMD for k_chain_* and k_mega (measurements/2026-10-23-megakernel)")
    target_compile_definitions(tona_gpu PRIVATE CHAIN_WAVES=${TONA_CHAIN_WAVES})
    option(TONA_WAIT_DIAG "Diagnostics of the megakernel waits (TONA_MEGA_GAP_HIST, TONA_TEST_FREEZE_*); costs registers" OFF)
    if(TONA_WAIT_DIAG)
        target_compile_definitions(tona_gpu PRIVATE TONA_WAIT_DIAG)
    endif()
    set(TONA_GPU_GEN_SOURCES ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_gen.cpp
        ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_gen_teacher.cpp ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_gen_tail.cpp
        ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_gen_batch.cpp
        ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_gen_multi.cpp ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_gen_spec.cpp
        ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_gen_spec_report.cpp
        ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_gen_plain.cpp ${CMAKE_CURRENT_LIST_DIR}/tools/tona_prompt_list.cpp)
    add_executable(tona-hip-gen ${TONA_GPU_GEN_SOURCES})
    set_source_files_properties(${TONA_GPU_GEN_SOURCES} PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-hip-gen PRIVATE tona_gpu tona_cpu)
    set_source_files_properties(${TONA_SERVER_SOURCES} PROPERTIES LANGUAGE HIP)
    tona_openmp_for_pragmas(test_lilicorr)
    tona_openmp_for_pragmas(test_preempt)
    tona_openmp_for_pragmas(test_watermark_gen)
    tona_openmp_for_pragmas(test_kv_pool)
    if(NOT WIN32)
        target_link_options(test_lilicorr PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
        target_link_options(test_preempt PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
        target_link_options(test_watermark_gen PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
        target_link_options(test_kv_pool PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
    endif()
    # N2c of Bolt: every block of the GPU program against the oracle's trace (needs the model and the GPU)
    add_executable(tona-hip-layers ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_layers.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_layers.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-hip-layers PRIVATE tona_gpu tona_cpu tona_backend)
    target_link_libraries(tona-hip-layers PRIVATE tona_backends)
    # Speed of prefill and decode through the generic backend interface (any architecture), with the step profile
    add_executable(tona-hip-bench ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_bench.cpp)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_bench.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(tona-hip-bench PRIVATE tona_gpu tona_cpu tona_backend)
    target_link_libraries(tona-hip-bench PRIVATE tona_backends)
    add_executable(tona-hip-chain ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_chain.hip)
    target_link_libraries(tona-hip-chain PRIVATE tona_gpu tona_model)
    add_executable(tona-hip-matvec ${CMAKE_CURRENT_LIST_DIR}/tools/tona_hip_matvec.hip)
    target_link_libraries(tona-hip-matvec PRIVATE tona_gpu tona_model OpenMP::OpenMP_CXX)
    tona_openmp_for_pragmas(tona-hip-matvec)
    add_executable(tona-hip-expert-check ${CMAKE_CURRENT_LIST_DIR}/tools/tona_expert_check.hip)
    target_link_libraries(tona-hip-expert-check PRIVATE tona_gpu tona_cpu tona_model)
    # CPU and GPU experts bit-identical; needs the GPU (small kernels, no megakernel)
    if(EXISTS ${TONA_MODEL})
        add_test(NAME expert_bitexact COMMAND tona-hip-expert-check ${TONA_MODEL})
    endif()
    # k_topk against a CPU reference of the selection rule (cells and ncells byte for byte); needs the GPU, no model
    add_executable(test_gpu_topk ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_topk.hip)
    target_include_directories(test_gpu_topk PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_gpu_topk PRIVATE tona_gpu)
    add_test(NAME gpu_topk COMMAND test_gpu_topk)
    set_tests_properties(gpu_topk PROPERTIES LABELS gpu)
    # HIP encoder of the vision tower against the CPU reference: the tiny hand-written tower (needs the GPU, no model)
    add_library(tona_vision_hip STATIC ${CMAKE_CURRENT_LIST_DIR}/vision/encoder_hip.hip)
    target_include_directories(tona_vision_hip PUBLIC ${PROJECT_SOURCE_DIR})
    target_compile_options(tona_vision_hip PUBLIC $<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>)
    target_link_libraries(tona_vision_hip PUBLIC tona_vision)
    target_link_libraries(tona_gpu PUBLIC tona_vision_hip)
    if(WIN32)
        target_link_libraries(tona_vision_hip PUBLIC "$ENV{ROCM_PATH}/lib/amdhip64.lib")
    endif()
    add_executable(test_gpu_vision ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_vision.hip)
    target_include_directories(test_gpu_vision PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_gpu_vision PRIVATE tona_vision_hip)
    add_test(NAME gpu_vision COMMAND test_gpu_vision)
    set_tests_properties(gpu_vision PROPERTIES LABELS gpu)
    add_executable(test_gpu_granite_docling ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_granite_docling.hip)
    target_include_directories(test_gpu_granite_docling PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_gpu_granite_docling PRIVATE tona_gpu tona_cpu tona_model)
    add_test(NAME gpu_granite_docling COMMAND test_gpu_granite_docling)
    set_tests_properties(gpu_granite_docling PROPERTIES LABELS gpu)
    add_executable(tona-vision-gpu ${CMAKE_CURRENT_LIST_DIR}/tools/tona_vision_gpu.hip)
    target_link_libraries(tona-vision-gpu PRIVATE tona_vision_hip)
    # k_qsa_prep with M-RoPE: (p, p, p) and delta 0 bit-identical to the plain RoPE, delta and axes as specified; GPU only
    add_executable(test_gpu_qsa_mrope ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_qsa_mrope.hip)
    target_include_directories(test_gpu_qsa_mrope PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_gpu_qsa_mrope PRIVATE tona_gpu)
    add_test(NAME gpu_qsa_mrope COMMAND test_gpu_qsa_mrope)
    set_tests_properties(gpu_qsa_mrope PROPERTIES LABELS gpu)
    # k_route with NaN, +inf and mixed rows: experts in range, counts add up, NaN rows counted; needs the GPU
    add_executable(test_gpu_route ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_route.hip)
    target_include_directories(test_gpu_route PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_gpu_route PRIVATE tona_gpu)
    add_test(NAME gpu_route COMMAND test_gpu_route)
    set_tests_properties(gpu_route PROPERTIES LABELS gpu)
    # The sigmoid routing policy on the GPU (step and prefill kernel) against the CPU side and the float64 reference
    add_library(tona_gpu_probe_route STATIC ${CMAKE_CURRENT_LIST_DIR}/probe/route_sig_step.hip)
    target_include_directories(tona_gpu_probe_route PUBLIC ${PROJECT_SOURCE_DIR})
    target_compile_options(tona_gpu_probe_route PUBLIC $<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>)
    target_compile_definitions(tona_gpu_probe_route PRIVATE CHAIN_WAVES=${TONA_CHAIN_WAVES})
    target_link_libraries(tona_gpu_probe_route PUBLIC tona_gpu)
    add_executable(test_gpu_route_sig ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_route_sig.hip)
    target_include_directories(test_gpu_route_sig PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_route_sig PRIVATE tona_gpu_probe_route)
    add_test(NAME gpu_route_sig COMMAND test_gpu_route_sig ${PROJECT_SOURCE_DIR}/testing/data/route_ref.txt)
    set_tests_properties(gpu_route_sig PROPERTIES LABELS gpu)
    # op_mtp_pick and op_route of the megakernel with NaN and inf logits; needs the GPU, no model
    add_executable(test_gpu_mtp_nan ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_mtp_nan.hip)
    target_include_directories(test_gpu_mtp_nan PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_gpu_mtp_nan PRIVATE tona_gpu)
    add_test(NAME gpu_mtp_nan COMMAND test_gpu_mtp_nan)
    set_tests_properties(gpu_mtp_nan PROPERTIES LABELS gpu)
    # steps of the dynamic MTP head rows (projection, scores and selection, gather) against a CPU reference
    add_executable(test_gpu_mtp_dyn ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_mtp_dyn.hip)
    target_include_directories(test_gpu_mtp_dyn PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_gpu_mtp_dyn PRIVATE tona_gpu)
    add_test(NAME gpu_mtp_dyn COMMAND test_gpu_mtp_dyn)
    set_tests_properties(gpu_mtp_dyn PROPERTIES LABELS gpu)
    # op_idx_score of the megakernel against the loop it replaced (scores bit for bit); needs the GPU, no model
    add_executable(test_gpu_idx_score ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_idx_score.hip)
    target_include_directories(test_gpu_idx_score PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_gpu_idx_score PRIVATE tona_gpu)
    add_test(NAME gpu_idx_score COMMAND test_gpu_idx_score)
    set_tests_properties(gpu_idx_score PROPERTIES LABELS gpu)
    # k_attn_wmma against its frozen predecessor, byte for byte (backends/hip/tests/attn_wmma_ref.h); needs the GPU, no model
    add_executable(test_gpu_attn_wmma ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_attn_wmma.hip)
    target_include_directories(test_gpu_attn_wmma PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_attn_wmma PRIVATE tona_gpu)
    add_test(NAME gpu_attn_wmma COMMAND test_gpu_attn_wmma)
    set_tests_properties(gpu_attn_wmma PROPERTIES LABELS gpu)

    # The real k_mega with test-only profiles (backends/hip/probe/), as KernelSets; only tests link this
    add_library(tona_gpu_probes STATIC ${CMAKE_CURRENT_LIST_DIR}/probe/fattn_kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/probe/resnorm_kernels.hip ${CMAKE_CURRENT_LIST_DIR}/probe/quant_matvec_kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/probe/inkling_quant_kernels.hip
        ${CMAKE_CURRENT_LIST_DIR}/probe/mamba_kernels.hip ${CMAKE_CURRENT_LIST_DIR}/probe/latent_moe_kernels.hip)
    target_include_directories(tona_gpu_probes PUBLIC ${PROJECT_SOURCE_DIR})
    target_compile_options(tona_gpu_probes PUBLIC $<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>)
    target_compile_definitions(tona_gpu_probes PRIVATE CHAIN_WAVES=${TONA_CHAIN_WAVES})
    target_link_libraries(tona_gpu_probes PUBLIC tona_gpu)
    # Full-context attention (mega_op_fattn.h, prefill_fattn.hip) against the oracle's primitives, inside the real k_mega
    # with a test-only profile; needs the GPU, no model
    add_executable(test_gpu_fattn ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_fattn.hip)
    target_include_directories(test_gpu_fattn PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_fattn PRIVATE tona_gpu_probes tona_cpu)
    add_test(NAME gpu_fattn COMMAND test_gpu_fattn)
    set_tests_properties(gpu_fattn PROPERTIES LABELS gpu)
    # The plain residual step (mega_op_resnorm.h, prefill_res.hip) against float64; needs the GPU, no model
    add_executable(test_gpu_resnorm ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_resnorm.hip)
    target_include_directories(test_gpu_resnorm PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_resnorm PRIVATE tona_gpu_probes)
    add_test(NAME gpu_resnorm COMMAND test_gpu_resnorm)
    set_tests_properties(gpu_resnorm PROPERTIES LABELS gpu)
    # NVFP4 and IQ2_XXS (matvec in k_mega, wide pass, dequant_f16, gemm_q) against the CPU dequantization; needs the GPU;
    # with TONA_MODEL also the Bolt file's own tensors
    add_executable(test_gpu_bolt_quant ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_bolt_quant.hip)
    target_include_directories(test_gpu_bolt_quant PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_bolt_quant PRIVATE tona_gpu_probes tona_cpu tona_model)
    add_test(NAME gpu_bolt_quant COMMAND test_gpu_bolt_quant)
    set_tests_properties(gpu_bolt_quant PROPERTIES LABELS gpu)
    # The same test for IQ2_XXS, IQ2_XS and IQ1_S (Inkling); with TONA_MODEL also the Inkling file's own tensors
    add_executable(test_gpu_inkling_quant ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_bolt_quant.hip)
    target_compile_definitions(test_gpu_inkling_quant PRIVATE TONA_INKLING_QUANT=1)
    target_include_directories(test_gpu_inkling_quant PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_inkling_quant PRIVATE tona_gpu_probes tona_cpu tona_model)
    add_test(NAME gpu_inkling_quant COMMAND test_gpu_inkling_quant)
    set_tests_properties(gpu_inkling_quant PROPERTIES LABELS gpu)
    # The small kernels of the Inkling forward pass (runtime/inkling/kernels.h) against the oracle's primitives; needs the GPU, no model
    add_executable(test_gpu_inkling_ops ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_inkling_ops.hip)
    target_include_directories(test_gpu_inkling_ops PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_inkling_ops PRIVATE tona_gpu tona_cpu)
    add_test(NAME gpu_inkling_ops COMMAND test_gpu_inkling_ops)
    set_tests_properties(gpu_inkling_ops PROPERTIES LABELS gpu)
    # gpu::inkling::Forward against the CPU oracle on the real Inkling file; needs the GPU and the model
    if(EXISTS ${TONA_INKLING_MODEL})
        add_executable(test_gpu_inkling_forward ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_inkling_forward.cpp)
        target_include_directories(test_gpu_inkling_forward PRIVATE ${PROJECT_SOURCE_DIR})
        target_link_libraries(test_gpu_inkling_forward PRIVATE tona_gpu tona_cpu tona_model)
        add_test(NAME gpu_inkling_forward COMMAND test_gpu_inkling_forward ${TONA_INKLING_MODEL})
        # The prompt in chunks of 16 (and 128), and passes of 5 tokens with rollback
        add_test(NAME gpu_inkling_forward_chunk COMMAND test_gpu_inkling_forward ${TONA_INKLING_MODEL} 33 16)
        add_test(NAME gpu_inkling_forward_verify COMMAND test_gpu_inkling_forward ${TONA_INKLING_MODEL} 60 0 5)
        # The decode pass without host synchronization (graph), logits only; 130 tokens: past the first replay
        add_test(NAME gpu_inkling_forward_graph COMMAND test_gpu_inkling_forward ${TONA_INKLING_MODEL} 130 0 0 1)
        set_tests_properties(gpu_inkling_forward gpu_inkling_forward_chunk gpu_inkling_forward_verify
                             gpu_inkling_forward_graph PROPERTIES LABELS "gpu;model")
        # Chat through tona-server on a free port
        find_program(TONA_SYS_PYTHON python3 PATHS /usr/bin NO_DEFAULT_PATH)
        if(TONA_SYS_PYTHON)
            add_test(NAME gpu_inkling_api COMMAND ${TONA_SYS_PYTHON} -I ${CMAKE_CURRENT_LIST_DIR}/tests/api_inkling.py
                     $<TARGET_FILE:tona-server> ${TONA_INKLING_MODEL})
            set_tests_properties(gpu_inkling_api PROPERTIES LABELS "gpu;model" TIMEOUT 900)
        endif()
    endif()
    # The Mamba-2 steps (mega_op_mamba.h, prefill_mamba.hip) against the oracle's state-space step, the replay commit
    add_executable(test_gpu_mamba ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_mamba.hip)
    target_include_directories(test_gpu_mamba PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_mamba PRIVATE tona_gpu_probes tona_cpu)
    add_test(NAME gpu_mamba COMMAND test_gpu_mamba)
    set_tests_properties(gpu_mamba PROPERTIES LABELS gpu)
    # The latent MoE steps (mega_op_moe_latent.h, prefill_moe_latent.hip) against the oracle's formulas; needs the GPU
    add_executable(test_gpu_moe_latent ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_moe_latent.hip)
    target_include_directories(test_gpu_moe_latent PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_moe_latent PRIVATE tona_gpu_probes tona_cpu)
    add_test(NAME gpu_moe_latent COMMAND test_gpu_moe_latent)
    set_tests_properties(gpu_moe_latent PROPERTIES LABELS gpu)
    # Standalone GPU LiLiCorr scorer kernels against CPU ref::LiLiCorr (F32 + NVFP4 weights, NaN logits); needs the GPU
    add_executable(test_gpu_lilicorr ${CMAKE_CURRENT_LIST_DIR}/tests/test_gpu_lilicorr.hip)
    target_include_directories(test_gpu_lilicorr PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
    target_link_libraries(test_gpu_lilicorr PRIVATE tona_gpu tona_cpu)
    add_test(NAME gpu_lilicorr COMMAND test_gpu_lilicorr)
    set_tests_properties(gpu_lilicorr PROPERTIES LABELS gpu)
    add_executable(tona-hip-gemm-check ${CMAKE_CURRENT_LIST_DIR}/tools/tona_gemm_check.hip)
    target_link_libraries(tona-hip-gemm-check PRIVATE tona_gpu tona_model)
    add_executable(tona-hip-gemm-q-bench ${CMAKE_CURRENT_LIST_DIR}/tools/tona_gemm_q_bench.hip)
    target_link_libraries(tona-hip-gemm-q-bench PRIVATE tona_gpu tona_model)
    add_executable(tona-hip-wide-probe ${CMAKE_CURRENT_LIST_DIR}/tools/tona_wide_probe.hip)
    target_link_libraries(tona-hip-wide-probe PRIVATE tona_gpu tona_model)
else()
    message(STATUS "ROCM_PATH/TONA_HIPCXX missing: GPU part skipped (source toolchain/env.sh)")
endif()
tona_unit_test(inkling_vram_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_inkling_vram_plan.cpp)
