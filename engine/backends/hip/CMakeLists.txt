# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# HIP backend (AMD RDNA3/RDNA4), included by engine/backends/module.cmake when ROCM_PATH and TONA_HIPCXX are active
# (source toolchain/env.sh) or -DTONA_BACKEND_HIP=ON. Builds tona_gpu, HIP tools (tona-hip-*), and GPU tests; programs
# link tona_gpu through tona_backends.
set(TONA_HIP_ARCHS "gfx1200" CACHE STRING "HIP GPU offload targets (semicolon-separated, e.g. gfx1200;gfx1201)")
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
if(TONA_RELEASE)
    if(WIN32 AND NOT MSVC)
        add_compile_options($<$<COMPILE_LANGUAGE:HIP>:-fms-runtime-lib=static>)
    elseif(NOT APPLE AND NOT WIN32)
        # --hip-link and -fopenmp (HIP link) would otherwise add absolute rpaths to the toolchain's lib directory
        add_link_options($<$<LINK_LANGUAGE:HIP>:-fno-rtlib-add-rpath>
                         $<$<LINK_LANGUAGE:HIP>:-fno-openmp-implicit-rpath>)
    endif()
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)
include(${PROJECT_SOURCE_DIR}/openmp_pragmas.cmake)  # tona_openmp_for_pragmas(): -fopenmp for HIP sources with a pragma

# Fedora's /usr/include/hip (7.1) must never be picked up; SHELL: keeps -isystem paired with its path against CMake deduplication
set(_tona_rocm_path "$ENV{ROCM_PATH}")
if(WIN32)
    file(TO_CMAKE_PATH "${_tona_rocm_path}" _tona_rocm_path)
endif()
set(TONA_HIP_ISYSTEM "SHELL:-isystem \"${_tona_rocm_path}/include\"")

set(TONA_GPU_CPP_SOURCES
    runtime/mega_dump.cpp runtime/mega_launch.cpp
    runtime/prefill/prefill_plan.cpp runtime/prefill/prefill_entry.cpp
    runtime/prefill/prefill_run.cpp runtime/prefill/yield.cpp
    runtime/prefill/prefill_dense.cpp
    models/qwen4exp/prefill_layer.cpp models/qwen4exp/prefill_residual.cpp models/qwen4exp/prefill_mtp.cpp
    models/qwen35moe/prefill_layer.cpp models/qwen35moe/prefill_mtp.cpp
    runtime/prefill/prefill_moe_run.cpp runtime/prefill/prefill_mtp.cpp
    runtime/mega_alloc.cpp platform/vram_sysfs.cpp runtime/alloc_trace.cpp
    platform/trace_path.cpp platform/kfd_smi.cpp
    runtime/kv_vmm.cpp runtime/mega_kv_dyn.cpp
    runtime/mega_seq.cpp runtime/mega_init.cpp
    platform/cu_mask.cpp platform/pcie_link.cpp platform/gtt.cpp
    runtime/mega_build_ops.cpp runtime/mega_build_bufs.cpp runtime/mega_build_slots.cpp
    runtime/mega_extra.cpp runtime/pin/mega_elastic.cpp runtime/mega_vram.cpp runtime/prefill/lend.cpp
    models/qwen4exp/layer.cpp models/qwen4exp/moe.cpp
    models/qwen4exp/mtp.cpp models/qwen4exp/mtp_dyn.cpp
    runtime/mega_mtp_dyn.cpp models/qwen4exp/draft.cpp
    runtime/mega_build.cpp models/qwen4exp/program.cpp models/qwen4exp/buffers.cpp
    models/qwen35moe/program.cpp models/qwen35moe/buffers.cpp models/qwen35moe/layers.cpp
    models/qwen35moe/moe.cpp models/qwen35moe/mtp.cpp
    models/qwen4exp/residual.cpp runtime/mega_upload.cpp
    runtime/mega_select.cpp runtime/mega_select_cpu.cpp
    runtime/mega_experts.cpp runtime/pin/mega_pin_tier.cpp runtime/pin/mega_prefetch.cpp
    runtime/mega_serve.cpp runtime/mega_tap.cpp
    runtime/pin/evict_counter.cpp runtime/mega_abort.cpp
    models/qwen4exp/mega_mtp.cpp runtime/mega_state.cpp
    platform/guarded_copy.cpp
    register.cpp platform/device_probe.cpp
    models/nemotron_h/state.cpp models/nemotron_h/moe_prefill.cpp models/nemotron_h/moe.cpp
    models/nemotron_h/program.cpp models/nemotron_h/blocks.cpp models/nemotron_h/buffers.cpp
    models/nemotron_h/draft.cpp models/nemotron_h/prefill_layer.cpp runtime/lilicorr_gpu.cpp
    models/kolibri1/program.cpp models/kolibri1/buffers.cpp models/kolibri1/layers.cpp
    models/kolibri1/moe.cpp models/kolibri1/prefill_layer.cpp
    runtime/arch_registry.cpp)

add_library(tona_gpu STATIC
    kernels/matvec/matvec.hip kernels/ops.hip kernels/ops_recur.hip
    kernels/forward.hip kernels/forward_moe.hip
    platform/runtime_probe.hip platform/clock_hold.hip platform/wall_clock_rate.hip
    models/qwen4exp/kernel.hip models/qwen4exp/kernel_mrope.hip models/qwen4exp/kernel_512.hip
    models/qwen35moe/kernel.hip kernels/mega_weight_kernels.hip
    kernels/gemm/gemm_f16.hip kernels/gemm/gemm_q.hip kernels/gemm/gemm_q_gu.hip
    kernels/gemm/gemm_fp8.hip kernels/gemm/gemm_dequant.hip
    runtime/inkling/kernels.hip runtime/inkling/kv8_write.hip runtime/inkling/attend.hip runtime/inkling/attend_tile.hip
    runtime/inkling/ctl_fused.hip runtime/inkling/decode_fused.hip
    runtime/inkling/dspark_kernels.hip runtime/inkling/dspark.hip
    runtime/inkling/moe_kernels.hip runtime/inkling/moe.hip
    runtime/inkling/weights.hip runtime/inkling/forward.hip runtime/inkling/forward_fit.hip runtime/inkling/pick_counts.hip runtime/inkling/read_counts.hip runtime/inkling/decode.hip
    runtime/inkling/expert_mv.hip runtime/inkling/visit.hip runtime/inkling/backend.hip runtime/inkling/state_copy.hip runtime/inkling/lend.hip
    runtime/inkling/region.hip runtime/inkling/card_rates.hip
    models/ministral3/kernels.hip models/ministral3/decode_kernels.hip
    models/ministral3/prefill_fattn.hip models/ministral3/forward.hip models/ministral3/forward_kv.hip models/ministral3/forward_tap.hip models/ministral3/backend.hip
    models/granite_docling/kernels.hip models/granite_docling/decode_kernels.hip
    models/granite_docling/prefill_fattn.hip models/granite_docling/vision_hip.hip
    models/granite_docling/forward.hip models/granite_docling/forward_vision.hip
    models/granite_docling/backend.hip
    models/mineru/tower.hip
    models/mineru/text.hip
    models/mineru/reader.cpp
    models/inkling/gemm_dequant_inkling.hip models/inkling/gemm_q_inkling.hip
    models/nemotron_h/gemm_dequant_bolt.hip models/nemotron_h/gemm_q_bolt.hip
    models/qwen4exp/prefill_hc.hip kernels/prefill_res.hip
    models/qwen4exp/prefill_dn.hip models/qwen4exp/prefill_dn_wy.hip
    models/qwen4exp/prefill_qsa.hip models/qwen4exp/prefill_topk.hip
    kernels/prefill_attn.hip kernels/prefill_fattn.hip kernels/prefill_moe.hip
    models/nemotron_h/prefill_route_sig.hip models/qwen4exp/prefill_ple.hip kernels/prefill_head.hip
    models/nemotron_h/prefill_mamba.hip models/nemotron_h/prefill_mamba_ssd.hip
    models/nemotron_h/prefill_moe_latent.hip models/nemotron_h/kernel.hip models/nemotron_h/kernel_wide.hip
    models/nemotron_h/draft_kernel.hip models/nemotron_h/prefill_kvstore.hip
    models/nemotron_h/lilicorr_gpu_kernels.hip
    models/kolibri1/kernel.hip models/kolibri1/kernel_kolibri.hip
    models/kolibri1/prefill_kernels.hip models/kolibri1/prefill_attn_wmma.hip
    ${PROJECT_SOURCE_DIR}/core/spec/mtp_scorer.cpp
    ${TONA_GPU_CPP_SOURCES})

# The architectures this backend serves: one register.cpp per model module, called by the generated
# register_models() (runtime/arch_registry.h)
set(TONA_HIP_MODELS qwen4exp qwen35moe nemotron_h kolibri1)
set(TONA_HIP_MODEL_DECLS "")
set(TONA_HIP_MODEL_CALLS "")
foreach(m IN LISTS TONA_HIP_MODELS)
    string(APPEND TONA_HIP_MODEL_DECLS "void register_${m}();\n")
    string(APPEND TONA_HIP_MODEL_CALLS "    register_${m}();\n")
    target_sources(tona_gpu PRIVATE models/${m}/register.cpp)
endforeach()
configure_file(models/register_models.cpp.in ${CMAKE_BINARY_DIR}/hip_register_models.cpp @ONLY)
target_sources(tona_gpu PRIVATE ${CMAKE_BINARY_DIR}/hip_register_models.cpp)

target_include_directories(tona_gpu PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_definitions(tona_gpu PUBLIC $<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__>)
target_compile_options(tona_gpu PUBLIC "$<$<COMPILE_LANGUAGE:HIP,CXX>:${TONA_HIP_ISYSTEM}>")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_options(
        tona_gpu PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/platform/hip_host_prefix.h>")
endif()
# Line tables in GPU code: on a hang rocgdb shows the source line of every wave (scripts/gpu-watch.sh)
target_compile_options(tona_gpu PUBLIC $<$<COMPILE_LANGUAGE:HIP>:-gline-tables-only>)
target_link_libraries(tona_gpu PUBLIC tona_backend tona_model tona_cpu tona_mineru_models)
if(WIN32)
    target_link_libraries(tona_gpu PUBLIC OpenMP::OpenMP_CXX "$ENV{ROCM_PATH}/lib/amdhip64.lib")
    execute_process(COMMAND "${CMAKE_HIP_COMPILER}" -print-resource-dir
        OUTPUT_VARIABLE _TONA_HIP_CLANG_RES OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_TONA_HIP_CLANG_RES)
        file(TO_CMAKE_PATH "${_TONA_HIP_CLANG_RES}" _TONA_HIP_CLANG_RES)
        set(_TONA_HIP_BUILTINS "${_TONA_HIP_CLANG_RES}/lib/windows/clang_rt.builtins-x86_64.lib")
        if(EXISTS "${_TONA_HIP_BUILTINS}")
            target_link_libraries(tona_gpu PUBLIC "${_TONA_HIP_BUILTINS}")
        endif()
    endif()
else()
    # Plain C++ executables (tona-server, tona-check, tona-gen, tona-hip-bench) link tona_gpu with the host C++ linker,
    # so expose amdhip64 and the toolchain's LLVM OpenMP runtime (serving both __kmpc_* from HIP host code and GOMP_*
    # from C++ sources) directly on tona_gpu without pulling in system libgomp.
    find_library(TONA_AMDHIP64_LIB amdhip64 HINTS "$ENV{ROCM_PATH}/lib" NO_DEFAULT_PATH REQUIRED)
    find_library(TONA_LLVM_OMP_LIB omp HINTS "$ENV{ROCM_PATH}/lib/llvm/lib" NO_DEFAULT_PATH)
    target_link_libraries(tona_gpu PUBLIC "${TONA_AMDHIP64_LIB}")
    if(TONA_LLVM_OMP_LIB)
        target_link_libraries(tona_gpu PUBLIC "${TONA_LLVM_OMP_LIB}")
        target_compile_options(tona_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>)
    else()
        target_link_libraries(tona_gpu PUBLIC OpenMP::OpenMP_CXX)
    endif()
    target_link_options(tona_gpu PUBLIC $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
endif()

# The probe compares the GPUs of the KFD topology with the targets this build has code for (backends/hip/platform/device_probe.h)
string(REPLACE ";" "," TONA_HIP_TARGET_LIST "${TONA_HIP_ARCHS}")
set_property(SOURCE platform/device_probe.cpp APPEND PROPERTY COMPILE_DEFINITIONS "TONA_HIP_TARGETS=\"${TONA_HIP_TARGET_LIST}\"")
set_property(GLOBAL APPEND PROPERTY TONA_REGISTERED_BACKENDS tona::gpu)
set_property(GLOBAL APPEND PROPERTY TONA_BACKEND_LIBS tona_gpu)
tona_openmp_for_pragmas(tona_gpu)

# Register cap of the matvec chain (amdgpu_waves_per_eu), measured in research/measurements/2026-10-23-megakernel
set(TONA_CHAIN_WAVES 8 CACHE STRING "Waves per SIMD for k_chain_* and k_mega (measurements/2026-10-23-megakernel)")
target_compile_definitions(tona_gpu PRIVATE CHAIN_WAVES=${TONA_CHAIN_WAVES})
option(TONA_WAIT_DIAG "Diagnostics of the megakernel waits (TONA_MEGA_GAP_HIST, TONA_TEST_FREEZE_*); costs registers" OFF)
if(TONA_WAIT_DIAG)
    target_compile_definitions(tona_gpu PRIVATE TONA_WAIT_DIAG)
endif()

# HIP encoder of the vision tower against the CPU reference
add_library(tona_vision_hip STATIC vision/encoder_hip.hip)
target_include_directories(tona_vision_hip PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_options(tona_vision_hip PUBLIC "$<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>")
target_link_libraries(tona_vision_hip PUBLIC tona_vision)
target_link_libraries(tona_gpu PUBLIC tona_vision_hip)
if(WIN32)
    target_link_libraries(tona_vision_hip PUBLIC "$ENV{ROCM_PATH}/lib/amdhip64.lib")
endif()

function(tona_hip_exe name)
    add_executable(${name} ${ARGN})
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endfunction()

# HIP tools
set(TONA_GPU_GEN_SOURCES
    tools/tona_hip_gen.cpp tools/tona_hip_gen_teacher.cpp tools/tona_hip_gen_tail.cpp
    tools/tona_hip_gen_batch.cpp tools/tona_hip_gen_multi.cpp tools/tona_hip_gen_spec.cpp
    tools/tona_hip_gen_spec_report.cpp tools/tona_hip_gen_plain.cpp tools/tona_prompt_list.cpp)
tona_hip_exe(tona-hip-gen ${TONA_GPU_GEN_SOURCES})
target_link_libraries(tona-hip-gen PRIVATE tona_gpu tona_cpu)

tona_hip_exe(tona-hip-layers tools/tona_hip_layers.cpp)
target_link_libraries(tona-hip-layers PRIVATE tona_gpu tona_cpu tona_backend tona_backends)

tona_hip_exe(tona-hip-chain tools/tona_hip_chain.hip)
target_link_libraries(tona-hip-chain PRIVATE tona_gpu tona_model)
tona_hip_exe(tona-hip-matvec tools/tona_hip_matvec.hip)
target_link_libraries(tona-hip-matvec PRIVATE tona_gpu tona_model)
tona_openmp_for_pragmas(tona-hip-matvec)
tona_hip_exe(tona-hip-expert-check tools/tona_expert_check.hip)
target_link_libraries(tona-hip-expert-check PRIVATE tona_gpu tona_cpu tona_model)
if(EXISTS ${TONA_MODEL})
    add_test(NAME expert_bitexact COMMAND tona-hip-expert-check ${TONA_MODEL})
endif()
tona_hip_exe(tona-vision-gpu tools/tona_vision_gpu.hip)
target_link_libraries(tona-vision-gpu PRIVATE tona_vision_hip)
tona_hip_exe(tona-hip-gemm-check tools/tona_gemm_check.hip)
target_link_libraries(tona-hip-gemm-check PRIVATE tona_gpu tona_model)
tona_hip_exe(tona-hip-gemm-q-bench tools/tona_gemm_q_bench.hip)
target_link_libraries(tona-hip-gemm-q-bench PRIVATE tona_gpu tona_model)
tona_hip_exe(tona-hip-wide-probe tools/tona_wide_probe.hip)
target_link_libraries(tona-hip-wide-probe PRIVATE tona_gpu tona_model)

# GPU tests (need the GPU, no model)
tona_hip_exe(test_gpu_topk tests/test_gpu_topk.hip)
target_include_directories(test_gpu_topk PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_topk PRIVATE tona_gpu)
add_test(NAME gpu_topk COMMAND test_gpu_topk)
set_tests_properties(gpu_topk PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_vision tests/test_gpu_vision.hip)
target_include_directories(test_gpu_vision PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_vision PRIVATE tona_vision_hip)
add_test(NAME gpu_vision COMMAND test_gpu_vision)
set_tests_properties(gpu_vision PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_mineru_tower tools/test_mineru_tower.hip)
target_include_directories(test_gpu_mineru_tower PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_mineru_tower PRIVATE tona_gpu tona_mineru_models tona_cpu tona_model)
add_test(NAME gpu_mineru_tower COMMAND test_gpu_mineru_tower)
tona_hip_exe(test_gpu_mineru_text tools/test_mineru_text.hip)
target_include_directories(test_gpu_mineru_text PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_mineru_text PRIVATE tona_gpu tona_mineru_models tona_cpu tona_model)
add_test(NAME gpu_mineru_text COMMAND test_gpu_mineru_text)
set_tests_properties(gpu_mineru_text PROPERTIES LABELS gpu)
set_tests_properties(gpu_mineru_tower PROPERTIES LABELS gpu)
tona_hip_exe(test_gpu_granite_docling tests/test_gpu_granite_docling.hip)
target_include_directories(test_gpu_granite_docling PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_granite_docling PRIVATE tona_gpu tona_cpu tona_model)
add_test(NAME gpu_granite_docling COMMAND test_gpu_granite_docling)
set_tests_properties(gpu_granite_docling PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_qsa_mrope tests/test_gpu_qsa_mrope.hip)
target_include_directories(test_gpu_qsa_mrope PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_qsa_mrope PRIVATE tona_gpu)
add_test(NAME gpu_qsa_mrope COMMAND test_gpu_qsa_mrope)
set_tests_properties(gpu_qsa_mrope PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_route tests/test_gpu_route.hip)
target_include_directories(test_gpu_route PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_route PRIVATE tona_gpu)
add_test(NAME gpu_route COMMAND test_gpu_route)
set_tests_properties(gpu_route PROPERTIES LABELS gpu)

add_library(tona_gpu_probe_route STATIC probe/route_sig_step.hip)
target_include_directories(tona_gpu_probe_route PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_options(tona_gpu_probe_route PUBLIC "$<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>")
target_compile_definitions(tona_gpu_probe_route PRIVATE CHAIN_WAVES=${TONA_CHAIN_WAVES})
target_link_libraries(tona_gpu_probe_route PUBLIC tona_gpu)
tona_hip_exe(test_gpu_route_sig tests/test_gpu_route_sig.hip)
target_include_directories(test_gpu_route_sig PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_route_sig PRIVATE tona_gpu_probe_route)
add_test(NAME gpu_route_sig COMMAND test_gpu_route_sig ${PROJECT_SOURCE_DIR}/testing/data/route_ref.txt)
set_tests_properties(gpu_route_sig PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_mtp_nan tests/test_gpu_mtp_nan.hip)
target_include_directories(test_gpu_mtp_nan PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_mtp_nan PRIVATE tona_gpu)
add_test(NAME gpu_mtp_nan COMMAND test_gpu_mtp_nan)
set_tests_properties(gpu_mtp_nan PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_mtp_dyn tests/test_gpu_mtp_dyn.hip)
target_include_directories(test_gpu_mtp_dyn PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_mtp_dyn PRIVATE tona_gpu)
add_test(NAME gpu_mtp_dyn COMMAND test_gpu_mtp_dyn)
set_tests_properties(gpu_mtp_dyn PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_idx_score tests/test_gpu_idx_score.hip)
target_include_directories(test_gpu_idx_score PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_idx_score PRIVATE tona_gpu)
add_test(NAME gpu_idx_score COMMAND test_gpu_idx_score)
set_tests_properties(gpu_idx_score PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_wmma_rows tests/wmma/test_gpu_wmma_rows.hip)
target_include_directories(test_gpu_wmma_rows PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_wmma_rows PRIVATE tona_gpu)
add_test(NAME gpu_wmma_rows COMMAND test_gpu_wmma_rows)
set_tests_properties(gpu_wmma_rows PROPERTIES LABELS gpu)
tona_hip_exe(test_gpu_fattn_stages tests/wmma/test_gpu_fattn_stages.hip)
target_include_directories(test_gpu_fattn_stages PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_fattn_stages PRIVATE tona_gpu)
add_test(NAME gpu_fattn_stages COMMAND test_gpu_fattn_stages)
set_tests_properties(gpu_fattn_stages PROPERTIES LABELS gpu)
tona_hip_exe(test_gpu_attn_wmma tests/wmma/test_gpu_attn_wmma.hip)
target_include_directories(test_gpu_attn_wmma PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_attn_wmma PRIVATE tona_gpu)
add_test(NAME gpu_attn_wmma COMMAND test_gpu_attn_wmma)
set_tests_properties(gpu_attn_wmma PROPERTIES LABELS gpu)

# Test-only k_mega profiles (backends/hip/probe/), linked by GPU probe tests only
add_library(tona_gpu_probes STATIC
    probe/fattn_kernels.hip probe/resnorm_kernels.hip probe/hc_kernels.hip probe/quant_matvec_kernels.hip
    probe/inkling_quant_kernels.hip probe/mamba_kernels.hip probe/latent_moe_kernels.hip)
target_include_directories(tona_gpu_probes PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_options(tona_gpu_probes PUBLIC "$<$<COMPILE_LANGUAGE:HIP>:${TONA_HIP_ISYSTEM}>")
target_compile_definitions(tona_gpu_probes PRIVATE CHAIN_WAVES=${TONA_CHAIN_WAVES})
target_link_libraries(tona_gpu_probes PUBLIC tona_gpu)

tona_hip_exe(test_gpu_gemm_q_gu tests/test_gpu_gemm_q_gu.hip)
target_include_directories(test_gpu_gemm_q_gu PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_gemm_q_gu PRIVATE tona_gpu_probes tona_cpu)
add_test(NAME gpu_gemm_q_gu COMMAND test_gpu_gemm_q_gu)
set_tests_properties(gpu_gemm_q_gu PROPERTIES LABELS gpu)
tona_hip_exe(test_gpu_fattn tests/test_gpu_fattn.hip)
target_include_directories(test_gpu_fattn PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_fattn PRIVATE tona_gpu_probes tona_cpu)
add_test(NAME gpu_fattn COMMAND test_gpu_fattn)
set_tests_properties(gpu_fattn PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_hc_planes tests/test_gpu_hc_planes.hip)
target_include_directories(test_gpu_hc_planes PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_hc_planes PRIVATE tona_gpu_probes)
add_test(NAME gpu_hc_planes COMMAND test_gpu_hc_planes)
set_tests_properties(gpu_hc_planes PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_resnorm tests/test_gpu_resnorm.hip)
target_include_directories(test_gpu_resnorm PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_resnorm PRIVATE tona_gpu_probes)
add_test(NAME gpu_resnorm COMMAND test_gpu_resnorm)
set_tests_properties(gpu_resnorm PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_bolt_quant tests/test_gpu_bolt_quant.hip)
target_include_directories(test_gpu_bolt_quant PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_bolt_quant PRIVATE tona_gpu_probes tona_cpu tona_model)
add_test(NAME gpu_bolt_quant COMMAND test_gpu_bolt_quant)
set_tests_properties(gpu_bolt_quant PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_inkling_quant tests/test_gpu_bolt_quant.hip)
target_compile_definitions(test_gpu_inkling_quant PRIVATE TONA_INKLING_QUANT=1)
target_include_directories(test_gpu_inkling_quant PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_inkling_quant PRIVATE tona_gpu_probes tona_cpu tona_model)
add_test(NAME gpu_inkling_quant COMMAND test_gpu_inkling_quant)
set_tests_properties(gpu_inkling_quant PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_inkling_ops tests/inkling/test_gpu_inkling_ops.hip)
target_include_directories(test_gpu_inkling_ops PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_inkling_ops PRIVATE tona_gpu tona_cpu)
add_test(NAME gpu_inkling_ops COMMAND test_gpu_inkling_ops)
set_tests_properties(gpu_inkling_ops PROPERTIES LABELS gpu)
tona_hip_exe(test_gpu_inkling_moe tests/inkling/test_gpu_inkling_moe.hip)
target_include_directories(test_gpu_inkling_moe PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_inkling_moe PRIVATE tona_gpu tona_cpu)
add_test(NAME gpu_inkling_moe COMMAND test_gpu_inkling_moe)
set_tests_properties(gpu_inkling_moe PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_ministral3_kv8 tests/ministral3/test_gpu_ministral3_kv8.hip)
target_include_directories(test_gpu_ministral3_kv8 PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_ministral3_kv8 PRIVATE tona_gpu tona_cpu)
add_test(NAME gpu_ministral3_kv8 COMMAND test_gpu_ministral3_kv8)
set_tests_properties(gpu_ministral3_kv8 PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_ministral3_widths tests/ministral3/test_gpu_ministral3_widths.cpp)
target_include_directories(test_gpu_ministral3_widths PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_ministral3_widths PRIVATE tona_gpu tona_cpu tona_model)
add_test(NAME gpu_ministral3_widths COMMAND test_gpu_ministral3_widths)
set_tests_properties(gpu_ministral3_widths PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_ministral3_slots tests/ministral3/test_gpu_ministral3_slots.cpp)
target_include_directories(test_gpu_ministral3_slots PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_ministral3_slots PRIVATE tona_gpu tona_cpu tona_model)
add_test(NAME gpu_ministral3_slots COMMAND test_gpu_ministral3_slots)
set_tests_properties(gpu_ministral3_slots PROPERTIES LABELS gpu)
tona_hip_exe(test_gpu_inkling_slots tests/inkling/test_gpu_inkling_slots.cpp)
target_include_directories(test_gpu_inkling_slots PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_inkling_slots PRIVATE tona_gpu tona_cpu tona_model)
if(EXISTS ${PROJECT_SOURCE_DIR}/../work/models/mini-inkling/mini-inkling.gguf)
    add_test(NAME gpu_inkling_slots
             COMMAND test_gpu_inkling_slots ${PROJECT_SOURCE_DIR}/../work/models/mini-inkling/mini-inkling.gguf)
    set_tests_properties(gpu_inkling_slots PROPERTIES LABELS "gpu;model")
endif()

tona_hip_exe(test_gpu_ministral3_layers tests/ministral3/test_gpu_ministral3_layers.hip)
target_include_directories(test_gpu_ministral3_layers PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_ministral3_layers PRIVATE tona_gpu tona_cpu tona_model)
# No add_test: the limits belong to the six-layer mini fixture that tools/backend_mini_check.py builds and passes in; the program
# exits 2 without a file

# Always built, so a compile break shows on every machine with ROCm; only the runs need the model file
tona_hip_exe(test_gpu_inkling_forward tests/inkling/test_gpu_inkling_forward.cpp)
target_include_directories(test_gpu_inkling_forward PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_inkling_forward PRIVATE tona_gpu tona_cpu tona_model)
if(EXISTS ${TONA_INKLING_MODEL})
    add_test(NAME gpu_inkling_forward COMMAND test_gpu_inkling_forward ${TONA_INKLING_MODEL})
    add_test(NAME gpu_inkling_forward_chunk COMMAND test_gpu_inkling_forward ${TONA_INKLING_MODEL} 33 16)
    add_test(NAME gpu_inkling_forward_verify COMMAND test_gpu_inkling_forward ${TONA_INKLING_MODEL} 60 0 5)
    add_test(NAME gpu_inkling_forward_graph COMMAND test_gpu_inkling_forward ${TONA_INKLING_MODEL} 130 0 0 1)
    set_tests_properties(gpu_inkling_forward gpu_inkling_forward_chunk gpu_inkling_forward_verify
                         gpu_inkling_forward_graph PROPERTIES LABELS "gpu;model")
    find_program(TONA_SYS_PYTHON python3 PATHS /usr/bin NO_DEFAULT_PATH)
    if(TONA_SYS_PYTHON)
        add_test(NAME gpu_inkling_api COMMAND ${TONA_SYS_PYTHON} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/inkling/api_inkling.py
                 $<TARGET_FILE:tona-server> ${TONA_INKLING_MODEL})
        set_tests_properties(gpu_inkling_api PROPERTIES LABELS "gpu;model" TIMEOUT 900)
        # The start the setup installs: with the DSpark drafter. A model that loads alone can still refuse its drafter
        if(EXISTS ${TONA_INKLING_DRAFTER})
            add_test(NAME gpu_inkling_api_dspark COMMAND ${TONA_SYS_PYTHON} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/inkling/api_inkling.py
                     $<TARGET_FILE:tona-server> ${TONA_INKLING_MODEL} ${TONA_INKLING_DRAFTER})
            set_tests_properties(gpu_inkling_api_dspark PROPERTIES LABELS "gpu;model" TIMEOUT 900)
        endif()
    endif()
endif()

# Register spills of the shipped kernels on every architecture of this build, against the spill-limit comments next to
# the kernels (scripts/kernel-regs.py). Runs over the objects of this build, so each compiler is held to its own result
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    get_filename_component(TONA_HIP_LLVM_BIN "${CMAKE_HIP_COMPILER}" DIRECTORY)
    add_test(NAME hip_kernel_spills
             COMMAND ${CMAKE_COMMAND} -E env TONA_LLVM_BIN=${TONA_HIP_LLVM_BIN} ${Python3_EXECUTABLE} -I
                     ${PROJECT_SOURCE_DIR}/../scripts/kernel-regs.py --check ${CMAKE_BINARY_DIR} ${TONA_HIP_ARCHS})
    set_tests_properties(hip_kernel_spills PROPERTIES LABELS unit SKIP_RETURN_CODE 77)
endif()

tona_hip_exe(test_gpu_mamba tests/test_gpu_mamba.hip)
target_include_directories(test_gpu_mamba PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_mamba PRIVATE tona_gpu_probes tona_cpu)
add_test(NAME gpu_mamba COMMAND test_gpu_mamba)
set_tests_properties(gpu_mamba PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_moe_latent tests/test_gpu_moe_latent.hip)
target_include_directories(test_gpu_moe_latent PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_moe_latent PRIVATE tona_gpu_probes tona_cpu)
add_test(NAME gpu_moe_latent COMMAND test_gpu_moe_latent)
set_tests_properties(gpu_moe_latent PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_lilicorr tests/test_gpu_lilicorr.hip)
target_include_directories(test_gpu_lilicorr PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/testing)
target_link_libraries(test_gpu_lilicorr PRIVATE tona_gpu tona_cpu)
add_test(NAME gpu_lilicorr COMMAND test_gpu_lilicorr)
set_tests_properties(gpu_lilicorr PROPERTIES LABELS gpu)

tona_hip_exe(test_gpu_kolibri_pool tests/test_gpu_kolibri_pool.hip)
target_include_directories(test_gpu_kolibri_pool PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_gpu_kolibri_pool PRIVATE tona_gpu tona_cpu tona_model)
add_test(NAME gpu_kolibri_pool COMMAND test_gpu_kolibri_pool)
set_tests_properties(gpu_kolibri_pool PROPERTIES LABELS gpu)

# Reproducible builds: clang derives the HIP compilation-unit id from the output path, so two build directories give
# different binaries. A fixed id per source file (hash of its path below engine/) makes them bit-identical.
get_property(TONA_HIP_TARGETS DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(t IN LISTS TONA_HIP_TARGETS)
    get_target_property(srcs ${t} SOURCES)
    foreach(src IN LISTS srcs)
        get_source_file_property(lang ${src} LANGUAGE)
        get_source_file_property(done ${src} TONA_CUID)
        if((lang STREQUAL "HIP" OR src MATCHES "\\.hip$") AND NOT done)
            cmake_path(ABSOLUTE_PATH src BASE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} OUTPUT_VARIABLE rel)
            cmake_path(RELATIVE_PATH rel BASE_DIRECTORY ${PROJECT_SOURCE_DIR})
            string(MD5 cuid "${rel}")
            string(SUBSTRING ${cuid} 0 16 cuid)
            set_property(SOURCE ${src} APPEND PROPERTY COMPILE_OPTIONS -cuid=${cuid})
            set_property(SOURCE ${src} PROPERTY TONA_CUID ${cuid})
        endif()
    endforeach()
endforeach()
