# CUDA backend (NVIDIA sm_80, sm_89, sm_120), included by engine/CMakeLists.txt with -DTONA_BACKEND_CUDA=ON
# (tier 3, off by default). One static library; the programs link it through tona_backends (backends/module.cmake).
set_directory_properties(PROPERTIES COMPILE_OPTIONS "")
set(TONA_CUDA_ARCHS "80;89;120" CACHE STRING "CUDA SM architectures for tona_backend_cuda")
set(CMAKE_CUDA_ARCHITECTURES ${TONA_CUDA_ARCHS})
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
enable_language(CUDA)
# 13.0: the oldest toolkit the backend was built and tested with (docs/backends/cuda.md)
find_package(CUDAToolkit 13.0 REQUIRED)

add_library(tona_backend_cuda STATIC
    weights.cu
    seq.cu
    offload.cu
    mtp.cu
    prefill.cu
    prefill_moe.cu
    gemm/grouped_experts.cu
    gemm/expert_ring.cu
    gemm/ikx_gate_up.cu
    gemm/ikx_relu2.cu
    gemm/ikx_down.cu
    runner.cu
    runner_state.cu
    attn_calib.cu
    backend.cu
    q4_weights.cu
    q4_seq.cu
    q4_seq_promote.cu
    q4_mtp.cu
    q4_prefill.cu
    q4_prefill_moe.cu
    q4_prefill_ring.cu
    q4_prefill_run.cu
    q4_prefill_tail.cu
    q4_prefill_qsa.cu
    q4_runner.cu
    q4_runner_state.cu
    q4_runner_moe.cu
    q4_backend.cu
    nh/nh_weights.cu
    nh/nh_seq.cu
    nh/nh_seq_prefetch.cu
    nh/nh_prefill.cu
    nh/nh_prefill_moe.cu
    nh/nh_runner.cu
    nh/nh_runner_state.cu
    nh/nh_backend.cu
    nh/nh_draft.cu
    nh/nh_draft_pass.cu
    lilicorr.cu
    register.cpp)
target_include_directories(tona_backend_cuda PUBLIC ${PROJECT_SOURCE_DIR})
# The Windows release links the CUDA runtime statically (no cudart DLL to ship; EULA Attachment A lists cudart_static.lib)
if(TONA_RELEASE AND WIN32)
    set(TONA_CUDART CUDA::cudart_static)
else()
    set(TONA_CUDART CUDA::cudart)
endif()
target_link_libraries(tona_backend_cuda PUBLIC tona_model tona_cpu ${TONA_CUDART} ${CMAKE_DL_LIBS})
target_compile_definitions(tona_backend_cuda INTERFACE TONA_HAVE_CUDA=1)
set_property(GLOBAL APPEND PROPERTY TONA_REGISTERED_BACKENDS tona::cuda)
set_property(GLOBAL APPEND PROPERTY TONA_BACKEND_LIBS tona_backend_cuda)
set_target_properties(tona_backend_cuda PROPERTIES
    CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}"
    CUDA_SEPARABLE_COMPILATION OFF)
# Host compiler flags of the CUDA sources: GCC/Clang warnings on Linux; MSVC with the engine's source and preprocessor
# switches on Windows (docs/use/windows.md). The directory option reset above keeps the engine's host flags away from nvcc.
if(MSVC)
    target_compile_options(tona_backend_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=/W3,/utf-8,/bigobj,/Zc:preprocessor,/D_CRT_SECURE_NO_WARNINGS>)
else()
    target_compile_options(tona_backend_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=-Wall,-Wextra,-fPIC>)
endif()

# The one plain C++ source (register.cpp): the directory option reset above removed the engine's host flags for it too
if(MSVC)
    target_compile_options(tona_backend_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4;/utf-8;/EHsc;/bigobj;/Zc:preprocessor;/D_CRT_SECURE_NO_WARNINGS;/D_WIN32_WINNT=0x0A00>)
else()
    target_compile_options(tona_backend_cuda PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
endif()

# Time of the decode attention over split count, context and width (the data of the split model)
add_executable(tona-attn-sweep attn_sweep.cu)
target_link_libraries(tona-attn-sweep PRIVATE tona_backend_cuda)

# GPU test (not in the unit label: needs a device): rows of the thin GEMM are independent of M
add_executable(test_cuda_gemm_rows tests/test_gemm_rows.cu)
target_include_directories(test_cuda_gemm_rows PRIVATE ${PROJECT_SOURCE_DIR})
set_target_properties(test_cuda_gemm_rows PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
target_link_libraries(test_cuda_gemm_rows PRIVATE ${TONA_CUDART})
add_test(NAME cuda_gemm_rows COMMAND test_cuda_gemm_rows)
set_tests_properties(cuda_gemm_rows PROPERTIES LABELS gpu)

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
add_executable(test_cuda_deltanet tests/test_cuda_deltanet.cu)
target_link_libraries(test_cuda_deltanet PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_deltanet PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_deltanet COMMAND test_cuda_deltanet)

# Types of the grouped expert call follow the layer they belong to (no device needed)
add_executable(test_cuda_moe_tc_types tests/test_cuda_moe_tc_types.cu)
target_include_directories(test_cuda_moe_tc_types PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cuda_moe_tc_types PRIVATE tona_backend_cuda)
set_target_properties(test_cuda_moe_tc_types PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
add_test(NAME cuda_moe_tc_types COMMAND test_cuda_moe_tc_types)
set_tests_properties(cuda_matvec PROPERTIES LABELS gpu)

# The own tensor-core GEMMs of the prefill (dense matrices and grouped experts) against a host computation; need the GPU
foreach(t ik_gemm ik_expert_gemm)
    add_executable(test_cuda_${t} tests/test_cuda_${t}.cu)
    target_include_directories(test_cuda_${t} PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_cuda_${t} PRIVATE tona_backend_cuda)
    set_target_properties(test_cuda_${t} PROPERTIES CUDA_ARCHITECTURES "${TONA_CUDA_ARCHS}")
    add_test(NAME cuda_${t} COMMAND test_cuda_${t})
    set_tests_properties(cuda_${t} PROPERTIES LABELS gpu)
endforeach()
