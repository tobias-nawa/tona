# CUDA path of the Qwen3 embedding model (sm_120 and sm_121 by default). Included from engine/CMakeLists.txt with
# -DTONA_EMBED_CUDA=ON; the sources join the target tona_qwen3_embed, so every program that links it can use the path.
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
# The directory-wide host flags (-march, -Werror) are for the C++ compiler only: nvcc reads "-Werror" with a value
function(tona_host_flags_cxx_only target)
    get_target_property(opts ${target} COMPILE_OPTIONS)
    set(wrapped "")
    foreach(o IN LISTS opts)
        list(APPEND wrapped "$<$<COMPILE_LANGUAGE:CXX>:${o}>")
    endforeach()
    set_target_properties(${target} PROPERTIES COMPILE_OPTIONS "${wrapped}")
endfunction()
set(TONA_EMBED_CUDA_ARCHS "120;121" CACHE STRING "CUDA architectures of the embedding kernels (sm_120: RTX 50, sm_121: DGX Spark)")
tona_host_flags_cxx_only(tona_qwen3_embed)
target_sources(tona_qwen3_embed PRIVATE models/qwen3_embed/cuda/embedder.cu)
set_target_properties(tona_qwen3_embed PROPERTIES CUDA_ARCHITECTURES "${TONA_EMBED_CUDA_ARCHS}" CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
# --fmad=false: a multiply and an add stay two roundings, as in the CPU reference; the kernels write fmaf where the
# reference has std::fma
target_compile_options(tona_qwen3_embed PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_compile_definitions(tona_qwen3_embed PUBLIC TONA_EMBED_CUDA)
target_link_libraries(tona_qwen3_embed PUBLIC CUDA::cudart)
# Each kernel against the CPU primitive; needs a GPU
add_executable(test_qwen3_embed_cuda tests/test_qwen3_embed_cuda.cu)
tona_host_flags_cxx_only(test_qwen3_embed_cuda)
set_target_properties(test_qwen3_embed_cuda PROPERTIES CUDA_ARCHITECTURES "${TONA_EMBED_CUDA_ARCHS}" CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
target_compile_options(test_qwen3_embed_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -Xcompiler=-ffp-contract=off>)
target_include_directories(test_qwen3_embed_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_qwen3_embed_cuda PRIVATE tona_qwen3_embed)
add_test(NAME qwen3_embed_cuda COMMAND test_qwen3_embed_cuda)
set_tests_properties(qwen3_embed_cuda PROPERTIES LABELS gpu)
