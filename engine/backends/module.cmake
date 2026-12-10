# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The backends a build links: Metal and CUDA as their own CMake project directory, and register_builtin() of the programs that
# create a backend (backends/builtin.h), generated from the backends that registered themselves above
option(TONA_BACKEND_METAL "Metal backend for Apple silicon (engine/backends/metal/AGENTS.md)" OFF)
tona_unit_test(metal_granite_docling_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/metal/tests/test_metal_granite_docling_plan.cpp LIBS tona_model)
tona_unit_test(metal_guards SOURCES ${CMAKE_CURRENT_LIST_DIR}/metal/tests/test_metal_guards.cpp)
if(APPLE AND TONA_BACKEND_METAL)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/metal)
endif()

# The cpu backend: on every platform, never taken by "auto"
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/cpu)

# CUDA (NVIDIA): off by default; its host-only plan test always runs
option(TONA_BACKEND_CUDA "CUDA backend for NVIDIA GPUs (engine/backends/cuda/AGENTS.md)" OFF)
tona_unit_test(cuda_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/test_cuda_plan.cpp LIBS tona_backend tona_model)
tona_unit_test(inkling_cuda_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/test_inkling_cuda_plan.cpp LIBS tona_model)
tona_unit_test(cuda_kolibri_ops SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/test_cuda_kolibri_ops.cpp LIBS tona_cpu tona_backend)
tona_unit_test(cuda_dll_search SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/test_dll_search.cpp LIBS tona_model)
tona_unit_test(cuda_prices SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/test_cuda_prices.cpp LIBS tona_model)
tona_unit_test(cuda_granite_docling_plan
    SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/test_cuda_granite_docling_plan.cpp LIBS tona_model)
tona_unit_test(cuda_graph_raii SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/test_cuda_graph_raii.cpp)
tona_unit_test(cuda_kv_realloc SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/test_cuda_kv_realloc.cpp)
if(TONA_BACKEND_CUDA)
    add_compile_definitions(TONA_HAVE_CUDA=1)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/cuda)
endif()

# register_builtin() of the programs that create a backend (backends/builtin.h): one call per backend this build links,
# in no order of their own; "auto" ranks the usable ones by tier, then by backends/auto_order.txt
get_property(TONA_REGISTERED_BACKENDS GLOBAL PROPERTY TONA_REGISTERED_BACKENDS)
get_property(TONA_BACKEND_LIBS GLOBAL PROPERTY TONA_BACKEND_LIBS)
set(TONA_REGISTER_DECLS "")
set(TONA_REGISTER_CALLS "")
foreach(ns IN LISTS TONA_REGISTERED_BACKENDS)
    string(APPEND TONA_REGISTER_DECLS "namespace ${ns} {\nvoid register_backend();\n}\n")
    string(APPEND TONA_REGISTER_CALLS "    ${ns}::register_backend();\n")
endforeach()
file(STRINGS ${CMAKE_CURRENT_LIST_DIR}/auto_order.txt TONA_AUTO_ORDER_NAMES REGEX "^[^#]")
list(TRANSFORM TONA_AUTO_ORDER_NAMES REPLACE "^(.+)$" "\"\\1\"")
list(JOIN TONA_AUTO_ORDER_NAMES ", " TONA_AUTO_ORDER)
configure_file(${CMAKE_CURRENT_LIST_DIR}/register_all.cpp.in ${CMAKE_CURRENT_BINARY_DIR}/register_all.cpp @ONLY)
add_library(tona_backends STATIC ${CMAKE_CURRENT_BINARY_DIR}/register_all.cpp)
target_link_libraries(tona_backends PUBLIC tona_backend ${TONA_BACKEND_LIBS})
