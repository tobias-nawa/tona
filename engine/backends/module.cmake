# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The backends a build links: HIP, Metal, CUDA, and CPU each live in their own subdirectory, and register_builtin()
# (backends/builtin.h) is generated from the backends that registered themselves below.
set(TONA_BACKEND_HIP "AUTO" CACHE STRING "HIP backend: AUTO (when ROCM_PATH/TONA_HIPCXX are set), ON (require), or OFF (disable)")
include(${CMAKE_CURRENT_LIST_DIR}/hip/unit_tests.cmake)
set(TONA_USE_HIP OFF)
if(TONA_BACKEND_HIP STREQUAL "ON")
    if(NOT DEFINED ENV{ROCM_PATH} OR NOT DEFINED ENV{TONA_HIPCXX})
        message(FATAL_ERROR "TONA_BACKEND_HIP=ON requires ROCM_PATH and TONA_HIPCXX in the environment")
    endif()
    set(TONA_USE_HIP ON)
elseif(NOT TONA_BACKEND_HIP STREQUAL "OFF" AND DEFINED ENV{ROCM_PATH} AND DEFINED ENV{TONA_HIPCXX})
    set(TONA_USE_HIP ON)
endif()
if(TONA_USE_HIP)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/hip)
else()
    message(STATUS "ROCM_PATH/TONA_HIPCXX missing: HIP backend skipped (source toolchain/env.sh)")
endif()

option(TONA_BACKEND_METAL "Metal backend for Apple silicon (engine/backends/metal/AGENTS.md)" OFF)
tona_unit_test(metal_arena_lru SOURCES ${CMAKE_CURRENT_LIST_DIR}/metal/tests/test_metal_arena_lru.cpp)
tona_unit_test(metal_arena_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/metal/tests/test_metal_arena_plan.cpp LIBS tona_model)
tona_unit_test(metal_granite_docling_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/metal/tests/test_metal_granite_docling_plan.cpp LIBS tona_model)
tona_unit_test(metal_guards SOURCES ${CMAKE_CURRENT_LIST_DIR}/metal/tests/test_metal_guards.cpp
    ARGS ${CMAKE_CURRENT_LIST_DIR}/metal/kernels)
tona_unit_test(metal_shape_checks SOURCES ${CMAKE_CURRENT_LIST_DIR}/metal/tests/test_metal_shape_checks.cpp LIBS tona_model)
if(APPLE AND TONA_BACKEND_METAL)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/metal)
endif()

# The cpu backend: on every platform, never taken by "auto"
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/cpu)

# CUDA (NVIDIA): off by default; its host-only plan test always runs
option(TONA_BACKEND_CUDA "CUDA backend for NVIDIA GPUs (engine/backends/cuda/AGENTS.md)" OFF)
tona_unit_test(cuda_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_plan.cpp LIBS tona_backend tona_model)
tona_unit_test(inkling_cuda_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/inkling/test_inkling_cuda_plan.cpp LIBS tona_model)
tona_unit_test(inkling_cuda_held SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/inkling/test_inkling_cuda_held.cpp LIBS tona_backend tona_model)
tona_unit_test(inkling_pass_choice SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/inkling/test_inkling_pass_choice.cpp LIBS tona_backend tona_model)
tona_unit_test(inkling_ring_types SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/inkling/test_inkling_ring_types.cpp LIBS tona_backend tona_model)
tona_unit_test(cuda_ministral3_work SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_ministral3_work.cpp LIBS tona_backend tona_model)
tona_unit_test(inkling_cuda_kv_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/inkling/test_inkling_cuda_kv_plan.cpp LIBS tona_model)
include(${PROJECT_SOURCE_DIR}/../installer/kv_plan_sources.cmake)
tona_unit_test(setup_plan_matrix
    SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/cache_rule/test_setup_plan_matrix.cpp ${TONA_KV_PLAN_SOURCES}
    LIBS tona_backend tona_model)
set_tests_properties(setup_plan_matrix PROPERTIES COST 400)
target_include_directories(test_setup_plan_matrix PRIVATE ${PROJECT_SOURCE_DIR}/../installer)
tona_unit_test(kv_cold_stage SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/cache_rule/test_kv_cold_stage.cpp LIBS tona_backend)
tona_unit_test(cold_stage_plan
    SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/cache_rule/test_cold_stage_plan.cpp ${TONA_KV_PLAN_SOURCES}
    LIBS tona_backend tona_model)
target_include_directories(test_cold_stage_plan PRIVATE ${PROJECT_SOURCE_DIR}/../installer)
tona_unit_test(second_chat_setup
    SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_second_chat_setup.cpp ${TONA_KV_PLAN_SOURCES}
    LIBS tona_backend tona_model)
target_include_directories(test_second_chat_setup PRIVATE ${PROJECT_SOURCE_DIR}/../installer)
tona_unit_test(setup_head_rule
    SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/cache_rule/test_setup_head_rule.cpp ${TONA_KV_PLAN_SOURCES}
    LIBS tona_backend tona_model)
target_include_directories(test_setup_head_rule PRIVATE ${PROJECT_SOURCE_DIR}/../installer)
tona_unit_test(ornith_cache SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/cache_rule/test_ornith_cache.cpp LIBS tona_backend tona_model
    ARGS ${CMAKE_CURRENT_LIST_DIR}/../../data/modeldb/models/ornith-1.5-35b-a3b.json)
target_include_directories(test_ornith_cache PRIVATE ${PROJECT_SOURCE_DIR}/../installer)
tona_unit_test(moe_cache_models SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/cache_rule/test_moe_cache_models.cpp LIBS tona_backend tona_model)
target_include_directories(test_moe_cache_models PRIVATE ${PROJECT_SOURCE_DIR}/../installer)
tona_unit_test(grow_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/cache_rule/test_grow_plan.cpp ${TONA_KV_PLAN_SOURCES} LIBS tona_backend tona_model)
target_include_directories(test_grow_plan PRIVATE ${PROJECT_SOURCE_DIR}/../installer)
tona_unit_test(setup_grow_rule SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/cache_rule/test_setup_grow_rule.cpp ${TONA_KV_PLAN_SOURCES} LIBS tona_backend tona_model)
target_include_directories(test_setup_grow_rule PRIVATE ${PROJECT_SOURCE_DIR}/../installer)
tona_unit_test(cuda_kolibri_ops SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_kolibri_ops.cpp LIBS tona_cpu tona_backend)
tona_unit_test(host_exps_tier SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_host_exps_tier.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cuda/pin/host_exps_tier.cpp LIBS tona_backend)
tona_unit_test(inkling_plan_matrix SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/inkling/test_inkling_plan_matrix.cpp
    LIBS tona_backend tona_model
    ARGS ${CMAKE_CURRENT_LIST_DIR}/../../data/modeldb/offer.json)
tona_unit_test(cuda_dll_search SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_dll_search.cpp LIBS tona_model)
tona_unit_test(cuda_lru_replay SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_lru_replay.cpp)
tona_unit_test(cuda_lend_block SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/cache_rule/test_lend_block.cpp)
tona_unit_test(cuda_prices SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_prices.cpp LIBS tona_model)
tona_unit_test(cuda_granite_docling_plan
    SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_granite_docling_plan.cpp LIBS tona_model)
tona_unit_test(cuda_graph_raii SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_graph_raii.cpp)
tona_unit_test(cuda_mrope SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_mrope.cpp)
tona_unit_test(cuda_kv_realloc SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_kv_realloc.cpp)
tona_unit_test(cuda_kv_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_kv_plan.cpp LIBS tona_model)
tona_unit_test(cuda_start_outside SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_start_outside.cpp LIBS tona_backend)
tona_unit_test(cuda_kv_plane_widths SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_kv_plane_widths.cpp LIBS tona_backend tona_model)
tona_unit_test(cuda_prefetch_filter
    SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_prefetch_filter.cpp LIBS tona_backend tona_model)
tona_unit_test(cuda_shape_bounds
    SOURCES ${CMAKE_CURRENT_LIST_DIR}/cuda/tests/unit/test_cuda_shape_bounds.cpp LIBS tona_model)
if(TONA_BACKEND_CUDA)
    add_compile_definitions(TONA_HAVE_CUDA=1)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/cuda)
endif()

# The platform of this build for the defaults that differ per backend (models/inkling/kv_platform.h): the first GPU
# backend of HIP, CUDA, Metal that this build links; tona_model hands the macro to everything that includes it
if(TONA_USE_HIP)
    target_compile_definitions(tona_model PUBLIC TONA_KV_PLATFORM_HIP=1)
elseif(TONA_BACKEND_CUDA)
    target_compile_definitions(tona_model PUBLIC TONA_KV_PLATFORM_CUDA=1)
elseif(APPLE AND TONA_BACKEND_METAL)
    target_compile_definitions(tona_model PUBLIC TONA_KV_PLATFORM_METAL=1)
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
