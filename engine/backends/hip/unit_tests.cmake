# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Unit tests of the HIP backend's host code that build without the toolchain (KFD parsing, clocks, plans). Included
# before backends/hip/module.cmake: the targets exist before the HIP language is enabled, as their compile commands
# require.
if(NOT MSVC)  # HIP megakernel wait_clock.h uses GCC/Clang __ATOMIC_* builtins
    tona_unit_test(wait_clock SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_wait_clock.cpp)
    tona_unit_test(evict_counter SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_evict_counter.cpp)
endif()
if(NOT APPLE AND NOT WIN32)  # KFD and CLOCK_BOOTTIME are Linux only
    tona_unit_test(kfd_smi SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_kfd_smi.cpp
        ${CMAKE_CURRENT_LIST_DIR}/platform/kfd_smi.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/trace_path.cpp)
    tona_unit_test(hip_probe SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hip_probe.cpp
        ${CMAKE_CURRENT_LIST_DIR}/platform/device_probe.cpp ${CMAKE_CURRENT_LIST_DIR}/platform/cu_mask.cpp)
endif()
tona_unit_test(gtt_budget SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_gtt_budget.cpp)
tona_unit_test(kv_place SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_kv_place.cpp)
tona_unit_test(prefill_order SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_prefill_order.cpp)
tona_unit_test(prefill_yield SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_prefill_yield.cpp)
tona_unit_test(wall_clock_rate SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_wall_clock_rate.cpp)
tona_unit_test(poll_budget SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_poll_budget.cpp)
tona_unit_test(cu_mask SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_cu_mask.cpp
    ${CMAKE_CURRENT_LIST_DIR}/platform/cu_mask.cpp)
tona_unit_test(hip_desktop_stability SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hip_desktop_stability.cpp
    ${CMAKE_CURRENT_LIST_DIR}/platform/cu_mask.cpp LIBS tona_backend)
tona_unit_test(pcie_link SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_pcie_link.cpp
    ${CMAKE_CURRENT_LIST_DIR}/platform/pcie_link.cpp)
tona_unit_test(sysfs_vram SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_sysfs_vram.cpp)
if(NOT MSVC)  # backends/hip/kernels/prefill_check.h uses __builtin_inff
    tona_unit_test(pf_check SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_pf_check.cpp)
endif()
tona_unit_test(class_lru SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_class_lru.cpp)
tona_unit_test(expert_parts SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_expert_parts.cpp LIBS tona_model)
tona_unit_test(mega_extra SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_mega_extra.cpp
    ${CMAKE_CURRENT_LIST_DIR}/runtime/mega_extra.cpp)
tona_unit_test(trace_path SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_trace_path.cpp
    ${CMAKE_CURRENT_LIST_DIR}/platform/trace_path.cpp)
tona_unit_test(prompt_list SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_prompt_list.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tools/tona_prompt_list.cpp)
tona_unit_test(kolibri_ops SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_kolibri_ops.cpp LIBS tona_cpu)
tona_unit_test(granite_docling_hip_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_granite_docling_hip_plan.cpp
    LIBS tona_model)
tona_unit_test(hip_scoped_handle SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hip_scoped_handle.cpp)
tona_unit_test(inkling_vram_plan SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/inkling/test_inkling_vram_plan.cpp)
tona_unit_test(outside_cap SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/inkling/test_outside_cap.cpp LIBS tona_model)
tona_unit_test(hip_shape_checks SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hip_shape_checks.cpp LIBS tona_model)
tona_unit_test(hip_dflash_validate SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hip_dflash_validate.cpp LIBS tona_model)
tona_unit_test(mega_invariants SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_mega_invariants.cpp)
tona_unit_test(hip_matvec_types SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hip_matvec_types.cpp)
tona_unit_test(hip_alignment_guards SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_hip_alignment_guards.cpp
    LIBS tona_model)
