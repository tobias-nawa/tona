# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The files of the setup's context planner, named once: the installer core (core.cmake) and the engine's plan-matrix
# test (engine/backends/module.cmake) both compile exactly these, so a file added to the planner cannot be missing from
# one of them.
get_filename_component(_tona_kv_plan_dir ${CMAKE_CURRENT_LIST_DIR}/core ABSOLUTE)
set(TONA_KV_PLAN_SOURCES)
foreach(f setup/kv_plan setup/kv_head setup/unified_room setup/ministral_cuda setup/ornith_plan setup/lone_cost setup/hip_slot_state setup/q4_rule setup/grow_rule setup/ministral_hip setup/second_chat_plan setup/unified_second_chat setup/host_note setup/other_engine setup/inkling_buffers context_plan)
    list(APPEND TONA_KV_PLAN_SOURCES ${_tona_kv_plan_dir}/${f}.cpp)
endforeach()
