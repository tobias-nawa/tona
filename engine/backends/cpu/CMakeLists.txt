# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The cpu backend: plain C++ on top of the CPU reference, linked into the programs on every platform through
# tona_backends (backends/module.cmake); "auto" never takes it
add_library(tona_backend_cpu STATIC cpu_backend.cpp register.cpp)
target_include_directories(tona_backend_cpu PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_backend_cpu PUBLIC tona_backend tona_cpu tona_qwen3_embed tona_audio_models)
set_property(GLOBAL APPEND PROPERTY TONA_REGISTERED_BACKENDS tona::backend::cpu)
set_property(GLOBAL APPEND PROPERTY TONA_BACKEND_LIBS tona_backend_cpu)
tona_unit_test(cpu_image_rows SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_cpu_image_rows.cpp LIBS tona_backend_cpu)
