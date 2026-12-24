# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Shared base libraries and tests of the environment, platform and IO utilities (base/; other sources are part of tona_model)
add_library(tona_base_sha256 STATIC ${CMAKE_CURRENT_LIST_DIR}/sha256.cpp)
target_include_directories(tona_base_sha256 PUBLIC ${PROJECT_SOURCE_DIR})
add_library(tona_base_project_key STATIC ${CMAKE_CURRENT_LIST_DIR}/project_key.cpp)
target_link_libraries(tona_base_project_key PUBLIC tona_base_sha256)
tona_unit_test(project_key SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_project_key.cpp LIBS tona_base_project_key)
tona_unit_test(sha256 SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_sha256.cpp LIBS tona_base_sha256)
tona_unit_test(runtime_env SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_runtime_env.cpp
    ${CMAKE_CURRENT_LIST_DIR}/core_layout.cpp LIBS ${TONA_THREAD_LIB})
tona_unit_test(core_layout SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_core_layout.cpp
    ${CMAKE_CURRENT_LIST_DIR}/core_layout.cpp LIBS ${TONA_THREAD_LIB})
if(NOT APPLE AND NOT MSVC)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        tona_unit_test(omp_guard SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_omp_guard.cpp LIBS OpenMP::OpenMP_CXX)
    endif()
endif()
if(NOT WIN32)  # parent_watch.h is POSIX only: on Windows the supervisor's job ends the server
    tona_unit_test(parent_watch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_parent_watch.cpp LIBS ${TONA_THREAD_LIB})
endif()
tona_unit_test(unknown_env SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_unknown_env.cpp)
tona_unit_test(env_alias SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_env_alias.cpp)
tona_unit_test(vram_in_use SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vram_in_use.cpp)
tona_unit_test(stall SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_stall.cpp)
tona_unit_test(progress SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_progress.cpp ${CMAKE_CURRENT_LIST_DIR}/progress.cpp
    LIBS ${TONA_THREAD_LIB})
tona_unit_test(mem_pressure SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_mem_pressure.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mem_pressure.cpp LIBS ${TONA_THREAD_LIB})
tona_unit_test(uring SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_uring.cpp ${TONA_ROWS_SOURCE} LIBS ${TONA_THREAD_LIB})
set_tests_properties(uring PROPERTIES SKIP_RETURN_CODE 77)

if(WIN32 AND NOT MSVC)
    set_source_files_properties(${PROJECT_SOURCE_DIR}/base/io/uring_win32.cpp PROPERTIES COMPILE_OPTIONS -Wno-unused-private-field)
endif()
