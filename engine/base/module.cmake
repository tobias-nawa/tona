# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Tests of the environment, platform and IO utilities (base/; the sources are part of tona_model)
tona_unit_test(runtime_env SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_runtime_env.cpp
    ${CMAKE_CURRENT_LIST_DIR}/core_layout.cpp LIBS ${TONA_THREAD_LIB})
tona_unit_test(core_layout SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_core_layout.cpp
    ${CMAKE_CURRENT_LIST_DIR}/core_layout.cpp LIBS ${TONA_THREAD_LIB})
if(TONA_USE_HIP)
    tona_unit_test(omp_guard SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_omp_guard.cpp LIBS OpenMP::OpenMP_CXX)
endif()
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
