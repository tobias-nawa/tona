# Tests of the environment, platform and IO utilities (base/; the sources are part of tona_model)
tona_unit_test(runtime_env SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_runtime_env.cpp)
tona_unit_test(omp_guard SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_omp_guard.cpp LIBS OpenMP::OpenMP_CXX)
tona_unit_test(nan_guard SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_nan_guard.cpp
    ${PROJECT_SOURCE_DIR}/server/sampling.cpp)
tona_unit_test(stall SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_stall.cpp)
tona_unit_test(progress SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_progress.cpp ${CMAKE_CURRENT_LIST_DIR}/progress.cpp
    LIBS ${TONA_THREAD_LIB})
tona_unit_test(uring SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_uring.cpp ${TONA_ROWS_SOURCE} LIBS ${TONA_THREAD_LIB})
set_tests_properties(uring PROPERTIES SKIP_RETURN_CODE 77)
