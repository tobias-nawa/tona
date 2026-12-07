# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Unit tests: no model, no GPU, no network. The label `unit` is what CI and `just coverage` run (ctest -L unit).
function(tona_unit_test name)
    cmake_parse_arguments(T "" "" "SOURCES;LIBS;ARGS" ${ARGN})
    add_executable(test_${name} ${T_SOURCES})
    target_include_directories(test_${name} PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_${name} PRIVATE ${T_LIBS})
    add_test(NAME ${name} COMMAND test_${name} ${T_ARGS})
    set_tests_properties(${name} PROPERTIES LABELS unit)
endfunction()
