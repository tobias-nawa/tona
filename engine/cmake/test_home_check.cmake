# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Test of test_home.cmake: run as `cmake -DEXPECT=<build>/test-home -P`, fails unless HOME and the XDG directories of
# the test point below EXPECT, so a test can never reach the developer's own ~/.config/tona again (#1339).
foreach(var HOME XDG_CONFIG_HOME XDG_DATA_HOME XDG_STATE_HOME)
    string(FIND "$ENV{${var}}" "${EXPECT}/" at)
    if(NOT at EQUAL 0)
        message(FATAL_ERROR "${var}=$ENV{${var}} is not below ${EXPECT}: the test home sandbox is not active")
    endif()
endforeach()
message(STATUS "test home sandbox: ok")
