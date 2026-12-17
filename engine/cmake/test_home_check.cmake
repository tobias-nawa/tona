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
if(NOT WIN32)
    execute_process(COMMAND sh -c "command -v systemctl" OUTPUT_VARIABLE found OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(FIND "${found}" "/cmake/test-shims/" at)
    if(at EQUAL -1)
        message(FATAL_ERROR "systemctl resolves to '${found}', not to the shim: a test could reach the real service manager")
    endif()
endif()
message(STATUS "test home sandbox: ok")
