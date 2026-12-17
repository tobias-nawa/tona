# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Every test without a GPU gets its own home, config, data and state directories under the build: a test that
# resolves ~/.config/tona/tona.conf or the install root then writes there and never into the developer's own install.
# GPU tests keep the real home (the HIP and CUDA runtimes keep their kernel caches there). tona_sandbox_tests() goes
# through the tests of a directory and its subdirectories; call it once at the end of a top-level CMakeLists.txt.
function(tona_sandbox_tests dir)
    get_property(tests DIRECTORY ${dir} PROPERTY TESTS)
    foreach(t IN LISTS tests)
        get_property(labels TEST ${t} DIRECTORY ${dir} PROPERTY LABELS)
        if("gpu" IN_LIST labels)
            continue()
        endif()
        set(h ${CMAKE_BINARY_DIR}/test-home/${t})
        file(MAKE_DIRECTORY ${h})
        set_property(TEST ${t} DIRECTORY ${dir} APPEND PROPERTY ENVIRONMENT_MODIFICATION
            HOME=set:${h} XDG_CONFIG_HOME=set:${h}/.config XDG_DATA_HOME=set:${h}/.local/share
            XDG_STATE_HOME=set:${h}/.local/state XDG_CACHE_HOME=set:${h}/.cache USERPROFILE=set:${h}
            APPDATA=set:${h}/AppData/Roaming LOCALAPPDATA=set:${h}/AppData/Local)
    endforeach()
    get_property(subdirs DIRECTORY ${dir} PROPERTY SUBDIRECTORIES)
    foreach(s IN LISTS subdirs)
        tona_sandbox_tests(${s})
    endforeach()
endfunction()
