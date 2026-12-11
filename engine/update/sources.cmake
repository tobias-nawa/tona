# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Sources of the updater library. Included by engine/CMakeLists.txt and installer/CMakeLists.txt (tona setup does the
# first installation with the same code, so there is one signature check and one download path).
set(TONA_UPDATE_SOURCES)
if(NOT TARGET tona_base_sha256)
    list(APPEND TONA_UPDATE_SOURCES ${CMAKE_CURRENT_LIST_DIR}/../base/sha256.cpp)
endif()
foreach(f crypto minisig manifest keys url config fetch state release activate install switch script_service updater)
    list(APPEND TONA_UPDATE_SOURCES ${CMAKE_CURRENT_LIST_DIR}/${f}.cpp)
endforeach()
if(WIN32)
    list(APPEND TONA_UPDATE_SOURCES ${CMAKE_CURRENT_LIST_DIR}/fsutil_win32.cpp ${CMAKE_CURRENT_LIST_DIR}/proc_win32.cpp)
else()
    list(APPEND TONA_UPDATE_SOURCES ${CMAKE_CURRENT_LIST_DIR}/fsutil.cpp)
endif()
