# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Updater (update/) and its tests
# Updater (docs/use/update.md): signature check, download, install. Needs OpenSSL for HTTPS and Ed25519; only `tona` and
# the update tests link it, so no other program of the reference build gains the dependency. The httplib macro is
# PUBLIC on purpose: every translation unit of one program must see httplib.h with the same macros.
find_package(OpenSSL REQUIRED)

# the source list is shared with the installer project (installer/CMakeLists.txt)
include(${CMAKE_CURRENT_LIST_DIR}/sources.cmake)
add_library(tona_update ${TONA_UPDATE_SOURCES})
target_include_directories(tona_update PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_definitions(tona_update PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
target_link_libraries(tona_update PUBLIC tona_base_sha256 OpenSSL::SSL OpenSSL::Crypto ${TONA_THREAD_LIB} ${TONA_NET_LIB})
if(WIN32)
    target_link_libraries(tona_update PUBLIC advapi32)
endif()
if(APPLE)
    # httplib takes the trusted roots from the macOS keychain (as from the system CA store on Linux)
    target_link_libraries(tona_update PUBLIC "-framework CoreFoundation" "-framework Security")
endif()
if(TONA_BACKEND_CUDA)
    # Linux builds with the CUDA backend update from the linux-x86_64-cuda release (manifest.h)
    target_compile_definitions(tona_update PUBLIC TONA_PLATFORM_CUDA=1)
endif()
if(WIN32 AND TARGET tona_gpu)
    # Windows builds with the HIP backend update from the windows-x86_64-hip release (manifest.h)
    target_compile_definitions(tona_update PUBLIC TONA_PLATFORM_HIP=1)
endif()
set(TONA_UPDATE_DATA ${PROJECT_SOURCE_DIR}/update/tests/data)
tona_unit_test(update_minisig SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_update_minisig.cpp LIBS tona_update ARGS
    ${TONA_UPDATE_DATA})
tona_unit_test(update_manifest SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_update_manifest.cpp LIBS tona_update ARGS
    ${TONA_UPDATE_DATA})
tona_unit_test(update_fetch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_update_fetch.cpp LIBS tona_update)
tona_unit_test(update_install SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_update_install.cpp LIBS tona_update)
tona_unit_test(update_replace SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_update_replace.cpp LIBS tona_update)
tona_unit_test(update_activate SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_update_activate.cpp LIBS tona_update)
tona_unit_test(update_switch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_update_switch.cpp LIBS tona_update)
tona_unit_test(update_updater SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_update_updater.cpp LIBS tona_update)
add_executable(fake_tona_server ${PROJECT_SOURCE_DIR}/client/tests/fake_tona_server.cpp)
target_include_directories(fake_tona_server PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(fake_tona_server PRIVATE ${TONA_THREAD_LIB} ${TONA_NET_LIB})
tona_unit_test(update_script_service SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_update_script_service.cpp LIBS
    tona_update
               ARGS $<TARGET_FILE:fake_tona_server>)
add_dependencies(test_update_script_service fake_tona_server)
