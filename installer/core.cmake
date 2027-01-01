# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The installer core (detection, catalog, config, steps, models), a library without a UI. Included by
# installer/CMakeLists.txt (the tests) and engine/CMakeLists.txt (the client tona uses the same config, catalog
# and model download, so there is one parser and one download path). The including project defines `tona_update` first
# finds OpenSSL and Python3 (Interpreter) and includes engine/offer/offer.cmake (tona_offer).
get_filename_component(TONA_INSTALLER_DIR ${CMAKE_CURRENT_LIST_DIR} ABSOLUTE)
get_filename_component(TONA_REPO_DIR ${CMAKE_CURRENT_LIST_DIR}/.. ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
# The model catalog and the expert profiles go into the program (signed with it), generated from
# toolchain/models.toml and toolchain/profiles/
file(GLOB TONA_PROFILES CONFIGURE_DEPENDS ${TONA_REPO_DIR}/toolchain/profiles/*.bin)
set(CATALOG_DATA ${CMAKE_CURRENT_BINARY_DIR}/catalog_data.cpp)
# The end-to-end test build names its own catalog (TONA_E2E_MODELS, engine/CMakeLists.txt); every other build the real one
set(TONA_MODELS_TOML ${TONA_REPO_DIR}/toolchain/models.toml)
if(TONA_E2E_MODELS)
    set(TONA_MODELS_TOML ${TONA_E2E_MODELS})
endif()
add_custom_command(OUTPUT ${CATALOG_DATA}
    COMMAND ${Python3_EXECUTABLE} -I ${TONA_REPO_DIR}/tools/gen_installer_data.py ${CATALOG_DATA} --models ${TONA_MODELS_TOML}
    DEPENDS ${TONA_REPO_DIR}/tools/gen_installer_data.py
            ${TONA_MODELS_TOML} ${TONA_PROFILES}
    COMMENT "Embedding the model catalog and the expert profiles")

set(DESKTOP_ICONS_DATA ${CMAKE_CURRENT_BINARY_DIR}/desktop_icons_data.cpp)
add_custom_command(OUTPUT ${DESKTOP_ICONS_DATA}
    COMMAND ${Python3_EXECUTABLE} -I ${TONA_REPO_DIR}/tools/gen_app_icons.py --cpp ${DESKTOP_ICONS_DATA}
            --svg ${TONA_REPO_DIR}/docs/brand/tona-mark.svg
    DEPENDS ${TONA_REPO_DIR}/tools/gen_app_icons.py
            ${TONA_REPO_DIR}/docs/brand/tona-mark.svg
    COMMENT "Embedding multi-resolution app icons from tona-mark.svg")

# Core without a UI: detection, packages, recommendation, estimate, steps, the flow of the pages and the plan on the
# command line, backend modules
set(TONA_CORE_SOURCES)
foreach(f sys hw speed disk plan config steps report policy/use_policy
         desktop/launcher flow flow_settings space room describe step_text cli_args cli_plan preflight)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/core/${f}.cpp)
endforeach()
foreach(f chips score recommend ranking)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/core/setup/${f}.cpp)
endforeach()
include(${CMAKE_CURRENT_LIST_DIR}/kv_plan_sources.cmake)  # kv_plan, kv_head, unified_room, context_plan
list(APPEND TONA_CORE_SOURCES ${TONA_KV_PLAN_SOURCES})
foreach(f release_base write_atomic catalog licence model_fetch pkgs release_steps)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/core/release/${f}.cpp)
endforeach()
foreach(f autostart port shell_path start unit)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/core/service/${f}.cpp)
endforeach()
foreach(f owner_only user_path git_bash win_proc)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/core/win/${f}.cpp)
endforeach()
foreach(f theme model_list model_list_view progress)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/core/ui/${f}.cpp)
endforeach()
foreach(f hw_nvidia hw_rocm hw_ram hw_macos)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/core/hw/${f}.cpp)
endforeach()
if(WIN32)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/core/hw/hw_win32.cpp)
endif()
if(APPLE)  # the Mac's GPU working set from the Metal device (hw_macos_gpu.mm)
    enable_language(OBJCXX)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/core/hw/hw_macos_gpu.mm)
    set_source_files_properties(${TONA_INSTALLER_DIR}/core/hw/hw_macos_gpu.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
endif()
foreach(f registry hip_gfx1200 metal_apple cuda_nvidia cpu)
    list(APPEND TONA_CORE_SOURCES ${TONA_INSTALLER_DIR}/modules/${f}.cpp)
endforeach()
# Shared engine host memory and reserve helpers: setup counts RAM and VRAM as the engine does
if(NOT TARGET tona_base_host_mem)
    list(APPEND TONA_CORE_SOURCES ${TONA_REPO_DIR}/engine/base/host_mem.cpp)
endif()
if(NOT TARGET tona_core_mem)
    list(APPEND TONA_CORE_SOURCES ${TONA_REPO_DIR}/engine/core/memory/budget.cpp)
endif()
list(APPEND TONA_CORE_SOURCES ${TONA_REPO_DIR}/engine/core/memory/vram_reserve.cpp)
add_library(tona_install_core STATIC ${TONA_CORE_SOURCES} ${CATALOG_DATA} ${DESKTOP_ICONS_DATA})
target_include_directories(tona_install_core PUBLIC ${TONA_INSTALLER_DIR})
target_include_directories(tona_install_core SYSTEM PUBLIC ${TONA_REPO_DIR}/engine/third_party)
target_link_libraries(tona_install_core PUBLIC tona_update tona_offer)
if(TARGET tona_core_mem)
    target_link_libraries(tona_install_core PUBLIC tona_core_mem)
elseif(TARGET tona_base_host_mem)
    target_link_libraries(tona_install_core PUBLIC tona_base_host_mem)
endif()
if(WIN32)
    target_link_libraries(tona_install_core PUBLIC ole32 uuid)
endif()
if(APPLE)
    target_link_libraries(tona_install_core PUBLIC "-framework Metal" "-framework Foundation" "-framework CoreGraphics"
                          "-framework IOKit" "-framework CoreFoundation")
endif()
if(MSVC)
    target_compile_options(tona_install_core PRIVATE /W4)
else()
    target_compile_options(tona_install_core PRIVATE -Wall -Wextra -Werror)
endif()

