# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The program `tona` and its library (client/)
# The program `tona`: control centre (ANSI, no UI library), the guided setup (FTXUI), commands without a screen, coding
# agents, background server. It reads and writes the settings with the installer's core (installer/core.cmake), so one
# parser, one catalog and one model download serve the installer and the client.
set(TONA_INSTALLER_CORE_DIR ${PROJECT_SOURCE_DIR}/../installer)
include(${TONA_INSTALLER_CORE_DIR}/core.cmake)
include(${TONA_INSTALLER_CORE_DIR}/setup.cmake)  # `tona setup` and FTXUI
set(TONA_CLIENT_SOURCES ${CMAKE_CURRENT_LIST_DIR}/views/text.cpp ${CMAKE_CURRENT_LIST_DIR}/views/format.cpp
    ${CMAKE_CURRENT_LIST_DIR}/views/server_view.cpp
    ${CMAKE_CURRENT_LIST_DIR}/offer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/reach.cpp
    ${CMAKE_CURRENT_LIST_DIR}/env.cpp ${CMAKE_CURRENT_LIST_DIR}/control.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/doctor.cpp ${CMAKE_CURRENT_LIST_DIR}/commands/doctor_probe.cpp ${CMAKE_CURRENT_LIST_DIR}/settings.cpp
    ${CMAKE_CURRENT_LIST_DIR}/views/ui.cpp ${CMAKE_CURRENT_LIST_DIR}/views/keys.cpp
    ${CMAKE_CURRENT_LIST_DIR}/views/keys_pages.cpp ${CMAKE_CURRENT_LIST_DIR}/views/view.cpp
    ${CMAKE_CURRENT_LIST_DIR}/views/view_util.cpp ${CMAKE_CURRENT_LIST_DIR}/views/view_start.cpp
    ${CMAKE_CURRENT_LIST_DIR}/views/view_states.cpp
    ${CMAKE_CURRENT_LIST_DIR}/views/view_models.cpp ${CMAKE_CURRENT_LIST_DIR}/views/view_models_data.cpp
    ${CMAKE_CURRENT_LIST_DIR}/views/view_settings.cpp ${CMAKE_CURRENT_LIST_DIR}/views/view_modal.cpp
    ${CMAKE_CURRENT_LIST_DIR}/views/screen.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/commands.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/commands_more.cpp ${CMAKE_CURRENT_LIST_DIR}/commands/models_get.cpp ${CMAKE_CURRENT_LIST_DIR}/feed.cpp
    ${CMAKE_CURRENT_LIST_DIR}/app.cpp
    ${CMAKE_CURRENT_LIST_DIR}/app_actions.cpp ${CMAKE_CURRENT_LIST_DIR}/views/term.cpp
    ${CMAKE_CURRENT_LIST_DIR}/poller.cpp ${CMAKE_CURRENT_LIST_DIR}/server_log.cpp ${CMAKE_CURRENT_LIST_DIR}/down_findings.cpp ${CMAKE_CURRENT_LIST_DIR}/agents/agent.cpp
    ${CMAKE_CURRENT_LIST_DIR}/agents/agent_claude.cpp
    ${CMAKE_CURRENT_LIST_DIR}/agents/agent_opencode.cpp ${CMAKE_CURRENT_LIST_DIR}/agents/agent_junie.cpp
    ${CMAKE_CURRENT_LIST_DIR}/agents/agent_pi.cpp ${CMAKE_CURRENT_LIST_DIR}/agents/agent_server.cpp ${CMAKE_CURRENT_LIST_DIR}/agents/agent_project.cpp ${CMAKE_CURRENT_LIST_DIR}/memory_api.cpp ${CMAKE_CURRENT_LIST_DIR}/commands/memory_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/agents/agent_launch.cpp ${CMAKE_CURRENT_LIST_DIR}/agents/agent_lease.cpp
    ${CMAKE_CURRENT_LIST_DIR}/agents/agent_folder.cpp ${CMAKE_CURRENT_LIST_DIR}/commands/service_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/foreground.cpp ${CMAKE_CURRENT_LIST_DIR}/background.cpp
    ${CMAKE_CURRENT_LIST_DIR}/supervisor.cpp ${CMAKE_CURRENT_LIST_DIR}/supervisor_run.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/update_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/update_notice.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/licence_app.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/manage_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/app_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/browser_open.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/completions.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/transcribe_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/ocr_input.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/ocr_blocks.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/ocr_markdown.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/ocr_table_join.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/ocr_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/cache_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/help.cpp
    ${CMAKE_CURRENT_LIST_DIR}/commands/log_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/detect_cmd.cpp
    ${CMAKE_CURRENT_LIST_DIR}/window/window.cpp)
if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 23)
    list(APPEND TONA_CLIENT_SOURCES ${CMAKE_CURRENT_LIST_DIR}/window/window_macos.mm)
    set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/window/window_macos.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    set(TONA_WINDOW_LIBS "-framework Cocoa" "-framework WebKit")
elseif(WIN32)
    list(APPEND TONA_CLIENT_SOURCES ${CMAKE_CURRENT_LIST_DIR}/window/window_win.cpp)
    set(TONA_WINDOW_LIBS user32 ole32 advapi32 shell32 uuid)
else()
    list(APPEND TONA_CLIENT_SOURCES ${CMAKE_CURRENT_LIST_DIR}/window/window_linux.cpp
         ${CMAKE_CURRENT_LIST_DIR}/window/window_linux_tray.cpp)
    set(TONA_WINDOW_LIBS ${CMAKE_DL_LIBS})
endif()
add_library(tona_client STATIC ${TONA_CLIENT_SOURCES})
target_include_directories(tona_client PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_client PUBLIC tona_install_core tona_update tona_watermark tona_base_project_key ${TONA_THREAD_LIB} ${TONA_NET_LIB} ${TONA_WINDOW_LIBS})
add_executable(tona ${PROJECT_SOURCE_DIR}/apps/tona.cpp)
target_link_libraries(tona PRIVATE tona_client tona_setup tona_aac_helper)
tona_embed_win32_manifest(tona)
tona_unit_test(client_update SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_update.cpp LIBS tona_client)
tona_unit_test(agent_commands SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_agent_commands.cpp LIBS tona_client)
tona_unit_test(agent_launch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_agent_launch.cpp LIBS tona_client)
tona_unit_test(agent_wake SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_agent_wake.cpp LIBS tona_client)
tona_unit_test(service_cmd SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_service_cmd.cpp LIBS tona_client)
tona_unit_test(memory_cmd SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_memory_cmd.cpp LIBS tona_client)
tona_unit_test(manage_cmd SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_manage_cmd.cpp LIBS tona_client)
tona_unit_test(manage_paths SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_manage_paths.cpp LIBS tona_client)
# The server that test_background starts is a program of ours (tests/fake_server.cpp), copied as tona-server
add_executable(fake_server ${CMAKE_CURRENT_LIST_DIR}/tests/fake_server.cpp)
tona_unit_test(supervisor SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_supervisor.cpp LIBS tona_client)
tona_unit_test(background SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_background.cpp LIBS tona_client ARGS
    $<TARGET_FILE:fake_server>)
add_dependencies(test_background fake_server)
tona_unit_test(start_watch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_start_watch.cpp LIBS tona_client ARGS
    $<TARGET_FILE:fake_server>)
add_dependencies(test_start_watch fake_server)
tona_unit_test(server_reach SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_server_reach.cpp LIBS tona_client)
# Their time limits belong to what they test: without neighbors that take the processor from them
set_tests_properties(background server_reach PROPERTIES RUN_SERIAL ON)
set_tests_properties(server_reach PROPERTIES COST 500)
tona_unit_test(update_cmd SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_update_cmd.cpp LIBS tona_client)
tona_unit_test(tona_main SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_tona_main.cpp LIBS tona_client ARGS
    $<TARGET_FILE:tona>)
add_dependencies(test_tona_main tona)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The AAC tests start `tona --tona-aac-helper` from their own folder.
    add_dependencies(test_audio_containers tona tona_aac_test_helper)
    add_dependencies(test_audio_aac_isolation tona tona_aac_test_helper)
endif()
tona_unit_test(tona_main_help SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_tona_main_help.cpp LIBS tona_client ARGS
    $<TARGET_FILE:tona>)
add_dependencies(test_tona_main_help tona)
# Both start a stub server on the same test port
set_tests_properties(tona_main tona_main_help PROPERTIES RESOURCE_LOCK tona_main_port)
tona_unit_test(client_text SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_text.cpp LIBS tona_client)
tona_unit_test(client_state SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_state.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_messages SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_messages.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_views SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_views.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_settings_keys SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_settings_keys.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_start_page SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_start_page.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_server_log SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_server_log.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_tui SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_tui.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_models_view SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_models_view.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_commands SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_commands.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_doctor_probe SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_doctor_probe.cpp LIBS tona_client)
tona_unit_test(client_first_start SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_first_start.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_models_get SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_models_get.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_doctor SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_doctor.cpp LIBS tona_client)
tona_unit_test(client_names SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_names.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_release_env SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_release_env.cpp LIBS tona_client)
tona_unit_test(client_update_notice SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_update_notice.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_center SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_center.cpp LIBS tona_client)
tona_unit_test(client_center_update SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_center_update.cpp
               LIBS tona_client)
tona_unit_test(client_switch_back SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_switch_back.cpp LIBS tona_client)
tona_unit_test(client_settings_page SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/views/test_client_settings_page.cpp
               LIBS tona_client ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_save SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_save.cpp LIBS tona_client)
tona_unit_test(client_stub SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_stub.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(client_detect SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_detect.cpp LIBS tona_client)
tona_unit_test(client_api SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_api.cpp LIBS tona_client)
tona_unit_test(client_completions SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_completions.cpp LIBS tona_client)
tona_unit_test(client_transcribe SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_transcribe.cpp LIBS tona_client)
tona_unit_test(client_ocr SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/ocr/test_client_ocr.cpp LIBS tona_client)
tona_unit_test(client_ocr_exit SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/ocr/test_client_ocr_exit.cpp LIBS tona_client)
tona_unit_test(client_ocr_join SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/ocr/test_client_ocr_join.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/../data/contracts/vectors)
tona_unit_test(client_ocr_markdown SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/ocr/test_client_ocr_markdown.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/testing/data)
tona_unit_test(client_help SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_help.cpp LIBS tona_client)
tona_unit_test(client_cache SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_cache.cpp LIBS tona_client)
tona_unit_test(live_switch SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_live_switch.cpp LIBS tona_client
               ARGS ${PROJECT_SOURCE_DIR}/client/tests/data)
tona_unit_test(app_cmd SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_app_cmd.cpp LIBS tona_client)
tona_unit_test(agent_lease SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_agent_lease.cpp LIBS tona_client)
tona_unit_test(client_app_cli SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_client_app_cli.cpp LIBS tona_client)
tona_unit_test(client_env SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_env.cpp LIBS tona_client)
tona_unit_test(client_window SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_window.cpp LIBS tona_client)
tona_unit_test(client_window_tray SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_window_tray.cpp LIBS tona_client)
tona_unit_test(client_security SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_client_security.cpp LIBS tona_client)
tona_unit_test(settings_get SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/commands/test_settings_get.cpp LIBS tona_client)
# The screen walker: every page, dialog and server state of tona at three sizes, with and without color, against a fake
# server and the real poller and updater (tests/walk/). The snapshots are in tests/screens/.
tona_unit_test(screen_walk SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_screen_walk.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tests/walk/walk_world.cpp ${CMAKE_CURRENT_LIST_DIR}/tests/walk/walk_faults.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tests/walk/walk_keys.cpp ${CMAKE_CURRENT_LIST_DIR}/tests/walk/walk_coverage.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tests/walk/walk_screens_start.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tests/walk/walk_screens_pages.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tests/walk/walk_screens_dialogs.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tests/walk/walk_screens_faults.cpp
               LIBS tona_client ARGS ${PROJECT_SOURCE_DIR}/client/tests/data ${PROJECT_SOURCE_DIR}/client/tests/screens)
