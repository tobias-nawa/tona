# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Server (server/): the chat and API library (tona_chat_lib), the source list of tona-server (TONA_SERVER_SOURCES;
# the program is defined in apps/module.cmake) and the tests that compile server sources
set(TONA_SERVER_SOURCES
    ${PROJECT_SOURCE_DIR}/apps/tona_server.cpp ${CMAKE_CURRENT_LIST_DIR}/drafter_factory.cpp
    ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp
    ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
    ${CMAKE_CURRENT_LIST_DIR}/routes/embeddings.cpp ${CMAKE_CURRENT_LIST_DIR}/routes/forget.cpp
    ${CMAKE_CURRENT_LIST_DIR}/audio/routes_audio.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ocr/ocr_service.cpp ${CMAKE_CURRENT_LIST_DIR}/ocr/mineru_reader.cpp ${CMAKE_CURRENT_LIST_DIR}/ocr/card_host.cpp ${CMAKE_CURRENT_LIST_DIR}/ocr/standalone_host.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ocr/routes_ocr.cpp
    ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tona_v1/ledger_export.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tona_v1/memory_routes.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tona_v1/routes_v1.cpp
    ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cli/server_cli.cpp
    ${CMAKE_CURRENT_LIST_DIR}/job.cpp
    ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
    ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
    ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
    ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp
    ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
    ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
    ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
    ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
    ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/warm_up.cpp
    ${CMAKE_CURRENT_LIST_DIR}/warm_up_text.cpp)
set(TONA_CHAT_REGISTER_DECLS "")
set(TONA_CHAT_REGISTER_CALLS "")
foreach(m IN LISTS TONA_MODEL_MODULES)
    string(APPEND TONA_CHAT_REGISTER_DECLS "void register_chat_${m}();\n")
    string(APPEND TONA_CHAT_REGISTER_CALLS "    register_chat_${m}();\n")
endforeach()
configure_file(${PROJECT_SOURCE_DIR}/models/chat/register_all.cpp.in ${CMAKE_BINARY_DIR}/models_chat_register_all.cpp
               @ONLY)

add_library(tona_chat_lib ${PROJECT_SOURCE_DIR}/models/chat/chat.cpp ${PROJECT_SOURCE_DIR}/models/chat/chat_format.cpp
    ${CMAKE_BINARY_DIR}/models_chat_register_all.cpp
    ${PROJECT_SOURCE_DIR}/models/chat/chat_qwen3_render.cpp ${PROJECT_SOURCE_DIR}/models/chat/chat_qwen3_parser.cpp
    ${PROJECT_SOURCE_DIR}/models/chat/chat_qwen4.cpp
    ${TONA_MODEL_CHAT_SOURCES}
    ${CMAKE_CURRENT_LIST_DIR}/api.cpp
    ${CMAKE_CURRENT_LIST_DIR}/api_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/api_openai.cpp
    ${CMAKE_CURRENT_LIST_DIR}/api_image.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_images.cpp
    ${CMAKE_CURRENT_LIST_DIR}/schema/schema_compile.cpp ${CMAKE_CURRENT_LIST_DIR}/schema/schema_automaton.cpp
    ${CMAKE_CURRENT_LIST_DIR}/schema/schema_mask.cpp)
target_include_directories(tona_chat_lib PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_chat_lib PUBLIC tona_vision tona_audio tona_watermark tona_mineru_pipeline tona_mineru_models)
add_executable(test_chat ${CMAKE_CURRENT_LIST_DIR}/tests/test_chat.cpp)
target_link_libraries(test_chat PRIVATE tona_chat_lib)
add_test(NAME chat COMMAND test_chat)
add_executable(test_chat_no_tools ${CMAKE_CURRENT_LIST_DIR}/tests/families/test_chat_no_tools.cpp)
target_link_libraries(test_chat_no_tools PRIVATE tona_chat_lib)
add_test(NAME chat_no_tools COMMAND test_chat_no_tools)
add_executable(test_suffix_index ${CMAKE_CURRENT_LIST_DIR}/tests/test_suffix_index.cpp
    ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp)
target_include_directories(test_suffix_index PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME suffix_index COMMAND test_suffix_index)
add_executable(test_answer_start ${CMAKE_CURRENT_LIST_DIR}/tests/families/test_answer_start.cpp)
target_link_libraries(test_answer_start PRIVATE tona_chat_lib)
add_test(NAME answer_start COMMAND test_answer_start)
add_executable(test_memory_requests ${CMAKE_CURRENT_LIST_DIR}/tests/families/test_memory_requests.cpp)
target_link_libraries(test_memory_requests PRIVATE tona_chat_lib tona_context)
add_test(NAME memory_requests COMMAND test_memory_requests)
set_tests_properties(chat chat_no_tools suffix_index answer_start memory_requests PROPERTIES LABELS unit)
tona_unit_test(drafter_status
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/routes/test_drafter_status.cpp
               LIBS ${TONA_THREAD_LIB})
tona_unit_test(preempt
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_preempt PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(room
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/scheduler/test_room.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_room PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(prefill_slice
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_prefill_slice.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
               ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
               ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
               ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
               ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_prefill_slice PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(prefill_layer_yield
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_prefill_layer_yield.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
               ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
               ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
               ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
               ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_prefill_layer_yield PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(image_wait
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/scheduler/test_image_wait.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
               ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
               ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
               ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
               ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_image_wait PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(prefill_interleave
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_prefill_interleave.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
               ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
               ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
               ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
               ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_prefill_interleave PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(draft_state
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_draft_state.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp ${CMAKE_CURRENT_LIST_DIR}/warm_up.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/warm_up_text.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_draft_state PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(watermark SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_watermark.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
               LIBS tona_watermark ARGS ${PROJECT_SOURCE_DIR}/testing/data/public_domain_prose.txt)
tona_unit_test(watermark_gen
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_watermark_gen.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
               ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
               ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
               ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
               ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_watermark_gen PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(api_anthropic SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_api_anthropic.cpp LIBS tona_chat_lib)
tona_unit_test(api_openai SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_api_openai.cpp LIBS tona_chat_lib)
tona_unit_test(json_schema SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_json_schema.cpp LIBS tona_chat_lib)
tona_unit_test(json_schema_order SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/schema/test_json_schema_order.cpp LIBS tona_chat_lib)
tona_unit_test(json_schema_limits SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_json_schema_limits.cpp LIBS tona_chat_lib)
tona_unit_test(json_schema_gen
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_json_schema_gen.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
               ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
               ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB})
target_link_options(test_json_schema_gen PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(api_common SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_api_common.cpp LIBS tona_chat_lib)
tona_unit_test(chat_families SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/families/test_chat_families.cpp LIBS tona_chat_lib)
tona_unit_test(message_seams SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/families/test_message_seams.cpp LIBS tona_chat_lib)
tona_unit_test(chat_think_call SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/families/test_chat_think_call.cpp LIBS tona_chat_lib)
tona_unit_test(stop_match SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/families/test_stop_match.cpp)
tona_unit_test(turn_length SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/scheduler/test_turn_length.cpp)
tona_unit_test(api_images SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_api_images.cpp LIBS tona_chat_lib)
tona_unit_test(image_prompt SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_image_prompt.cpp
    ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp LIBS tona_chat_lib tona_model)
tona_unit_test(image_rows SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_image_rows.cpp LIBS tona_vision)
tona_unit_test(kv_pool
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_kv_pool.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_kv_pool PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(sampling SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_sampling.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp)
tona_unit_test(http_util SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_http_util.cpp
    ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp LIBS ${TONA_THREAD_LIB} ${TONA_NET_LIB})
tona_unit_test(request_guard SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_request_guard.cpp
    ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp)
tona_unit_test(server_cli SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_server_cli.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cli/server_cli.cpp)
tona_unit_test(hold_policy SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_hold_policy.cpp
    ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp LIBS ${TONA_THREAD_LIB})
tona_unit_test(warm_up SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_warm_up.cpp
               ${CMAKE_CURRENT_LIST_DIR}/warm_up_text.cpp)
tona_unit_test(lifecycle SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_lifecycle.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tests/test_lifecycle_pool.cpp
    ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp LIBS ${TONA_THREAD_LIB})
tona_unit_test(pressure_eviction
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_pressure_eviction.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp
               ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_pressure_eviction PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(model_scheduler
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp
               ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_model_scheduler PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(request_http
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/sampling/test_request_http.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp
               ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_request_http PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(model_pool SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_model_pool.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tests/test_model_pool_spec.cpp
    ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp
    ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
    ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
    ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
    ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
    ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
    ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
    ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
    ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
    ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp ${PROJECT_SOURCE_DIR}/base/progress.cpp
    LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_model_pool PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(lifecycle_routes
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_lifecycle_routes.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_lifecycle_routes PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(forget_routes
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/routes/test_forget_routes.cpp ${CMAKE_CURRENT_LIST_DIR}/routes/forget.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_forget_routes PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(routes_openai
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_routes_openai PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(embeddings_routes
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_embeddings_routes.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes/embeddings.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context tona_qwen3_embed ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_embeddings_routes PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(routes_audio
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_routes_audio.cpp
               ${CMAKE_CURRENT_LIST_DIR}/audio/routes_audio.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_routes_audio PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(routes_ocr
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/ocr/tests/test_routes_ocr.cpp
               ${CMAKE_CURRENT_LIST_DIR}/ocr/routes_ocr.cpp
               ${CMAKE_CURRENT_LIST_DIR}/ocr/ocr_service.cpp
               ${CMAKE_CURRENT_LIST_DIR}/ocr/mineru_reader.cpp ${CMAKE_CURRENT_LIST_DIR}/ocr/card_host.cpp ${CMAKE_CURRENT_LIST_DIR}/ocr/standalone_host.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB}
               ARGS ${PROJECT_SOURCE_DIR}/models/mineru/tests/data ${PROJECT_SOURCE_DIR}/../data/contracts/vectors)
target_link_options(test_routes_ocr PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
# Real model on recorded pages; skips itself without the GGUF files and the page images
tona_unit_test(ocr_real_pages
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/ocr/tests/test_ocr_real_pages.cpp
               ${CMAKE_CURRENT_LIST_DIR}/ocr/mineru_reader.cpp
               LIBS tona_mineru_pipeline tona_mineru_models tona_vision tona_cpu ${TONA_THREAD_LIB}
               ARGS ${PROJECT_SOURCE_DIR}/models/mineru/tests/data ${PROJECT_SOURCE_DIR}/../work/tmp/ocr-eval/pages
                    ${PROJECT_SOURCE_DIR}/../work/models/mineru-2.5-pro)
# Development tool: a whole page through the pipeline with the seconds of each stage
add_executable(mineru_time EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/ocr/tests/time_page.cpp)
target_link_libraries(mineru_time PRIVATE tona_mineru_pipeline tona_mineru_models tona_vision tona_cpu ${TONA_THREAD_LIB})
tona_unit_test(context_hook
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_context_hook.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tests/test_context_images.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/tests/test_context_client.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/tests/test_context_memory.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/tests/test_context_chat_tag.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tests/test_context_shutdown.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp
               ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
               ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
               ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_context_hook PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(tona_v1
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_tona_v1.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tests/test_tona_v1_ledger_tenant.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/tests/test_memory_routes_http.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/ledger_export.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/memory_routes.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/routes_v1.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_tona_v1 PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(image_tags SOURCES ${CMAKE_CURRENT_LIST_DIR}/cache/tests/test_image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp)
tona_unit_test(pyjson SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_pyjson.cpp LIBS tona_chat_lib)
tona_unit_test(checkpoint_file SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_checkpoint_file.cpp
    ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp)
tona_unit_test(disk_writer SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_disk_writer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp LIBS ${TONA_THREAD_LIB})
tona_unit_test(forget_chat SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/prompt_cache/test_forget_chat.cpp
    ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp LIBS ${TONA_THREAD_LIB})
tona_unit_test(disk_stale SOURCES ${CMAKE_CURRENT_LIST_DIR}/cache/tests/test_disk_stale.cpp
    ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp LIBS ${TONA_THREAD_LIB})
tona_unit_test(prompt_cache
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp
               ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_prompt_cache PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(snap_layout_default
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/prompt_cache/test_snap_layout_default.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp
               ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_snap_layout_default PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(prompt_cache_recovery
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_prompt_cache_recovery.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp
               ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_prompt_cache_recovery PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(prompt_cache_transient
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/prompt_cache/test_prompt_cache_transient.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp
               ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_prompt_cache_transient PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(checkpoint_pieces
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/prompt_cache/test_checkpoint_pieces.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp
               ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_checkpoint_pieces PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(pieces_job
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/prompt_cache/test_pieces_job.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp
               ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_pieces_job PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(displace_interleaved
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/prompt_cache/test_displace_interleaved.cpp ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp
               ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_displace_interleaved PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(stop_save SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/prompt_cache/test_stop_save.cpp)
tona_unit_test(checkpoint_policy
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_checkpoint_policy.cpp
               ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
               ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp
               ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
               ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
               ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB})
target_link_options(test_checkpoint_policy PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(pass_cost_model
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${CMAKE_CURRENT_LIST_DIR}/warm_up.cpp ${CMAKE_CURRENT_LIST_DIR}/warm_up_text.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB})
target_link_options(test_pass_cost_model PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(idle_recal
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_idle_recal.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
               ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_idle_recal PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(engine_error_recovery
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_engine_error_recovery.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp
               ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp
               ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_engine_error_recovery PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(run_split SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_run_split.cpp)
tona_unit_test(drafter_options SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_drafter_options.cpp LIBS tona_model)
tona_unit_test(generator_serial
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_generator_serial.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB})
target_link_options(test_generator_serial PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(request_fields SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/sampling/test_request_fields.cpp LIBS tona_chat_lib)
target_compile_definitions(test_request_fields PRIVATE TONA_SERVER_SRC="${CMAKE_CURRENT_LIST_DIR}")
tona_unit_test(sampling_shaped
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/sampling/test_sampling_shaped.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB})
target_link_options(test_sampling_shaped PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(job SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_job.cpp ${CMAKE_CURRENT_LIST_DIR}/job.cpp LIBS
    ${TONA_THREAD_LIB} ${TONA_NET_LIB})
# Environment read once per process: two scenarios as two processes
tona_unit_test(request_options SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_request_options.cpp
    ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp LIBS tona_chat_lib ${TONA_THREAD_LIB} ${TONA_NET_LIB}
             ARGS defaults)
add_test(NAME request_options_temperature COMMAND test_request_options temperature)
set_tests_properties(request_options_temperature PROPERTIES LABELS unit)
tona_unit_test(nan_guard SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_nan_guard.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp)
tona_unit_test(lilicorr
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_lilicorr.cpp
               ${CMAKE_CURRENT_LIST_DIR}/drafter_factory.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp ${CMAKE_CURRENT_LIST_DIR}/draft.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/verify.cpp ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp
                       ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               LIBS tona_cpu tona_chat_lib ${TONA_THREAD_LIB})
# When ROCm is active, TONA_SERVER_SOURCES are compiled as HIP
target_link_options(test_lilicorr PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(think_http
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/sampling/test_think_http.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_think_http PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)
tona_unit_test(loop_stop_http
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/sampling/test_loop_stop_http.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_preempt.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_turn.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_loop_stop_http PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)

tona_unit_test(logprobs_http
               SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/sampling/test_logprobs_http.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_status.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_common.cpp
               ${CMAKE_CURRENT_LIST_DIR}/routes_openai.cpp ${CMAKE_CURRENT_LIST_DIR}/routes_anthropic.cpp
               ${CMAKE_CURRENT_LIST_DIR}/context/context_hook.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_scope.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_words.cpp ${CMAKE_CURRENT_LIST_DIR}/context/context_rewrite.cpp
               ${CMAKE_CURRENT_LIST_DIR}/tona_v1/job_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_options.cpp
               ${CMAKE_CURRENT_LIST_DIR}/lifecycle.cpp ${CMAKE_CURRENT_LIST_DIR}/model_pool.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/model_scheduler.cpp
               ${CMAKE_CURRENT_LIST_DIR}/http_util.cpp
               ${CMAKE_CURRENT_LIST_DIR}/request_guard.cpp ${CMAKE_CURRENT_LIST_DIR}/system_status.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/engine_forget.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/engine_card.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/idle_recal.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/prefill_interleave.cpp ${CMAKE_CURRENT_LIST_DIR}/scheduler/displace_admit.cpp ${CMAKE_CURRENT_LIST_DIR}/image_rows.cpp
               ${CMAKE_CURRENT_LIST_DIR}/engine_report.cpp ${CMAKE_CURRENT_LIST_DIR}/hold_controller.cpp
               ${CMAKE_CURRENT_LIST_DIR}/job.cpp ${CMAKE_CURRENT_LIST_DIR}/generator.cpp
               ${CMAKE_CURRENT_LIST_DIR}/scheduler/pass_cost_model.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prefill.cpp ${CMAKE_CURRENT_LIST_DIR}/prefill_warm.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/displace.cpp
               ${CMAKE_CURRENT_LIST_DIR}/prompt_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/disk_writer.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/disk_writer_owner.cpp
               ${CMAKE_CURRENT_LIST_DIR}/checkpoint_file.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/image_tags.cpp ${CMAKE_CURRENT_LIST_DIR}/cache/prefix_store.cpp
               ${CMAKE_CURRENT_LIST_DIR}/draft.cpp ${CMAKE_CURRENT_LIST_DIR}/verify.cpp
               ${CMAKE_CURRENT_LIST_DIR}/sampling.cpp ${CMAKE_CURRENT_LIST_DIR}/suffix.cpp
               ${PROJECT_SOURCE_DIR}/base/progress.cpp
               LIBS tona_cpu tona_chat_lib tona_context ${TONA_THREAD_LIB} ${TONA_NET_LIB})
target_link_options(test_logprobs_http PRIVATE $<$<LINK_LANGUAGE:HIP>:-fopenmp>)

add_executable(test_loop_guard ${CMAKE_CURRENT_LIST_DIR}/tests/signals/test_loop_guard.cpp)
target_include_directories(test_loop_guard PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME loop_guard COMMAND test_loop_guard)
set_tests_properties(loop_guard PROPERTIES LABELS unit)
