# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Audio input and local speech-to-text (media/audio/): native in-process decoding (WAV, MP3, FLAC, OGG Vorbis,
# OGG Opus via static libopus, OS-native M4A/AAC/MP4 on macOS and Windows), 16 kHz Lanczos-3 resampling,
# diarization merge, OpenAI formatters, and native audio model service (issues #47, #723, #730, #768).
include(FetchContent)
FetchContent_Declare(opus
    URL https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz
    URL_HASH SHA256=6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM
    EXCLUDE_FROM_ALL)
set(OPUS_BUILD_SHARED_LIBRARY OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(OPUS_INSTALL_PKG_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
set(OPUS_INSTALL_CMAKE_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
set(OPUS_FORTIFY_SOURCE OFF CACHE BOOL "" FORCE)
if(WIN32 AND TONA_RELEASE)
    set(OPUS_STATIC_RUNTIME ON CACHE BOOL "" FORCE)
endif()
FetchContent_MakeAvailable(opus)
# The engine compiles with -Werror; pinned third-party C sources are not ours to edit.
if(TARGET opus AND NOT MSVC)
    target_compile_options(opus PRIVATE -Wno-error)
endif()

# The AAC helper process (tona --tona-aac-helper): small on purpose, linked into the user program `tona` without the
# audio models, and into tona_audio for the tests.
add_library(tona_aac_helper STATIC ${CMAKE_CURRENT_LIST_DIR}/aac_lib.cpp ${CMAKE_CURRENT_LIST_DIR}/aac_helper.cpp
    ${CMAKE_CURRENT_LIST_DIR}/aac_helper_win.cpp ${CMAKE_CURRENT_LIST_DIR}/aac_mf.cpp)
target_include_directories(tona_aac_helper PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_aac_helper PUBLIC ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(tona_aac_helper PUBLIC ole32 mfuuid)
endif()

add_library(tona_audio
    ${CMAKE_CURRENT_LIST_DIR}/wav.cpp
    ${CMAKE_CURRENT_LIST_DIR}/native_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/opus_decode.cpp
    ${PROJECT_SOURCE_DIR}/third_party/audio_codecs_impl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/platform_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/container_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/aiff_caf_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/alac_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/aac_system.cpp
    ${CMAKE_CURRENT_LIST_DIR}/aac_isolate.cpp
    ${CMAKE_CURRENT_LIST_DIR}/aac_isolate_win.cpp
    ${CMAKE_CURRENT_LIST_DIR}/webm_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mp4_demux.cpp
    ${CMAKE_CURRENT_LIST_DIR}/diarize_merge.cpp
    ${CMAKE_CURRENT_LIST_DIR}/format.cpp
    ${CMAKE_CURRENT_LIST_DIR}/service.cpp)
target_include_directories(tona_audio PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_audio PUBLIC tona_model tona_audio_models tona_aac_helper PRIVATE Opus::opus)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(tona_audio PUBLIC ${CMAKE_DL_LIBS})
endif()
if(APPLE)
    target_link_libraries(tona_audio PUBLIC "-framework AudioToolbox" "-framework CoreFoundation")
elseif(WIN32)
    target_link_libraries(tona_audio PUBLIC ole32 mfuuid)
endif()

tona_unit_test(audio_wav SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_wav.cpp LIBS tona_audio
               ARGS ${PROJECT_SOURCE_DIR}/testing/fuzz/seeds/audio)
tona_unit_test(audio_containers SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_containers.cpp LIBS tona_audio
               ARGS ${PROJECT_SOURCE_DIR}/testing/fuzz/seeds/audio)
tona_unit_test(audio_readable_formats SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_readable_formats.cpp LIBS tona_audio
               ARGS ${PROJECT_SOURCE_DIR}/testing/fuzz/seeds/audio)
if(WIN32)
    # The helper stand-ins: the real decoder in the test helper, hostile behavior in the child (AppContainer, job).
    add_executable(tona_aac_test_helper ${CMAKE_CURRENT_LIST_DIR}/tests/aac_test_helper.cpp)
    target_link_libraries(tona_aac_test_helper PRIVATE tona_aac_helper)
    add_executable(tona_aac_win_child ${CMAKE_CURRENT_LIST_DIR}/tests/aac_win_child.cpp)
    target_include_directories(tona_aac_win_child PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(tona_aac_win_child PRIVATE ws2_32)
    tona_unit_test(audio_aac_win_isolation SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_aac_win_isolation.cpp
                   LIBS tona_audio ws2_32 ARGS ${PROJECT_SOURCE_DIR}/testing/fuzz/seeds/audio)
    add_dependencies(test_audio_aac_win_isolation tona_aac_test_helper tona_aac_win_child tona)
    add_dependencies(test_audio_containers tona_aac_test_helper)
    # All four tests share the Tona.AacDecode.Sandbox AppContainer profile and update helper executable DACLs.
    set_tests_properties(audio_wav audio_containers audio_readable_formats audio_aac_win_isolation
                         PROPERTIES RESOURCE_LOCK win_appcontainer)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The AAC helper with the test-only options (the shipped `tona` refuses them).
    add_executable(tona_aac_test_helper ${CMAKE_CURRENT_LIST_DIR}/tests/aac_test_helper.cpp)
    target_link_libraries(tona_aac_test_helper PRIVATE tona_aac_helper)
    tona_unit_test(audio_aac_isolation SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_aac_isolation.cpp LIBS tona_audio
                   ARGS ${PROJECT_SOURCE_DIR}/testing/fuzz/seeds/audio)
endif()
tona_unit_test(audio_opus SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_opus.cpp LIBS tona_audio Opus::opus)
tona_unit_test(audio_diarize SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_diarize.cpp LIBS tona_audio)
tona_unit_test(audio_format SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_format.cpp LIBS tona_audio)
tona_unit_test(audio_service SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_service.cpp LIBS tona_audio)

# Needs the Cohere Transcribe 2.0 file and two speech clips from work/ (the test skips when one is missing)
set(TONA_AUDIO_WORK ${PROJECT_SOURCE_DIR}/../work)
set(TONA_COHERE_MODEL ${TONA_AUDIO_WORK}/models/audio/cohere-transcribe-2.0/cohere-transcribe-2.0-Q8_0.gguf
    CACHE FILEPATH "Cohere Transcribe 2.0 GGUF for the language-change test")
set(TONA_CLIP_DE ${TONA_AUDIO_WORK}/bench/audio/de_de/3702978878419561855.wav
    CACHE FILEPATH "German speech clip (FLEURS) for the language-change test")
set(TONA_CLIP_EN ${TONA_AUDIO_WORK}/bench/audio/en_us/9327483361259434782.wav
    CACHE FILEPATH "English speech clip (FLEURS) for the language-change test")
# Built and linted everywhere; the test reports a skip (77) when a file is missing
tona_unit_test(audio_language_change SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_language_change.cpp
               LIBS tona_audio ARGS ${TONA_COHERE_MODEL} ${TONA_CLIP_DE} ${TONA_CLIP_EN})
# Needs the real model and clips: label `model`, so `ctest -L unit` (CI, coverage) leaves it out; built always for tidy
set_tests_properties(audio_language_change PROPERTIES LABELS model SKIP_RETURN_CODE 77)
