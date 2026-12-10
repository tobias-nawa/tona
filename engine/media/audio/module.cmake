# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Audio input and local speech-to-text (media/audio/): native in-process decoding (WAV, MP3, FLAC, OGG Vorbis,
# OGG Opus via static libopus, OS-native M4A/AAC/MP4 on macOS and Windows), 16 kHz Lanczos-3 resampling,
# diarization merge, OpenAI formatters, and dynamic libtranscribe bridge (issues #47, #723, #730).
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
if(MSVC AND TONA_RELEASE)
    set(OPUS_STATIC_RUNTIME ON CACHE BOOL "" FORCE)
endif()
FetchContent_MakeAvailable(opus)
# The engine compiles with -Werror; pinned third-party C sources are not ours to edit.
if(TARGET opus AND NOT MSVC)
    target_compile_options(opus PRIVATE -Wno-error)
endif()

add_library(tona_audio
    ${CMAKE_CURRENT_LIST_DIR}/wav.cpp
    ${CMAKE_CURRENT_LIST_DIR}/native_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/opus_decode.cpp
    ${PROJECT_SOURCE_DIR}/third_party/audio_codecs_impl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/platform_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/diarize_merge.cpp
    ${CMAKE_CURRENT_LIST_DIR}/format.cpp
    ${CMAKE_CURRENT_LIST_DIR}/transcribe_dyn.cpp
    ${CMAKE_CURRENT_LIST_DIR}/service.cpp)
target_include_directories(tona_audio PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_audio PUBLIC tona_model tona_audio_models PRIVATE Opus::opus)
if(APPLE)
    target_link_libraries(tona_audio PUBLIC "-framework AudioToolbox" "-framework CoreFoundation")
elseif(WIN32)
    target_link_libraries(tona_audio PUBLIC ole32 mfuuid)
else()
    target_link_libraries(tona_audio PUBLIC ${CMAKE_DL_LIBS})
endif()

add_library(fake_libtranscribe SHARED ${CMAKE_CURRENT_LIST_DIR}/tests/fake_libtranscribe.cpp)
target_include_directories(fake_libtranscribe PRIVATE ${PROJECT_SOURCE_DIR})

tona_unit_test(audio_wav SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_wav.cpp LIBS tona_audio
               ARGS ${PROJECT_SOURCE_DIR}/testing/fuzz/seeds/audio)
tona_unit_test(audio_opus SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_opus.cpp LIBS tona_audio Opus::opus)
tona_unit_test(audio_diarize SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_diarize.cpp LIBS tona_audio)
tona_unit_test(audio_format SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_format.cpp LIBS tona_audio)
tona_unit_test(audio_service SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_service.cpp LIBS tona_audio
               ARGS $<TARGET_FILE:fake_libtranscribe>)
add_dependencies(test_audio_service fake_libtranscribe)
