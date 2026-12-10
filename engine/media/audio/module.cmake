# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Audio input and local speech-to-text (media/audio/): native in-process decoding (WAV, MP3, FLAC, OGG Vorbis,
# OS-native M4A/AAC/MP4 on macOS and Windows), 16 kHz Lanczos-3 resampling, diarization merge, OpenAI formatters,
# and dynamic libtranscribe bridge (issues #47, #723).
add_library(tona_audio
    ${CMAKE_CURRENT_LIST_DIR}/wav.cpp
    ${CMAKE_CURRENT_LIST_DIR}/native_decode.cpp
    ${PROJECT_SOURCE_DIR}/third_party/audio_codecs_impl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/platform_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/diarize_merge.cpp
    ${CMAKE_CURRENT_LIST_DIR}/format.cpp
    ${CMAKE_CURRENT_LIST_DIR}/transcribe_dyn.cpp
    ${CMAKE_CURRENT_LIST_DIR}/service.cpp)
target_include_directories(tona_audio PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_audio PUBLIC tona_model tona_audio_models)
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
tona_unit_test(audio_diarize SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_diarize.cpp LIBS tona_audio)
tona_unit_test(audio_format SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_format.cpp LIBS tona_audio)
tona_unit_test(audio_service SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_audio_service.cpp LIBS tona_audio
               ARGS $<TARGET_FILE:fake_libtranscribe>)
add_dependencies(test_audio_service fake_libtranscribe)
