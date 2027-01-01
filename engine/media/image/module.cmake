# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Media input (media/): images in the API and the vision tower of the mmproj file. Host code, no GPU, no architecture
# identifiers; the HIP encoder lives in backends/hip/vision/
add_library(tona_vision ${CMAKE_CURRENT_LIST_DIR}/image_decode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mmproj.cpp ${CMAKE_CURRENT_LIST_DIR}/preprocess.cpp
    ${CMAKE_CURRENT_LIST_DIR}/image_tokens.cpp ${CMAKE_CURRENT_LIST_DIR}/encoder_ref.cpp
    ${CMAKE_CURRENT_LIST_DIR}/encoder_ref_towers.cpp
    ${CMAKE_CURRENT_LIST_DIR}/gpu/tower_memory.cpp)
target_include_directories(tona_vision PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_vision PUBLIC tona_cpu tona_base_sha256 tona_backend)
add_executable(tona-vision-ref ${CMAKE_CURRENT_LIST_DIR}/tools/tona_vision_ref.cpp)
target_link_libraries(tona-vision-ref PRIVATE tona_vision)
tona_unit_test(vision_decode SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vision_decode.cpp LIBS tona_vision)
tona_unit_test(vision_mmproj SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vision_mmproj.cpp LIBS tona_vision)
tona_unit_test(vision_preprocess SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vision_preprocess.cpp LIBS tona_vision)
tona_unit_test(vision_tokens SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vision_tokens.cpp LIBS tona_vision)
tona_unit_test(vision_encoder SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vision_encoder.cpp LIBS tona_vision)
tona_unit_test(vision_attn_tile SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vision_attn_tile.cpp)
tona_unit_test(vision_tower_memory SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_vision_tower_memory.cpp LIBS tona_vision)
