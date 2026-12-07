# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The text mark of sampled prose and its detector (research/88-text-watermark.md); `tona detect` and the sampler share it
add_library(tona_watermark ${CMAKE_CURRENT_LIST_DIR}/mark.cpp ${CMAKE_CURRENT_LIST_DIR}/detect.cpp)
target_include_directories(tona_watermark PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(tona_watermark PUBLIC tona_model)
