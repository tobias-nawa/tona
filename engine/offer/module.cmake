# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Offer data shared with tona setup (installer/CMakeLists.txt includes offer.cmake too) and its test
find_package(Python3 REQUIRED COMPONENTS Interpreter)
include(${CMAKE_CURRENT_LIST_DIR}/offer.cmake)
tona_unit_test(offer SOURCES ${CMAKE_CURRENT_LIST_DIR}/tests/test_offer.cpp LIBS tona_offer)
