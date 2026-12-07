// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Embedded app icons generated from docs/brand/tona-mark.svg by tools/gen_app_icons.py at build time.
#pragma once

#include <cstdint>
#include <span>

namespace tona::install {

std::span<const uint8_t> tona_icon_svg();
std::span<const uint8_t> tona_icon_png();
std::span<const uint8_t> tona_icon_icns();
std::span<const uint8_t> tona_icon_ico();

}  // namespace tona::install
