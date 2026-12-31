// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Architecture feature macros shared across HIP device translation units.
#pragma once

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
#define TONA_HIP_RDNA3 1
#endif
