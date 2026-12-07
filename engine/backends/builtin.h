// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The backends linked into a program. Programs call register_builtin() once at the start of main; CMake generates it
// (backend/register_all.cpp.in, library tona_backends) from the backends the build links, each of which registers its
// own entry, and passes the auto order of backend/auto_order.txt.
#pragma once

namespace tona::backend {

void register_builtin();

}  // namespace tona::backend
