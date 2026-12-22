// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The AAC helper with the test-only options (`--lib-dir`, `--any-owner`). The shipped `tona` program refuses them.
#include <cstring>

#include "media/audio/aac_helper.h"
#include "media/audio/aac_proto.h"

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], tona::audio::aac::kHelperArg) != 0) return tona::audio::aac::kExitBadInput;
    return tona::audio::aac::aac_helper_main(argc, argv, true);
}
