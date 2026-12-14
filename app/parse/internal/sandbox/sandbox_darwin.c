// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Seatbelt wrapper for tona-parse on macOS; see sandbox_darwin.go for the profile and limits.
#include <sandbox.h>
#include <stdlib.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
int tona_apply_seatbelt(const char* profile, char** errbuf) { return sandbox_init(profile, 0, errbuf); }

void tona_free_seatbelt_error(char* errbuf) {
    if (errbuf != NULL) {
        sandbox_free_error(errbuf);
    }
}
#pragma clang diagnostic pop

void tona_free_cstring(char* p) { free(p); }
