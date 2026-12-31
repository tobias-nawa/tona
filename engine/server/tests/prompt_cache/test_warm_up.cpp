// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The text and switch of the warm-up after the load (server/warm_up.h)
#include <cstdio>

#include "server/cache/warm_up.h"
#include "testing/test_support.h"

using namespace tona::server;

static int fails = 0;

static void check(bool ok, const char* what) {
    if (!ok) std::printf("failed: %s\n", what), fails++;
}

int main() {
    const std::string t = warm_up_text();
    check(t.size() >= 1400 && t.size() < 1600, "about 350 tokens of text (4 characters per token)");
    check(t == warm_up_text(), "the text is fixed");
    check(!t.contains("<|") && !t.contains("<think>"), "no special-token marker");
    check(t.starts_with("int add_0("), "starts with code, never with a chat-template token");
    // the backend list starts empty: no CUDA or Metal run is warmed up until its measurement is in
    check(!warm_up_backend("cuda") && !warm_up_backend("metal") && !warm_up_backend("hip") && !warm_up_backend(""),
          "no backend is listed for a warm-up of every model");
    tona::test::unset_env("TONA_WARMUP");
    check(warm_up_enabled(true), "on by default when backend needs warm-up");
    check(!warm_up_enabled(false), "off by default when backend does not need warm-up");
    tona::test::set_env("TONA_WARMUP", "0");
    check(!warm_up_enabled(true), "TONA_WARMUP=0 turns it off");
    tona::test::set_env("TONA_WARMUP", "1");
    check(warm_up_enabled(false), "TONA_WARMUP=1 turns it on elsewhere");
    tona::test::unset_env("TONA_WARMUP");
    if (!fails) std::printf("ok\n");
    return fails ? 1 : 0;
}
