// The text of the warm-up after the load (server/warm_up.h)
#include <cstdio>
#include <cstdlib>

#include "server/warm_up.h"

using namespace tona::server;

static int fails = 0;

static void check(bool ok, const char* what) {
    if (!ok) std::printf("failed: %s\n", what), fails++;
}

int main() {
    const std::string t = warm_up_text();
    check(t.size() >= 1400 && t.size() < 1600, "about 350 tokens of text (4 characters per token)");
    check(t == warm_up_text(), "the text is fixed");
    check(t.find("<|") == std::string::npos && t.find("<think>") == std::string::npos, "no special-token marker");
    check(t.rfind("int add_0(", 0) == 0, "starts with code, never with a chat-template token");
    unsetenv("TONA_WARMUP");
    check(warm_up_enabled("hip-gfx1200"), "on by default for the HIP backend");
    check(!warm_up_enabled("cuda-sm89") && !warm_up_enabled("metal-m3"), "off by default elsewhere");
    setenv("TONA_WARMUP", "0", 1);
    check(!warm_up_enabled("hip-gfx1200"), "TONA_WARMUP=0 turns it off");
    setenv("TONA_WARMUP", "1", 1);
    check(warm_up_enabled("cuda-sm89"), "TONA_WARMUP=1 turns it on elsewhere");
    unsetenv("TONA_WARMUP");
    if (!fails) std::printf("ok\n");
    return fails ? 1 : 0;
}
