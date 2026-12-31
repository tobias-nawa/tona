// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What /status says about the drafter: the one the backend runs, never the one the command line asked for when the
// backend skipped it (CUDA Inkling on a card other programs fill).
#include <cstdio>
#include <string>

#include "server/drafter_options.h"
#include "server/tests/scheduler/preempt_fixture.h"

namespace {

using tona::server::drafter_status;

int g_fail = 0;

void check(bool ok, const char* what, const std::string& got) {
    if (ok) return;
    g_fail++;
    std::fprintf(stderr, "FAIL: %s (got \"%s\")\n", what, got.c_str());
}

// A backend that was handed a drafter and drops it by itself, the way CUDA Inkling does on tight VRAM
class SkippingBackend final : public tona::test::preempt::PreemptBackend {
public:
    SkippingBackend() : PreemptBackend(1, 16) {}
    tona::backend::Info info() const override {
        tona::backend::Info i = PreemptBackend::info();
        i.drafter_skipped = "not enough VRAM";
        return i;
    }
};

}  // namespace

int main() {
    tona::test::preempt::PreemptBackend running(1, 16);
    SkippingBackend skipping;
    for (const char* flag : {"--dflash", "--mtp"}) {
        const auto ran = drafter_status(flag, running.info());
        check(ran.name == (std::string(flag) == "--dflash" ? "dflash" : "mtp"), "a running drafter keeps its name",
              ran.name);
        check(ran.skipped.empty(), "a running drafter has no skip reason", ran.skipped);
        const auto skipped = drafter_status(flag, skipping.info());
        check(skipped.name == "none", "a skipped drafter is named none", skipped.name);
        check(skipped.skipped == "not enough VRAM", "the skip reason reaches the status", skipped.skipped);
    }
    const auto none = drafter_status("", skipping.info());
    check(none.name == "none", "no drafter asked: none", none.name);
    const auto no_flag = drafter_status("", running.info());
    check(no_flag.name == "none" && no_flag.skipped.empty(), "no drafter asked and none skipped: none, no reason",
          no_flag.name + "/" + no_flag.skipped);
    if (g_fail) return 1;
    std::printf("drafter_status: ok\n");
    return 0;
}
