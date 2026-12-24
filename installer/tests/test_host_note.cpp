// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the setup says of Inkling's host RAM, as the engine decides it (core/memory/host_leave.h): with the reserve of
// the priority free the model fits as before; between the reserve and the floor the engine starts with a warning, so
// the setup does not recommend it and names the RAM that is missing; below the floor the engine refuses.
// The 8 GB card puts about 7 GB of experts on the host; the machine has 64 GB (reserve 8 GB, floor 4.5 GB).
#include <string>

#include "core/flow.h"
#include "core/module.h"
#include "core/setup/host_note.h"
#include "core/setup/kv_plan.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

in::Settings machine(const std::string& backend, double free_ram_gb) {
    in::Settings s;
    s.backend = backend, s.model = "inkling-2-mini-iq3_s", s.seqs = 1, s.ctx_auto = true;
    s.drafter = in::default_drafter(s.model, s);
    s.vram_total_gb = 8.6, s.vram_gb = 7.4, s.ram_gb = free_ram_gb, s.ram_total_gb = 64;
    return s;
}

void test_three_outcomes() {
    for (const char* backend : {"cuda", "hip"}) {
        int64_t missing = 0;
        in::Settings ok = machine(backend, 40);  // reserve free after the host part
        EXPECT(in::kv_engine_ctx(backend, ok, 262144, 0, 0, &missing) > 0 && missing == 0);
        EXPECT(!in::host_ram_note(backend, ok));

        in::Settings warn = machine(backend, 13);  // the floor fits, the reserve does not: no recommendation
        EXPECT(in::kv_engine_ctx(backend, warn, 262144, 0, 0, &missing) == 0 && missing > 0);
        const auto note = in::host_ram_note(backend, warn);
        EXPECT(note && note->warn && note->text.find("more free RAM") != std::string::npos);

        in::Settings refused = machine(backend, 8);  // below the floor: the engine refuses, the setup names the RAM
        EXPECT(in::kv_engine_ctx(backend, refused, 262144, 0, 0, &missing) == 0 && missing > 0);
        EXPECT(in::host_ram_note(backend, refused).has_value());
    }
}

}  // namespace

int main() {
    return tona::test::guard("host_note", [] {
        test_three_outcomes();
        return tona::test::finish("host_note");
    });
}
