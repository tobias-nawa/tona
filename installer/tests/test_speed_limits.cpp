// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the speed estimate takes from the engine's real limits: a dense model larger than the VRAM limit, the one
// sequence of Inkling on the AMD backend, and the Mac rate of the measured start.
#include <cmath>
#include <string>

#include "core/context_plan.h"
#include "core/module.h"
#include "core/speed.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

double mid(const in::Range& r) { return 0.5 * (r.lo + r.hi); }

double rel_err(double got, double want) { return std::abs(got - want) / want; }

in::Hardware make_hip_pc(double vram_gb, double ram_gb) {
    in::Hardware h;
    h.os = "linux", h.distro = "fedora", h.cpu = "AMD Ryzen 9 9950X", h.cpu_vendor = "AuthenticAMD", h.cpu_family = 26;
    h.avx2 = true, h.avx512 = true, h.avx512_vnni = true;
    h.ram_total = static_cast<int64_t>(ram_gb * 1e9), h.ram_gbs = 72, h.kfd_access = true;
    h.disk_free = static_cast<int64_t>(500e9);
    h.disk_speed = {true, 0, 0, 2653, "", 0};
    in::Gpu g;
    g.pci_vendor = 0x1002, g.pci_device = 0x7590, g.vendor = "AMD", g.arch = "gfx1200";
    g.vram_total = static_cast<int64_t>(vram_gb * 1e9), g.vram_used = static_cast<int64_t>(1.2e9);
    h.gpus = {g};
    return h;
}

in::Hardware make_mac(double ram_gib) {
    in::Hardware h;
    h.os = "macos", h.distro_name = "macOS 27.0.1", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple";
    h.ram_total = static_cast<int64_t>(ram_gib * (1LL << 30)), h.disk_free = static_cast<int64_t>(500e9);
    h.disk_speed = {true, 0, 0, 7550, "", 6700};
    in::Gpu g;
    g.vendor = "Apple", g.name = "Apple M1 Max", g.arch = "apple-m1-max";
    g.vram_total = h.ram_total / 100 * 78;
    h.gpus = {g};
    return h;
}

// A dense model larger than the VRAM limit reads the part that does not fit from RAM for every token (#1491)
void test_dense_model_larger_than_the_vram_limit() {
    const in::Hardware hip16 = make_hip_pc(17.1, 66.0);
    const in::Module* m = in::find_module(hip16);
    EXPECT(m != nullptr);
    if (!m) return;
    in::Settings roomy = m->recommend(hip16), tight = roomy;
    roomy.vram_gb = 16.0, tight.vram_gb = 7.0;  // Ministral 3 14B needs 8.5 GB beside its context
    const double fast = mid(m->estimate(hip16, roomy, "ministral-3-14b").decode);
    const double slow = mid(m->estimate(hip16, tight, "ministral-3-14b").decode);
    EXPECT(fast > 0 && slow > 0 && slow < 0.85 * fast);
}

// A model that runs one sequence on the HIP backend (Bolt with its drafter): the page offers one agent and the rate
// under the settings is one; Inkling and Ministral run two there (regions of one cache), as every model's limits say
void test_one_agent_model_on_hip() {
    const in::Hardware hip16 = make_hip_pc(17.1, 66.0);
    const in::Module* m = in::find_module(hip16);
    EXPECT(m != nullptr);
    if (!m) return;
    const char* const one = "nemotron-bolt-74b-a9b-24gb";
    EXPECT(m->limits_for(one).max_agents == 1);
    EXPECT(m->limits_for("inkling-2-mini-iq3_s").max_agents == 2 && m->limits_for("ministral-3-14b").max_agents == 2);
    EXPECT(m->limits_for("ornith-1.5-35b-a3b").max_agents == m->limits().max_agents);
    in::Settings s = m->recommend(hip16);
    s.seqs = 2, s.model = one;
    in::apply_limits(m, s);
    EXPECT(s.seqs == 1);
    s.seqs = 2;
    EXPECT(m->estimate(hip16, s, one).agents == 1);
}

// The Mac headline is the rate of the measured start; two agents of 256K take the room of the experts only in the rate
// under the settings (#1363)
void test_mac_headline_does_not_charge_the_configured_context() {
    const in::Hardware m1_max = make_mac(32);
    const in::Module* m = in::find_module(m1_max);
    EXPECT(m != nullptr);
    if (!m) return;
    in::Settings one = m->recommend(m1_max), many = one;
    many.seqs = 2, many.ctx = 262144;
    for (const char* model : {"ornith-1.5-35b-a3b", "inkling-2-mini-iq3_s"}) {
        const in::Estimate a = m->estimate(m1_max, one, model), b = m->estimate(m1_max, many, model);
        EXPECT(mid(a.decode) > 0 && rel_err(mid(a.decode), mid(b.decode)) < 1e-9);
        EXPECT(mid(b.per_agent) < mid(a.per_agent));
    }
}

}  // namespace

int main() {
    return tona::test::guard("speed_limits", [&] {
        return run("speed_limits", [&] {
            test_dense_model_larger_than_the_vram_limit();
            test_one_agent_model_on_hip();
            test_mac_headline_does_not_charge_the_configured_context();
        });
    });
}
