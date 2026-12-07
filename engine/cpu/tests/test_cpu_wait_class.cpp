// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The class table of the adaptive wait (cpu/wait_class.h): only measured classes spin, a battery always parks.
#include <cstdio>

#include "cpu/wait_class.h"

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), fails++;
}
using tona::cpu::adaptive_wait_allowed;
using tona::cpu::CpuId;
using tona::cpu::kWaitClasses;
}  // namespace

int main() {
    const auto& row = kWaitClasses[0];
    CpuId measured{row.vendor, row.family, row.model_lo, row.cores_lo, row.hybrid};
    expect(adaptive_wait_allowed(measured, false), "a measured class may spin");
    expect(!adaptive_wait_allowed(measured, true), "on battery it parks");
    CpuId other_model = measured;
    other_model.model = row.model_hi + 1;
    expect(!adaptive_wait_allowed(other_model, false), "an unmeasured model parks");
    CpuId few_cores = measured;
    few_cores.cores = row.cores_lo - 1;
    expect(!adaptive_wait_allowed(few_cores, false), "an unmeasured core count parks");
    CpuId hybrid = measured;
    hybrid.hybrid = !row.hybrid;
    expect(!adaptive_wait_allowed(hybrid, false), "an unmeasured core layout (hybrid) parks");
    CpuId vendor = measured;
    vendor.vendor = "GenuineIntel";
    expect(!adaptive_wait_allowed(vendor, false), "another vendor parks");
    expect(!adaptive_wait_allowed(CpuId{}, false), "an unknown CPU parks");
    // The probes of this machine answer without failing; a vendor string has 12 characters or is empty
    const CpuId here = tona::cpu::detect_cpu_id();
    expect(here.vendor.empty() || here.vendor.size() == 12, "the CPUID vendor is a 12 character string or unknown");
    expect(here.family >= 0 && here.model >= 0 && here.cores >= 0, "the CPU id has no negative fields");
    (void)tona::cpu::on_battery();
    for (const auto& c : kWaitClasses) expect(c.measurement && c.measurement[0], "every row names its measurement");
    if (fails == 0) std::puts("cpu_wait_class: all passed");
    return fails == 0 ? 0 : 1;
}
