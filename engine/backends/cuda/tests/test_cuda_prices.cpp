// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The CPU prices of the CUDA split (share_model.h, price_track.h): the parked, hot and spinning prices, and the scale
// that follows the load of the CPU at run time. Host only.
#include <cstdlib>

#include "backends/cuda/price_track.h"
#include "backends/cuda/share_model.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;

// The CPU price at run time: a load that arrives after the calibration moves the scale (and the split with it), a
// single stall does not, the CPU is probed while the scale is high, and the idle price comes back
// The prices follow the layer time: a team called again within the time it takes to park has not parked
void test_hot_prices() {
    ShareModel m;
    m.cpu0 = 0.2, m.cpu_per = 0.05, m.pcie_per = 0.1, m.valid = true;
    m.hot_cpu0 = 0.03, m.hot_cpu_per = 0.01, m.park_us = 160;
    EXPECT(m.at(false, 0.0).cpu0 == 0.2);    // layer time not measured yet: the parked prices
    EXPECT(m.at(false, 400.0).cpu0 == 0.2);  // longer than the team spins: parked
    EXPECT(m.at(false, 120.0).cpu0 == 0.03);
    EXPECT(m.at(false, 120.0).cheap_cpu_call());
    EXPECT(!m.at(false, 400.0).cheap_cpu_call());
    ShareModel none = m;
    none.park_us = 0;  // calibration pinned or no hot set
    EXPECT(none.at(false, 120.0).cpu0 == 0.2);
    // a team that spins has its own prices once they are measured
    ShareModel spin = m;
    spin.has_spin = true;
    spin.spin_cpu0 = 0.01, spin.spin_cpu_per = 0.004, spin.spin_cpu_tok = 0.002, spin.spin_cpu_nb = 0.001;
    EXPECT(spin.at(true, 0.0).cpu0 == 0.01 && spin.at(true, 0.0).cpu_per == 0.004);
    EXPECT(spin.at(true, 0.0).cpu_tok == 0.002 && spin.at(true, 0.0).cpu_nb == 0.001);
    EXPECT(m.at(true, 0.0).cpu0 == 0.2);  // no spin prices measured: the parked ones
}

void test_price_tracker() {
    ShareModel m;
    m.cpu0 = 0.096, m.cpu_per = 0.022, m.pcie_per = 0.1, m.valid = true;
    EXPECT(m.cheap_cpu_call());
    PriceTracker t;
    EXPECT(t.scale() == 1.0 && !t.probe_due());
    t.observe(m.cpu_call(4, 1) * 40.0, m.cpu_call(4, 1));  // one stall: no change
    t.observe(m.cpu_call(4, 1), m.cpu_call(4, 1));
    t.observe(m.cpu_call(4, 1), m.cpu_call(4, 1));
    EXPECT(t.scale() == 1.0);
    for (int i = 0; i < 20; ++i) t.observe(m.cpu_call(4, 1) * 100.0, m.cpu_call(4, 1));  // load: 100 times slower
    EXPECT(t.scale() > 50.0);
    const ShareModel loaded = m.scaled(t.scale());
    EXPECT(!loaded.cheap_cpu_call());
    EXPECT(loaded.keep_for(4) == 0);  // the copies carry the misses
    EXPECT(m.keep_for(4) == 0 || m.cheap_cpu_call());
    // while the copies carry the misses the CPU is not measured: a probe after kProbeEvery plans
    for (int i = 0; i < PriceTracker::kProbeEvery - 1; ++i) t.plan();
    EXPECT(!t.probe_due());
    t.plan();
    EXPECT(t.probe_due());
    t.observe(m.cpu_call(1, 1) * 100.0, m.cpu_call(1, 1));
    EXPECT(!t.probe_due());
    // the load ends: the probes measure the idle price again, the scale returns
    for (int i = 0; i < 30; ++i) t.observe(m.cpu_call(1, 1), m.cpu_call(1, 1));
    EXPECT(t.scale() < 1.5);
    EXPECT(m.scaled(t.scale()).cheap_cpu_call());
    // no load: a hot team (0.3 of the calibrated time) and a team that slept (3.5) must not move the scale
    PriceTracker idle;
    const double mix[] = {0.3, 0.3, 3.5, 2.9, 0.25, 3.0, 0.3, 3.4, 2.5, 0.3};
    for (int rep = 0; rep < 20; ++rep)
        for (const double x : mix) idle.observe(m.cpu_call(4, 1) * x, m.cpu_call(4, 1));
    EXPECT(idle.scale() == 1.0);
    // TONA_ROUTE_WAIT logs the measured calls and every move of the scale to stderr (read at construction)
#ifdef _WIN32
    _putenv_s("TONA_ROUTE_WAIT", "1");
#else
    setenv("TONA_ROUTE_WAIT", "1", 1);
#endif
    PriceTracker logged;
    for (int i = 0; i < 4; ++i) logged.observe(m.cpu_call(4, 1) * 100.0, m.cpu_call(4, 1));
    EXPECT(logged.scale() > 50.0);
    for (int i = 0; i < 4; ++i) logged.observe(m.cpu_call(4, 1), m.cpu_call(4, 1));
    EXPECT(logged.scale() == 1.0);
#ifdef _WIN32
    _putenv_s("TONA_ROUTE_WAIT", "");
#else
    unsetenv("TONA_ROUTE_WAIT");
#endif
}

}  // namespace

int main() {
    return tona::test::run("cuda prices", [] {
        test_hot_prices();
        test_price_tracker();
    });
}
