// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Module of the cpu backend (engine/backend/cpu): the processor alone, on every platform, for tests of the whole path
// (install, start, chat, stop) without a GPU. The hardware never picks it (pick returns nothing): only
// `tona setup --backend cpu` does. It recommends the model the build's catalog names for it and nothing else: a build
// without such an entry stops with "unknown model" before anything is downloaded.
#include <algorithm>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/module.h"
#include "core/release/pkgs.h"

namespace tona::install {

namespace {

// The catalog id of the model for this backend; only test builds carry it (tools/e2e_cpu.py)
constexpr const char* kModel = "mini-ornith";
constexpr double kRamGb = 4;
constexpr int kContext = 4096;

class Cpu final : public Module {
public:
    std::string name() const override { return "cpu"; }
    std::string title() const override { return "CPU reference backend (processor only; for tests)"; }

    const Gpu* pick(const Hardware&) const override { return nullptr; }

    Settings recommend(const Hardware& h) const override {
        Settings s;
        s.model = kModel;
        s.drafter = "none";  // the backend has no drafter
        s.backend = "cpu";
        s.seqs = 1;
        s.ctx = kContext;
        s.ctx_auto = false;
        s.ram_gb = std::min(kRamGb, std::max(1.0, h.ram_total / 1e9 - 1));
        s.vram_gb = 0;
        s.api_key = false;
        s.prompt_cache_gb = 1;
        return s;
    }

    Limits limits() const override { return {1, {kContext}, false}; }

    Estimate estimate(const Hardware&, const Settings&, const std::string& model) const override {
        Estimate e;
        e.model = model;
        e.setup = "the cpu backend is for tests; it has no speed estimate";
        return e;
    }

    // A build without the test model (every release) has nothing to run on this backend: an error, before any download
    std::vector<Note> check(const Hardware&, const Settings& s) const override {
        if (find_entry(s.model)) return {};
        return {{true, "this build has no model for the cpu backend (it is for test builds: tools/e2e_cpu.py)"}};
    }
    std::vector<Package> packages(const Hardware&) const override { return {}; }
    std::vector<Step> toolchain(const std::string&) const override { return {}; }
};

}  // namespace

const Module& cpu_module() {
    static const Cpu m;
    return m;
}

}  // namespace tona::install
