// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Backend module of the installer, one per platform backend (docs/backends/README.md). It detects its GPU, recommends
// settings, estimates the speed and names the extra packages it needs. A new backend brings its module and adds it to
// modules() (modules/registry.cpp).
#pragma once

#include <algorithm>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/context_plan.h"
#include "core/hw.h"
#include "core/plan.h"
#include "core/steps.h"

namespace tona::install {

struct Package;

// What a backend lets the user choose for the parallel agents and the context: the pages offer exactly this and the
// settings are cut to it (apply_limits). The values are data of the backend, so a new measurement raises them there.
struct Limits {
    int max_agents = kMaxAgents;
    std::vector<int> contexts;  // the sizes on offer; empty: the usual steps (context_steps())
    bool auto_context = true;   // "auto" exists: the backend has a plan for it (auto_context)
    // The server reads TONA_VRAM_GB. False on unified memory (Mac): the GPU working set is the limit, the pages offer
    // no field for it and setup keeps the recommendation
    bool vram_limit = true;
};

class Module {
public:
    virtual ~Module() = default;
    virtual std::string name() const = 0;             // as backend::Info::name, e.g. "hip-gfx1200"
    virtual std::string alias() const { return {}; }  // short backend alias for --backend and version output
    virtual std::string title() const = 0;            // for humans
    // the GPU this backend would use, else nullptr
    virtual const Gpu* pick(const Hardware& h) const = 0;
    virtual Settings recommend(const Hardware& h) const = 0;
    virtual Limits limits() const { return {}; }
    // Conversations the backend runs at once for this model (catalog id); the engine of a model with one sequence runs
    // one whatever TONA_SEQS says
    virtual int max_agents_of(const std::string&) const { return kMaxAgents; }
    // limits() cut to what this model runs: the pages offer exactly this
    Limits limits_for(const std::string& model) const {
        Limits l = limits();
        l.max_agents = std::max(1, std::min(l.max_agents, max_agents_of(model)));
        return l;
    }
    // Context per agent for `ctx_auto`: what fits besides the pinned experts; default: the setting as it is
    virtual int auto_context(const Settings& s) const { return s.ctx; }
    // TONA_RAM_GB as written once the context is planned; default: the room the setup gave the engine (s.ram_gb)
    virtual double written_ram_gb(const Settings& s) const { return s.ram_gb; }
    // Speed of the model `model` (catalog id) under these settings; no numbers for a model without a card
    virtual Estimate estimate(const Hardware& h, const Settings& s, const std::string& model) const = 0;
    virtual std::vector<Note> check(const Hardware& h, const Settings& s) const = 0;
    virtual std::vector<Package> packages(const Hardware& h) const = 0;
    // steps before the build (fetch and verify the toolchain)
    virtual std::vector<Step> toolchain(const std::string& repo) const = 0;
};

// Matches canonical "hip" and legacy/qualified HIP backend names (e.g. "hip-gfx1200").
inline bool is_hip_backend(std::string_view backend) { return backend == "hip" || backend.starts_with("hip-"); }

const Module& hip_gfx1200_module();  // modules/hip_gfx1200.cpp
const Module& metal_apple_module();  // modules/metal_apple.cpp
const Module& cpu_module();          // modules/cpu.cpp: only by name (--backend cpu), never picked by the hardware
const Module& cuda_nvidia_module();  // modules/cuda_nvidia.cpp
// The model the Mac recommends: the pre-tiled coder-dmt-164 while it and its MTP head can be installed (`installable`
// says whether an entry id has a pinned repository and revision), else the model that is published (coder-iq1_m)
// Graphics memory in GB at which the model keeps its dense weights, buffers and all experts resident on a Mac (the
// measured part of its anchor, else its profile); the KV cache comes on top
double metal_resident_gb(const std::string& model);
// The memory line of the settings page on a Mac for a model that keeps its weights in the GPU (what Tona takes with
// the context full, or that its weights alone exceed the share of "work"); empty: the usual RAM limit line
std::string metal_memory_text(const Settings& s);
std::string metal_apple_model(const std::function<bool(const std::string&)>& installable);
const std::vector<const Module*>& modules();
// first module whose GPU is present, else nullptr
const Module* find_module(const Hardware& h);
// the module of this name (name()), else nullptr; the way to a module the hardware never picks
const Module* find_module_named(const std::string& name);

}  // namespace tona::install
