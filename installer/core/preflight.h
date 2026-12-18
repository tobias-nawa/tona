// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Hardware support status and end-user preflight checklist for `tona setup`. Plain words only (supported,
// experimental, untested, not supported); no tier jargon.
#pragma once

#include <string>
#include <vector>

#include "core/flow.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/port.h"

namespace tona::install {

enum class SupportLevel { Supported, Experimental, Untested, NotSupported };

struct SupportNotice {
    SupportLevel level = SupportLevel::NotSupported;
    std::string label;
    std::string detail;
};

// Plain-language hardware support classification for this machine and matched backend module.
SupportNotice hardware_support(const Hardware& h, const Module* module, const HwMatch& match);

struct PreflightItem {
    std::string label;
    std::string detail;
    bool ok = true;
};

struct PreflightInput {
    const Hardware* hw = nullptr;
    const Module* module = nullptr;
    HwMatch match;
    int port = 8662;
    PortState port_state = PortState::Free;
};

// End-user readiness checklist with deterministic inputs (used by tests and the live overload below).
std::vector<PreflightItem> preflight_checks(const PreflightInput& in);

// Live readiness checklist for `tona setup` (probes local port).
std::vector<PreflightItem> preflight_checks(const Hardware& h, const Module* module, const HwMatch& match, int port);

// True when the free space is what the checklist asks for; the machine page marks its row with the same rule.
bool enough_disk(const Hardware& h);

// True when every preflight item passed (used to auto-skip the Machine stop screen).
bool preflight_all_ok(const std::vector<PreflightItem>& items);

}  // namespace tona::install
