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
#include "core/service/port.h"

namespace tona::install {

enum class SupportLevel { Supported, Experimental, Untested, NotSupported };

struct SupportNotice {
    SupportLevel level = SupportLevel::NotSupported;
    std::string label;
    std::string detail;
};

// Plain-language hardware support classification for this machine and matched backend module.
SupportNotice hardware_support(const Hardware& h, const Module* module, const HwMatch& match);

// What the user does when the GPU cannot be reached. The note of a module, the line on the Machine page and the answer
// to Enter there say it with the same words.
inline constexpr const char* kKfdFix = "run sudo usermod -aG render $USER, then log out and in again";
inline constexpr const char* kDxgFix = "run wsl --update and install the latest Windows GPU driver";

// The note for a VRAM limit below what the model needs. When the card would hold the model idle and other programs use
// its memory, it says so ("The graphics card is in use by another program (X GB of Y GB used)") instead of only naming
// the limit. `g` may be null (no card: the plain limit sentence).
// Said once, in the run that drops the limit an older setup wrote (core/start.cpp)
inline constexpr const char* kVramDecidedNote =
    "Tona now decides by itself how much graphics memory it uses. To set a limit: tona config set vram_gb <GB>.";
inline constexpr const char* kBusyCardPrefix = "The graphics card is in use";
std::string vram_limit_note(const Gpu* g, double limit_gb, double need_gb, bool user_limit = true);
// The note for a RAM limit that leaves the system no room
inline constexpr const char* kRamForSystemNote = "The RAM limit is too high: tona keeps 2 GB of memory for the system.";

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
    uint64_t download_bytes = 0;  // still to download for the current selection: the disk check's need is this + buffer
};

// End-user readiness checklist with deterministic inputs (used by tests and the live overload below).
std::vector<PreflightItem> preflight_checks(const PreflightInput& in);

// Live readiness checklist for `tona setup` (probes local port).
std::vector<PreflightItem> preflight_checks(const Hardware& h, const Module* module, const HwMatch& match, int port,
                                            uint64_t download_bytes);

// True when the free space holds the download and the buffer; nothing to download needs nothing. The machine page marks
// its row with the same rule as the model page.
bool enough_disk(const Hardware& h, uint64_t download_bytes);

// True when the installed RAM (as the pages name it) reaches the 16 GB the setup asks for. The Memory row of the
// Machine page and the preflight use this one rule.
bool enough_ram(const Hardware& h);

// The fix for a GPU that cannot be reached (kKfdFix, kDxgFix); empty when it can be, or the system has nothing to ask.
std::string gpu_access_fix(const Hardware& h, const Module* module);

// True when every preflight item passed (used to auto-skip the Machine stop screen).
bool preflight_all_ok(const std::vector<PreflightItem>& items);

}  // namespace tona::install
