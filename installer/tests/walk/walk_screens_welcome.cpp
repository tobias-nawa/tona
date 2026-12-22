// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The first screens: the hardware page (only when the machine has something to say), the welcome page with the
// languages, and the machine that no backend serves.
#include "tests/walk/walk_screens.h"

namespace tona::walk {

in::Hardware pc_16gb() { return tt::amd_pc(); }
in::Hardware pc_nvidia() {
    in::Hardware h = tt::nvidia_pc();
    h.gpus[0].arch = "sm86";
    return h;
}
in::Hardware mac() { return tt::mac_pc(); }

in::Hardware pc_without_driver_access() {
    in::Hardware h = tt::amd_pc();
    h.kfd_access = false;
    return h;
}

in::Hardware pc_low_memory() {
    in::Hardware h = tt::amd_pc();
    h.ram_total = static_cast<int64_t>(8e9), h.ram_avail = static_cast<int64_t>(5e9);
    return h;
}

in::Hardware pc_small() {
    in::Hardware h = tt::amd_pc();
    h.ram_total = int64_t{16} << 30, h.ram_avail = static_cast<int64_t>(11e9);
    h.disk_free = static_cast<int64_t>(60e9);
    h.gpus[0].name = "AMD Radeon RX 7600", h.gpus[0].vram_total = int64_t{8} << 30;
    return h;
}

// 2 GB of graphics memory: no model keeps 8K of context even with int8 rows (core/setup/kv_plan.h), so none is offered
in::Hardware pc_2gb() {
    in::Hardware h = pc_small();
    h.gpus[0].name = "AMD Radeon RX 550", h.gpus[0].vram_total = int64_t{2} << 30;
    return h;
}

in::Hardware pc_old_card() {
    in::Hardware h = tt::amd_pc();
    in::Gpu g;
    g.vendor = "NVIDIA", g.name = "GeForce GTX 1060", g.arch = "sm61", g.vram_total = 6'442'450'944;
    h.gpus = {g};
    return h;
}

std::unique_ptr<Rig> rig_after(World& w, in::Hardware hw, const std::string& k, Net net) {
    auto rig = std::make_unique<Rig>(w, std::move(hw), net);
    if (!k.empty()) rig->keys(k);
    return rig;
}

Screen after(const std::string& path, const std::function<in::Hardware()>& hw, const std::string& keys, Net net) {
    return {path, [=](World& w) { return rig_after(w, hw(), keys, net); }};
}

std::vector<Screen> welcome_screens() {
    std::vector<Screen> v;
    v.push_back(after("welcome/pc", pc_16gb, ""));
    v.push_back(after("welcome/nvidia", pc_nvidia, ""));
    v.push_back(after("welcome/mac", mac, ""));
    v.push_back(after("welcome/small-pc", pc_small, ""));
    v.push_back(after("welcome/more-languages", pc_16gb, "right right right right right space"));
    v.push_back(after("welcome/coding-languages", pc_16gb, "tab tab tab tab tab tab space right space"));
    v.push_back(after("welcome/knowledge", pc_16gb, "down down down space"));
    v.push_back(after("welcome/no-language", pc_16gb, "space enter"));
    v.back().probe_keys = false;  // Enter shows the message it shows already: same footer as welcome/pc
    v.push_back(after("welcome/help", pc_16gb, "?"));
    v.push_back(after("hardware/no-driver-access", pc_without_driver_access, ""));
    v.push_back(after("hardware/stopped", pc_without_driver_access, "enter"));
    v.back().probe_keys = false;  // Enter answers with the message it shows already
    v.push_back(after("hardware/continue", pc_low_memory, "enter"));
    v.push_back(after("hardware/low-memory", pc_low_memory, ""));
    v.push_back(after("hardware/help", pc_without_driver_access, "?"));
    Screen low_disk = after(
        "hardware/low-disk",
        [] {
            in::Hardware h = pc_small();
            h.disk_free = static_cast<int64_t>(12e9);
            return h;
        },
        "");
    v.push_back(low_disk);
    v.push_back(after("hardware/no-model-fits", pc_2gb, ""));
    v.push_back(after("hardware/no-model-fits-tasks", pc_2gb, "enter"));
    v.push_back(after("no-card/page", pc_old_card, ""));
    v.push_back(after("no-card/report", pc_old_card, "b"));
    v.back().self = {"key b"};  // the report page does not send the reader to the key that opened it
    v.push_back(after("no-card/help", pc_old_card, "?"));
    return v;
}

}  // namespace tona::walk
