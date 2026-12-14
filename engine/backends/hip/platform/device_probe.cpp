// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/hip/platform/device_probe.h"

#ifdef _WIN32
#include <hip/hip_runtime.h>
#else
#include <unistd.h>
#endif

#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <system_error>

#include "backends/hip/platform/cu_mask.h"

#ifndef TONA_HIP_TARGETS
#define TONA_HIP_TARGETS ""
#endif

namespace tona::gpu {

std::string kfd_gfx_target(std::string_view properties) {
    const long long v = kfd_property(properties, "gfx_target_version");
    if (v <= 0) return "";
    return std::format("gfx{}{:x}{:x}", v / 10000, (v / 100) % 100, v % 100);
}

std::string format_hip_arch_name(std::string_view gcn_arch_name) {
    if (const size_t colon = gcn_arch_name.find(':'); colon != std::string_view::npos)
        gcn_arch_name = gcn_arch_name.substr(0, colon);
    if (gcn_arch_name.empty()) return "hip";
    return "hip-" + std::string(gcn_arch_name);
}

bool has_gfx_target(const std::string& nodes, const std::vector<std::string>& targets, std::string& why) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string found;
    for (const auto& e : fs::directory_iterator(nodes, ec)) {
        std::ifstream in(e.path() / "properties");
        if (!in) continue;
        std::stringstream text;
        text << in.rdbuf();
        const std::string gfx = kfd_gfx_target(text.str());
        if (gfx.empty()) continue;
        for (const std::string& t : targets)
            if (t == gfx) return true;
        found += (found.empty() ? "" : ", ") + gfx;
    }
    std::string built;
    for (const std::string& t : targets) built += (built.empty() ? "" : ", ") + t;
    why = found.empty() ? "no GPU in the KFD topology"
                        : std::format("GPU {} has no code in this build (built for {})", found, built);
    return false;
}

#ifdef _WIN32
static bool hip_device_present_win32(const std::vector<std::string>& targets, std::string& why) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        why = "no HIP GPU detected";
        return false;
    }
    std::string found;
    for (int i = 0; i < count; i++) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess) continue;
        std::string gfx = prop.gcnArchName;
        if (const auto colon = gfx.find(':'); colon != std::string::npos) gfx.resize(colon);
        if (targets.empty() || std::find(targets.begin(), targets.end(), gfx) != targets.end()) return true;
        found += (found.empty() ? "" : ", ") + gfx;
    }
    why = found.empty() ? "no HIP GPU detected"
                        : std::format("GPU {} has no code in this build (built for {})", found, TONA_HIP_TARGETS);
    return false;
}
#endif

bool hip_device_present(std::string& why) {
    std::vector<std::string> targets;
    std::stringstream list(TONA_HIP_TARGETS);
    for (std::string t; std::getline(list, t, ',');)
        if (!t.empty()) targets.push_back(t);
#ifdef _WIN32
    return hip_device_present_win32(targets, why);
#else
    if (access("/dev/kfd", R_OK | W_OK) != 0) {
        why = "no access to /dev/kfd (AMD kernel driver)";
        return false;
    }
    return has_gfx_target("/sys/class/kfd/kfd/topology/nodes", targets, why);
#endif
}

}  // namespace tona::gpu
