// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dedicated video memory in use on one adapter by ALL processes (the desktop and every other program included), the
// number the planners need: what is really free for Tona. Portable part: the adapter identity, the parsing of the
// Windows performance counter instance names and the choice of the counters of one adapter. The Windows reader is
// base/vram_win32.h (`dedicated_vram_in_use`); Linux reads the amdgpu sysfs counters in
// backends/hip/runtime/vram_sysfs.cpp.
//
// Why a counter and not DXGI or hipMemGetInfo (Microsoft Learn, read 2026-12-23):
//  - IDXGIAdapter3::QueryVideoMemoryInfo "informs the process of the current budget and process usage"; its
//    DXGI_QUERY_VIDEO_MEMORY_INFO::CurrentUsage is "the application's current video memory usage" and Budget the
//    "OS-provided video memory budget ... that the application should target". Both describe the calling process.
//    https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info
//  - The performance counter set "GPU Adapter Memory", counter "Dedicated Usage", instances named
//    "luid_0x<high>_0x<low>_phys_<n>" (the adapter LUID), is the adapter-wide figure Task Manager shows as dedicated
//    memory: "the number of bytes currently consumed across all processes" (the per-process figures of its Details
//    tab are a different counter set, "GPU Process Memory"). Microsoft documents the Task Manager meaning on
//    https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/ ; it has no reference page for the counter
//    names themselves, so the names are checked on a machine (scripts/win_vram_probe.ps1).
//  - PdhAddEnglishCounter takes the language-neutral path, so it works on a German Windows too:
//    https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhaddenglishcounterw
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tona::base {

// The identity of a video adapter, as far as the caller knows it. The LUID is the key of the counter instances.
struct AdapterId {
    std::string pci_bus;  // "0000:03:00.0" (HIP hipDeviceGetPCIBusId); informational on Windows
    std::string name;     // marketing name; used only to find the LUID when the caller has none
    bool has_luid = false;
    uint32_t luid_high = 0, luid_low = 0;
};

// The 8 bytes of hipDeviceProp_t::luid (valid on Windows only): the Windows LUID structure as it lies in memory, the
// 32-bit LowPart first, then the HighPart, both little endian.
inline AdapterId with_luid_bytes(AdapterId id, const unsigned char (&b)[8]) {
    const auto le32 = [&b](int at) {
        return static_cast<uint32_t>(b[at]) | static_cast<uint32_t>(b[at + 1]) << 8 |
               static_cast<uint32_t>(b[at + 2]) << 16 | static_cast<uint32_t>(b[at + 3]) << 24;
    };
    id.luid_low = le32(0);
    id.luid_high = le32(4);
    id.has_luid = true;
    return id;
}

struct CounterInstance {
    uint32_t luid_high = 0, luid_low = 0;
    uint32_t phys = 0;  // the physical adapter of a linked group; a normal card has phys 0 only
};

namespace detail {
inline std::optional<uint32_t> hex32(std::string_view s) {
    if (s.size() < 3 || s[0] != '0' || (s[1] != 'x' && s[1] != 'X') || s.size() > 10) return std::nullopt;
    uint64_t v = 0;
    for (const char c : s.substr(2)) {
        const int d = c >= '0' && c <= '9'                     ? c - '0'
                      : (c | 0x20) >= 'a' && (c | 0x20) <= 'f' ? (c | 0x20) - 'a' + 10
                                                               : -1;
        if (d < 0) return std::nullopt;
        v = v * 16 + static_cast<uint64_t>(d);
    }
    return static_cast<uint32_t>(v);
}
inline std::optional<uint32_t> dec32(std::string_view s) {
    if (s.empty() || s.size() > 9) return std::nullopt;
    uint32_t v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') return std::nullopt;
        v = v * 10 + static_cast<uint32_t>(c - '0');
    }
    return v;
}
}  // namespace detail

// "luid_0x00000000_0x0000FB33_phys_0" of the "GPU Adapter Memory" counters. Anything else (the "pid_..." names of the
// per-process counters, text of another layout) is not an adapter instance.
inline std::optional<CounterInstance> parse_adapter_instance(std::string_view name) {
    constexpr std::string_view kLuid = "luid_", kPhys = "_phys_";
    if (name.size() < kLuid.size() || name.substr(0, kLuid.size()) != kLuid) return std::nullopt;
    name.remove_prefix(kLuid.size());
    const size_t a = name.find('_'), p = name.find(kPhys);
    if (a == std::string_view::npos || p == std::string_view::npos || p < a) return std::nullopt;
    const auto high = detail::hex32(name.substr(0, a));
    const auto low = detail::hex32(name.substr(a + 1, p - a - 1));
    const auto phys = detail::dec32(name.substr(p + kPhys.size()));
    if (!high || !low || !phys) return std::nullopt;
    return CounterInstance{*high, *low, *phys};
}

struct CounterSample {
    std::string instance;  // the instance name of the counter path
    int64_t bytes = 0;
};

// Bytes in use on the adapter `id`: the sum of its instances (one per physical adapter of a linked group). The
// instances of other adapters are ignored. nullopt when the adapter has no instance (counter missing, adapter
// unknown): never 0, because 0 would read as "nothing in use".
inline std::optional<int64_t> dedicated_usage_of(const AdapterId& id, const std::vector<CounterSample>& samples) {
    if (!id.has_luid) return std::nullopt;
    std::optional<int64_t> sum;
    for (const CounterSample& s : samples) {
        const auto inst = parse_adapter_instance(s.instance);
        if (!inst || inst->luid_high != id.luid_high || inst->luid_low != id.luid_low || s.bytes < 0) continue;
        sum = sum.value_or(0) + s.bytes;
    }
    return sum;
}

}  // namespace tona::base
