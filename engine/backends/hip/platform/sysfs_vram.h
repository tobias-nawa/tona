// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host helpers for matching the active HIP GPU's PCI bus ID against Linux DRM sysfs card entries.
#pragma once

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tona::gpu {

inline std::string_view trim_ascii(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline bool pci_bus_id_equal(std::string_view a, std::string_view b) {
    a = trim_ascii(a);
    b = trim_ascii(b);
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

inline std::optional<std::string> extract_pci_slot_name(std::string_view uevent_text) {
    constexpr std::string_view kKey = "PCI_SLOT_NAME=";
    size_t pos = 0;
    while (pos < uevent_text.size()) {
        const size_t eol = uevent_text.find('\n', pos);
        const std::string_view line =
            eol == std::string_view::npos ? uevent_text.substr(pos) : uevent_text.substr(pos, eol - pos);
        if (line.starts_with(kKey)) {
            const std::string_view val = trim_ascii(line.substr(kKey.size()));
            if (!val.empty()) return std::string(val);
        }
        if (eol == std::string_view::npos) break;
        pos = eol + 1;
    }
    return std::nullopt;
}

inline std::optional<std::filesystem::path> find_drm_card_by_pci(
    std::string_view pci_bus_id, const std::filesystem::path& drm_root = "/sys/class/drm") {
    const std::string_view target = trim_ascii(pci_bus_id);
    if (target.empty()) return std::nullopt;
    std::error_code ec;
    if (!std::filesystem::is_directory(drm_root, ec)) return std::nullopt;
    std::vector<std::filesystem::path> cards;
    for (const auto& entry : std::filesystem::directory_iterator(drm_root, ec)) {
        const std::string name = entry.path().filename().string();
        // NOLINTNEXTLINE(readability-container-contains): HIP compiles as C++20 on WIN32
        if (name.starts_with("card") && name.find('-') == std::string::npos) cards.push_back(entry.path());
    }
    std::sort(cards.begin(), cards.end());
    for (const auto& card : cards) {
        std::ifstream in(card / "device" / "uevent");
        if (!in) continue;
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto slot = extract_pci_slot_name(text);
        if (slot && pci_bus_id_equal(*slot, target)) return card;
    }
    return std::nullopt;
}

}  // namespace tona::gpu
