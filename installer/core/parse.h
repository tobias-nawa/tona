// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Parsers for the text the installer reads from the system (/proc, /sys, /etc/os-release, nvidia-smi). They take the
// text, not a path, so that tests can feed them invented machines; the callers in hw.cpp and disk.cpp read the files.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <sstream>
#include <string>
#include <vector>

#include "core/sys.h"

namespace tona::install::parse {

// value of a key in "key<sep>value" lines (/proc/cpuinfo, /etc/os-release, KFD properties); quotes around the value
// are removed, a missing key gives an empty string
inline std::string field(const std::string& text, const std::string& key, char sep) {
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        const auto p = line.find(sep);
        if (p == std::string::npos || trim(line.substr(0, p)) != key) continue;
        std::string v = trim(line.substr(p + 1));
        if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
        return v;
    }
    return {};
}

// number at the start of the text (decimal, 0x or octal as stoll with base 0); 0 if there is none
inline int64_t num(const std::string& s) {
    try {
        return std::stoll(s, nullptr, 0);
    } catch (...) {
        return 0;
    }
}

// whether the space-separated flag list ("flags" of /proc/cpuinfo) contains the flag
inline bool has_flag(const std::string& flags, const std::string& flag) {
    return (" " + flags + " ").contains(" " + flag + " ");
}

// source of the file system that contains path (longest matching mount point) in the text of /proc/self/mountinfo;
// path must be canonical
inline std::string mount_source(const std::string& mountinfo, const std::string& path) {
    std::istringstream in(mountinfo);
    std::string best_mp, best_src;
    for (std::string line; std::getline(in, line);) {
        // ID PARENT MAJ:MIN ROOT MOUNTPOINT ... - FSTYPE SOURCE ...
        std::istringstream f(line);
        std::string id, parent, mm, root, mp, w;
        f >> id >> parent >> mm >> root >> mp;
        while (f >> w && w != "-") {
        }
        std::string fstype, src;
        f >> fstype >> src;
        const bool inside = path == mp || path.starts_with(mp == "/" ? "/" : mp + "/");
        if (inside && mp.size() >= best_mp.size()) best_mp = mp, best_src = src;
    }
    return best_src;
}

// gfx_target_version of a KFD node (120000 → gfx1200)
inline std::string gfx_name(int64_t v) { return std::format("gfx{}{:x}{:x}", v / 10000, (v / 100) % 100, v % 100); }

struct NvidiaRow {
    std::string name;
    int64_t total_mib = 0, used_mib = 0;
    std::string arch;         // "sm120" from compute_cap "12.0"; empty when the driver does not report it
    uint32_t pci_device = 0;  // from pci.device_id "0x2BB510DE" (device in the high half); 0 when not reported
    bool headless = false;    // display_active "Disabled": no screen hangs on the card; false when not reported
};

// "12.0" -> "sm120"
inline std::string sm_name(const std::string& compute_cap) {
    std::string digits;
    for (const char c : compute_cap)
        if (c >= '0' && c <= '9') digits += c;
    return digits.size() >= 2 ? "sm" + digits : std::string();
}

// "0x2BB510DE" -> 0x2BB5 (the device id; the vendor id is the low half)
inline uint32_t pci_device_of(const std::string& id) {
    if (!id.starts_with("0x") && !id.starts_with("0X")) return 0;
    const unsigned long long v = std::strtoull(id.c_str() + 2, nullptr, 16);
    return v > 0xFFFFFFFFULL ? 0 : static_cast<uint32_t>(v >> 16);
}

// Windows 11 keeps "Windows 10" in the registry ProductName value; builds >= 22000 are Windows 11.
inline std::string win32_os_name(std::string product, const std::string& build) {
    if (product.empty()) return "Windows";
    if (num(build) >= 22000) {
        if (const size_t pos = product.find("Windows 10"); pos != std::string::npos)
            product.replace(pos, 10, "Windows 11");
    }
    return build.empty() ? product : product + " (build " + build + ")";
}

// The query of nvidia-smi that nvidia_rows reads (args only so callers can specify /usr/lib/wsl/lib/nvidia-smi)
inline constexpr const char* kNvidiaQueryFlag =
    "--query-gpu=name,memory.total,memory.used,compute_cap,pci.device_id,display_active";
inline constexpr const char* kNvidiaQueryOldFlag = "--query-gpu=name,memory.total,memory.used";
inline constexpr const char* kNvidiaFormatFlag = "--format=csv,noheader,nounits";
inline constexpr const char* kNvidiaQueryArgs =
    "--query-gpu=name,memory.total,memory.used,compute_cap,pci.device_id,display_active --format=csv,noheader,nounits";
// The same without the two fields that drivers before 2020 do not know
inline constexpr const char* kNvidiaQueryOldArgs =
    "--query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits";
inline constexpr const char* kNvidiaQuery =
    "nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap,pci.device_id,display_active "
    "--format=csv,noheader,nounits";
inline constexpr const char* kNvidiaQueryOld =
    "nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits";

// Output of nvidia-smi with kNvidiaQuery (the last three columns may be missing)
inline std::vector<NvidiaRow> nvidia_rows(const std::string& csv) {
    std::vector<NvidiaRow> rows;
    std::istringstream in(csv);
    for (std::string line; std::getline(in, line);) {
        if (trim(line).empty()) continue;
        std::istringstream cols(line);
        std::string name, total, used, cap, id, display;
        std::getline(cols, name, ',');
        std::getline(cols, total, ',');
        std::getline(cols, used, ',');
        std::getline(cols, cap, ',');
        std::getline(cols, id, ',');
        std::getline(cols, display, ',');
        rows.push_back({trim(name), num(trim(total)), num(trim(used)), sm_name(trim(cap)), pci_device_of(trim(id)),
                        trim(display) == "Disabled"});
    }
    return rows;
}

// True when /proc/version identifies a Windows Subsystem for Linux kernel (contains "microsoft" or "wsl").
inline bool is_wsl_kernel(const std::string& proc_version) {
    std::string lower = proc_version;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.contains("microsoft") || lower.contains("wsl");
}

struct RocmRow {
    std::string name;         // Marketing Name, e.g. "AMD Radeon RX 9060 XT"
    std::string arch;         // gfx target name, e.g. "gfx1200"
    uint32_t pci_device = 0;  // Chip ID, e.g. 0x7590
    int64_t vram_bytes = 0;   // Largest GLOBAL memory pool size in bytes
};

namespace detail {

struct RocmAgentParse {
    RocmRow row;
    bool is_gpu = false;
    bool in_global_pool = false;
};

inline void flush_rocm_agent(RocmAgentParse& cur, std::vector<RocmRow>& out) {
    if (cur.is_gpu && !cur.row.arch.empty()) out.push_back(std::move(cur.row));
    cur = RocmAgentParse{};
}

inline void feed_rocm_kv(RocmAgentParse& cur, const std::string& key, const std::string& val) {
    if (key == "Name" && cur.row.arch.empty() && val.starts_with("gfx")) {
        cur.row.arch = val;
    } else if (key == "Marketing Name" && cur.row.name.empty()) {
        cur.row.name = val;
    } else if (key == "Device Type") {
        cur.is_gpu = (val == "GPU");
    } else if (key == "Chip ID" && cur.row.pci_device == 0) {
        const int64_t chip = num(val);
        if (chip > 0 && chip <= 0xFFFF) cur.row.pci_device = static_cast<uint32_t>(chip);
    } else if (key == "Segment") {
        cur.in_global_pool = val.starts_with("GLOBAL");
    } else if (key == "Size" && cur.in_global_pool) {
        const int64_t kb = num(val);
        if (kb > 0) cur.row.vram_bytes = std::max(cur.row.vram_bytes, kb * int64_t{1024});
    }
}

}  // namespace detail

// Parses GPU agents from `rocminfo` output (used on WSL2 where /sys/bus/pci and /sys/class/drm are absent).
inline std::vector<RocmRow> rocm_rows(const std::string& text) {
    std::vector<RocmRow> out;
    detail::RocmAgentParse cur;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        const std::string t = trim(line);
        if (t.starts_with("Agent ")) {
            detail::flush_rocm_agent(cur, out);
            continue;
        }
        const size_t sep = t.find(':');
        if (sep == std::string::npos) continue;
        detail::feed_rocm_kv(cur, trim(t.substr(0, sep)), trim(t.substr(sep + 1)));
    }
    detail::flush_rocm_agent(cur, out);
    return out;
}

// Physical cores in the buffer that GetLogicalProcessorInformationEx(RelationProcessorCore) fills on Windows: records
// of {DWORD Relationship; DWORD Size; ...} one after the other, one record per core (the threads of an SMT core share
// it). A record that is cut off or has size 0 ends the walk.
inline int count_core_records(const unsigned char* data, size_t len) {
    constexpr uint32_t kRelationProcessorCore = 0;
    constexpr size_t kHeader = 2 * sizeof(uint32_t);
    int cores = 0;
    for (size_t at = 0; at + kHeader <= len;) {
        uint32_t relationship = 0, size = 0;
        std::memcpy(&relationship, data + at, sizeof relationship);
        std::memcpy(&size, data + at + sizeof relationship, sizeof size);
        if (size < kHeader || at + size > len) break;
        if (relationship == kRelationProcessorCore) cores++;
        at += size;
    }
    return cores;
}

}  // namespace tona::install::parse
