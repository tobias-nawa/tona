// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Hardware detection for the installer, without root and without ROCm: Linux, macOS (hw_macos.cpp) and Windows
// (hw_win32.cpp); other platforms come with their backends (docs/backends/README.md).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/disk.h"

namespace tona::install {

struct Gpu {
    uint32_t pci_vendor = 0, pci_device = 0;
    std::string vendor;                     // "AMD", "NVIDIA", "Intel", "Apple"
    std::string name;                       // marketing name, if known
    std::string arch;                       // e.g. "gfx1200" (AMD, KFD topology), "sm120" (NVIDIA), "apple-m1-max"
    int64_t vram_total = 0, vram_used = 0;  // bytes; used includes the desktop; Apple: the GPU working set
    int64_t vram_reserved = 0;       // bytes the driver and firmware keep (nvidia-smi memory.reserved); 0: not known
    bool vram_used_unknown = false;  // vram_used could not be measured (then it is 0, which does not mean idle)
    bool integrated = false;
    int pcie_gen = 0, pcie_width = 0;  // the highest link generation and width the card and slot allow, 0: unknown
    bool headless = false;             // NVIDIA on Linux: no screen is attached (the engine keeps a smaller reserve)
    bool vram_estimated = false;  // Apple: vram_total is 78% of the RAM because neither a wired limit nor the Metal
                                  // device gave the working set
};

struct Hardware {
    std::string os;                   // "linux", "macos"
    std::string distro, distro_like;  // ID and ID_LIKE from /etc/os-release
    std::string distro_name;          // PRETTY_NAME
    std::string cpu, cpu_vendor;      // model name; vendor_id (AuthenticAMD, GenuineIntel)
    int cpu_family = 0;               // 26 (0x1A): AMD Zen 5
    int cores = 0, threads = 0;
    bool avx2 = false, avx512 = false, avx512_vnni = false;
    int64_t ram_total = 0, ram_avail = 0;  // bytes
    double ram_gbs = 0;  // GB/s the CPU reads RAM at, measured at detection (measure_ram_gbs); 0: not measured
    std::vector<Gpu> gpus;
    int64_t disk_free = 0;    // bytes free under work/
    Disk disk;                // drive under work/
    std::string disk_path;    // the folder that was measured for (the install folder, or the checkout)
    DiskSpeed disk_speed;     // measured (measure_disk), otherwise measured = false
    bool kfd_access = false;  // /dev/kfd readable and writable (group render)
    bool wsl = false;         // Linux running under Windows Subsystem for Linux (/proc/version or /dev/dxg)
    bool dxg_access = false;  // /dev/dxg readable and writable (WSL2 GPU passthrough)
};

// CPU read bandwidth of RAM in GB/s: threads read their own slice of a 512 MiB buffer, best of 3 passes; 0 if the
// buffer cannot be allocated. Not part of detect(): the installer measures it once per run for the speed estimate.
double measure_ram_gbs(int threads);

// repo: root of the engine repository (for the free space under work/)
Hardware detect(const std::string& repo);

// For tests: replaces detect() (an empty function restores the real scan), so a test runs on a known machine
void set_hardware_probe(std::function<Hardware(const std::string&)> probe);

// Free bytes where detect(repo) reads them: one file system call, so the setup can ask again while it waits.
// -1 if the file system does not answer.
int64_t free_disk_bytes(const std::string& repo);

#ifdef __APPLE__
void detect_macos(Hardware& h);  // everything but the drive (hw_macos.cpp)
#endif
#ifdef _WIN32
void detect_win32(Hardware& h);  // everything but the drive (hw_win32.cpp)
#endif

}  // namespace tona::install
