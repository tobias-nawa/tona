// Hardware detection on Windows: CPUID, GlobalMemoryStatusEx, registry OS version, and nvidia-smi when present.
#ifdef _WIN32
#include <intrin.h>
#include <windows.h>

#include <cstring>
#include <string>
#include <thread>

#include "core/hw.h"
#include "core/parse.h"
#include "core/sys.h"

namespace tona::install {

namespace {

std::string read_reg_str(const char* subkey, const char* value) {
    char buf[256] = {};
    DWORD size = sizeof buf;
    if (RegGetValueA(HKEY_LOCAL_MACHINE, subkey, value, RRF_RT_REG_SZ, nullptr, buf, &size) != ERROR_SUCCESS) return {};
    return std::string(buf);
}

void detect_os_win32(Hardware& h) {
    h.os = "windows";
    h.distro = "windows";
    const char* key = "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion";
    const std::string product = read_reg_str(key, "ProductName");
    const std::string build = read_reg_str(key, "CurrentBuildNumber");
    h.distro_name = product.empty() ? "Windows" : (build.empty() ? product : product + " (build " + build + ")");
}

void detect_cpu_win32(Hardware& h) {
    int info[4] = {};
    __cpuid(info, 0);
    const int max_leaf = info[0];
    char vendor[13] = {};
    std::memcpy(vendor + 0, &info[1], 4);
    std::memcpy(vendor + 4, &info[3], 4);
    std::memcpy(vendor + 8, &info[2], 4);
    h.cpu_vendor = vendor;

    if (max_leaf >= 1) {
        __cpuid(info, 1);
        const int base = (info[0] >> 8) & 0xF;
        const int ext = (info[0] >> 20) & 0xFF;
        h.cpu_family = base == 0xF ? base + ext : base;
    }
    if (max_leaf >= 7) {
        __cpuidex(info, 7, 0);
        h.avx2 = (info[1] & (1 << 5)) != 0;
        h.avx512 = (info[1] & (1 << 16)) != 0;
        h.avx512_vnni = (info[2] & (1 << 11)) != 0;
    }
    __cpuid(info, static_cast<int>(0x80000000U));
    if (static_cast<unsigned>(info[0]) >= 0x80000004U) {
        char brand[49] = {};
        for (int i = 0; i < 3; i++) {
            __cpuid(info, static_cast<int>(0x80000002U + static_cast<unsigned>(i)));
            std::memcpy(brand + i * 16, info, 16);
        }
        h.cpu = trim(brand);
    }
    h.threads = static_cast<int>(std::thread::hardware_concurrency());
    h.cores = h.threads > 1 ? h.threads / 2 : h.threads;
}

void detect_memory_win32(Hardware& h) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return;
    h.ram_total = static_cast<int64_t>(ms.ullTotalPhys);
    h.ram_avail = static_cast<int64_t>(ms.ullAvailPhys);
}

void detect_gpus_win32(Hardware& h) {
    if (!which("nvidia-smi")) return;
    const RunResult r = run("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits");
    if (r.status != 0) return;
    for (const parse::NvidiaRow& row : parse::nvidia_rows(r.out)) {
        Gpu g;
        g.pci_vendor = 0x10de;
        g.vendor = "NVIDIA";
        g.name = row.name;
        g.vram_total = row.total_mib << 20;
        g.vram_used = row.used_mib << 20;
        h.gpus.push_back(std::move(g));
    }
}

}  // namespace

void detect_win32(Hardware& h) {
    detect_os_win32(h);
    detect_cpu_win32(h);
    detect_memory_win32(h);
    detect_gpus_win32(h);
}

}  // namespace tona::install
#endif
