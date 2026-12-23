// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Hardware detection on Windows: CPUID, GlobalMemoryStatusEx, registry OS version, DXGI AMD GPUs, and nvidia-smi.
#ifdef _WIN32
#include <dxgi.h>
#include <intrin.h>
#include <windows.h>

#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "base/vram_win32.h"
#include "core/hw.h"
#include "core/hw/hw_amd.h"
#include "core/hw/hw_nvidia.h"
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
    h.distro_name = parse::win32_os_name(product, build);
}

// Physical cores from the system. A thread count halved would be wrong without SMT (and on hybrid CPUs); 0: unknown.
int physical_cores_win32() {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (bytes == 0) return 0;
    std::vector<unsigned char> buf(bytes);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &bytes))
        return 0;
    return parse::count_core_records(buf.data(), bytes);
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
    h.cores = physical_cores_win32();
    if (h.cores <= 0) h.cores = h.threads;  // the system did not answer: never invent an SMT factor
}

void detect_memory_win32(Hardware& h) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return;
    h.ram_total = static_cast<int64_t>(ms.ullTotalPhys);
    h.ram_avail = static_cast<int64_t>(ms.ullAvailPhys);
}

// Detect discrete AMD GPUs via DXGI (dynamically loaded from System32 so no extra import lib or DLL hijack risk).
void detect_amd_win32(Hardware& h) {
    HMODULE mod = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return;
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = reinterpret_cast<CreateFactoryFn>(GetProcAddress(mod, "CreateDXGIFactory1"));
    IDXGIFactory1* factory = nullptr;
    if (create && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) && factory) {
        IDXGIAdapter1* adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.VendorId == 0x1002 &&
                (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
                Gpu g;
                g.pci_vendor = desc.VendorId;
                g.pci_device = desc.DeviceId;
                g.vendor = "AMD";
                g.arch = amd_arch_for_device(desc.DeviceId);
                char name[256] = {};
                WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, sizeof name, nullptr, nullptr);
                g.name = trim(name);
                g.vram_total = static_cast<int64_t>(desc.DedicatedVideoMemory);
                g.integrated = g.vram_total < (4LL << 30);
                // DXGI gives the size only; what the other programs hold comes from the adapter counter (by LUID)
                base::AdapterId id;
                id.has_luid = true;
                id.luid_high = static_cast<uint32_t>(desc.AdapterLuid.HighPart);
                id.luid_low = desc.AdapterLuid.LowPart;
                const auto used = base::dedicated_vram_in_use(id);
                g.vram_used = used.value_or(0);
                g.vram_used_unknown = !used;
                h.gpus.push_back(std::move(g));
            }
            adapter->Release();
        }
        factory->Release();
    }
    FreeLibrary(mod);
}

}  // namespace

void detect_win32(Hardware& h) {
    detect_os_win32(h);
    detect_cpu_win32(h);
    detect_memory_win32(h);
    detect_amd_win32(h);
    detect_nvidia(h, true);
}

}  // namespace tona::install
#endif
