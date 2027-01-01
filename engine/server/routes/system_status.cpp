// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/routes/system_status.h"

#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>

#include "base/host_mem.h"

#if defined(__linux__)
#include <dlfcn.h>
#elif defined(_WIN32)
#include <windows.h>

// Keep <windows.h> above <dxgi.h> so clang-format does not reorder them
#include <dxgi.h>

#include "base/vram_win32.h"
#endif

namespace tona::server {

namespace {

#if defined(__linux__)

// Number from a sysfs file (-1: missing)
double read_num(const std::string& path) {
    std::ifstream f(path);
    std::string text;
    if (!std::getline(f, text) || text.empty()) return -1.0;
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    return end == text.c_str() ? -1.0 : v;
}

std::string amd_gpu_device(const std::filesystem::path& drm_root) {
    std::string best;
    double most = 0.0;
    for (int i = 0; i < 8; i++) {
        const std::string d = (drm_root / std::format("card{}", i) / "device").string();
        if (const double v = read_num(d + "/mem_info_vram_total"); v > most) {
            most = v;
            best = d;
        }
    }
    return best;
}

std::string hwmon_dir(const std::string& dev) {
    if (dev.empty()) return {};
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dev + "/hwmon", ec)) return e.path().string();
    return {};
}

bool read_amd_sysfs_dev(const std::string& dev, const std::string& hw, GpuStatus& out) {
    if (dev.empty()) return false;
    out.vram_used = read_num(dev + "/mem_info_vram_used");
    out.vram_total = read_num(dev + "/mem_info_vram_total");
    out.busy = read_num(dev + "/gpu_busy_percent");
    if (!hw.empty()) {
        out.power_w = read_num(hw + "/power1_average") / 1e6;
        out.power_cap_w = read_num(hw + "/power1_cap") / 1e6;
        out.sclk_mhz = read_num(hw + "/freq1_input") / 1e6;
        out.temp_c = read_num(hw + "/temp1_input") / 1e3;
        out.temp_junction_c = read_num(hw + "/temp2_input") / 1e3;
    }
    return out.vram_total > 0.0;
}

bool read_amd_sysfs(GpuStatus& out) {
    static const std::string dev = amd_gpu_device("/sys/class/drm");
    static const std::string hw = hwmon_dir(dev);
    return read_amd_sysfs_dev(dev, hw, out);
}

// Lightweight runtime NVML probe via dlopen (zero hard link dependency on libnvidia-ml).
struct NvmlApi {
    struct Memory {
        unsigned long long total = 0;
        unsigned long long free = 0;
        unsigned long long used = 0;
    };
    struct Util {
        unsigned int gpu = 0;
        unsigned int memory = 0;
    };
    using Device = void*;
    using InitFn = int (*)();
    using CountFn = int (*)(unsigned int*);
    using HandleFn = int (*)(unsigned int, Device*);
    using MemFn = int (*)(Device, Memory*);
    using UtilFn = int (*)(Device, Util*);
    using TempFn = int (*)(Device, unsigned int, unsigned int*);
    using PowerFn = int (*)(Device, unsigned int*);
    using ClockFn = int (*)(Device, unsigned int, unsigned int*);

    void* lib = nullptr;
    CountFn device_count = nullptr;
    HandleFn device_handle = nullptr;
    MemFn memory_info = nullptr;
    UtilFn utilization = nullptr;
    TempFn temperature = nullptr;
    PowerFn power_usage = nullptr;
    PowerFn power_limit = nullptr;
    ClockFn clock_info = nullptr;
    bool ready = false;

    NvmlApi() {
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        auto init = reinterpret_cast<InitFn>(dlsym(lib, "nvmlInit_v2"));
        if (!init) init = reinterpret_cast<InitFn>(dlsym(lib, "nvmlInit"));
        device_count = reinterpret_cast<CountFn>(dlsym(lib, "nvmlDeviceGetCount_v2"));
        device_handle = reinterpret_cast<HandleFn>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
        memory_info = reinterpret_cast<MemFn>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
        utilization = reinterpret_cast<UtilFn>(dlsym(lib, "nvmlDeviceGetUtilizationRates"));
        temperature = reinterpret_cast<TempFn>(dlsym(lib, "nvmlDeviceGetTemperature"));
        power_usage = reinterpret_cast<PowerFn>(dlsym(lib, "nvmlDeviceGetPowerUsage"));
        power_limit = reinterpret_cast<PowerFn>(dlsym(lib, "nvmlDeviceGetPowerManagementLimit"));
        clock_info = reinterpret_cast<ClockFn>(dlsym(lib, "nvmlDeviceGetClockInfo"));
        ready = init && device_count && device_handle && memory_info && init() == 0;
        if (!ready && lib != nullptr) {
            dlclose(lib);
            lib = nullptr;
        }
    }
};

void read_nvml_extras(const NvmlApi& api, NvmlApi::Device dev, GpuStatus& out) {
    NvmlApi::Util util{};
    if (api.utilization && api.utilization(dev, &util) == 0) out.busy = static_cast<double>(util.gpu);
    unsigned int val = 0;
    if (api.power_usage && api.power_usage(dev, &val) == 0) out.power_w = static_cast<double>(val) / 1e3;
    if (api.power_limit && api.power_limit(dev, &val) == 0) out.power_cap_w = static_cast<double>(val) / 1e3;
    if (api.clock_info && api.clock_info(dev, 0, &val) == 0) out.sclk_mhz = static_cast<double>(val);
    if (api.temperature && api.temperature(dev, 0, &val) == 0) out.temp_c = static_cast<double>(val);
}

bool read_nvidia_nvml(GpuStatus& out) {
    static const NvmlApi api;
    if (!api.ready) return false;
    unsigned int count = 0;
    if (api.device_count(&count) != 0 || count == 0) return false;
    NvmlApi::Device best_dev = nullptr;
    NvmlApi::Memory best_mem{};
    for (unsigned int i = 0; i < count; ++i) {
        NvmlApi::Device dev = nullptr;
        NvmlApi::Memory mem{};
        if (api.device_handle(i, &dev) == 0 && api.memory_info(dev, &mem) == 0 && mem.total > best_mem.total) {
            best_dev = dev;
            best_mem = mem;
        }
    }
    if (!best_dev) return false;
    out.vram_total = static_cast<double>(best_mem.total);
    out.vram_used = static_cast<double>(best_mem.used);
    read_nvml_extras(api, best_dev, out);
    return true;
}

#elif defined(_WIN32)

bool read_win32_gpu(GpuStatus& out) {
    HMODULE mod = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return false;
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    const auto create =
        reinterpret_cast<CreateFactoryFn>(reinterpret_cast<void*>(GetProcAddress(mod, "CreateDXGIFactory1")));
    IDXGIFactory1* factory = nullptr;
    uint64_t best_total = 0;
    base::AdapterId best_id;
    if (create && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) && factory) {
        for (UINT i = 0;; ++i) {
            IDXGIAdapter1* adapter = nullptr;
            if (!SUCCEEDED(factory->EnumAdapters1(i, &adapter)) || !adapter) break;
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(adapter->GetDesc1(&desc)) && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 &&
                desc.DedicatedVideoMemory > best_total) {
                best_total = static_cast<uint64_t>(desc.DedicatedVideoMemory);
                best_id.has_luid = true;
                best_id.luid_high = static_cast<uint32_t>(desc.AdapterLuid.HighPart);
                best_id.luid_low = desc.AdapterLuid.LowPart;
            }
            adapter->Release();
        }
        factory->Release();
    }
    FreeLibrary(mod);
    if (best_total == 0) return false;
    out.vram_total = static_cast<double>(best_total);
    if (const auto used = base::dedicated_vram_in_use(best_id); used && *used >= 0) {
        out.vram_used = static_cast<double>(*used);
    }
    return true;
}

#endif

GpuStatus probe_gpu_status() {
    GpuStatus g;
#if defined(__APPLE__)
    // One memory for CPU and GPU, and no sysfs: the discrete fields stay -1 and the client reads RAM instead.
    g.unified = true;
#elif defined(_WIN32)
    read_win32_gpu(g);
#elif defined(__linux__)
    GpuStatus amd;
    GpuStatus nv;
    const bool has_amd = read_amd_sysfs(amd);
    const bool has_nv = read_nvidia_nvml(nv);
    g = pick_primary_gpu(amd, has_amd, nv, has_nv);
#endif
    return g;
}

}  // namespace

#if defined(__linux__)
bool read_amd_sysfs_from(const std::filesystem::path& drm_root, GpuStatus& out) {
    const std::string dev = amd_gpu_device(drm_root);
    return read_amd_sysfs_dev(dev, hwmon_dir(dev), out);
}
#endif

GpuStatus pick_primary_gpu(const GpuStatus& a, bool has_a, const GpuStatus& b, bool has_b) {
    if (has_a && has_b) return b.vram_total > a.vram_total ? b : a;
    if (has_a) return a;
    if (has_b) return b;
    return {};
}

json format_system_status(const GpuStatus& gpu, uint64_t ram_total, uint64_t ram_avail) {
    json g = {{"vram_used", gpu.vram_used}, {"vram_total", gpu.vram_total},          {"busy", gpu.busy},
              {"power_w", gpu.power_w},     {"power_cap_w", gpu.power_cap_w},        {"sclk_mhz", gpu.sclk_mhz},
              {"temp_c", gpu.temp_c},       {"temp_junction_c", gpu.temp_junction_c}};
    if (gpu.unified) g["unified"] = true;
    return {{"gpu", g},
            {"ram", {{"total", static_cast<double>(ram_total)}, {"available", static_cast<double>(ram_avail)}}}};
}

json system_status() {
    return format_system_status(probe_gpu_status(), base::total_ram_bytes(), base::available_ram_bytes());
}

}  // namespace tona::server
