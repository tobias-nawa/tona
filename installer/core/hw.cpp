// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/hw.h"

#if !defined(__APPLE__) && !defined(_WIN32)
#include <unistd.h>
#endif

#include <filesystem>
#include <format>
#include <set>
#include <sstream>
#include <thread>
#include <utility>

#include "core/hw/hw_amd.h"
#include "core/hw/hw_nvidia.h"
#include "core/hw/hw_rocm.h"
#include "core/parse.h"
#include "core/sys.h"

namespace fs = std::filesystem;

namespace tona::install {

namespace {

#if !defined(__APPLE__) && !defined(_WIN32)
using parse::field;
using parse::num;

// names of known cards (PCI device id); for others only vendor and id are shown
std::string gpu_name(uint32_t vendor, uint32_t device) {
    if (vendor == 0x1002) {
        if (const AmdGpuSpec* spec = find_amd_gpu_spec(device)) return spec->name;
    }
    return {};
}

std::string vendor_name(uint32_t pci_vendor) {
    switch (pci_vendor) {
        case 0x1002:
            return "AMD";
        case 0x10de:
            return "NVIDIA";
        case 0x8086:
            return "Intel";
        default:
            return "?";
    }
}

void detect_os(Hardware& h) {
    h.os = "linux";
    const std::string osr = read_file("/etc/os-release");
    h.distro = field(osr, "ID", '=');
    h.distro_like = field(osr, "ID_LIKE", '=');
    h.distro_name = field(osr, "PRETTY_NAME", '=');
    std::error_code ec;
    const bool has_dxg = fs::exists("/dev/dxg", ec);
    h.dxg_access = has_dxg && access("/dev/dxg", R_OK | W_OK) == 0;
    h.wsl = parse::is_wsl_kernel(read_file("/proc/version")) || has_dxg;
}

void detect_cpu_and_memory(Hardware& h) {
    const std::string cpu = read_file("/proc/cpuinfo");
    h.cpu = field(cpu, "model name", ':');
    h.cpu_vendor = field(cpu, "vendor_id", ':');
    h.cpu_family = (int)num(field(cpu, "cpu family", ':'));
    h.cores = (int)num(field(cpu, "cpu cores", ':'));
    h.threads = (int)std::thread::hardware_concurrency();
    const std::string flags = field(cpu, "flags", ':');
    h.avx2 = parse::has_flag(flags, "avx2");
    h.avx512 = parse::has_flag(flags, "avx512f");
    h.avx512_vnni = parse::has_flag(flags, "avx512_vnni");
    const std::string mem = read_file("/proc/meminfo");
    h.ram_total = num(field(mem, "MemTotal", ':')) * 1024;  // "… kB": stoll reads only the number
    h.ram_avail = num(field(mem, "MemAvailable", ':')) * 1024;
}

// number of the render node of a DRM device (renderD128 → 128), -1 if none
int render_minor(const fs::path& dev) {
    std::error_code ec;
    for (const auto& d : fs::directory_iterator(dev / "drm", ec)) {
        const std::string n = d.path().filename();
        if (n.starts_with("renderD")) return (int)num(n.substr(7));
    }
    return -1;
}

Gpu read_gpu(const fs::path& dev) {
    Gpu g;
    g.pci_vendor = (uint32_t)num(trim(read_file(dev / "vendor")));
    g.pci_device = (uint32_t)num(trim(read_file(dev / "device")));
    g.vendor = vendor_name(g.pci_vendor);
    g.name = gpu_name(g.pci_vendor, g.pci_device);
    g.vram_total = num(trim(read_file(dev / "mem_info_vram_total")));
    const std::string used = trim(read_file(dev / "mem_info_vram_used"));
    g.vram_used = num(used);
    g.vram_used_unknown = used.empty();
    // like the engine: below 4 GB of own VRAM a card counts as integrated (discrete Intel Arc has >= 4 GB)
    g.integrated = (g.pci_vendor == 0x8086 || g.pci_vendor == 0x1002) && g.vram_total < (4LL << 30);
    return g;
}

// KFD nodes carry gfx_target_version (120000 → gfx1200) and the number of their render node
void detect_amd_arch(std::vector<Gpu>& gpus, const std::vector<int>& minors) {
    std::error_code ec;
    for (const auto& n : fs::directory_iterator("/sys/class/kfd/kfd/topology/nodes", ec)) {
        const std::string props = read_file(n.path() / "properties");
        const int64_t v = num(field(props, "gfx_target_version", ' '));
        const int64_t minor = num(field(props, "drm_render_minor", ' '));
        if (v <= 0) continue;
        for (size_t i = 0; i < gpus.size(); i++)
            if (minors[i] == minor) gpus[i].arch = parse::gfx_name(v);
    }
}

void detect_gpus(Hardware& h) {
    std::error_code ec;
    std::set<std::string> cards;
    for (const auto& c : fs::directory_iterator("/sys/class/drm", ec)) {
        const std::string name = c.path().filename();
        if (name.starts_with("card") && !name.contains('-')) cards.insert(c.path());
    }
    std::vector<int> minors;
    for (const std::string& c : cards) {
        const fs::path dev = fs::path(c) / "device";
        const Gpu g = read_gpu(dev);
        if (!g.pci_vendor) continue;
        h.gpus.push_back(g);
        minors.push_back(render_minor(dev));
    }
    detect_amd_arch(h.gpus, minors);
    // Headless Linux servers, containers (nvidia-container-toolkit), and WSL2 may expose NVIDIA GPUs only through
    // nvidia-smi without /sys/class/drm/card* entries; existing DRM NVIDIA entries are still filled in place.
    detect_nvidia(h, true);
    if (h.wsl) detect_rocm(h);
}

#endif

// The folder whose file system holds the models of `repo`
fs::path storage_folder(const std::string& repo) {
    std::error_code ec;
    const fs::path work = fs::path(repo) / "work";
    fs::path where = fs::exists(work, ec) ? work : fs::path(repo);
    if (where.empty()) where = fs::current_path(ec);
    if (!where.is_absolute()) {
        const fs::path abs = fs::absolute(where, ec);
        if (!ec && !abs.empty()) where = abs;
    }
    // a release root or custom --models-dir may not exist yet: walk up to the nearest existing parent
    while (!fs::exists(where, ec) && where.has_parent_path() && where != where.parent_path()) {
        ec.clear();
        where = where.parent_path();
    }
    return where;
}

void detect_storage(Hardware& h, const std::string& repo) {
    if (const int64_t free = free_disk_bytes(repo); free >= 0) h.disk_free = free;
    h.disk = detect_disk(storage_folder(repo).string());
    h.disk_path = repo;
}

}  // namespace

int64_t free_disk_bytes(const std::string& repo) {
    std::error_code ec;
    const fs::space_info sp = fs::space(storage_folder(repo), ec);
    return ec ? -1 : static_cast<int64_t>(sp.available);
}

namespace {
std::function<Hardware(const std::string&)>& hardware_override() {
    static std::function<Hardware(const std::string&)> f;
    return f;
}
}  // namespace

void set_hardware_probe(std::function<Hardware(const std::string&)> probe) { hardware_override() = std::move(probe); }

Hardware detect(const std::string& repo) {
    if (hardware_override()) return hardware_override()(repo);
    Hardware h;
#if defined(_WIN32)
    detect_win32(h);
#elif defined(__APPLE__)
    detect_macos(h);
#else
    detect_os(h);
    detect_cpu_and_memory(h);
    detect_gpus(h);
    h.kfd_access = access("/dev/kfd", R_OK | W_OK) == 0;
#endif
    detect_storage(h, repo);
    return h;
}

}  // namespace tona::install
