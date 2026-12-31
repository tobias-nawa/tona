// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for WSL2 GPU detection fallback (nvidia-smi and rocminfo without /sys/bus/pci), support level, preflight
// checks, release platform selection, and speed estimates.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "core/describe.h"
#include "core/flow.h"
#include "core/hw.h"
#include "core/hw/hw_nvidia.h"
#include "core/hw/hw_rocm.h"
#include "core/module.h"
#include "core/parse.h"
#include "core/preflight.h"
#include "core/release/pkgs.h"
#include "core/release/release_steps.h"
#include "core/report.h"
#include "testing/test_support.h"
#include "update/switch.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

constexpr double kGiB = 1073741824.0;

in::Hardware base_wsl_hw() {
    in::Hardware h;
    h.os = "linux";
    h.distro = "ubuntu";
    h.distro_name = "Ubuntu 24.04.2 LTS";
    h.wsl = in::parse::is_wsl_kernel("Linux version 6.6.36.3-microsoft-standard-WSL2 (root@host) #1 SMP");
    h.dxg_access = true;
    h.kfd_access = false;
    h.cpu = "AMD Ryzen 9 9950X 16-Core Processor";
    h.cpu_vendor = "AuthenticAMD";
    h.cores = 16;
    h.threads = 32;
    h.avx2 = true;
    h.avx512 = true;
    h.avx512_vnni = true;
    h.ram_total = static_cast<int64_t>(48 * kGiB);
    h.ram_avail = static_cast<int64_t>(40 * kGiB);
    h.disk_free = static_cast<int64_t>(300e9);
    return h;
}

const in::PreflightItem* find_item(const std::vector<in::PreflightItem>& items, const std::string& label) {
    for (const in::PreflightItem& it : items)
        if (it.label == label) return &it;
    return nullptr;
}

bool has_blocking(const std::vector<in::Note>& notes) {
    for (const in::Note& n : notes)
        if (n.warn) return true;
    return false;
}

void test_wsl_nvidia_fallback() {
    in::Hardware h = base_wsl_hw();
    EXPECT(h.wsl);
    // Simulate empty /sys/class/drm in WSL2 and fallback to nvidia-smi CSV output with [N/A] fields
    const auto rows = in::parse::nvidia_rows("NVIDIA GeForce RTX 4090, 24564, 812, 8.9, [N/A]\n");
    in::apply_nvidia_rows(h.gpus, rows, h.wsl);
    EXPECT(h.gpus.size() == 1);
    EXPECT(h.gpus[0].vendor == "NVIDIA" && h.gpus[0].name == "NVIDIA GeForce RTX 4090");
    EXPECT(h.gpus[0].arch == "sm89" && h.gpus[0].vram_total == (24564LL << 20));

    const in::Module* m = in::find_module(h);
    EXPECT(m && m->name() == "cuda");
    if (!m) return;

    const in::Settings s = m->recommend(h);
    EXPECT(s.backend == "cuda" && s.vram_gb > 20.0);
    EXPECT(!has_blocking(m->check(h, s)));
    EXPECT(in::release_platform(h, s) == "linux-x86_64-cuda");
    EXPECT(m->estimate(h, s, "inkling-2-mini-iq3_s").decode.hi > 0);

    const std::string report = in::hardware_text(h, m);
    EXPECT(report.contains("Ubuntu 24.04.2 LTS (WSL2)"));
    EXPECT(report.contains("NVIDIA GeForce RTX 4090"));

    const in::SupportNotice sup = in::hardware_support(h, m, in::match_hw_class(h));
    EXPECT(sup.level == in::SupportLevel::Experimental && sup.label == "experimental");
    EXPECT(sup.detail.contains("WSL2"));

    in::PreflightInput ok_in{&h, m, in::match_hw_class(h), 8662, in::PortState::Free};
    const auto ok_items = in::preflight_checks(ok_in);
    EXPECT(in::preflight_all_ok(ok_items));
    EXPECT(find_item(ok_items, "GPU access") && find_item(ok_items, "GPU access")->detail.contains("/dev/dxg"));

    // Missing /dev/dxg fails both preflight and module check with an actionable hint
    h.dxg_access = false;
    in::PreflightInput bad_in{&h, m, in::match_hw_class(h), 8662, in::PortState::Free};
    const auto bad_items = in::preflight_checks(bad_in);
    EXPECT(find_item(bad_items, "GPU access") && !find_item(bad_items, "GPU access")->ok);
    EXPECT(has_blocking(m->check(h, s)));
}

void test_wsl_nvidia_packages() {
    in::Hardware h = base_wsl_hw();
    in::apply_nvidia_rows(h.gpus, in::parse::nvidia_rows("NVIDIA GeForce RTX 4090, 24564, 812, 8.9, [N/A]\n"), h.wsl);
    const in::Module* m = in::find_module(h);
    EXPECT(m && m->name() == "cuda");
    if (!m) return;

    const std::vector<in::Package> pkgs = m->packages(h);
    EXPECT(pkgs.size() == 2);
    if (pkgs.size() == 2) {
        EXPECT(pkgs[0].id == "/dev/dxg" && pkgs[0].found);
        EXPECT(pkgs[1].id == "nvidia-smi" && pkgs[1].alt == std::vector<std::string>{"/usr/lib/wsl/lib/nvidia-smi"});
    }
    h.dxg_access = false;
    const std::vector<in::Package> no_dxg = m->packages(h);
    EXPECT(no_dxg.size() == 2 && no_dxg[0].id == "/dev/dxg" && !no_dxg[0].found);

#ifndef _WIN32
    // check_packages resolves an executable via absolute-path alt even when id is absent from PATH
    TempDir dir("wsl-pkg-alt");
    const fs::path fake_smi = dir.path() / "nvidia-smi";
    std::ofstream(fake_smi) << "#!/bin/sh\necho 'NVIDIA-SMI version : 560.35.03'\n";
    fs::permissions(fake_smi, fs::perms::owner_all);
    in::Package smi{.id = "tona-nonexistent-nvidia-smi", .purpose = "NVIDIA driver", .alt = {fake_smi.string()}};
    const std::vector<in::Package> found = in::check_packages(h, {smi}, true);
    EXPECT(found.size() == 1 && found[0].found && found[0].id == fake_smi.string() && found[0].version == "560.35.03");

    in::Package missing{
        .id = "tona-nonexistent-nvidia-smi", .purpose = "NVIDIA driver", .alt = {(dir.path() / "missing").string()}};
    const std::vector<in::Package> not_found = in::check_packages(h, {missing}, true);
    EXPECT(not_found.size() == 1 && !not_found[0].found);
#endif
}

void test_wsl_rocm_fallback() {
    in::Hardware h = base_wsl_hw();
    const char* const kRocm =
        "Agent 1\n"
        "  Name:                    gfx1200\n"
        "  Marketing Name:          AMD Radeon RX 9060 XT\n"
        "  Device Type:             GPU\n"
        "  Pool Info:\n"
        "    Pool 1\n"
        "      Segment:                 GLOBAL; FLAGS: COARSE GRAINED\n"
        "      Size:                    16695296(0xfec000) KB\n";
    const auto rows = in::parse::rocm_rows(kRocm);
    in::apply_rocm_rows(h.gpus, rows);
    // Repeated application does not duplicate an existing AMD GPU
    in::apply_rocm_rows(h.gpus, rows);
    EXPECT(h.gpus.size() == 1);
    EXPECT(h.gpus[0].vendor == "AMD" && h.gpus[0].arch == "gfx1200" && !h.gpus[0].integrated);

    const in::Module* m = in::find_module(h);
    EXPECT(m && m->name() == "hip-gfx1200");
    if (!m) return;

    const in::Settings s = m->recommend(h);
    EXPECT(!has_blocking(m->check(h, s)));
    EXPECT(in::release_platform(h, s) == "linux-x86_64-hip");
    // Even without Chip ID (pci_device == 0), arch fallback produces a valid speed estimate
    EXPECT(m->estimate(h, s, "inkling-2-mini-iq3_s").decode.hi > 0);
    EXPECT(m->packages(h).size() == 1 && m->packages(h)[0].id == "/dev/dxg" && m->packages(h)[0].found);

    const in::SupportNotice sup = in::hardware_support(h, m, in::match_hw_class(h));
    EXPECT(sup.level == in::SupportLevel::Experimental && sup.label == "experimental");
}

#ifndef _WIN32
void test_wsl_unit_step_without_systemd() {
    struct EnvGuard {
        const char* name;
        std::optional<std::string> old;
        explicit EnvGuard(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) old = v;
            ::unsetenv(n);
        }
        ~EnvGuard() {
            if (old)
                ::setenv(name, old->c_str(), 1);
            else
                ::unsetenv(name);
        }
        EnvGuard(const EnvGuard&) = delete;
        EnvGuard& operator=(const EnvGuard&) = delete;
    };
    const EnvGuard dbus_guard("DBUS_SESSION_BUS_ADDRESS");
    const EnvGuard xdg_guard("XDG_RUNTIME_DIR");
    EXPECT(!tona::update::systemd_user_available());

    TempDir dir("wsl-no-systemd");
    in::Target t;
    t.release = true;
    t.root = (dir.path() / "root").string();
    t.unit_dir = (dir.path() / "units").string();
    t.bin_dir = (dir.path() / "bin").string();
    t.models_dir = (dir.path() / "models").string();
    t.cache_dir = (dir.path() / "cache").string();

    auto find_unit_step = [&](const in::Settings& s) {
        for (const in::Step& st : in::plan_release_steps({}, s, t, {}))
            if (st.title.contains("service")) return st;
        return in::Step{};
    };

    // Default setup (service == false): writes unit files, warns, and returns 0 instead of aborting setup
    in::Settings off;
    off.service = false;
    std::string log;
    const int rc_off = find_unit_step(off).action([&](const std::string& l) { log += l + "\n"; });
    EXPECT(rc_off == 0);
    EXPECT(fs::exists(fs::path(t.unit_dir) / "tona-server.service"));
    EXPECT(fs::exists(fs::path(t.unit_dir) / "tona-agent.service"));
    EXPECT(log.contains("systemd --user is not available") && log.contains("tona start"));
    // A note, not a warning: nothing is wrong, the server just starts by hand here
    EXPECT(log.contains("note: no service manager here") && !log.contains("warning"));

    // Explicit --autostart (service == true): fails with an actionable hint
    in::Settings on;
    on.service = true;
    log.clear();
    const int rc_on = find_unit_step(on).action([&](const std::string& l) { log += l + "\n"; });
    EXPECT(rc_on == 1 && log.contains("systemd --user is not available"));
}
#endif

void test_headless_linux_nvidia_detection() {
    // Native headless Linux / container: wsl == false, empty DRM GPU list, nvidia-smi output adds GPU
    in::Hardware h;
    h.os = "linux", h.distro = "ubuntu", h.wsl = false, h.avx2 = true;
    h.ram_total = static_cast<int64_t>(48 * kGiB), h.disk_free = static_cast<int64_t>(300e9);
    const auto rows = in::parse::nvidia_rows("NVIDIA L40S, 46068, 400, 8.9, 0x26B910DE\n");
    in::apply_nvidia_rows(h.gpus, rows, true);
    EXPECT(h.gpus.size() == 1);
    EXPECT(h.gpus[0].vendor == "NVIDIA" && h.gpus[0].name == "NVIDIA L40S" && h.gpus[0].arch == "sm89");
    EXPECT(h.gpus[0].vram_total == (46068LL << 20));
    const in::Module* m = in::find_module(h);
    EXPECT(m && m->name() == "cuda");

    // Existing DRM NVIDIA entry (vram_total == 0) is filled in place without duplicating it
    in::Hardware desktop = h;
    desktop.gpus.clear();
    in::Gpu igpu;
    igpu.pci_vendor = 0x1002, igpu.vendor = "AMD", igpu.integrated = true, igpu.vram_total = (512LL << 20);
    in::Gpu drm_nv;
    drm_nv.pci_vendor = 0x10de, drm_nv.pci_device = 0x2684, drm_nv.vendor = "NVIDIA", drm_nv.vram_total = 0;
    desktop.gpus = {igpu, drm_nv};
    in::apply_nvidia_rows(desktop.gpus, rows, true);
    EXPECT(desktop.gpus.size() == 2);
    EXPECT(desktop.gpus[1].vendor == "NVIDIA" && desktop.gpus[1].name == "NVIDIA L40S" &&
           desktop.gpus[1].vram_total == (46068LL << 20));
}

}  // namespace

int main() {
    return run("wsl", [] {
        test_wsl_nvidia_fallback();
        test_wsl_nvidia_packages();
        test_wsl_rocm_fallback();
        test_headless_linux_nvidia_detection();
#ifndef _WIN32
        test_wsl_unit_step_without_systemd();
#endif
        return 0;
    });
}
