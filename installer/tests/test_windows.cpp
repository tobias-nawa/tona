// The Windows user path in the installer: the CUDA module on an invented RTX PRO 6000 machine (the one of
// research/measurements/2026-11-30-cuda-windows-rtxpro6000.md), the class of a machine far above the classes, the plan
// without a backend, the GPU line and the paths of the platform. Pure text and structs: no GPU, no network.
#include <string>

#include "core/cli_plan.h"
#include "core/describe.h"
#include "core/flow.h"
#include "core/hw.h"
#include "core/hw/hw_nvidia.h"
#include "core/module.h"
#include "core/parse.h"
#include "core/pkgs.h"
#include "core/release_steps.h"
#include "core/report.h"
#include "core/sys.h"
#include "offer/offer.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {
bool has(const std::string& text, const std::string& part) { return text.contains(part); }
}  // namespace

namespace {

constexpr double kGiB = 1073741824.0;

in::Hardware rtx_pro_6000() {
    in::Hardware h;
    h.os = "windows", h.distro = "windows", h.distro_name = "Windows 10 Pro (build 19045)";
    h.cpu = "AMD EPYC 9354 32-Core Processor", h.cpu_vendor = "AuthenticAMD", h.cores = 8, h.threads = 16;
    h.avx2 = true, h.avx512 = true, h.avx512_vnni = true;
    h.ram_total = static_cast<int64_t>(146.9 * kGiB), h.ram_avail = static_cast<int64_t>(128.6 * kGiB);
    h.disk_free = static_cast<int64_t>(270e9);
    const auto rows =
        in::parse::nvidia_rows("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 441, 12.0, 0x2BB510DE\n");
    in::apply_nvidia_rows(h.gpus, rows, true);
    return h;
}

void test_detection_rows() {
    const in::Hardware h = rtx_pro_6000();
    EXPECT(h.gpus.size() == 1);
    const in::Gpu& g = h.gpus[0];
    EXPECT(g.vendor == "NVIDIA" && g.pci_vendor == 0x10de && g.pci_device == 0x2BB5 && g.arch == "sm120");
    EXPECT(g.vram_total == (97887LL << 20) && g.vram_used == (441LL << 20) && !g.integrated);
    // Linux: the card of sysfs has no memory yet and gets the row; no second card appears
    std::vector<in::Gpu> sysfs(1);
    sysfs[0].vendor = "NVIDIA", sysfs[0].pci_vendor = 0x10de;
    in::apply_nvidia_rows(sysfs, in::parse::nvidia_rows("GeForce RTX 4090, 24564, 1021, 8.9, 0x268410DE\n"), false);
    EXPECT(sysfs.size() == 1 && sysfs[0].arch == "sm89" && sysfs[0].vram_total == (24564LL << 20));
    // a row without a card is dropped when sysfs is the source of the cards
    in::apply_nvidia_rows(sysfs, in::parse::nvidia_rows("A, 1, 0\nB, 2, 0\n"), false);
    EXPECT(sysfs.size() == 1);
}

void test_module() {
    const in::Hardware h = rtx_pro_6000();
    const in::Module* m = in::find_module(h);
    EXPECT(m && m->name() == "cuda");
    if (!m) return;
    const in::Settings s = m->recommend(h);
    // decimal GB, as TONA_VRAM_GB: (97887 - 441) MiB minus a reserve of 0.64 GB
    EXPECT(s.vram_gb > 100 && s.vram_gb < 102 && s.ram_gb > 130 && !s.shell);
    for (const in::Note& n : m->check(h, s)) EXPECT(!n.warn);
    // only the Windows release has the CUDA backend; an AMD or an old NVIDIA card is not this module's
    in::Hardware linux_box = h;
    linux_box.os = "linux";
    EXPECT(!in::cuda_nvidia_module().pick(linux_box));
    in::Hardware old = h;
    old.gpus[0].arch = "sm75";
    EXPECT(!in::cuda_nvidia_module().pick(old));
    EXPECT(in::cuda_nvidia_module().estimate(h, s, "coder-iq1_m").decode.hi <= 0);
}

void test_class_of_a_big_machine() {
    const in::HwMatch big = in::match_hw_class(rtx_pro_6000());
    EXPECT(!big.exact && big.cls == "pc-16gb-vram-64gb-ram");
    const tona::offer::HwClass* c = tona::offer::find_hw_class(big.cls);
    EXPECT(c != nullptr);
    if (!c) return;
    const std::string text = in::class_text(*c, big.exact, rtx_pro_6000());
    EXPECT(has(text, "nearest class") && has(text, "103 GB VRAM") && has(text, "158 GB RAM"));
    // the reference PC and a 128 GB PC with the same card stay in their class
    in::Hardware pc = rtx_pro_6000();
    pc.gpus[0].vram_total = static_cast<int64_t>(15.9 * kGiB), pc.ram_total = static_cast<int64_t>(125 * kGiB);
    EXPECT(in::match_hw_class(pc).exact);
}

void test_text() {
    const in::Hardware h = rtx_pro_6000();
    const std::string hw = in::hardware_text(h, in::find_module(h));
    EXPECT(has(hw, "GPU:     NVIDIA RTX PRO 6000 Blackwell Server Edition [10de:2bb5] sm120"));
    EXPECT(!has(hw, "NVIDIA NVIDIA") && has(hw, "Backend: NVIDIA CUDA"));
    // no card of a backend: the error comes first, no model and no download size follow
    in::Hardware none = h;
    none.gpus.clear();
    const in::PlanDoc plan = in::make_plan(none, nullptr, {}, {}, true, "models");
    const std::string text = in::plan_text(plan);
    EXPECT(has(text, "ERROR: no backend runs on this hardware") && !has(text, "Download:") && !has(text, "Models:"));
    // the hint of the optional Claude Code is the Windows one
    const std::vector<in::Package> pk = in::check_packages(h, {}, false);
    bool hint = false;
    for (const in::Package& p : pk)
        if (p.id == "claude") hint = has(p.hint, "install.ps1") && !has(p.hint, "| bash");
    EXPECT(hint);
}

void test_release_platform_selection() {
    const in::Hardware gpu_box = rtx_pro_6000();
    in::Settings s;
    EXPECT(in::release_platform(gpu_box, s) == "windows-x86_64-cuda");
    s.backend = "cpu";
    EXPECT(in::release_platform(gpu_box, s) == "windows-x86_64");
    s.backend.clear();
    in::Hardware no_gpu = gpu_box;
    no_gpu.gpus.clear();
    EXPECT(in::release_platform(no_gpu, s) == "windows-x86_64");
    in::Hardware old_gpu = gpu_box;
    old_gpu.gpus[0].arch = "sm75";
    EXPECT(in::release_platform(old_gpu, s) == "windows-x86_64");
    in::Hardware linux_box = gpu_box;
    linux_box.os = "linux";
    EXPECT(in::release_platform(linux_box, s) == "linux-x86_64-gfx1200");
    in::Hardware mac_box = gpu_box;
    mac_box.os = "macos";
    EXPECT(in::release_platform(mac_box, s) == "macos-arm64");
}

void test_platform_helpers() {
#ifdef _WIN32
    EXPECT(in::exe_name("a/tona") == "a/tona.exe" && in::native_path("C:/a/b/c") == "C:\\a\\b\\c");
    EXPECT(in::shell_arg("C:\\a b\\c") == "\"C:\\a b\\c\"" && in::quote("a b") == "'a b'");
#else
    EXPECT(in::exe_name("a/tona") == "a/tona" && in::native_path("/a/b") == "/a/b" && in::shell_arg("a b") == "'a b'");
#endif
}

}  // namespace

int main() {
    return tona::test::guard("windows", [&] {
        return run("windows", [&] {
            test_detection_rows();
            test_module();
            test_class_of_a_big_machine();
            test_text();
            test_release_platform_selection();
            test_platform_helpers();
        });
    });
}
