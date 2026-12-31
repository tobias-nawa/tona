// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Windows user path in the installer: the CUDA module on an invented RTX PRO 6000 machine (the one of
// research/measurements/2026-11-30-cuda-windows-rtxpro6000.md), the class of a machine far above the classes, the plan
// without a backend, the GPU line and the paths of the platform. Pure text and structs: no GPU, no network.
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/cli_plan.h"
#include "core/config.h"
#include "core/describe.h"
#include "core/flow.h"
#include "core/hw.h"
#include "core/hw/hw_amd.h"
#include "core/hw/hw_nvidia.h"
#include "core/module.h"
#include "core/parse.h"
#include "core/pcie_rate.h"
#include "core/release/pkgs.h"
#include "core/release/release_steps.h"
#include "core/report.h"
#include "core/service/shell_path.h"
#include "core/sys.h"
#include "core/win/user_path.h"
#include "offer/offer.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

namespace fs = std::filesystem;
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

void test_link_rows() {
    // the slot's link: two plain numbers per card, anything else leaves it unknown
    std::vector<in::Gpu> sysfs(1);
    sysfs[0].vendor = "NVIDIA";
    in::apply_link_rows(sysfs, "4, 8\n");
    EXPECT(sysfs[0].pcie_gen == 4 && sysfs[0].pcie_width == 8);
    std::vector<in::Gpu> other(1);
    other[0].vendor = "NVIDIA";
    in::apply_link_rows(other, "GeForce RTX 4090, 24564, 1021\n");
    EXPECT(other[0].pcie_gen == 0 && other[0].pcie_width == 0);
    in::apply_link_rows(other, "[N/A], [N/A]\n");
    EXPECT(other[0].pcie_gen == 0);
    EXPECT(std::abs(tona::pcie_bytes_per_s(4, 8) - 15.754e9) < 0.01e9 &&
           std::abs(tona::pcie_bytes_per_s(5, 16) - 63.0e9) < 0.1e9 &&
           std::abs(tona::pcie_bytes_per_s(2, 16) - 8.0e9) < 0.01e9 && tona::pcie_bytes_per_s(0, 8) == 0.0);
}

void test_detection_rows() {
    const in::Hardware h = rtx_pro_6000();
    EXPECT(h.gpus.size() == 1);
    const in::Gpu& g = h.gpus[0];
    EXPECT(g.vendor == "NVIDIA" && g.pci_vendor == 0x10de && g.pci_device == 0x2BB5 && g.arch == "sm120");
    EXPECT(g.vram_total == (97887LL << 20) && g.vram_used == (441LL << 20) && !g.integrated);
    // Linux: the card of sysfs has no memory yet and gets the row; no second card appears
    std::vector<in::Gpu> sysfs(1);
    sysfs[0].vendor = "NVIDIA", sysfs[0].pci_vendor = 0x10de, sysfs[0].vram_used_unknown = true;
    in::apply_nvidia_rows(sysfs, in::parse::nvidia_rows("GeForce RTX 4090, 24564, 1021, 8.9, 0x268410DE\n"), false);
    EXPECT(sysfs.size() == 1 && sysfs[0].arch == "sm89" && sysfs[0].vram_total == (24564LL << 20));
    EXPECT(!sysfs[0].vram_used_unknown && sysfs[0].vram_used == (1021LL << 20));
    // a row without a card is dropped when sysfs is the source of the cards
    in::apply_nvidia_rows(sysfs, in::parse::nvidia_rows("A, 1, 0\nB, 2, 0\n"), false);
    EXPECT(sysfs.size() == 1);
    EXPECT(std::string(in::parse::kNvidiaQueryFlag) + " " + in::parse::kNvidiaFormatFlag ==
           in::parse::kNvidiaQueryArgs);
    EXPECT(std::string(in::parse::kNvidiaQueryOldFlag) + " " + in::parse::kNvidiaFormatFlag ==
           in::parse::kNvidiaQueryOldArgs);
#ifndef _WIN32
    // detect_nvidia resolves nvidia-smi from PATH and launches it directly via run_process (handles spaces in PATH)
    TempDir tmp("nvidia-smi-path");
    const fs::path bin = tmp.path() / "bin with spaces";
    fs::create_directories(bin);
    const fs::path fake_smi = bin / "nvidia-smi";
    std::ofstream(fake_smi) << "#!/bin/sh\necho 'GeForce RTX 5090, 32607, 512, 12.0, 0x2B8510DE'\n";
    fs::permissions(fake_smi, fs::perms::owner_all);
    const char* old_path = std::getenv("PATH");
    const std::string saved_path = old_path ? old_path : "";
    set_env("PATH", bin.string().c_str());
    in::Hardware probed;
    in::detect_nvidia(probed, true);
    if (old_path)
        set_env("PATH", saved_path.c_str());
    else
        unset_env("PATH");
    EXPECT(probed.gpus.size() == 1 && probed.gpus[0].name == "GeForce RTX 5090" && probed.gpus[0].arch == "sm120");
#endif
}

void test_module() {
    const in::Hardware h = rtx_pro_6000();
    const in::Module* m = in::find_module(h);
    EXPECT(m && m->name() == "cuda");
    if (!m) return;
    const in::Settings s = m->recommend(h);
    // decimal GB, what is free: (97887 - 441) MiB; no limit is written, the engine takes its reserve off at its start
    EXPECT(s.vram_gb > 102 && s.vram_gb < 103 && !s.vram_limit && s.ram_gb > 130 && s.shell);
    for (const in::Note& n : m->check(h, s)) EXPECT(!n.warn);
    // Linux also has a signed CUDA release (linux-x86_64-cuda), with shell profile setup enabled
    in::Hardware linux_box = h;
    linux_box.os = "linux";
    const in::Module* lm = in::find_module(linux_box);
    EXPECT(lm && lm->name() == "cuda");
    EXPECT(lm && lm->recommend(linux_box).shell);
    // macOS or an older NVIDIA card is not this module's
    in::Hardware mac_box = h;
    mac_box.os = "macos";
    EXPECT(!in::cuda_nvidia_module().pick(mac_box));
    in::Hardware old = h;
    old.gpus[0].arch = "sm75";
    EXPECT(!in::cuda_nvidia_module().pick(old));
    EXPECT(in::cuda_nvidia_module().estimate(h, s, "coder-iq1_m").decode.hi > 0);
}

void test_class_of_a_big_machine() {
    const in::HwMatch big = in::match_hw_class(rtx_pro_6000());
    EXPECT(!big.exact && big.cls == "pc-32gb-vram-64gb-ram");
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
    const auto j = nlohmann::json::parse(in::plan_json(plan));
    EXPECT(j["hardware"]["backend"].is_null() && j["models"].is_array() && j["models"].empty());
    EXPECT(in::models_of(in::Settings{}).empty());
    EXPECT(in::parse::win32_os_name("Windows 10 Pro", "26100") == "Windows 11 Pro (build 26100)");
    EXPECT(in::parse::win32_os_name("Windows 10 Pro", "22000") == "Windows 11 Pro (build 22000)");
    EXPECT(in::parse::win32_os_name("Windows 10 Pro", "19045") == "Windows 10 Pro (build 19045)");
    EXPECT(in::parse::win32_os_name("Windows 11 Home", "22631") == "Windows 11 Home (build 22631)");
    EXPECT(in::parse::win32_os_name("Windows Server 2025", "26100") == "Windows Server 2025 (build 26100)");
    EXPECT(in::parse::win32_os_name("", "26100") == "Windows");
    EXPECT(in::parse::win32_os_name("Windows 10 Pro", "") == "Windows 10 Pro");
    // Windows checkout packages use winget hints (not bash pipes) and do not hardcode a single coding agent
    const std::vector<in::Package> pk = in::check_packages(h, {}, false);
    bool has_winget = false, has_single_agent = false;
    for (const in::Package& p : pk) {
        has_winget |= has(p.hint, "winget install") && !has(p.hint, "| bash");
        has_single_agent |= p.id == "claude";
    }
    EXPECT(has_winget && !has_single_agent);
}

in::Hardware radeon_v710() {
    in::Hardware h;
    h.os = "windows", h.distro = "windows", h.distro_name = "Windows 11 Pro (build 26100)";
    h.cpu = "AMD EPYC 9V84 96-Core Processor", h.cpu_vendor = "AuthenticAMD", h.cores = 8, h.threads = 16;
    h.avx2 = true, h.avx512 = true, h.avx512_vnni = true;
    h.ram_total = static_cast<int64_t>(80.0 * kGiB), h.ram_avail = static_cast<int64_t>(70.0 * kGiB);
    h.disk_free = static_cast<int64_t>(200e9);
    in::Gpu g;
    g.vendor = "AMD", g.pci_vendor = 0x1002, g.pci_device = 0x7461;
    g.name = "AMD Radeon PRO V710 MxGPU", g.arch = in::amd_arch_for_device(g.pci_device);
    g.vram_total = static_cast<int64_t>(28.0 * kGiB);
    h.gpus.push_back(g);
    return h;
}

void test_windows_amd_hip() {
    EXPECT(in::amd_arch_for_device(0x7461) == "gfx1101");
    EXPECT(in::amd_arch_for_device(0x7460) == "gfx1101");
    EXPECT(in::amd_arch_for_device(0x747e) == "gfx1101");
    EXPECT(in::amd_arch_for_device(0x7470) == "gfx1101");
    EXPECT(in::amd_arch_for_device(0x7590) == "gfx1200");
    EXPECT(in::amd_arch_for_device(0x7550) == "gfx1201");
    EXPECT(in::amd_arch_for_device(0x7551) == "gfx1201");
    EXPECT(in::amd_arch_for_device(0x1234).empty());

    const in::Hardware h = radeon_v710();
    const in::Module* m = in::find_module(h);
    EXPECT(m && m->name() == "hip-gfx1200");
    if (!m) return;
    const in::Settings s = m->recommend(h);
    EXPECT(s.backend == "hip" && s.shell && s.vram_gb > 28.0 && s.ram_gb > 70.0);
    // Windows skips /dev/kfd checks and packages
    EXPECT(m->packages(h).empty());
    for (const in::Note& n : m->check(h, s)) EXPECT(!n.warn);
    EXPECT(m->estimate(h, s, "ornith-1.5-35b-a3b").decode.hi > 0);

    // macOS never picks HIP even with an AMD GPU struct
    in::Hardware mac = h;
    mac.os = "macos";
    EXPECT(!in::hip_gfx1200_module().pick(mac));
}

void test_release_platform_selection() {
    const in::Hardware gpu_box = rtx_pro_6000();
    const in::Hardware amd_box = radeon_v710();
    in::Settings s;
    EXPECT(in::release_platform(gpu_box, s) == "windows-x86_64-cuda");
    EXPECT(in::release_platform(amd_box, s) == "windows-x86_64-hip");
    s.backend = "hip";
    EXPECT(in::release_platform(gpu_box, s) == "windows-x86_64-hip");
    s.backend = "hip-gfx1200";
    EXPECT(in::release_platform(gpu_box, s) == "windows-x86_64-hip");
    s.backend = "cuda";
    EXPECT(in::release_platform(amd_box, s) == "windows-x86_64-cuda");
    s.backend = "cpu";
    EXPECT(in::release_platform(gpu_box, s) == "windows-x86_64");
    EXPECT(in::release_platform(amd_box, s) == "windows-x86_64");
    s.backend.clear();
    // Dual AMD + NVIDIA on Windows matches find_module() (largest VRAM wins)
    in::Hardware dual = amd_box;
    dual.gpus.push_back(gpu_box.gpus[0]);  // 97 GB NVIDIA > 28 GB AMD
    EXPECT(in::release_platform(dual, s) == "windows-x86_64-cuda");
    dual.gpus[1].vram_total = static_cast<int64_t>(16 * kGiB);  // 28 GB AMD > 16 GB NVIDIA
    EXPECT(in::release_platform(dual, s) == "windows-x86_64-hip");
    in::Hardware no_gpu = gpu_box;
    no_gpu.gpus.clear();
    EXPECT(in::release_platform(no_gpu, s) == "windows-x86_64");
    in::Hardware old_gpu = gpu_box;
    old_gpu.gpus[0].arch = "sm75";
    EXPECT(in::release_platform(old_gpu, s) == "windows-x86_64");
    in::Hardware mac_box = gpu_box;
    mac_box.os = "macos";
    EXPECT(in::release_platform(mac_box, s) == "macos-arm64");
}

void test_linux_release_platform_selection() {
    in::Settings s;
    in::Hardware nv_box = rtx_pro_6000();
    nv_box.os = "linux";
    EXPECT(in::release_platform(nv_box, s) == "linux-x86_64-cuda");

    // Hybrid AMD iGPU + NVIDIA dGPU: unsupported iGPU is ignored, NVIDIA dGPU selects CUDA
    in::Hardware hybrid = nv_box;
    in::Gpu igpu;
    igpu.vendor = "AMD", igpu.arch = "gfx1036", igpu.integrated = true;
    hybrid.gpus.insert(hybrid.gpus.begin(), igpu);
    EXPECT(in::release_platform(hybrid, s) == "linux-x86_64-cuda");

    // AMD RDNA4 discrete GPU selects HIP; dual AMD + NVIDIA matches find_module() (HIP first)
    in::Gpu amd_dgpu;
    amd_dgpu.vendor = "AMD", amd_dgpu.arch = "gfx1200", amd_dgpu.vram_total = static_cast<int64_t>(16 * kGiB);
    in::Hardware amd_box = nv_box;
    amd_box.gpus = {amd_dgpu};
    EXPECT(in::release_platform(amd_box, s) == "linux-x86_64-hip");
    in::Hardware dual = nv_box;
    dual.gpus.push_back(amd_dgpu);
    EXPECT(in::release_platform(dual, s) == "linux-x86_64-hip");

    // Explicit --backend overrides take precedence over auto-detection
    s.backend = "cuda";
    EXPECT(in::release_platform(amd_box, s) == "linux-x86_64-cuda");
    s.backend = "hip";
    EXPECT(in::release_platform(nv_box, s) == "linux-x86_64-hip");
    s.backend = "hip-gfx1200";
    EXPECT(in::release_platform(nv_box, s) == "linux-x86_64-hip");
    s.backend = "cpu";
    EXPECT(in::release_platform(nv_box, s) == "linux-x86_64-hip");

    // Unsupported NVIDIA arch or no GPU falls back to the default Linux platform
    s.backend.clear();
    in::Hardware old_nv = nv_box;
    old_nv.gpus[0].arch = "sm75";
    EXPECT(in::release_platform(old_nv, s) == "linux-x86_64-hip");
    in::Hardware cpu_only = nv_box;
    cpu_only.gpus.clear();
    EXPECT(in::release_platform(cpu_only, s) == "linux-x86_64-hip");
}

void test_platform_helpers() {
#ifdef _WIN32
    EXPECT(in::exe_name("a/tona") == "a/tona.exe" && in::native_path("C:/a/b/c") == "C:\\a\\b\\c");
    EXPECT(in::shell_arg("C:\\a b\\c") == "\"C:\\a b\\c\"" && in::quote("a b") == "'a b'");
#else
    EXPECT(in::exe_name("a/tona") == "a/tona" && in::native_path("/a/b") == "/a/b" && in::shell_arg("a b") == "'a b'");
#endif
}

// Checkout mode on Windows, simulated on every system: no g++ and no jq, the steps, the lookup of Git Bash
in::Hardware simulated(const char* os) {
    in::Hardware h = rtx_pro_6000();
    h.os = os;
    return h;
}

void test_checkout_packages() {
    std::vector<std::string> ids;
    for (const in::Package& p : in::check_packages(simulated("windows"), {}, false)) ids.push_back(p.id);
    auto have = [&](const char* id) { return std::ranges::find(ids, id) != ids.end(); };
    EXPECT(have("cl") && have("cmake") && have("ninja") && have("git") && have("bash") && have("just"));
    EXPECT(!have("g++") && !have("jq") && !have("python3"));
    for (const in::Package& p : in::check_packages(simulated("linux"), {}, false))
        EXPECT(p.id != "cl" && p.id != "bash");
    for (const in::Package& p : in::check_packages(simulated("windows"), {}, true)) EXPECT(!p.required);
}

void test_checkout_steps() {
    for (const char* os : {"linux", "windows"}) {
        const in::Hardware h = simulated(os);
        in::Target t;
        t.repo = "/nonexistent";
        const in::Module* m = in::find_module(h);
        const in::Settings s = m ? m->recommend(h) : in::Settings{};
        std::string all;
        for (const in::Step& st : in::plan_steps(h, s, t)) all += st.cmd + "\n";
        EXPECT(!has(all, "jq") && has(all, "json.load"));
        EXPECT(has(all, "just alive") && has(all, "just log"));  // the poll ends when the server is gone
        EXPECT(has(all, std::string(os) == "windows" ? "python -I" : "python3 -I"));
        EXPECT(std::string(os) != "windows" || !has(all, "python3"));
    }
}

// The settings file is read by bash: no backslash in any path (C:\\tona\\work would become C:tonawork). The repository
// and the home folder are folders whose names hold backslashes, as a Windows path does on Windows; a stub catalog gives
// the model and drafter files, so no line is empty.
#ifndef _WIN32  // a folder name with a backslash exists only elsewhere; on Windows the paths are the real ones
void test_conf_paths_have_no_backslash() {
    const fs::path tmp = fs::temp_directory_path() / ("tona-win-conf-" + std::to_string(::getpid()));
    const fs::path repo = tmp / "C:\\tona";
    fs::create_directories(repo / "tools");
    const in::Settings s = in::apply_selection({}, in::default_selection("pc-16gb-vram-64gb-ram"));
    // stands in for tools/get_model.py --list: a catalog with the model and its drafter
    const std::string drafter = in::drafter_entry_id(s.drafter, s.model);
    std::ofstream(repo / "tools/get_model.py")
        << "import json\nprint(json.dumps([{'id': '" << s.model << "', 'first_file': 'm.gguf'}, {'id': '" << drafter
        << "', 'first_file': 'd.gguf'}]))\n";
    const std::string old_home = std::getenv("HOME") ? std::getenv("HOME") : "";
    setenv("HOME", (tmp / "C:\\Users\\me").string().c_str(), 1);
    const std::string text = in::render(s, repo.string());
    setenv("HOME", old_home.c_str(), 1);
    fs::remove_all(tmp);
    for (const char* key : {"TONA_MODEL='", "TONA_DRAFTER='--dflash ", "TONA_PROFILE='", "TONA_API_KEY_FILE='"}) {
        const size_t at = text.find(key);
        EXPECT(at != std::string::npos);
        const std::string line = at == std::string::npos ? "" : text.substr(at, text.find('\n', at) - at);
        EXPECT(line.size() > std::string(key).size() + 5);  // a path follows
        EXPECT(!line.contains('\\'));
        EXPECT(has(line, "C:/tona/work/") || has(line, "C:/Users/me/"));
    }
}

#endif

void test_bash_lookup() {
    auto env = [](const char* n) { return std::string(std::string(n) == "ProgramFiles" ? "C:\\Program Files" : ""); };
    auto only = [](const std::string& want) { return [want](const std::string& p) { return p == want; }; };
    const auto near_git = in::find_git_bash(R"(C:\Git\cmd\git.exe)", env, only("C:/Git/bin/bash.exe"));
    EXPECT(near_git && *near_git == "C:/Git/bin/bash.exe");
    const auto in_pf = in::find_git_bash("", env, only("C:/Program Files/Git/bin/bash.exe"));
    EXPECT(in_pf && *in_pf == "C:/Program Files/Git/bin/bash.exe");
    EXPECT(!in::find_git_bash(R"(C:\Git\cmd\git.exe)", env, [](const std::string&) { return false; }));
    EXPECT(in::windows_step_script("C:\\tona", "just build") == "cd 'C:/tona' || exit 1\njust build\n");
    EXPECT(in::bash_command_line("C:\\Git\\bin\\bash.exe", "C:\\tona\\s.sh") ==
           "\"C:\\Git\\bin\\bash.exe\" \"C:\\tona\\s.sh\"");
    EXPECT(in::format_cmd_run_cmdline(in::bash_command_line("C:\\Git\\bin\\bash.exe", "C:\\tona\\s.sh")) ==
           "cmd.exe /D /S /C \"\"C:\\Git\\bin\\bash.exe\" \"C:\\tona\\s.sh\"\"");
    EXPECT(in::with_separator("C:\\tona/work/x.bin", '\\') == "C:\\tona\\work\\x.bin");
    EXPECT(in::with_separator("C:\\tona/work", '/') == "C:/tona/work");
    // Shared CommandLineToArgvW quoting helper
    EXPECT(in::quote_win_arg("") == "\"\"");
    EXPECT(in::quote_win_arg("plain") == "plain");
    EXPECT(in::quote_win_arg(R"(a "b" c\)") == R"("a \"b\" c\\")");
    EXPECT(in::join_win_cmdline({R"(C:\Program Files\tona.exe)", "--flag", "a b"}) ==
           R"("C:\Program Files\tona.exe" --flag "a b")");
}

void test_windows_path_steps_and_advice() {
    in::Target t;
    t.release = true;
    t.windows = true;
#ifdef _WIN32
    t.root = "C:/Users/me/AppData/Local/tona";
    const std::string other_path = R"(C:\Windows\System32;C:\Windows)";
    const char path_sep = ';';
#else
    t.root = "/Users/me/AppData/Local/tona";
    const std::string other_path = "/Windows/System32:/Windows";
    const char path_sep = ':';
#endif
    t.models_dir = t.root + "/models";
    t.cache_dir = t.root + "/prompt-cache";
    t.bin_dir = t.root + "/current/bin";

    for (const in::Hardware& h : {rtx_pro_6000(), radeon_v710()}) {
        const in::Module* m = in::find_module(h);
        EXPECT(m != nullptr);
        if (!m) continue;
        in::Settings s = m->recommend(h);
        EXPECT(s.shell);
        // Release plan on Windows never adds the POSIX symlink links_step
        for (const in::Step& st : in::plan_release_steps(h, s, t, {}))
            EXPECT(!st.title.starts_with("Command tona in "));

        in::PathEnv env;
        env.path = other_path;
        s.modify_path = true;
        const std::vector<in::Step> with_path = in::finish_steps(s, t, env);
        const bool has_user_path = std::ranges::any_of(
            with_path, [](const in::Step& st) { return st.title.contains("user PATH") && !st.done; });
        EXPECT(has_user_path);

        // Omitted when modify_path is off or bin_dir is already on PATH
        s.modify_path = false;
        const std::vector<in::Step> without_path = in::finish_steps(s, t, env);
        EXPECT(!std::ranges::any_of(without_path, [](const in::Step& st) { return st.title.contains("user PATH"); }));
        s.modify_path = true;
        env.path = other_path + path_sep + t.bin_dir;
        const std::vector<in::Step> already_on_path = in::finish_steps(s, t, env);
        EXPECT(
            !std::ranges::any_of(already_on_path, [](const in::Step& st) { return st.title.contains("user PATH"); }));

        // PATH advice activates on Windows for both modify_path states
        EXPECT(!in::user_path_advice(t.bin_dir, other_path, true).empty());
        EXPECT(!in::user_path_advice(t.bin_dir, other_path, false).empty());
    }
}

void test_vram_recommendation_writes_no_limit() {
    for (const double gib : {16.0, 24.0}) {
        in::Hardware amd = radeon_v710();
        amd.gpus[0].vram_total = static_cast<int64_t>(gib * kGiB);
        amd.gpus[0].vram_used = 0;  // Windows AMD / headless Linux GPUs report 0 used
        const in::Settings sa = in::hip_gfx1200_module().recommend(amd);
        EXPECT(!sa.vram_limit);  // no limit written: nothing for `tona doctor` to find above the card
        EXPECT(!in::render(sa, "root").contains("TONA_VRAM_GB"));

        in::Hardware nv = rtx_pro_6000();
        nv.gpus[0].vram_total = static_cast<int64_t>(gib * kGiB);
        nv.gpus[0].vram_used = 0;
        const in::Settings sn = in::cuda_nvidia_module().recommend(nv);
        EXPECT(!sn.vram_limit);
    }
}

}  // namespace

int main() {
    return tona::test::guard("windows", [&] {
        return run("windows", [&] {
            test_detection_rows();
            test_link_rows();
            test_module();
            test_windows_amd_hip();
            test_vram_recommendation_writes_no_limit();
            test_windows_path_steps_and_advice();
            test_class_of_a_big_machine();
            test_text();
            test_release_platform_selection();
            test_linux_release_platform_selection();
            test_platform_helpers();
            test_checkout_packages();
            test_checkout_steps();
#ifndef _WIN32
            test_conf_paths_have_no_backslash();
#endif
            test_bash_lookup();
        });
    });
}
