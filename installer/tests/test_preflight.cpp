// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for hardware support notices and end-user preflight checks. Usage: test_preflight
#include <algorithm>
#include <cctype>
#include <string>

#include "core/cli_plan.h"
#include "core/flow.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/preflight.h"
#include "core/release/release_steps.h"
#include "core/space.h"
#include "core/ui/model_list.h"
#include "offer/offer.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

bool has_tier_jargon(const std::string& s) {
    std::string low = s;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return low.contains("tier");
}

in::Hardware linux_amd_pc(double ram_gib, double vram_gib) {
    in::Hardware h;
    h.os = "linux", h.distro = "fedora", h.cpu = "AMD Ryzen 9 9950X", h.cpu_vendor = "AuthenticAMD", h.cpu_family = 26;
    h.cores = 16, h.ram_total = static_cast<int64_t>(ram_gib * 1073741824.0);
    h.kfd_access = true, h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.vendor = "AMD", g.arch = "gfx1200", g.vram_total = static_cast<int64_t>(vram_gib * 1073741824.0);
    h.gpus = {g};
    return h;
}

in::Hardware mac_hw(double ram_gib) {
    in::Hardware h;
    h.os = "macos", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple", h.cores = 10;
    h.ram_total = static_cast<int64_t>(ram_gib * 1073741824.0), h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.vendor = "Apple", g.name = "Apple M1 Max", g.arch = "apple-m1-max", g.vram_total = h.ram_total / 100 * 78;
    h.gpus = {g};
    return h;
}

in::Hardware win_nvidia_pc(double ram_gib, double vram_gib) {
    in::Hardware h;
    h.os = "windows", h.cpu = "AMD Ryzen 9 9950X", h.cores = 16;
    h.ram_total = static_cast<int64_t>(ram_gib * 1073741824.0), h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.vendor = "NVIDIA", g.name = "NVIDIA GeForce RTX 4080", g.arch = "sm89";
    g.vram_total = static_cast<int64_t>(vram_gib * 1073741824.0);
    h.gpus = {g};
    return h;
}

const in::PreflightItem* find_item(const std::vector<in::PreflightItem>& items, const std::string& label) {
    for (const in::PreflightItem& it : items)
        if (it.label == label) return &it;
    return nullptr;
}

void test_support_levels() {
    // 1. supported: AMD RX 9060 XT on Linux (exact class)
    const in::Hardware amd = linux_amd_pc(62.2, 16);
    const in::SupportNotice s_sup = in::hardware_support(amd, in::find_module(amd), in::match_hw_class(amd));
    EXPECT(s_sup.level == in::SupportLevel::Supported && s_sup.label == "supported");
    EXPECT(!has_tier_jargon(s_sup.label) && !has_tier_jargon(s_sup.detail));

    // 2. supported: macOS Apple silicon (16 GB+), NVIDIA RTX 8-24 GB (continuous fit, no rigid buckets)
    const in::Hardware mac = mac_hw(48);
    const in::SupportNotice s_mac = in::hardware_support(mac, in::find_module(mac), in::match_hw_class(mac));
    EXPECT(s_mac.level == in::SupportLevel::Supported && s_mac.label == "supported");
    EXPECT(!has_tier_jargon(s_mac.label) && !has_tier_jargon(s_mac.detail));

    const in::Hardware win = win_nvidia_pc(62.2, 24);  // RTX 4090 24 GB
    const in::SupportNotice s_win = in::hardware_support(win, in::find_module(win), in::match_hw_class(win));
    EXPECT(s_win.level == in::SupportLevel::Supported && s_win.label == "supported");
    EXPECT(!has_tier_jargon(s_win.label) && !has_tier_jargon(s_win.detail));

    const in::Hardware rtx4070 = win_nvidia_pc(32, 12);  // RTX 4070 12 GB
    const in::SupportNotice s_4070 =
        in::hardware_support(rtx4070, in::find_module(rtx4070), in::match_hw_class(rtx4070));
    EXPECT(s_4070.level == in::SupportLevel::Supported && s_4070.label == "supported");

    const in::Module* cpu_mod = in::find_module_named("cpu");
    EXPECT(cpu_mod != nullptr);
    const in::SupportNotice s_cpu = in::hardware_support(amd, cpu_mod, in::match_hw_class(amd));
    EXPECT(s_cpu.level == in::SupportLevel::Experimental && s_cpu.label == "experimental");

    // 3. untested: matching backend below 8 GB VRAM / 16 GB RAM
    const in::Hardware amd_tiny = linux_amd_pc(8, 4);
    const in::SupportNotice s_unt =
        in::hardware_support(amd_tiny, in::find_module(amd_tiny), in::match_hw_class(amd_tiny));
    EXPECT(s_unt.level == in::SupportLevel::Untested && s_unt.label == "untested");
    EXPECT(!has_tier_jargon(s_unt.label) && !has_tier_jargon(s_unt.detail));

    const in::Hardware mac_tiny = mac_hw(8);
    const in::SupportNotice s_mac_unt =
        in::hardware_support(mac_tiny, in::find_module(mac_tiny), in::match_hw_class(mac_tiny));
    EXPECT(s_mac_unt.level == in::SupportLevel::Untested && s_mac_unt.label == "untested");

    // 4. not supported: no matching backend
    in::Hardware nv_linux = win_nvidia_pc(62.2, 16);
    nv_linux.os = "linux";
    const in::SupportNotice s_nosup = in::hardware_support(nv_linux, nullptr, in::match_hw_class(nv_linux));
    EXPECT(s_nosup.level == in::SupportLevel::NotSupported && s_nosup.label == "not supported");
    EXPECT(!has_tier_jargon(s_nosup.label) && !has_tier_jargon(s_nosup.detail));
}

void test_windows_hip_support() {
    in::Hardware win_amd = linux_amd_pc(32.0, 16);
    win_amd.os = "windows", win_amd.kfd_access = false;
    const in::SupportNotice s_win =
        in::hardware_support(win_amd, in::find_module(win_amd), in::match_hw_class(win_amd));
    EXPECT(s_win.level == in::SupportLevel::Supported);
    EXPECT(s_win.label == "supported");
    EXPECT(s_win.detail.contains("Windows"));
    EXPECT(!has_tier_jargon(s_win.detail));

    in::Hardware win_amd_1201 = win_amd;
    win_amd_1201.gpus[0].arch = "gfx1201";
    const in::SupportNotice s_1201 =
        in::hardware_support(win_amd_1201, in::find_module(win_amd_1201), in::match_hw_class(win_amd_1201));
    EXPECT(s_1201.level == in::SupportLevel::Supported);
    EXPECT(s_1201.label == "supported");

    in::Hardware win_amd_tiny = linux_amd_pc(8.0, 4);
    win_amd_tiny.os = "windows", win_amd_tiny.kfd_access = false;
    const in::SupportNotice s_tiny =
        in::hardware_support(win_amd_tiny, in::find_module(win_amd_tiny), in::match_hw_class(win_amd_tiny));
    EXPECT(s_tiny.level == in::SupportLevel::Untested);
    EXPECT(s_tiny.detail.contains("less than 8 GB graphics memory"));
}

// One sentence for every disk message, and a need that follows the selection instead of a constant
void test_disk_need() {
    EXPECT(in::disk_need(28'600'000'000ULL) == 33'600'000'000ULL);  // download + 5.0 GB buffer
    EXPECT(in::disk_need_text(28'600'000'000ULL, 25'000'000'000ULL) ==
           "need 33.6 GB (download 28.6 GB + buffer 5.0 GB), free 25.0 GB");
    in::Hardware h = linux_amd_pc(62.2, 16);
    h.disk_free = static_cast<int64_t>(30e9);
    EXPECT(in::enough_disk(h, 0));                            // nothing to download needs nothing
    EXPECT(in::enough_disk(h, static_cast<uint64_t>(25e9)));  // 25 + 5 = 30: just fits
    EXPECT(!in::enough_disk(h, static_cast<uint64_t>(25.1e9)));
    h.disk_free = static_cast<int64_t>(500e9);
    EXPECT(in::enough_disk(h, static_cast<uint64_t>(100e9)));  // a big drive is not "low" for a small selection
    // the checklist row carries the sentence and names the same need
    h.disk_free = static_cast<int64_t>(12e9);
    in::PreflightInput pin{&h,   in::find_module(h),  in::match_hw_class(h),
                           8662, in::PortState::Free, static_cast<uint64_t>(28.6e9)};
    const auto items = in::preflight_checks(pin);
    const in::PreflightItem* row = find_item(items, "Free disk");
    EXPECT(row && !row->ok && row->detail == "need 33.6 GB (download 28.6 GB + buffer 5.0 GB), free 12.0 GB");
    // the fit of a model counts its drafter, as the download does
    const tona::offer::ModelCard* card = tona::offer::model_card("inkling-2-mini-iq3_s");
    EXPECT(card && in::model_bytes(card->id) > in::entry_bytes(card->id));
}

void test_preflight_checklist() {
    // Healthy Linux AMD machine: all 5 checks pass
    const in::Hardware amd = linux_amd_pc(62.2, 16);
    in::PreflightInput ok_in{&amd, in::find_module(amd), in::match_hw_class(amd), 8662, in::PortState::Free};
    const auto ok_items = in::preflight_checks(ok_in);
    EXPECT(ok_items.size() == 5);
    for (const in::PreflightItem& it : ok_items) EXPECT(it.ok);

    // Missing /dev/kfd + busy port + low RAM + low disk
    in::Hardware bad = linux_amd_pc(8, 16);
    bad.kfd_access = false, bad.disk_free = static_cast<int64_t>(10e9);
    in::PreflightInput bad_in{&bad, in::find_module(bad), in::match_hw_class(bad), 8662, in::PortState::Busy};
    bad_in.download_bytes = static_cast<uint64_t>(20e9);  // the need is the download and the buffer, 25.0 GB
    const auto bad_items = in::preflight_checks(bad_in);
    EXPECT(!find_item(bad_items, "Memory")->ok);
    EXPECT(!find_item(bad_items, "Free disk")->ok);
    EXPECT(!find_item(bad_items, "GPU access")->ok);
    EXPECT(!find_item(bad_items, "Local port")->ok);

    // Windows and macOS bring their own runtime: no row says "ready" for a check nobody makes
    const in::Hardware win = win_nvidia_pc(62.2, 16);
    in::PreflightInput win_in{&win, in::find_module(win), in::match_hw_class(win), 8662, in::PortState::Ours};
    const auto win_items = in::preflight_checks(win_in);
    EXPECT(!find_item(win_items, "Runtime") && !find_item(win_items, "GPU access"));
    EXPECT(find_item(win_items, "Local port")->ok);

    const in::Hardware mac = mac_hw(64);
    in::PreflightInput mac_in{&mac, in::find_module(mac), in::match_hw_class(mac), 8662, in::PortState::Free};
    const auto mac_items = in::preflight_checks(mac_in);
    EXPECT(!find_item(mac_items, "Runtime") && !find_item(mac_items, "GPU access"));

    // Unsupported GPU shows not supported and ok == false
    in::PreflightInput nosup_in{&amd, nullptr, in::match_hw_class(amd), 8662, in::PortState::Free};
    const auto nosup_items = in::preflight_checks(nosup_in);
    EXPECT(!find_item(nosup_items, "GPU & driver")->ok);
    EXPECT(find_item(nosup_items, "GPU & driver")->detail.contains("not supported"));
}

void test_plan_carries_support() {
    const in::Hardware amd = linux_amd_pc(62.2, 16);
    const in::Module* m = in::find_module(amd);
    const in::PlanDoc p =
        in::make_plan(amd, m, in::default_selection("pc-16gb-vram-64gb-ram"), m->recommend(amd), true, "/nonexistent");
    EXPECT(in::plan_text(p).contains("Support: supported"));
    EXPECT(in::plan_json(p).contains(R"("support": "supported")"));
}

bool has_blocking(const std::vector<in::Note>& notes) {
    for (const in::Note& n : notes)
        if (n.warn) return true;
    return false;
}

void test_8gb_gpu_and_win_amd() {
    // 8 GB NVIDIA GPU with 6.5 GB free VRAM passes check(); 4 GB free still blocks
    in::Hardware nv8 = win_nvidia_pc(32, 8);
    nv8.avx2 = true, nv8.gpus[0].vram_used = static_cast<int64_t>(1.2 * (1LL << 30));
    const in::Module& cuda = in::cuda_nvidia_module();
    in::Settings s_nv = cuda.recommend(nv8);
    s_nv.vram_gb = 6.5, s_nv.seqs = 1;
    EXPECT(!has_blocking(cuda.check(nv8, s_nv)));
    s_nv.vram_gb = 3.0;
    EXPECT(has_blocking(cuda.check(nv8, s_nv)));

    // 8 GB AMD GPU with 6.5 GB free VRAM passes check()
    in::Hardware amd8 = linux_amd_pc(32, 8);
    amd8.avx2 = true, amd8.gpus[0].vram_used = static_cast<int64_t>(1.2 * (1LL << 30));
    const in::Module& hip = in::hip_gfx1200_module();
    in::Settings s_amd = hip.recommend(amd8);
    s_amd.vram_gb = 6.5, s_amd.seqs = 1;
    EXPECT(!has_blocking(hip.check(amd8, s_amd)));

    // Windows AMD GPU does not require Linux /dev/kfd or group render
    in::Hardware win_amd = amd8;
    win_amd.os = "windows", win_amd.kfd_access = false;
    EXPECT(!has_blocking(hip.check(win_amd, s_amd)));
    EXPECT(hip.packages(win_amd).empty());
}

void test_multi_drafter_steps() {
    // Hardware-aware default_drafter disables DSpark on <=12 GB CUDA (PCIe offload regression), keeps it on 16 GB+
    in::Settings cuda12, cuda16, hip16;
    cuda12.backend = "cuda", cuda12.vram_gb = 11.2;
    cuda16.backend = "cuda", cuda16.vram_gb = 15.0;
    hip16.backend = "hip-gfx1200", hip16.vram_gb = 14.5;
    EXPECT(in::default_drafter("inkling-2-mini-iq3_s", cuda12) == "none");
    EXPECT(in::default_drafter("inkling-2-mini-iq3_s", cuda16) == "dflash");
    EXPECT(in::default_drafter("inkling-2-mini-iq3_s", hip16) == "dflash");

    // Multi-model release plan downloads drafters for both primary and secondary selected models
    const in::Target t = in::release_target("multi-root");
    in::Settings dual;
    dual.backend = "hip-gfx1200", dual.vram_gb = 14.5;
    dual.model = "coder-iq1_m", dual.drafter = "mtp";
    dual.models = {"coder-iq1_m", "nemotron-bolt-74b-a9b-24gb"};
    bool has_mtp = false, has_lili = false;
    for (const in::Step& st : in::plan_release_steps({}, dual, t, {})) {
        has_mtp = has_mtp || st.title.contains("mtp-q8_0");
        has_lili = has_lili || st.title.contains("lilicorr-bolt-74b-a9b-24gb");
    }
    EXPECT(has_mtp && has_lili);

    // Secondary Inkling gets its DSpark drafter even when primary Ornith uses built-in MTP (drafter == "none")
    in::Settings orn_ink;
    orn_ink.backend = "hip-gfx1200", orn_ink.vram_gb = 14.5;
    orn_ink.model = "ornith-1.5-35b-a3b", orn_ink.drafter = "none";
    orn_ink.models = {"ornith-1.5-35b-a3b", "inkling-2-mini-iq3_s"};
    bool has_dspark = false;
    for (const in::Step& st : in::plan_release_steps({}, orn_ink, t, {}))
        has_dspark = has_dspark || st.title.contains("dspark-inkling-2-mini-q8_0");
    EXPECT(has_dspark);
}

void test_audit_3a_cases() {
    // C4: Hybrid AMD Ryzen iGPU + NVIDIA RTX 4070 Linux without /dev/kfd passes preflight cleanly
    in::Hardware hybrid = win_nvidia_pc(32, 12);
    hybrid.os = "linux", hybrid.avx2 = true, hybrid.kfd_access = false;
    in::Gpu igpu;
    igpu.vendor = "AMD", igpu.name = "AMD Radeon Graphics", igpu.arch = "gfx1036", igpu.integrated = true;
    igpu.vram_total = static_cast<int64_t>(2.0 * 1073741824.0);
    hybrid.gpus.insert(hybrid.gpus.begin(), igpu);
    const in::Module* mod = in::find_module(hybrid);
    EXPECT(mod && mod->name() == "cuda");
    if (!mod) return;
    in::PreflightInput hyb_in{&hybrid, mod, in::match_hw_class(hybrid), 8662, in::PortState::Free};
    const auto hyb_items = in::preflight_checks(hyb_in);
    EXPECT(!find_item(hyb_items, "Runtime"));
    EXPECT(!find_item(hyb_items, "GPU access"));

    // C1: recommend() sets s.backend="cuda", so 8 GB & 12 GB NVIDIA Inkling pick drafter="none" while 16 GB picks
    // dflash
    in::Selection ink_sel;
    ink_sel.models = {"inkling-2-mini-iq3_s"};
    EXPECT(in::apply_selection(mod->recommend(hybrid), ink_sel).drafter == "none");
    in::Hardware nv8 = win_nvidia_pc(32, 8);
    nv8.avx2 = true;
    EXPECT(in::apply_selection(in::cuda_nvidia_module().recommend(nv8), ink_sel).drafter == "none");
    in::Hardware nv16 = win_nvidia_pc(32, 16);
    nv16.avx2 = true;
    EXPECT(in::apply_selection(in::cuda_nvidia_module().recommend(nv16), ink_sel).drafter == "dflash");
    const in::Hardware amd16 = linux_amd_pc(32, 16);
    EXPECT(in::apply_selection(in::hip_gfx1200_module().recommend(amd16), ink_sel).drafter == "dflash");

    // C3: exact model_memory_of IDs + dense ministral-3-14b gets no expert warning on 16 GB RAM
    EXPECT(in::model_memory_of("inkling-2-mini-iq3_s").vram_base_gb < 4.0);
    EXPECT(in::model_memory_of("ministral-3-14b").experts_gb == 0.0);
    in::Settings s_min = in::cuda_nvidia_module().recommend(nv16);
    s_min.model = "ministral-3-14b", s_min.ram_gb = 14.0;
    for (const in::Note& n : in::cuda_nvidia_module().check(nv16, s_min)) EXPECT(!n.text.contains("experts"));

    // H3: 64 GB unified Mac allows SSD-streamed Coder (58.4 GB) as Fit::Tight
    EXPECT(in::list::fit_for(58.4, 64.0, 49.9, true, false) == in::list::Fit::Tight);
}

}  // namespace

// The memory and access rules the Machine page and the preflight share
void test_ram_and_gpu_access_rules() {
    in::Hardware low = linux_amd_pc(8.0, 8);
    EXPECT(!in::enough_ram(low));
    in::Hardware ok = linux_amd_pc(32.0, 16);
    EXPECT(in::enough_ram(ok));
    ok.kfd_access = false;
    EXPECT(in::gpu_access_fix(ok, in::find_module(ok)).contains("usermod -aG render"));
    EXPECT(in::gpu_access_fix(ok, in::find_module(ok)).contains("log out and in again"));
    ok.kfd_access = true;
    EXPECT(in::gpu_access_fix(ok, in::find_module(ok)).empty());
    in::Hardware win = win_nvidia_pc(62.2, 16);
    EXPECT(in::gpu_access_fix(win, in::find_module(win)).empty());  // nothing to ask on Windows
    const in::Hardware none = linux_amd_pc(32.0, 16);
    in::Hardware nocard = none;
    nocard.gpus.clear();
    EXPECT(in::hardware_support(nocard, nullptr, in::match_hw_class(nocard)).detail == "No graphics card found.");
    EXPECT(!in::hardware_support(none, nullptr, in::match_hw_class(none)).detail.contains("backend"));
}

// A busy card is named; a card too small for the model keeps the plain limit sentence; no card has no numbers to name
void test_vram_limit_note() {
    in::Gpu g;
    g.vram_total = static_cast<int64_t>(16e9), g.vram_used = static_cast<int64_t>(12e9);
    const std::string busy_text = in::vram_limit_note(&g, 3.0, 8.0);
    EXPECT(busy_text.starts_with(in::kBusyCardPrefix));
    EXPECT(busy_text.contains("(12.0 GB of 15 GB used)"));
    in::Gpu tiny;
    tiny.vram_total = static_cast<int64_t>(6e9), tiny.vram_used = static_cast<int64_t>(1e9);
    EXPECT(in::vram_limit_note(&tiny, 4.0, 8.0).starts_with("VRAM limit 4.0 GB too small"));
    EXPECT(in::vram_limit_note(nullptr, 4.0, 8.0).starts_with("VRAM limit"));
    // the dry-run says it too: the plan of a busy card carries the sentence as an error
    in::Hardware busy = linux_amd_pc(32.0, 16);
    busy.gpus[0].vram_used = static_cast<int64_t>(13e9);
    const in::Module* mod = in::find_module(busy);
    in::Settings st;
    st.vram_gb = 2.0;
    const in::PlanDoc plan = in::make_plan(busy, mod, {}, st, false, "models");
    bool named = false;
    for (const in::Note& n : plan.notes) named |= n.warn && n.text.starts_with(in::kBusyCardPrefix);
    EXPECT(mod && named);
    // an idle desktop (a few hundred MB) is not "another program"
    in::Gpu idle;
    idle.vram_total = static_cast<int64_t>(16e9), idle.vram_used = static_cast<int64_t>(2e8);
    EXPECT(in::vram_limit_note(&idle, 3.0, 8.0).starts_with("VRAM limit"));
}

int main() {
    return run("preflight", [] {
        test_support_levels();
        test_windows_hip_support();
        test_disk_need();
        test_disk_need();
        test_preflight_checklist();
        test_plan_carries_support();
        test_8gb_gpu_and_win_amd();
        test_multi_drafter_steps();
        test_audit_3a_cases();
        test_ram_and_gpu_access_rules();
        test_vram_limit_note();
        return 0;
    });
}
