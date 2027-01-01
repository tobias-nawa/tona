// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for the depth-dependent prefill curve and decode byte model across small and large hardware classes.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "core/cli_plan.h"
#include "core/flow.h"
#include "core/module.h"
#include "core/speed.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

namespace in = tona::install;
using namespace tona::test;

namespace {

double mid(const in::Range& r) { return 0.5 * (r.lo + r.hi); }

double rel_err(double got, double want) { return std::abs(got - want) / want; }

in::Anchor make_anchor(double gpu_gbs, double units, double decode, double prefill, uint32_t ctx) {
    in::Anchor a;
    a.machine = {gpu_gbs, units, 12.0, 44.0, 72.0, 2.65, 1.0, 1.0};
    a.decode = decode;
    a.prefill = prefill;
    a.context_tokens = ctx;
    a.label = "test-anchor";
    return a;
}

void test_curve_fit_multi_anchor() {
    // 2-anchor exact fit (RTX 4090 Ornith: 11200 @ 4K, 10148 @ 16K)
    in::Anchor a = make_anchor(1008.0, 128.0, 390.8, 11200.0, 4096);
    a.prefill_anchors = {{16384, 10148.0}, {4096, 11200.0}};  // unsorted order
    const in::Traffic t = {1.17, 0.64, 20.5, 34e3};
    const in::PrefillCurve c = in::fit_prefill_curve(a, t);
    EXPECT(c.multi_anchor && c.min_ctx == 4096 && c.max_ctx == 16384);
    EXPECT(c.base_s > 0 && c.depth_s > 0);
    EXPECT(rel_err(in::prefill_tps_at_depth(a, a.machine, t, 4096), 11200.0) < 1e-9);
    EXPECT(rel_err(in::prefill_tps_at_depth(a, a.machine, t, 16384), 10148.0) < 1e-9);

    // Duplicate depths average cleanly before regression
    in::Anchor dup = a;
    dup.prefill_anchors.push_back({4096, 11200.0});
    EXPECT(rel_err(in::prefill_tps_at_depth(dup, dup.machine, t, 4096), 11200.0) < 1e-9);

    // 3-anchor HIP fit (offer.json RX 9060 XT Ornith 4K / 16K / 64K) stays within 8% at every point
    in::Anchor hip = make_anchor(315.0, 32.0, 114.3, 2178.0, 4096);
    hip.prefill_anchors = {{4096, 2178.0}, {16384, 1790.0}, {65536, 1219.0}};
    EXPECT(rel_err(in::prefill_tps_at_depth(hip, hip.machine, t, 4096), 2178.0) < 0.08);
    EXPECT(rel_err(in::prefill_tps_at_depth(hip, hip.machine, t, 16384), 1790.0) < 0.08);
    EXPECT(rel_err(in::prefill_tps_at_depth(hip, hip.machine, t, 65536), 1219.0) < 0.08);

    // Flat or inverted empirical rates fall back to positive KV physics slope (never speeds up with depth)
    in::Anchor flat = make_anchor(315.0, 32.0, 100.0, 2000.0, 4096);
    flat.prefill_anchors = {{4096, 2000.0}, {16384, 2100.0}};
    const in::PrefillCurve cf = in::fit_prefill_curve(flat, t);
    EXPECT(cf.depth_s > 0);
    EXPECT(in::prefill_tps_at_depth(flat, flat.machine, t, 65536) <
           in::prefill_tps_at_depth(flat, flat.machine, t, 4096));

    // Extreme superlinear points still keep base_s >= 0.25 * min_y so tiny depths stay bounded
    in::Anchor steep = make_anchor(315.0, 32.0, 100.0, 5000.0, 4096);
    steep.prefill_anchors = {{4096, 5000.0}, {16384, 200.0}};
    const in::PrefillCurve cs = in::fit_prefill_curve(steep, t);
    EXPECT(cs.base_s >= 0.25 / 5000.0 - 1e-12 && cs.depth_s > 0);
    EXPECT(std::isfinite(in::prefill_tps_at_depth(steep, steep.machine, t, 0)));
}

void test_curve_fit_single_and_edge() {
    const in::Traffic t = {4.97, 0.30, 17.05, 42e3};
    in::Anchor single = make_anchor(335.9, 32.0, 32.1, 214.3, 4096);
    const in::PrefillCurve c = in::fit_prefill_curve(single, t);
    EXPECT(!c.multi_anchor && c.min_ctx == 4096 && c.max_ctx == 4096 && c.depth_s > 0);
    EXPECT(rel_err(in::prefill_tps_at_depth(single, single.machine, t, 4096), 214.3) < 1e-9);

    // Strict monotonicity across depths from 0 to 256K, plus negative-depth clamping
    double prev = in::prefill_tps_at_depth(single, single.machine, t, -100.0);
    EXPECT(rel_err(prev, in::prefill_tps_at_depth(single, single.machine, t, 0.0)) < 1e-12);
    for (double depth : {512.0, 4096.0, 16384.0, 32768.0, 65536.0, 262144.0}) {
        const double cur = in::prefill_tps_at_depth(single, single.machine, t, depth);
        EXPECT(std::isfinite(cur) && cur > 0 && cur < prev);
        prev = cur;
    }

    // Zero KV traffic gives flat depth curve on single anchor
    const in::Traffic no_kv = {3.52, 0.98, 25.2, 0.0};
    const in::PrefillCurve c0 = in::fit_prefill_curve(single, no_kv);
    EXPECT(c0.depth_s == 0.0);
    EXPECT(rel_err(in::prefill_tps_at_depth(single, single.machine, no_kv, 65536), 214.3) < 1e-9);

    // Single anchor with huge KV slope triggers base_s >= 0.25 * y0 clamp while preserving anchor rate
    const in::Traffic huge_kv = {1.0, 0.0, 0.0, 50e6};
    const in::PrefillCurve ch = in::fit_prefill_curve(single, huge_kv);
    EXPECT(ch.base_s >= 0.25 / 214.3 - 1e-12);
    EXPECT(rel_err(in::prefill_tps_at_depth(single, single.machine, huge_kv, 4096), 214.3) < 1e-9);

    // Missing / zero prefill anchor returns 0 cleanly
    in::Anchor empty = make_anchor(315.0, 32.0, 50.0, 0.0, 4096);
    EXPECT(in::prefill_seconds_per_token(empty, empty.machine, t, 4096) == 0.0);
    EXPECT(in::prefill_tps_at_depth(empty, empty.machine, t, 4096) == 0.0);
}

void test_machine_scaling_and_load_bands() {
    const in::Traffic t = {1.17, 0.64, 20.5, 34e3};
    in::Anchor a = make_anchor(1008.0, 128.0, 390.8, 11200.0, 4096);
    a.prefill_anchors = {{4096, 11200.0}, {16384, 10148.0}};

    // Half units + half bandwidth halves prefill rate at every depth
    in::Machine half = a.machine;
    half.units = 64.0;
    half.gpu_gbs = 504.0;
    EXPECT(rel_err(in::prefill_tps_at_depth(a, half, t, 4096), 5600.0) < 1e-9);
    EXPECT(rel_err(in::prefill_tps_at_depth(a, half, t, 16384), 5074.0) < 1e-9);

    // Unknown units / bandwidth degrade gracefully without NaN
    in::Machine partial = a.machine;
    partial.units = 0;
    partial.gpu_gbs = 0;
    EXPECT(std::isfinite(in::prefill_tps_at_depth(a, partial, t, 16384)));
    EXPECT(in::prefill_tps_at_depth(a, partial, t, 16384) > 0);

    // Multi-anchor removes kPrefillExtra inside the measured span, widens beyond 4x max_ctx
    in::Estimate multi_near, multi_far, single_near;
    in::project(a, a.machine, t, true, multi_near);
    in::project_load(a, a.machine, t, {1, 16384}, multi_near);
    in::project(a, a.machine, t, true, multi_far);
    in::project_load(a, a.machine, t, {1, 131072}, multi_far);

    in::Anchor single = a;
    single.prefill_anchors.clear();
    in::project(single, single.machine, t, true, single_near);
    in::project_load(single, single.machine, t, {1, 16384}, single_near);

    const auto rel_half_width = [](const in::Range& r) { return (r.hi - r.lo) / (r.hi + r.lo); };
    EXPECT(rel_half_width(multi_near.prefill_at_load) < rel_half_width(single_near.prefill_at_load));
    EXPECT(rel_half_width(multi_far.prefill_at_load) > rel_half_width(multi_near.prefill_at_load));
    EXPECT(mid(multi_far.prefill_at_load) < mid(multi_near.prefill_at_load));
}

in::Hardware make_hip_pc(uint32_t pci_device, const char* arch, double vram_gb, double ram_gb) {
    in::Hardware h;
    h.os = "linux", h.distro = "fedora", h.cpu = "AMD Ryzen 9 9950X", h.cpu_vendor = "AuthenticAMD", h.cpu_family = 26;
    h.avx2 = true, h.avx512 = true, h.avx512_vnni = true;
    h.ram_total = static_cast<int64_t>(ram_gb * 1e9), h.ram_gbs = 72, h.kfd_access = true;
    h.disk_free = static_cast<int64_t>(500e9);
    h.disk_speed = {true, 0, 0, 2653, "", 0};
    in::Gpu g;
    g.pci_vendor = 0x1002, g.pci_device = pci_device, g.vendor = "AMD", g.arch = arch;
    g.vram_total = static_cast<int64_t>(vram_gb * 1e9), g.vram_used = static_cast<int64_t>(1.2e9);
    h.gpus = {g};
    return h;
}

in::Hardware make_cuda_pc(double vram_gb, double ram_gb) {
    in::Hardware h;
    h.os = "linux", h.distro = "ubuntu", h.cpu = "Intel Core i9", h.cpu_vendor = "GenuineIntel", h.cpu_family = 6;
    h.avx2 = true, h.ram_total = static_cast<int64_t>(ram_gb * 1e9), h.ram_gbs = 72;
    h.disk_free = static_cast<int64_t>(500e9);
    h.disk_speed = {true, 0, 0, 2653, "", 0};
    in::Gpu g;
    g.pci_vendor = 0x10de, g.vendor = "NVIDIA", g.arch = "sm89";
    g.vram_total = static_cast<int64_t>(vram_gb * 1e9), g.vram_used = static_cast<int64_t>(1.0e9);
    h.gpus = {g};
    return h;
}

in::Hardware make_mac(const char* chip, const char* arch, double ram_gib) {
    in::Hardware h;
    h.os = "macos", h.distro_name = "macOS 27.0.1", h.cpu = chip, h.cpu_vendor = "Apple";
    h.ram_total = static_cast<int64_t>(ram_gib * (1LL << 30)), h.disk_free = static_cast<int64_t>(500e9);
    h.disk_speed = {true, 0, 0, 7550, "", 6700};
    in::Gpu g;
    g.vendor = "Apple", g.name = chip, g.arch = arch;
    g.vram_total = h.ram_total / 100 * 78;
    h.gpus = {g};
    return h;
}

void check_depth_monotonic(const in::Module& m, const in::Hardware& h, const std::string& model) {
    in::Settings s = m.recommend(h);
    s.model = model;
    s.ctx_auto = false;
    s.seqs = 1;
    double prev = 0;
    for (uint32_t ctx : {4096u, 16384u, 65536u}) {
        s.ctx = ctx;
        const in::Estimate e = m.estimate(h, s, model);
        EXPECT(e.prefill_at_load.hi > 0 && e.prefill_at_load.lo > 0);
        const double cur = mid(e.prefill_at_load);
        // a model that runs one conversation at once (core/memory/kv_rows.h) has the same rate for every agent count
        if (prev > 0) EXPECT(m.limits_for(model).max_agents == 1 ? cur <= prev : cur < prev);
        prev = cur;
    }
}

void test_hip_and_json_small_to_large() {
    const in::Hardware tiny = make_hip_pc(0x7590, "gfx1200", 8.5, 16.5);    // 8 GB VRAM, 16 GB RAM
    const in::Hardware ref = make_hip_pc(0x7590, "gfx1200", 17.1, 66.0);    // RX 9060 XT 16 GB, 64 GB RAM
    const in::Hardware large = make_hip_pc(0x7550, "gfx1201", 17.1, 66.0);  // RX 9070 XT 16 GB, 64 GB RAM
    const in::Module* m = in::find_module(ref);
    EXPECT(m && m->name() == "hip-gfx1200");
    if (!m) return;

    check_depth_monotonic(*m, tiny, "inkling-2-mini-iq3_s");
    check_depth_monotonic(*m, ref, "ornith-1.5-35b-a3b");
    check_depth_monotonic(*m, ref, "nemotron-bolt-74b-a9b-24gb");
    check_depth_monotonic(*m, large, "ornith-1.5-35b-a3b");

    // RX 9070 XT (64 CUs, 640 GB/s) must be faster at 64K prefill than RX 9060 XT (32 CUs, 315 GB/s)
    in::Settings s_ref = m->recommend(ref), s_large = m->recommend(large);
    s_ref.ctx_auto = s_large.ctx_auto = false;
    s_ref.ctx = s_large.ctx = 65536;
    const double p_ref = mid(m->estimate(ref, s_ref, "ornith-1.5-35b-a3b").prefill_at_load);
    const double p_large = mid(m->estimate(large, s_large, "ornith-1.5-35b-a3b").prefill_at_load);
    EXPECT(p_large > 1.8 * p_ref);

    // plan_json exports settings.prefill and reflects the chosen context depth
    s_ref.model = "ornith-1.5-35b-a3b";
    const in::Selection sel = in::default_selection(in::budget_of(ref));
    const in::PlanDoc doc = in::make_plan(ref, m, sel, s_ref, false, "/nonexistent");
    const auto j = nlohmann::json::parse(in::plan_json(doc));
    bool found_prefill = false;
    for (const auto& item : j["models"]) {
        if (item["id"] == "ornith-1.5-35b-a3b") {
            const auto& sp = item["speed"]["settings"]["prefill"];
            EXPECT(sp["low"].get<double>() > 0 && sp["high"].get<double>() > sp["low"].get<double>());
            EXPECT(sp["high"].get<double>() < item["speed"]["prefill"]["high"].get<double>());
            found_prefill = true;
        }
    }
    EXPECT(found_prefill);
}

void test_cuda_small_to_large() {
    const in::Hardware gpu8 = make_cuda_pc(8.5, 16.5);
    const in::Hardware gpu12 = make_cuda_pc(12.5, 32.0);
    const in::Hardware gpu16 = make_cuda_pc(16.5, 32.0);
    const in::Hardware gpu24 = make_cuda_pc(25.0, 66.0);
    const in::Module* m = in::find_module(gpu24);
    EXPECT(m && m->name() == "cuda");
    if (!m) return;

    check_depth_monotonic(*m, gpu8, "inkling-2-mini-iq3_s");
    check_depth_monotonic(*m, gpu16, "ornith-1.5-35b-a3b");
    check_depth_monotonic(*m, gpu24, "nemotron-bolt-74b-a9b-24gb");
    check_depth_monotonic(*m, gpu24, "ministral-3-14b");

    // RTX 4090 anchor reproduces measured 4K (11200) and 16K (10148) Ornith prefill closely
    in::Settings s4 = m->recommend(gpu24), s16 = s4;
    s4.ctx_auto = s16.ctx_auto = false;
    s4.ctx = 4096, s16.ctx = 16384;
    EXPECT(rel_err(mid(m->estimate(gpu24, s4, "ornith-1.5-35b-a3b").prefill_at_load), 11200.0) < 0.01);
    EXPECT(rel_err(mid(m->estimate(gpu24, s16, "ornith-1.5-35b-a3b").prefill_at_load), 10148.0) < 0.01);

    // Monotonic scaling across 8 GB < 12 GB < 16 GB < 24 GB CUDA hardware classes
    double prev = 0;
    for (const in::Hardware* h : {&gpu8, &gpu12, &gpu16, &gpu24}) {
        in::Settings s = m->recommend(*h);
        s.ctx_auto = false, s.ctx = 16384;
        const double cur = mid(m->estimate(*h, s, "inkling-2-mini-iq3_s").prefill_at_load);
        EXPECT(cur > prev);
        prev = cur;
    }
}

void test_metal_and_decode_byte_model() {
    const in::Hardware m1 = make_mac("Apple M1", "apple-m1", 16);
    const in::Hardware m1_max = make_mac("Apple M1 Max", "apple-m1-max", 32);
    const in::Hardware m1_ultra = make_mac("Apple M1 Ultra", "apple-m1-ultra", 64);
    const in::Module* m = in::find_module(m1_max);
    EXPECT(m && m->name() == "metal");
    if (!m) return;

    check_depth_monotonic(*m, m1, "inkling-2-mini-iq3_s");
    check_depth_monotonic(*m, m1_max, "ornith-1.5-35b-a3b");
    check_depth_monotonic(*m, m1_max, "nemotron-bolt-74b-a9b-24gb");
    check_depth_monotonic(*m, m1_ultra, "nemotron-bolt-74b-a9b-24gb");

    // M1 Max reproduces measured 4K and 16K prefill anchors for Bolt and Ornith
    in::Settings s4 = m->recommend(m1_max), s16 = s4;
    s4.ctx = 4096, s16.ctx = 16384;
    EXPECT(rel_err(mid(m->estimate(m1_max, s4, "nemotron-bolt-74b-a9b-24gb").prefill_at_load), 214.3) < 0.01);
    EXPECT(rel_err(mid(m->estimate(m1_max, s16, "nemotron-bolt-74b-a9b-24gb").prefill_at_load), 202.4) < 0.01);
    EXPECT(rel_err(mid(m->estimate(m1_max, s16, "ornith-1.5-35b-a3b").prefill_at_load), 501.8) < 0.01);

    // M1 < M1 Max < M1 Ultra scaling at 16K prefill
    in::Settings sm1 = m->recommend(m1), su = m->recommend(m1_ultra);
    sm1.ctx = su.ctx = 16384;
    const double p_m1 = mid(m->estimate(m1, sm1, "inkling-2-mini-iq3_s").prefill_at_load);
    const double p_max = mid(m->estimate(m1_max, s16, "inkling-2-mini-iq3_s").prefill_at_load);
    const double p_ultra = mid(m->estimate(m1_ultra, su, "inkling-2-mini-iq3_s").prefill_at_load);
    EXPECT(p_m1 < p_max && p_max < p_ultra);

    // Issue #177 decode byte model verification against measured Mac Bolt 3-anchor FP16 data:
    // 20.9 @ 3.4K -> 18.09 @ 16K -> 12.91 @ 64K (2026-11-27-mac-bolt-anchors.md & 2026-12-02-mac-metal-fp16-kv.md)
    // and 2026-12-07 M1 Max 512p -> 16K sweep (24.11 -> 21.40 tok/s).
    const in::Machine m1_max_m = {409.6 * 0.82, 32.0, 17.05, 0.0, 0.0, 6.7, 1.0, 1.0};
    const in::Traffic bolt_t = {4.97, 0.30, 17.05, 42e3};
    const double s_3k = in::seconds_per_pass(m1_max_m, bolt_t, {1, 3400});
    const double pred_16k = 20.9 * s_3k / in::seconds_per_pass(m1_max_m, bolt_t, {1, 16384});
    const double pred_64k = 20.9 * s_3k / in::seconds_per_pass(m1_max_m, bolt_t, {1, 65536});
    EXPECT(rel_err(pred_16k, 18.09) < 0.10);
    EXPECT(rel_err(pred_64k, 12.91) < 0.10);

    const double s_512 = in::seconds_per_pass(m1_max_m, bolt_t, {1, 512});
    const double pred_sweep_16k = 24.11 * s_512 / in::seconds_per_pass(m1_max_m, bolt_t, {1, 16384});
    EXPECT(rel_err(pred_sweep_16k, 21.40) < 0.02);
}

void test_tpp_scaling_and_coder_issue4() {
    // Plain decode (no drafter: tpp <= 1) keeps tpp == 1.0 and pass_tokens == agents
    for (int n : {1, 2, 4, 8}) {
        EXPECT(in::expected_tokens_per_pass(1.0, n) == 1.0);
        EXPECT(in::pass_tokens_for_load(1.0, n) == static_cast<double>(n));
    }
    // Speculative decode decays monotonically with agents under BMAX=8 and floors at 1.0 by n=8
    double prev_tpp = in::expected_tokens_per_pass(3.35, 1);
    EXPECT(rel_err(prev_tpp, 3.35) < 1e-9);
    for (int n : {2, 3, 4, 6, 8}) {
        const double cur = in::expected_tokens_per_pass(3.35, n);
        EXPECT(cur <= prev_tpp && cur >= 1.0);
        prev_tpp = cur;
    }
    EXPECT(in::expected_tokens_per_pass(3.35, 8) == 1.0);
    EXPECT(in::pass_tokens_for_load(3.35, 4) <= 8.0 + 1e-9);

    // Issue #4 measured Coder 1/2/4-agent decode (16K / 64K / 128K on RX 9060 XT 16 GB + 64 GB RAM):
    // 1a 75.3/71.7/64.0 (tpp 3.35/3.18/2.71), 2a 46.3/45.4/41.9, 4a 26.6/25.6/24.2 (tpp 1.90/1.83/1.76)
    struct Case {
        uint32_t ctx;
        double m1, m2, m4, tpp1, tpp4;
    };
    const in::Traffic coder_t = {3.52, 0.98, 25.2, 0.0};
    constexpr Case cases[] = {
        {16384, 75.3, 46.3, 26.6, 3.35, 1.90},
        {65536, 71.7, 45.4, 25.6, 3.18, 1.83},
        {131072, 64.0, 41.9, 24.2, 2.71, 1.76},
    };
    for (const Case& c : cases) {
        EXPECT(rel_err(in::expected_tokens_per_pass(c.tpp1, 4), c.tpp4) < 0.07);
        in::Anchor a = make_anchor(315.0, 32.0, c.m1, 2400.0, c.ctx);
        a.machine.fast_gb = 14.8 - 6.3;  // 1-agent VRAM headroom on RX 9060 XT 16 GB
        a.tokens_per_pass = c.tpp1;
        in::Machine m2 = a.machine, m4 = a.machine;
        m2.fast_gb -= 0.422;
        m4.fast_gb -= 3 * 0.422;
        const double p1 = in::decode_per_agent_tps(a, a.machine, coder_t, {1, static_cast<double>(c.ctx)});
        const double p2 = in::decode_per_agent_tps(a, m2, coder_t, {2, static_cast<double>(c.ctx)});
        const double p4 = in::decode_per_agent_tps(a, m4, coder_t, {4, static_cast<double>(c.ctx)});
        EXPECT(rel_err(p1, c.m1) < 1e-9);
        EXPECT(rel_err(p2, c.m2) < 0.07);
        EXPECT(rel_err(p4, c.m4) < 0.08);
        EXPECT(p4 < p2 && p2 < p1 && 4 * p4 > p1);
    }
}

void test_multi_agent_anchors_and_bands() {
    const in::Traffic t = {3.52, 0.98, 25.2, 0.0};
    in::Anchor a = make_anchor(315.0, 32.0, 75.3, 2400.0, 16384);
    a.machine.fast_gb = 8.5;
    a.tokens_per_pass = 3.35;
    // Unsorted multi-agent anchors including duplicate agent count averaged cleanly
    a.agent_anchors = {{4, 16384, 26.6, 0.0}, {2, 16384, 46.3, 0.0}, {2, 16384, 46.3, 0.0}, {1, 16384, 75.3, 0.0}};

    const double r1 = in::decode_per_agent_tps(a, a.machine, t, {1, 16384});
    const double r2 = in::decode_per_agent_tps(a, a.machine, t, {2, 16384});
    const double r3 = in::decode_per_agent_tps(a, a.machine, t, {3, 16384});
    const double r4 = in::decode_per_agent_tps(a, a.machine, t, {4, 16384});
    const double r6 = in::decode_per_agent_tps(a, a.machine, t, {6, 16384});
    EXPECT(rel_err(r1, 75.3) < 1e-9 && rel_err(r2, 46.3) < 1e-9 && rel_err(r4, 26.6) < 1e-9);
    EXPECT(r1 > r2 && r2 > r3 && r3 > r4 && r4 > r6 && r6 > 0);

    // Scales cleanly onto a slower GPU
    in::Machine slow = a.machine;
    slow.gpu_gbs = 160.0;
    EXPECT(in::decode_per_agent_tps(a, slow, t, {4, 16384}) < r4);

    // tokens_per_pass-only anchor point (decode_tps == 0) adjusts scaling cleanly
    in::Anchor tpp_only = make_anchor(315.0, 32.0, 75.3, 2400.0, 16384);
    tpp_only.tokens_per_pass = 3.35;
    tpp_only.agent_anchors = {{4, 0, 0.0, 1.90}};
    const double rt4 = in::decode_per_agent_tps(tpp_only, tpp_only.machine, t, {4, 16384});
    EXPECT(rt4 > 0 && rt4 < 75.3);

    // Invalid / zero-decode anchor degrades safely
    in::Anchor bad = make_anchor(315.0, 32.0, 0.0, 0.0, 16384);
    EXPECT(in::decode_per_agent_tps(bad, bad.machine, t, {2, 16384}) == 0.0);

    // Measured multi-agent anchor tightens width_load compared to unmeasured agents, widens beyond max anchor
    in::Anchor unmeasured = a;
    unmeasured.agent_anchors.clear();
    in::Estimate em4, eu4, em6;
    in::project(a, a.machine, t, true, em4);
    in::project_load(a, a.machine, t, {4, 16384}, em4);
    in::project(unmeasured, unmeasured.machine, t, true, eu4);
    in::project_load(unmeasured, unmeasured.machine, t, {4, 16384}, eu4);
    in::project(a, a.machine, t, true, em6);
    in::project_load(a, a.machine, t, {6, 16384}, em6);
    EXPECT(em4.width_load < eu4.width_load && em6.width_load > em4.width_load);
}

void check_agent_monotonic(const in::Module& m, const in::Hardware& h, const std::string& model, uint32_t ctx) {
    in::Settings s = m.recommend(h);
    s.model = model, s.ctx_auto = false, s.ctx = ctx;
    double prev = 0;
    for (int agents : {1, 2, 4}) {
        s.seqs = agents;
        const in::Estimate e = m.estimate(h, s, model);
        EXPECT(e.per_agent.hi > 0 && e.per_agent.lo > 0);
        const double cur = mid(e.per_agent);
        // beyond the conversations a model runs at once (core/memory/kv_rows.h) the rate stays the same
        if (prev > 0) EXPECT(agents > m.limits_for(model).max_agents ? cur <= prev : cur < prev);
        prev = cur;
    }
}

void test_multi_agent_backends_small_and_large() {
    const in::Hardware hip8 = make_hip_pc(0x7590, "gfx1200", 8.5, 16.5);
    const in::Hardware hip16 = make_hip_pc(0x7590, "gfx1200", 17.1, 66.0);
    if (const in::Module* m = in::find_module(hip16)) {
        check_agent_monotonic(*m, hip8, "inkling-2-mini-iq3_s", 8192);
        check_agent_monotonic(*m, hip16, "coder-iq1_m", 16384);
        check_agent_monotonic(*m, hip16, "ornith-1.5-35b-a3b", 16384);
        check_agent_monotonic(*m, hip16, "ministral-3-14b", 16384);
    }
    const in::Hardware cu8 = make_cuda_pc(8.5, 16.5), cu24 = make_cuda_pc(25.0, 66.0);
    if (const in::Module* m = in::find_module(cu24)) {
        check_agent_monotonic(*m, cu8, "inkling-2-mini-iq3_s", 8192);
        check_agent_monotonic(*m, cu24, "nemotron-bolt-74b-a9b-24gb", 16384);
    }
    const in::Hardware m1 = make_mac("Apple M1", "apple-m1", 16);
    const in::Hardware m1_ultra = make_mac("Apple M1 Ultra", "apple-m1-ultra", 64);
    if (const in::Module* m = in::find_module(m1)) {
        check_agent_monotonic(*m, m1, "inkling-2-mini-iq3_s", 8192);
        check_agent_monotonic(*m, m1_ultra, "nemotron-bolt-74b-a9b-24gb", 16384);
    }
}

}  // namespace

int main() {
    return tona::test::guard("speed", [&] {
        return run("speed", [&] {
            test_curve_fit_multi_anchor();
            test_curve_fit_single_and_edge();
            test_machine_scaling_and_load_bands();
            test_hip_and_json_small_to_large();
            test_cuda_small_to_large();
            test_metal_and_decode_byte_model();
            test_tpp_scaling_and_coder_issue4();
            test_multi_agent_anchors_and_bands();
            test_multi_agent_backends_small_and_large();
        });
    });
}
