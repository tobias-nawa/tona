// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for neutral per-requirement recommendations, locale detection, coding chip toggling,
// multi-GPU VRAM-based selection, and gfx1101 speed estimates.
#include <algorithm>
#include <string>
#include <vector>

#include "core/flow.h"
#include "core/module.h"
#include "core/setup/recommend.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

struct CardSpec {
    std::string id = {};
    std::string name = {};
    uint64_t size_gb = 12;
    std::vector<std::string> tasks = {};
    std::vector<tona::offer::LanguageVerdict> langs = {};
    std::vector<tona::offer::Remark> strengths = {};
    std::vector<tona::offer::Remark> weaknesses = {};
    double decode_tps = 80.0;
};

tona::offer::ModelCard make_card(CardSpec spec) {
    tona::offer::ModelCard c;
    c.id = std::move(spec.id), c.name = std::move(spec.name), c.size_bytes = spec.size_gb * 1'000'000'000ULL;
    c.listed = true, c.tasks = std::move(spec.tasks), c.languages = std::move(spec.langs);
    c.strengths = std::move(spec.strengths), c.weaknesses = std::move(spec.weaknesses);
    c.rates.push_back({16384, spec.decode_tps, 2000.0, tona::offer::Basis::Measured, "", ""});
    return c;
}

bool has_rec(const std::vector<in::SetupRec>& recs, const std::string& id, bool preselected) {
    return std::any_of(recs.begin(), recs.end(),
                       [&](const in::SetupRec& r) { return r.model_id == id && r.preselected == preselected; });
}

void test_locale_detection() {
    EXPECT(in::default_spoken_languages("en_US.UTF-8") == std::vector<std::string>{"en"});
    EXPECT(in::default_spoken_languages("C.UTF-8") == std::vector<std::string>{"en"});
    EXPECT(in::default_spoken_languages("") == std::vector<std::string>{"en"});
    EXPECT(in::default_spoken_languages("de_DE.UTF-8") == (std::vector<std::string>{"en", "de"}));
    EXPECT(in::default_spoken_languages("fr_FR.UTF-8") == (std::vector<std::string>{"en", "fr"}));
    EXPECT(in::default_spoken_languages("es-MX") == (std::vector<std::string>{"en", "es"}));
    EXPECT(in::default_spoken_languages("it_IT.UTF-8") == (std::vector<std::string>{"en", "it"}));
    // OS locale auto-promotion for "+ More" global languages (e.g. pl_PL.UTF-8 -> Polski)
    EXPECT(in::default_spoken_languages("pl_PL.UTF-8") == (std::vector<std::string>{"en", "pl"}));
    EXPECT(in::default_spoken_languages("ja_JP.UTF-8") == (std::vector<std::string>{"en", "ja"}));
    EXPECT(in::default_spoken_languages("tr_TR.UTF-8") == (std::vector<std::string>{"en", "tr"}));
    EXPECT(in::knowledge_languages().size() == 14);
    EXPECT(in::knowledge_languages()[4].id == std::string("it") &&
           in::knowledge_languages()[4].label == std::string("Italiano"));
    EXPECT(in::knowledge_languages()[8].id == std::string("tr") &&
           in::knowledge_languages()[8].label == std::string("Türkçe"));

    // Visible spoken indices: 5 primary by default, 6 when pl is auto-promoted, 14 when "+ More" expanded
    in::Selection sel;
    sel.knowledge_languages = {"en"};
    EXPECT(in::visible_spoken_indices(sel, false).size() == 5);
    EXPECT(in::visible_spoken_indices(sel, true).size() == 14);
    sel.knowledge_languages = in::default_spoken_languages("pl_PL.UTF-8");
    const auto promoted = in::visible_spoken_indices(sel, false);
    EXPECT(promoted.size() == 6);
    EXPECT(in::knowledge_languages()[promoted.back()].id == std::string("pl"));
    EXPECT(in::knowledge_languages()[promoted.back()].label == std::string("Polski"));
}

void test_coding_chips() {
    const in::HwBudget pc64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    in::Selection sel;
    sel.tasks = {"knowledge"};
    sel.knowledge_languages = {"en"};
    const size_t none_idx = in::coding_chips().size() - 1;
    EXPECT(in::coding_chip_on(sel, none_idx));

    in::toggle_coding_chip(sel, 0, pc64);  // Python on -> clears None
    EXPECT(in::coding_chip_on(sel, 0) && !in::coding_chip_on(sel, none_idx));
    EXPECT(in::contains(sel.languages, "python") && in::contains(sel.tasks, "coding"));

    in::toggle_coding_chip(sel, 1, pc64);  // JS / TS on -> adds both javascript and typescript
    EXPECT(in::contains(sel.languages, "javascript") && in::contains(sel.languages, "typescript"));

    in::toggle_coding_chip(sel, none_idx, pc64);  // None -> clears all coding languages
    EXPECT(sel.languages.empty() && !in::contains(sel.tasks, "coding") && in::coding_chip_on(sel, none_idx));

    in::toggle_coding_chip(sel, 2, pc64);  // Rust on, then off -> restores None
    EXPECT(in::coding_chip_on(sel, 2) && !in::coding_chip_on(sel, none_idx));
    in::toggle_coding_chip(sel, 2, pc64);
    EXPECT(sel.languages.empty() && in::coding_chip_on(sel, none_idx));
}

void test_real_catalog_mapping() {
    const in::HwBudget pc64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    const in::HwBudget pc16{12.0, 16.0, false, true};

    // None -> knowledge-only (1 pre-selected model)
    in::Selection know_only;
    know_only.tasks = {"knowledge"};
    know_only.knowledge_languages = {"en"};
    const auto r_know = in::recommend_for_setup(know_only, pc64);
    EXPECT(r_know.size() == 1 && has_rec(r_know, "ornith-1.5-35b-a3b", true));

    // Compact 16 GB PC -> knowledge-only picks compact fitting model (never OOM)
    const auto r_know_small = in::recommend_for_setup(know_only, pc16);
    EXPECT(!r_know_small.empty() && has_rec(r_know_small, "ministral-3-14b", true));

    // DE + EN + FR + ES + IT on 64 GB PC: Ornith covers all cleanly (wins EN, ES, IT), narrow-margin Qwen4 optional [ ]
    know_only.knowledge_languages = {"en", "de", "fr", "es", "it"};
    const auto r_eu = in::recommend_for_setup(know_only, pc64);
    EXPECT(has_rec(r_eu, "ornith-1.5-35b-a3b", true));
    EXPECT(has_rec(r_eu, "qwen4-35b-a3b", false));

    // Global "+ More" language (Polski / Japanese): avoids narrow DE/EN-only regional models, picks broad multilingual
    know_only.knowledge_languages = {"en", "pl"};
    const auto r_pl = in::recommend_for_setup(know_only, pc64);
    EXPECT(r_pl.size() == 1 && has_rec(r_pl, "ornith-1.5-35b-a3b", true));
    const auto r_pl_small = in::recommend_for_setup(know_only, pc16);
    EXPECT(r_pl_small.size() == 1 && has_rec(r_pl_small, "ministral-3-14b", true));

    // Rust + Go -> single coder covers both cleanly
    in::Selection rust_go;
    rust_go.tasks = {"coding", "knowledge"};
    rust_go.knowledge_languages = {"en"};
    rust_go.languages = {"rust", "go"};
    const auto r_rg = in::recommend_for_setup(rust_go, pc64);
    EXPECT(has_rec(r_rg, "inkling-2-mini-iq3_s", true) && has_rec(r_rg, "ornith-1.5-35b-a3b", true));

    // Python + C# on 64 GB PC: Inkling Mini covers both within 1 task on C#, Coder shown optional [ ] for C# 10/10
    in::Selection py_cs = rust_go;
    py_cs.languages = {"python", "csharp"};
    const auto r_pycs = in::recommend_for_setup(py_cs, pc64);
    EXPECT(has_rec(r_pycs, "inkling-2-mini-iq3_s", true) && has_rec(r_pycs, "coder-iq1_m", false));

    // C# only on 64 GB PC: Coder wins outright (10/10 vs 9/10); on 16 GB PC Coder is too large -> Inkling Mini
    in::Selection cs_only = rust_go;
    cs_only.languages = {"csharp"};
    EXPECT(has_rec(in::recommend_for_setup(cs_only, pc64), "coder-iq1_m", true));
    EXPECT(has_rec(in::recommend_for_setup(cs_only, pc16), "inkling-2-mini-iq3_s", true));
}

void test_diverging_coding_winners() {
    using tona::offer::Basis;
    using tona::offer::Level;
    const in::HwBudget pc64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    const std::vector<tona::offer::ModelCard> cards = {
        make_card({.id = "alpha-coder",
                   .name = "Alpha",
                   .tasks = {"coding"},
                   .langs = {{"python", Level::Strong, Basis::Measured, "18 of 18 exercises", ""},
                             {"rust", Level::Weak, Basis::Measured, "1 of 10 exercises", ""}},
                   .strengths = {{"Python specialist", Basis::Measured, "", "Python"}}}),
        make_card({.id = "beta-coder",
                   .name = "Beta",
                   .tasks = {"coding"},
                   .langs = {{"python", Level::Weak, Basis::Measured, "2 of 18 exercises", ""},
                             {"rust", Level::Strong, Basis::Measured, "10 of 10 exercises", ""}},
                   .strengths = {{"Rust specialist", Basis::Measured, "", "Rust"}}}),
        make_card({.id = "gamma-all",
                   .name = "Gamma",
                   .tasks = {"coding"},
                   .langs = {{"python", Level::Strong, Basis::Measured, "18 of 18 exercises", ""},
                             {"rust", Level::Strong, Basis::Measured, "10 of 10 exercises", ""}},
                   .strengths = {{"All languages", Basis::Measured, "", "Python, Rust"}}}),
    };
    in::Selection sel;
    sel.tasks = {"coding"};
    sel.languages = {"python", "rust"};

    // When only diverging specialists exist, both are pre-selected with per-language reasons
    const std::vector<tona::offer::ModelCard> diverging = {cards[0], cards[1]};
    const auto r_div = in::recommend_for_setup(sel, pc64, diverging);
    EXPECT(r_div.size() == 2);
    EXPECT(has_rec(r_div, "alpha-coder", true) && has_rec(r_div, "beta-coder", true));
    const auto reason_of = [](const std::vector<in::SetupRec>& recs, const std::string& id) {
        for (const auto& r : recs)
            if (r.model_id == id) return r.reason;
        return std::string{};
    };
    EXPECT(reason_of(r_div, "alpha-coder").contains("Python") && reason_of(r_div, "beta-coder").contains("Rust"));

    // When one model covers both chosen languages cleanly, only 1 coder is pre-selected
    const auto r_single = in::recommend_for_setup(sel, pc64, cards);
    EXPECT(r_single.size() == 1 && has_rec(r_single, "gamma-all", true));
    EXPECT(r_single[0].reason.contains("Python") && r_single[0].reason.contains("Rust"));
}

void test_diverging_knowledge_winners() {
    using tona::offer::Basis;
    const in::HwBudget pc64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    const std::vector<tona::offer::ModelCard> cards = {
        make_card({.id = "en-expert",
                   .name = "EnExpert",
                   .tasks = {"knowledge"},
                   .strengths = {{"Strong English assistant (94.0% EN)", Basis::Measured, "", "EN"}},
                   .weaknesses = {{"Weak in FR", Basis::Measured, "", "FR"}}}),
        make_card({.id = "fr-expert",
                   .name = "FrExpert",
                   .tasks = {"knowledge"},
                   .strengths = {{"Strong French assistant (93.0% FR)", Basis::Measured, "", "FR"}},
                   .weaknesses = {{"Weak in EN", Basis::Measured, "", "EN"}}}),
    };
    in::Selection sel;
    sel.tasks = {"knowledge"};
    sel.knowledge_languages = {"en", "fr"};
    const auto r = in::recommend_for_setup(sel, pc64, cards);
    EXPECT(r.size() == 2);
    EXPECT(has_rec(r, "en-expert", true) && has_rec(r, "fr-expert", true));
    EXPECT(r[0].reason.contains("EN") && r[1].reason.contains("FR"));
}

void test_multi_gpu_and_gfx1101() {
    // Multi-GPU: pick supported GPU with largest VRAM regardless of vendor order
    in::Hardware h;
    h.os = "linux", h.cpu_vendor = "AuthenticAMD", h.avx2 = true, h.cores = 16;
    h.ram_total = static_cast<int64_t>(64e9), h.ram_gbs = 72, h.kfd_access = true;
    in::Gpu amd8;
    amd8.vendor = "AMD", amd8.arch = "gfx1200", amd8.pci_device = 0x7590, amd8.vram_total = static_cast<int64_t>(8e9);
    in::Gpu nv24;
    nv24.vendor = "NVIDIA", nv24.arch = "sm89", nv24.vram_total = static_cast<int64_t>(24e9);
    h.gpus = {amd8, nv24};
    const in::Module* picked = in::find_module(h);
    EXPECT(picked != nullptr && picked->name() == "cuda");

    // Larger AMD GPU beats smaller NVIDIA GPU
    amd8.vram_total = static_cast<int64_t>(16e9);
    nv24.vram_total = static_cast<int64_t>(12e9);
    h.gpus = {nv24, amd8};
    picked = in::find_module(h);
    EXPECT(picked != nullptr && picked->name() == "hip-gfx1200");

    // gfx1101 (RX 7800 XT / RX 7700 XT) gets non-zero decode speed estimates
    for (const uint32_t pci : {0x747eu, 0x7470u}) {
        in::Hardware r3 = h;
        in::Gpu g;
        g.vendor = "AMD", g.arch = "gfx1101", g.pci_device = pci, g.vram_total = static_cast<int64_t>(16e9);
        r3.gpus = {g};
        const in::Module* hip = in::find_module(r3);
        EXPECT(hip != nullptr && hip->name() == "hip-gfx1200");
        const in::Estimate e = hip->estimate(r3, hip->recommend(r3), "ornith-1.5-35b-a3b");
        EXPECT(e.decode.hi > 0 && e.unknown.empty());
    }
}

}  // namespace

int main() {
    return run("setup_recommend", [] {
        test_locale_detection();
        test_coding_chips();
        test_real_catalog_mapping();
        test_diverging_coding_winners();
        test_diverging_knowledge_winners();
        test_multi_gpu_and_gfx1101();
        return 0;
    });
}
