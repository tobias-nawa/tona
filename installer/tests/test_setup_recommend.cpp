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
    double size_gb = 12.0;
    std::vector<std::string> tasks = {};
    std::vector<tona::offer::LanguageVerdict> langs = {};
    std::vector<tona::offer::Remark> strengths = {};
    std::vector<tona::offer::Remark> weaknesses = {};
    double decode_tps = 80.0;
};

tona::offer::ModelCard make_card(CardSpec spec) {
    tona::offer::ModelCard c;
    c.id = std::move(spec.id), c.name = std::move(spec.name);
    c.size_bytes = static_cast<uint64_t>(spec.size_gb * 1e9);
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

void test_model_contention() {
    const in::HwBudget pc8_32{8.0, 32.0, false, true};
    const in::HwBudget pc16_64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    const in::HwBudget pc32_64{32.0, 64.0, false, true};
    const in::HwBudget mac32 = in::budget_for_class("mac-32gb");
    const in::HwBudget mac64 = in::budget_for_class("mac-64gb");

    const auto c12 = make_card({.id = "m12", .size_gb = 11.9});
    const auto c22 = make_card({.id = "m22", .size_gb = 21.7});
    const auto c23 = make_card({.id = "m23", .size_gb = 23.0});
    const auto c35 = make_card({.id = "m35", .size_gb = 34.9});

    // Comfort clamp: 0.0 when model fits with ample headroom
    EXPECT(in::model_contention(c12, pc16_64) == 0.0);
    EXPECT(in::model_contention(c23, pc32_64) == 0.0);
    EXPECT(in::model_contention(c22, mac64) == 0.0);
    EXPECT(in::model_contention(c23, mac64) == 0.0);

    // Continuous pressure grows monotonically with size and shrinks with memory
    EXPECT(in::model_contention(c22, pc16_64) > 0.2 && in::model_contention(c22, pc16_64) < 0.35);
    EXPECT(in::model_contention(c35, pc16_64) > in::model_contention(c22, pc16_64));
    EXPECT(in::model_contention(c12, mac32) > 0.35 && in::model_contention(c22, mac32) > 0.70);
    EXPECT(in::model_contention(c35, mac64) > 0.50);

    // Heavy spill on 32 GB Mac (exceeds 78% wired pool) and 8 GB PC / 32 GB RAM
    EXPECT(in::model_contention(c35, mac32) > 1.2);
    EXPECT(in::model_contention(c35, pc8_32) > 1.2);
    EXPECT(in::model_contention(c12, pc8_32) > 0.3);

    // Degenerate zero-size / zero-RAM inputs stay finite
    const auto c0 = make_card({.id = "m0", .size_gb = 0.0});
    EXPECT(in::model_contention(c0, in::HwBudget{0.0, 0.0, false, false}) == 0.0);
}

tona::offer::LanguageVerdict ratio(const std::string& lang, int passed, int total) {
    return {lang, tona::offer::Level::Open, tona::offer::Basis::Measured,
            std::to_string(passed) + " of " + std::to_string(total) + " exercises within 4 attempts", ""};
}

const in::RankedModel* row_of(const in::TaskTable& t, const std::string& id) {
    for (const in::RankedModel& m : t.rows)
        if (m.card->id == id) return &m;
    return nullptr;
}

// Two specialists and one all-rounder: each language is won by the model with the fewest errors
std::vector<tona::offer::ModelCard> coding_cards() {
    return {make_card({.id = "alpha",
                       .name = "Alpha",
                       .tasks = {"coding"},
                       .langs = {ratio("python", 18, 18), ratio("rust", 1, 10)}}),
            make_card({.id = "beta",
                       .name = "Beta",
                       .tasks = {"coding"},
                       .langs = {ratio("python", 2, 18), ratio("rust", 10, 10)}}),
            make_card({.id = "gamma",
                       .name = "Gamma",
                       .tasks = {"coding"},
                       .langs = {ratio("python", 12, 18), ratio("rust", 6, 10)}})};
}

void test_two_winners_for_two_languages() {
    const in::HwBudget pc64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    in::Selection sel;
    sel.tasks = {"coding"};
    sel.languages = {"python", "rust"};
    const auto cards = coding_cards();
    const auto recs = in::recommend_for_setup(sel, pc64, cards);
    EXPECT(recs.size() == 2 && has_rec(recs, "alpha", true) && has_rec(recs, "beta", true));
    EXPECT(recs[0].reason.contains("Python") && recs[1].reason.contains("Rust"));

    // One language: one winner; a model that wins both languages is recommended once
    sel.languages = {"python"};
    EXPECT(in::recommend_for_setup(sel, pc64, cards).size() == 1);
    std::vector<tona::offer::ModelCard> allround = {cards[2], cards[1]};
    allround[0].languages = {ratio("python", 18, 18), ratio("rust", 10, 10)};
    sel.languages = {"python", "rust"};
    const auto once = in::recommend_for_setup(sel, pc64, allround);
    EXPECT(once.size() == 1 && once[0].model_id == "gamma");
    EXPECT(once[0].reason.contains("Python") && once[0].reason.contains("Rust"));
}

void test_red_language_and_mark() {
    const in::HwBudget pc64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    const auto cards = coding_cards();
    const in::TaskTable t = in::rank_task("coding", {"python", "rust"}, pc64, cards);
    const in::RankedModel* alpha = row_of(t, "alpha");
    EXPECT(alpha && alpha->recommended && alpha->tests.size() == 2);
    // Rust 1 of 10: smoothed error 10/12 against 1/12 for the best model, far past 4x
    EXPECT(alpha->tests[0].label == "Python" && alpha->tests[0].pct == 100 && alpha->tests[0].chosen &&
           !alpha->tests[0].distant);
    EXPECT(alpha->tests[1].label == "Rust" && alpha->tests[1].pct == 10 && alpha->tests[1].distant);
    // A language the user did not choose is never red
    const in::TaskTable py = in::rank_task("coding", {"python"}, pc64, cards);
    EXPECT(!row_of(py, "alpha")->tests[1].chosen && !row_of(py, "alpha")->tests[1].distant);
    // Gamma is 12 of 18 in Python: 7/20 against 1/20, which is 7x
    EXPECT(row_of(py, "gamma")->tests[0].distant);
}

void test_speed_is_weighed_but_does_not_decide_alone() {
    const in::HwBudget pc64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    // Slow model: 1 error in 10; fast model at 4x the speed: 2 errors in 10. Q = 3/12 / 2/12 = 0.67 against
    // S^0.5 = 0.5 for the slow one, so the fast one wins; at 1x speed the careful one wins.
    auto slow = make_card({.id = "slow", .tasks = {"coding"}, .langs = {ratio("go", 9, 10)}, .decode_tps = 25.0});
    auto fast = make_card({.id = "fast", .tasks = {"coding"}, .langs = {ratio("go", 8, 10)}, .decode_tps = 100.0});
    std::vector<tona::offer::ModelCard> cards = {slow, fast};
    const in::TaskTable t = in::rank_task("coding", {"go"}, pc64, cards);
    EXPECT(t.rows.front().card->id == "fast" && t.rows.front().recommended && !t.rows.back().recommended);
    cards[1].rates[0].decode_tps = 25.0;
    EXPECT(in::rank_task("coding", {"go"}, pc64, cards).rows.front().card->id == "slow");
}

void test_untested_language() {
    const in::HwBudget pc64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    const auto cards = coding_cards();
    const in::TaskTable t = in::rank_task("coding", {"python", "cpp"}, pc64, cards);
    EXPECT(t.untested == std::vector<std::string>{"C++"});
    EXPECT(row_of(t, "alpha")->recommended);  // the tested language still decides
    // Nothing tested in any chosen language: the fastest model that fits is the pick
    const in::TaskTable none = in::rank_task("coding", {"cpp"}, pc64, cards);
    EXPECT(none.rows.size() == 3 && none.rows.front().recommended && none.rows.front().recommended_for.empty());
}

void test_real_catalog_languages() {
    const in::HwBudget pc64 = in::budget_for_class("pc-16gb-vram-64gb-ram");
    in::Selection sel;
    sel.tasks = {"coding", "knowledge"};
    sel.languages = {"python", "csharp"};
    sel.knowledge_languages = {"de", "en"};
    const auto tables = in::rank_tasks(sel, pc64);
    EXPECT(tables.size() == 4 && tables[0].task == "coding" && tables[1].task == "knowledge" &&
           tables[3].task == "documents");
    // Every chosen language has exactly one winner row and every recommended row names the languages it wins
    for (const in::TaskTable& t : tables) {
        if (t.task == "documents") continue;  // one reader, no language test
        size_t wins = 0;
        for (const in::RankedModel& m : t.rows) wins += m.recommended_for.size();
        EXPECT(wins == 2);
        EXPECT(!t.rows.empty() && t.rows.front().recommended);
    }
    EXPECT(row_of(tables[0], "inkling-2-mini-iq3_s")->tests.size() == 6);
    // The thinking-on run of Qwen4 and Ornith: Python 12 of 18
    EXPECT(row_of(tables[0], "qwen4-35b-a3b")->tests[0].pct == 67);
    EXPECT(row_of(tables[0], "ornith-1.5-35b-a3b")->tests[0].pct == 67);
    in::Selection with_reader = in::guided_defaults(sel, pc64);
    EXPECT(in::contains(with_reader.models, "mineru-2.5-pro") &&
           in::primary_model(with_reader) == "inkling-2-mini-iq3_s");
    EXPECT(tables[3].rows.size() == 1 && tables[3].rows[0].recommended &&
           tables[3].rows[0].card->id == "mineru-2.5-pro");
    // Knowledge: German and English are measured for the knowledge models
    EXPECT(row_of(tables[1], "ornith-1.5-35b-a3b")->tests.size() >= 2);
    // The speaker-label model has its own row, not a place in the audio table
    for (const in::RankedModel& m : tables[2].rows) EXPECT(m.card->id != "nemotron-3-diarization");
}

void test_no_c_plus_plus_chip() {
    for (const in::CodingChip& chip : in::coding_chips()) EXPECT(std::string(chip.label) != "C / C++");
}

}  // namespace

int main() {
    return run("setup_recommend", [] {
        test_locale_detection();
        test_coding_chips();
        test_multi_gpu_and_gfx1101();
        test_two_winners_for_two_languages();
        test_red_language_and_mark();
        test_speed_is_weighed_but_does_not_decide_alone();
        test_untested_language();
        test_real_catalog_languages();
        test_no_c_plus_plus_chip();
        test_model_contention();
        return 0;
    });
}
