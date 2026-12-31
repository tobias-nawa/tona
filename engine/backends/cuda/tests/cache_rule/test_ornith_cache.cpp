// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backends/cuda/cache_rule/ornith_cache.h: the cache rule with the engine's planner for the Ornith family, on cards of
// 8 to 24 GB, one and two agents, with a made-up miss curve (the measured one is a property of the model, see
// models/qwen35moe/ miss_curve.h)
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "backends/cuda/cache_rule/ornith_price.h"
#include "core/setup/ornith_geometry.h"
#include "models/inkling/host_read_price.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
namespace in = tona::install;
constexpr int64_t kMiB = 1 << 20;

// Made up: 40 % of the picks miss with 100 slots, none with all 256, a line between (only the logic is under test)
constexpr tona::MissCurve kCurve{{100, 0.40}, {160, 0.15}};

OrnithCacheInput input_of(const tona::WeightPlan& wp, const tona::Qwen35Hparams& hp, const SeqLayout& sl, int card_mib,
                          int seqs, int64_t ctx) {
    OrnithCacheInput i;
    i.weights = &wp, i.hp = &hp, i.layout = &sl;
    i.limits.max_ctx = ctx, i.limits.seqs = seqs;
    i.limits.free_vram = static_cast<size_t>(card_mib) * kMiB, i.limits.reserve_vram = 512 * kMiB;
    i.limits.free_ram_bytes = size_t{200} << 30, i.limits.total_ram_bytes = size_t{256} << 30;
    i.step = ornith_step_shape(wp, hp, sl.kv_row(), 448e9, 10e9, 8e9);
    i.curve = kCurve;
    return i;
}

void test_shown_never_above_given_and_always_starts() {
    const tona::WeightPlan wp = in::ornith_weights();
    const tona::Qwen35Hparams hp = in::ornith_hparams();
    const SeqLayout sl = compute_seq_layout(hp, true);
    for (const int card : {12000, 15850, 22000}) {
        for (const int seqs : {1, 2}) {
            for (const int64_t asked : {65536, 131072, 262144}) {
                const OrnithCacheInput i = input_of(wp, hp, sl, card, seqs, asked);
                const auto c = ornith_choose(i);
                const auto p = ornith_place(i);
                std::printf(
                    "card %d MiB, %d agent(s), asked %lld: auto %lld (hot %lld, %d slots), by number %lld (hot %lld, "
                    "%d slots)\n",
                    card, seqs, static_cast<long long>(asked), static_cast<long long>(c.ctx),
                    static_cast<long long>(c.hot), c.slots, static_cast<long long>(p.ctx),
                    static_cast<long long>(p.hot), p.slots);
                EXPECT(c.ctx <= asked && c.slots > 0);
                EXPECT(p.ctx == asked && p.slots > 0);
            }
        }
    }
}

// The first number after `"key":` in a model record
double number_after(const std::string& text, const std::string& key) {
    const size_t at = text.find("\"" + key + "\":");
    if (at == std::string::npos) return -1.0;
    const char* start = text.c_str() + at + key.size() + 3;
    char* end = nullptr;
    const double val = std::strtod(start, &end);
    return end == start ? -1.0 : val;
}

// The numbers of the Q4_K_M file in the setup against the model record of the catalog (layers, experts, experts per
// token, file size), so a new file version cannot drift silently; with the file at hand (TONA_TEST_ORNITH_GGUF) the
// sums of the engine's own plan() are compared as well
void test_geometry_matches_the_model_record(const std::string& record_path) {
    std::ifstream f(record_path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string rec = ss.str();
    const in::OrnithFiles& g = in::kOrnithFiles;
    EXPECT(!rec.empty());
    EXPECT(number_after(rec, "layers") == g.n_layer);
    EXPECT(number_after(rec, "experts") == g.n_expert);
    EXPECT(number_after(rec, "experts_active") == g.n_expert_used);
    EXPECT(g.experts == g.expert_bytes * g.n_layer * g.n_expert);
    const double gb = static_cast<double>(g.dense + g.embedding + g.experts + g.mtp) / 1e9;
    EXPECT(std::abs(gb - number_after(rec, "size_gb")) < 0.05);  // the file's size as the catalog states it
    if (const char* path = std::getenv("TONA_TEST_ORNITH_GGUF")) {
        const tona::Qwen35MoeModel m(path);
        const tona::WeightPlan w = m.plan();
        EXPECT(w.dense == g.dense && w.embedding == g.embedding && w.experts == g.experts);
        EXPECT(w.expert_bytes == g.expert_bytes && w.mtp == g.mtp && m.hp().n_layer == g.n_layer);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) test_geometry_matches_the_model_record(argv[1]);
    test_shown_never_above_given_and_always_starts();
    return tona::test::finish("ornith_cache");
}
