// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backends/cuda/models/qwen4exp/q4_cache.h and nemotron_h/nh_cache.h: the cache rule with the planner of Coder
// (qwen4exp) and Bolt (nemotron_h) on the real files when TONA_TEST_QWEN4_GGUF / TONA_TEST_BOLT_GGUF name them, with a
// made-up miss curve (the measured ones are properties of the models, models/*/miss_curve_data.h). Without a file the
// case prints that it did not run.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "backends/cuda/models/nemotron_h/nh_cache.h"
#include "backends/cuda/models/qwen4exp/q4_cache.h"
#include "core/memory/start_terms.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/qwen4exp/qwen4exp.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
constexpr int64_t kMiB = 1 << 20;

// The limits of a start on a card of `card_mib` with nothing else on it: the driver's context off the free memory and
// the engine's own reserve function (plan.h), the MTP head counted as the engine does (read_limits)
OffloadLimits limits_of(int card_mib, int seqs, int64_t ctx) {
    OffloadLimits lim;
    lim.max_ctx = ctx, lim.seqs = seqs, lim.enable_mtp = true;
    const size_t total = static_cast<size_t>(card_mib) * kMiB;
    lim.free_vram = total - static_cast<size_t>(tona::backend::kCudaContextBytes);
    lim.reserve_vram = cuda_startup_reserve_bytes(lim.free_vram, total, false, false);
    lim.free_ram_bytes = size_t{200} << 30, lim.total_ram_bytes = size_t{256} << 30;
    return lim;
}

// Made up: 40 % of the picks miss with a quarter of the experts, a line to none with all of them
tona::MissCurve curve_of(int n_expert) { return {{n_expert / 4, 0.40}, {n_expert / 2, 0.15}}; }

void expect_sane(const tona::backend::CachePlacement& c, const tona::backend::CachePlacement& p, int64_t asked) {
    EXPECT(c.ctx <= asked);
    EXPECT(p.ctx == asked || p.slots == 0);
    EXPECT(c.slots > 0 || c.ctx == 0);
}

// What q4_mtp_weight_bytes (qwen4exp/q4_weights.cu) counts: every tensor of the head but the shared embedding and
// output
size_t mtp_weight_bytes(const char* path, const tona::Hparams& hp) {
    const tona::MtpHead head(path, hp);
    size_t total = 0;
    for (const auto& t : head.gguf.tensors())
        if (t.name != "token_embd.weight" && t.name != "output.weight") total += t.bytes;
    return total;
}

void test_qwen4exp(const char* path) {
    const tona::Qwen4ExpModel m(path);
    const tona::WeightPlan wp = m.plan();
    const Q4SeqLayout sl = compute_q4_seq_layout(m.hp(), true);
    // The head the engine loads with --mtp (TONA_TEST_QWEN4_MTP_GGUF): its weights come off the card before the slots
    const char* mtp_path = std::getenv("TONA_TEST_QWEN4_MTP_GGUF");
    const size_t mtp_bytes = mtp_path ? mtp_weight_bytes(mtp_path, m.hp()) : 0;
    if (!mtp_path) std::puts("qwen4exp: TONA_TEST_QWEN4_MTP_GGUF not set, the head is not counted");
    for (const int card : {12000, 15850, 24000}) {
        for (const int seqs : {1, 2}) {
            Q4CacheInput i;
            i.weights = &wp, i.hp = &m.hp(), i.layout = &sl;
            i.shape = {
                static_cast<size_t>(seqs), 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(m.hp().n_expert_used)};
            i.mtp_weight_bytes = mtp_bytes;
            i.limits = limits_of(card, seqs, 262144);
            i.step = moe_step_shape(wp, static_cast<int>(m.hp().n_expert), sl.kv_row(), 448e9, 10e9, 8e9);
            i.curve = curve_of(static_cast<int>(m.hp().n_expert));
            const auto c = choose_placement(q4_choice(i));
            const auto p = place_placement(q4_choice(i));
            std::printf(
                "qwen4exp card %d MiB, %d agent(s): auto %lld (hot %lld, %d slots), by number %lld (%d slots)\n", card,
                seqs, static_cast<long long>(c.ctx), static_cast<long long>(c.hot), c.slots,
                static_cast<long long>(p.ctx), p.slots);
            expect_sane(c, p, 262144);
        }
    }
}

void test_nemotron_h(const char* path) {
    const tona::NemotronHMoeModel m(path);
    const tona::WeightPlan wp = m.plan();
    const NhSeqLayout sl = compute_nh_seq_layout(m.hp(), m.layers(), true);
    int used = 0;
    for (const auto& l : m.layers()) used = std::max<int>(used, static_cast<int>(l.n_used));
    for (const int card : {12000, 15850, 24000}) {
        for (const int seqs : {1, 2}) {
            NhCacheInput i;
            i.weights = &wp, i.hp = &m.hp(), i.layers = &m.layers(), i.layout = &sl;
            i.shape = {static_cast<size_t>(seqs), 0, sl.kv_row_bytes, sl.kv_row_bytes, 0, used};
            i.limits = limits_of(card, seqs, 262144);
            i.step = moe_step_shape(wp, static_cast<int>(m.hp().n_expert_max), sl.kv_row_bytes, 448e9, 10e9, 8e9);
            i.curve = curve_of(static_cast<int>(m.hp().n_expert_max));
            const auto c = choose_placement(nh_choice(i));
            const auto p = place_placement(nh_choice(i));
            std::printf(
                "nemotron_h card %d MiB, %d agent(s): auto %lld (hot %lld, %d slots), by number %lld (%d slots)\n",
                card, seqs, static_cast<long long>(c.ctx), static_cast<long long>(c.hot), c.slots,
                static_cast<long long>(p.ctx), p.slots);
            expect_sane(c, p, 262144);
        }
    }
}

}  // namespace

int main() {
    const char* q4 = std::getenv("TONA_TEST_QWEN4_GGUF");
    const char* nh = std::getenv("TONA_TEST_BOLT_GGUF");
    if (q4 != nullptr)
        test_qwen4exp(q4);
    else
        std::puts("qwen4exp: TONA_TEST_QWEN4_GGUF not set, case not run");
    if (nh != nullptr)
        test_nemotron_h(nh);
    else
        std::puts("nemotron_h: TONA_TEST_BOLT_GGUF not set, case not run");
    return tona::test::finish("moe_cache_models");
}
