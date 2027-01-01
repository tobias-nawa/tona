// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The setup's note for two agents (installer/core/setup/second_chat_plan.cpp) against the case the engine's start names
// for the Coder, Bolt and Kolibri, on cards of 8 to 24 GB (#1638). The engine side runs the planner of each backend on
// the model objects the engine loads when the file is at hand (TONA_TEST_CODER_GGUF, TONA_TEST_BOLT_GGUF,
// TONA_TEST_KOLIBRI_GGUF: the file or its first shard); the numbers the setup holds (q4_files.h, bolt_files.h,
// kolibri_files.h) must then equal the sums of the file. Without a file only the wiring and the plausibility of the
// text are checked.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "backends/cuda/cache_rule/start_terms.h"
#include "backends/cuda/kv_plan.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "backends/cuda/models/nemotron_h/nh_draft_plan.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "core/memory/second_chat.h"
#include "core/memory/slot_patch.h"
#include "core/model_memory.h"
#include "core/setup/bolt_files.h"
#include "core/setup/kolibri_files.h"
#include "core/setup/kv_plan.h"
#include "core/setup/q4_files.h"
#include "core/setup/second_chat_plan.h"
#include "models/kolibri1/kolibri1.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/qwen4exp/qwen4exp.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
namespace in = tona::install;

constexpr double kMemoryOfCard = 1.073741824;

in::Settings setup_of(const std::string& model, double card_gb, const char* drafter) {
    in::Settings s;
    s.backend = "cuda", s.model = model, s.drafter = drafter;
    s.vram_gb = std::floor((card_gb * kMemoryOfCard - 1.0) * 10) / 10;
    s.ram_gb = 58;
    s.seqs = in::fit_agents("cuda", s, 2);
    s.ctx = in::plan_kv_context("cuda", s);
    return s;
}

// The card as the engine's start has it, as the setup counts it
OffloadLimits limits_of(const in::Settings& s) {
    OffloadLimits lim;
    lim.max_ctx = s.ctx, lim.seqs = s.seqs;
    lim.free_vram = static_cast<size_t>(std::max(0.0, s.vram_gb * 1e9 - tona::backend::kCudaContextBytes));
    lim.reserve_vram = static_cast<size_t>(in::engine_reserve_gb(s) * 1e9);
    lim.free_ram_bytes = lim.total_ram_bytes = static_cast<size_t>(s.ram_gb * 1e9);
    return lim;
}

template <class Plan>
std::string case_of(const in::Settings& s, Plan&& plan) {
    OffloadLimits lim = limits_of(s);
    return tona::backend::second_chat_text(choose_seq_step(lim, plan, nullptr, tona::kContextLossShare, false));
}

std::string coder_case(const in::Settings& s, const in::Q4File& f, const tona::Qwen4ExpModel& m) {
    const tona::WeightPlan wp = m.plan();
    const tona::Hparams& h = m.hp();
    EXPECT(h.n_layer == f.n_layer && h.d == f.d && h.n_expert == f.n_expert && h.idx_block == f.idx_block);
    EXPECT(wp.dense == f.dense && wp.embedding == f.embedding && wp.experts == f.experts);
    EXPECT(wp.expert_bytes == f.expert_bytes && wp.dense_lm_head == f.dense_lm_head && wp.ple_table == f.ple_table);
    const KvPlanOptions opt;
    const Q4SeqLayout sl = compute_q4_seq_layout(h, opt.int8);
    const size_t mtp = s.drafter == "mtp" ? f.mtp_bytes : 0;
    const KvShape shape{1, 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(h.n_expert_used)};
    return case_of(s, [&](const OffloadLimits& l) {
        return plan_kv_split<OffloadPlan>(
            shape, l, opt, [&](const OffloadLimits& x) { return plan_q4_offload_vram(wp, h, sl, x, mtp); });
    });
}

std::string bolt_case(const in::Settings& s, const in::BoltFile& f, const tona::NemotronHMoeModel& m) {
    const tona::WeightPlan wp = m.plan();
    EXPECT(m.hp().n_layer == f.u[0] && m.hp().d == f.u[1] && m.hp().n_expert_max == f.u[12]);
    EXPECT(wp.dense == f.w[0] && wp.experts == f.w[2] && wp.expert_bytes == f.w[3] && wp.experts_per_token == f.w[5]);
    const KvPlanOptions opt;
    const NhSeqLayout sl = compute_nh_seq_layout(m.hp(), m.layers(), opt.int8);
    int used = 0;
    for (const tona::NemotronLayer& l : m.layers()) used = std::max<int>(used, static_cast<int>(l.n_used));
    const KvShape shape{1, 0, sl.kv_row_bytes, sl.kv_row_bytes, 0, used};
    return case_of(s, [&](const OffloadLimits& l) {
        return plan_kv_split<NhOffloadPlan>(
            shape, l, opt, [&](const OffloadLimits& x) { return plan_nh_offload_vram(wp, m.hp(), m.layers(), sl, x); });
    });
}

std::string kolibri_case(const in::Settings& s, const in::KolibriFile& f, const tona::Kolibri1Model& m) {
    const tona::WeightPlan wp = m.plan();
    EXPECT(m.hp().n_layer == f.u[0] && m.hp().n_expert == f.u[9] && m.hp().pool_blocks == f.u[15]);
    EXPECT(wp.dense == f.w[0] && wp.experts == f.w[2] && wp.expert_bytes == f.w[3]);
    const kolibri::KolibriSeqLayout sl = kolibri::compute_kolibri_seq_layout(m.hp(), s.ctx);
    return case_of(s, [&](const OffloadLimits& l) { return kolibri::plan_kolibri_offload_vram(wp, m.hp(), sl, l); });
}

void expect_note_names(const std::string& note, const std::string& engine_case) {
    EXPECT(note.starts_with("with 2 agents: two chats "));
    if (!engine_case.empty()) EXPECT(note.ends_with(engine_case));
}

template <class Model, class File, class CaseFn>
void check_model(const char* env, const std::string& id, const File& file, const char* drafter, CaseFn engine_case) {
    const char* path = std::getenv(env);
    const std::unique_ptr<Model> m = path ? std::make_unique<Model>(path) : nullptr;
    for (const double card : {8.0, 12.0, 16.0, 24.0}) {
        const in::Settings s = setup_of(id, card, drafter);
        const std::string note = in::second_chat_note("cuda", s);
        const std::string eng = m ? engine_case(s, file, *m) : "";
        std::printf("%s %2.0f GB, %d agents: setup \"%s\", engine \"%s\"\n", id.c_str(), card, s.seqs, note.c_str(),
                    eng.c_str());
        if (s.seqs >= 2) expect_note_names(note, eng);
    }
}

void test_the_note_names_the_engines_case() {
    check_model<tona::Qwen4ExpModel>("TONA_TEST_CODER_GGUF", "coder-iq1_m", in::kQ4Files[0], "mtp", coder_case);
    check_model<tona::NemotronHMoeModel>("TONA_TEST_BOLT_GGUF", "nemotron-bolt-74b-a9b-24gb", in::kBoltFiles[0], "none",
                                         bolt_case);
    check_model<tona::Kolibri1Model>("TONA_TEST_KOLIBRI_GGUF", "bienenelfe-1.1-iq2_xs", in::kKolibriFiles[0], "none",
                                     kolibri_case);
}

// The HIP Mega's own terms (core/memory/slot_patch.h): a further chat adds only its state to the VRAM the plan keeps
// out of the expert slots, and a full ceiling of pinned RAM; the setup counts one full cache in graphics memory then
void test_hip_counts_what_the_engine_counts() {
    constexpr size_t kState = 3u << 20, kPool = 512u << 20;
    std::vector<tona::backend::SlotBuf> bufs(2);
    bufs[0].bytes = kState, bufs[0].kind = tona::backend::SlotBufKind::Fixed;
    bufs[1].bytes = kPool, bufs[1].kind = tona::backend::SlotBufKind::VmmDevice;
    for (auto& b : bufs) b.dev[0] = reinterpret_cast<uint8_t*>(1);
    const auto deferred = [&](int agents) {
        tona::backend::SlotTable t;
        t.init(agents, true);
        return tona::backend::deferred_vram_bytes(bufs, t);
    };
    EXPECT(deferred(1) == kPool);
    EXPECT(deferred(3) - deferred(1) == 2 * kState);  // no cache of the further chats
    for (const char* id : {"ornith-1.5-35b-a3b", "coder-iq1_m", "nemotron-bolt-74b-a9b-24gb", "bienenelfe-1.1-iq2_xs"})
        EXPECT(in::kv_full_copies("hip", id, 3) == 1);
    // Ministral and Inkling hold every resident chat on HIP in regions of one cache (core/memory/kv_regions.h): one
    // copy of the cache for any number of chats, two chats at most; on NVIDIA both offer one chat until their rows say
    // two
    EXPECT(in::kv_full_copies("hip", "ministral-3-14b", 3) == 1);
    EXPECT(in::kv_max_agents("hip", "inkling-2-mini-iq3_s") == 2);
    EXPECT(in::kv_max_agents("cuda", "inkling-2-mini-iq3_s") == 1);
    in::Settings h = setup_of("coder-iq1_m", 16.0, "mtp");
    h.backend = "hip", h.seqs = 2;
    EXPECT(in::second_chat_note("hip", h) ==
           "with 2 agents: a second chat starts at once and takes some speed from the first while both run");
    h.seqs = 1;
    EXPECT(in::second_chat_note("hip", h).empty());
}

// The drafter's VRAM as the setup counts it is the engine's reserve: tensors, the window of features, scratch, less the
// slack (nh_backend.cu dr_res); the numbers of the file are the header's when the file is at hand
void test_bolt_drafter_reserve_is_the_engines() {
    const in::BoltFile& f = in::kBoltFiles[0];
    const size_t est = tona::cuda::nh_drafter_estimate(f.w[6], f.u[13], f.u[14]);
    const double reserve_gb = static_cast<double>(tona::cuda::nh_drafter_reserve(est)) / 1e9;
    EXPECT(std::fabs(in::model_memory_of(f.id).drafter_gb - reserve_gb) < 0.005);
    in::Settings s;
    s.model = f.id, s.drafter = "dflash";
    EXPECT(std::fabs(in::model_memory_of(s).vram_base_gb - in::model_memory_of(f.id).vram_base_gb - reserve_gb) <
           0.005);
    s.drafter = "none";
    EXPECT(in::model_memory_of(s).vram_base_gb == in::model_memory_of(f.id).vram_base_gb);
    if (const char* path = std::getenv("TONA_TEST_BOLT_DRAFTER_GGUF")) {
        const tona::Gguf g(path);
        size_t tensors = 0;
        for (const tona::TensorInfo& t : g.tensors()) tensors += t.bytes;
        EXPECT(tensors == f.w[6]);
        EXPECT(g.get_int_array("dflash.target_layers").size() == f.u[13]);
        EXPECT(g.get_uint("dflash.embedding_length") == f.u[14]);
        EXPECT(tona::cuda::nh_drafter_estimate(tensors, f.u[13], f.u[14]) == est);
    }
}

}  // namespace

int main() {
    return tona::test::run("second_chat_setup", [] {
        test_the_note_names_the_engines_case();
        test_hip_counts_what_the_engine_counts();
        test_bolt_drafter_reserve_is_the_engines();
    });
}
