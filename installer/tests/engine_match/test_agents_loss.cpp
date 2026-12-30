// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The default number of agents of the setup on CUDA never costs a short chat more than kContextLossShare against the
// fastest start of one agent, priced with the function the engine's start uses (core/setup/lone_cost.h): the Ornith and
// the Coder on cards of 8 to 24 GB with 16, 32 and 64 GB of RAM. HIP has no price of a start (its Mega planner has no
// price function), so no HIP case is checked here.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/flow.h"
#include "core/memory/start_terms.h"
#include "core/model_memory.h"
#include "core/setup/kv_plan.h"
#include "core/setup/lone_cost.h"
#include "models/context_floors.h"
#include "testing/test_support.h"

namespace in = tona::install;

namespace {

constexpr double kGiB = 1.073741824;

in::Settings setup_of(const std::string& model, double card_gb, double ram_gb) {
    in::Settings s;
    s.backend = "cuda", s.model = model, s.ctx_auto = true;
    s.vram_gb = std::floor((card_gb * kGiB - 1.0) * 10) / 10;
    s.vram_total_gb = card_gb * kGiB;
    s.ram_gb = ram_gb - 6;
    s.drafter = in::default_drafter(model, s);
    return s;
}

void test_default_agents_stay_inside_the_loss_share() {
    const bool print = std::getenv("TONA_PRINT_TABLE") != nullptr;
    for (const char* model : {"ornith-1.5-35b-a3b", "coder-iq1_m"})
        for (const double card : {8.0, 12.0, 16.0, 24.0})
            for (const double ram : {16.0, 32.0, 64.0}) {
                in::Settings s = setup_of(model, card, ram);
                s.seqs = in::fit_agents("cuda", s, s.ram_gb >= in::kTwoAgentRamGb ? 2 : 1);
                const auto c = in::lone_cost(s, s.seqs, 262144);
                if (print)
                    std::printf("%-20s %4.0f GB card %3.0f GB RAM: %d agents, loss %s%.1f%%\n", model, card, ram,
                                s.seqs, c ? "" : "n/a ", c ? 100.0 * c->loss() : 0.0);
                if (s.seqs > 1 && c) EXPECT(c->loss() <= tona::kContextLossShare + 1e-9);
                // the note speaks only where the share is broken, which the default never does for two agents or more
                if (s.seqs > 1) EXPECT(in::agents_cost_note(s).empty());
            }
}

// A user who asks for more agents than the default is told what it costs
void test_the_note_names_the_cost_of_more_agents() {
    in::Settings s = setup_of("ornith-1.5-35b-a3b", 8.0, 64.0);
    s.seqs = 2;
    const auto c = in::lone_cost(s, 2, 262144);
    EXPECT(c.has_value());
    if (c && c->loss() > tona::kContextLossShare)
        EXPECT(in::agents_cost_note(s).find("slower than with one") != std::string::npos);
}

// What a further Ornith conversation commits on HIP when it starts, from the engine's own list of buffers: the
// 2026-11-28 start log of the engine (research/measurements/2026-11-28-dynamic-kv-stage2b.md) says about 86 MB of VRAM
void test_hip_further_slot_bytes_match_the_start_log() {
    in::Settings s;
    s.backend = "hip", s.model = "ornith-1.5-35b-a3b", s.drafter = "mtp";
    const double mb = in::model_memory_of(s).vram_seq_gb * 1000.0;
    EXPECT(mb > 85.0 && mb < 87.0);
    s.model = "coder-iq1_m";
    EXPECT(in::model_memory_of(s).vram_seq_gb > 0.14 && in::model_memory_of(s).vram_seq_gb < 0.16);  // 149 MB counted
    s.backend = "cuda";  // CUDA keeps its own figure until its state buffers are listed the same way
    EXPECT(in::model_memory_of(s).vram_seq_gb == 0.422);

    // Kolibri 1.1 (Bienenelfe) HIP state buffers: 40 window rings + 4 owning sparse (blk_sum + raw_k0)
    s.backend = "hip", s.drafter = "none";
    for (const char* model : {"bienenelfe-1.1-iq2_xs", "bienenelfe-1.1-q4_k_m"}) {
        s.model = model;
        s.ctx = 65536;
        const double mb_64k = in::model_memory_of(s).vram_seq_gb * 1000.0;
        EXPECT(mb_64k > 43.9 && mb_64k < 43.92);
        s.ctx = 131072;
        const double mb_128k = in::model_memory_of(s).vram_seq_gb * 1000.0;
        EXPECT(mb_128k > 45.08 && mb_128k < 45.1);
        s.ctx = 262144;
        const double mb_262k = in::model_memory_of(s).vram_seq_gb * 1000.0;
        EXPECT(mb_262k > 47.44 && mb_262k < 47.46);
    }
    s.backend = "cuda";
    s.model = "bienenelfe-1.1-iq2_xs";
    EXPECT(in::model_memory_of(s).vram_seq_gb == 0.35);
    s.model = "bienenelfe-1.1-q4_k_m";
    EXPECT(in::model_memory_of(s).vram_seq_gb == 0.38);
}

}  // namespace

int main() {
    return tona::test::run("agents_loss", [] {
        test_default_agents_stay_inside_the_loss_share();
        test_the_note_names_the_cost_of_more_agents();
        test_hip_further_slot_bytes_match_the_start_log();
    });
}
