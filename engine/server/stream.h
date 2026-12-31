// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-conversation generation stream state owned by Generator.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <unordered_set>
#include <vector>

#include "core/backend_types.h"
#include "core/spec/cycle_gate.h"
#include "core/spec/draft_calib.h"
#include "server/sample/logit_shaping.h"
#include "server/sampling.h"
#include "server/schema/json_schema.h"
#include "server/signals/loop_guard.h"
#include "server/suffix.h"
#include "watermark/mark.h"

namespace tona::server {

// A running generation of one conversation: state between passes, so that several conversations can run in one pass
// (Generator::advance). The fields belong to the generator.
struct Stream {
    // Largest alignment (8-byte) fields first to avoid excessive padding (clang-analyzer-optin.performance.Padding)
    double wm_nll = 0,
           wm_ent = 0;  // TONA_WM_STATS: model probabilities of drawn tokens (research/88-text-watermark.md)
    double weight = 1;  // priority when drafts are shared across conversations
    double ms_drf = 0;
    double prev_e = 2.5;
    double ch_e = 1, ch_run = 1, ch_best_rate = 0, ch_w = 1, ch_eo = 0;
    int64_t ch_depth = 0;  // KV depth at pass planning time (for depth-aware PassCostModel queries)
    int64_t probe = 0;
    int64_t passes = 0, gen_tokens = 0, sfx_passes = 0, sfx_tokens = 0;
    std::chrono::steady_clock::time_point gate_t0;
    std::chrono::steady_clock::time_point ch_t0;
    backend::MtpPick ch_pk;
    std::function<bool(int32_t)> on_token;
    Sampling smp;
    LogprobTrail lp;                       // only with logprobs: of `last`, and of blk[1..a] and next of this pass
    TokenHistory hist;                     // answer tokens so far, for the penalties (empty without them)
    std::unordered_set<uint64_t> wm_seen;  // contexts marked so far
    std::mt19937_64 rng;
    std::deque<int32_t> forced;
    // Pass: block (last + drafts), distributions q of the drafts, raw and calibrated probabilities
    std::vector<int32_t> blk, sfx;
    std::vector<Dist> qd;
    std::vector<double> raw_q, pc;
    std::vector<float> probs;
    spec::DraftCalib<7> calib[2], mcal[2];
    spec::CycleGate gate;             // block drafter on or off per cycle (draft.cpp)
    std::unique_ptr<LoopGuard> loop;  // TONA_LOOP_GUARD=act (default): ends a reply that repeats a unit for too long
    size_t prompt_n = 0;  // tokens of the request: a run that the request itself holds is copied, not looped
    int prompt_period = 0, prompt_span = 0;  // longest run of that unit length in the request (cached)
    SuffixIndex sfx_idx;  // owned per stream so parked conversations keep exact suffix history across slot moves
    std::optional<schema::JsonSchemaConstrainer> schema_cur;  // active JSON Schema state (before s.last)
    std::vector<uint8_t> schema_mask;                         // scratch mask buffer reused across steps
    // 4-byte fields
    watermark::Cursor wm_base;
    int wm_n = 0, wm_marked = 0;
    int slot = 0;  // slot in the megakernel
    int max_tokens = 0;
    Stop why = Stop::length;
    int32_t last = -1;
    int n = 0, think_left = -1, think_carry = -1;  // carry >= 0, left < 0: waits for think_open; -2: armed
    int nd = 0;
    int prev_n = 3;  // block size and accepted + 1 in the last pass: expectation for the other conversations
    int ch_best = 0, ch_i = 0, ch_nmax = 0, ch_no = 0, ch_slots = 1;
    // 1-byte fields
    bool wm = false;  // text mark: off for greedy and for requests that did not ask for it
    bool greedy = true, qs = false, done = false;
    bool from_sfx = false, forcing = false, fixed = false,
         loop_stopped = false;  // fixed: do not shorten the block (history, forcing, probe)
    bool gate_on = false;       // this cycle is timed for gate
    bool full = true;
    bool ch_probe = false, ch_multi = false;
    bool schema_in_think = false;  // defer schema masking until think_end_ closes <think>
};

// The logits of a row with logit_bias and the penalties applied; the row itself when the request sets none
inline const float* shaped_row(Stream& s, const float* row, size_t V) {
    return s.smp.shaped() ? s.hist.shape(s.smp, row, V) : row;
}

}  // namespace tona::server
