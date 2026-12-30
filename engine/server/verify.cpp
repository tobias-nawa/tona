// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Verify pass: accept or reject the drafts against the target model's logits, commit, emit tokens
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include "base/env.h"
#include "core/host_trace.h"
#include "cpu/team_pool.h"
#include "server/generator.h"
#include "server/generator_env.h"

namespace tona::server {

// One token of the thinking budget (the only copy of the rule): left counts the tokens still allowed inside <think>
// (< 0: not inside), carry >= 0 waits for the model's own open token, -2 means armed. True: the budget ran out here
static bool think_step(int& left, int& carry, int32_t token, int32_t open, int32_t end) {
    if (left < 0) {
        if (carry >= 0 && token == open) left = std::exchange(carry, -2);
        return false;
    }
    if (token == end) {  // carry -2: waiting mode, the next block of the reply gets what is left
        carry = carry == -2 ? left : -1, left = -1;
        return false;
    }
    if (--left > 0) return false;
    left = -1;
    return true;
}

// Thinking budget: counts tokens inside <think>; when it runs out, the closing text follows as forced tokens
void Generator::count_think(Stream& s, int32_t token) {
    if (think_step(s.think_left, s.think_carry, token, think_open_, think_end_))
        s.forced.assign(think_force_.begin(), think_force_.end());
}

// A block never runs past the budget: the first accepted draft that would use it up becomes `next` instead, so the
// close starts at the same token as with one token per pass (with or without a drafter, TONA_DETERMINISTIC=1 gives the
// same tokens). Its row was drawn exactly as a draft is accepted, so next = that draft stays an exact sample
void Generator::cut_at_think_budget(Stream& s, int& a, int32_t& next) const {
    if (s.forcing || (s.think_left < 0 && s.think_carry < 0)) return;
    int left = s.think_left, carry = s.think_carry;
    for (int i = 1; i <= a; i++)
        if (think_step(left, carry, s.blk[static_cast<size_t>(i)], think_open_, think_end_)) {
            next = s.blk[static_cast<size_t>(i)], a = i - 1;
            return;
        }
}

// The text mark (watermark/mark.h) replaces the distribution of the next token by its reweighted form; everything after
// it (the draw, the acceptance of a draft, the residual) works on that distribution and stays exact for it
void Generator::mark_dist(Stream& s, const watermark::Cursor& c, Dist& d, bool commit) const {
    if (!s.wm || !c.active()) return;
    const uint64_t ctx = c.ctx();
    // A context seen before in this response is left unmarked: repeated contexts would make the draws dependent
    if (commit ? !s.wm_seen.insert(ctx).second : s.wm_seen.contains(ctx)) return;
    watermark::reweight(d.tok.data(), d.p.data(), d.tok.size(), ctx);
    if (commit) s.wm_marked++;
}

// TONA_WM_STATS=1 (measurement, not a feature): per response the mean -log p and the mean entropy of the model's own
// distribution (before the mark) at the tokens drawn. Distortion-free means the first equals the entropy in
// expectation with and without the mark, which the quality check compares.
static bool wm_stats_on() {
    static const bool on = tona::env::flag("TONA_WM_STATS");
    return on;
}

void Generator::mark_stats(Stream& s, const Dist& before, int32_t token) {
    if (!wm_stats_on()) return;
    s.wm_n++, s.wm_nll -= std::log(std::max(before.prob(token), 1e-300));
    for (const double q : before.p) s.wm_ent -= q > 0 ? q * std::log(q) : 0.0;
}

// Sampling: accept draft d with probability p(d) / q(d), otherwise draw the residual (speculative sampling)
int Generator::accept_sampled(Stream& s, const float* lg, int32_t& next) {
    const size_t V = m_.dims().vocab;
    const std::vector<int32_t>& blk = s.blk;
    std::uniform_real_distribution<double> uni(0, 1);
    watermark::Cursor cur = s.wm_base;
    TentativeTokens tent(s.hist, s.smp.shaped());
    int a = 0;
    while (true) {
        if (s.wm) cur.advance(wm_tables_, blk[a]);
        if (a > 0) tent.add(blk[a]);
        Dist D = make_dist(shaped_row(s, lg + a * V, V), V, s.smp);
        const Dist D0 = wm_stats_on() ? D : Dist{};
        mark_dist(s, cur, D, true);
        if (a + 1 >= (int)blk.size()) {
            next = sample(D, s.rng);
            mark_stats(s, D0, next);
            return a;
        }
        const Dist* Q = a < (int)s.qd.size() ? &s.qd[a] : nullptr;
        if (uni(s.rng) * (Q ? Q->prob(blk[a + 1]) : 1.0) < D.prob(blk[a + 1])) {
            mark_stats(s, D0, blk[a + 1]);
            a++;
            continue;
        }
        next = Q ? sample_residual(D, s.rng, *Q) : sample(D, s.rng, blk[a + 1]);
        mark_stats(s, D0, next);
        return a;
    }
}

// TONA_DIAG_SCAN=1 with TONA_HOST_TRACE (diagnosis, not a feature): is the scan slow because of the memory the logits
// arrive in? Cycles alternate: serial scan of the pinned buffer (cold), or a copy into ordinary memory and the serial
// and the parallel scan of the copy. The marks tell the times; the production scan follows and is not meant to be read
// in those cycles.
static void diag_scan(const float* lg, int rows, size_t V) {
    static int cycle = 0;
    const int kind = cycle++ % 3;
    std::atomic<int> sink{0};
    if (kind == 0) {
        backend::HostTrace::mark("d_ser_orig_begin");
        for (int r = 0; r < rows; r++)
            sink.fetch_add(argmax_scan(lg + (size_t)r * V, V).best, std::memory_order_relaxed);
        backend::HostTrace::mark("d_ser_orig_end");
    } else if (kind == 2) {
        static std::vector<float> copy;
        copy.resize((size_t)rows * V);
        backend::HostTrace::mark("d_cpy_begin");
        std::copy(lg, lg + (size_t)rows * V, copy.data());
        backend::HostTrace::mark("d_cpy_end");
        for (int r = 0; r < rows; r++)
            sink.fetch_add(argmax_scan(copy.data() + (size_t)r * V, V).best, std::memory_order_relaxed);
        backend::HostTrace::mark("d_ser_copy_end");
        cpu::parallel_for(rows, [&](int64_t r) {
            sink.fetch_add(argmax_scan(copy.data() + (size_t)r * V, V).best, std::memory_order_relaxed);
        });
        backend::HostTrace::mark("d_par_copy_end");
    }
}

void Generator::ensure_schema_vocab() {
    if (!schema_vocab_.empty()) return;
    std::vector<int32_t> excluded;
    for (const int32_t id : {think_end_, im_start_, wm_tables_.think_open, wm_tables_.think_end, wm_tables_.call_open,
                             wm_tables_.call_end})
        if (id >= 0) excluded.push_back(id);
    schema_vocab_ = schema::VocabIndex(tok_, static_cast<size_t>(m_.dims().vocab), stops_, excluded);
}

void Generator::advance_schema(schema::JsonSchemaConstrainer& cur, bool& in_think, int32_t token) const {
    if (in_think) {
        if (token == think_end_) in_think = false;
        return;
    }
    const std::string_view piece = schema_vocab_.text(token);
    if (!piece.empty()) cur.advance(piece);
}

int32_t Generator::pick_constrained_greedy(Stream& s, const schema::JsonSchemaConstrainer& cur, const float* lg) {
    const size_t V = m_.dims().vocab;
    cur.compute_mask(schema_vocab_, s.schema_mask);
    return argmax_masked(lg, s.schema_mask.data(), V);
}

Dist Generator::make_constrained_dist(Stream& s, const schema::JsonSchemaConstrainer& cur, const float* lg) {
    const size_t V = m_.dims().vocab;
    cur.compute_mask(schema_vocab_, s.schema_mask);
    const uint8_t* mask = s.schema_mask.data();
    return make_dist_rows(lg, V, [mask](size_t i) { return mask[i] ? static_cast<int32_t>(i) : -1; }, s.smp);
}

int Generator::accept_constrained_sampled(Stream& s, schema::JsonSchemaConstrainer& base_cur, const float* lg,
                                          int32_t& next) {
    const size_t V = m_.dims().vocab;
    const std::vector<int32_t>& blk = s.blk;
    std::uniform_real_distribution<double> uni(0, 1);
    watermark::Cursor wm_cur = s.wm_base;
    schema::JsonSchemaConstrainer cur = base_cur;
    bool in_think = s.schema_in_think;
    TentativeTokens tent(s.hist, s.smp.shaped());
    int a = 0;
    while (true) {
        if (s.wm) wm_cur.advance(wm_tables_, blk[a]);
        if (a > 0) tent.add(blk[a]);
        advance_schema(cur, in_think, blk[a]);
        const float* row = shaped_row(s, lg + static_cast<size_t>(a) * V, V);
        Dist D = in_think ? make_dist(row, V, s.smp) : make_constrained_dist(s, cur, row);
        const Dist D0 = wm_stats_on() ? D : Dist{};
        mark_dist(s, wm_cur, D, true);
        if (a + 1 >= static_cast<int>(blk.size())) {
            next = sample(D, s.rng);
            mark_stats(s, D0, next);
            break;
        }
        const Dist* Q = a < static_cast<int>(s.qd.size()) ? &s.qd[a] : nullptr;
        if (uni(s.rng) * (Q ? Q->prob(blk[a + 1]) : 1.0) < D.prob(blk[a + 1])) {
            mark_stats(s, D0, blk[a + 1]);
            a++;
            if (is_stop(blk[a])) {
                next = blk[a];
                break;
            }
            continue;
        }
        next = Q ? sample_residual(D, s.rng, *Q) : sample(D, s.rng, blk[a + 1]);
        mark_stats(s, D0, next);
        break;
    }
    base_cur = std::move(cur), s.schema_in_think = in_think;
    return a;
}

int Generator::accept_constrained(Stream& s, schema::JsonSchemaConstrainer& base_cur, const float* lg, int32_t& next) {
    const size_t V = m_.dims().vocab;
    const std::vector<int32_t>& blk = s.blk;
    if (s.forcing) {
        schema::JsonSchemaConstrainer cur = base_cur;
        bool in_think = s.schema_in_think;
        const int a = static_cast<int>(blk.size()) - 1;
        TentativeTokens tent(s.hist, s.smp.shaped());
        for (int i = 0; i <= a; i++) advance_schema(cur, in_think, blk[i]);
        for (int i = 1; i <= a; i++) tent.add(blk[i]);
        const float* row = shaped_row(s, lg + static_cast<size_t>(a) * V, V);
        if (!s.forced.empty())
            next = s.forced.front(), s.forced.pop_front();
        else if (in_think)
            next = s.greedy ? argmax(row, V) : sample(make_dist(row, V, s.smp), s.rng);
        else
            next = s.greedy ? pick_constrained_greedy(s, cur, row) : sample(make_constrained_dist(s, cur, row), s.rng);
        base_cur = std::move(cur), s.schema_in_think = in_think;
        return a;
    }
    return s.greedy ? accept_constrained_greedy(s, base_cur, lg, next)
                    : accept_constrained_sampled(s, base_cur, lg, next);
}

int Generator::accept_constrained_greedy(Stream& s, schema::JsonSchemaConstrainer& base_cur, const float* lg,
                                         int32_t& next) {
    const size_t V = m_.dims().vocab;
    const std::vector<int32_t>& blk = s.blk;
    schema::JsonSchemaConstrainer cur = base_cur;
    bool in_think = s.schema_in_think;
    const int rows = static_cast<int>(blk.size());
    TentativeTokens tent(s.hist, s.smp.shaped());
    int a = 0;
    while (true) {
        if (a > 0) tent.add(blk[a]);
        advance_schema(cur, in_think, blk[a]);
        const float* row = shaped_row(s, lg + static_cast<size_t>(a) * V, V);
        const int32_t best = in_think ? argmax(row, V) : pick_constrained_greedy(s, cur, row);
        if (a + 1 < rows && best == blk[a + 1]) {
            a++;
            if (is_stop(blk[a])) {
                next = blk[a];
                break;
            }
            continue;
        }
        next = best;
        break;
    }
    base_cur = std::move(cur), s.schema_in_think = in_think;
    return a;
}

// Greedy with penalties or logit_bias: the rows depend on the drafted tokens before them, so they are judged in order
// (no parallel scan); the same walk as the plain one, on the shaped rows
int Generator::accept_greedy_shaped(Stream& s, const float* lg, int32_t& next) {
    const size_t V = m_.dims().vocab;
    const std::vector<int32_t>& blk = s.blk;
    TentativeTokens tent(s.hist, true);
    int a = 0;
    while (true) {
        if (a > 0) tent.add(blk[a]);
        const int32_t best = argmax(shaped_row(s, lg + static_cast<size_t>(a) * V, V), V);
        if (a + 1 < static_cast<int>(blk.size()) && best == blk[a + 1]) {
            a++;
            continue;
        }
        next = best;
        return a;
    }
}

// Number of accepted drafts; next is the token after them (from the logits of the last accepted position)
int Generator::accept_drafts(Stream& s, const float* lg, int32_t& next) {
    if (s.schema_cur.has_value()) return accept_constrained(s, *s.schema_cur, lg, next);
    const size_t V = m_.dims().vocab;
    const std::vector<int32_t>& blk = s.blk;
    if (s.forcing) {
        const int a = (int)blk.size() - 1;
        TentativeTokens tent(s.hist, s.smp.shaped());
        for (int i = 1; i <= a; i++) tent.add(blk[i]);
        const float* row = shaped_row(s, lg + a * V, V);
        if (!s.forced.empty())
            next = s.forced.front(), s.forced.pop_front();
        else
            next = s.greedy ? argmax(row, V) : sample(make_dist(row, V, s.smp), s.rng);
        return a;
    }
    if (!s.greedy) return accept_sampled(s, lg, next);
    if (s.smp.shaped()) return accept_greedy_shaped(s, lg, next);
    // The rows of the block are independent: scan them all in parallel (the trace of a decode cycle showed 0.3 ms of
    // serial scans after the logits, research/measurements/2026-11-17-b1-cycle-breakdown.md), then accept in order.
    // Same tokens; only the rows that are used are reported for NaN, as before.
    const int rows = (int)blk.size();
    static const bool diag = backend::HostTrace::on() && tona::env::flag("TONA_DIAG_SCAN");
    if (diag) diag_scan(lg, rows, V);
    std::vector<ArgmaxRow> am((size_t)rows);
    backend::RegionTrace rt("scan_enter", "scan_worker_start", "scan_first_done", "scan_exit", rows);
    rt.enter();
    cpu::parallel_for(rows, [&](int64_t r) {
        rt.row_begin(static_cast<int>(r));
        am[(size_t)r] = argmax_scan(lg + (size_t)r * V, V);
        rt.row_end(static_cast<int>(r));
    });
    rt.leave();
    auto take = [&](int r) {
        if (am[(size_t)r].nan) tona::nan::report("greedy argmax", am[(size_t)r].nan);
        return am[(size_t)r].best;
    };
    int a = 0;
    while (a + 1 < rows && take(a) == blk[a + 1]) a++;
    next = take(a);
    return a;
}

void Generator::log_pass(const Stream& s, int a, double ms_fw) const {
    FILE* dl = draft_log();
    if (s.forcing || !dl || s.from_sfx) return;
    const std::vector<int32_t>& blk = s.blk;
    if (!dfl_) {
        std::fprintf(dl, "%d %d %.2f %.2f %d\n", (int)blk.size() - 1, a, ms_fw, s.ms_drf, (int)s.raw_q.size());
        std::fflush(dl);
        return;
    }
    std::fprintf(dl, "%d %d", (int)blk.size() - 1, a);
    for (int i = 0; i < n_draft_max(); i++) std::fprintf(dl, " %.4f", i < (int)s.raw_q.size() ? s.raw_q[i] : 0.0);
    std::fprintf(dl, " %.2f", ms_fw);
    for (double v : s.calib[s.greedy ? 0 : 1].params()) std::fprintf(dl, " %.3f", v);
    std::fprintf(dl, "\n");
    std::fflush(dl);
}

// Large block: after a small block with all drafts accepted (and their calibrated product >= TONA_DRAFT_ENTER_P), then
// stay as long as >= TONA_DRAFT_STAY are accepted
void Generator::update_block_size(Stream& s, int a) {
    static const int big_at = (int)tona::env::integer("TONA_DRAFT_BIG_AT", 0);
    static const int stay = (int)tona::env::integer("TONA_DRAFT_STAY", 0);
    static const double enter_p = tona::env::number("TONA_DRAFT_ENTER_P", 0);
    // TONA_DRAFT_BIG_ALWAYS: always the large block (with TONA_DRAFT_FULL like llama.cpp --spec-draft-n-max 7)
    static const bool big_always = tona::env::flag("TONA_DRAFT_BIG_ALWAYS");
    const size_t blk_size = s.blk.size();
    if (stay > 0 && !s.from_sfx) {
        double pp = 1;
        for (int i = 0; i < s.nd && i < (int)s.probs.size(); i++) pp *= s.probs[i];
        s.full = s.nd > N_SMALL ? a >= stay : a == s.nd && blk_size == (size_t)s.nd + 1 && pp >= enter_p;
    } else {
        // TONA_DRAFT_BIG_AT=k: large block after k accepted drafts (otherwise: all drafts of the pass)
        s.full = big_at > 0 ? a >= big_at : a + 1 == (int)blk_size && blk_size > 1;
    }
    if (big_always) s.full = true;
}

// One token to the client. The loop guard sees it after it is sent and ends the reply where an exactly periodic run
// reaches the bound (LoopConfig::min_span), plus the longest run of that unit in the request itself: copying a pasted
// array or table is wanted. Nothing is held back and nothing is taken back.
bool Generator::emit_token(Stream& s, int32_t t, const TokenLogprob* lp) {
    if (lp && s.smp.logprob_sink) s.smp.logprob_sink(*lp);
    if (!s.on_token(t)) return false;
    if (!loop_on_) return true;
    if (!s.loop) s.loop = std::make_unique<LoopGuard>();
    const LoopGuard::Step st = s.loop->feed(t);
    if (st.span < s.loop->config().min_span) return true;
    if (s.prompt_period != st.period) {
        const std::vector<int32_t>& all = backend_.tokens();
        s.prompt_period = st.period;
        s.prompt_span = longest_periodic_span(all.data(), std::min(s.prompt_n, all.size()), st.period);
    }
    if (st.span < s.loop->config().min_span + s.prompt_span) return true;
    loops_stopped_++, s.loop_stopped = true;
    std::fprintf(stderr, "Loop guard: a unit of %d tokens repeated for %d tokens, reply ended after %d tokens\n",
                 st.period, st.span, s.n);
    return false;
}

// Emits the accepted drafts; false if the stream ended (flagged done)
bool Generator::emit_accepted(Stream& s, int a) {
    for (int i = 1; i <= a; i++) {
        const int32_t t = s.blk[i];
        if (is_stop(t)) {
            s.why = Stop::eos, s.done = true;
            return false;
        }
        count_think(s, t);
        if (!emit_token(s, t, s.smp.logprobs >= 0 ? &s.lp.pass[static_cast<size_t>(i - 1)] : nullptr)) {
            s.why = s.loop_stopped ? Stop::loop : Stop::callback, s.done = true;
            return false;
        }
        if (s.smp.shaped()) s.hist.add(t);
        if (++s.n >= s.max_tokens) {
            s.why = Stop::length, s.done = true;
            return false;
        }
    }
    return true;
}

// Log-probabilities of the tokens this pass settles: blk[i + 1] was drawn from row i, `next` from row `a`
static void note_logprobs(Stream& s, const float* lg, size_t V, int a, int32_t next) {
    s.lp.pass.clear();
    for (int i = 0; i <= a; i++)
        s.lp.pass.push_back(token_logprob(lg + static_cast<size_t>(i) * V, V,
                                          i < a ? s.blk[static_cast<size_t>(i) + 1] : next, s.smp.logprobs));
}

// TONA_TOKEN_LOG=<file>: accepted tokens per pass (coverage of shortened heads)
static void log_token_ids(const Stream& s, int a, int32_t next) {
    static FILE* tl = tona::env::text("TONA_TOKEN_LOG") ? std::fopen(tona::env::text("TONA_TOKEN_LOG"), "a")
                                                        : nullptr;  // own stream, "a"
    if (!tl) return;
    for (int i = 1; i <= a; i++) std::fprintf(tl, "%d ", s.blk[i]);
    std::fprintf(tl, "%d\n", next), std::fflush(tl);
}

namespace {

struct SchemaSnap {
    std::optional<schema::JsonSchemaConstrainer> cur;
    bool in_think = false;
    bool saved = false;
};

SchemaSnap save_schema_snap(const Stream& s) {
    if (!s.schema_cur.has_value() || s.forcing || (s.think_left < 0 && s.think_carry < 0)) return {};
    return {s.schema_cur, s.schema_in_think, true};
}

template <typename Advance>
void restore_schema_if_cut(Stream& s, SchemaSnap& snap, int a, int accepted, Advance&& advance) {
    if (!snap.saved || a >= accepted) return;
    s.schema_cur = std::move(snap.cur);
    s.schema_in_think = snap.in_think;
    for (int i = 0; i <= a; i++) advance(s.blk[static_cast<size_t>(i)]);
}

}  // namespace

void Generator::post(Stream& s, const float* lg, double ms_fw) {
    SchemaSnap snap = save_schema_snap(s);
    int32_t next = 0;
    const int accepted = accept_drafts(s, lg, next);
    int a = accepted;
    cut_at_think_budget(s, a, next);
    restore_schema_if_cut(s, snap, a, accepted,
                          [this, &s](int32_t tok) { advance_schema(*s.schema_cur, s.schema_in_think, tok); });
    const int drafted = (int)s.blk.size() - 1;
    log_pass(s, accepted, ms_fw);
    if (s.wm)
        for (int i = 0; i <= a; i++) s.wm_base.advance(wm_tables_, s.blk[i]);
    if (!s.from_sfx && !s.forcing)
        (dfl_ ? s.calib : s.mcal)[s.greedy ? 0 : 1].observe(s.raw_q.data(), drafted, accepted);
    backend_.commit(a + 1);
    if (s.gate_on)
        s.gate.observe(a + 1,
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s.gate_t0).count());
    s.gate_on = false;
    s.prev_n = (int)s.blk.size(), s.prev_e = a + 1;
    log_token_ids(s, a, next);
    update_block_size(s, accepted);
    pending() = dfl_ ? a + 1 : 0;
    if (!s.forcing) passes_++, gen_tokens_ += a + 1, s.passes++, s.gen_tokens += a + 1;
    if (s.from_sfx) sfx_passes_++, sfx_tokens_ += a + 1, s.sfx_passes++, s.sfx_tokens += a + 1;
    if (s.smp.logprobs >= 0) note_logprobs(s, lg, m_.dims().vocab, a, next);
    if (emit_accepted(s, a)) {
        s.last = next;
        if (s.smp.logprobs >= 0) s.lp.last = s.lp.pass.back();
    }
}

}  // namespace tona::server
