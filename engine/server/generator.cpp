// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/generator.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string_view>
#include <tuple>

#include "base/progress.h"
#include "core/host_trace.h"
#include "core/memory/budget.h"
#include "core/option_probs.h"
#include "models/chat/chat_format.h"
#include "models/nemotron_h/dflash.h"
#include "server/cache/keep_check.h"
#include "server/generator_env.h"
#include "watermark/detect.h"

namespace tona::server {

namespace {

// TONA_TOKEN_LOG: per request "P" and the tokens of the context, then per pass the accepted ones
void log_prompt_tokens(const std::vector<int32_t>& tokens) {
    const char* f = tona::env::text("TONA_TOKEN_LOG");
    if (!f) return;
    static FILE* tp = std::fopen(f, "a");
    if (!tp) return;
    std::fprintf(tp, "P");
    for (int32_t t : tokens) std::fprintf(tp, " %d", t);
    std::fprintf(tp, "\n"), std::fflush(tp);
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

Generator::Generator(const ModelBase& m, backend::Backend& be, ref::DFlash* dfl, const Tokenizer& tok,
                     const ChatFormat& chat)
    : m_(m), backend_(be), dfl_(dfl), tok_(tok), max_ctx_(be.max_ctx()), last_logits_(m.dims().vocab) {
    init_stop_tokens(tok, chat);
    read_env();
    reset_calib();
    ram_gb_ = backend::prompt_ram_gb();
    im_start_ = tok.find(std::string(chat.turn_start()));
    for (const std::string_view open : chat.message_openers())
        if (const int32_t id = tok.find(std::string(open)); id >= 0) seams_.openers.push_back(id);
    seams_.answer_opener = !chat.answer_opener().empty() && tok.find(std::string(chat.answer_opener())) >= 0;
    seams_.closing = chat.closing_tokens();
    wm_tables_ = watermark::gate_tables(tok);
    init_fingerprint();
    pass_cost_.bind_cache({fingerprint_, backend_.info().name, default_pass_cost_build_id()});
    pass_cost_.load_cache();
    if (!disk_dir_.empty()) progress::begin("Checkpoints from the SSD"), disk_scan();
}

// Start values of Stream::think_left and think_carry. A budget on a format whose model opens thinking itself, without
// the prompt opening the block (TONA_THINK_RESERVE), counts from the model's open token, so an answer that never thinks
// is not cut.
static std::pair<int, int> think_counters(int budget, bool wait_for_open) {
    return budget >= 0 && wait_for_open ? std::pair{-1, budget} : std::pair{budget, -1};
}

Generator::~Generator() { pass_cost_.save_cache_if_dirty(); }

void Generator::init_stop_tokens(const Tokenizer& tok, const ChatFormat& chat) {
    for (const std::string_view t : chat.stop_texts())
        if (const int32_t id = tok.find(std::string(t)); id >= 0) stops_.push_back(id);
    if (tok.eos() >= 0 && std::find(stops_.begin(), stops_.end(), tok.eos()) == stops_.end())
        stops_.push_back(tok.eos());
    // Closing text when the thinking budget is reached; TONA_THINK_FORCE_MSG=0: only the end of the block, without the
    // sentence that asks the model to answer now (the format's own text, e.g. server/chat_qwen3_render.cpp)
    think_end_ = tok.find(std::string(chat.think_end()));
    think_open_ = chat.think_open().empty() ? -1 : tok.find(std::string(chat.think_open()));
    think_force_ = tok.encode(chat.think_close(tona::env::integer("TONA_THINK_FORCE_MSG", 1) != 0));
    if (const std::string_view suf = chat.ephemeral_suffix(); !suf.empty()) ephemeral_suffix_ = tok.encode(suf, true);
}

void Generator::read_env() {
    sfx_min_ = (int)tona::env::integer("TONA_SUFFIX_MIN", sfx_min_);
    if (const char* lg = tona::env::text("TONA_LOOP_GUARD")) loop_on_ = std::string_view(lg) != "off";
    const backend::PassCosts* c = backend_.pass_costs();
    pass_cost_.configure(c, backend::deterministic());
    if (c) {
        serial_multi_ = c->serial_multi;
        gate_ = c->dflash_gate;
    }
    gate_ = tona::env::integer("TONA_DRAFT_GATE", gate_ ? 1 : 0) != 0;
    if (tona::env::text("TONA_MTP_STEP_MS"))
        pass_cost_.pin_mtp_step(tona::env::number("TONA_MTP_STEP_MS", pass_cost_.mtp_step_ms()));
    if (tona::env::text("TONA_MTP_FILL_MS"))
        pass_cost_.pin_mtp_fill(tona::env::number("TONA_MTP_FILL_MS", pass_cost_.mtp_fill_ms()));
    if (tona::env::text("TONA_DFLASH_DRF_MS"))
        pass_cost_.pin_dflash_draft(tona::env::number("TONA_DFLASH_DRF_MS", pass_cost_.dflash_draft_ms()));
    pf_min_ = (int)tona::env::integer("TONA_PREFILL_MIN", pf_min_);
    pf_slice_ = (int)tona::env::integer("TONA_PREFILL_SLICE", pf_slice_);
    // One window for both sides: the others decode this long between slices, and a slice takes about as long
    slice_budget_ms_ = tona::env::number("TONA_PREFILL_YIELD_MS", slice_budget_ms_);
    slots_ = (int)std::max<int64_t>(1, tona::env::integer("TONA_PROMPT_SLOTS", slots_));
    if (const char* e = tona::env::text("TONA_PROMPT_CACHE")) disk_dir_ = e;
    disk_gb_ = tona::env::number("TONA_PROMPT_CACHE_GB", disk_gb_);
}

// Start values of the calibration (w, b_0 ... b_6), fitted offline on 14 prompts that are not in the benchmark (11
// code, 3 text, 300 tokens each): greedy 3,148 and sampling 1,769 observations; mean log-likelihood greedy -0.291 ->
// -0.269, sampling -0.468 -> -0.369 against the raw q (research/measurements/2026-10-25-width-8.md)
void Generator::reset_calib() {
    mcal_[0] = mcal_[1] = spec::DraftCalib<7>();
    if (dfl_ && dfl_->has_lilicorr()) {
        calib_[0] = calib_[1] = spec::DraftCalib<7>();
        return;
    }
    calib_[0] = spec::DraftCalib<7>({0.758, 0.065, -0.253, -0.522, -0.023, -0.533, -0.808, -1.099});
    static const bool dfl_sample = tona::env::integer("TONA_DFLASH_SAMPLE", 1) != 0;
    calib_[1] = (dfl_sample && dfl_ && !dfl_->has_dspark())
                    ? spec::DraftCalib<7>()
                    : spec::DraftCalib<7>({0.582, -0.694, -0.436, -0.552, 0.203, -0.178, -0.054, -0.141});
}

Stop Generator::generate(int max_tokens, const std::function<bool(int32_t)>& on_token, const Sampling& smp) {
    auto s = begin(max_tokens, on_token, smp);
    while (!s->done) advance({s.get()});
    return s->why;
}

int32_t Generator::init_stream_first_token(Stream& s) {
    const size_t V = m_.dims().vocab;
    if (!s.smp.option_tokens.empty() && s.smp.option_out)
        *s.smp.option_out = tona::backend::option_softmax(last_logits_.data(), V, s.smp.option_tokens);
    if (s.smp.schema) {
        ensure_schema_vocab();
        s.schema_cur.emplace(s.smp.schema);
        s.schema_in_think = s.smp.start_in_think && think_end_ >= 0;
        if (!s.schema_in_think && !s.smp.schema_prefill.empty()) s.schema_cur->advance(s.smp.schema_prefill);
    }
    const float* row = shaped_row(s, last_logits_.data(), V);
    if (s.schema_cur && !s.schema_in_think)
        return s.greedy ? pick_constrained_greedy(s, *s.schema_cur, row)
                        : sample(make_constrained_dist(s, *s.schema_cur, row), s.rng);
    return s.greedy ? argmax(row, V) : sample(make_dist(row, V, s.smp), s.rng);
}

std::unique_ptr<Stream> Generator::begin(int max_tokens, std::function<bool(int32_t)> on_token, const Sampling& smp,
                                         double weight) {
    auto sp = std::make_unique<Stream>();
    Stream& s = *sp;
    s.slot = backend_.slot(), s.max_tokens = max_tokens, s.on_token = std::move(on_token), s.smp = smp,
    s.weight = weight;
    s.greedy = smp.temperature <= 0;
    // Sampling with MTP: the draft is drawn from q (logits of the MTP head, same temperature, top_k, top_p) and
    // verified with min(1, p/q), otherwise the residual. Greedily drawn drafts (q = 1) get through only with p(draft),
    // sum min(p, q) is larger. TONA_MTP_SAMPLE=0: greedy draft as before
    static const bool mtp_sample = tona::env::integer("TONA_MTP_SAMPLE", 1) != 0;
    s.qs = !s.greedy && mtp_sample && !dfl_;
    if (!dfl_ && backend_.has_mtp()) backend_.mtp_keep_logits(s.qs);
    s.rng.seed(smp.seed ? smp.seed : std::random_device{}());
    // Text mark: sampled prose only. The first token has no context and is drawn as before.
    s.wm = smp.mark && !s.greedy;
    s.wm_base.in_think = smp.start_in_think;
    if (smp.shaped()) s.hist.start(smp, m_.dims().vocab, backend_.tokens());
    s.last = init_stream_first_token(s);
    if (smp.logprobs >= 0) s.lp.last = token_logprob(last_logits_.data(), m_.dims().vocab, s.last, smp.logprobs);
    // Thinking budget: count tokens in the <think> block; when it runs out, think_force_ follows in passes of at most
    // n_draft + 1 tokens. The check is per accepted token and cut_at_think_budget ends a block where the budget runs
    // out (in SGLang drafts slipped past the logit processor: budget 200, ~1400 tokens, SGLang issue 25536)
    std::tie(s.think_left, s.think_carry) =
        think_counters(think_end_ >= 0 ? smp.think_budget : -1, !smp.start_in_think && think_open_ >= 0);
    if (FILE* dl = draft_log()) std::fprintf(dl, "R\n"), std::fflush(dl);
    log_prompt_tokens(backend_.tokens());
    s.prompt_n = backend_.tokens().size();
    if (!calib_keep() && !backend::deterministic()) {
        reset_calib();
        probe_ = 0;
        full_ = true;
    }
    for (int i = 0; i < 2; i++) s.calib[i] = calib_[i], s.mcal[i] = mcal_[i];
    s.probe = probe_, s.full = full_;
    return sp;
}

// Emits last and checks the stop conditions; false: the stream is done
bool Generator::pre(Stream& s) {
    if (is_stop(s.last)) {
        s.why = Stop::eos;
        return false;
    }
    count_think(s, s.last);
    if (!emit_token(s, s.last, s.smp.logprobs >= 0 ? &s.lp.last : nullptr)) {
        s.why = s.loop_stopped ? Stop::loop : Stop::callback;
        return false;
    }
    if (s.smp.shaped()) s.hist.add(s.last);
    if (++s.n >= s.max_tokens) return false;
    // Context: the draft block (up to n_draft + 1) must still fit
    if (backend_.pos() + n_draft_max() + 1 >= max_ctx_) return false;
    // A KV that grows in steps gets the room for the block here, between passes: none left ends the answer (length)
    return backend_.kv_reserve(backend_.pos() + n_draft_max() + 1);
}

// Catches the drafter up while the features (for MTP: h) of the last pass are still there
void Generator::finish(Stream& s) {
    s.done = true;
    if (s.wm_n)
        std::fprintf(stderr, "wm_stats mark=%d n=%d marked=%d nll=%.6f entropy=%.6f\n", s.wm ? 1 : 0, s.wm_n,
                     s.wm_marked, s.wm_nll / s.wm_n, s.wm_ent / s.wm_n);
    catch_up_drafter();
    if (calib_keep() || backend::deterministic()) {
        for (int i = 0; i < 2; i++) calib_[i] = s.calib[i], mcal_[i] = s.mcal[i];
        probe_ = s.probe, full_ = s.full;
    }
}

// What the other conversations bring into the pass: those drafted already with their block and expected tokens, the
// rest as in their last pass
void Generator::others_expectation(const std::vector<Stream*>& go, size_t i, int& n_o, double& e_o) const {
    n_o = 0, e_o = 0;
    for (size_t j = 0; j < go.size(); j++) {
        if (j == i) continue;
        if (j > i) {
            n_o += go[j]->prev_n, e_o += go[j]->weight * go[j]->prev_e;
            continue;
        }
        double e = 1, run = 1;
        for (size_t k = 0; k + 1 < go[j]->blk.size() && k < go[j]->pc.size(); k++) run *= go[j]->pc[k], e += run;
        n_o += (int)go[j]->blk.size(), e_o += go[j]->weight * (go[j]->pc.empty() ? (double)go[j]->blk.size() : e);
    }
}

// Cuts a fixed block to its share; cut-off tokens of the thinking close stay in the queue
void Generator::trim_fixed_block(Stream& s, int cap) {
    if (s.forcing) s.forced.insert(s.forced.begin(), s.blk.begin() + cap, s.blk.end());
    s.blk.resize(cap);
    if (s.qd.size() > s.blk.size() - 1) s.qd.resize(s.blk.size() - 1);
}

// Steps of all MTP chains still running, in one MTP pass (bit-exact to one pass each)
void Generator::run_chains(const std::vector<Stream*>& chains, size_t n_go, int cap,
                           std::chrono::steady_clock::time_point t_start) {
    std::vector<Stream*> on;
    for (Stream* s : chains)
        if (chain_push(*s)) on.push_back(s);
    while (!on.empty()) {
        std::vector<int> sl;
        std::vector<int32_t> tk;
        std::vector<backend::MtpPick> pk(on.size());
        for (Stream* s : on) sl.push_back(s->slot), tk.push_back(s->blk.back());
        const double t_step = clock_ms();
        backend_.mtp_step_multi(sl.data(), tk.data(), (int)on.size(), pk.data());
        pass_cost_.observe_mtp_step(clock_ms() - t_step);
        std::vector<Stream*> next;
        for (size_t i = 0; i < on.size(); i++) {
            backend_.use_slot(on[i]->slot);
            on[i]->ch_pk = pk[i];
            chain_draw(*on[i]);
            if (chain_push(*on[i])) next.push_back(on[i]);
        }
        on = std::move(next);
    }
    // Drafting time in equal parts (log)
    const double ms = ms_since(t_start);
    for (Stream* s : chains) {
        chain_end(*s);
        s->ms_drf = ms / (double)n_go;
        if (s->fixed && (int)s->blk.size() > cap) trim_fixed_block(*s, cap);  // probe: cut to the share
    }
}

// One forward pass over the blocks of all streams, then verify each
void Generator::forward_and_verify(const std::vector<Stream*>& go) {
    const size_t V = m_.dims().vocab;
    const double t_fw = clock_ms();
    if (go.size() == 1) {
        backend_.use_slot(go[0]->slot);
        const int width = (int)go[0]->blk.size();
        const int64_t depth = backend_.pos();
        const float* lg = backend_.forward(go[0]->blk.data(), width);
        const double ms_fw = clock_ms() - t_fw;
        pass_cost_.observe_pass(width, 1, depth, ms_fw);
        pass_cost_.maybe_save_cache();
        post(*go[0], lg, ms_fw);
        return;
    }
    std::vector<int> slots, n;
    std::vector<int32_t> tok;
    int total_toks = 0;
    int64_t sum_depth = 0;
    for (Stream* s : go) {
        slots.push_back(s->slot), n.push_back((int)s->blk.size());
        tok.insert(tok.end(), s->blk.begin(), s->blk.end());
        total_toks += (int)s->blk.size();
        sum_depth += s->ch_depth;
    }
    const float* lg = backend_.forward_multi(slots.data(), n.data(), (int)go.size(), tok.data());
    const double ms_fw = clock_ms() - t_fw;
    if (!serial_multi_) {
        pass_cost_.observe_pass(total_toks, (int)go.size(), sum_depth / (int64_t)go.size(), ms_fw);
        pass_cost_.maybe_save_cache();
    }
    size_t row = 0;
    for (Stream* s : go) {
        backend_.use_slot(s->slot);
        post(*s, lg + row * V, ms_fw);
        row += s->blk.size();
    }
}

// Starts the pass: pre() each stream, those that go on are returned
std::vector<Stream*> Generator::begin_pass(const std::vector<Stream*>& live) {
    std::vector<Stream*> go;
    for (Stream* s : live) {
        if (s->done) continue;
        backend_.use_slot(s->slot);
        if (pre(*s))
            go.push_back(s);
        else
            finish(*s);
    }
    return go;
}

// Drafts the block of every stream; streams that only began an MTP chain are returned. share: slots share one BMAX
// pass (reference megakernel); when false (one stream or serial_multi_), each slot plans its own width up to BMAX.
std::vector<Stream*> Generator::draft_all(const std::vector<Stream*>& go, int cap, bool share) {
    std::vector<Stream*> chains;
    int64_t sum_depth = 0;
    for (Stream* s : go) {
        backend_.use_slot(s->slot);
        s->ch_depth = backend_.pos();
        s->ch_slots = share ? (int)go.size() : 1;
        sum_depth += s->ch_depth;
    }
    const int64_t avg_depth = go.empty() ? 0 : sum_depth / (int64_t)go.size();
    if (share)
        for (Stream* s : go) s->ch_depth = avg_depth;
    for (size_t i = 0; i < go.size(); i++) {
        Stream* s = go[i];
        int n_o = 0;
        double e_o = 0;
        if (share) others_expectation(go, i, n_o, e_o);
        backend_.use_slot(s->slot);
        // Several conversations with MTP in a shared pass: begin the chains first, take the steps together later
        if (!draft(*s, n_draft_max() + 1, share, share ? std::min(n_o, backend::BMAX - 1) : 0, e_o,
                   share && mtp_multi_ && !dfl_)) {
            chains.push_back(s);
            continue;
        }
        if (share && s->fixed && (int)s->blk.size() > cap) trim_fixed_block(*s, cap);
    }
    return chains;
}

void Generator::advance(const std::vector<Stream*>& live) {
    backend::HostTrace::mark("cycle_begin");
    const std::vector<Stream*> go = begin_pass(live);
    if (go.empty()) return;
    const bool share = go.size() > 1 && !serial_multi_;
    // Fixed blocks get at most an equal share per conversation; allocate shares out the MTP chains
    const int cap = share ? std::max(1, backend::BMAX / (int)go.size()) : n_draft_max() + 1;
    const auto t_chain = std::chrono::steady_clock::now();
    const std::vector<Stream*> chains = draft_all(go, cap, share);
    if (!chains.empty()) run_chains(chains, go.size(), cap, t_chain);
    backend::HostTrace::mark("drafted");
    if (share) allocate(go);
    forward_and_verify(go);
    backend::HostTrace::mark("verified");
    for (Stream* s : go)
        if (s->done) backend_.use_slot(s->slot), finish(*s);
    backend::HostTrace::mark("cycle_end");
}

// The slot a request takes: the longest start, then a slot with nothing worth keeping, an empty or unused one, then
// the longest unused conversation; -1: all are busy. Leaves some slot current and changes nothing else (displace.cpp
// asks before it commits to it).
int Generator::choose_slot(const std::vector<int32_t>& prompt, const std::vector<int>& busy) {
    int best = -1;
    std::tuple<size_t, int, uint64_t> key{};
    auto prefix = [&](const std::vector<int32_t>& p) {
        return !p.empty() && p.size() <= prompt.size() && std::equal(p.begin(), p.end(), prompt.begin()) ? p.size() : 0;
    };
    for (int s = 0; s < backend_.seqs(); s++) {
        if (std::find(busy.begin(), busy.end(), s) != busy.end() || avail_.failed(s)) continue;
        size_t len = 0;
        int rank = 2;  // unused: starting it costs memory
        if (backend_.slot_active(s)) {
            backend_.use_slot(s);
            len = std::max(prefix(backend_.tokens()), backend_.has_state() ? prefix(backend_.snap_tokens()) : 0);
            // 2: nothing in it, 3: nothing worth keeping, 1: a conversation
            const bool spare =
                KeepRule::spare(*this) && backend_.kv_fits(s, (int64_t)prompt.size() + n_draft_max() + 1);
            rank = backend_.pos() == 0 && !backend_.has_state() ? 2 : spare ? 3 : 1;
        }
        // longest start, then a slot that holds a finished side request (a title must not start one more sequence),
        // then an empty or unused one, then the longest unused conversation
        const std::tuple<size_t, int, uint64_t> k{len, rank, ~slot_used_[s]};
        if (best < 0 || k > key) best = s, key = k;
    }
    return best;
}

void Generator::select_slot(const std::vector<int32_t>& prompt, const std::vector<int>& busy) {
    if (busy.empty()) avail_.retry_all();
    int best = choose_slot(prompt, busy);
    while (best >= 0 && !avail_.activate(backend_, best)) best = choose_slot(prompt, busy);
    if (best < 0 && avail_.any_failed(backend_.seqs())) throw SlotUnavailable();
    if (best < 0) throw std::runtime_error("no free slot");
    // A background job takes this slot only when the conversation in it survives (cache/keep_check.cpp)
    size_t held_tokens = 0;
    if (std::string why; background_ && !KeepRule::keeps(*this, best, prompt, held_tokens, why))
        throw BackgroundHeld(why, held_tokens, best);
    slot_used_[best] = ++clock_;
    chat.adopt(best);
    // Before the request starts: the prompt and the first block must fit into the KV the backend can still allocate
    const int64_t need = (int64_t)prompt.size() + n_draft_max() + 1;
    if (!backend_.kv_reserve(need) && !reserve_after_blocker(need, best, busy))
        throw std::runtime_error(
            std::format("prompt of {} tokens: no memory left for the KV of {} positions (context {})", prompt.size(),
                        need, max_ctx_));
}

// The rows the prompt needs are held by the other conversation: an idle one is dropped, one that is answering makes the
// request wait
bool Generator::reserve_after_blocker(int64_t need, int slot, const std::vector<int>& busy) {
    const int v = backend_.kv_blocker();
    if (v < 0 || v == slot) return false;
    if (std::find(busy.begin(), busy.end(), v) != busy.end())
        throw RoomBusy(std::format("the rows for {} positions are held by the conversation on slot {}", need, v));
    if (background_) {
        size_t held_tokens = 0;
        if (std::string why; !KeepRule::keeps(*this, v, {}, held_tokens, why))
            throw BackgroundHeld(why, held_tokens, v);
    }
    drop_idle(v);
    backend_.use_slot(slot);
    return backend_.kv_reserve(need);
}

bool Generator::resume_fits(const ParkedSnap& in, const std::vector<int>& busy) {
    if (in.empty()) return true;  // resume_stream reports that itself
    const int slot = pick_resume_slot(busy);
    return slot < 0 || backend_.kv_fits(slot, in.pos + n_draft_max() + 1);
}

bool Generator::context_full(const Stream& s) {
    backend_.use_slot(s.slot);
    return backend_.pos() + n_draft_max() + 1 >= max_ctx_;
}

int Generator::room_blocker(Stream& s) {
    backend_.use_slot(s.slot);
    if (backend_.kv_reserve(backend_.pos() + n_draft_max() + 1)) return -1;
    return backend_.kv_blocker();
}

void Generator::drop_idle(int victim) {
    backend_.use_slot(victim);
    if (backend_.has_state() && backend_.pos() > 0) keep_current(), trim_stash();
    slot_rewinds(victim);
    if (!backend_.deactivate_slot(victim)) backend_.reset();
    pending_[static_cast<size_t>(victim)] = 0;
    snap_logits_[victim].clear();
    chat.slot[victim] = {};
}

void Generator::reset_pass_costs_for_recalibration(bool keep_current) {
    pass_cost_.reset_for_recalibration(keep_current);
}

bool Generator::apply_pass_cost_calibration(const PassCostFit& cal, bool persist) {
    return pass_cost_.apply_calibration(cal, persist);
}

void Generator::discard_running() {
    if (pending() && dfl_) backend_.draft(pending(), nullptr, 0);
    pending() = 0;
    slot_rewinds(backend_.slot());
    if (backend_.pos() > 0 || backend_.has_state()) backend_.reset();
    snap_logits().clear();
    // TONA_DETERMINISTIC carries the draft calibration, the probe counter and the block size from one request to
    // the next (finish); the warm-up must not leave its values behind, or the first request would draft other
    // widths than on a server nobody used and sampled answers (the pass structure sets the draws) would differ
    reset_calib(), probe_ = 0, full_ = true;
    passes_ = gen_tokens_ = sfx_passes_ = sfx_tokens_ = 0;
}

void Generator::slot_rewinds(int slot, bool snapshot) {
    if (!pieces_ || (slot >= 0 && pieces_->slot() != slot)) return;
    const std::vector<int32_t>& job = pieces_->tokens();
    const std::vector<int32_t>& live = backend_.tokens();
    if (snapshot && live.size() >= job.size() && std::equal(job.begin(), job.end(), live.begin())) return;
    end_pieces_job(pieces_, snapshot ? "the slot holds another conversation" : "the slot was reset or replaced");
}

}  // namespace tona::server
