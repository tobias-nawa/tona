// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Generation for the server: megakernel with speculation (greedy or sampled), prompt in passes of 4 tokens.
// Reuse across requests:
// - if the new prompt continues the accepted tokens, generation continues there;
// - otherwise the checkpoint of the previous prompt's end when the new prompt starts with it (agents resend history);
// - otherwise a conversation stashed in RAM whose prompt end the new prompt continues; the running conversation is
//   stashed first. Up to TONA_PROMPT_SLOTS conversations (default 16 including the running one; usually bounded by
//   TONA_PROMPT_RAM_GB). Eviction: never fetched again first, then the longest unused (Marconi 2411.19379);
// - otherwise from scratch (the running conversation is stashed).
// Intermediate checkpoint: if at least 4,096 tokens would have to be computed before the start of the last message, a
// checkpoint is stashed there. With TONA_PROMPT_CACHE=<dir> checkpoints also go to the SSD and survive a restart
// (TONA_PROMPT_CACHE_GB, default 16; the oldest drop out).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "base/env.h"
#include "core/backend.h"
#include "core/memory/priority.h"
#include "core/spec/cycle_gate.h"
#include "core/spec/draft_calib.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_base.h"
#include "models/nemotron_h/dflash.h"
#include "server/cache/chat_slots.h"
#include "server/cache/checkpoint_policy.h"
#include "server/cache/displace_mark.h"
#include "server/cache/message_seams.h"
#include "server/cache/parked_snap.h"
#include "server/cache/pieces_job.h"
#include "server/cache/prefix_store.h"
#include "server/cache/stop_save.h"
#include "server/disk_writer.h"
#include "server/run_split.h"
#include "server/sample/logit_shaping.h"
#include "server/sampling.h"
#include "server/scheduler/pass_cost_model.h"
#include "server/scheduler/prefill_info.h"
#include "server/scheduler/slot_availability.h"
#include "server/scheduler/turn_length.h"
#include "server/schema/json_schema.h"
#include "server/signals/loop_guard.h"
#include "server/suffix.h"
#include "watermark/mark.h"

namespace tona::server {
struct PrefillSession;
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

class Generator {
public:
    // dfl: DFlash2 drafter; nullptr: drafts come from the MTP head in the backend
    Generator(const ModelBase& m, backend::Backend& be, ref::DFlash* dfl, const Tokenizer& tok, const ChatFormat& chat);
    ~Generator();
    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;
    int32_t think_end_token() const { return think_end_; }       // closes a thinking block (-1: none in the vocabulary)
    bool writes_think_open() const { return think_open_ >= 0; }  // the model opens thinking itself, even when off

    // Compute the prompt to the end; afterwards the logits of the last token are ready
    // hint: token position of the first message the next Lookback batch would change (0: none), see plan_checkpoints
    PrefillInfo prefill(const std::vector<int32_t>& prompt, size_t hint = 0);
    // Incremental chunked prefill (#3): prepares a session on a free slot, steps one bounded chunk at a time, and
    // preserves bit-identical chunk/checkpoint boundaries with prefill().
    PrefillSession begin_prefill(const std::vector<int32_t>& prompt, const std::vector<int>& busy, size_t hint = 0);
    double step_prefill(PrefillSession& s, double budget_ms);
    void finish_prefill_to_logits(const PrefillSession& s);
    void abort_prefill(PrefillSession& s, bool recover = false);
    bool stash_prefill_progress(PrefillSession& s);
    // Warm-up (max_tokens 0): the same, but nothing is generated. Checkpoints at the head and at the end of the prompt
    // go to the SSD. stop is asked at every slice boundary; true ends the computation (a real request is waiting).
    PrefillInfo prefill_warm(const std::vector<int32_t>& prompt, std::function<bool()> stop);
    // Up to max_tokens tokens, on_token(id) for each; false ends. End tokens are not reported.
    Stop generate(int max_tokens, const std::function<bool(int32_t)>& on_token, const Sampling& smp = {});
    // The same in steps, for several conversations: begin right after prefill (same slot), then advance over all
    // running streams; the drafts of all are verified in one pass (at most BMAX tokens).
    std::unique_ptr<Stream> begin(int max_tokens, std::function<bool(int32_t)> on_token, const Sampling& smp = {},
                                  double weight = 1);
    void advance(const std::vector<Stream*>& live);
    // Pick and activate a free slot with the longest matching start (the request is in chat.next first)
    void select_slot(const std::vector<int32_t>& prompt, const std::vector<int>& busy);
    void set_background(bool b) { background_ = b; }  // select_slot: no slot whose conversation it would cost
    // Between passes: the slot whose rows keep the stream's next block from fitting (backend::Backend::kv_blocker),
    // else -1 (it fits, or nothing can make room)
    int room_blocker(Stream& s);
    // An idle conversation (no stream) gives its rows up; its prefix stays in the stash where that fits
    void drop_idle(int slot);
    bool reserve_after_blocker(int64_t need, int slot, const std::vector<int>& busy);
    // Park a stream between passes (state to RAM or SSD, slot released; false: it stays), and resume it on a free slot
    bool park_stream(Stream& s, ParkedSnap& out);
    bool resume_stream(Stream& s, ParkedSnap& in, const std::vector<int>& busy);
    // Read-only: would resume_stream find the rows for the next pass of this snapshot on the slot it would pick?
    bool resume_fits(const ParkedSnap& in, const std::vector<int>& busy);
    // The stream has no position left for another pass: its context, not the memory, ends the answer
    bool context_full(const Stream& s);
    // Time of the last parks and resumes (the turn of a conversation follows it, scheduler/turn_length.h)
    const SwitchMeter& switch_meter() const { return switch_meter_; }
    SwitchMeter& switch_meter() { return switch_meter_; }
    int seqs() const { return avail_.usable(backend_.seqs()); }  // slots with storage or able to get it
    void use_slot(int s) { backend_.use_slot(s); }
    void restore_slot(int slot) noexcept;              // for scope guards: use_slot can throw, a destructor must not
    bool idle_tick() { return backend_.vram_tick(); }  // engine thread, no request running
    // Short VRAM: stash the least recently used idle conversation (not in busy) to RAM and free its slot
    bool park_idle_if_requested(const std::vector<int>& busy);
    int idle_parks() const { return idle_parks_.load(); }  // conversations parked this way since the start
    ChatSlots chat;                                        // whose conversation each slot holds
    // A deleted chat (or all): its stash entries, idle slots and files go; the slots in `busy` end first
    ForgetCounts forget(uint64_t tag, bool all, const std::vector<int>& busy);
    // Sliced prefill: with yield set, long prompts are computed in slices (about slice_budget_ms_, server/run_split.h;
    // TONA_PREFILL_SLICE > 0 fixes the tokens per slice) and yield(ms) runs between them, so other conversations keep
    // running (0: own window); afterwards the same slot is active
    void set_yield(std::function<void(double)> f) { yield_ = std::move(f); }
    void set_others_wait(std::function<bool()> f) { others_wait_ = std::move(f); }
    void halt() { halting_.store(true, std::memory_order_release); }  // Engine::halt: a write on its thread ends
    // The checkpoint file over many calls: one piece per pump, many if `idle`; a file a request waits for always goes
    // on
    bool pieces_open() const { return pieces_ != nullptr; }
    enum class Displace { Go, Wait };
    Displace wait_for_displacement(const std::vector<int32_t>& prompt, const std::vector<int>& busy);
    void pieces_pump(bool idle);
    // A reset, unstash, recovery or other restore point of `slot` (all if < 0) ends its job first; a `snapshot` of the
    // same conversation, further on, does not
    void slot_rewinds(int slot, bool snapshot = false);
    std::function<void(double)> take_yield() { return std::exchange(yield_, nullptr); }
    void set_slice_budget(double ms) { slice_budget_ms_ = ms; }
    double slice_budget_ms() const { return slice_budget_ms_; }
    // Clock of the slices in ms; tests replace it, the default is the steady clock
    void set_slice_clock(std::function<double()> f) { slice_clock_ = std::move(f); }
    // Minimum tokens per slice (one kernel chunk, or TONA_PREFILL_SLICE when fixed)
    size_t slice_floor() const;
    // Lower-bound estimate of uncached tokens for prompt, without switching slots (used at slice boundaries); `images`
    // are the tags of the prompt's image spans
    size_t estimated_new_tokens(const std::vector<int32_t>& prompt, const std::vector<int>& busy,
                                const std::vector<backend::ImageTag>& images = {}) const;
    // Image tags of the prompt the next prefill computes (empty: text only). A cached state serves the prompt only if
    // it holds the same digests: equal virtual token ids are a 30-bit hash prefix and can be forced to collide.
    void set_prompt_images(std::vector<backend::ImageTag> tags) { want_images_ = std::move(tags); }
    int64_t max_ctx() const { return max_ctx_; }
    // Positions at full speed (the rest of max_ctx is in pinned RAM); the whole context when the backend does not split
    int64_t kv_fast_ctx() const {
        const int64_t f = backend_.info().kv_fast_ctx;
        return f < 0 ? max_ctx_ : std::min(f, max_ctx_);
    }
    // Forget the running conversation without stashing it (the warm-up after the load): position 0, nothing in the
    // prompt cache, the drafter fed. The next prompt starts from scratch like on a server nobody used yet.
    void discard_running();
    // The draft state that TONA_DETERMINISTIC carries from request to request: probe counter, block size flag and what
    // the calibrations predict (for the test that the warm-up leaves a fresh generator's values)
    std::array<double, 6> draft_state() const {
        return {static_cast<double>(probe_), full_ ? 1.0 : 0.0,        calib_[0].predict(0.5, 0),
                calib_[1].predict(0.5, 3),   mcal_[0].predict(0.5, 0), mcal_[1].predict(0.5, 2)};
    }
    // After an exception: reset the megakernel; the next prefill computes from scratch
    void recover() {
        pending() = 0;
        slot_rewinds(-1);
        backend_.recover();
    }
    double tokens_per_pass() const { return passes_ ? (double)gen_tokens_ / passes_ : 0; }
    // Counters since start: passes, generated tokens, passes with a draft from the history and their tokens
    int64_t passes() const { return passes_; }
    int64_t gen_tokens() const { return gen_tokens_; }
    int64_t suffix_passes() const { return sfx_passes_; }
    int64_t suffix_tokens() const { return sfx_tokens_; }
    int64_t loops_stopped() const { return loops_stopped_; }
    const char* loop_mode() const { return loop_on_ ? "act" : "off"; }
    const backend::Backend& backend() const { return backend_; }  // for /status, only from the engine thread
    backend::Backend& backend() { return backend_; }
    int stashed() const { return (int)stash_.size(); }
    // Drops all evictable RAM prompt checkpoints under OS memory pressure; returns (entries dropped, bytes freed).
    std::pair<size_t, size_t> evict_stash();
    int on_disk() const { return (int)disk_writer_.count(); }
    // Thread-safe snapshot of RAM prompt-cache deduplication stats (safe from /status).
    StashStats stash_stats() const;
    // Current intermediate-checkpoint thresholds derived from measured prefill rate and stash time.
    CheckpointThresholds checkpoint_thresholds() const { return ckpt_policy_.thresholds(backend::deterministic()); }
    const CheckpointPolicy& checkpoint_policy() const { return ckpt_policy_; }
    // Online pass-cost model t(width, slots, depth) and idle recalibration hooks (#174, #181).
    const PassCostModel& pass_cost_model() const { return pass_cost_; }
    void set_pass_cost_observing(bool observing) { pass_cost_.set_observing(observing); }
    void reset_pass_costs_for_recalibration(bool keep_current = true);
    bool apply_pass_cost_calibration(const PassCostFit& cal, bool persist = true);
    void flush_disk() { disk_writer_.flush(); }
    StopSaved persist_on_stop(const StopSaveLimits& lim);  // at a stop, engine thread ended (prefill_warm.cpp)
    friend struct StopSaver;

private:
    // One stashed conversation (RAM)
    struct Stashed {
        SharedSnap snap;
        std::vector<float> logits;
        uint64_t used = 0;
        bool ckpt = false;  // checkpoint (start of the last message or before the fixed end)
        bool tail = false;  // checkpoint before the fixed end: a longer one that continues it replaces it
        bool hint = false;  // checkpoint where the next Lookback batch changes the prompt: the next hint replaces it
        int hits = 0;       // times fetched; an end that continues an older one inherits its count
        ChatMark mark;      // the chats whose text it holds
        const std::vector<int32_t>& tokens() const { return snap.local.tokens; }
        const std::vector<backend::ImageTag>& images() const { return snap.local.image_tags; }
    };
    // Where a new prompt continues from: pick -1 scratch, 0 running tokens, 1 checkpoint, 2 stash, 3 mapped file
    struct Source {
        int pick = -1;
        size_t stash = 0, len = 0;
        std::shared_ptr<MappedLoad> mapped;  // pick 3: a file on the SSD, restored from its mapping
    };
    enum class CkKind { fork, tail, hint };
    // Positions for intermediate checkpoints (0: none)
    struct CheckpointPlan {
        size_t tail = 0, fork = 0, hint = 0;
    };
    // --- setup (generator.cpp)
    void init_stop_tokens(const Tokenizer& tok, const ChatFormat& chat);
    void read_env();
    void reset_calib();  // calibration back to the pre-fitted start values
    double clock_ms() const {
        if (slice_clock_) return slice_clock_();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // --- prompt cache and prefill (prompt_cache.cpp, prefill.cpp)
    // How many tokens run_prompt computed (fewer only when abort_ ended a warm-up) and whether the state has the logits
    // of the last one (a checkpoint inside the prompt has none)
    struct RunResult {
        size_t done;
        bool logits;
    };
    // The n tokens as split_run (run_split.h) says: prefill, then 4-token passes; final = false: a checkpoint
    RunResult run_prompt(const int32_t* ids, size_t n, bool final = true, bool force = false);
    size_t prefill_slices(const int32_t* ids, size_t m);
    void hand_over(double window_ms);
    size_t warm_cut(const std::vector<int32_t>& prompt) const;
    void store_warm(PrefillInfo& info, bool logits);
    Source find_source(const std::vector<int32_t>& prompt) const;
    // The logits of the last token of a state: without them it can only continue a longer prompt
    bool usable(size_t len, bool logits, const std::vector<int32_t>& prompt) const {
        return logits || len < prompt.size();
    }
    CheckpointPlan plan_checkpoints(const std::vector<int32_t>& prompt, size_t best_len, size_t hint) const;
    void load_disk_checkpoint(const std::vector<int32_t>& prompt, Source& src, PrefillInfo& info);
    size_t restore_source(const Source& src, PrefillInfo& info, size_t prompt_len);
    size_t restore_chosen(const Source& src, PrefillInfo& info);
    size_t last_message_start(const std::vector<int32_t>& prompt, size_t from) const;
    size_t save_seam(const std::vector<int32_t>& prompt) const;
    size_t checkpoint_at(const std::vector<int32_t>& prompt, size_t from, size_t at, CkKind kind, PrefillInfo& info);
    size_t write_checkpoints(const std::vector<int32_t>& prompt, size_t from, const CheckpointPlan& plan,
                             PrefillInfo& info, bool after_fork);
    bool after_head(const Source& src) const;  // the reused tokens are a fork checkpoint (a head)
    void finish_prefill_segment(PrefillSession& s);
    bool touch_stashed(const std::vector<int32_t>& t, const std::vector<backend::ImageTag>& images, bool ckpt);
    static bool replaceable_by(const Stashed& s, bool tail, bool hint);
    bool stash_current(bool ckpt = false, bool tail = false, bool hint = false);  // false: the RAM stash refused it
    void keep_current();  // the running conversation leaves its slot: RAM stash, else the SSD; prefill_warm.cpp
    double recompute_s(size_t tokens) const;  // infinite before a prefill was measured
    void trim_stash();
    bool evict_one();  // the least valuable entry except keep_; false if there is none
    double stash_held_bytes(bool evictable = false) const;
    bool can_stash(double budget_bytes, double peak_bytes, bool log = true);  // false: no stash, logged once
    void make_room(double bytes);                                             // drops older entries until `bytes` fit
    void make_room_for(const std::vector<int32_t>& tokens, double peak_bytes);
    void sync_stash_stats();
    bool stash_admits(bool tail, bool hint, bool log);  // keep_check.cpp
    friend struct KeepRule;                             // cache/keep_check.h
    std::vector<SharedSnap*> stash_peers();
    std::vector<const SharedSnap*> stash_const_peers() const;
    void init_fingerprint();
    void disk_scan();
    void disk_write(const Stashed& s);
    void disk_write(backend::HostSnap snap, std::vector<float> logits);
    bool disk_write_in_pieces(double free, const std::vector<backend::ImageTag>& images, double pause_s, bool deferred);
    size_t restore_mapped(const Source& src, PrefillInfo& info);
    // The saved state to the SSD alone, true if queued; deferred: a file in pieces opens, is not pumped
    bool disk_only_write(double pause_s = -1, bool deferred = false);
    int choose_slot(const std::vector<int32_t>& prompt, const std::vector<int>& busy);  // -1: none; no bookkeeping
    size_t displace_open();  // tokens of the restore point that no file holds
    // The write of a displaced conversation (cache/displace.cpp)
    struct KeepPlan {
        bool adopt;  // its file in pieces is open already
        std::chrono::steady_clock::time_point until;
    };
    std::optional<KeepPlan> keep_plan();
    void finish_other_file();
    int displace_slot(const std::vector<int32_t>& prompt, const std::vector<int>& busy);  // -1: none to write
    Displace displace_file(int slot);
    bool displace_behind_other();
    bool displace_start();
    bool pump_one(bool idle, bool forced);          // one piece of pieces_; true: it goes on
    std::optional<size_t> displace_plan(bool log);  // the tokens no file holds; none: nothing to write
    void ckpt_to_disk(size_t at);  // the checkpoint of `at` tokens: its stash entry, else a transient snapshot
    bool disk_read(const OnDisk& d, backend::HostSnap& snap, std::vector<float>& logits) const;
    int pick_resume_slot(const std::vector<int>& busy);
    std::vector<float>& snap_logits() { return snap_logits_[backend_.slot()]; }
    std::vector<backend::ImageTag>& slot_images() { return slot_images_[backend_.slot()]; }
    int& pending() {
        const int s = backend_.slot();
        assert(s >= 0 && s < backend::SMAX);
        return pending_[static_cast<size_t>(s)];
    }
    int pending() const {
        const int s = backend_.slot();
        assert(s >= 0 && s < backend::SMAX);
        return pending_[static_cast<size_t>(s)];
    }
    // --- drafting (draft.cpp)
    // Block for the next pass (at most cap tokens); with several conversations: n_o tokens and w * E of the others.
    // defer: false if s began an MTP head chain (chain_*) that advance finishes
    bool draft(Stream& s, int cap, bool multi, int n_o = 0, double e_o = 0, bool defer = false);
    void draft_forced(Stream& s, int n_draft);
    void draft_from_history(Stream& s, int n_draft);
    bool draft_mtp(Stream& s, int n_draft, bool multi, int n_o, double e_o, bool defer);
    void draft_dflash(Stream& s, int n_max);
    void draft_dflash_gated(Stream& s, int n_max);
    std::vector<int32_t> select_dflash_tokens(Stream& s);
    void catch_up_drafter();  // feed the drafter the features of the last pass
    // DFlash2 or an MTP head is present; a model without either runs one token per pass and feeds nothing
    bool has_drafter() const { return dfl_ || backend_.has_mtp(); }
    // MTP head chain: begin after the catch-up, push evaluates the proposal (true: continue with s.blk.back()), end
    // shortens. Several conversations take their steps together (mtp_step_multi)
    void chain_begin(Stream& s, bool multi, int n_o, double e_o);
    bool chain_push(Stream& s);
    void chain_draw(Stream& s);
    void chain_end(Stream& s);
    void allocate(const std::vector<Stream*>& go);  // share drafts across the conversations
    // --- passes (verify.cpp, generator.cpp)
    bool pre(Stream& s);  // emit last; false: done
    bool is_stop(int32_t t) const { return std::find(stops_.begin(), stops_.end(), t) != stops_.end(); }
    void post(Stream& s, const float* lg, double ms_fw);  // verify, commit, emit
    int accept_drafts(Stream& s, const float* lg, int32_t& next);
    int accept_sampled(Stream& s, const float* lg, int32_t& next);
    int accept_greedy_shaped(Stream& s, const float* lg, int32_t& next);
    int accept_constrained(Stream& s, schema::JsonSchemaConstrainer& base_cur, const float* lg, int32_t& next);
    int accept_constrained_sampled(Stream& s, schema::JsonSchemaConstrainer& base_cur, const float* lg, int32_t& next);
    int accept_constrained_greedy(Stream& s, schema::JsonSchemaConstrainer& base_cur, const float* lg, int32_t& next);
    void ensure_schema_vocab();
    int32_t init_stream_first_token(Stream& s);
    void advance_schema(schema::JsonSchemaConstrainer& cur, bool& in_think, int32_t token) const;
    int32_t pick_constrained_greedy(Stream& s, const schema::JsonSchemaConstrainer& cur, const float* lg);
    Dist make_constrained_dist(Stream& s, const schema::JsonSchemaConstrainer& cur, const float* lg);
    void log_pass(const Stream& s, int accepted, double ms_fw) const;
    void update_block_size(Stream& s, int accepted);
    bool emit_accepted(Stream& s, int accepted);
    bool emit_token(Stream& s, int32_t t, const TokenLogprob* lp = nullptr);  // to the client; false ends
    void finish(Stream& s);
    void others_expectation(const std::vector<Stream*>& go, size_t i, int& n_o, double& e_o) const;
    void run_chains(const std::vector<Stream*>& chains, size_t n_go, int cap,
                    std::chrono::steady_clock::time_point t_start);
    void forward_and_verify(const std::vector<Stream*>& go);
    void trim_fixed_block(Stream& s, int cap);
    std::vector<Stream*> begin_pass(const std::vector<Stream*>& live);
    std::vector<Stream*> draft_all(const std::vector<Stream*>& go, int cap, bool share);
    void count_think(Stream& s, int32_t token);
    void cut_at_think_budget(Stream& s, int& a, int32_t& next) const;
    // Reweights d for the token after cursor c when it carries the mark; commit: the context counts as used
    void mark_dist(Stream& s, const watermark::Cursor& c, Dist& d, bool commit) const;
    static void mark_stats(Stream& s, const Dist& before, int32_t token);
    const ModelBase& m_;
    backend::Backend& backend_;
    ref::DFlash* dfl_;
    const Tokenizer& tok_;
    int64_t max_ctx_;
    std::vector<float> last_logits_, snap_logits_[backend::SMAX];  // snap: belongs to the checkpoint, per slot
    std::vector<backend::ImageTag> want_images_;                   // images of the prompt being prefilled
    std::vector<backend::ImageTag> slot_images_[backend::SMAX];    // images among the tokens of each slot
    std::vector<int32_t> stops_;                                   // end tokens
    watermark::GateTables wm_tables_;         // reasoning, tool call and code fence tokens of the vocabulary
    schema::VocabIndex schema_vocab_;         // lazily built on first constrained response_format request
    std::vector<int32_t> think_force_;        // closing text when the thinking budget is reached, ends with </think>
    std::vector<int32_t> ephemeral_suffix_;   // trailing generation-prompt tokens stripped on follow-up turns
    uint64_t slot_used_[backend::SMAX] = {};  // use clock per slot
    SlotAvailability avail_;                  // slots whose storage could not be made are out until the server is idle
    int64_t probe_ = 0;
    // Acceptance probabilities of the drafts, calibrated online (TONA_DRAFT_CALIB=0: raw). One per mode, because with
    // sampling a draft is accepted only with p(d) instead of always when it is the argmax: [0] greedy, [1] sampling
    spec::DraftCalib<7> calib_[2];
    spec::DraftCalib<7> mcal_[2];
    PassCostModel pass_cost_;
    int64_t passes_ = 0, gen_tokens_ = 0, sfx_passes_ = 0, sfx_tokens_ = 0;
    int64_t loops_stopped_ = 0;
    bool loop_on_ = true;         // TONA_LOOP_GUARD=off turns the loop guard off
    std::vector<Stashed> stash_;  // stashed conversations
    // At most this much RAM for stashed conversations (backend::prompt_ram_gb): with a 256K context up to ~3 GB each,
    // next to 25 GB of pinned experts
    double ram_gb_ = 12;
    uint64_t clock_ = 0, keep_ = 0;  // keep_: mark (used) of the entry stash_current must not delete
    std::atomic<size_t> st_entries_{0}, st_segments_{0}, st_held_{0}, st_logical_{0}, st_saved_{0};
    std::string disk_dir_;
    double disk_gb_ = 16;
    uint64_t fingerprint_ = 0;
    DiskCacheWriter disk_writer_;
    std::unique_ptr<PiecesJob> pieces_;  // after disk_writer_: dropped first
    DisplaceMark displace_;
    std::function<void(double)> yield_;
    std::function<bool()> abort_;  // warm-up only: true ends the computation at the next slice boundary
    // A stream decodes or a real request waits: a checkpoint write does not start and goes one piece at a time
    std::function<bool()> others_wait_;
    std::function<double()> slice_clock_;
    double slice_budget_ms_ = kPrefillYieldMs;
    CheckpointPolicy ckpt_policy_;
    // The 4-byte and 1-byte members last, so the class has no padding between members (clang-analyzer Padding)
    int32_t think_end_ = -1, think_open_ = -1;  // the format's think_end() and think_open() as tokens
    std::array<int, backend::SMAX> pending_{};  // tokens of the last pass the drafter has not been fed yet, per slot
    // Slots including the running one (TONA_PROMPT_SLOTS; 1: only the running one). 4 were too few: 6 conversations in
    // turn took 97 s instead of 4.7 s of prefill (research/measurements/2026-10-26-conversations-16.md)
    int slots_ = 16;
    int32_t im_start_ = -1;  // the format's turn_start() token
    MessageSeams seams_;     // the message boundaries of the format
    // Draft from the history instead of the drafter if the end of the text occurred before this long (TONA_SUFFIX_MIN;
    // 0: off)
    int sfx_min_ = 8;
    int pf_min_ = 32;   // prompts with more new tokens go through the prefill (TONA_PREFILL_MIN)
    int pf_slice_ = 0;  // tokens per slice (TONA_PREFILL_SLICE); 0: by time, slice_budget_ms_
    bool full_ = true;  // the last pass accepted all drafts: next drafter block is large
    bool gate_ = true;  // cycle gate of DFlash: backend default, TONA_DRAFT_GATE
    bool mtp_multi_ = tona::env::flag("TONA_MTP_MULTI");  // measured without gain, off by default
    std::atomic<int> idle_parks_{0};
    std::atomic<bool> halting_{false};                                // set from the thread that stops the engine
    bool transient_skip_logged_ = false, stash_skip_logged_ = false;  // each reason is logged once
    bool aborted_ = false, background_ = false;
    SwitchMeter switch_meter_;
    bool serial_multi_ = false;  // forward_multi runs one pass per slot (PassCosts::serial_multi)
};

}  // namespace tona::server
