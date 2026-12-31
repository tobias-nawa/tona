// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The engine thread: takes jobs from the queue, runs up to seqs() conversations at once (one per slot) and hands the
// output to the HTTP threads piece by piece
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "base/mem_pressure.h"
#include "gguf/tokenizer.h"
#include "server/generator.h"
#include "server/hold_controller.h"
#include "server/image_rows.h"
#include "server/job.h"
#include "server/scheduler/idle_recal.h"
#include "server/scheduler/prefill_interleave.h"

namespace tona::server {

class Engine {
public:
    Engine(Generator& gen, const tona::Tokenizer& tok);
    ~Engine();
    // Ends the engine thread (running requests are cancelled); true if none was running, so the state of the
    // generator is the end of a conversation. Idempotent; the destructor calls it.
    bool halt();
    void submit(std::shared_ptr<Job> j);
    int64_t max_ctx() const { return gen_.max_ctx(); }
    int64_t kv_fast_ctx() const { return gen_.kv_fast_ctx(); }
    // Image encoder of the loaded tower, once at start before the first request; without one, a job with images fails
    // lend_bytes: what the encoder carves from memory lent by the backend per image (0: it allocates for itself)
    void set_image_encoder(std::shared_ptr<vision::ImageEncoder> enc, int width, int64_t lend_bytes = 0);
    // Callback invoked asynchronously on sustained critical OS memory pressure while idle.
    void set_pressure_unload(std::function<void()> on_unload);
    // Overrides live OS pressure probing for unit tests (enables the hook even under TONA_DETERMINISTIC=1).
    void set_pressure_test_hook(std::function<mem_pressure::Level()> probe, std::chrono::milliseconds interval,
                                int critical_unload_ticks = 5);

    // State for /status: running requests (engine: the first, active: all), counters, the latest requests
    json status() const;
    static json origin(const Job& j);
    // A deleted chat (or all): its queued and running requests are cancelled, then the stash entries, idle slots and
    // files of this model go (engine_forget.cpp). Waits at most `wait`; nullopt: the requests have not ended yet (the
    // deletion is still done when they have).
    std::optional<ForgetCounts> forget(uint64_t tag, bool all, std::chrono::milliseconds wait);
    IdleRecalibrator* idle_recalibrator() { return recal_.get(); }

    // The card for work that is no chat (the page reader), engine_card.cpp. `fn` runs on the engine thread between two
    // passes with the backend, and only while no chat runs or waits; false: it did not run because a chat has the
    // engine (or the engine stopped). A call is served at once when no chat waits, so a chat that arrives meanwhile
    // waits for one call at most.
    bool run_on_card(const std::function<void(backend::Backend&)>& fn);
    // `drop` runs on the engine thread before a queued chat is admitted: whoever borrowed device memory gives it back
    void on_chat_waiting(std::function<void()> drop);
    // Blocks up to `max` until no chat runs or waits; true: none does
    bool wait_no_chat(std::chrono::milliseconds max);
    // True from the moment a chat request is submitted until the card calls are served again with no chat there: a
    // call of the page reader that runs long (the image tower) stops between its layers when it turns true
    const std::atomic<bool>* chat_flag() const { return &chat_flag_; }
    // The borrower keeps device memory between two calls (engine thread, inside a call): the idle housekeeping, whose
    // passes the loan forbids, waits for it
    void set_card_loaned(bool on) { card_loaned_ = on; }

private:
    // A running request: up to seqs() at once, each in its own slot; output piece by piece
    struct Act {
        std::shared_ptr<Job> job;
        std::unique_ptr<Stream> st;
        std::string pend;  // not emitted yet: incomplete UTF-8 and a possible start of a stop sequence
        size_t hold = 0;
        bool hit = false, in_think = false;
        std::chrono::steady_clock::time_point t0, resumed_at;
        double gen_elapsed_s = 0;  // active decode seconds accumulated across park/resume cycles
        int64_t resume_passes = 0;
        int64_t resume_tokens = 0;  // generated tokens at the start of this turn
        backend::Stats s0;          // counters at the start of the decode, for TONA_DECODE_DIAG
    };

    // A mid-generation request parked to RAM/SSD so its GPU slot could serve another request
    struct ParkedAct {
        std::unique_ptr<Act> act;
        ParkedSnap snap;
        std::chrono::steady_clock::time_point parked_at;
    };

    // An incrementally prefilling agent for chunked prefill / decode interleaving (#3)
    struct ActivePrefill {
        std::shared_ptr<Job> job;
        PrefillSession session;
    };

    // Priority: auxiliary before main before subagent before warm; weight when drafts are shared across conversations
    static double weight(const Job& j) { return j.prio() == 0 ? 1.2 : j.prio() == 1 ? 1.0 : 0.8; }

    void loop();
    bool housekeep_and_serve_card();
    void admit_pending();
    bool quitting() const;
    std::vector<Stream*> live_streams() const;
    // The streams that take a pass now: all of them, or on a backend whose slots swap state (slot_state_swap) only
    // those of the slot whose turn it is; the turn passes on by priority and the measured switch time (engine_turn.cpp)
    std::vector<Stream*> turn_streams();
    Act* pick_turn();
    Act* next_turn(Act* cur);
    int turn_slot_ = -1;
    std::vector<int> busy_slots() const;
    void step(const std::vector<Stream*>& live);
    void close(Job& j);
    void admit(std::shared_ptr<Job> jp);
    void install_yield(const Job& j, int best_prio);
    void yield_slice(const Job& j, double window_ms);
    std::shared_ptr<Job> pop_slice_admit(const Job& prefilling, int best_act_prio);
    void admit_at_slice_boundary(const Job& prefilling);
    bool prefill_job(Job& j, const std::vector<int>& busy);
    void hold_job(Job& j, const BackgroundHeld& e);  // a background job that would cost a conversation its state
    void admit_failed(Job& j, const std::exception& e, const std::vector<int>& busy);
    void requeue_job(Job& j);  // back to the head of the queue: no slot has memory for it now
    bool prefill_failed(Job& j, const std::exception& e, bool had_slot);
    PrefillInfo prefill_with_images(Job& j);
    bool interrupted(const Job& j);
    bool others_wait();
    void pump_pieces();
    void finish_warm(Job& j);
    void start_generation(std::shared_ptr<Job> jp);
    bool on_token(Act& a, int32_t t);
    void log_token(Job& j, const TokenLogprob& t);
    void finish(Act& a);
    void record(const Job& j, double tpp);
    std::string decode_diag(const Act& a) const;
    void fail_all(const std::exception& e);
    void fail_act(Act& a, const std::exception& e);
    void prune_cancelled_parked();
    int pick_preempt_victim(const Job& incoming) const;
    int64_t turn_ms() const;
    bool turn_over(const Act& v) const;
    bool park_act(size_t idx);
    // The parked conversation to bring back next: the best by role and time among those whose rows fit now (Generator::
    // resume_fits). With nothing running every one fits by definition: it comes back and reports its own failure.
    int best_parked_idx();
    bool resume_parked(size_t idx);
    bool admit_with_free_slot();
    // Other streams run and `j` would displace a conversation that is written to the SSD first: it waits
    // (displace_admit.cpp)
    bool displacement_waits(const Job& j);
    // The job leaves q_ for admission. false: it stays (it waits for a displaced conversation) or is gone from q_
    bool claim_queued(const std::shared_ptr<Job>& j);
    bool preempt_for_waiting();
    bool admit_or_resume();
    // The conversations of one buffer (backend::Backend::kv_blocker): before a pass, a stream whose next block needs
    // the rows of the other conversation gets them by parking or dropping that one; else the stream ends at its region
    void make_room();
    // dropped: the (asker slot, victim slot) pairs already dropped in this make_room, so no pair is dropped twice
    bool resolve_room(size_t asker, int victim_slot, std::vector<std::pair<int, int>>& dropped);
    std::pair<size_t, int> held_key_;  // the conversation the last held background job waited for (tokens, slot)
    bool room_blocked_ = false;        // the last admission found its rows held by a conversation that is answering
    void cleanup_parked();
    bool wait_for_work();
    std::chrono::milliseconds idle_wait_locked() const;
    void poll_pressure(bool idle);
    bool should_interleave_queue() const;
    void admit_interleaved_prefills();
    // The best-priority waiting job cannot interleave (images) and a slot is free: admit() must take it
    bool head_needs_plain_admit() const;
    void step_interleaved_prefill();
    void prune_cancelled_prefills();
    void run_interleaved_decode(double took_ms, double budget_ms);
    bool maybe_rotate_prefill(size_t idx);
    void cleanup_prefills();
    void init_idle_recal();
    void serve_forgets();
    bool serve_card_calls();
    bool chat_busy_locked() const { return !q_.empty() || !cur_.empty(); }
    bool recal_active() const;
    void run_idle_housekeeping();
    void mark_recal_busy();

    Generator& gen_;
    std::unique_ptr<ImageRowCache> image_rows_;  // null: no encoder
    const tona::Tokenizer& tok_;
    std::vector<std::unique_ptr<Act>> act_;  // engine thread only
    std::vector<ParkedAct> parked_;          // engine thread only
    std::vector<ActivePrefill> prefills_;    // engine thread only: concurrent chunked prefillers (#3)
    std::vector<int> prefilling_slots_;      // engine thread only: slots currently inside prefill_job() / prefills_
    size_t prefill_rr_ = 0;                  // round-robin cursor across prefills_
    mutable std::mutex st_mu_;
    json totals_ = json::object(), recent_ = json::array();
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> q_;
    std::vector<std::shared_ptr<Job>> cur_;  // running or parked right now (under mu_)
    struct CardCall;
    std::atomic<bool> chat_flag_{false};
    bool card_loaned_ = false;                           // engine thread
    std::vector<std::shared_ptr<CardCall>> card_calls_;  // under mu_
    std::function<void()> chat_waiting_hook_;            // under mu_
    struct ForgetReq;
    std::vector<std::shared_ptr<ForgetReq>> forgets_;  // under mu_
    mem_pressure::OsMonitor pressure_mon_;             // engine thread only
    mem_pressure::Tracker pressure_tracker_;
    std::chrono::steady_clock::time_point last_pressure_tick_{};
    std::chrono::milliseconds pressure_interval_{1000};
    std::function<void()> pressure_unload_;
    std::function<mem_pressure::Level()> pressure_probe_;
    uint64_t pressure_gen_ = 0;  // bumped when pressure_interval_ changes under mu_
    int64_t quantum_ms_ = 5000;
    bool quantum_fixed_ = false;  // TONA_PREEMPT_QUANTUM_MS set: that value is the turn, the formula is off
    double yield_ms_ = kPrefillYieldMs;
    int parked_n_ = 0;  // mirror of parked_.size() under mu_ for /status
    bool quit_ = false;
    bool stopped_idle_ = true;  // written by the engine thread at its end, read after the join
    bool poll_idle_ = true;     // the backend wants a tick every 250 ms while idle
    bool auto_preempt_ = true;
    bool slice_admit_ = true;
    bool pressure_enabled_ = mem_pressure::hook_enabled(env::text("TONA_MEM_PRESSURE"), backend::deterministic());
    bool interleave_ = true;
    bool explicit_yield_ms_ = false;
    std::unique_ptr<HoldController> hold_;     // TONA_CLOCK_HOLD, else null; before th_, the thread uses it
    std::unique_ptr<IdleRecalibrator> recal_;  // schedule-only idle recalibration (#181); before th_
    std::thread th_;
};

}  // namespace tona::server
