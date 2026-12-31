// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the engine reports about requests: the /status state, the per-request log line and the recent-request record
#include <algorithm>
#include <ctime>
#include <format>

#include "base/env.h"
#include "base/progress.h"
#include "core/memory/budget.h"
#include "core/memory/priority.h"
#include "server/engine.h"
#include "server/routes/http_util.h"

namespace tona::server {

// A prefill that threw: true means try once more from scratch. A request stopped on purpose (the client went away, a
// foreground request took over from idle work) closes as "cancelled" without a log line: nothing failed.
bool Engine::prefill_failed(Job& j, const std::exception& e, bool had_slot) {
    const bool stopped = dynamic_cast<const backend::PrefillAborted*>(&e) != nullptr;
    if (stopped)
        log_stopped(j, had_slot ? (size_t)std::max<int64_t>(0, gen_.backend().pos()) : 0);
    else
        fprintf(stderr, "%s Request failed: %s\n", hms().c_str(), e.what());
    if (had_slot) gen_.recover();
    if (!stopped && j.attempt == 0 && !j.cancel) return true;
    j.error = stopped ? "cancelled" : e.what(), close(j);
    return false;
}

void Engine::requeue_job(Job& j) {
    std::lock_guard lk(mu_);
    const auto it = std::find_if(cur_.begin(), cur_.end(), [&](const auto& p) { return p.get() == &j; });
    if (it == cur_.end()) return;
    j.live_state = 0;
    q_.push_front(*it);
    cur_.erase(it);
}

namespace {

json status_entry(const Job& j, double now, int64_t prefill_done, int64_t prefill_total) {
    const int st = j.live_state.load();
    const double dt = now - j.live_t0.load();
    const int out = j.live_out.load();
    return {{"id", j.id},
            {"state", st == 0   ? "idle"
                      : st == 1 ? "prefill"
                      : st == 3 ? "parked"
                                : "decode"},
            {"elapsed", st ? dt : 0.0},
            {"prompt", j.prompt.size()},
            {"prefill_done", st == 1 ? prefill_done : 0},
            {"prefill_total", st == 1 ? prefill_total : 0},
            {"out_tokens", st == 2 || st == 3 ? out : 0},
            {"tok_s", st == 2 && dt > 0 ? out / dt : 0.0},
            {"origin", Engine::origin(j)}};
}

std::string describe_thinking(const Job& j) {
    if (!j.thinking) return "";
    return std::format(", effort {}, {} tokens thought{}", j.effort, j.think_tokens,
                       j.smp.think_budget >= 0 ? std::format(" (budget {})", j.smp.think_budget) : std::string());
}

}  // namespace

json Engine::origin(const Job& j) {
    return {{"project", j.project}, {"session", j.session}, {"agent", j.agent}, {"role", j.role}};
}

json Engine::status() const {
    int64_t pd = 0, pt = 0;
    tona::progress::prefill_state(pd, pt);
    const double now = tona::progress::now();
    json e = {{"state", "idle"},    {"elapsed", 0.0},  {"prompt", 0}, {"prefill_done", 0},
              {"prefill_total", 0}, {"out_tokens", 0}, {"tok_s", 0.0}};
    int parked_n = 0;
    {
        std::lock_guard lk(mu_);
        json act = json::array();
        for (const auto& a : cur_) act.push_back(status_entry(*a, now, pd, pt));
        // engine: the request in prefill, otherwise decode, otherwise the first (fields as with a single request)
        for (const json& a : act)
            if (a["state"] == "prefill" || e["state"] == "idle" || (e["state"] == "parked" && a["state"] == "decode"))
                e = a;
        e["active"] = act;
        e["slots"] = gen_.seqs();
        e["parked"] = parked_n_;
        e["queue"] = q_.size();
        parked_n = parked_n_;
        json w = json::array();
        for (const auto& q : q_) w.push_back(origin(*q));
        e["waiting"] = w;
    }
    if (hold_) {  // TONA_CLOCK_HOLD: what the rule did (server/hold_controller.h)
        const auto h = hold_->totals();
        e["clock_hold"] = {
            {"holds", h.holds}, {"covered", h.covered}, {"held_s", h.held_s}, {"last_hold_s", h.last_hold_s}};
    }
    backend::KvPoolStats kp = gen_.backend().kv_pool_stats();
    kp.slots_parked = parked_n;
    const json kv_pool = {{"vram_kv_mb", kp.vram_kv_mb()},
                          {"gtt_kv_mb", kp.gtt_kv_mb()},
                          {"vram_reserved_mb", static_cast<double>(kp.vram_reserved_bytes) / 1e6},
                          {"headroom_mb", static_cast<double>(kp.headroom_bytes) / 1e6},
                          {"slots_active", kp.slots_active},
                          {"slots_cold", kp.slots_cold},
                          {"slots_parked", kp.slots_parked},
                          {"idle_parked", gen_.idle_parks()},
                          {"elastic_live", kp.elastic_live},
                          {"elastic_total", kp.elastic_total},
                          {"priority", backend::priority_name(kp.priority)}};
    const json vram_reserve = {{"floor_bytes", kp.vram_reserve_floor_bytes},
                               {"observed_other_bytes", kp.vram_observed_other_bytes},
                               {"effective_reserve_bytes", kp.vram_effective_reserve_bytes},
                               {"adaptive", kp.vram_reserve_adaptive}};
    const StashStats ps = gen_.stash_stats();
    const json prompt_cache = {
        {"stashed", ps.entries},       {"on_disk", gen_.on_disk()},         {"shared_segments", ps.shared_segments},
        {"held_bytes", ps.held_bytes}, {"logical_bytes", ps.logical_bytes}, {"saved_bytes", ps.saved_bytes}};
    std::lock_guard lk(st_mu_);
    return {{"engine", e},       {"kv_pool", kv_pool}, {"vram_reserve", vram_reserve}, {"prompt_cache", prompt_cache},
            {"totals", totals_}, {"recent", recent_}};
}

// TONA_DECODE_DIAG=1: what the CPU and the expert cache did during this decode (counter differences), to tell a slow
// decode from a normal one
std::string Engine::decode_diag(const Act& a) const {
    static const bool on = tona::env::flag("TONA_DECODE_DIAG");
    if (!on) return "";
    const auto& n = gen_.backend().stats();
    const auto& o = a.s0;
    const double passes = std::max<double>(a.st->passes, 1);
    return std::format(
        "\n  DIAG hits {} misses {} cpu_experts {} ({:.1f}/pass) gpu_direct {} fills {} yields {} launches {} "
        "wait {:.0f} ms read {:.0f} ms cpu {:.0f} ms select {:.0f} ms fill {:.0f} ms prefetch_wait {:.0f} ms "
        "prefetched {} used {} mtp_stale {} mtp_dyn {} early {}/{} upload {:.1f} MB pass {:.1f} ms",
        n.expert_hits - o.expert_hits, n.expert_misses - o.expert_misses, n.cpu_experts - o.cpu_experts,
        (n.cpu_experts - o.cpu_experts) / passes, n.gpu_direct - o.gpu_direct, n.fills - o.fills, n.yields - o.yields,
        n.launches - o.launches, (n.wait_s - o.wait_s) * 1e3, (n.read_s - o.read_s) * 1e3, (n.cpu_s - o.cpu_s) * 1e3,
        (n.select_s - o.select_s) * 1e3, (n.fill_s - o.fill_s) * 1e3, (n.prefetch_wait_s - o.prefetch_wait_s) * 1e3,
        n.prefetched - o.prefetched, n.prefetch_used - o.prefetch_used, n.mtp_stale - o.mtp_stale,
        n.mtp_dyn - o.mtp_dyn, n.early_hits - o.early_hits, n.early_misses - o.early_misses,
        (n.upload_bytes - o.upload_bytes) / 1048576.0, a.job->gen_s * 1e3 / passes);
}

void Engine::finish(Act& a) {
    Job& j = *a.job;
    const Stream& st = *a.st;
    j.why = st.why;
    j.gen_s = a.gen_elapsed_s + std::chrono::duration<double>(std::chrono::steady_clock::now() - a.t0).count();
    if (!a.hit && !a.pend.empty()) j.push(a.pend);
    const int64_t np = st.passes, sp = st.sfx_passes;
    const double tpp = np ? (double)st.gen_tokens / np : 0.0;
    // Origin: [project, role] (role only if not main)
    std::string who = j.project;
    if (j.role != "main") who += (who.empty() ? "" : ", ") + j.role;
    if (!who.empty()) who = " [" + who + "]";
    fprintf(stderr,
            "%s Request%s: %zu prompt tokens (%zu reused, %zu computed in %.1f s%s), %d tokens in "
            "%.1f s = %.1f tok/s, %.2f tokens per pass, %lld of %lld passes from the history (%.2f per pass)%s%s%s\n",
            hms().c_str(), who.c_str(), j.prompt.size(), j.info.reused, j.info.computed, j.info.seconds,
            describe_slot(j, gen_.seqs(), st.slot).c_str(), j.out_tokens, j.gen_s,
            j.out_tokens / std::max(j.gen_s, 1e-9), tpp, (long long)sp, (long long)np,
            sp ? (double)st.sfx_tokens / sp : 0.0, j.cancel ? ", cancelled" : "", describe_thinking(j).c_str(),
            decode_diag(a).c_str());
    // A Lookback summary has no later request that starts from its prompt: its state is dropped here and not stashed
    // when the next request arrives, which would copy it out of the GPU and take RAM from the conversations in use
    if (j.idle) {
        gen_.backend().use_slot(st.slot);
        gen_.discard_running();
    }
    record(j, tpp);
    close(j);
    a.job.reset();
}

// A warm-up ends after the prefill: no answer, the job only reports how far the stored state reaches
void Engine::finish_warm(Job& j) {
    j.why = Stop::length, j.warm_done = j.info.done;
    fprintf(stderr, "%s Warm-up%s: %zu prompt tokens (%zu reused, %zu computed in %.1f s%s), state covers %zu%s\n",
            hms().c_str(), (j.project.empty() ? std::string() : " [" + j.project + "]").c_str(), j.prompt.size(),
            j.info.reused, j.info.computed, j.info.seconds, describe_slot(j, gen_.seqs(), 0).c_str(), j.info.done,
            j.info.aborted ? ", interrupted by a request" : "");
    record(j, 0);
    close(j);
}

void Engine::record(const Job& j, double tpp) {
    const auto& ms = gen_.backend().stats();
    const json r = {{"time", (int64_t)std::time(nullptr)},
                    {"prompt", j.prompt.size()},
                    {"reused", j.info.reused},
                    {"computed", j.info.computed},
                    {"prefill_s", j.info.seconds},
                    {"out", j.out_tokens},
                    {"gen_s", j.gen_s},
                    {"tok_s", j.out_tokens / std::max(j.gen_s, 1e-9)},
                    {"prefill_tok_s", j.info.computed / std::max(j.info.seconds, 1e-9)},
                    {"tokens_per_pass", tpp},
                    {"slot", j.info.slot},
                    {"cancel", (bool)j.cancel},
                    {"effort", j.thinking ? j.effort : "off"},
                    {"think_tokens", j.think_tokens},
                    {"think_budget", j.smp.think_budget},
                    {"project", j.project},
                    {"session", j.session},
                    {"agent", j.agent},
                    {"role", j.role}};
    std::lock_guard lk(st_mu_);
    recent_.push_back(r);
    if (recent_.size() > 64) recent_.erase(recent_.begin());
    const int64_t n = totals_.value("requests", (int64_t)0) + 1;
    const StashStats ps = gen_.stash_stats();
    totals_ = {{"requests", n},
               {"passes", gen_.passes()},
               {"gen_tokens", gen_.gen_tokens()},
               {"tokens_per_pass", gen_.tokens_per_pass()},
               {"loop_guard", gen_.loop_mode()},
               {"loops_stopped", gen_.loops_stopped()},
               {"stashed", gen_.stashed()},
               {"on_disk", gen_.on_disk()},
               {"stash_shared_segments", ps.shared_segments},
               {"stash_saved_bytes", ps.saved_bytes},
               {"expert_hits", ms.expert_hits},
               {"expert_misses", ms.expert_misses},
               {"early_hits", ms.early_hits},
               {"early_misses", ms.early_misses},
               {"mtp_passes", ms.mtp_passes},
               {"multi_passes", ms.multi_passes},
               {"yields", ms.yields},
               {"ram_released_layers", ms.ram_released_layers},
               {"ram_regrown_layers", ms.ram_regrown_layers},
               {"ram_released_bytes", ms.ram_released_bytes}};
}

void Engine::set_image_encoder(std::shared_ptr<vision::ImageEncoder> enc, int width, int64_t lend_bytes) {
    image_rows_ = std::make_unique<ImageRowCache>(std::move(enc), width);
    // The encoder works in expert slots the backend lends for one encode; the rows are host memory when it returns
    if (lend_bytes > 0)
        image_rows_->set_lender(
            size_t(lend_bytes), [this](size_t n) { return gen_.backend().lend_scratch(n); },
            [this] { gen_.backend().return_scratch(); });
}

void Engine::set_pressure_unload(std::function<void()> on_unload) {
    std::lock_guard lk(mu_);
    pressure_unload_ = std::move(on_unload);
}

void Engine::set_pressure_test_hook(std::function<mem_pressure::Level()> probe, std::chrono::milliseconds interval,
                                    int critical_unload_ticks) {
    {
        std::lock_guard lk(mu_);
        pressure_probe_ = std::move(probe);
        pressure_interval_ = std::max(std::chrono::milliseconds(1), interval);
        pressure_tracker_ = mem_pressure::Tracker({critical_unload_ticks, true});
        pressure_enabled_ = true;
        pressure_gen_++;
    }
    cv_.notify_all();
}

std::chrono::milliseconds Engine::idle_wait_locked() const {
    const std::chrono::milliseconds base((poll_idle_ || recal_active()) ? 250 : 1000);
    return std::min(base, pressure_interval_);
}

bool Engine::wait_for_work() {
    std::unique_lock lk(mu_);
    const auto ready = [&] { return quit_ || !q_.empty() || !forgets_.empty() || !card_calls_.empty(); };
    // VRAM housekeeping (250 ms), idle recalibration (#181), and 1 Hz OS RAM pressure eviction run while idle so
    // desktop apps never wait for the next inference request.
    while (!ready()) {
        const uint64_t gen = pressure_gen_;
        if (cv_.wait_for(lk, idle_wait_locked(), [&] { return ready() || pressure_gen_ != gen; })) continue;
        lk.unlock();
        run_idle_housekeeping();
        poll_pressure(true);
        lk.lock();
    }
    return !quit_;
}

void Engine::poll_pressure(bool idle) {
    bool enabled = false;
    std::chrono::milliseconds interval(1000);
    std::function<mem_pressure::Level()> probe;
    std::function<void()> unload_cb;
    {
        std::lock_guard lk(mu_);
        enabled = pressure_enabled_;
        interval = pressure_interval_;
        probe = pressure_probe_;
        unload_cb = pressure_unload_;
    }
    if (!enabled) return;
    const auto now = std::chrono::steady_clock::now();
    if (last_pressure_tick_.time_since_epoch().count() != 0 && now - last_pressure_tick_ < interval) return;
    last_pressure_tick_ = now;
    const mem_pressure::Level level =
        probe ? probe() : pressure_mon_.sample(backend::free_ram_bytes(), backend::stash_reserve_gb() * 1e9).level;
    mem_pressure::Action act;
    {
        std::lock_guard lk(mu_);
        act = pressure_tracker_.update(level, idle, gen_.stashed() > 0);
    }
    if (act.evict_stash) {
        const auto [dropped, freed] = gen_.evict_stash();
        if (dropped > 0) {
            fprintf(stderr, "%s Memory pressure (%s): evicted %zu stashed prompt(s) (%.1f MB)\n", hms().c_str(),
                    mem_pressure::level_name(level), dropped, static_cast<double>(freed) / 1e6);
        }
    }
    if (act.request_unload && unload_cb) {
        const double reserve = backend::stash_reserve_gb() * 1e9, free = backend::free_ram_bytes();
        const double freed = static_cast<double>(gen_.backend().info().host_bytes_freed_by_unload());
        if (mem_pressure::unload_helps(freed, free, reserve)) {
            fprintf(stderr, "%s Sustained critical memory pressure while idle: scheduling model unload\n",
                    hms().c_str());
            unload_cb();
        } else {
            fprintf(stderr,
                    "%s Sustained critical memory pressure while idle: the model stays loaded, unloading would free "
                    "%.1f GB of host RAM and %.1f GB are missing (free %.1f GB, reserve %.1f GB)\n",
                    hms().c_str(), freed / 1e9, mem_pressure::unload_needed_bytes(free, reserve) / 1e9, free / 1e9,
                    reserve / 1e9);
        }
    }
}

// One conversation decodes or a real request waits: a checkpoint file in pieces (disk_only_write) does not start or go
// on
bool Engine::others_wait() {
    std::lock_guard lk(mu_);
    return !act_.empty() || std::any_of(q_.begin(), q_.end(), [](const auto& q) { return !q->warm; });
}

// Between two passes: one piece of the checkpoint file in pieces (Generator::pieces_pump), as many as it takes while
// nothing runs and nobody waits
void Engine::pump_pieces() {
    if (gen_.pieces_open()) gen_.pieces_pump(prefills_.empty() && !others_wait());
}

// The token's text and alternatives for the response; read by the route after the job is done
void Engine::log_token(Job& j, const TokenLogprob& t) {
    LoggedToken x{tok_.decode(t.token), t.logprob, {}};
    for (const auto& [id, lp] : t.top) x.top.emplace_back(tok_.decode(id), lp);
    std::lock_guard lk(j.mu);
    j.logged.push_back(std::move(x));
}

}  // namespace tona::server
