// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/ocr/card_host.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>

#include "server/engine.h"
#include "server/ocr/standalone_host.h"

namespace tona::server {

namespace {

class EngineCardHost final : public mineru::GpuHost {
public:
    EngineCardHost(std::shared_ptr<ModelSlot> slot, std::function<int64_t()> room, LoadProbe probe,
                   const std::atomic<bool>* stop)
        : slot_(std::move(slot)),
          room_(room),
          probe_(probe),
          stop_(stop),
          alone_(make_standalone_card_host(std::move(room), std::move(probe), stop)) {
        if (slot_) {
            std::lock_guard lk(slot_->card_mu);
            slot_->card_release[this] = [this] { release(); };
        }
    }
    ~EngineCardHost() override {
        if (slot_) {
            std::lock_guard lk(slot_->card_mu);
            slot_->card_release.erase(this);
        }
        if (Engine* e = engine()) {
            e->run_on_card([this](backend::Backend&) { take_back(); });
            e->on_chat_waiting({});
        }
    }

    bool run(const std::function<void(mineru::CardCtx&)>& fn) override {
        ModelLifecycle::Lease lease;
        if (slot_ && slot_->lifecycle) {
            lease = slot_->lifecycle->try_lease();
            if (!lease) {
                std::lock_guard lk(slot_->card_mu);
                return !engine() && alone_->run(fn);
            }
        }
        if (!engine()) {
            // No engine: a load, or none yet. The reader builds in its own memory while no model loads; a load that
            // starts takes it back first (ModelSlot::release_card holds this mutex), so the two never fight
            std::lock_guard lk(slot_->card_mu);
            if (!engine()) return alone_->run(fn);
        }
        Engine* e = engine();
        if (!e) return false;
        if (!hooked_) {
            hooked_ = true;
            e->on_chat_waiting([this] { take_back(); });
        }
        return e->run_on_card([&](backend::Backend& be) {
            be_ = &be;
            Ctx ctx{*this, be};
            fn(ctx);
        });
    }
    void on_take_back(std::function<void()> drop) override {
        std::lock_guard lk(mu_);
        drop_ = std::move(drop);
    }
    double return_ms() const override { return return_ms_.load(); }
    bool wait_free(std::chrono::milliseconds max) override {
        const auto end = std::chrono::steady_clock::now() + max;
        if (probe_ && !wait_load_end(probe_, max, stop_)) return false;
        ModelLifecycle::Lease lease;
        if (slot_ && slot_->lifecycle) {
            lease = slot_->lifecycle->try_lease();
            if (!lease) return probe_ ? !probe_().loading : true;
        }
        Engine* e = engine();
        if (!e) return probe_ ? !probe_().loading : true;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now());
        return e->wait_no_chat(std::max(left, std::chrono::milliseconds(0)));
    }
    mineru::HostLoad load_state() override {
        const LoadInfo l = probe_ ? probe_() : LoadInfo{};
        return {l.loading, l.remaining_ms};
    }
    bool wait_loaded(std::chrono::milliseconds max) override { return !probe_ || wait_load_end(probe_, max, stop_); }

private:
    class Ctx final : public mineru::CardCtx {
    public:
        Ctx(EngineCardHost& host, backend::Backend& be) : host_(host), be_(be) {}
        mineru::GpuArena lend(size_t bytes) override {
            host_.close_loan();  // an earlier try that did not fit
            void* p = nullptr;
            try {
                p = be_.lend_scratch(bytes);
            } catch (const std::exception&) {
                p = nullptr;
            }
            if (!p) {
                // A backend without expert slots to lend (lend_capacity 0): a plain allocation when the card has the
                // bytes beyond the reserve of the desktop. A backend that lends and has too little refuses.
                const int64_t room = host_.room_ && be_.lend_capacity() == 0 ? host_.room_() : 0;
                return room >= static_cast<int64_t>(bytes) ? mineru::GpuArena{nullptr, bytes} : mineru::GpuArena{};
            }
            host_.open_ = true;
            if (Engine* e = host_.engine()) e->set_card_loaned(true);
            return {p, bytes};
        }
        size_t lendable() const override { return be_.lend_capacity(); }
        const std::atomic<bool>* yield_flag() const override {
            Engine* e = host_.engine();
            return e ? e->chat_flag() : nullptr;
        }

    private:
        EngineCardHost& host_;
        backend::Backend& be_;
    };

    // The model of the slot goes (a swap or an idle unload): the parts built in the lent range are dropped and the
    // range is returned on the engine thread, between two calls, before the engine and the backend are destroyed. The
    // next call finds the new engine, hooks it, and builds anew, or the page reads on the CPU.
    void release() {
        if (Engine* e = engine()) {
            e->run_on_card([this](backend::Backend&) { take_back(); });
            e->on_chat_waiting({});
        } else {
            std::function<void()> drop;
            {
                std::lock_guard lk(mu_);
                drop = drop_;
            }
            if (drop) drop();
            open_ = false;
        }
        be_ = nullptr;
        hooked_ = false;
    }

    Engine* engine() const { return slot_ ? slot_->engine.get() : nullptr; }
    void close_loan() {
        if (open_ && be_) {
            const auto t0 = std::chrono::steady_clock::now();
            be_->return_scratch();
            return_ms_.store(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        open_ = false;
        if (Engine* e = engine()) e->set_card_loaned(false);
    }
    // Engine thread: what was built in the range goes first, then the range
    void take_back() {
        std::function<void()> drop;
        {
            std::lock_guard lk(mu_);
            drop = drop_;
        }
        if (drop) drop();
        close_loan();
    }

    std::shared_ptr<ModelSlot> slot_;
    std::function<int64_t()> room_;  // free memory beyond the reserve of the desktop, for a backend without slots
    LoadProbe probe_;
    const std::atomic<bool>* stop_;
    std::shared_ptr<mineru::GpuHost> alone_;  // the reader on its own memory while no engine runs
    std::mutex mu_;
    std::function<void()> drop_;
    backend::Backend* be_ = nullptr;  // engine thread
    bool open_ = false;               // engine thread: a loan is open
    std::atomic<double> return_ms_{0};
    std::atomic<bool> hooked_{false};  // reader thread
};

}  // namespace

bool wait_load_end(const LoadProbe& probe, std::chrono::milliseconds max, const std::atomic<bool>* stop) {
    const auto end = std::chrono::steady_clock::now() + max;
    while (probe().loading) {
        if (stop && stop->load()) return true;
        if (std::chrono::steady_clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return true;
}

std::shared_ptr<mineru::GpuHost> make_engine_card_host(std::shared_ptr<ModelSlot> slot, std::function<int64_t()> room,
                                                       LoadProbe probe, const std::atomic<bool>* stop) {
    return std::make_shared<EngineCardHost>(std::move(slot), std::move(room), std::move(probe), stop);
}

}  // namespace tona::server
