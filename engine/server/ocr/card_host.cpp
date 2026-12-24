// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/ocr/card_host.h"

#include <mutex>

namespace tona::server {

namespace {

class EngineCardHost final : public mineru::GpuHost {
public:
    EngineCardHost(std::shared_ptr<ModelSlot> slot, std::function<int64_t()> room)
        : slot_(std::move(slot)), room_(std::move(room)) {}
    ~EngineCardHost() override {
        if (Engine* e = engine()) {
            e->run_on_card([this](backend::Backend&) { take_back(); });
            e->on_chat_waiting({});
        }
    }

    bool run(const std::function<void(mineru::CardCtx&)>& fn) override {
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
    bool wait_free(std::chrono::milliseconds max) override {
        Engine* e = engine();
        return e && e->wait_no_chat(max);
    }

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

    Engine* engine() const { return slot_ ? slot_->engine.get() : nullptr; }
    void close_loan() {
        if (open_ && be_) be_->return_scratch();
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
    std::mutex mu_;
    std::function<void()> drop_;
    backend::Backend* be_ = nullptr;  // engine thread
    bool open_ = false;               // engine thread: a loan is open
    bool hooked_ = false;             // reader thread
};

}  // namespace

std::shared_ptr<mineru::GpuHost> make_engine_card_host(std::shared_ptr<ModelSlot> slot, std::function<int64_t()> room) {
    return std::make_shared<EngineCardHost>(std::move(slot), std::move(room));
}

}  // namespace tona::server
