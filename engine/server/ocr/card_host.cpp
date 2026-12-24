// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/ocr/card_host.h"

#include <mutex>

namespace tona::server {

namespace {

class EngineCardHost final : public mineru::GpuHost {
public:
    explicit EngineCardHost(std::shared_ptr<ModelSlot> slot) : slot_(std::move(slot)) {}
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
            if (!p) return {};
            host_.open_ = true;
            return {p, bytes};
        }

    private:
        EngineCardHost& host_;
        backend::Backend& be_;
    };

    Engine* engine() const { return slot_ ? slot_->engine.get() : nullptr; }
    void close_loan() {
        if (open_ && be_) be_->return_scratch();
        open_ = false;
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
    std::mutex mu_;
    std::function<void()> drop_;
    backend::Backend* be_ = nullptr;  // engine thread
    bool open_ = false;               // engine thread: a loan is open
    bool hooked_ = false;             // reader thread
};

}  // namespace

std::shared_ptr<mineru::GpuHost> make_engine_card_host(std::shared_ptr<ModelSlot> slot) {
    return std::make_shared<EngineCardHost>(std::move(slot));
}

}  // namespace tona::server
