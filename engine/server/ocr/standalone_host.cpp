// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/ocr/standalone_host.h"

#include <algorithm>
#include <mutex>

namespace tona::server {

namespace {

class StandaloneCardHost final : public mineru::GpuHost {
public:
    explicit StandaloneCardHost(std::function<int64_t()> available) : available_(std::move(available)) {}
    bool run(const std::function<void(mineru::CardCtx&)>& fn) override {
        std::lock_guard lk(mu_);
        Ctx ctx{available_};
        fn(ctx);
        return true;
    }
    void on_take_back(std::function<void()>) override {}
    bool wait_free(std::chrono::milliseconds) override { return true; }

private:
    class Ctx final : public mineru::CardCtx {
    public:
        explicit Ctx(const std::function<int64_t()>& available) : available_(available) {}
        mineru::GpuArena lend(size_t bytes) override {
            const int64_t room = available_ ? available_() : 0;
            return room >= static_cast<int64_t>(bytes) ? mineru::GpuArena{nullptr, bytes} : mineru::GpuArena{};
        }
        size_t lendable() const override {
            return available_ ? static_cast<size_t>(std::max<int64_t>(0, available_())) : 0;
        }

    private:
        const std::function<int64_t()>& available_;
    };
    std::mutex mu_;
    std::function<int64_t()> available_;
};

}  // namespace

std::shared_ptr<mineru::GpuHost> make_standalone_card_host(std::function<int64_t()> available) {
    return std::make_shared<StandaloneCardHost>(std::move(available));
}

}  // namespace tona::server
