// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/ocr/standalone_host.h"

#include <algorithm>
#include <mutex>

namespace tona::server {

namespace {

class StandaloneCardHost final : public mineru::GpuHost {
public:
    StandaloneCardHost(std::function<int64_t()> available, LoadProbe probe, const std::atomic<bool>* stop)
        : available_(std::move(available)), probe_(std::move(probe)), stop_(stop) {}
    bool run(const std::function<void(mineru::CardCtx&)>& fn) override {
        std::lock_guard lk(mu_);
        if (probe_ && probe_().loading) return false;  // the load takes the memory first
        Ctx ctx{available_};
        fn(ctx);
        return true;
    }
    void on_take_back(std::function<void()>) override {}
    bool wait_free(std::chrono::milliseconds max) override { return !probe_ || wait_load_end(probe_, max, stop_); }
    mineru::HostLoad load_state() override {
        const LoadInfo l = probe_ ? probe_() : LoadInfo{};
        return {l.loading, l.remaining_ms};
    }
    bool wait_loaded(std::chrono::milliseconds max) override { return !probe_ || wait_load_end(probe_, max, stop_); }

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
    LoadProbe probe_;
    const std::atomic<bool>* stop_;
};

}  // namespace

std::shared_ptr<mineru::GpuHost> make_standalone_card_host(std::function<int64_t()> available, LoadProbe probe,
                                                           const std::atomic<bool>* stop) {
    return std::make_shared<StandaloneCardHost>(std::move(available), std::move(probe), stop);
}

}  // namespace tona::server
