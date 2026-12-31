// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "base/mem_pressure.h"

#include <cstdio>
#include <string>

#include "base/env.h"

#if defined(__APPLE__)
#include <dispatch/dispatch.h>

#include <atomic>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace tona::mem_pressure {

namespace {

bool parse_avg10(std::string_view line, double& out) {
    const size_t pos = line.find("avg10=");
    if (pos == std::string_view::npos) return false;
    const char* b = line.data() + pos + 6;
    const char* e = line.data() + line.size();
    const char* sp = b;
    while (sp < e && *sp != ' ' && *sp != '\t' && *sp != '\r' && *sp != '\n') ++sp;
    double v = 0.0;
    if (env::read_double(b, sp, v) != sp) return false;
    out = v;
    return true;
}

#if defined(__linux__)
std::string read_small_file(const char* path) {
    std::string out;
    if (FILE* f = std::fopen(path, "r")) {
        char buf[1024];
        size_t n = 0;
        do {
            n = std::fread(buf, 1, sizeof buf, f);
            out.append(buf, n);
        } while (n == sizeof buf && out.size() < 4096);
        std::fclose(f);
    }
    return out;
}
#endif

}  // namespace

const char* level_name(Level level) {
    switch (level) {
        case Level::Tight:
            return "tight";
        case Level::Critical:
            return "critical";
        case Level::Normal:
            break;
    }
    return "normal";
}

PsiMemory parse_psi_memory(std::string_view text) {
    PsiMemory out;
    size_t at = 0;
    while (at < text.size()) {
        const size_t nl = text.find('\n', at);
        const std::string_view line = text.substr(at, nl == std::string_view::npos ? text.size() - at : nl - at);
        if (line.starts_with("some ") && parse_avg10(line, out.some_avg10)) out.valid = true;
        if (line.starts_with("full ") && parse_avg10(line, out.full_avg10)) out.valid = true;
        if (nl == std::string_view::npos) break;
        at = nl + 1;
    }
    return out;
}

Level evaluate_level(const PsiMemory& psi, double free_bytes, double reserve_bytes, bool os_warn, bool os_critical) {
    const bool ram_known = reserve_bytes > 0.0 && free_bytes >= 0.0;
    const bool psi_crit = psi.valid && (psi.some_avg10 > 50.0 || psi.full_avg10 > 10.0);
    const bool ram_crit = ram_known && free_bytes < reserve_bytes * kCriticalFreeFraction;
    if (os_critical || psi_crit || ram_crit) return Level::Critical;

    const bool psi_tight = psi.valid && psi.some_avg10 > 20.0;
    const bool ram_tight = ram_known && free_bytes < reserve_bytes * kTightFreeFraction;
    if (os_warn || psi_tight || ram_tight) return Level::Tight;
    return Level::Normal;
}

#if defined(__APPLE__)
struct OsMonitor::Impl {
    struct Shared {
        std::atomic<uintptr_t> level{DISPATCH_MEMORYPRESSURE_NORMAL};
    };
    struct Context {
        std::shared_ptr<Shared> shared;
        dispatch_source_t src = nullptr;
    };

    static void on_event(void* raw) {
        auto* ctx = static_cast<Context*>(raw);
        if (ctx && ctx->src) ctx->shared->level.store(dispatch_source_get_data(ctx->src), std::memory_order_relaxed);
    }

    static void on_cancel(void* raw) { delete static_cast<Context*>(raw); }

    std::shared_ptr<Shared> shared = std::make_shared<Shared>();
    dispatch_source_t src = nullptr;

    Impl() {
        src = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        if (!src) return;
        auto* ctx = new Context{shared, src};
        dispatch_set_context(src, ctx);
        dispatch_source_set_event_handler_f(src, &Impl::on_event);
        dispatch_source_set_cancel_handler_f(src, &Impl::on_cancel);
        dispatch_resume(src);
    }

    ~Impl() {
        if (src) {
            dispatch_source_cancel(src);
            dispatch_release(src);
        }
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
};
#elif defined(_WIN32)
struct OsMonitor::Impl {
    HANDLE low_mem = nullptr;

    Impl() : low_mem(CreateMemoryResourceNotification(LowMemoryResourceNotification)) {}
    ~Impl() {
        if (low_mem) CloseHandle(low_mem);
    }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
};
#else
struct OsMonitor::Impl {};
#endif

OsMonitor::OsMonitor() : impl_(std::make_unique<Impl>()) {}
OsMonitor::~OsMonitor() = default;

Sample OsMonitor::sample(double free_bytes, double reserve_bytes) const {
    Sample s;
    s.free_bytes = free_bytes;
    s.reserve_bytes = reserve_bytes;
#if defined(__linux__)
    s.psi = parse_psi_memory(read_small_file("/proc/pressure/memory"));
#elif defined(__APPLE__)
    const uintptr_t lv = impl_->shared->level.load(std::memory_order_relaxed);
    s.os_warn = (lv & DISPATCH_MEMORYPRESSURE_WARN) != 0;
    s.os_critical = (lv & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0;
#elif defined(_WIN32)
    BOOL low = FALSE;
    if (impl_->low_mem && QueryMemoryResourceNotification(impl_->low_mem, &low)) s.os_warn = low != FALSE;
#endif
    s.level = evaluate_level(s.psi, free_bytes, reserve_bytes, s.os_warn, s.os_critical);
    return s;
}

Action Tracker::update(Level level, bool idle, bool has_stash) {
    if (!cfg_.enabled) return {};
    if (level == Level::Normal) {
        critical_streak_ = 0;
        unload_requested_ = false;
        return {};
    }
    if (level == Level::Tight) {
        critical_streak_ = 0;
        return {has_stash, false};
    }
    Action act{has_stash, false};
    if (!idle) {
        critical_streak_ = 0;
        return act;
    }
    critical_streak_++;
    if (!unload_requested_ && cfg_.critical_unload_ticks > 0 && critical_streak_ >= cfg_.critical_unload_ticks) {
        unload_requested_ = true;
        act.request_unload = true;
    }
    return act;
}

void Tracker::reset_idle() {
    critical_streak_ = 0;
    unload_requested_ = false;
}

}  // namespace tona::mem_pressure
