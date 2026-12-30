// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Misses of an offloaded MoE layer that the GPU computes after a PCIe copy instead of the CPU: shared by the three
// offload engines (offload.cu, q4_seq.cu, nh_seq.cu), which differ only in how an expert is copied.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/share_model.h"
#include "base/env.h"

namespace tona::cuda {

// The routing of one layer as the engine's plan_layer saw it
struct PromoteView {
    LruCache& cache;
    std::vector<uint8_t>& pinned;  // experts of this pass and victims already chosen
    std::vector<int>& miss_pos;    // expert -> index in plan.cpu_exps, rebuilt for the misses left to the CPU
    const int* ids;                // [nb][nu] routed experts
    int* tmap;                     // [nb][nu] -> work index, -1 for a miss
    int* g_slots;                  // work list of the GPU: slot ...
    int* g_xidx;                   // ... and token
    int nb, nu;
};

// Weights of a calibration call: expert i gets t of the nb tokens (tokens i, i + 1, ... modulo nb), the others 0
template <class PlanT>
void calibration_weights(PlanT& lp, int n, int nb, int t) {
    lp.cpu_w.assign(static_cast<size_t>(n) * nb, 0.0f);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < t; ++j) lp.cpu_w[static_cast<size_t>((i + j) % nb) * n + i] = 1.0f;
}

// The three tensors of one expert (gate, up, down) from pinned host memory into a slot of the layer's VRAM arena
template <class DevMoeT, class HostExpsT>
void copy_expert_gud(const DevMoeT& dm, const HostExpsT& he, int e, int slot, cudaStream_t cst) {
    cuda_check(cudaMemcpyAsync(dm.gate_exps.mut_ptr() + static_cast<int64_t>(slot) * dm.gate_exps.exp_bytes,
                               he.gate + static_cast<int64_t>(e) * he.gate_eb, he.gate_eb, cudaMemcpyHostToDevice, cst),
               "promote gate");
    cuda_check(cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(slot) * dm.up_exps.exp_bytes,
                               he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
               "promote up");
    cuda_check(cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(slot) * dm.down_exps.exp_bytes,
                               he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb, cudaMemcpyHostToDevice, cst),
               "promote down");
}

// The two tensors of one expert (up, down) from pinned host memory into a slot of the layer's VRAM range
template <class DevMoeT, class HostExpsT>
void copy_expert_ud(const DevMoeT& dm, const HostExpsT& he, int e, int slot, cudaStream_t cst) {
    cuda_check(cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(slot) * dm.up_exps.exp_bytes,
                               he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
               "copy up");
    cuda_check(cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(slot) * dm.down_exps.exp_bytes,
                               he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb, cudaMemcpyHostToDevice, cst),
               "copy down");
}

// The timed CPU calls of one wait mode (ms): n experts, tokens per expert t, tokens in the pass nb
struct CpuPrices {
    double cpu1 = 0;    // 1 expert, 1 token
    double cpu4 = 0;    // 4 experts, 1 token each
    double cpu1t2 = 0;  // 1 expert, 2 tokens
    double cpu4t2 = 0;  // 4 experts, 2 tokens each
    double cpu4w = 0;   // 4 experts, 1 token each, in a pass of kWide tokens
};
constexpr int kWide = 8;
// Share of the CPU call of one expert that a later hit of a promoted expert saves, taken off the price of its copy. Not
// derived from a hit rate: 0.5 and 1.0 gave the same pass time on the RTX 4090 (plateau, Coder and Bolt W4 -2.2 and
// -2.8 % against 0; research/measurements/2026-12-01-cuda-promote-bonus-4090.md), 0.5 is the smaller change.
// TONA_CUDA_PROMOTE_REUSE overrides.
constexpr double kPromoteReuse = 0.5;

// The model prices (fixed call, per expert, per further token of an expert, per token of the pass) of the timed calls
inline void fill_prices(const CpuPrices& p, double& c0, double& per, double& tok, double& nbp) {
    const double per2 = std::max(0.0, (p.cpu4t2 - p.cpu1t2) / 3.0);
    per = std::max(0.0, (p.cpu4 - p.cpu1) / 3.0);
    tok = std::max(0.0, per2 - per);
    nbp = std::max(0.0, (p.cpu4w - p.cpu4) / (kWide - 1.0));
    c0 = std::max(0.0, p.cpu1 - per);
}

// Times the copy of `n_copy` experts (copy_one(i) enqueues one, the stream is synchronized here) and the CPU call for 1
// and 4 experts at 1 and 2 tokens per expert and in a wide pass (cpu_run(n, nb, t): n misses with t of the nb
// synthetic tokens each, returns when done). The copy is
// robust_median of five samples after one thrown away, the CPU calls are robust_min of nine (share_model.h).
template <class CopyOne, class CpuRun>
ShareModel measure_share(CopyOne&& copy_one, CpuRun&& cpu_run, cudaStream_t st) {
    using Clock = std::chrono::steady_clock;
    const auto timed = [](auto&& f) {
        const auto t0 = Clock::now();
        f();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    constexpr int kCopies = 16;
    ShareModel m;
    const double copy_ms = robust_median([&] {
        return timed([&] {
            for (int i = 0; i < kCopies; ++i) copy_one(i);
            cuda_check(cudaStreamSynchronize(st), "share calibration copy");
        });
    });
    // On a thread of its own: libgomp keeps the team of the thread that opens a region, and a team opened here would
    // stay parked next to the team of the generator thread that computes the misses later.
    const auto cpu_prices = [&](cpu::TeamPool::WaitMode mode, double gap_us) {
        CpuPrices p;
        cpu::TeamPool::instance().force_mode(mode);
        // TONA_CUDA_CAL=median: the previous rule (median of five), for A/B runs
        const char* rule = std::getenv("TONA_CUDA_CAL");
        const bool median = rule != nullptr && std::string(rule) == "median";
        const auto cpu_ms = [&](int n, int nb, int t) {
            // A gap like the one between two calls of a pass, so a passive team parks as it does there (gap_us)
            const auto one = [&] {
                const auto t0 = Clock::now();
                while (std::chrono::duration<double, std::micro>(Clock::now() - t0).count() < gap_us) {
                }
                return timed([&] { cpu_run(n, nb, t); });
            };
            return median ? robust_median(one) : robust_min(one);
        };
        // The prices at 1 and at 2 tokens per expert, where a verify pass of 4 to 8 tokens sends its misses
        // (tokens_per_miss), not the 6 of a linear extrapolation; the width of the pass is priced apart (cpu_nb)
        p.cpu1 = cpu_ms(1, 1, 1);
        p.cpu4 = cpu_ms(4, 1, 1);
        p.cpu1t2 = cpu_ms(1, 2, 2);
        p.cpu4t2 = cpu_ms(4, 2, 2);
        p.cpu4w = cpu_ms(4, kWide, 1);  // the same 4 pairs in a pass of kWide tokens: what the width of the pass costs
        return p;
    };
    // The gap of the parked prices: TONA_CUDA_CAL_GAP_US pins it (0: back to back); otherwise the engine takes the hot
    // or the parked prices by the layer time it measures (ShareModel::at): a team that is called again within the
    // time it spins before it parks has not parked, which is the case of a model with layers of 0.2 ms (Bolt on the
    // RTX 4090 VM: 3 times too high a price at a fixed gap of 300 us, #136)
    constexpr double kPark = 300.0;
    const double pinned = static_cast<double>(env::integer("TONA_CUDA_CAL_GAP_US", -1));
    CpuPrices parked, spun, hot;
    std::thread([&] {
        spun = cpu_prices(cpu::TeamPool::WaitMode::Spin, 0.0);
        parked = cpu_prices(cpu::TeamPool::WaitMode::Passive, pinned >= 0.0 ? pinned : kPark);
        if (pinned < 0.0) {
            hot = cpu_prices(cpu::TeamPool::WaitMode::Passive, 0.0);
            // The shortest gap after which one call takes 1.5 times the hot one: the team has parked by then
            for (const double gap : {20.0, 40.0, 80.0, 160.0}) {
                if (cpu_prices(cpu::TeamPool::WaitMode::Passive, gap).cpu1 > 1.5 * hot.cpu1) {
                    m.park_us = gap;
                    break;
                }
            }
            if (m.park_us == 0.0) m.park_us = kPark;
        }
        cpu::TeamPool::instance().force_mode(cpu::TeamPool::WaitMode::Adaptive);
    }).join();
    fill_prices(parked, m.cpu0, m.cpu_per, m.cpu_tok, m.cpu_nb);
    fill_prices(spun, m.spin_cpu0, m.spin_cpu_per, m.spin_cpu_tok, m.spin_cpu_nb);
    if (m.park_us > 0.0) fill_prices(hot, m.hot_cpu0, m.hot_cpu_per, m.hot_cpu_tok, m.hot_cpu_nb);
    m.has_spin = spun.cpu1 > 0;
    m.pcie_per = copy_ms / kCopies;
    m.promote_reuse = env::number("TONA_CUDA_PROMOTE_REUSE", kPromoteReuse);
    const double cpu1 = parked.cpu1;
    m.valid = m.pcie_per > 0 && cpu1 > 0;
    return m;
}

// One line at startup: what the split of the misses is based on
inline void log_share(const char* engine, const ShareModel& m) {
    std::fprintf(stderr,
                 "cuda %s: miss share model cpu %.3f + %.3f ms per expert (+ %.3f per further token, %.3f per pass "
                 "token), copy %.3f ms per "
                 "expert (1 token, n = 1: keep %d of 1, 4: %d, 8: %d; 6 tokens: %d, %d, %d)\n",
                 engine, m.cpu0, m.cpu_per, m.cpu_tok, m.cpu_nb, m.pcie_per, m.keep_for(1), m.keep_for(4),
                 m.keep_for(8), m.keep_for(1, 6), m.keep_for(4, 6), m.keep_for(8, 6));
    if (m.park_us > 0.0)
        std::fprintf(stderr,
                     "cuda %s: a passive team parks after %.0f us; calls closer than that cost %.3f + %.3f ms\n",
                     engine, m.park_us, m.hot_cpu0, m.hot_cpu_per);
    if (!m.has_spin) return;
    const ShareModel s = m.at(true);
    std::fprintf(
        stderr,
        "cuda %s: with the CPU team spinning: cpu %.3f + %.3f ms per expert (+ %.3f), keep 6 tokens: %d, %d, %d\n",
        engine, s.cpu0, s.cpu_per, s.cpu_tok, s.keep_for(1, 6), s.keep_for(4, 6), s.keep_for(8, 6));
}

class MissPromoter {
public:
    void init(size_t n_expert) { slot_of_.assign(n_expert, -1); }

    // Moves all but `keep` of plan.cpu_exps into victim slots: copy(expert, slot) enqueues the host-to-device copies on
    // the copy stream, the work of the moved experts goes into the GPU list. Returns how many were moved; the caller
    // records its fill event on the copy stream when it is > 0, before the compute stream launches the layer.
    template <class PlanT, class CopyFn>
    int run(const PromoteView& v, int keep, PlanT& plan, CopyFn&& copy) {
        const int n_move = static_cast<int>(plan.cpu_exps.size()) - keep;
        kept_.clear();
        int moved = 0;
        for (int i = 0; i < static_cast<int>(plan.cpu_exps.size()); ++i) {
            const int e = plan.cpu_exps[i];
            const int slot = i < n_move ? v.cache.pick_victim(v.pinned) : -1;
            if (slot < 0) {
                kept_.push_back(e);
                continue;
            }
            const int old_e = v.cache.slot_expert(slot);
            if (old_e >= 0) v.pinned[old_e] = 1;
            v.pinned[e] = 1;
            copy(e, slot);
            v.cache.install(slot, e);
            slot_of_[e] = slot;
            ++moved;
        }
        for (int b = 0; b < v.nb; ++b) {
            for (int k = 0; k < v.nu; ++k) {
                const int e = v.ids[b * v.nu + k];
                if (v.tmap[b * v.nu + k] >= 0 || slot_of_[e] < 0) continue;
                const int widx = plan.n_gpu_work++;
                v.g_slots[widx] = slot_of_[e];
                v.g_xidx[widx] = b;
                v.tmap[b * v.nu + k] = widx;
            }
        }
        for (const int e : plan.cpu_exps) slot_of_[e] = -1;
        plan.cpu_exps = kept_;
        std::fill(v.miss_pos.begin(), v.miss_pos.end(), -1);
        for (int i = 0; i < static_cast<int>(kept_.size()); ++i) v.miss_pos[kept_[i]] = i;
        return moved;
    }

private:
    std::vector<int> slot_of_, kept_;
};

}  // namespace tona::cuda
