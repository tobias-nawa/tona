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

#include "backend/cuda/device.h"
#include "backend/cuda/plan.h"
#include "backend/cuda/share_model.h"
#include "backend/env.h"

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

// The three tensors of one expert (gate, up, down) from pinned host memory into a slot of the layer's VRAM arena
template <class DevMoeT, class HostExpsT>
void copy_expert_gud(const DevMoeT& dm, const HostExpsT& he, int e, int slot, cudaStream_t cst) {
    cuda_check(cudaMemcpyAsync(dm.gate_exps.mut_ptr() + static_cast<int64_t>(slot) * he.gate_eb,
                               he.gate + static_cast<int64_t>(e) * he.gate_eb, he.gate_eb, cudaMemcpyHostToDevice, cst),
               "promote gate");
    cuda_check(cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(slot) * he.up_eb,
                               he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
               "promote up");
    cuda_check(cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(slot) * he.down_eb,
                               he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb, cudaMemcpyHostToDevice, cst),
               "promote down");
}

// Times the copy of `n_copy` experts (copy_one(i) enqueues one, the stream is synchronized here) and the CPU call for 1
// and 4 experts (cpu_run(n, nb) computes n misses of nb synthetic tokens and returns when done). The copy is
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
    struct CpuPrices {
        double cpu1 = 0, cpu4 = 0, cpu4t = 0;
    };
    const auto cpu_prices = [&](cpu::TeamPool::WaitMode mode, double gap_us) {
        CpuPrices p;
        cpu::TeamPool::instance().force_mode(mode);
        // TONA_CUDA_CAL=median: the previous rule (median of five), for A/B runs
        const char* rule = std::getenv("TONA_CUDA_CAL");
        const bool median = rule != nullptr && std::string(rule) == "median";
        const auto cpu_ms = [&](int n, int nb) {
            // A gap like the one between two calls of a pass, so a passive team parks as it does there (gap_us)
            const auto one = [&] {
                const auto t0 = Clock::now();
                while (std::chrono::duration<double, std::micro>(Clock::now() - t0).count() < gap_us) {
                }
                return timed([&] { cpu_run(n, nb); });
            };
            return median ? robust_median(one) : robust_min(one);
        };
        constexpr int kTokens = 6;  // a pass of the speculative decode computes about 6 tokens, they share the misses
        p.cpu1 = cpu_ms(1, 1);
        p.cpu4 = cpu_ms(4, 1);
        p.cpu4t = cpu_ms(4, kTokens);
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
    constexpr double kTok = 6 - 1;
    const auto fill = [&](const CpuPrices& p, double& c0, double& per, double& tok) {
        tok = std::max(0.0, (p.cpu4t - p.cpu4) / (4.0 * kTok));
        per = std::max(0.0, (p.cpu4 - p.cpu1) / 3.0);
        c0 = std::max(0.0, p.cpu1 - per);
    };
    fill(parked, m.cpu0, m.cpu_per, m.cpu_tok);
    fill(spun, m.spin_cpu0, m.spin_cpu_per, m.spin_cpu_tok);
    if (m.park_us > 0.0) fill(hot, m.hot_cpu0, m.hot_cpu_per, m.hot_cpu_tok);
    m.has_spin = spun.cpu1 > 0;
    m.pcie_per = copy_ms / kCopies;
    const double cpu1 = parked.cpu1;
    m.valid = m.pcie_per > 0 && cpu1 > 0;
    return m;
}

// One line at startup: what the split of the misses is based on
inline void log_share(const char* engine, const ShareModel& m) {
    std::fprintf(stderr,
                 "cuda %s: miss share model cpu %.3f + %.3f ms per expert (+ %.3f per further token), copy %.3f ms per "
                 "expert (1 token, n = 1: keep %d of 1, 4: %d, 8: %d; 6 tokens: %d, %d, %d)\n",
                 engine, m.cpu0, m.cpu_per, m.cpu_tok, m.pcie_per, m.keep_for(1), m.keep_for(4), m.keep_for(8),
                 m.keep_for(1, 6), m.keep_for(4, 6), m.keep_for(8, 6));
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
