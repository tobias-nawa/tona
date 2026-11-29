// Host-only model of how many misses of a layer the CPU should keep: see measure_share in miss_promote.h. No CUDA, so
// the host unit test covers it.
#pragma once
#include <algorithm>

namespace tona::cuda {

constexpr int kKeepAuto =
    -2;  // TONA_CUDA_CPU_KEEP unset: the split of ShareModel; -1: all on the CPU; k >= 0: k on the CPU

// What a miss costs on each side, measured once at startup (measure_share): the CPU computes `cpu_per` ms per expert
// after a fixed `cpu0` for the call, the copy engine moves one expert in `pcie_per` ms. The two overlap only partly
// (the GPU waits for the copies, the CPU shares the memory controller with them): a pass is charged the longer side
// plus kOverlapLoss of the shorter one.
struct ShareModel {
    double cpu0 = 0, cpu_per = 0, pcie_per = 0;
    bool valid = false;
    static constexpr double kOverlapLoss = 0.5;

    double cost(int n, int keep) const {
        const double cpu = keep > 0 ? cpu0 + cpu_per * keep : 0.0;
        const double gpu = pcie_per * (n - keep);
        return std::max(cpu, gpu) + kOverlapLoss * std::min(cpu, gpu);
    }

    // Misses left to the CPU out of n: the cheapest split, the smallest keep on a tie
    int keep_for(int n) const {
        int best = 0;
        double best_cost = cost(n, 0);
        for (int k = 1; k <= n; ++k) {
            const double c = cost(n, k);
            if (c < best_cost) best = k, best_cost = c;
        }
        return best;
    }
};

// Misses to leave to the CPU out of n (< 0: promote none)
inline int choose_keep(int setting, const ShareModel& m, int n) {
    if (setting >= 0 || setting == -1) return setting;
    return m.valid ? m.keep_for(n) : 0;
}

}  // namespace tona::cuda
