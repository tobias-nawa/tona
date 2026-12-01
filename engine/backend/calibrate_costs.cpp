#include "backend/calibrate_costs.h"

#include <algorithm>
#include <chrono>
#include <vector>

namespace tona::backend {

namespace {

double steady_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Timer {
    Backend& be;
    const CalibrateOptions& o;
    std::vector<int32_t> tok;

    // Median time (ms) of `reps` passes over `k` slots of `w` tokens each, every slot reset first when `fresh`, all
    // committed
    double pass_ms(int k, int w, bool fresh) {
        std::vector<int> slot(k), n(k, w);
        for (int s = 0; s < k; s++) slot[s] = s;
        std::vector<double> ms;
        for (int r = 0; r < o.reps; r++) {
            if (fresh)
                for (int s : slot) be.use_slot(s), be.reset();
            const double t0 = o.now();
            be.forward_multi(slot.data(), n.data(), k, tok.data());
            for (int s : slot) be.use_slot(s), be.commit(w);
            ms.push_back((o.now() - t0) * 1e3);
        }
        return median(ms);
    }
};

}  // namespace

PassCosts calibrate_pass_costs(Backend& be, uint32_t vocab, const CalibrateOptions& opt) {
    CalibrateOptions o = opt;
    if (!o.now) o.now = steady_s;
    const int was = be.slot();
    Timer t{be, o, std::vector<int32_t>(BMAX)};
    for (int i = 0; i < BMAX; i++) t.tok[i] = (int32_t)((uint64_t)(i + 1) * 2654435761u % vocab);
    PassCosts c;
    t.pass_ms(1, 4, true);  // the weights are read in, the pipelines built
    for (int w = 1; w <= BMAX; w++) c.pass[w] = std::max(t.pass_ms(1, w, true), c.pass[w - 1]);
    std::copy(c.pass, c.pass + BMAX + 1, c.multi);
    if (be.seqs() >= 2) {
        std::vector<double> extra;
        for (int w = 1; 2 * w <= BMAX; w++) extra.push_back(t.pass_ms(2, w, true) - c.pass[2 * w]);
        c.multi_slot = std::max(0.0, median(extra));
    }
    be.use_slot(0), be.reset();
    // A context too short for a deep point gets no depth term: a point below 256 positions is inside the noise
    const int depth = (int)std::min<int64_t>(o.depth, be.max_ctx() / 2);
    if (depth >= 256) {
        std::vector<int32_t> prompt(depth);
        for (int i = 0; i < depth; i++) prompt[i] = (int32_t)((uint64_t)(i + 1) * 2654435761u % vocab);
        be.prefill(prompt.data(), depth, nullptr);
        std::vector<double> slope;
        for (int w : {2, 4, 8}) {
            const double pos = (double)be.pos() + 0.5 * o.reps * w;
            slope.push_back((t.pass_ms(1, w, false) - c.pass[w]) / (w * pos / 1000.0));
        }
        c.depth_ms = std::max(0.0, median(slope));
    }
    for (int s = 0; s < std::min(2, be.seqs()); s++) be.use_slot(s), be.reset();
    be.use_slot(was);
    return c;
}

}  // namespace tona::backend
