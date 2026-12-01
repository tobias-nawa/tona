#include "backend/calibrate_costs.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "backend/cache_dir.h"
#include "backend/env.h"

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

    // Median time (ms) of `reps` passes over `k` slots of `w` tokens each, all committed; `fresh`: every slot is reset
    // before each pass (depth 0), else the slots keep growing by the committed tokens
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

    // Prompt of `depth` tokens in slots 0 to k - 1
    void deepen(int k, int depth, uint32_t vocab) {
        std::vector<int32_t> prompt(depth);
        for (int i = 0; i < depth; i++) prompt[i] = (int32_t)((uint64_t)(i + 1) * 2654435761u % vocab);
        for (int s = 0; s < k; s++) be.use_slot(s), be.reset(), be.prefill(prompt.data(), depth, nullptr);
    }
};

std::string cache_path(uint64_t key) {
    const std::string dir = cache_dir();
    if (key == 0 || dir.empty() || env::integer("TONA_COSTS_CACHE", 1) == 0) return {};
    char name[64];
    std::snprintf(name, sizeof name, "/pass-costs-%016llx.txt", (unsigned long long)key);
    return dir + name;
}

bool sane(const PassCosts& c) {
    for (int w = 1; w <= BMAX; w++)
        if (!std::isfinite(c.pass[w]) || c.pass[w] <= 0 || c.pass[w] < c.pass[w - 1]) return false;
    return c.multi_slot >= 0 && c.depth_ms >= 0 && c.scan_ms >= 0 && c.slot_depth_ms >= 0 &&
           std::isfinite(c.multi_slot + c.depth_ms + c.scan_ms + c.slot_depth_ms);
}

bool load_cached(const std::string& path, PassCosts& c) {
    std::ifstream f(path);
    std::string tag;
    if (path.empty() || !(f >> tag) || tag != "tona-pass-costs-2") return false;
    for (int w = 1; w <= BMAX; w++) f >> c.pass[w];
    f >> c.multi_slot >> c.depth_ms >> c.scan_ms >> c.slot_depth_ms;
    std::copy(c.pass, c.pass + BMAX + 1, c.multi);
    return f && sane(c);
}

void store_cached(const std::string& path, const PassCosts& c) {
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::ofstream f(path, std::ios::trunc);
    f << "tona-pass-costs-2\n";
    for (int w = 1; w <= BMAX; w++) f << c.pass[w] << ' ';
    f << '\n' << c.multi_slot << ' ' << c.depth_ms << ' ' << c.scan_ms << ' ' << c.slot_depth_ms << '\n';
}

}  // namespace

PassCosts calibrate_pass_costs(Backend& be, uint32_t vocab, const CalibrateOptions& opt) {
    CalibrateOptions o = opt;
    if (!o.now) o.now = steady_s;
    PassCosts c;
    const std::string cached = cache_path(o.cache_key);
    if (load_cached(cached, c)) return c;
    c = PassCosts{};
    const int was = be.slot();
    const int k_max = std::min(2, be.seqs());
    Timer t{be, o, std::vector<int32_t>(BMAX)};
    for (int i = 0; i < BMAX; i++) t.tok[i] = (int32_t)((uint64_t)(i + 1) * 2654435761u % vocab);
    t.pass_ms(1, 4, true);  // the weights are read in, the pipelines built
    for (int w = 1; w <= BMAX; w++) c.pass[w] = std::max(t.pass_ms(1, w, true), c.pass[w - 1]);
    std::copy(c.pass, c.pass + BMAX + 1, c.multi);
    // The slots the server runs (up to 4) at depth 0: what each further slot adds without the depth; the distinct
    // experts of the conversations grow with the slot count, so the number is taken at the count that is used
    const auto flat_ms = [&](int k) {
        std::vector<double> flat;
        for (int w = 1; k * w <= BMAX; w++) flat.push_back((t.pass_ms(k, w, true) - c.pass[k * w]) / (k - 1));
        return std::max(0.0, median(flat));
    };
    const int k_flat = std::min(4, be.seqs());
    if (k_flat >= 2) c.multi_slot = flat_ms(k_flat);
    const double flat2 = k_flat == 2 ? c.multi_slot : k_flat > 2 ? flat_ms(2) : 0.0;
    // A context too short for a deep point gets no depth terms: a point below 256 positions is inside the noise
    const int depth = (int)std::min<int64_t>(o.depth, be.max_ctx() / 2);
    if (depth >= 256) {
        t.deepen(k_max, depth, vocab);
        // One slot: (t - t0(N)) / (pos / 1000) = a N + b, least squares over the widths 1, 2, 4 and 8 (b: the scan of
        // the cache, which the tokens of one slot share)
        double sn = 0, sy = 0, snn = 0, sny = 0;
        for (int w : {1, 2, 4, 8}) {
            be.use_slot(0);
            const double pos = (double)be.pos() + 3.0 * w;
            const double y = (t.pass_ms(1, w, false) - c.pass[w]) / (pos / 1000.0);
            sn += w, sy += y, snn += (double)w * w, sny += w * y;
        }
        c.depth_ms = std::max(0.0, (4 * sny - sn * sy) / (4 * snn - sn * sn));
        c.scan_ms = std::max(0.0, (sy - c.depth_ms * sn) / 4);
        // Two slots, both deep: what is left after t0, the flat time and the tokens at depth is the cache of the
        // further slot
        if (k_max == 2) {
            std::vector<double> rest;
            for (int w : {1, 2, 4}) {
                be.use_slot(1);
                const double pos = (double)be.pos() + 3.0 * w;
                const double tokens = (c.depth_ms * 2 * w + 2 * c.scan_ms) * pos / 1000.0;
                rest.push_back((t.pass_ms(2, w, false) - c.pass[2 * w] - flat2 - tokens) / (pos / 1000.0));
            }
            c.slot_depth_ms = std::max(0.0, median(rest));
        }
    }
    for (int s = 0; s < k_max; s++) be.use_slot(s), be.reset();
    be.use_slot(was);
    store_cached(cached, c);
    return c;
}

}  // namespace tona::backend
