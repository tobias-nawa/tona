#include "backend/calibrate_costs.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

#include "backend/cache_dir.h"
#include "backend/env.h"

namespace tona::backend {

namespace {

constexpr int NF = 7;  // L, beta, gamma, s, c, a, w1
using Features = std::array<double, NF>;

double steady_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Distinct experts of n tokens: E (1 - (1 - k/E)^n); without the model's numbers one per token
double experts_active(const CalibrateOptions& o, int n) {
    if (o.experts <= 0 || o.experts_used <= 0) return n;
    return o.experts * (1.0 - std::pow(1.0 - (double)o.experts_used / o.experts, n));
}

Features features(const CalibrateOptions& o, int k, int w, double pos) {
    return {1.0,
            (double)k * w,
            experts_active(o, k * w),
            k - 1.0,
            k * pos / 1000.0,
            k * w * pos / 1000.0,
            w == 1 ? 1.0 : 0.0};
}

struct Sample {
    Features f;
    double ms;
};

// Least squares of ms over the features with relative weights (1 / ms) and the signs of the terms: everything but the
// single-token term is >= 0. Coordinate descent: seven unknowns, a few dozen points
std::array<double, NF> fit(const std::vector<Sample>& s) {
    std::array<double, NF> x{};
    std::vector<double> resid(s.size());
    for (size_t i = 0; i < s.size(); i++) resid[i] = s[i].ms;
    for (int sweep = 0; sweep < 4000; sweep++) {
        double moved = 0;
        for (int j = 0; j < NF; j++) {
            double num = 0, den = 0;
            for (size_t i = 0; i < s.size(); i++) {
                const double w = 1.0 / (s[i].ms * s[i].ms);
                num += w * s[i].f[j] * resid[i], den += w * s[i].f[j] * s[i].f[j];
            }
            if (den <= 0) continue;
            double nx = x[j] + num / den;
            if (j != NF - 1) nx = std::max(0.0, nx);
            const double d = nx - x[j];
            for (size_t i = 0; i < s.size(); i++) resid[i] -= d * s[i].f[j];
            x[j] = nx, moved = std::max(moved, std::fabs(d));
        }
        if (moved < 1e-9) break;
    }
    return x;
}

struct Timer {
    Backend& be;
    const CalibrateOptions& o;
    std::vector<int32_t> tok;
    std::vector<Sample> samples;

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

    // The widths that fit BMAX over k slots, each a sample at the mean position of the slots
    void sweep(int k, bool fresh) {
        for (int w = 1; k * w <= BMAX; w++) {
            double pos = 0;
            for (int s = 0; s < k; s++) be.use_slot(s), pos += (double)be.pos() / k;
            samples.push_back({features(o, k, w, fresh ? 0.0 : pos + 0.5 * o.reps * w), pass_ms(k, w, fresh)});
        }
    }

    // The rollback: a pass of w tokens of which m are kept, the time of the commit; reject_ms + reject_token_ms * m by
    // least squares over widths 2, 4 and 6 and the keeps 1 and w - 1 (a full commit costs nothing)
    void rollback(PassCosts& c) {
        double n = 0, sm = 0, smm = 0, sy = 0, smy = 0;
        be.use_slot(0);
        for (int w : {2, 4, 6})
            for (int m : {1, w - 1}) {
                std::vector<double> ms;
                for (int r = 0; r < o.reps; r++) {
                    be.reset();
                    be.forward(tok.data(), w);
                    const double t0 = o.now();
                    be.commit(m);
                    ms.push_back((o.now() - t0) * 1e3);
                }
                const double y = median(ms);
                n += 1, sm += m, smm += (double)m * m, sy += y, smy += m * y;
            }
        const double den = n * smm - sm * sm;
        c.reject_token_ms = std::max(0.0, (n * smy - sm * sy) / den);
        c.reject_ms = std::max(0.0, (sy - c.reject_token_ms * sm) / n);
    }

    // Slots 0 to k - 1 up to `depth` tokens
    void deepen(int k, int depth, uint32_t vocab) {
        for (int s = 0; s < k; s++) {
            be.use_slot(s);
            const int64_t have = be.pos();
            if (have >= depth) continue;
            std::vector<int32_t> prompt((size_t)(depth - have));
            for (size_t i = 0; i < prompt.size(); i++)
                prompt[i] = (int32_t)((uint64_t)(have + i + 1) * 2654435761u % vocab);
            be.prefill(prompt.data(), (int)prompt.size(), nullptr);
        }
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
    return c.multi_slot >= 0 && c.depth_ms >= 0 && c.scan_ms >= 0 && c.reject_ms >= 0 && c.reject_token_ms >= 0 &&
           std::isfinite(c.multi_slot + c.depth_ms + c.scan_ms + c.reject_ms + c.reject_token_ms);
}

bool load_cached(const std::string& path, PassCosts& c) {
    std::ifstream f(path);
    std::string tag;
    if (path.empty() || !(f >> tag) || tag != "tona-pass-costs-4") return false;
    for (int w = 1; w <= BMAX; w++) f >> c.pass[w];
    f >> c.multi_slot >> c.depth_ms >> c.scan_ms >> c.reject_ms >> c.reject_token_ms;
    std::copy(c.pass, c.pass + BMAX + 1, c.multi);
    return f && sane(c);
}

void store_cached(const std::string& path, const PassCosts& c) {
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::ofstream f(path, std::ios::trunc);
    f << "tona-pass-costs-4\n";
    for (int w = 1; w <= BMAX; w++) f << c.pass[w] << ' ';
    f << '\n'
      << c.multi_slot << ' ' << c.depth_ms << ' ' << c.scan_ms << ' ' << c.reject_ms << ' ' << c.reject_token_ms
      << '\n';
}

}  // namespace

PassCosts calibrate_pass_costs(Backend& be, uint32_t vocab, const CalibrateOptions& opt) {
    CalibrateOptions o = opt;
    if (!o.now) o.now = steady_s;
    PassCosts c;
    const std::string cached = cache_path(o.cache_key);
    if (load_cached(cached, c)) return c;
    const int was = be.slot();
    const int k_many = std::min(4, be.seqs());
    Timer t{be, o, std::vector<int32_t>(BMAX), {}};
    for (int i = 0; i < BMAX; i++) t.tok[i] = (int32_t)((uint64_t)(i + 1) * 2654435761u % vocab);
    t.pass_ms(1, 4, true);  // the weights are read in, the pipelines built
    // Depth 0 with one, two and the most slots: the fixed latency, the expert term and what a further slot adds
    t.sweep(1, true);
    t.rollback(c);
    if (be.seqs() >= 2) t.sweep(2, true);
    if (k_many > 2) t.sweep(k_many, true);
    // Deep: one slot at a quarter of the depth and at the depth, then two slots at the depth. A context too short for a
    // deep point gets no depth terms: below 256 positions the scan is inside the noise
    const int depth = (int)std::min<int64_t>(o.depth, be.max_ctx() / 2);
    if (depth >= 256) {
        be.use_slot(0), be.reset();
        t.deepen(1, depth / 4, vocab);
        t.sweep(1, false);
        t.deepen(1, depth, vocab);
        t.sweep(1, false);
        if (be.seqs() >= 2) {
            be.use_slot(1), be.reset();
            t.deepen(2, depth, vocab);
            t.sweep(2, false);
        }
    }
    const std::array<double, NF> x = fit(t.samples);
    // x: L, beta, gamma, s, c, a, w1; the table is the model for one slot at depth 0
    for (int w = 1; w <= BMAX; w++) {
        const Features f = features(o, 1, w, 0.0);
        double ms = 0;
        for (int j = 0; j < NF; j++) ms += x[j] * f[j];
        c.pass[w] = std::max(ms, c.pass[w - 1]);
    }
    std::copy(c.pass, c.pass + BMAX + 1, c.multi);
    c.multi_slot = x[3], c.scan_ms = x[4], c.depth_ms = x[5];
    for (int s = 0; s < std::min(2, be.seqs()); s++) be.use_slot(s), be.reset();
    be.use_slot(was);
    store_cached(cached, c);
    return c;
}

}  // namespace tona::backend
