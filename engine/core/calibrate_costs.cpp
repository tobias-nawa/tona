#include "core/calibrate_costs.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <utility>
#include <vector>

#include "base/env.h"
#include "core/cache_dir.h"

namespace tona::backend {

namespace {

constexpr int NF = 7;  // L, beta, gamma, s, c, a, w1
constexpr int SCAN = 4;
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
// single-token term is >= 0; the scan term stays at `scan` when that is given (>= 0). Coordinate descent: seven
// unknowns, a few dozen points
std::array<double, NF> fit(const std::vector<Sample>& s, double scan) {
    std::array<double, NF> x{};
    std::vector<double> resid(s.size());
    for (size_t i = 0; i < s.size(); i++) resid[i] = s[i].ms;
    if (scan >= 0) {
        x[SCAN] = scan;
        for (size_t i = 0; i < s.size(); i++) resid[i] -= scan * s[i].f[SCAN];
    }
    for (int sweep = 0; sweep < 4000; sweep++) {
        double moved = 0;
        for (int j = 0; j < NF; j++) {
            if (j == SCAN && scan >= 0) continue;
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

}  // namespace

bool load_calibration(uint64_t key, PassCosts& c) {
    const std::string path = cache_path(key);
    std::ifstream f(path);
    std::string tag;
    if (path.empty() || !(f >> tag) || tag != "tona-pass-costs-4") return false;
    for (int w = 1; w <= BMAX; w++) f >> c.pass[w];
    f >> c.multi_slot >> c.depth_ms >> c.scan_ms >> c.reject_ms >> c.reject_token_ms;
    std::copy(c.pass, c.pass + BMAX + 1, c.multi);
    return f && sane(c);
}

void store_calibration(uint64_t key, const PassCosts& c) {
    const std::string path = cache_path(key);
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

struct CostCalibration::Impl {
    Backend& be;
    uint32_t vocab;
    CalibrateOptions o;
    std::vector<int32_t> tok;
    std::vector<Sample> samples;
    std::deque<std::function<void()>> plan;
    PassCosts result;
    bool begun = false;
    int depth = 0;
    double rb_n = 0, rb_m = 0, rb_mm = 0, rb_y = 0, rb_my = 0;

    Impl(Backend& b, uint32_t v, CalibrateOptions opt) : be(b), vocab(v), o(std::move(opt)), tok(BMAX) {
        if (!o.now) o.now = steady_s;
        for (int i = 0; i < BMAX; i++) tok[i] = (int32_t)((uint64_t)(i + 1) * 2654435761u % vocab);
        build_plan();
    }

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

    // A pass of w tokens per slot over k slots, as a sample at the mean position of the slots
    void point(int k, int w, bool fresh) {
        double pos = 0;
        for (int s = 0; s < k; s++) be.use_slot(s), pos += (double)be.pos() / k;
        samples.push_back({features(o, k, w, fresh ? 0.0 : pos + 0.5 * o.reps * w), pass_ms(k, w, fresh)});
    }

    // A pass of w tokens of which m are kept: the time of the commit (a full commit costs nothing)
    void rollback_point(int w, int m) {
        std::vector<double> ms;
        be.use_slot(0);
        for (int r = 0; r < o.reps; r++) {
            be.reset();
            be.forward(tok.data(), w);
            const double t0 = o.now();
            be.commit(m);
            ms.push_back((o.now() - t0) * 1e3);
        }
        const double y = median(ms);
        rb_n += 1, rb_m += m, rb_mm += (double)m * m, rb_y += y, rb_my += m * y;
    }

    // Slot s up to `target` tokens, `chunk` of them in this step; queues itself until it is there
    void deepen(int s, int target) {
        be.use_slot(s);
        const int64_t have = be.pos();
        if (have >= target) return;
        std::vector<int32_t> prompt((size_t)std::min<int64_t>(o.chunk, target - have));
        for (size_t i = 0; i < prompt.size(); i++)
            prompt[i] = (int32_t)((uint64_t)(have + (int64_t)i + 1) * 2654435761u % vocab);
        be.prefill(prompt.data(), (int)prompt.size(), nullptr);
        if (have + (int64_t)prompt.size() < target) plan.emplace_front([this, s, target] { deepen(s, target); });
    }

    void points(int k, bool fresh) {
        for (int w = 1; k * w <= BMAX; w++) plan.emplace_back([this, k, w, fresh] { point(k, w, fresh); });
    }
    void to_depth(int s, int target) {
        plan.emplace_back([this, s, target] { be.use_slot(s), be.reset(), deepen(s, target); });
    }

    void build_plan() {
        const int k_many = std::min(4, be.seqs());
        plan.emplace_back([this] { pass_ms(1, 4, true); });  // the weights are read in, the pipelines built
        points(1, true);
        for (int w : {2, 4, 6})
            for (int m : {1, w - 1}) plan.emplace_back([this, w, m] { rollback_point(w, m); });
        if (be.seqs() >= 2) points(2, true);
        if (k_many > 2) points(k_many, true);
        // Deep: one slot at a quarter of the depth and at the depth, then two slots at the depth. A context too short
        // for a deep point gets no depth terms: below 256 positions the scan is inside the noise
        depth = (int)std::min<int64_t>(o.depth, be.max_ctx() / 2);
        if (depth >= 256) {
            to_depth(0, depth / 4);
            points(1, false);
            plan.emplace_back([this] { deepen(0, depth); });
            points(1, false);
            if (be.seqs() >= 2) {
                to_depth(1, depth);
                points(2, false);
            }
        }
        plan.emplace_back([this] { finish(); });
    }

    void finish() {
        PassCosts c;
        const bool prior = o.scan_prior_ms > 0 && depth < o.scan_fit_depth;
        const std::array<double, NF> x = fit(samples, prior ? o.scan_prior_ms : -1.0);
        // x: L, beta, gamma, s, c, a, w1; the table is the model for one slot at depth 0
        for (int w = 1; w <= BMAX; w++) {
            const Features f = features(o, 1, w, 0.0);
            double ms = 0;
            for (int j = 0; j < NF; j++) ms += x[j] * f[j];
            c.pass[w] = std::max(ms, c.pass[w - 1]);
        }
        std::copy(c.pass, c.pass + BMAX + 1, c.multi);
        c.multi_slot = x[3], c.scan_ms = x[4], c.depth_ms = x[5];
        // The rollback: reject_ms + reject_token_ms * m by least squares over the points
        const double den = rb_n * rb_mm - rb_m * rb_m;
        c.reject_token_ms = den > 0 ? std::max(0.0, (rb_n * rb_my - rb_m * rb_y) / den) : 0.0;
        c.reject_ms = rb_n > 0 ? std::max(0.0, (rb_y - c.reject_token_ms * rb_m) / rb_n) : 0.0;
        for (int s = 0; s < std::min(2, be.seqs()); s++) be.use_slot(s), be.reset();
        result = c;
    }
};

CostCalibration::CostCalibration(Backend& be, uint32_t vocab, const CalibrateOptions& o)
    : p_(std::make_unique<Impl>(be, vocab, o)) {}
CostCalibration::~CostCalibration() = default;

bool CostCalibration::step() {
    if (p_->plan.empty()) return false;
    const int was = p_->be.slot();
    p_->begun = true;
    const std::function<void()> work = std::move(p_->plan.front());
    p_->plan.pop_front();
    work();
    p_->be.use_slot(was);
    return !p_->plan.empty();
}

bool CostCalibration::started() const { return p_->begun; }
const PassCosts& CostCalibration::result() const { return p_->result; }

PassCosts calibrate_pass_costs(Backend& be, uint32_t vocab, const CalibrateOptions& o) {
    PassCosts c;
    if (load_calibration(o.cache_key, c)) return c;
    CostCalibration job(be, vocab, o);
    while (job.step()) {
    }
    c = job.result();
    store_calibration(o.cache_key, c);
    return c;
}

}  // namespace tona::backend
