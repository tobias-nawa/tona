// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/speed.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "models/context_floors.h"

namespace tona::install {

namespace {

constexpr double kSameClass = 0.15, kOtherClass = 0.30;  // half widths (plus or minus 15% and 30%)
constexpr double kPerUnknown = 0.15, kMaxWidth = 0.6;
constexpr double kPrefillExtra = 0.10;  // extra prefill band for compute-unit scaling uncertainty
// Tiled causal FlashAttention reuses each loaded KV block across a query tile (~64 rows, FlashAttention-2
// arXiv:2307.08691); average causal history is depth / 2.
constexpr double kPrefillAttnTile = 64.0;
// Shared verify-pass token cap across concurrent streams (BMAX = 8, engine/core/backend.h).
constexpr double kMaxPassWidth = 8.0;
// Adaptive MTP verify width per accepted draft token above 1 (research/37-spec-draft-length-model.md): continuous
// at tpp=1 (width 1) and gives ~4.8 verify tokens at tpp=3.2 before hitting BMAX=8.
constexpr double kDraftWidthSlope = 1.75;

double kv_fallback_slope(const Anchor& a, const Traffic& t) {
    if (t.kv_bytes_per_pos <= 0 || a.machine.gpu_gbs <= 0) return 0.0;
    return 0.5 * t.kv_bytes_per_pos / (kPrefillAttnTile * 1e9 * a.machine.gpu_gbs);
}

std::vector<std::pair<double, double>> collect_prefill_points(const Anchor& a) {
    std::vector<std::pair<double, double>> raw;
    for (const PrefillPoint& p : a.prefill_anchors)
        if (p.prefill_tps > 0) raw.emplace_back(static_cast<double>(p.context_tokens), 1.0 / p.prefill_tps);
    if (raw.empty() && a.prefill > 0) raw.emplace_back(static_cast<double>(a.context_tokens), 1.0 / a.prefill);
    std::sort(raw.begin(), raw.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    std::vector<std::pair<double, double>> merged;
    for (const auto& [x, y] : raw) {
        if (!merged.empty() && merged.back().first == x)
            merged.back().second = 0.5 * (merged.back().second + y);
        else
            merged.emplace_back(x, y);
    }
    return merged;
}

}  // namespace

double hit_rate(double share) {
    constexpr double xs[] = {0, 1.0 / 3, 2.0 / 3, 1}, ys[] = {0, 0.85, 0.94, 1};
    const double x = std::clamp(share, 0.0, 1.0);
    for (size_t i = 1; i < std::size(xs); i++)
        if (x <= xs[i]) return ys[i - 1] + (x - xs[i - 1]) / (xs[i] - xs[i - 1]) * (ys[i] - ys[i - 1]);
    return 1;
}

namespace {

// Experts the pass reads: the union of what `pass_tokens` tokens route to. One token reads t.expert_gb; with the share
// f of all experts per token and independent routing the union is 1 - (1-f)^k of them (independent routing is an upper
// bound: the routing of code is skewed, so the union is smaller in practice).
double expert_union_gb(const Traffic& t, double pass_tokens) {
    if (pass_tokens <= 1.0 || t.experts_gb <= 0) return t.expert_gb;
    const double f = std::min(1.0, t.expert_gb / t.experts_gb);
    return t.experts_gb * (1 - std::pow(1 - f, pass_tokens));
}

double seconds_per_pass_width(const Machine& m, const Traffic& t, const Load& load, double pass_tokens) {
    const double fast = std::min(m.fast_gb, t.experts_gb);
    const double hit = hit_rate(t.experts_gb > 0 ? fast / t.experts_gb : 1);
    const double need = t.experts_gb - fast;  // experts outside GPU memory
    const double in_ram = need <= 0 ? 1 : std::min(1.0, m.ram_gb / need);
    const double experts = expert_union_gb(t, pass_tokens);
    const double miss = experts * (1 - hit);
    const double ram_s = m.ram_gbs > 0 ? miss * in_ram / m.ram_gbs : 0;
    const double drive_s = m.drive_gbs > 0 ? miss * (1 - in_ram) / m.drive_gbs : 0;
    const double kv_gb = load.agents * load.context * t.kv_bytes_per_pos / 1e9;
    // dense weights beyond GPU memory come from RAM for every token (the engine offloads them, it does not refuse)
    const double spill = m.ram_gbs > 0 ? std::clamp(m.short_gb, 0.0, t.dense_gb) : 0.0;
    const double spill_s = spill > 0 ? spill / m.ram_gbs : 0.0;
    return (t.dense_gb - spill + experts * hit + kv_gb) / m.gpu_gbs + ram_s + drive_s + spill_s;
}

double single_agent_width(double tpp1) {
    if (tpp1 <= 1.0) return 1.0;
    return std::clamp(1.0 + kDraftWidthSlope * (tpp1 - 1.0), 1.0, kMaxPassWidth);
}

double per_agent_width(double tpp1, int agents) {
    if (tpp1 <= 1.0) return 1.0;
    const int n = std::max(1, agents);
    return std::min(single_agent_width(tpp1), std::max(1.0, kMaxPassWidth / static_cast<double>(n)));
}

// Geometric draft acceptance `a` solving (1 - a^w) / (1 - a) = tpp1 on [0, 1) (Leviathan et al. arXiv:2211.17192).
double solve_acceptance(double tpp1, double w1) {
    if (tpp1 <= 1.0 || w1 <= 1.0) return 0.0;
    const double target = std::min(tpp1, w1 - 1e-6);
    double lo = 0.0, hi = 0.999999;
    for (int i = 0; i < 60; i++) {
        const double mid = 0.5 * (lo + hi);
        const double val = (1.0 - std::pow(mid, w1)) / (1.0 - mid);
        if (val < target)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}

double physics_per_agent_tps(const Anchor& a, const Machine& m, const Traffic& t, const Load& load) {
    if (a.decode <= 0 || m.gpu_gbs <= 0 || a.machine.gpu_gbs <= 0) return 0.0;
    const double tpp1 = std::max(1.0, a.tokens_per_pass);
    const Load base_load{1, static_cast<double>(a.context_tokens)};
    const double base_s = seconds_per_pass_width(a.machine, t, base_load, pass_tokens_for_load(tpp1, 1));
    const double cur_s = seconds_per_pass_width(m, t, load, pass_tokens_for_load(tpp1, load.agents));
    const double tpp_ratio = expected_tokens_per_pass(tpp1, load.agents) / tpp1;
    return a.decode * (base_s / cur_s) * tpp_ratio * m.decode_factor / a.machine.decode_factor;
}

double anchor_point_eta(const Anchor& a, const Traffic& t, const AgentPoint& p) {
    if (p.decode_tps > 0) {
        const double ctx =
            p.context_tokens > 0 ? static_cast<double>(p.context_tokens) : static_cast<double>(a.context_tokens);
        const double phys = physics_per_agent_tps(a, a.machine, t, {p.agents, ctx});
        return phys > 0 ? std::clamp(p.decode_tps / phys, 0.25, 2.0) : 0.0;
    }
    if (p.tokens_per_pass > 0) {
        const double pred = expected_tokens_per_pass(std::max(1.0, a.tokens_per_pass), p.agents);
        return pred > 0 ? std::clamp(p.tokens_per_pass / pred, 0.25, 2.0) : 0.0;
    }
    return 0.0;
}

// Collect sorted (agents, log_eta) points starting from (1, 0), averaging multiple contexts per agent count.
std::vector<std::pair<double, double>> collect_agent_etas(const Anchor& a, const Traffic& t) {
    std::vector<std::pair<int, double>> raw;
    for (const AgentPoint& p : a.agent_anchors) {
        if (p.agents <= 1) continue;
        if (const double eta = anchor_point_eta(a, t, p); eta > 0) raw.emplace_back(p.agents, std::log(eta));
    }
    std::sort(raw.begin(), raw.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    std::vector<std::pair<double, double>> out = {{1.0, 0.0}};
    for (size_t i = 0; i < raw.size();) {
        const int n = raw[i].first;
        double sum = 0.0;
        int cnt = 0;
        while (i < raw.size() && raw[i].first == n) sum += raw[i++].second, cnt++;
        out.emplace_back(static_cast<double>(n), sum / cnt);
    }
    return out;
}

double agent_efficiency(const Anchor& a, const Traffic& t, int agents) {
    if (agents <= 1 || a.agent_anchors.empty()) return 1.0;
    const auto pts = collect_agent_etas(a, t);
    if (pts.size() <= 1) return 1.0;
    const double n = static_cast<double>(agents);
    if (n >= pts.back().first) return std::exp(pts.back().second);
    for (size_t i = 1; i < pts.size(); i++) {
        if (n <= pts[i].first) {
            const double frac = std::log(n / pts[i - 1].first) / std::log(pts[i].first / pts[i - 1].first);
            return std::exp(pts[i - 1].second + frac * (pts[i].second - pts[i - 1].second));
        }
    }
    return 1.0;
}

bool has_agent_anchor_for(const Anchor& a, int agents) {
    for (const AgentPoint& p : a.agent_anchors)
        if (p.agents >= agents && (p.decode_tps > 0 || p.tokens_per_pass > 0)) return true;
    return false;
}

}  // namespace

double seconds_per_pass(const Machine& m, const Traffic& t, const Load& load) {
    return seconds_per_pass_width(m, t, load, static_cast<double>(std::max(1, load.agents)));
}

double seconds_per_token(const Machine& m, const Traffic& t) { return seconds_per_pass(m, t); }

double pass_tokens_for_load(double single_agent_tpp, int agents) {
    const int n = std::max(1, agents);
    return static_cast<double>(n) * per_agent_width(single_agent_tpp, n);
}

double expected_tokens_per_pass(double single_agent_tpp, int agents) {
    const double tpp1 = std::max(1.0, single_agent_tpp);
    if (tpp1 <= 1.0 || agents <= 1) return tpp1;
    const double wn = per_agent_width(tpp1, agents);
    if (wn <= 1.0) return 1.0;
    const double a = solve_acceptance(tpp1, single_agent_width(tpp1));
    return a <= 0.0 ? 1.0 : (1.0 - std::pow(a, wn)) / (1.0 - a);
}

double decode_per_agent_tps(const Anchor& a, const Machine& m, const Traffic& t, const Load& load) {
    const double phys = physics_per_agent_tps(a, m, t, load);
    return phys > 0 ? phys * agent_efficiency(a, t, load.agents) : 0.0;
}

PrefillCurve fit_prefill_curve(const Anchor& a, const Traffic& t) {
    PrefillCurve c;
    const auto pts = collect_prefill_points(a);
    if (pts.empty()) return c;
    c.min_ctx = static_cast<uint32_t>(pts.front().first);
    c.max_ctx = static_cast<uint32_t>(pts.back().first);
    const double kv_b = kv_fallback_slope(a, t);
    if (pts.size() == 1) {
        const double x0 = pts[0].first, y0 = pts[0].second;
        c.depth_s = kv_b;
        c.base_s = y0 - c.depth_s * x0;
        if (c.base_s < 0.25 * y0) {
            c.base_s = 0.25 * y0;
            c.depth_s = x0 > 0 ? (y0 - c.base_s) / x0 : 0.0;
        }
        return c;
    }
    c.multi_anchor = true;
    double sx = 0, sy = 0, min_y = pts[0].second;
    for (const auto& [x, y] : pts) sx += x, sy += y, min_y = std::min(min_y, y);
    const double n = static_cast<double>(pts.size()), mx = sx / n, my = sy / n;
    double num = 0, den = 0;
    for (const auto& [x, y] : pts) num += (x - mx) * (y - my), den += (x - mx) * (x - mx);
    const double b_ols = den > 0 ? num / den : 0.0;
    c.depth_s = b_ols > 0 ? b_ols : kv_b;
    c.base_s = my - c.depth_s * mx;
    if (c.base_s < 0.25 * min_y) {
        c.base_s = 0.25 * min_y;
        c.depth_s = mx > 0 ? std::max(0.0, (my - c.base_s) / mx) : 0.0;
    }
    return c;
}

double prefill_seconds_per_token(const Anchor& a, const Machine& m, const Traffic& t, double depth) {
    const PrefillCurve c = fit_prefill_curve(a, t);
    if (c.base_s <= 0) return 0.0;
    const double unit_scale = m.units > 0 && a.machine.units > 0 ? a.machine.units / m.units : 1.0;
    const double fac_scale =
        m.prefill_factor > 0 && a.machine.prefill_factor > 0 ? a.machine.prefill_factor / m.prefill_factor : 1.0;
    const double bw_scale = m.gpu_gbs > 0 && a.machine.gpu_gbs > 0 ? a.machine.gpu_gbs / m.gpu_gbs : unit_scale;
    const double d = std::max(0.0, depth);
    return c.base_s * unit_scale * fac_scale + c.depth_s * bw_scale * d;
}

double prefill_tps_at_depth(const Anchor& a, const Machine& m, const Traffic& t, double depth) {
    const double s = prefill_seconds_per_token(a, m, t, depth);
    return s > 0 ? 1.0 / s : 0.0;
}

void project(const Anchor& a, const Machine& m, const Traffic& t, bool same_class, Estimate& e) {
    e.context_tokens = a.context_tokens, e.anchor = a.label;
    if (m.gpu_gbs <= 0) {
        e.unknown = {"gpu-bandwidth"};
        e.setup = "the memory bandwidth of this GPU is not known";
        return;
    }
    // An unknown input takes the anchor's value, so the estimate stays near it, and widens the range
    Machine use = m;
    if (use.ram_gbs <= 0 && a.machine.ram_gbs > 0)
        use.ram_gbs = a.machine.ram_gbs, e.unknown.emplace_back("ram-bandwidth");
    if (use.drive_gbs <= 0) use.drive_gbs = a.machine.drive_gbs, e.unknown.emplace_back("drive-speed");
    const bool units_known = m.units > 0;
    if (!units_known) e.unknown.emplace_back("gpu-size");
    e.inputs = {{"gpu-bandwidth", use.gpu_gbs}, {"gpu-experts", use.fast_gb}};
    if (use.ram_gbs > 0) e.inputs.emplace_back("ram-bandwidth", use.ram_gbs);
    if (use.ram_gb > 0) e.inputs.emplace_back("ram-experts", use.ram_gb);
    e.inputs.emplace_back("drive-speed", use.drive_gbs);
    if (units_known) e.inputs.emplace_back("gpu-size", m.units);
    const double speed = seconds_per_token(a.machine, t) / seconds_per_token(use, t);
    const double decode = a.decode * speed * use.decode_factor / a.machine.decode_factor;
    const double prefill = prefill_tps_at_depth(a, use, t, static_cast<double>(a.context_tokens));
    e.width = std::min(kMaxWidth, (same_class ? kSameClass : kOtherClass) + kPerUnknown * e.unknown.size());
    e.decode = {decode * (1 - e.width), decode * (1 + e.width)};
    if (prefill > 0) {
        const double w = std::min(kMaxWidth, e.width + kPrefillExtra);
        e.prefill = {prefill * (1 - w), prefill * (1 + w)};
    }
}

namespace {

double prefill_load_width(const PrefillCurve& c, const Estimate& e, double context) {
    const bool too_long = c.max_ctx > 0 && context > 4.0 * c.max_ctx;
    const bool too_short = c.min_ctx > 0 && context > 0 && context * 4 < c.min_ctx;
    const double base = e.width + (c.multi_anchor ? 0.0 : kPrefillExtra);
    return std::min(kMaxWidth, base + (too_long || too_short ? kPerUnknown : 0.0));
}

}  // namespace

void project_load(const Anchor& a, const Machine& m, const Traffic& t, const Load& load, Estimate& e) {
    e.agents = load.agents, e.load_context = static_cast<uint32_t>(load.context);
    if (e.decode.hi <= 0) return;  // no estimate at all: nothing to scale
    Machine use = m;               // the same stand-ins for unknown inputs as project() took
    if (use.ram_gbs <= 0) use.ram_gbs = a.machine.ram_gbs;
    if (use.drive_gbs <= 0) use.drive_gbs = a.machine.drive_gbs;
    const double each = decode_per_agent_tps(a, use, t, load);
    const bool distant =
        a.context_tokens > 0 && (load.context > 4.0 * a.context_tokens || load.context * 4 < a.context_tokens);
    const bool unmeasured_agents = load.agents > 1 && !has_agent_anchor_for(a, load.agents);
    const double width =
        std::min(kMaxWidth, e.width + (unmeasured_agents ? kPerUnknown : 0) + (distant ? kPerUnknown : 0));
    e.per_agent = {each * (1 - width), each * (1 + width)};
    e.together = {e.per_agent.lo * load.agents, e.per_agent.hi * load.agents};
    e.width_load = width;
    const Load normal{load.agents, std::min(load.context, static_cast<double>(kAgentPromptTokens))};
    if (normal.context < load.context) {
        const double each_normal = decode_per_agent_tps(a, use, t, normal);
        e.per_agent_normal = {each_normal * (1 - width), each_normal * (1 + width)};
        e.together_normal = {e.per_agent_normal.lo * load.agents, e.per_agent_normal.hi * load.agents};
    }
    const double pf_load = prefill_tps_at_depth(a, use, t, load.context);
    if (pf_load > 0) {
        const double pf_w = prefill_load_width(fit_prefill_curve(a, t), e, load.context);
        e.prefill_at_load = {pf_load * (1 - pf_w), pf_load * (1 + pf_w)};
    }
}

std::string range_text(const Range& r) {
    // steps that fit the width of the range: below 10 one decimal, below 100 whole numbers, then multiples of 5 and 50;
    // the low end rounds down and the high end up, so the text never claims more than the range
    const auto step = [](double v) { return v < 10 ? 0.1 : v < 100 ? 1.0 : v < 1000 ? 5.0 : 50.0; };
    const double lo = std::floor(r.lo / step(r.lo) + 1e-9) * step(r.lo),
                 hi = std::ceil(r.hi / step(r.hi) - 1e-9) * step(r.hi);
    if (hi < 10) return std::format("{:.1f}-{:.1f}", lo, hi);
    return std::format("{:.0f}-{:.0f}", lo, hi);
}

}  // namespace tona::install
