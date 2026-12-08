// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/speed.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace tona::install {

namespace {

constexpr double kSameClass = 0.15, kOtherClass = 0.30;  // half widths (plus or minus 15% and 30%)
constexpr double kPerUnknown = 0.15, kMaxWidth = 0.6;
constexpr double kPrefillExtra = 0.10;  // extra prefill band for compute-unit scaling uncertainty
// Tiled causal FlashAttention reuses each loaded KV block across a query tile (~64 rows, FlashAttention-2
// arXiv:2307.08691); average causal history is depth / 2.
constexpr double kPrefillAttnTile = 64.0;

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

// Experts the pass reads: the union of what `agents` tokens route to. One agent reads t.expert_gb; with the share f of
// all experts per token and independent routing the union is 1 - (1-f)^n of them (independent routing is an upper
// bound: the routing of code is skewed, so the union is smaller in practice).
double expert_union_gb(const Traffic& t, int agents) {
    if (agents <= 1 || t.experts_gb <= 0) return t.expert_gb;
    const double f = std::min(1.0, t.expert_gb / t.experts_gb);
    return t.experts_gb * (1 - std::pow(1 - f, agents));
}

}  // namespace

double seconds_per_pass(const Machine& m, const Traffic& t, const Load& load) {
    const double fast = std::min(m.fast_gb, t.experts_gb);
    const double hit = hit_rate(t.experts_gb > 0 ? fast / t.experts_gb : 1);
    const double need = t.experts_gb - fast;  // experts outside GPU memory
    const double in_ram = need <= 0 ? 1 : std::min(1.0, m.ram_gb / need);
    const double experts = expert_union_gb(t, load.agents);
    const double miss = experts * (1 - hit);
    const double ram_s = m.ram_gbs > 0 ? miss * in_ram / m.ram_gbs : 0;
    const double drive_s = m.drive_gbs > 0 ? miss * (1 - in_ram) / m.drive_gbs : 0;
    const double kv_gb = load.agents * load.context * t.kv_bytes_per_pos / 1e9;
    return (t.dense_gb + experts * hit + kv_gb) / m.gpu_gbs + ram_s + drive_s;
}

double seconds_per_token(const Machine& m, const Traffic& t) { return seconds_per_pass(m, t); }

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
    const double base = seconds_per_pass(a.machine, t, {1, static_cast<double>(a.context_tokens)});
    const double speed = base / seconds_per_pass(use, t, load);
    const double each = a.decode * speed * use.decode_factor / a.machine.decode_factor;
    const bool far =
        a.context_tokens > 0 && (load.context > 4.0 * a.context_tokens || load.context * 4 < a.context_tokens);
    const double width = std::min(kMaxWidth, e.width + (load.agents > 1 ? kPerUnknown : 0) + (far ? kPerUnknown : 0));
    e.per_agent = {each * (1 - width), each * (1 + width)};
    e.together = {e.per_agent.lo * load.agents, e.per_agent.hi * load.agents};
    e.width_load = width;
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
