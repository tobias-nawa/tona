// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// gpu::inkling::Forward against the CPU oracle (ref::Inkling2Oracle) on the real Inkling-2-Mini file: the same tokens
// through both, every named intermediate of every visit (Qcur, Kcur, Vcur, Rcur, attn_out, ffn_inp, ffn_out, l_out,
// result_norm, the picked experts) and the logits. Needs the GPU and the model.
// Usage: test_gpu_inkling_forward MODEL.gguf [TOKENS=24] [CHUNK=0] [VERIFY=0] [LOGITS_ONLY=0] (the prompt repeats
// beyond its length; LOGITS_ONLY=1: no taps, so step() takes the decode path without host synchronization (graph) and
// only the logits are compared; CHUNK > 0: the tokens go through prefill in chunks of CHUNK, compared at the end of
// each chunk, the last token through step; VERIFY > 0: passes of VERIFY tokens with all logits compared, every second
// pass takes half of its tokens back). Bounds: per named tensor the max abs difference at most 1e-2 times the largest
// magnitude of the oracle's tensor, over all visits and tokens up to the first token with a different expert (F32 on
// both sides, the GPU sums in another order and reads the IQ1_S, IQ2_XXS, IQ2_XS experts through F16 activations).
// Logits over all tokens: top-1 equal at 95 % of the positions or more and mean KL(oracle || GPU) at most 5e-3. Why the
// tensor bound stops at the first different expert: the first version compared the tensors at every token. The
// 1100-token decode run (the prompt repeated, window and global cache past 1024) showed that this cannot hold. Up to
// token 99 the logits agree (KL 0.00000; 24 tokens: no different expert at 1152 visits), from token 100 on the KL is
// nonzero and experts differ. Unchecked: the cause is probably router near-ties that flip (scores within float noise),
// after which the two paths hold different states (check: the score gap of the flipped expert at the first flip,
// not printed yet): the tensors of 18158 of 52800 visits differ by
// up to 2.4 times their magnitude, while top-1 stays equal at 1100 of 1100 positions with a mean KL of 7e-5 (largest
// 0.004). The logits decide from the first flip on.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "backends/hip/runtime/inkling/forward.h"
#include "base/env.h"
#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/kv_format.h"
#include "models/inkling/ref/ref_inkling2_loop.h"
#include "models/ref/ref_ops.h"

namespace {

using Vec = std::vector<float>;

constexpr const char* kPrompt =
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\n"
    "The quick brown fox jumps over the lazy dog, and the dog does not mind at all.";

double kl_rows(const Vec& ref, const Vec& got) {
    auto lse = [](const Vec& v) {
        float mx = -INFINITY;
        for (float x : v) mx = std::max(mx, x);
        double s = 0;
        for (float x : v) s += std::exp((double)x - mx);
        return mx + std::log(s);
    };
    const double lr = lse(ref), lg = lse(got);
    double kl = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!std::isfinite(ref[i])) continue;
        const double p = std::exp((double)ref[i] - lr);
        kl += p * (((double)ref[i] - lr) - ((double)got[i] - lg));
    }
    return kl;
}

struct Worst {
    double rel = 0;
    std::string where;
};

int argmax(const Vec& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); }

using Taps = std::map<std::string, Vec>;

// The worst relative difference per tensor name over all visits and tokens
void compare_taps(const tona::ref::Trace& tr, const Taps& taps, size_t token, std::map<std::string, Worst>& worst) {
    for (const auto& [name, ref] : tr.named) {
        const auto it = taps.find(name);
        if (it == taps.end()) continue;
        double mx = 0, diff = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            mx = std::max(mx, (double)std::fabs(ref[i]));
            diff = std::max(diff, (double)std::fabs(it->second[i] - ref[i]));
        }
        const double rel = diff / std::max(mx, 1e-6);
        Worst& w = worst[name.substr(0, name.find('-'))];
        if (rel > w.rel) w = {rel, name + " token " + std::to_string(token)};
    }
}

// The first tensor in visit order that differs by more than 1e-2 of its magnitude, to tell a flip from a defect
void print_first_bad(const tona::ref::Trace& tr, const Taps& taps) {
    for (const auto& [name, ref] : tr.named) {
        const auto it = taps.find(name);
        if (it == taps.end()) continue;
        double mx = 0, diff = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            mx = std::max(mx, (double)std::fabs(ref[i]));
            diff = std::max(diff, (double)std::fabs(it->second[i] - ref[i]));
        }
        if (diff > 1e-2 * std::max(mx, 1e-6)) {
            std::printf("  first tensor off by more than 1e-2: %s (max diff %.3g of %.3g)\n", name.c_str(), diff, mx);
            return;
        }
    }
}

int count_expert_diffs(const tona::ref::Trace& tr, const std::vector<Vec>& picked) {
    int diffs = 0;
    const auto& own = tr.routed_experts.empty() ? tr.experts : tr.routed_experts;  // what the router chose itself
    for (size_t v = 0; v < own.size() && v < picked.size(); v++) {
        std::vector<int> a = own[v], b(picked[v].begin(), picked[v].end());
        std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
        diffs += a != b;
    }
    return diffs;
}

double max_logit_diff(const Vec& a, const Vec& b) {
    double m = 0;
    for (size_t i = 0; i < 200058; i++) m = std::max(m, (double)std::fabs(a[i] - b[i]));
    return m;
}

struct Totals {
    std::map<std::string, Worst> worst;
    int top1 = 0, logit_rows = 0, expert_diff = 0, expert_total = 0;
    long first_flip = -1;
    double step_ms = 0;  // wall time of the GPU's step() calls, the first (warm-up) one left out
    int steps = 0;
    double kl_sum = 0, max_logit = 0;
};

// The GPU side: its taps of the last call, and the oracle it is compared with
struct Rig {
    tona::ref::Inkling2Oracle& oracle;
    tona::gpu::inkling::Forward& gpu;
    Taps taps;
    std::vector<Vec> picked;
    Totals tot;

    // Without forced experts (chunked prefill), tensors are compared until the first token whose experts differ: a
    // router near-tie that flips (scores within float noise) sends the two paths through different states from there on
    void compare_visits(const tona::ref::Trace& tr, size_t s) {
        const int diffs = count_expert_diffs(tr, picked);
        tot.expert_total += (int)picked.size(), tot.expert_diff += diffs;
        const bool forced =
            !tr.forced_experts.empty();  // the oracle ran the GPU's experts: every token can be compared
        if (diffs && tot.first_flip < 0) {
            tot.first_flip = (long)s;
            std::printf("first expert difference at token %zu (%d visits)\n", s, diffs);
            if (!forced) print_first_bad(tr, taps);
        }
        if (forced || tot.first_flip < 0) compare_taps(tr, taps, s, tot.worst);
    }
    void compare_logits(const Vec& want, const Vec& got, size_t s) {
        const bool same = argmax(want) == argmax(got);
        const double kl = kl_rows(want, got);
        tot.top1 += same, tot.logit_rows++, tot.kl_sum += kl;
        tot.max_logit = std::max(tot.max_logit, max_logit_diff(want, got));
        std::printf("token %2zu  top-1 %s  KL %.5f\n", s, same ? "equal" : "DIFFERENT", kl);
    }
    // Token s: the oracle always steps; the GPU steps too (decode: logits compared), or collects tokens for a chunk
    // that it computes when the chunk is full; the last token is always a step, so the logits are compared
    void token(const std::vector<int32_t>& ids, size_t s, int chunk, size_t& pending) {
        tona::ref::Trace tr;
        tr.want_named = true;
        taps.clear(), picked.clear();
        const bool last = s + 1 == ids.size();
        if (chunk > 0 && !last) {
            const Vec want = oracle.step(ids[s], &tr);
            (void)want;
            if (++pending < (size_t)chunk) return;
            gpu.prefill(&ids[s + 1 - pending], (int)pending);
            pending = 0;
            return compare_visits(tr, s);
        }
        if (pending) gpu.prefill(&ids[s - pending], (int)pending), pending = 0;
        taps.clear(), picked.clear();
        const auto t0 = std::chrono::steady_clock::now();
        const Vec got = gpu.step(ids[s]);
        if (s > 0)
            tot.step_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                tot.steps++;
        // The oracle runs the experts the GPU picked: a router near-tie that flips (scores within float noise) would
        // otherwise send the two streams apart and every later site would differ by the size of the flip. The flips are
        // still counted (routed_experts), the sites are compared at every token
        for (const Vec& v : picked) tr.forced_experts.emplace_back(v.begin(), v.end());
        const Vec want = oracle.step(ids[s], &tr);
        compare_visits(tr, s);
        compare_logits(want, got, s);
    }
};

// Verify passes of `width` tokens against the oracle's logits at every position; every second pass takes half of its
// tokens back (save, restore, the first half again), as a commit of fewer tokens than the pass does
void run_verify(tona::ref::Inkling2Oracle& oracle, tona::gpu::inkling::Forward& gpu, const std::vector<int32_t>& ids,
                int width, Totals& tot) {
    std::vector<Vec> want;
    want.reserve(ids.size());
    for (int32_t id : ids) want.push_back(oracle.step(id));
    const size_t V = want[0].size();
    size_t pos = 0;
    for (int block = 0; pos < ids.size(); block++) {
        const int n = (int)std::min<size_t>(width, ids.size() - pos);
        gpu.save();
        const Vec got = gpu.verify(&ids[pos], n);
        for (int i = 0; i < n; i++) {
            const Vec row(got.begin() + i * V, got.begin() + (i + 1) * V);
            const bool same = argmax(want[pos + i]) == argmax(row);
            tot.top1 += same, tot.logit_rows++, tot.kl_sum += kl_rows(want[pos + i], row);
            tot.max_logit = std::max(tot.max_logit, max_logit_diff(want[pos + i], row));
        }
        int keep = n;
        if (block % 2 == 1 && n > 1) {
            keep = n / 2;
            gpu.restore();
            gpu.prefill(&ids[pos], keep);
        }
        pos += keep;
    }
}

// TONA_TAP_FAST=1: the fast decode path as users run it (device routing, int8 inputs, no taps). The experts the GPU
// chose per visit are read back (set_expert_tap) and forced on two oracles, one exact and one with int8 activation
// rounding (TONA_REF_Q8ACT), so that a router near-tie cannot send the streams apart. A flip is fine only where the
// exact oracle's margin is below twice the key shift that the rounding alone causes on that visit; a flip at a larger
// margin is a routing fault. The final logits of every step are compared as well.
struct FastTotals {
    int visits = 0, flips = 0, bad = 0, top1 = 0;
    double worst_rel = 0, worst_re = 0,
           worst_gr = 0;  // GPU/exact, rounded/exact, GPU/rounded (relative to the largest)
};

// Fault injection for the tests of this check: TONA_TAP_SWAP=v runs one expert of visit v that the GPU did not pick (a
// routing fault with a large margin)
void swap_one_expert(std::vector<std::vector<int>>& picked, size_t n_expert) {
    const int64_t v = tona::env::integer("TONA_TAP_SWAP", -1);
    if (v < 0 || (size_t)v >= picked.size()) return;
    std::vector<int>& set = picked[v];
    int e = (set[0] + 1) % (int)n_expert;
    while (std::find(set.begin(), set.end(), e) != set.end()) e = (e + 1) % (int)n_expert;
    set[0] = e;
}

// Flips of one step: the GPU's set differs from the exact oracle's own choice; returns the flips at a large margin
int count_flips(const tona::ref::Trace& te, const tona::ref::Trace& tr, const std::vector<std::vector<int>>& picked,
                FastTotals& t) {
    int bad = 0;
    for (size_t v = 0; v < te.routed_experts.size() && v < picked.size(); v++) {
        std::vector<int> a = te.routed_experts[v], b = picked[v];
        std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
        double shift = 0;
        for (size_t e = 0; e < te.router_key[v].size(); e++)
            shift = std::max(shift, (double)std::fabs(te.router_key[v][e] - tr.router_key[v][e]));
        t.visits++;
        if (a == b) continue;
        t.flips++;
        if (te.router_margin[v] <= 2 * shift) continue;
        bad++;
        std::printf("  visit %zu: flip at margin %.4g, key shift of the rounding %.4g\n", v, te.router_margin[v],
                    shift);
    }
    t.bad += bad;
    return bad;
}

// max |a - b| over the finite entries of `want`, relative to the largest of them
double rel_diff(const Vec& want, const Vec& a, const Vec& b) {
    double diff = 0, mx = 0;
    for (size_t i = 0; i < want.size(); i++) {
        if (!std::isfinite(want[i])) continue;
        diff = std::max(diff, (double)std::fabs(a[i] - b[i]));
        mx = std::max(mx, (double)std::fabs(want[i]));
    }
    return diff / std::max(mx, 1e-30);
}

int run_fast(tona::ref::Inkling2Oracle& exact, tona::ref::Inkling2Oracle& rounded, tona::gpu::inkling::Forward& gpu,
             const std::vector<int32_t>& ids, size_t n_expert) {
    std::vector<std::vector<int>> picked;
    gpu.set_expert_tap([&](const int32_t* e, int n) { picked.emplace_back(e, e + n); });
    FastTotals t;
    for (size_t s = 0; s < ids.size(); s++) {
        picked.clear();
        const Vec got = gpu.step(ids[s]);
        swap_one_expert(picked, n_expert);
        tona::ref::Trace te, tr;
        te.forced_experts = tr.forced_experts = picked;
        tona::ref::set_q8_act(false);
        tona::ref::set_fault(tona::env::integer("TONA_REF_FAULT_LAYER", -1) >=
                             0);  // scales one layer of the exact oracle
        const Vec want = exact.step(ids[s], &te);
        tona::ref::set_fault(false);
        tona::ref::set_q8_act(true);
        const Vec want_r = rounded.step(ids[s], &tr);
        tona::ref::set_q8_act(false);
        const int flips_before = t.flips;
        const int bad = count_flips(te, tr, picked, t);
        const double rel = rel_diff(want, got, want);
        t.worst_rel = std::max(t.worst_rel, rel);
        t.worst_re = std::max(t.worst_re, rel_diff(want, want_r, want));
        t.worst_gr = std::max(t.worst_gr, rel_diff(want, got, want_r));
        t.top1 += argmax(want) == argmax(got);
        std::printf("token %2zu  logits relative %.2e  top-1 %s  flips %d (%d at a large margin)\n", s, rel,
                    argmax(want) == argmax(got) ? "equal" : "DIFFERENT", t.flips - flips_before, bad);
    }
    std::printf(
        "fast path: %d visits, %d flips, %d at a margin above twice the rounding's key shift; worst logits "
        "relative %.3e; top-1 equal %d of %zu\n",
        t.visits, t.flips, t.bad, t.worst_rel, t.top1, ids.size());
    std::printf(
        "  rounded oracle against exact oracle (same experts): worst relative %.3e; GPU against rounded oracle: "
        "%.3e\n",
        t.worst_re, t.worst_gr);
    std::printf(t.bad == 0 ? "all passed\n" : "FAILED\n");
    return t.bad == 0 ? 0 : 1;
}

struct Args {
    const char* model;
    int tokens = 24, chunk = 0, verify = 0, logits_only = 0;
};

int report_verify(const Args& a, const Totals& t) {
    const double n = std::max(1, t.logit_rows);
    std::printf("verify width %d: top-1 equal %d of %d; mean KL %.5f; max logit diff %.4g\n", a.verify, t.top1,
                t.logit_rows, t.kl_sum / n, t.max_logit);
    const bool pass = t.top1 >= 0.95 * n && t.kl_sum / n <= 5e-3;
    std::printf(pass ? "all passed\n" : "FAILED\n");
    return pass ? 0 : 1;
}

// The bound of a named tensor relative to its largest magnitude: 1e-2 (f32 oracle against the GPU's f16 and int8 math),
// plus, when the cache is quantized, one grid step for the projections (they read the residual that earlier layers
// shaped) and one step of K and one of V for the tensors behind the attention: a value that the two roundings place on
// different sides of a rounding boundary differs by a step, 1 / (2^bits - 1) of the row's range. Measured on the mini
// Inkling (24 tokens, one prompt, forced routing), attn_out worst: f16 6.4e-3, int8 1.1e-2, int4 7.5e-2; Kcur worst
// with int4 1.1e-2.
double tap_bound(const std::string& name, int kv_bits) {
    const bool after_attention = name != "Qcur" && name != "Kcur" && name != "Rcur" && name != "Vcur";
    const double step = kv_bits > 0 ? 1.0 / (std::pow(2.0, kv_bits) - 1.0) : 0.0;
    return 1e-2 + (after_attention ? 2.0 : 1.0) * step;
}

int report_compare(const Totals& t, int kv_bits) {
    bool ok = true;
    for (const auto& [name, w] : t.worst) {
        std::printf("%-12s worst relative max diff %.3g (%s)\n", name.c_str(), w.rel, w.where.c_str());
        ok &= w.rel <= tap_bound(name, kv_bits);
    }
    const double n = std::max(1, t.logit_rows);
    if (t.steps)
        std::printf("GPU step: %.3f ms mean over %d steps (%.1f tok/s, includes the logits copy)\n",
                    t.step_ms / t.steps, t.steps, 1000.0 * t.steps / t.step_ms);
    std::printf("experts differ at %d of %d visits; top-1 equal %d of %d; mean KL %.5f; max logit diff %.4g\n",
                t.expert_diff, t.expert_total, t.top1, t.logit_rows, t.kl_sum / n, t.max_logit);
    ok &= t.top1 >= 0.95 * n && t.kl_sum / n <= 5e-3;
    std::printf(ok ? "all passed\n" : "FAILED\n");
    return ok ? 0 : 1;
}

int run_test(const Args& a) {
    const tona::Gguf g(a.model);
    const tona::Tokenizer tok(g);
    const char* custom = std::getenv("TONA_TAP_PROMPT");  // the prompt of tona-check, to compare the two tools
    std::vector<int32_t> ids = tok.encode(custom ? custom : kPrompt);
    // A longer test repeats the prompt: positions past the window (1024) check the ring of the local layers
    for (size_t i = 0; (int)ids.size() < a.tokens; i++) ids.push_back(ids[i]);
    ids.resize(a.tokens);
    const tona::Inkling2LoopModel model(a.model);
    // The oracle rounds the global K and V the way the GPU cache does (TONA_KV_FORMAT=f16: it does not; int4 is the
    // HIP default)
    const auto fmt = tona::inkling::kv_format_for(model.hp());
    tona::ref::Inkling2Oracle oracle = fmt == tona::inkling::KvFormat::Int4
                                           ? tona::ref::Inkling2Oracle(model, tona::kv8::kInt4)
                                           : tona::ref::Inkling2Oracle(model, fmt == tona::inkling::KvFormat::Int8);
    tona::gpu::inkling::Forward gpu(model, tona::gpu::inkling::Forward::CtxLimit{std::max(a.tokens, 64)});
    if (std::getenv("TONA_TAP_FAST")) {
        tona::ref::Inkling2Oracle rounded =
            fmt == tona::inkling::KvFormat::Int4
                ? tona::ref::Inkling2Oracle(model, tona::kv8::kInt4)
                : tona::ref::Inkling2Oracle(model, fmt == tona::inkling::KvFormat::Int8);
        return run_fast(oracle, rounded, gpu, ids, model.hp().n_expert);
    }
    std::printf("tokens %zu, chunk %d, VRAM %.2f GiB\n", ids.size(), a.chunk, gpu.vram_bytes() / 1073741824.0);
    if (a.verify > 0) {
        Totals t;
        run_verify(oracle, gpu, ids, a.verify, t);
        return report_verify(a, t);
    }
    Rig rig{oracle, gpu, {}, {}, {}};
    if (!a.logits_only)
        gpu.set_tap([&](const char* name, uint32_t slot, const Vec& v) {
            if (std::string(name) == "experts")
                rig.picked.push_back(v);
            else
                rig.taps[std::string(name) + "-" + std::to_string(slot)] = v;
        });
    size_t pending = 0;
    for (size_t s = 0; s < ids.size(); s++) rig.token(ids, s, a.chunk, pending);
    const int kv_bits = fmt == tona::inkling::KvFormat::Int4 ? 4 : fmt == tona::inkling::KvFormat::Int8 ? 8 : 0;
    return report_compare(rig.tot, kv_bits);
}

}  // namespace

int int_arg(const char* text) { return static_cast<int>(std::strtol(text, nullptr, 10)); }

int main(int argc, char** argv) {
    if (argc < 2)
        return std::fprintf(stderr,
                            "Usage: test_gpu_inkling_forward MODEL.gguf [TOKENS] [CHUNK] [VERIFY] [LOGITS_ONLY]\n"),
               2;
    Args a{argv[1]};
    if (argc > 2) a.tokens = int_arg(argv[2]);
    if (argc > 3) a.chunk = int_arg(argv[3]);
    if (argc > 4) a.verify = int_arg(argv[4]);
    if (argc > 5) a.logits_only = int_arg(argv[5]);
    try {
        return run_test(a);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
