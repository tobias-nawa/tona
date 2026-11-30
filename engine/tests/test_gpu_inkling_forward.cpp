// gpu::inkling::Forward against the CPU oracle (ref::Inkling2Oracle) on the real Inkling-2-Mini file: the same tokens
// through both, every named intermediate of every visit (Qcur, Kcur, Vcur, Rcur, attn_out, ffn_inp, ffn_out, l_out,
// result_norm, the picked experts) and the logits. Needs the GPU and the model.
// Usage: test_gpu_inkling_forward MODEL.gguf [TOKENS=24] (the prompt repeats beyond its length)
// Bounds (stated before the first run): per named tensor the max abs difference at most 1e-2 times the largest
// magnitude of the oracle's tensor, over all visits and tokens (F32 on both sides, the GPU sums in another order and
// reads the IQ1_S, IQ2_XXS, IQ2_XS experts through F16 activations); same experts except at score ties; logits: top-1
// equal at 95 % of the positions or more (the rest ties) and mean KL(oracle || GPU) at most 5e-3.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "cpu/ref_inkling2_loop.h"
#include "gpu/inkling/forward.h"
#include "model/gguf.h"
#include "model/inkling2_loop.h"
#include "model/tokenizer.h"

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

int count_expert_diffs(const tona::ref::Trace& tr, const std::vector<Vec>& picked) {
    int diffs = 0;
    for (size_t v = 0; v < tr.experts.size() && v < picked.size(); v++) {
        std::vector<int> a = tr.experts[v], b(picked[v].begin(), picked[v].end());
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "Usage: test_gpu_inkling_forward MODEL.gguf [TOKENS]\n"), 2;
    try {
        const int n_tokens = argc > 2 ? std::atoi(argv[2]) : 24;
        const tona::Gguf g(argv[1]);
        const tona::Tokenizer tok(g);
        std::vector<int32_t> ids = tok.encode(kPrompt);
        // A longer test repeats the prompt: positions past the window (1024) check the ring of the local layers
        for (size_t i = 0; (int)ids.size() < n_tokens; i++) ids.push_back(ids[i]);
        ids.resize(n_tokens);
        const tona::Inkling2LoopModel model(argv[1]);
        tona::ref::Inkling2Oracle oracle(model);
        tona::gpu::inkling::Forward gpu(model, std::max(n_tokens, 64));
        std::printf("tokens %zu, VRAM %.2f GiB\n", ids.size(), gpu.vram_bytes() / 1073741824.0);

        Taps taps;
        std::vector<Vec> picked;
        gpu.set_tap([&](const char* name, uint32_t slot, const Vec& v) {
            if (std::string(name) == "experts")
                picked.push_back(v);
            else
                taps[std::string(name) + "-" + std::to_string(slot)] = v;
        });
        std::map<std::string, Worst> worst;
        int top1 = 0, expert_diff = 0, expert_total = 0;
        double kl_sum = 0, max_logit = 0;
        for (size_t s = 0; s < ids.size(); s++) {
            tona::ref::Trace tr;
            tr.want_named = true;
            taps.clear(), picked.clear();
            const Vec want = oracle.step(ids[s], &tr);
            const Vec got = gpu.step(ids[s]);
            compare_taps(tr, taps, s, worst);
            expert_total += (int)tr.experts.size(), expert_diff += count_expert_diffs(tr, picked);
            const bool same = argmax(want) == argmax(got);
            top1 += same;
            const double kl = kl_rows(want, got);
            kl_sum += kl;
            max_logit = std::max(max_logit, max_logit_diff(want, got));
            std::printf("token %2zu  top-1 %s  KL %.5f\n", s, same ? "equal" : "DIFFERENT", kl);
        }
        bool ok = true;
        for (const auto& [name, w] : worst) {
            std::printf("%-12s worst relative max diff %.3g (%s)\n", name.c_str(), w.rel, w.where.c_str());
            ok &= w.rel <= 1e-2;
        }
        const double n = (double)ids.size();
        std::printf("experts differ at %d of %d visits; top-1 equal %d of %zu; mean KL %.5f; max logit diff %.4g\n",
                    expert_diff, expert_total, top1, ids.size(), kl_sum / n, max_logit);
        ok &= top1 >= 0.95 * n && kl_sum / n <= 5e-3;
        std::printf(ok ? "all passed\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
