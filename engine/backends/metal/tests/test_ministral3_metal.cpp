// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end Metal backend verification for mistral3 (Ministral 3 14B Instruct): synthesizes a 2-layer mini mistral3
// GGUF (head_dim=128, 8Q/2KV heads, YaRN factor=16, orig_ctx=16, llama_4_scaling beta=0.1 so pos>=16 exercises query
// temperature scaling) and verifies against CPU Mistral3Oracle, width bit-identity (1..8 + rollback + save/stash),
// 2-slot batched forward_multi, and prefill cut-invariance. Run it without an argument for the int8 KV cache (the
// default; the oracle holds F16 K and V, so its limits are the int8 rounding of this model) and with `f16` for the F16
// cache (TONA_KV_FORMAT=f16, exact limits).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "backends/metal/tests/mini_ministral3.h"
#include "core/registry.h"
#include "models/ministral3/ministral3.h"
#include "models/ministral3/ref/ref_ministral3.h"

namespace {

int g_fail = 0;
#define EXPECT(c)                                                                       \
    do {                                                                                \
        if (!(c)) {                                                                     \
            fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, __LINE__, #c); \
            g_fail++;                                                                   \
        }                                                                               \
    } while (0)

using namespace mini_m3;  // NOLINT(google-build-using-namespace): the builder of this test's mini model

int argmax(const float* v, size_t n) { return (int)(std::max_element(v, v + n) - v); }

double rel_dev(const float* a, const float* b, size_t n) {
    double md = 0, ma = 0;
    for (size_t i = 0; i < n; i++) {
        md = std::max(md, std::fabs((double)a[i] - (double)b[i]));
        ma = std::max(ma, std::fabs((double)a[i]));
    }
    return ma > 0 ? md / ma : md;
}

bool bits_eq(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// Limits against the oracle: F16 cache = rounding of the weights path only; int8 = plus one quantization of K and V
struct Limits {
    double oracle_rel, prefill_rel;
    double top1_share;
};

void check_oracle(tona::backend::Backend& bk, const tona::Mistral3Model& m, const std::vector<int32_t>& seq,
                  std::vector<std::vector<float>>& w1_ref, const Limits& lim) {
    tona::ref::Mistral3Oracle oracle(m);
    const size_t V = m.hp().vocab;
    int top1 = 0;
    double worst = 0;
    bk.reset();
    for (size_t i = 0; i < seq.size(); i++) {
        const std::vector<float> ref = oracle.step(seq[i], nullptr);
        const float* lg = bk.forward(&seq[i], 1);
        w1_ref.emplace_back(lg, lg + V);
        if (argmax(ref.data(), V) == argmax(lg, V)) top1++;
        worst = std::max(worst, rel_dev(ref.data(), lg, V));
        bk.commit(1);
    }
    fprintf(stderr, "ministral3_metal oracle: %d/%zu top-1, worst rel dev %.3e\n", top1, seq.size(), worst);
    EXPECT(top1 >= (int)(lim.top1_share * (double)seq.size()));
    EXPECT(worst < lim.oracle_rel);
}

void check_widths_and_stash(tona::backend::Backend& bk, size_t V, const std::vector<int32_t>& seq,
                            const std::vector<std::vector<float>>& w1_ref) {
    std::mt19937 rng(7);
    bk.reset();
    size_t pos = 0;
    int diffs = 0;
    tona::backend::HostSnap snap;
    bool stashed = false;
    while (pos < seq.size()) {
        const int nb = (int)std::min<size_t>((rng() % 8) + 1, seq.size() - pos);
        const float* lg = bk.forward(seq.data() + pos, nb);
        for (int t = 0; t < nb; t++) {
            if (!bits_eq(lg + (size_t)t * V, w1_ref[pos + t].data(), V)) diffs++;
        }
        const int m = (int)(rng() % (size_t)nb) + 1;
        bk.commit(m);
        pos += (size_t)m;
        if (!stashed && pos >= 12) {
            bk.save_state();
            bk.stash(snap);
            bk.reset();
            bk.unstash(snap);
            stashed = true;
        }
    }
    fprintf(stderr, "ministral3_metal widths+stash: %d bit-diffs\n", diffs);
    EXPECT(diffs == 0);
}

void check_multi_and_prefill(tona::backend::Backend& bk, size_t V, const std::vector<int32_t>& seq,
                             const std::vector<std::vector<float>>& w1_ref, const Limits& lim) {
    bk.use_slot(0), bk.reset();
    bk.use_slot(1), bk.reset();
    int mdiffs = 0;
    const int slots[2] = {0, 1};
    for (size_t p = 0; p + 2 <= 16; p += 2) {
        const int ns[2] = {2, 2};
        const int32_t tok[4] = {seq[p], seq[p + 1], seq[p], seq[p + 1]};
        const float* lg = bk.forward_multi(slots, ns, 2, tok);
        for (int s = 0; s < 2; s++) {
            for (int t = 0; t < 2; t++) {
                if (!bits_eq(lg + (size_t)(s * 2 + t) * V, w1_ref[p + t].data(), V)) mdiffs++;
            }
            bk.use_slot(s), bk.commit(2);
        }
    }
    fprintf(stderr, "ministral3_metal multi-slot: %d bit-diffs\n", mdiffs);
    EXPECT(mdiffs == 0);

    bk.use_slot(0), bk.reset();
    bk.prefill(seq.data(), 20, nullptr);
    int pdiffs = 0;
    for (size_t p = 20; p < seq.size(); p++) {
        const float* lg = bk.forward(&seq[p], 1);
        const double r = rel_dev(w1_ref[p].data(), lg, V);
        if (r > lim.prefill_rel) pdiffs++;
        bk.commit(1);
    }
    // Prefill cut invariance: one call vs 7 + 13
    std::vector<float> nll_one, nll_cut;
    bk.reset();
    bk.prefill(seq.data(), 20, &nll_one);
    const float* lg_one = bk.forward(&seq[20], 1);
    std::vector<float> one(lg_one, lg_one + V);
    bk.commit(1);

    bk.reset();
    bk.prefill(seq.data(), 7, nullptr);
    bk.prefill(seq.data() + 7, 13, nullptr);
    const float* lg_cut = bk.forward(&seq[20], 1);
    const bool cut_ok = bits_eq(one.data(), lg_cut, V);
    bk.commit(1);
    fprintf(stderr, "ministral3_metal prefill: %d over the limit vs decode, cut bit-exact=%d\n", pdiffs, (int)cut_ok);
    EXPECT(pdiffs == 0);
    EXPECT(cut_ok);
}

}  // namespace

int run(int argc, char** argv) {
    const bool f16 = argc > 1 && std::strcmp(argv[1], "f16") == 0;
    if (f16) setenv("TONA_KV_FORMAT", "f16", 1);
    // int8 limits are first guesses for the 2-layer mini model (one rounding of K and V per cache read); tighten them
    // to the measured values on the first Mac run
    const Limits lim = f16 ? Limits{5e-3, 1e-4, 1.0} : Limits{0.25, 5e-3, 0.8};
    setenv("TONA_DETERMINISTIC", "1", 1);
    setenv("TONA_SEQS", "2", 1);
    setenv("TONA_PREFILL_CHUNK", "32", 1);
    tona::metal::register_backend();
    const std::string path = (std::filesystem::temp_directory_path() /
                              (f16 ? "test_ministral3_metal_f16.gguf" : "test_ministral3_metal.gguf"))
                                 .string();
    write_mini_ministral3(path);
    {
        tona::Mistral3Model m(path);
        tona::backend::CreateOptions opts{};
        opts.max_ctx = 64;
        auto bk = tona::metal::create(m, opts);
        EXPECT(bk->info().kv_format == (f16 ? "F16" : "int8"));
        std::vector<int32_t> seq(24);
        for (size_t i = 0; i < seq.size(); i++) seq[i] = (int32_t)((i * 7 + 3) % m.hp().vocab);
        std::vector<std::vector<float>> w1_ref;
        check_oracle(*bk, m, seq, w1_ref, lim);
        check_widths_and_stash(*bk, m.hp().vocab, seq, w1_ref);
        check_multi_and_prefill(*bk, m.hp().vocab, seq, w1_ref, lim);
    }
    std::filesystem::remove(path);
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "ministral3_metal: %s\n", e.what());
        return 1;
    }
}
