// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end Metal backend verification for mistral3 (Ministral 3 14B Instruct): synthesizes a 2-layer mini mistral3
// GGUF (head_dim=128, 8Q/2KV heads, YaRN factor=16, orig_ctx=16, llama_4_scaling beta=0.1 so pos>=16 exercises query
// temperature scaling) and verifies against CPU Mistral3Oracle, width bit-identity (1..8 + rollback + save/stash),
// 2-slot batched forward_multi, and prefill cut-invariance. Run it without an argument for the int8 KV cache (the
// default; the oracle holds F16 K and V, so its limits are the int8 rounding of this model) and with `f16` for the F16
// cache (TONA_MINISTRAL_KV=f16, exact limits).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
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

struct BufOut {
    std::vector<uint8_t> d;
    template <class T>
    void put(T v) {
        const size_t n = d.size();
        d.resize(n + sizeof(T));
        std::memcpy(d.data() + n, &v, sizeof(T));
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        d.insert(d.end(), s.begin(), s.end());
    }
    void pad(size_t a) {
        while (d.size() % a) d.push_back(0);
    }
    void kv_str(const std::string& k, const std::string& v) { str(k), put<uint32_t>(8), str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k), put<uint32_t>(4), put<uint32_t>(v); }
    void kv_f32(const std::string& k, float v) { str(k), put<uint32_t>(6), put<float>(v); }
};

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;  // 0 = F32, 8 = Q8_0
    std::vector<uint8_t> data;
};

std::vector<uint8_t> make_f32(size_t n, std::mt19937& rng, float mean, float sd) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<uint8_t> out(n * 4);
    for (size_t i = 0; i < n; i++) {
        const float v = nd(rng);
        std::memcpy(out.data() + i * 4, &v, 4);
    }
    return out;
}

std::vector<uint8_t> make_q8_0(size_t n, std::mt19937& rng, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    const size_t nblk = n / 32;
    std::vector<uint8_t> out(nblk * 34);
    for (size_t b = 0; b < nblk; b++) {
        float x[32], amax = 0.0f;
        for (int i = 0; i < 32; i++) x[i] = nd(rng), amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f;
        const _Float16 dh = (_Float16)d;
        uint8_t* dst = out.data() + b * 34;
        std::memcpy(dst, &dh, 2);
        const float inv = (float)dh > 0.0f ? 1.0f / (float)dh : 0.0f;
        for (int i = 0; i < 32; i++) dst[2 + i] = (uint8_t)(int8_t)std::clamp((int)std::lround(x[i] * inv), -127, 127);
    }
    return out;
}

void write_mini_ministral3(const std::string& path) {
    std::mt19937 rng(42);
    const uint64_t d = 64, ff = 128, nh = 8, nkv = 2, hd = 128, vocab = 64, layers = 2;
    std::vector<TensorSpec> ts;
    auto add_f = [&](const std::string& n, std::vector<uint64_t> dm, float m, float s) {
        size_t tot = 1;
        for (uint64_t v : dm) tot *= v;
        ts.push_back({n, std::move(dm), 0, make_f32(tot, rng, m, s)});
    };
    auto add_q = [&](const std::string& n, std::vector<uint64_t> dm, float s) {
        size_t tot = 1;
        for (uint64_t v : dm) tot *= v;
        ts.push_back({n, std::move(dm), 8, make_q8_0(tot, rng, s)});
    };
    add_q("token_embd.weight", {d, vocab}, 0.25f);
    add_f("output_norm.weight", {d}, 1.0f, 0.1f);
    add_q("output.weight", {d, vocab}, 0.12f);
    for (uint32_t l = 0; l < layers; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f(p + "attn_norm.weight", {d}, 1.0f, 0.1f);
        add_q(p + "attn_q.weight", {d, nh * hd}, 0.08f);
        add_q(p + "attn_k.weight", {d, nkv * hd}, 0.08f);
        add_q(p + "attn_v.weight", {d, nkv * hd}, 0.08f);
        add_q(p + "attn_output.weight", {nh * hd, d}, 0.05f);
        add_f(p + "ffn_norm.weight", {d}, 1.0f, 0.1f);
        add_q(p + "ffn_gate.weight", {d, ff}, 0.08f);
        add_q(p + "ffn_up.weight", {d, ff}, 0.08f);
        add_q(p + "ffn_down.weight", {ff, d}, 0.08f);
    }
    BufOut h;
    h.put<uint32_t>(0x46554747u);
    h.put<uint32_t>(3u);
    h.put<uint64_t>(ts.size());
    h.put<uint64_t>(15u);
    h.kv_str("general.architecture", "mistral3");
    h.kv_u32("mistral3.block_count", (uint32_t)layers);
    h.kv_u32("mistral3.embedding_length", (uint32_t)d);
    h.kv_u32("mistral3.feed_forward_length", (uint32_t)ff);
    h.kv_u32("mistral3.attention.head_count", (uint32_t)nh);
    h.kv_u32("mistral3.attention.head_count_kv", (uint32_t)nkv);
    h.kv_u32("mistral3.attention.key_length", (uint32_t)hd);
    h.kv_u32("mistral3.rope.dimension_count", (uint32_t)hd);
    h.kv_u32("mistral3.context_length", 256);
    h.kv_f32("mistral3.attention.layer_norm_rms_epsilon", 1e-5f);
    h.kv_f32("mistral3.rope.freq_base", 1e9f);
    h.kv_f32("mistral3.rope.scaling.factor", 16.0f);
    h.kv_u32("mistral3.rope.scaling.original_context_length", 16);
    h.kv_f32("mistral3.rope.scaling.yarn_beta_fast", 32.0f);
    h.kv_f32("mistral3.attention.temperature_scale", 0.1f);
    uint64_t off = 0;
    for (const auto& t : ts) {
        h.str(t.name);
        h.put<uint32_t>((uint32_t)t.dims.size());
        for (uint64_t dm : t.dims) h.put<uint64_t>(dm);
        h.put<uint32_t>(t.type);
        h.put<uint64_t>(off);
        off += (t.data.size() + 31) & ~uint64_t{31};
    }
    h.pad(32);
    std::ofstream f(path, std::ios::binary);
    f.write((const char*)h.d.data(), (std::streamsize)h.d.size());
    for (const auto& t : ts) {
        f.write((const char*)t.data.data(), (std::streamsize)t.data.size());
        const size_t pad = ((t.data.size() + 31) & ~size_t{31}) - t.data.size();
        const char z[32] = {};
        if (pad) f.write(z, (std::streamsize)pad);
    }
}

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

int main(int argc, char** argv) {
    const bool f16 = argc > 1 && std::strcmp(argv[1], "f16") == 0;
    if (f16) setenv("TONA_MINISTRAL_KV", "f16", 1);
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
