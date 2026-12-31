// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end Metal backend verification for Granite Docling V2 (both hd=64 500M and hd=128 2B decoder paths):
// synthesizes mini GGUFs with Granite muP scaling multipliers (embedding, residual, attention, logits) and verifies
// against CPU GraniteDoclingOracle, width bit-identity + rollback + save/stash/unstash, 2-slot batched forward_multi,
// prefill cut-invariance, and virtual-token set_image_rows injection.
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
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "core/image_rows.h"
#include "core/registry.h"
#include "gguf/quant.h"
#include "models/granite_docling/granite_docling.h"
#include "models/granite_docling/ref/ref_granite_docling.h"
#include "testing/test_guard.h"

namespace {

int g_fail = 0;
void expect(bool c, const char* expr, int line) {
    if (!c) {
        fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, line, expr);
        ++g_fail;
    }
}
#define EXPECT(c) expect((c), #c, __LINE__)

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
        while (d.size() % a != 0) d.push_back(0);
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

struct MiniConfig {
    uint64_t d = 64;
    uint64_t ff = 128;
    uint64_t nh = 8;
    uint64_t nkv = 2;
    uint64_t hd = 64;
    float residual_scale = 0.263f;
    float logit_scale = 4.0f;
};

std::vector<uint8_t> make_f32(size_t n, std::mt19937& rng, float mean, float sd) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<uint8_t> out(n * 4);
    for (size_t i = 0; i < n; ++i) {
        const float v = nd(rng);
        std::memcpy(out.data() + i * 4, &v, 4);
    }
    return out;
}

std::vector<uint8_t> make_q8_0(size_t n, std::mt19937& rng, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    const size_t nblk = n / 32;
    std::vector<uint8_t> out(nblk * 34);
    for (size_t b = 0; b < nblk; ++b) {
        float x[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            x[i] = nd(rng);
            amax = std::max(amax, std::fabs(x[i]));
        }
        const float d = amax / 127.0f;
        const uint16_t dh = tona::fp32_to_fp16(d);
        uint8_t* dst = out.data() + b * 34;
        std::memcpy(dst, &dh, 2);
        const float df = tona::fp16_to_fp32(dh);
        const float inv = df > 0.0f ? 1.0f / df : 0.0f;
        for (int i = 0; i < 32; ++i)
            dst[2 + i] =
                static_cast<uint8_t>(static_cast<int8_t>(std::clamp<long>(std::lround(x[i] * inv), -127, 127)));
    }
    return out;
}

void write_mini_gd(const std::string& path, const MiniConfig& c) {
    std::mt19937 rng(42 + static_cast<uint32_t>(c.hd));
    const uint64_t vocab = 64, layers = 2;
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
    add_q("token_embd.weight", {c.d, vocab}, 0.25f);
    add_f("output_norm.weight", {c.d}, 1.0f, 0.1f);
    add_q("output.weight", {c.d, vocab}, 0.12f);
    for (uint32_t l = 0; l < layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f(p + "attn_norm.weight", {c.d}, 1.0f, 0.1f);
        add_q(p + "attn_q.weight", {c.d, c.nh * c.hd}, 0.08f);
        add_q(p + "attn_k.weight", {c.d, c.nkv * c.hd}, 0.08f);
        add_q(p + "attn_v.weight", {c.d, c.nkv * c.hd}, 0.08f);
        add_q(p + "attn_output.weight", {c.nh * c.hd, c.d}, 0.05f);
        add_f(p + "ffn_norm.weight", {c.d}, 1.0f, 0.1f);
        add_q(p + "ffn_gate.weight", {c.d, c.ff}, 0.08f);
        add_q(p + "ffn_up.weight", {c.d, c.ff}, 0.08f);
        add_q(p + "ffn_down.weight", {c.ff, c.d}, 0.08f);
    }
    BufOut h;
    h.put<uint32_t>(0x46554747u);
    h.put<uint32_t>(3u);
    h.put<uint64_t>(ts.size());
    h.put<uint64_t>(15u);
    h.kv_str("general.architecture", "granite_docling");
    h.kv_u32("granite_docling.block_count", static_cast<uint32_t>(layers));
    h.kv_u32("granite_docling.embedding_length", static_cast<uint32_t>(c.d));
    h.kv_u32("granite_docling.feed_forward_length", static_cast<uint32_t>(c.ff));
    h.kv_u32("granite_docling.attention.head_count", static_cast<uint32_t>(c.nh));
    h.kv_u32("granite_docling.attention.head_count_kv", static_cast<uint32_t>(c.nkv));
    h.kv_u32("granite_docling.attention.key_length", static_cast<uint32_t>(c.hd));
    h.kv_u32("granite_docling.rope.dimension_count", static_cast<uint32_t>(c.hd));
    h.kv_u32("granite_docling.context_length", 256);
    h.kv_f32("granite_docling.attention.layer_norm_rms_epsilon", 1e-5f);
    h.kv_f32("granite_docling.rope.freq_base", 1e7f);
    h.kv_f32("granite_docling.embedding_scale", 12.0f);
    h.kv_f32("granite_docling.residual_scale", c.residual_scale);
    h.kv_f32("granite_docling.attention.scale", 1.0f / static_cast<float>(c.hd));
    h.kv_f32("granite_docling.logit_scale", c.logit_scale);
    uint64_t off = 0;
    for (const auto& t : ts) {
        h.str(t.name);
        h.put<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t dm : t.dims) h.put<uint64_t>(dm);
        h.put<uint32_t>(t.type);
        h.put<uint64_t>(off);
        off += (t.data.size() + 31u) & ~uint64_t{31};
    }
    h.pad(32);
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(h.d.data()), static_cast<std::streamsize>(h.d.size()));
    const char z[32] = {};
    for (const auto& t : ts) {
        f.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
        const size_t pad = ((t.data.size() + 31u) & ~size_t{31}) - t.data.size();
        if (pad != 0) f.write(z, static_cast<std::streamsize>(pad));
    }
}

int argmax(const float* v, size_t n) { return static_cast<int>(std::max_element(v, v + n) - v); }

double rel_dev(const float* a, const float* b, size_t n) {
    double md = 0, ma = 0;
    for (size_t i = 0; i < n; ++i) {
        md = std::max(md, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        ma = std::max(ma, std::fabs(static_cast<double>(a[i])));
    }
    return ma > 0 ? md / ma : md;
}

bool bits_eq(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

void check_oracle(tona::backend::Backend& bk, const tona::GraniteDoclingModel& m, const std::vector<int32_t>& seq,
                  std::vector<std::vector<float>>& w1_ref) {
    tona::ref::GraniteDoclingOracle oracle(m);
    const size_t V = m.hp().vocab;
    int top1 = 0;
    double worst = 0;
    bk.reset();
    for (size_t i = 0; i < seq.size(); ++i) {
        const std::vector<float> ref = oracle.step(seq[i], nullptr);
        const float* lg = bk.forward(&seq[i], 1);
        w1_ref.emplace_back(lg, lg + V);
        if (argmax(ref.data(), V) == argmax(lg, V)) ++top1;
        worst = std::max(worst, rel_dev(ref.data(), lg, V));
        bk.commit(1);
    }
    fprintf(stderr, "granite_docling_metal hd=%u oracle: %d/%zu top-1, worst rel dev %.3e\n", m.hp().head_dim, top1,
            seq.size(), worst);
    EXPECT(top1 == static_cast<int>(seq.size()));
    EXPECT(worst < 5e-3);
}

void check_widths_stash_and_images(tona::backend::Backend& bk, const tona::GraniteDoclingModel& m,
                                   const std::vector<int32_t>& seq, const std::vector<std::vector<float>>& w1_ref) {
    const size_t V = m.hp().vocab;
    std::mt19937 rng(7);
    bk.reset();
    size_t pos = 0;
    int diffs = 0;
    tona::backend::HostSnap snap;
    bool stashed = false;
    while (pos < seq.size()) {
        const int nb = static_cast<int>(std::min<size_t>((rng() % 8) + 1, seq.size() - pos));
        const float* lg = bk.forward(seq.data() + pos, nb);
        for (int t = 0; t < nb; ++t) {
            if (!bits_eq(lg + static_cast<size_t>(t) * V, w1_ref[pos + t].data(), V)) ++diffs;
        }
        const int m_commit = static_cast<int>(rng() % static_cast<size_t>(nb)) + 1;
        bk.commit(m_commit);
        pos += static_cast<size_t>(m_commit);
        if (!stashed && pos >= 12) {
            bk.save_state();
            bk.stash(snap);
            bk.reset();
            bk.unstash(snap);
            stashed = true;
        }
    }
    EXPECT(diffs == 0);

    // Virtual image row path: injecting token 5's raw embedding as a virtual token matches text token 5
    std::vector<float> img_emb(m.hp().d, 0.0f);
    tona::dequantize_rows(m.tok_embd()->type, m.tok_embd()->data, seq[0], 1, m.hp().d, img_emb.data());
    tona::backend::ImageRows rows{};
    rows.width = static_cast<int>(m.hp().d);
    rows.lookup = [&](int32_t id) -> const float* {
        return id == tona::backend::kVirtualIdBase ? img_emb.data() : nullptr;
    };
    EXPECT(bk.set_image_rows(&rows));
    bk.reset();
    const int32_t vtok = tona::backend::kVirtualIdBase;
    const float* vlg = bk.forward(&vtok, 1);
    EXPECT(rel_dev(w1_ref[0].data(), vlg, V) < 1e-5);
    bk.commit(1);
    bk.set_image_rows(nullptr);
}

void check_multi_and_prefill(tona::backend::Backend& bk, size_t V, const std::vector<int32_t>& seq,
                             const std::vector<std::vector<float>>& w1_ref) {
    bk.use_slot(0);
    bk.reset();
    bk.use_slot(1);
    bk.reset();
    int mdiffs = 0;
    const int slots[2] = {0, 1};
    for (size_t p = 0; p + 2 <= 16; p += 2) {
        const int ns[2] = {2, 2};
        const int32_t tok[4] = {seq[p], seq[p + 1], seq[p], seq[p + 1]};
        const float* lg = bk.forward_multi(slots, ns, 2, tok);
        for (int s = 0; s < 2; ++s) {
            for (int t = 0; t < 2; ++t) {
                if (!bits_eq(lg + static_cast<size_t>(s * 2 + t) * V, w1_ref[p + t].data(), V)) ++mdiffs;
            }
            bk.use_slot(s);
            bk.commit(2);
        }
    }
    EXPECT(mdiffs == 0);

    bk.use_slot(0);
    bk.reset();
    bk.prefill(seq.data(), 20, nullptr);
    int pdiffs = 0;
    for (size_t p = 20; p < seq.size(); ++p) {
        const float* lg = bk.forward(&seq[p], 1);
        if (rel_dev(w1_ref[p].data(), lg, V) > 5e-4) ++pdiffs;
        bk.commit(1);
    }
    EXPECT(pdiffs == 0);

    std::vector<float> nll_one;
    bk.reset();
    bk.prefill(seq.data(), 20, &nll_one);
    const float* lg_one = bk.forward(&seq[20], 1);
    const std::vector<float> one(lg_one, lg_one + V);
    bk.commit(1);

    bk.reset();
    bk.prefill(seq.data(), 7, nullptr);
    bk.prefill(seq.data() + 7, 13, nullptr);
    const float* lg_cut = bk.forward(&seq[20], 1);
    EXPECT(rel_dev(one.data(), lg_cut, V) < 1e-4);
    bk.commit(1);
}

void check_encoder_unwind_recovery(tona::backend::Backend& bk, size_t V, const std::vector<int32_t>& seq,
                                   const std::vector<std::vector<float>>& w1_ref) {
    // Out-of-range token throws after compute encoder creation: ComputeEncoderGuard must endEncoding on unwind
    // without aborting, and a subsequent valid forward must succeed.
    bk.reset();
    for (int32_t bad : {int32_t{-1}, static_cast<int32_t>(V)}) {
        bool threw = false;
        try {
            (void)bk.forward(&bad, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT(threw);
    }
    const float* lg_ok = bk.forward(seq.data(), 1);
    EXPECT(bits_eq(w1_ref[0].data(), lg_ok, V));
    bk.commit(1);
}

void run_preset(const MiniConfig& cfg, const std::string& tag) {
    const std::string path =
        (std::filesystem::temp_directory_path() / ("test_granite_docling_metal_" + tag + ".gguf")).string();
    write_mini_gd(path, cfg);
    {
        const tona::GraniteDoclingModel m(path);
        tona::backend::CreateOptions opts{};
        opts.max_ctx = 64;
        auto bk = tona::metal::create(m, opts);
        std::vector<int32_t> seq(24);
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = static_cast<int32_t>((i * 7 + 3) % m.hp().vocab);
        std::vector<std::vector<float>> w1_ref;
        check_oracle(*bk, m, seq, w1_ref);
        check_widths_stash_and_images(*bk, m, seq, w1_ref);
        check_multi_and_prefill(*bk, m.hp().vocab, seq, w1_ref);
        check_encoder_unwind_recovery(*bk, m.hp().vocab, seq, w1_ref);
    }
    std::filesystem::remove(path);
}

}  // namespace

static int test_main() {
    setenv("TONA_DETERMINISTIC", "1", 1);
    setenv("TONA_SEQS", "2", 1);
    setenv("TONA_PREFILL_CHUNK", "32", 1);
    tona::metal::register_backend();
    run_preset({64, 128, 8, 2, 64, 0.263f, 4.0f}, "500m_hd64");
    run_preset({64, 128, 8, 2, 128, 0.22f, 8.0f}, "2b_hd128");
    return g_fail ? 1 : 0;
}

int main() {
    return tona::test::guard("granite_docling_metal", [] { return test_main(); });
}
