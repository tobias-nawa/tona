// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end Metal backend verification for Kolibri 1.1 (arch/kolibri1): synthesizes a valid 5-layer mini Kolibri1
// GGUF covering every op (sandwich RMSNorm, sliding-window f16 ring with NeoX RoPE wraparound, shared NVFP4 sparse
// attention with exact raw-mean block summaries, pool + top-k selection, dense SwiGLU FFN, raw-logit sigmoid+bias MoE
// with ungated shared expert) and verifies against CPU Kolibri1Oracle, width bit-identity (1..8 + rollback + stash),
// 2-slot batched forward_multi, and prefill cut-invariance.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "core/registry.h"
#include "gguf/gguf.h"
#include "models/kolibri1/kolibri1.h"
#include "models/kolibri1/ref/ref_kolibri1.h"
#include "testing/test_guard.h"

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
    void kv_bool(const std::string& k, bool v) { str(k), put<uint32_t>(7), put<uint8_t>(v ? 1 : 0); }
    void kv_bool_arr(const std::string& k, const std::vector<bool>& a) {
        str(k), put<uint32_t>(9), put<uint32_t>(7), put<uint64_t>(a.size());
        for (bool b : a) put<uint8_t>(b ? 1 : 0);
    }
    void kv_i32_arr(const std::string& k, const std::vector<int32_t>& a) {
        str(k), put<uint32_t>(9), put<uint32_t>(5), put<uint64_t>(a.size());
        for (int32_t x : a) put<int32_t>(x);
    }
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

void add_layer_tensors(std::vector<TensorSpec>& ts, uint32_t l, std::mt19937& rng, bool owns_kv, bool is_moe) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const uint64_t d = 64, nh = 12, nkv = 1, hd = 128, qd = nh * hd;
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
    add_f(p + "attn_norm.weight", {d}, 1.0f, 0.1f);
    add_f(p + "post_attention_norm.weight", {d}, 1.0f, 0.1f);
    add_f(p + "ffn_norm.weight", {d}, 1.0f, 0.1f);
    add_f(p + "post_ffw_norm.weight", {d}, 1.0f, 0.1f);
    add_q(p + "attn_q.weight", {d, qd}, 0.08f);
    add_f(p + "attn_q_norm.weight", {hd}, 1.0f, 0.1f);
    add_q(p + "attn_output.weight", {qd, d}, 0.05f);
    if (owns_kv) {
        add_q(p + "attn_k.weight", {d, nkv * hd}, 0.08f);
        add_q(p + "attn_v.weight", {d, nkv * hd}, 0.08f);
        add_f(p + "attn_k_norm.weight", {hd}, 1.0f, 0.1f);
    }
    if (!is_moe) {
        add_q(p + "ffn_gate.weight", {d, 64}, 0.08f);
        add_q(p + "ffn_up.weight", {d, 64}, 0.08f);
        add_q(p + "ffn_down.weight", {64, d}, 0.08f);
        return;
    }
    add_q(p + "ffn_gate_inp.weight", {d, 8}, 0.2f);
    add_f(p + "exp_probs_b.bias", {8}, 0.0f, 0.15f);
    add_q(p + "ffn_gate_exps.weight", {d, 64, 8}, 0.08f);
    add_q(p + "ffn_up_exps.weight", {d, 64, 8}, 0.08f);
    add_q(p + "ffn_down_exps.weight", {64, d, 8}, 0.08f);
    add_q(p + "ffn_gate_shexp.weight", {d, 64}, 0.08f);
    add_q(p + "ffn_up_shexp.weight", {d, 64}, 0.08f);
    add_q(p + "ffn_down_shexp.weight", {64, d}, 0.08f);
}

struct ModelCfg {
    const char* name;
    std::vector<bool> swa;
    std::vector<bool> idx;
    std::vector<int32_t> src;
    int min_top1;
    double max_rel;
    double max_pf_rel;
};

void write_mini_kolibri(const std::string& path, const ModelCfg& cfg) {
    std::mt19937 rng(42);
    std::vector<TensorSpec> ts;
    ts.push_back({"token_embd.weight", {64, 64}, 8, make_q8_0(size_t{64} * 64, rng, 0.25f)});
    ts.push_back({"output_norm.weight", {64}, 0, make_f32(64, rng, 1.0f, 0.1f)});
    ts.push_back({"output.weight", {64, 64}, 8, make_q8_0(size_t{64} * 64, rng, 0.15f)});
    for (uint32_t l = 0; l < 5; l++) add_layer_tensors(ts, l, rng, cfg.src[l] == (int32_t)l, l >= 1);

    BufOut kv;
    kv.kv_str("general.architecture", "kolibri1");
    kv.kv_u32("kolibri1.block_count", 5);
    kv.kv_u32("kolibri1.embedding_length", 64);
    kv.kv_u32("kolibri1.context_length", 512);
    kv.kv_u32("kolibri1.vocab_size", 64);
    kv.kv_f32("kolibri1.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.kv_u32("kolibri1.attention.head_count", 12);
    kv.kv_u32("kolibri1.attention.head_count_kv", 1);
    kv.kv_u32("kolibri1.attention.key_length", 128);
    kv.kv_u32("kolibri1.attention.value_length", 128);
    kv.kv_u32("kolibri1.rope.dimension_count", 128);
    kv.kv_f32("kolibri1.rope.freq_base", 10000.0f);
    kv.kv_u32("kolibri1.attention.sliding_window", 16);
    kv.kv_u32("kolibri1.leading_dense_block_count", 1);
    kv.kv_u32("kolibri1.feed_forward_length", 64);
    kv.kv_u32("kolibri1.expert_count", 8);
    kv.kv_u32("kolibri1.expert_used_count", 2);
    kv.kv_u32("kolibri1.expert_feed_forward_length", 64);
    kv.kv_u32("kolibri1.expert_shared_feed_forward_length", 64);
    kv.kv_u32("kolibri1.expert_shared_count", 1);
    kv.kv_u32("kolibri1.expert_gating_func", 2);
    kv.kv_bool("kolibri1.expert_weights_norm", false);
    kv.kv_u32("kolibri1.attention.indexer.top_k", 12);
    kv.kv_u32("kolibri1.attention.indexer.candidate_block_size", 8);
    kv.kv_u32("kolibri1.attention.indexer.candidate_top_k_blocks", 4);
    kv.kv_bool_arr("kolibri1.attention.sliding_window_pattern", cfg.swa);
    kv.kv_bool_arr("kolibri1.attention.indexer.types", cfg.idx);
    kv.kv_i32_arr("kolibri1.attention.kv_source_map", cfg.src);

    BufOut out;
    out.d.insert(out.d.end(), {'G', 'G', 'U', 'F'});
    out.put<uint32_t>(3);
    out.put<uint64_t>(ts.size());
    out.put<uint64_t>(28);
    out.d.insert(out.d.end(), kv.d.begin(), kv.d.end());
    uint64_t off = 0;
    for (const TensorSpec& t : ts) {
        out.str(t.name);
        out.put<uint32_t>((uint32_t)t.dims.size());
        for (uint64_t dm : t.dims) out.put<uint64_t>(dm);
        out.put<uint32_t>(t.type);
        out.put<uint64_t>(off);
        off = (off + t.data.size() + 31) / 32 * 32;
    }
    out.pad(32);
    const size_t data_base = out.d.size();
    for (const TensorSpec& t : ts) {
        out.d.insert(out.d.end(), t.data.begin(), t.data.end());
        while ((out.d.size() - data_base) % 32) out.d.push_back(0);
    }
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.d.data()), (std::streamsize)out.d.size());
}

int argmax(const float* v, size_t n) { return (int)(std::max_element(v, v + n) - v); }

double rel_dev(const float* a, const float* b, size_t n) {
    double md = 0.0, mr = 0.0;
    for (size_t i = 0; i < n; i++)
        md = std::max(md, (double)std::fabs(a[i] - b[i])), mr = std::max(mr, (double)std::fabs(b[i]));
    return md / std::max(mr, 1e-30);
}

void check_oracle_and_widths(const tona::Kolibri1Model& model, tona::backend::Backend& be, const ModelCfg& cfg) {
    const size_t V = model.hp().vocab;
    const int N = 160;  // > 148 (triggers top-k selection) and > 32 (triggers pool selection) and > 16 (ring wraps)
    std::vector<int32_t> seq(N);
    for (int i = 0; i < N; i++) seq[i] = (i * 17 + 5) % (int)V;

    tona::ref::Kolibri1Oracle oracle(model);
    be.reset();
    std::vector<std::vector<float>> w1_logits(N);
    int top1_ok = 0;
    double worst_rel = 0.0;
    for (int i = 0; i < N; i++) {
        const float* lg = be.forward(&seq[i], 1);
        be.commit(1);
        w1_logits[i].assign(lg, lg + V);
        const std::vector<float> ref = oracle.step(seq[i]);
        top1_ok += argmax(lg, V) == argmax(ref.data(), V);
        worst_rel = std::max(worst_rel, rel_dev(lg, ref.data(), V));
    }
    printf("  [%s] oracle: %d/%d top-1 equal, worst rel dev %.2e\n", cfg.name, top1_ok, N, worst_rel);
    EXPECT(top1_ok >= cfg.min_top1);
    if (cfg.max_rel > 0.0) EXPECT(worst_rel < cfg.max_rel);

    // Width bit-identity with random widths 1..8, partial commits (rollback), save/load, stash/unstash
    be.reset();
    std::mt19937 rng(7);
    int pos = 0, bit_diffs = 0;
    bool did_snap = false;
    while (pos < N) {
        if (!did_snap && pos >= 70) {
            be.save_state();
            tona::backend::HostSnap snap;
            be.stash(snap);
            be.reset();
            be.unstash(snap);
            did_snap = true;
        }
        const int nb = std::min<int>((int)(rng() % 8) + 1, N - pos);
        const float* lg = be.forward(seq.data() + pos, nb);
        for (int b = 0; b < nb; b++)
            if (std::memcmp(lg + (size_t)b * V, w1_logits[pos + b].data(), V * 4) != 0) bit_diffs++;
        const int acc = (pos + nb < N && nb > 1) ? (int)(rng() % (uint32_t)nb) + 1 : nb;
        be.commit(acc);
        pos += acc;
    }
    printf("  widths (1..8 + rollback + stash): %d bit-diffs over %d tokens\n", bit_diffs, N);
    EXPECT(bit_diffs == 0);
}

// 2-slot batched forward_multi is bit for bit the decode of each slot alone
void check_multislot(tona::backend::Backend& be, const std::vector<int32_t>& seq0, const std::vector<int32_t>& seq1,
                     const std::vector<std::vector<float>>& dec_lg, const std::vector<std::vector<float>>& dec_lg1) {
    const int N = static_cast<int>(seq0.size());
    const size_t V = dec_lg[0].size();
    be.use_slot(0), be.reset();
    be.use_slot(1), be.reset();
    int p0 = 0, p1 = 0, m_diffs = 0;
    std::mt19937 rng(19);
    while (p0 < N && p1 < N) {
        const int n0 = std::min<int>((int)(rng() % 4) + 1, N - p0);
        const int n1 = std::min<int>((int)(rng() % 4) + 1, N - p1);
        const int slots[2] = {0, 1}, ns[2] = {n0, n1};
        std::vector<int32_t> tok;
        tok.insert(tok.end(), seq0.begin() + p0, seq0.begin() + p0 + n0);
        tok.insert(tok.end(), seq1.begin() + p1, seq1.begin() + p1 + n1);
        const float* lg = be.forward_multi(slots, ns, 2, tok.data());
        for (int b = 0; b < n0; b++)
            if (std::memcmp(lg + (size_t)b * V, dec_lg[p0 + b].data(), V * 4) != 0) m_diffs++;
        for (int b = 0; b < n1; b++)
            if (std::memcmp(lg + (size_t)(n0 + b) * V, dec_lg1[p1 + b].data(), V * 4) != 0) m_diffs++;
        be.use_slot(0), be.commit(n0);
        be.use_slot(1), be.commit(n1);
        p0 += n0, p1 += n1;
    }
    printf("  2-slot forward_multi: %d bit-diffs\n", m_diffs);
    EXPECT(m_diffs == 0);
}

void check_prefill_and_multislot(const tona::Kolibri1Model& model, tona::backend::Backend& be, const ModelCfg& cfg) {
    const size_t V = model.hp().vocab;
    const int N = 160, P = 152;
    std::vector<int32_t> seq0(N), seq1(N);
    for (int i = 0; i < N; i++) seq0[i] = (i * 17 + 5) % (int)V, seq1[i] = (i * 29 + 3) % (int)V;

    // Decode-only reference for post-prefill tokens
    be.use_slot(0);
    be.reset();
    std::vector<std::vector<float>> dec_lg(N), dec_lg1(N);
    for (int i = 0; i < N; i++) {
        const float* lg = be.forward(&seq0[i], 1);
        be.commit(1);
        dec_lg[i].assign(lg, lg + V);
    }
    be.reset();
    for (int i = 0; i < N; i++) {
        const float* lg = be.forward(&seq1[i], 1);
        be.commit(1);
        dec_lg1[i].assign(lg, lg + V);
    }

    // Prefill single chunk vs 3 uneven cuts
    be.reset();
    be.prefill(seq0.data(), P, nullptr);
    be.save_state();
    tona::backend::HostSnap snap1;
    be.stash(snap1);

    be.reset();
    be.prefill(seq0.data(), 37, nullptr);
    be.prefill(seq0.data() + 37, 61, nullptr);
    be.prefill(seq0.data() + 98, P - 98, nullptr);
    be.save_state();
    tona::backend::HostSnap snap3;
    be.stash(snap3);

    const bool cuts_eq = snap1.state == snap3.state && snap1.kv == snap3.kv && snap1.pool == snap3.pool;
    int pf_top1 = 0;
    double pf_rel = 0.0;
    for (int i = P; i < N; i++) {
        const float* lg = be.forward(&seq0[i], 1);
        be.commit(1);
        pf_top1 += argmax(lg, V) == argmax(dec_lg[i].data(), V);
        pf_rel = std::max(pf_rel, rel_dev(lg, dec_lg[i].data(), V));
    }
    printf("  prefill cuts byte-equal: %s; post-prefill %d/%d top-1, worst rel %.2e\n", cuts_eq ? "yes" : "no", pf_top1,
           N - P, pf_rel);
    EXPECT(cuts_eq);
    EXPECT(pf_top1 == N - P);
    EXPECT(pf_rel < cfg.max_pf_rel);

    check_multislot(be, seq0, seq1, dec_lg, dec_lg1);
}

// The restore point in pieces (Backend::stash_head, stash_plane_bytes, stash_kv_rows), read in rows of 7 as the server
// writes its checkpoint file through a small buffer, is byte for byte the whole stash; a second backend that loads it
// (a restart) gives the logits of the first one bit for bit
void check_stash_pieces(const tona::Kolibri1Model& model, tona::backend::Backend& be, const ModelCfg& cfg) {
    const int V = (int)model.hp().vocab, P = 100;
    std::vector<int32_t> seq(P + 1);
    for (int i = 0; i <= P; i++) seq[i] = (i * 11 + 5) % V;
    be.use_slot(0), be.reset();
    be.prefill(seq.data(), P, nullptr);
    be.save_state();
    tona::backend::HostSnap whole, pieces;
    be.stash(whole);
    be.stash_head(pieces);
    EXPECT(be.stash_in_pieces() && pieces.kv.empty());
    const std::vector<size_t> planes = be.stash_plane_bytes();
    for (size_t pl = 0; pl < planes.size(); pl++)
        for (int r0 = 0; r0 < P; r0 += 7) {
            const int rows = std::min(7, P - r0);
            const uint8_t* src = be.stash_kv_rows(pl, (size_t)r0, (size_t)rows, nullptr);
            pieces.kv.insert(pieces.kv.end(), src, src + (size_t)rows * planes[pl]);
        }
    const bool same = pieces.kv == whole.kv && pieces.state == whole.state && pieces.pool == whole.pool &&
                      pieces.tokens == whole.tokens && pieces.pos == whole.pos;
    const float* lg = be.forward(&seq[P], 1);
    const std::vector<float> want(lg, lg + V);
    be.commit(1);
    tona::backend::CreateOptions co;
    co.max_ctx = 256;
    auto again = tona::backend::registry::create("metal", model, co);
    again->unstash(pieces);
    const float* lg2 = again->forward(&seq[P], 1);
    const bool restart_eq = std::memcmp(lg2, want.data(), (size_t)V * 4) == 0;
    again->commit(1);
    printf("  stash in pieces (%s): byte-equal to the whole stash: %s; restart gives the same logits: %s\n", cfg.name,
           same ? "yes" : "no", restart_eq ? "yes" : "no");
    EXPECT(same);
    EXPECT(restart_eq);
}

}  // namespace

static int run() {
    setenv("TONA_DETERMINISTIC", "1", 1);
    setenv("TONA_SEQS", "2", 1);
    setenv("TONA_PREFILL_CHUNK", "256", 1);
    tona::metal::register_backend();
    const std::vector<ModelCfg> cfgs = {
        {"sparse",
         {false, false, false, false, false},
         {true, false, true, false, false},
         {0, 0, 2, 2, 2},
         160,
         1e-4,
         1e-4},
        {"sliding",
         {true, true, true, true, true},
         {false, false, false, false, false},
         {0, 1, 2, 3, 4},
         160,
         5e-3,
         1e-3},
        // Mixed layers: f16 sliding rounding upstream of 4-bit NVFP4 sparse K/V can flip a nibble on tiny d=64
        {"mixed",
         {true, false, true, false, false},
         {false, true, false, false, true},
         {0, 1, 2, 1, 4},
         155,
         0.0,
         1e-2},
    };
    const std::string path = "/tmp/tona_test_mini_kolibri1.gguf";
    for (const ModelCfg& cfg : cfgs) {
        write_mini_kolibri(path, cfg);
        const tona::Kolibri1Model model(path);
        tona::backend::CreateOptions co;
        co.max_ctx = 256;
        auto be = tona::backend::registry::create("metal", model, co);
        check_oracle_and_widths(model, *be, cfg);
        check_prefill_and_multislot(model, *be, cfg);
        check_stash_pieces(model, *be, cfg);
    }
    std::remove(path.c_str());
    if (g_fail != 0) {
        fprintf(stderr, "kolibri1_metal: %d failure(s)\n", g_fail);
        return 1;
    }
    printf("kolibri1_metal: ok\n");
    return 0;
}

int main() {
    return tona::test::guard("kolibri1_metal", [] { return run(); });
}
