// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end Metal GPU verification for Inkling-2-Mini (ArchId::Inkling2Loop):
//   1. Synthesizes a mini 8-layer looped Inkling2 GGUF (local + global + dynamic conv + 3 core passes + non-empty bank
//      + depth attention + SITU MoE + softcap + vocab_real padding + tau > 1 for pos >= 8)
//   2. Verifies Metal decode against CPU Inkling2Oracle (int8 KV with TONA_REF_KV8=1, F16 with TONA_INKLING_KV=f16)
//   3. Verifies width 1..8 bit-identity, rollback, save/load, stash/unstash, byte-equal prefill cuts, 2-slot multi
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "core/backend.h"
#include "core/registry.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/ref/ref_inkling2_loop.h"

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
    template <typename T>
    void put(T v) {
        const size_t n = d.size();
        d.resize(n + sizeof(T));
        std::memcpy(d.data() + n, &v, sizeof(T));
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        d.insert(d.end(), s.begin(), s.end());
    }
    void kv_u32(const std::string& k, uint32_t v) { str(k), put<uint32_t>(4), put<uint32_t>(v); }
    void kv_f32(const std::string& k, float v) { str(k), put<uint32_t>(6), put<float>(v); }
    void kv_bool(const std::string& k, bool v) { str(k), put<uint32_t>(7), put<uint8_t>(v ? 1 : 0); }
    void kv_str(const std::string& k, const std::string& v) { str(k), put<uint32_t>(8), str(v); }
    void kv_i32_arr(const std::string& k, const std::vector<int32_t>& a) {
        str(k), put<uint32_t>(9), put<uint32_t>(5), put<uint64_t>(a.size());
        for (int32_t v : a) put<int32_t>(v);
    }
    void pad(size_t a) {
        while (d.size() % a) d.push_back(0);
    }
};

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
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
        const _Float16 dh = (_Float16)(amax / 127.0f);
        uint8_t* dst = out.data() + b * 34;
        std::memcpy(dst, &dh, 2);
        const float inv = (float)dh > 0.0f ? 1.0f / (float)dh : 0.0f;
        for (int i = 0; i < 32; i++) dst[2 + i] = (uint8_t)(int8_t)std::clamp((int)std::lround(x[i] * inv), -127, 127);
    }
    return out;
}

constexpr uint64_t D = 64, VOCAB = 64, REAL = 58, NH = 6, NKV = 2, HD = 128, WIN = 16, REL = 16, CONV = 4;
constexpr uint64_t E = 8, FF = 64, RANK = 32, LAYERS = 8;

void add_layer(std::vector<TensorSpec>& ts, uint32_t l, bool local, bool core, std::mt19937& rng) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const uint64_t qd = NH * HD, kv = NKV * HD;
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
    add_q(p + "attn_q.weight", {D, qd}, 0.08f);
    add_q(p + "attn_k.weight", {D, kv}, 0.08f);
    add_q(p + "attn_v.weight", {D, kv}, 0.08f);
    add_q(p + "attn_output.weight", {qd, D}, 0.05f);
    add_q(p + "attn_gate.weight", {D, qd}, 0.08f);
    add_f(p + "attn_q_clip.weight", {HD, NH}, 1.0f, 0.1f);
    add_q(p + "attn_sink_proj.weight", {D, NH}, 0.08f);
    add_q(p + "attn_rel.weight", {D, REL * NH}, 0.08f);
    add_f(p + "attn_rel_bias.weight", {REL, WIN}, 0.0f, 0.15f);
    add_f(p + "attn_rel_clip.weight", {REL, NH}, 1.0f, 0.1f);
    add_f(p + "attn_k_conv.weight", {CONV, kv}, 0.0f, 0.2f);
    add_f(p + "attn_v_conv.weight", {CONV, kv}, 0.0f, 0.2f);
    add_f(p + "attn_post_conv.weight", {CONV, D}, 0.0f, 0.2f);
    add_f(p + "ffn_post_conv.weight", {CONV, D}, 0.0f, 0.2f);
    if (local) {
        add_f(p + "attn_norm.weight", {D}, 1.0f, 0.1f);
    } else {
        add_f(p + "attn_q_inp_norm.weight", {D}, 1.0f, 0.1f);
        add_f(p + "attn_k_inp_norm.weight", {D}, 1.0f, 0.1f);
        add_f(p + "attn_v_inp_norm.weight", {D}, 1.0f, 0.1f);
        add_q(p + "attn_k_conv_proj.weight", {D, CONV * NKV}, 0.1f);
        add_q(p + "attn_v_conv_proj.weight", {D, CONV * NKV}, 0.1f);
    }
    if (l > 0)
        add_f(p + "attn_res_query.weight", local ? std::vector<uint64_t>{D} : std::vector<uint64_t>{D, 3}, 0, 0.1f);
    add_f(p + "ffn_res_query.weight", {D}, 0.0f, 0.1f);
    add_f(p + "ffn_norm.weight", {D}, 1.0f, 0.1f);
    add_q(p + "ffn_gate_inp.weight", {D, E}, 0.2f);
    add_f(p + "exp_probs_b.bias", {E}, 0.0f, 0.15f);
    add_q(p + "ffn_gate_up_exps.weight", {D, 2 * FF, E}, 0.08f);
    add_q(p + "ffn_down_exps.weight", {FF, D, E}, 0.08f);
    if (!core) return;
    add_f(p + "loop_msg_query.weight", {D, 4}, 0.0f, 0.1f);
    for (const char* c : {"q", "k", "v", "ffn"}) {
        const std::string n = p + "loop_" + c + "_ctrl_";
        add_q(n + "down.weight", {2 * D, RANK}, 0.08f);
        add_q(n + "gain.weight", {RANK, D}, 0.08f);
        add_q(n + "forget.weight", {RANK, D}, 0.08f);
    }
}

void write_mini_inkling(const std::string& path) {
    std::mt19937 rng(42);
    std::vector<TensorSpec> ts;
    ts.push_back({"token_embd.weight", {D, VOCAB}, 8, make_q8_0(D * VOCAB, rng, 0.25f)});
    ts.push_back({"token_embd_norm.weight", {D}, 0, make_f32(D, rng, 1.0f, 0.1f)});
    ts.push_back({"output_norm.weight", {D}, 0, make_f32(D, rng, 1.0f, 0.1f)});
    ts.push_back({"output_res_query.weight", {D}, 0, make_f32(D, rng, 0.0f, 0.1f)});
    ts.push_back({"output.weight", {D, VOCAB}, 8, make_q8_0(D * VOCAB, rng, 0.15f)});
    const std::vector<int32_t> pat = {1, 0, 1, 0, 1, 0, 1, 0};
    for (uint32_t l = 0; l < LAYERS; l++) add_layer(ts, l, pat[l] != 0, l >= 2 && l < 6, rng);

    BufOut kv;
    const std::string a = "inkling2_loop.";
    kv.kv_str("general.architecture", "inkling2_loop");
    kv.kv_u32(a + "block_count", LAYERS);
    kv.kv_u32(a + "context_length", 512);
    kv.kv_u32(a + "embedding_length", D);
    kv.kv_i32_arr(a + "attention.head_count", std::vector<int32_t>(LAYERS, NH));
    kv.kv_i32_arr(a + "attention.head_count_kv", std::vector<int32_t>(LAYERS, NKV));
    kv.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    kv.kv_u32(a + "attention.key_length", HD);
    kv.kv_u32(a + "attention.value_length", HD);
    kv.kv_u32(a + "attention.key_length_swa", HD);
    kv.kv_u32(a + "attention.value_length_swa", HD);
    kv.kv_u32(a + "expert_count", E);
    kv.kv_u32(a + "expert_used_count", 2);
    kv.kv_u32(a + "expert_feed_forward_length", FF);
    kv.kv_u32(a + "vocab_size", VOCAB);
    kv.kv_u32(a + "vocab_size_unpadded", REAL);
    kv.kv_u32(a + "rope.dimension_count", 0);
    kv.kv_u32(a + "attention.sliding_window", WIN);
    kv.kv_i32_arr(a + "attention.sliding_window_pattern", pat);
    kv.kv_u32(a + "shortconv.l_cache", CONV);
    kv.kv_f32(a + "expert_weights_scale", 8.0f);
    kv.kv_f32(a + "activation.situ_beta", 4.0f);
    kv.kv_f32(a + "activation.situ_linear_beta", 25.0f);
    kv.kv_u32(a + "attn_res.block_size", 2);
    kv.kv_f32(a + "final_logit_softcapping", 30.0f);
    kv.kv_u32(a + "attention.relative_length", REL);
    kv.kv_u32(a + "attention.relative_extent", WIN);
    kv.kv_f32(a + "attention.qk_clip", 22.6f);
    kv.kv_f32(a + "attention.relative_clip", 8.0f);
    kv.kv_u32(a + "attention.log_scale_floor", 8);
    kv.kv_f32(a + "attention.log_scale_alpha", 0.1f);
    kv.kv_u32(a + "loop.start", 2);
    kv.kv_u32(a + "loop.end", 6);
    kv.kv_u32(a + "loop.count", 3);
    kv.kv_u32(a + "loop.gate_rank", RANK);
    kv.kv_bool(a + "loop.varying", false);
    kv.kv_u32("general.quantization_version", 2);

    BufOut out;
    out.d.insert(out.d.end(), {'G', 'G', 'U', 'F'});
    out.put<uint32_t>(3);
    out.put<uint64_t>(ts.size());
    out.put<uint64_t>(37);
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
    const size_t base = out.d.size();
    for (const TensorSpec& t : ts) {
        out.d.insert(out.d.end(), t.data.begin(), t.data.end());
        while ((out.d.size() - base) % 32) out.d.push_back(0);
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

void check_oracle_and_widths(const tona::Inkling2LoopModel& model, tona::backend::Backend& be) {
    const size_t V = model.hp().vocab_real, VR = model.hp().vocab_real;
    const int N = 64;
    std::vector<int32_t> seq(N);
    for (int i = 0; i < N; i++) seq[i] = (i * 13 + 3) % (int)VR;

    tona::ref::Inkling2Oracle oracle(model);
    be.reset();
    std::vector<std::vector<float>> w1(N);
    int top1_ok = 0;
    double worst_rel = 0.0;
    for (int i = 0; i < N; i++) {
        const float* lg = be.forward(&seq[i], 1);
        be.commit(1);
        w1[i].assign(lg, lg + V);
        const std::vector<float> ref = oracle.step(seq[i]);
        top1_ok += argmax(lg, VR) == argmax(ref.data(), VR);
        worst_rel = std::max(worst_rel, rel_dev(lg, ref.data(), VR));
    }
    printf("  oracle: %d/%d top-1 equal, worst rel dev %.2e\n", top1_ok, N, worst_rel);
    EXPECT(top1_ok == N);
    EXPECT(worst_rel < 5e-3);

    be.reset();
    std::mt19937 rng(7);
    int pos = 0, bit_diffs = 0;
    bool did_snap = false;
    while (pos < N) {
        if (!did_snap && pos >= 28) {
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
            if (std::memcmp(lg + (size_t)b * V, w1[pos + b].data(), V * 4) != 0) bit_diffs++;
        const int acc = (pos + nb < N && nb > 1) ? (int)(rng() % (uint32_t)nb) + 1 : nb;
        be.commit(acc);
        pos += acc;
    }
    printf("  widths (1..8 + rollback + stash): %d bit-diffs over %d tokens\n", bit_diffs, N);
    EXPECT(bit_diffs == 0);
}

tona::backend::HostSnap snap_prefill_cuts(tona::backend::Backend& be, const std::vector<int32_t>& seq,
                                          const std::vector<int>& cuts) {
    be.reset();
    int off = 0;
    for (int n : cuts) {
        be.prefill(seq.data() + off, n, nullptr);
        off += n;
    }
    be.save_state();
    tona::backend::HostSnap snap;
    be.stash(snap);
    return snap;
}

bool snaps_equal(const tona::backend::HostSnap& a, const tona::backend::HostSnap& b) {
    return a.state == b.state && a.kv == b.kv && a.pool == b.pool;
}

void check_prefill_and_multislot(const tona::Inkling2LoopModel& model, tona::backend::Backend& be) {
    const size_t V = model.hp().vocab_real, VR = model.hp().vocab_real;
    const int N = 64, P = 56;
    std::vector<int32_t> seq0(N), seq1(N);
    for (int i = 0; i < N; i++) seq0[i] = (i * 13 + 3) % (int)VR, seq1[i] = (i * 19 + 7) % (int)VR;

    be.use_slot(0), be.reset();
    std::vector<std::vector<float>> dec0(N), dec1(N);
    for (int i = 0; i < N; i++) {
        const float* lg = be.forward(&seq0[i], 1);
        be.commit(1);
        dec0[i].assign(lg, lg + V);
    }
    be.reset();
    for (int i = 0; i < N; i++) {
        const float* lg = be.forward(&seq1[i], 1);
        be.commit(1);
        dec1[i].assign(lg, lg + V);
    }

    const auto snap1 = snap_prefill_cuts(be, seq0, {P});
    const auto snap3 = snap_prefill_cuts(be, seq0, {13, 21, P - 34});
    // Cuts with pos0 > 0 and nb in [BMAX + 1, hcap] = {9, 10, 11} (short-conv ring wrap boundary)
    const auto snap_ring = snap_prefill_cuts(be, seq0, {6, 9, 10, 11, P - 36});

    const bool cuts_eq = snaps_equal(snap1, snap3) && snaps_equal(snap1, snap_ring);
    int pf_top1 = 0;
    double pf_rel = 0.0;
    for (int i = P; i < N; i++) {
        const float* lg = be.forward(&seq0[i], 1);
        be.commit(1);
        pf_top1 += argmax(lg, VR) == argmax(dec0[i].data(), VR);
        pf_rel = std::max(pf_rel, rel_dev(lg, dec0[i].data(), VR));
    }
    printf("  prefill cuts byte-equal: %s; post-prefill %d/%d top-1, worst rel %.2e\n", cuts_eq ? "yes" : "no", pf_top1,
           N - P, pf_rel);
    EXPECT(cuts_eq);
    EXPECT(pf_top1 == N - P);
    EXPECT(pf_rel < 5e-3);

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
            if (std::memcmp(lg + (size_t)b * V, dec0[p0 + b].data(), V * 4) != 0) m_diffs++;
        for (int b = 0; b < n1; b++)
            if (std::memcmp(lg + (size_t)(n0 + b) * V, dec1[p1 + b].data(), V * 4) != 0) m_diffs++;
        be.use_slot(0), be.commit(n0);
        be.use_slot(1), be.commit(n1);
        p0 += n0, p1 += n1;
    }
    printf("  2-slot forward_multi: %d bit-diffs\n", m_diffs);
    EXPECT(m_diffs == 0);
}

}  // namespace

int main() {
    setenv("TONA_DETERMINISTIC", "1", 1);
    // The mini check runs int8 (or the F16 control with TONA_INKLING_KV=f16) and the oracle rounds the same way. Not
    // the 4-bit default: on the random mini weights 15 levels move the logits by a relative 1.4, so top-1 cannot tell a
    // right row from a wrong one; the 4-bit row is proven by test_ink_kv_row and by NLL on the real model
    const char* kvf = std::getenv("TONA_INKLING_KV");
    const bool f16 = kvf != nullptr && std::string(kvf) == "f16";
    if (!f16) setenv("TONA_INKLING_KV", "int8", 1);
    setenv(f16 ? "TONA_REF_F16KV" : "TONA_REF_KV8", "1", 1);
    setenv("TONA_SEQS", "2", 1);
    setenv("TONA_PREFILL_CHUNK", "256", 1);
    const std::string path = "tona_test_mini_inkling2.gguf";
    write_mini_inkling(path);
    {
        tona::metal::register_backend();
        const tona::Inkling2LoopModel model(path);
        tona::backend::CreateOptions co;
        co.max_ctx = 128;
        auto be = tona::backend::registry::create("metal", model, co);
        check_oracle_and_widths(model, *be);
        check_prefill_and_multislot(model, *be);
    }
    std::remove(path.c_str());
    if (g_fail != 0) {
        fprintf(stderr, "inkling2_metal: %d failure(s)\n", g_fail);
        return 1;
    }
    printf("inkling2_metal: ok\n");
    return 0;
}
