// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end Metal GPU verification for Inkling-2-Mini + DSpark speculative drafter:
// Synthesizes a mini 8-layer looped Inkling2 model (16 visits) and a matching 3-layer Q8_0 + BF16 Markov RNN DSpark
// drafter, then verifies Plain == DSpark 100 % bit-exact under TONA_DETERMINISTIC=1 across prefill, draft, verify,
// partial-commit rollback, and pass_costs().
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
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "models/inkling/inkling2_loop.h"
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

std::vector<uint8_t> make_bf16(size_t n, std::mt19937& rng, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<uint8_t> out(n * 2);
    for (size_t i = 0; i < n; i++) {
        const float v = nd(rng);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        const uint16_t b = (uint16_t)(u >> 16);
        std::memcpy(out.data() + i * 2, &b, 2);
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

void save_gguf(const std::string& path, const BufOut& kv, uint64_t n_kv, const std::vector<TensorSpec>& ts) {
    BufOut out;
    out.d.insert(out.d.end(), {'G', 'G', 'U', 'F'});
    out.put<uint32_t>(3);
    out.put<uint64_t>(ts.size());
    out.put<uint64_t>(n_kv);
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

constexpr uint64_t D = 64, VOCAB = 64, REAL = 58, NH = 6, NKV = 2, HD = 64, WIN = 16, REL = 16, CONV = 4;
constexpr uint64_t E = 8, FF = 64, RANK = 32, LAYERS = 8;

void add_target_layer(std::vector<TensorSpec>& ts, uint32_t l, bool local, bool core, std::mt19937& rng) {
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

void write_mini_target(const std::string& path) {
    std::mt19937 rng(42);
    std::vector<TensorSpec> ts;
    ts.push_back({"token_embd.weight", {D, VOCAB}, 8, make_q8_0(D * VOCAB, rng, 0.25f)});
    ts.push_back({"token_embd_norm.weight", {D}, 0, make_f32(D, rng, 1.0f, 0.1f)});
    ts.push_back({"output_norm.weight", {D}, 0, make_f32(D, rng, 1.0f, 0.1f)});
    ts.push_back({"output_res_query.weight", {D}, 0, make_f32(D, rng, 0.0f, 0.1f)});
    ts.push_back({"output.weight", {D, VOCAB}, 8, make_q8_0(D * VOCAB, rng, 0.15f)});
    const std::vector<int32_t> pat = {1, 0, 1, 0, 1, 0, 1, 0};
    for (uint32_t l = 0; l < LAYERS; l++) add_target_layer(ts, l, pat[l] != 0, l >= 2 && l < 6, rng);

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
    save_gguf(path, kv, 37, ts);
}

void write_mini_dspark(const std::string& path) {
    std::mt19937 rng(99);
    std::vector<TensorSpec> ts;
    const uint64_t qd = NH * HD, kvd = NKV * HD, dr = 32;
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
    auto add_bf = [&](const std::string& n, std::vector<uint64_t> dm, float s) {
        size_t tot = 1;
        for (uint64_t v : dm) tot *= v;
        ts.push_back({n, std::move(dm), 30, make_bf16(tot, rng, s)});
    };
    add_f("token_embd_norm.weight", {D}, 1.0f, 0.1f);
    add_f("output_norm.weight", {D}, 1.0f, 0.1f);
    add_f("mask_embd.weight", {D, 7}, 0.0f, 0.2f);
    add_f("markov_ctx_mix.weight", {4}, 0.25f, 0.05f);
    add_f("markov_ctx_norm.weight", {D}, 1.0f, 0.1f);
    add_bf("markov_w1.weight", {dr, VOCAB}, 0.1f);
    add_bf("markov_w2.weight", {dr, VOCAB}, 0.1f);
    add_f("markov_w2.bias", {VOCAB}, 0.0f, 0.1f);
    add_bf("joint_proj.weight", {2 * D + 2 * dr, 3 * dr}, 0.08f);
    add_f("joint_proj.bias", {3 * dr}, 0.0f, 0.1f);
    for (int l = 0; l < 3; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f(p + "attn_norm.weight", {D}, 1.0f, 0.1f);
        add_f(p + "attn_q_norm.weight", {HD}, 1.0f, 0.1f);
        add_f(p + "attn_k_norm.weight", {HD}, 1.0f, 0.1f);
        add_f(p + "attn_k_ctx_norm.weight", {HD}, 1.0f, 0.1f);
        add_f(p + "ffn_norm.weight", {D}, 1.0f, 0.1f);
        add_f(p + "ctx_mix.weight", {4}, 0.25f, 0.05f);
        add_f(p + "ctx_norm.weight", {D}, 1.0f, 0.1f);
        add_q(p + "attn_q.weight", {D, qd}, 0.08f);
        add_q(p + "attn_k.weight", {D, kvd}, 0.08f);
        add_q(p + "attn_v.weight", {D, kvd}, 0.08f);
        add_q(p + "attn_output.weight", {qd, D}, 0.05f);
        add_q(p + "attn_k_ctx.weight", {D, kvd}, 0.08f);
        add_q(p + "attn_v_ctx.weight", {D, kvd}, 0.08f);
        add_q(p + "ffn_gate.weight", {D, FF}, 0.08f);
        add_q(p + "ffn_up.weight", {D, FF}, 0.08f);
        add_q(p + "ffn_down.weight", {FF, D}, 0.08f);
    }
    BufOut kv;
    kv.kv_str("general.architecture", "dflash");
    kv.kv_u32("dflash.block_count", 3);
    kv.kv_u32("dflash.embedding_length", D);
    kv.kv_u32("dflash.feed_forward_length", FF);
    kv.kv_u32("dflash.attention.head_count", NH);
    kv.kv_u32("dflash.attention.head_count_kv", NKV);
    kv.kv_u32("dflash.attention.key_length", HD);
    kv.kv_u32("dflash.attention.sliding_window", WIN);
    kv.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.kv_f32("dflash.rope.freq_base", 1000000.0f);
    kv.kv_f32("dflash.final_logit_softcapping", 30.0f);
    kv.kv_i32_arr("dflash.target_layers", {2, 6, 12, 16});
    save_gguf(path, kv, 12, ts);
}

int argmax(const float* v, size_t n) { return (int)(std::max_element(v, v + n) - v); }

void dequant_emb(const tona::Inkling2LoopModel& m, int32_t tok, float* out) {
    const tona::TensorInfo* t = m.tok_embd();
    const size_t rb = tona::type_row_bytes(t->type, (int64_t)t->dims[0]);
    tona::dequantize_row(t->type, t->data + (size_t)tok * rb, out, (int64_t)t->dims[0]);
}

// The plain model's greedy tokens and logits after the prompt: the reference DSpark must give bit for bit
struct PlainRun {
    std::vector<int32_t> toks;
    std::vector<std::vector<float>> lgs;
};
PlainRun run_plain(tona::backend::Backend& plain, const std::vector<int32_t>& prompt, size_t VR, int GEN) {
    PlainRun r;
    plain.prefill(prompt.data(), (int)prompt.size(), nullptr);
    int32_t cur = prompt.back();
    for (int s = 0; s < GEN; s++) {
        if (s > 0) cur = r.toks.back();
        const float* lg = plain.forward(&cur, 1);
        plain.commit(1);
        r.lgs.emplace_back(lg, lg + VR);
        r.toks.push_back(argmax(lg, VR));
    }
    return r;
}

// One draft of four tokens after `next_tok`, each a valid token with a probability in (0, 1]
std::vector<int32_t> drafted(const tona::Inkling2LoopModel& model, tona::backend::Backend& spec, int32_t next_tok,
                             int last_m, std::vector<float>& emb) {
    const size_t VR = model.hp().vocab_real;
    spec.set_draft_anchor(next_tok);
    dequant_emb(model, next_tok, emb.data());
    spec.draft(last_m, emb.data(), 5);
    std::vector<int32_t> dtoks;
    std::vector<float> dprobs;
    EXPECT(spec.draft_lilicorr_result(dtoks, dprobs));
    EXPECT(dtoks.size() == 4 && dprobs.size() == 4);
    for (size_t i = 0; i < dtoks.size(); i++)
        EXPECT(dtoks[i] >= 0 && dtoks[i] < (int32_t)VR && dprobs[i] > 0.0f && dprobs[i] <= 1.0f);
    return dtoks;
}

void run_plain_vs_dspark(const tona::Inkling2LoopModel& model, tona::backend::Backend& plain,
                         tona::backend::Backend& spec) {
    const size_t VR = model.hp().vocab_real;
    const int P = 20, GEN = 40;
    std::vector<int32_t> prompt(P);
    for (int i = 0; i < P; i++) prompt[i] = (i * 7 + 1) % (int)VR;

    const PlainRun pr = run_plain(plain, prompt, VR, GEN);
    const std::vector<int32_t>& plain_toks = pr.toks;
    const std::vector<std::vector<float>>& plain_lgs = pr.lgs;

    spec.prefill(prompt.data(), P, nullptr);
    std::vector<int32_t> spec_toks;
    int bit_diffs = 0, draft_calls = 0;
    std::vector<float> emb(D);
    int32_t anchor = prompt.back();
    const float* slg = spec.forward(&anchor, 1);
    spec.commit(1);
    if (std::memcmp(slg, plain_lgs[0].data(), VR * 4) != 0) bit_diffs++;
    int32_t next_tok = argmax(slg, VR);
    spec_toks.push_back(next_tok);
    int last_m = 1;
    while ((int)spec_toks.size() < GEN) {
        const std::vector<int32_t> dtoks = drafted(model, spec, next_tok, last_m, emb);
        draft_calls++;
        std::vector<int32_t> vbuf = {next_tok};
        vbuf.insert(vbuf.end(), dtoks.begin(), dtoks.end());
        const int nb = std::min<int>((int)vbuf.size(), GEN - (int)spec_toks.size());
        const float* vlg = spec.forward(vbuf.data(), nb);
        int acc = 0;
        for (int b = 0; b < nb; b++) {
            const size_t idx = spec_toks.size();
            if (std::memcmp(vlg + (size_t)b * VR, plain_lgs[idx].data(), VR * 4) != 0) bit_diffs++;
            const int32_t t = argmax(vlg + (size_t)b * VR, VR);
            spec_toks.push_back(t);
            acc++;
            next_tok = t;
            if (b + 1 < nb && t != vbuf[b + 1]) break;
        }
        spec.commit(acc);
        last_m = acc;
    }
    const bool exact = (spec_toks == plain_toks);
    printf("  dspark: %d draft calls, Plain == DSpark tokens: %s (%zu/%d), bit-diffs: %d\n", draft_calls,
           exact ? "yes" : "no", spec_toks.size(), GEN, bit_diffs);
    EXPECT(exact);
    EXPECT(bit_diffs == 0);
}

}  // namespace

static int test_main() {
    setenv("TONA_DETERMINISTIC", "1", 1);
    setenv("TONA_SEQS", "1", 1);
    setenv("TONA_PREFILL_CHUNK", "256", 1);
    const std::string t_path = "tona_test_dspark_target.gguf";
    const std::string d_path = "tona_test_dspark_drafter.gguf";
    write_mini_target(t_path);
    write_mini_dspark(d_path);
    {
        tona::metal::register_backend();
        const tona::Inkling2LoopModel model(t_path);
        const tona::Gguf drf(d_path);
        tona::backend::CreateOptions co_plain;
        co_plain.max_ctx = 128;
        tona::backend::CreateOptions co_spec = co_plain;
        co_spec.drafter = &drf;
        auto plain = tona::backend::registry::create("metal", model, co_plain);
        auto spec = tona::backend::registry::create("metal", model, co_spec);
        EXPECT(plain->pass_costs() == nullptr);
        EXPECT(spec->pass_costs() != nullptr && !spec->pass_costs()->dflash_gate);
        run_plain_vs_dspark(model, *plain, *spec);
    }
    std::remove(t_path.c_str());
    std::remove(d_path.c_str());
    if (g_fail != 0) {
        fprintf(stderr, "dspark_metal: %d failure(s)\n", g_fail);
        return 1;
    }
    printf("dspark_metal: ok\n");
    return 0;
}

int main() {
    return tona::test::guard("dspark_metal", [] { return test_main(); });
}
