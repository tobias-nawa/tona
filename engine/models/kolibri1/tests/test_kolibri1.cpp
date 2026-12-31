// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The kolibri1 model module on a tiny hand-written F32 GGUF: hyperparameter and layer binding (window, indexed pool
// source, and KV-sharing layers; dense prefix + MoE), weight plan, CPU reference oracle with trace and reset, sparse
// key/pool selection, IQ1_M dequantization, and Gguf::get_bool_array error paths.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "gguf/gguf.h"
#include "gguf/quant_iq1.h"
#include "models/kolibri1/kolibri1.h"
#include "models/kolibri1/ref/ref_kolibri1.h"
#include "models/kolibri1/ref/ref_kolibri1_select.h"
#include "models/kolibri1/slot_state.h"
#include "models/model_registry.h"
#include "models/ref/ref.h"
#include "testing/test_support.h"

using tona::test::GgufWriter;
using tona::test::throws;

namespace {

using Dims = std::vector<uint64_t>;
using Spec = std::vector<std::pair<std::string, Dims>>;

// 3 layers: layer 0 dense+window, layer 1 MoE+indexed pool source (own K/V), layer 2 MoE+indexed (shares layer 1 K/V).
// 12 Q heads / 1 KV head of 16 satisfies both head_dim % 16 == 0 and the 12 routing heads of Kolibri's indexer.
constexpr uint64_t D = 16, VOCAB = 24, HEADS = 12, KV_HEADS = 1, HD = 16, WIN = 4, DENSE_FF = 16, E = 4, E_USED = 2,
                   EXP_FF = 8, SHEXP_FF = 8, LAYERS = 3, N_DENSE = 1;
constexpr bool IS_WIN[LAYERS] = {true, false, false};
constexpr bool IS_POOL[LAYERS] = {false, true, false};
constexpr int32_t KV_SRC[LAYERS] = {0, 1, 1};

void kv_arr_bool(GgufWriter& w, const std::string& k, const bool* v, size_t n) {
    w.str(k);
    w.put<uint32_t>(GgufWriter::ARR);
    w.put<uint32_t>(GgufWriter::BOOL);
    w.put<uint64_t>(n);
    for (size_t i = 0; i < n; i++) w.put<uint8_t>(v[i] ? 1 : 0);
}

void add_layer(Spec& s, uint32_t l, bool owns_kv) {
    const std::string p = "blk." + std::to_string(l) + ".";
    s.push_back({p + "attn_norm.weight", {D}});
    s.push_back({p + "post_attention_norm.weight", {D}});
    s.push_back({p + "ffn_norm.weight", {D}});
    s.push_back({p + "post_ffw_norm.weight", {D}});
    s.push_back({p + "attn_q.weight", {D, HEADS * HD}});
    s.push_back({p + "attn_q_norm.weight", {HD}});
    s.push_back({p + "attn_output.weight", {HEADS * HD, D}});
    if (owns_kv) {
        s.push_back({p + "attn_k.weight", {D, KV_HEADS * HD}});
        s.push_back({p + "attn_v.weight", {D, KV_HEADS * HD}});
        s.push_back({p + "attn_k_norm.weight", {HD}});
    }
    if (l < N_DENSE) {
        s.push_back({p + "ffn_gate.weight", {D, DENSE_FF}});
        s.push_back({p + "ffn_up.weight", {D, DENSE_FF}});
        s.push_back({p + "ffn_down.weight", {DENSE_FF, D}});
    } else {
        s.push_back({p + "ffn_gate_inp.weight", {D, E}});
        s.push_back({p + "exp_probs_b.bias", {E}});
        s.push_back({p + "ffn_gate_exps.weight", {D, EXP_FF, E}});
        s.push_back({p + "ffn_up_exps.weight", {D, EXP_FF, E}});
        s.push_back({p + "ffn_down_exps.weight", {EXP_FF, D, E}});
        s.push_back({p + "ffn_gate_shexp.weight", {D, SHEXP_FF}});
        s.push_back({p + "ffn_up_shexp.weight", {D, SHEXP_FF}});
        s.push_back({p + "ffn_down_shexp.weight", {SHEXP_FF, D}});
    }
}

Spec tiny_tensors(const std::array<int32_t, LAYERS>& kv_src = {KV_SRC[0], KV_SRC[1], KV_SRC[2]}) {
    Spec s{{"token_embd.weight", {D, VOCAB}}, {"output_norm.weight", {D}}, {"output.weight", {D, VOCAB}}};
    for (uint32_t l = 0; l < LAYERS; l++) add_layer(s, l, kv_src[l] == (int32_t)l);
    return s;
}

void write_tensors(GgufWriter& w, const Spec& tensors, bool random_weights) {
    uint64_t off = 0;
    for (const auto& [n, d] : tensors) {
        uint64_t el = 1;
        for (uint64_t x : d) el *= x;
        w.tensor(n, d, 0, off);
        off += (el * 4 + 31) / 32 * 32;
    }
    w.align();
    uint32_t lcg = 24681;
    for (const auto& [n, d] : tensors) {
        uint64_t el = 1;
        for (uint64_t x : d) el *= x;
        const size_t at = w.b.size();
        w.b.resize(at + (el * 4 + 31) / 32 * 32, 0);
        for (uint64_t i = 0; random_weights && i < el; i++) {
            lcg = lcg * 1664525u + 1013904223u;
            const float v = ((lcg >> 8) % 2001) / 2000.0f - 0.5f;
            std::memcpy(&w.b[at + i * 4], &v, 4);
        }
    }
}

struct ModelCfg {
    uint32_t q = HEADS;
    uint32_t kv = KV_HEADS;
    std::array<bool, LAYERS> is_win = {IS_WIN[0], IS_WIN[1], IS_WIN[2]};
    std::array<bool, LAYERS> is_pool = {IS_POOL[0], IS_POOL[1], IS_POOL[2]};
    std::array<int32_t, LAYERS> kv_src = {KV_SRC[0], KV_SRC[1], KV_SRC[2]};
};

std::string write_model(const tona::test::TempDir& dir, const std::string& file, const Spec& tensors,
                        bool random_weights = false, const ModelCfg& cfg = {}) {
    GgufWriter w;
    const std::string a = "kolibri1.";
    w.header(tensors.size(), 28);
    w.kv_str("general.architecture", "kolibri1");
    w.kv_u32(a + "block_count", LAYERS);
    w.kv_u32(a + "context_length", 1024);
    w.kv_u32(a + "embedding_length", D);
    w.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32(a + "attention.head_count", cfg.q);
    w.kv_u32(a + "attention.head_count_kv", cfg.kv);
    w.kv_u32(a + "attention.key_length", HD);
    w.kv_u32(a + "attention.value_length", HD);
    w.kv_f32(a + "rope.freq_base", 10000.0f);
    w.kv_u32(a + "rope.dimension_count", HD);
    w.kv_u32(a + "attention.sliding_window", WIN);
    w.kv_u32(a + "leading_dense_block_count", N_DENSE);
    w.kv_u32(a + "feed_forward_length", DENSE_FF);
    w.kv_u32(a + "expert_count", E);
    w.kv_u32(a + "expert_used_count", E_USED);
    w.kv_u32(a + "expert_feed_forward_length", EXP_FF);
    w.kv_u32(a + "expert_shared_feed_forward_length", SHEXP_FF);
    w.kv_u32(a + "expert_gating_func", 2);
    w.kv_bool(a + "expert_weights_norm", false);
    w.kv_u32(a + "expert_shared_count", 1);
    w.kv_u32(a + "vocab_size", VOCAB);
    w.kv_u32(a + "attention.indexer.top_k", 4);
    w.kv_u32(a + "attention.indexer.candidate_block_size", 4);
    w.kv_u32(a + "attention.indexer.candidate_top_k_blocks", 2);
    kv_arr_bool(w, a + "attention.sliding_window_pattern", cfg.is_win.data(), LAYERS);
    kv_arr_bool(w, a + "attention.indexer.types", cfg.is_pool.data(), LAYERS);
    w.kv_arr_i32(a + "attention.kv_source_map", {cfg.kv_src.begin(), cfg.kv_src.end()});
    write_tensors(w, tensors, random_weights);
    const std::string path = (dir.path() / file).string();
    w.save(path);
    return path;
}

void test_model_and_plan(const tona::test::TempDir& dir) {
    const std::string path = write_model(dir, "ok.gguf", tiny_tensors());
    const auto base = tona::load_model(path);
    EXPECT(base->arch() == tona::ArchId::Kolibri1);
    const auto& m = dynamic_cast<const tona::Kolibri1Model&>(*base);
    EXPECT(m.n_blocks() == LAYERS && m.moe_block(0) == 1);
    EXPECT(m.moe_ordinal(0) == -1 && m.moe_ordinal(1) == 0 && m.moe_ordinal(2) == 1);
    EXPECT(m.has_kv(0) && m.has_kv(1) && !m.has_kv(2));
    EXPECT(m.chat_family() == tona::ChatFamily::Kolibri && m.mtp_source() == tona::MtpSource::None);
    EXPECT(m.embedding_table() == m.tok_embd() && m.lm_head() == m.output());
    EXPECT(m.moe_weights(0).router != nullptr);
    const auto shape = m.moe_shape();
    EXPECT(shape.n_layer == LAYERS - N_DENSE && shape.n_expert == E && shape.n_expert_used == E_USED);
    const auto plan = m.plan();
    EXPECT(plan.embedding > 0 && plan.dense > 0 && plan.experts > 0 && plan.experts_per_token > 0);
    tona::Hasher h;
    m.fingerprint(h);
    EXPECT(m.describe().contains("kolibri1:"));
}

void test_oracle_and_gguf_errors(const tona::test::TempDir& dir) {
    const std::string path = write_model(dir, "rand.gguf", tiny_tensors(), true);
    const auto base = tona::load_model(path);
    const auto oracle = tona::ref::make_oracle(*base);
    EXPECT(oracle->pos() == 0);
    std::vector<float> last;
    for (int32_t t = 0; t < 6; t++) {
        tona::ref::Trace trace;
        last = oracle->step(t, &trace);
        EXPECT(last.size() == VOCAB && trace.residual.size() == LAYERS && trace.experts.size() == LAYERS - N_DENSE);
        for (float v : last) EXPECT(std::isfinite(v));
    }
    EXPECT(oracle->pos() == 6);
    EXPECT(throws([&] { oracle->step(-1); }));
    EXPECT(throws([&] { oracle->step((int32_t)VOCAB); }));
    (*oracle).reset();
    EXPECT(oracle->pos() == 0);
    for (int32_t t = 0; t < 5; t++) oracle->step(t);
    EXPECT(oracle->step(5) == last);
    const auto& g = base->gguf();
    EXPECT(throws([&] { g.get_bool_array("kolibri1.block_count"); }));
    EXPECT(throws([&] { g.get_bool_array("kolibri1.attention.kv_source_map"); }));
}

void test_indexer_select() {
    tona::Kolibri1Hparams h;
    h.head_dim = HD;
    h.index_topk = 4;
    h.pool_block = 4;
    h.pool_blocks = 2;
    std::vector<float> q(12 * HD, 0.25f);
    std::vector<float> k_short(6 * HD, 0.5f);
    const auto p_short = tona::ref::select_pool(h, q.data(), k_short, 6);
    EXPECT(p_short.size() == 6 && p_short[0] == 1);

    std::vector<float> k_part(14 * HD, 0.0f);
    for (size_t i = 0; i < k_part.size(); i++) k_part[i] = (float)((i % 7) - 3) * 0.2f;
    const auto p_part = tona::ref::select_pool(h, q.data(), k_part, 14);
    EXPECT(p_part.size() == 14);

    std::vector<float> k_exact(16 * HD, 0.1f);
    const auto p_exact = tona::ref::select_pool(h, q.data(), k_exact, 16);
    EXPECT(p_exact.size() == 16);

    const int64_t n_long = 150;
    std::vector<float> k_long(n_long * HD, 0.0f);
    for (int64_t j = 0; j < n_long; j++) k_long[j * HD] = (float)(j % 11) * 0.1f;
    std::vector<uint8_t> pool(n_long, 1);
    pool[10] = 0;
    const auto sel = tona::ref::select_keys(h, q.data(), k_long, n_long, pool);
    EXPECT(sel.size() == (size_t)n_long && sel[0] == 1 && sel[n_long - 1] == 1 && sel[10] == 0);
}

void test_iq1_m_dequant() {
    uint8_t blk[56]{};
    // scales[0..3] sit at bytes 48..55; encode f16 1.0 (0x3c00) across the four high nibbles + small sub-scales
    const uint16_t sc[4] = {0x0001, 0x0002, 0xc003, 0x3004};
    std::memcpy(blk + 48, sc, sizeof(sc));
    for (int i = 0; i < 32; i++) blk[i] = (uint8_t)(i * 7);
    for (int i = 0; i < 16; i++) blk[32 + i] = (uint8_t)(i % 2 ? 0x88 : 0x00);
    float out[256]{};
    EXPECT(tona::dequantize_iq1_xs(tona::kTypeIq1M, blk, out, 256));
    bool any_nonzero = false;
    for (float v : out) {
        EXPECT(std::isfinite(v));
        any_nonzero = any_nonzero || v != 0.0f;
    }
    EXPECT(any_nonzero);
}

void test_invalid_routing_heads(const tona::test::TempDir& dir) {
    for (const auto& [q, kv] : std::array<std::pair<uint32_t, uint32_t>, 2>{{{4, 2}, {11, 1}}}) {
        ModelCfg cfg;
        cfg.q = q;
        cfg.kv = kv;
        const std::string file = "bad_heads_" + std::to_string(cfg.q) + ".gguf";
        const std::string path = write_model(dir, file, {}, false, cfg);
        bool caught = false;
        try {
            (void)tona::load_model(path);
        } catch (const std::exception& e) {
            caught = std::string(e.what()).contains("12 Q heads");
        }
        EXPECT(caught);
    }
}

void test_transitive_kv_source(const tona::test::TempDir& dir) {
    ModelCfg cfg;
    cfg.is_win = {false, false, false};
    cfg.is_pool = {true, false, false};
    cfg.kv_src = {0, 0, 1};
    const std::string path = write_model(dir, "bad_kv_src_transitive.gguf", tiny_tensors(cfg.kv_src), false, cfg);
    bool caught = false;
    try {
        (void)tona::load_model(path);
    } catch (const std::exception& e) {
        caught = std::string(e.what()).contains("does not own K/V");
    }
    EXPECT(caught);
}

void test_select_pool_overflow() {
    tona::Kolibri1Hparams h;
    h.head_dim = HD;
    h.index_topk = 4;
    h.pool_block = 0x80000001u;
    h.pool_blocks = 0xFFFFFFFFu;
    std::vector<float> q(12 * HD, 0.25f);
    std::vector<float> k0(HD, 0.5f);
    const auto pool = tona::ref::select_pool(h, q.data(), k0, 1);
    EXPECT(pool.size() == 1 && pool[0] == 1);
    const auto empty = tona::ref::select_pool(h, q.data(), k0, 0);
    EXPECT(empty.empty());
}

void test_hip_slot_state_bytes() {
    tona::Kolibri1Hparams h;
    h.n_layer = 50, h.n_head_kv = 4, h.head_dim = 128, h.window = 513, h.pool_block = 16;
    h.is_window.assign(50, 1);
    h.kv_source.resize(50);
    for (uint32_t l = 0; l < 50; l++) h.kv_source[l] = l;
    // 10 sparse layers; only 4, 19, 24, 29 own K/V
    for (uint32_t l : {4u, 9u, 14u, 19u, 24u, 29u, 34u, 39u, 44u, 49u}) h.is_window[l] = 0;
    h.kv_source[9] = 4, h.kv_source[14] = 4, h.kv_source[49] = 4;
    h.kv_source[34] = 29, h.kv_source[39] = 29, h.kv_source[44] = 29;
    EXPECT(tona::kolibri1::nvfp4_head_bytes(h.head_dim) == 72);
    EXPECT(tona::kolibri1::hip_slot_state_bytes(h, 65536, 8) == 43910272ull);
    EXPECT(tona::kolibri1::hip_slot_state_bytes(h, 131072, 8) == 45089920ull);
    EXPECT(tona::kolibri1::hip_slot_state_bytes(h, 262144, 8) == 47449216ull);
    h.pool_block = 0;
    EXPECT(tona::kolibri1::hip_max_blocks(h, 65536) == 0);
}

}  // namespace

int main() {
    try {
        tona::test::TempDir dir("kolibri1");
        test_model_and_plan(dir);
        test_invalid_routing_heads(dir);
        test_transitive_kv_source(dir);
        test_oracle_and_gguf_errors(dir);
        test_indexer_select();
        test_select_pool_overflow();
        test_hip_slot_state_bytes();
        test_iq1_m_dequant();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT: %s\n", e.what());
        return 1;
    }
    return tona::test::finish("kolibri1");
}
