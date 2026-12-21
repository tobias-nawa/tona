// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/cohere_v2/decoder_cpu.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "cpu/ops/attn.h"
#include "cpu/ops/gemm_blocked.h"
#include "cpu/ops/gemm_q8.h"
#include "cpu/ops/norm_act.h"
#include "gguf/quant.h"

namespace tona::models::audio::cohere_v2 {

namespace {

constexpr std::string_view kSpSpace = "\xE2\x96\x81";

void linear_tensor(const float* x, int rows, const TensorInfo& w, float* out, int n_threads,
                   cpu::ops::Q8Matrix* q_scratch = nullptr) {
    if (w.dims.size() < 2) throw std::runtime_error("cohere_v2 decoder: weight tensor must be at least 2D");
    if (w.type == 8) {
        cpu::ops::linear_q8_0(cpu::ops::LinearQ8Args{x, rows, &w, nullptr, out, n_threads, q_scratch});
    } else if (w.type == 0) {
        const int64_t k = static_cast<int64_t>(w.dims[0]);
        const int64_t n = static_cast<int64_t>(w.dims[1]);
        cpu::ops::gemm_f32_blocked(cpu::ops::GemmF32Args{x, reinterpret_cast<const float*>(w.data), nullptr, out, rows,
                                                         k, n, n_threads, false});
    } else if (w.type == 1) {
        const int64_t k = static_cast<int64_t>(w.dims[0]);
        const int64_t n = static_cast<int64_t>(w.dims[1]);
        cpu::ops::gemm_f16_blocked(cpu::ops::GemmF16Args{x, reinterpret_cast<const uint16_t*>(w.data), nullptr, out,
                                                         rows, k, n, n_threads, false});
    } else {
        throw std::runtime_error("cohere_v2 decoder: unsupported weight tensor type");
    }
}

void linear_prequant(const cpu::ops::Q8Matrix& q_act, const float* x_f32, int rows, const TensorInfo& w, float* out,
                     int n_threads) {
    if (w.type == 8) {
        cpu::ops::gemm_q8_0(cpu::ops::GemmQ8Args{&q_act, &w, nullptr, out, n_threads, false});
    } else {
        linear_tensor(x_f32, rows, w, out, n_threads);
    }
}

void lookup_embedding(const TensorInfo& embed, int32_t token_id, int d_model, float* dst) {
    if (embed.dims.size() < 2 || static_cast<int>(embed.dims[0]) != d_model) {
        throw std::runtime_error("cohere_v2 decoder: invalid dec.embed.token.weight shape");
    }
    if (token_id < 0 || static_cast<uint64_t>(token_id) >= embed.dims[1]) {
        std::fill_n(dst, d_model, 0.0f);
        return;
    }
    if (embed.type == 8) {
        const int n_blocks = d_model / cpu::ops::kQ8Block;
        const auto* row =
            reinterpret_cast<const cpu::ops::BlockQ8_0*>(embed.data) + static_cast<size_t>(token_id) * n_blocks;
        for (int b = 0; b < n_blocks; ++b) {
            const float scale = fp16_to_fp32(row[b].d);
            float* out = dst + static_cast<size_t>(b) * cpu::ops::kQ8Block;
            for (int j = 0; j < cpu::ops::kQ8Block; ++j) {
                out[j] = scale * static_cast<float>(row[b].qs[j]);
            }
        }
    } else if (embed.type == 0) {
        const float* row = reinterpret_cast<const float*>(embed.data) + static_cast<size_t>(token_id) * d_model;
        std::copy_n(row, d_model, dst);
    } else if (embed.type == 1) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(embed.data) + static_cast<size_t>(token_id) * d_model;
        for (int i = 0; i < d_model; ++i) dst[i] = fp16_to_fp32(row[i]);
    } else {
        throw std::runtime_error("cohere_v2 decoder: unsupported dec.embed.token.weight type");
    }
}

struct DecKvCache {
    std::vector<std::vector<float>> self_k;   // [n_layers][max_len * kv_dim]
    std::vector<std::vector<float>> self_v;   // [n_layers][max_len * kv_dim]
    std::vector<std::vector<float>> cross_k;  // [n_layers][t_enc * d_model]
    std::vector<std::vector<float>> cross_v;  // [n_layers][t_enc * d_model]
};

struct DecScratch {
    int n_threads = 1;
    std::vector<float> x;
    std::vector<float> norm;
    std::vector<float> q;
    std::vector<float> k_tmp;
    std::vector<float> v_tmp;
    std::vector<float> attn_out;
    std::vector<float> delta;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> logits;
    cpu::ops::Q8Matrix q_act;
    std::vector<cpu::ops::SdpaScratch> sdpa_scratch;
};

DecKvCache init_kv_cache(const CohereHparams& hp, const CohereWeights& w, const float* enc_proj, int t_enc,
                         int n_threads) {
    const int n_layers = static_cast<int>(w.dec_blocks.size());
    const int kv_dim = hp.dec_n_kv_heads * hp.dec_head_dim;
    const int cross_dim = hp.dec_cross_n_heads * hp.dec_head_dim;

    DecKvCache cache;
    cache.self_k.resize(static_cast<size_t>(n_layers));
    cache.self_v.resize(static_cast<size_t>(n_layers));
    cache.cross_k.resize(static_cast<size_t>(n_layers));
    cache.cross_v.resize(static_cast<size_t>(n_layers));

    cpu::ops::Q8Matrix enc_q8;
    const bool needs_enc_q8 = std::any_of(w.dec_blocks.begin(), w.dec_blocks.end(), [](const auto& blk) {
        return (blk.cross_k && blk.cross_k->type == 8) || (blk.cross_v && blk.cross_v->type == 8);
    });
    if (needs_enc_q8) {
        cpu::ops::quantize_f32_to_q8(enc_proj, t_enc, hp.dec_d_model, enc_q8, n_threads);
    }

    for (int l = 0; l < n_layers; ++l) {
        const auto& blk = w.dec_blocks[static_cast<size_t>(l)];
        cache.self_k[static_cast<size_t>(l)].resize(static_cast<size_t>(hp.max_length) * kv_dim, 0.0f);
        cache.self_v[static_cast<size_t>(l)].resize(static_cast<size_t>(hp.max_length) * kv_dim, 0.0f);
        cache.cross_k[static_cast<size_t>(l)].resize(static_cast<size_t>(t_enc) * cross_dim);
        cache.cross_v[static_cast<size_t>(l)].resize(static_cast<size_t>(t_enc) * cross_dim);
        linear_prequant(enc_q8, enc_proj, t_enc, *blk.cross_k, cache.cross_k[static_cast<size_t>(l)].data(), n_threads);
        linear_prequant(enc_q8, enc_proj, t_enc, *blk.cross_v, cache.cross_v[static_cast<size_t>(l)].data(), n_threads);
        cpu::ops::rms_norm(cache.cross_k[static_cast<size_t>(l)].data(), blk.cross_k_norm,
                           cache.cross_k[static_cast<size_t>(l)].data(), t_enc * hp.dec_cross_n_heads, hp.dec_head_dim,
                           hp.dec_rms_eps);
    }
    return cache;
}

struct DecCtx {
    const CohereHparams* hp = nullptr;
    const CohereWeights* w = nullptr;
    DecKvCache* cache = nullptr;
    int t_enc = 0;
};

void run_decoder_block(const DecCtx& ctx, int layer, int n_tok, int pos, DecScratch& sc) {
    const CohereHparams& hp = *ctx.hp;
    const CohereDecBlockWeights& blk = ctx.w->dec_blocks[static_cast<size_t>(layer)];
    DecKvCache& cache = *ctx.cache;
    const int d = hp.dec_d_model;
    const int kv_dim = hp.dec_n_kv_heads * hp.dec_head_dim;
    const size_t total = static_cast<size_t>(n_tok) * d;

    // 1. Causal GQA self-attention with QK-Norm and NeoX RoPE.
    cpu::ops::rms_norm(sc.x.data(), blk.norm_self_w, sc.norm.data(), n_tok, d, hp.dec_rms_eps);
    if (blk.self_q->type == 8 || blk.self_k->type == 8 || blk.self_v->type == 8) {
        cpu::ops::quantize_f32_to_q8(sc.norm.data(), n_tok, d, sc.q_act, sc.n_threads);
    }
    linear_prequant(sc.q_act, sc.norm.data(), n_tok, *blk.self_q, sc.q.data(), sc.n_threads);
    linear_prequant(sc.q_act, sc.norm.data(), n_tok, *blk.self_k, sc.k_tmp.data(), sc.n_threads);
    linear_prequant(sc.q_act, sc.norm.data(), n_tok, *blk.self_v, sc.v_tmp.data(), sc.n_threads);

    cpu::ops::rms_norm(sc.q.data(), blk.self_q_norm, sc.q.data(), n_tok * hp.dec_n_heads, hp.dec_head_dim,
                       hp.dec_rms_eps);
    cpu::ops::rms_norm(sc.k_tmp.data(), blk.self_k_norm, sc.k_tmp.data(), n_tok * hp.dec_n_kv_heads, hp.dec_head_dim,
                       hp.dec_rms_eps);
    cpu::ops::rope_neox_inplace(
        cpu::ops::RopeNeoxArgs{sc.q.data(), n_tok, hp.dec_n_heads, hp.dec_head_dim, pos, hp.dec_rope_theta});
    cpu::ops::rope_neox_inplace(
        cpu::ops::RopeNeoxArgs{sc.k_tmp.data(), n_tok, hp.dec_n_kv_heads, hp.dec_head_dim, pos, hp.dec_rope_theta});

    float* sk = cache.self_k[static_cast<size_t>(layer)].data();
    float* sv = cache.self_v[static_cast<size_t>(layer)].data();
    std::copy_n(sc.k_tmp.data(), static_cast<size_t>(n_tok) * kv_dim, sk + static_cast<size_t>(pos) * kv_dim);
    std::copy_n(sc.v_tmp.data(), static_cast<size_t>(n_tok) * kv_dim, sv + static_cast<size_t>(pos) * kv_dim);

    cpu::ops::sdpa_causal_gqa(cpu::ops::SdpaArgs{sc.q.data(), sk, sv, sc.attn_out.data(), n_tok, pos + n_tok,
                                                 hp.dec_n_heads, hp.dec_n_kv_heads, hp.dec_head_dim, pos, sc.n_threads,
                                                 &sc.sdpa_scratch});
    linear_tensor(sc.attn_out.data(), n_tok, *blk.self_out, sc.delta.data(), sc.n_threads, &sc.q_act);
    for (size_t i = 0; i < total; ++i) sc.x[i] += sc.delta[i];

    // 2. Cross-attention against cached encoder K/V with QK-Norm.
    cpu::ops::rms_norm(sc.x.data(), blk.norm_cross_w, sc.norm.data(), n_tok, d, hp.dec_rms_eps);
    linear_tensor(sc.norm.data(), n_tok, *blk.cross_q, sc.q.data(), sc.n_threads, &sc.q_act);
    cpu::ops::rms_norm(sc.q.data(), blk.cross_q_norm, sc.q.data(), n_tok * hp.dec_cross_n_heads, hp.dec_head_dim,
                       hp.dec_rms_eps);
    cpu::ops::sdpa_cross(cpu::ops::SdpaArgs{sc.q.data(), cache.cross_k[static_cast<size_t>(layer)].data(),
                                            cache.cross_v[static_cast<size_t>(layer)].data(), sc.attn_out.data(), n_tok,
                                            ctx.t_enc, hp.dec_cross_n_heads, hp.dec_cross_n_heads, hp.dec_head_dim, 0,
                                            sc.n_threads, &sc.sdpa_scratch});
    linear_tensor(sc.attn_out.data(), n_tok, *blk.cross_out, sc.delta.data(), sc.n_threads, &sc.q_act);
    for (size_t i = 0; i < total; ++i) sc.x[i] += sc.delta[i];

    // 3. SwiGLU FFN (bias-free).
    cpu::ops::rms_norm(sc.x.data(), blk.norm_ff_w, sc.norm.data(), n_tok, d, hp.dec_rms_eps);
    if (blk.ff_gate->type == 8 || blk.ff_up->type == 8) {
        cpu::ops::quantize_f32_to_q8(sc.norm.data(), n_tok, d, sc.q_act, sc.n_threads);
    }
    linear_prequant(sc.q_act, sc.norm.data(), n_tok, *blk.ff_gate, sc.gate.data(), sc.n_threads);
    linear_prequant(sc.q_act, sc.norm.data(), n_tok, *blk.ff_up, sc.up.data(), sc.n_threads);
    cpu::ops::swiglu(sc.gate.data(), sc.up.data(), sc.gate.data(), static_cast<size_t>(n_tok) * hp.dec_d_ff);
    linear_tensor(sc.gate.data(), n_tok, *blk.ff_down, sc.delta.data(), sc.n_threads, &sc.q_act);
    for (size_t i = 0; i < total; ++i) sc.x[i] += sc.delta[i];
}

int32_t forward_step_argmax(const DecCtx& ctx, const std::vector<int32_t>& toks, int pos, DecScratch& sc) {
    const CohereHparams& hp = *ctx.hp;
    const CohereWeights& w = *ctx.w;
    const int n_tok = static_cast<int>(toks.size());
    const int d = hp.dec_d_model;
    for (int i = 0; i < n_tok; ++i) {
        lookup_embedding(*w.dec_embed_w, toks[static_cast<size_t>(i)], d, sc.x.data() + static_cast<size_t>(i) * d);
    }
    for (int l = 0; l < static_cast<int>(w.dec_blocks.size()); ++l) {
        run_decoder_block(ctx, l, n_tok, pos, sc);
    }
    const float* last_h = sc.x.data() + static_cast<size_t>(n_tok - 1) * d;
    cpu::ops::rms_norm(last_h, w.dec_final_norm_w, sc.norm.data(), 1, d, hp.dec_rms_eps);
    linear_tensor(sc.norm.data(), 1, *w.dec_embed_w, sc.logits.data(), sc.n_threads);

    int32_t best_id = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < hp.vocab_size; ++i) {
        if (sc.logits[static_cast<size_t>(i)] > best_v) {
            best_v = sc.logits[static_cast<size_t>(i)];
            best_id = i;
        }
    }
    return best_id;
}

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

bool decode_byte_piece(std::string_view piece, char& out) {
    if (piece.size() != 6 || !piece.starts_with("<0x") || piece[5] != '>') return false;
    const int hi = hex_nibble(piece[3]);
    const int lo = hex_nibble(piece[4]);
    if (hi < 0 || lo < 0) return false;
    out = static_cast<char>((hi << 4) | lo);
    return true;
}

bool is_special_piece(std::string_view piece) {
    if (piece.empty()) return true;
    if (piece.size() >= 4 && piece.starts_with("<|") && piece.ends_with("|>")) return true;
    return piece == "<unk>" || piece == "<pad>" || piece == "<blank>" || piece == "<s>" || piece == "</s>";
}

void append_detok_piece(std::string_view piece, bool no_space, std::string& raw) {
    char b = 0;
    if (decode_byte_piece(piece, b)) {
        if (!no_space || b != ' ') raw.push_back(b);
        return;
    }
    size_t pos = 0;
    while (pos < piece.size()) {
        const size_t sp = piece.find(kSpSpace, pos);
        if (sp == pos) {
            if (!no_space) raw.push_back(' ');
            pos += kSpSpace.size();
            continue;
        }
        const size_t end = (sp == std::string_view::npos) ? piece.size() : sp;
        raw.append(piece.substr(pos, end - pos));
        pos = end;
    }
}

}  // namespace

int32_t resolve_language_token(const CohereHparams& hp, const std::string& language, std::string& resolved_lang_out) {
    resolved_lang_out.clear();
    if (language.empty()) return hp.auto_language_token_id;
    std::string tag;
    for (char c : language) {
        if (c == '-' || c == '_') break;
        tag.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    auto it = hp.language_to_id.find(tag);
    if (it == hp.language_to_id.end()) return hp.auto_language_token_id;
    resolved_lang_out = tag;
    return it->second;
}

DecodeResult run_decoder_cpu(const CohereHparams& hp, const CohereWeights& w, const float* enc_proj, int t_enc,
                             const std::string& language, int n_threads) {
    DecodeResult out;
    if (t_enc <= 0 || hp.max_length <= 0) return out;

    std::vector<int32_t> prefix = hp.prefix_token_ids;
    prefix.push_back(hp.default_style_token_id);
    const int32_t lang_tok = resolve_language_token(hp, language, out.detected_language);
    prefix.push_back(lang_tok);
    if (static_cast<int>(prefix.size()) >= hp.max_length) return out;

    DecKvCache cache = init_kv_cache(hp, w, enc_proj, t_enc, n_threads);
    const int max_batch = static_cast<int>(prefix.size());
    DecScratch sc;
    sc.n_threads = n_threads;
    sc.x.resize(static_cast<size_t>(max_batch) * hp.dec_d_model);
    sc.norm.resize(static_cast<size_t>(max_batch) * hp.dec_d_model);
    sc.q.resize(static_cast<size_t>(max_batch) * hp.dec_d_model);
    sc.k_tmp.resize(static_cast<size_t>(max_batch) * hp.dec_n_kv_heads * hp.dec_head_dim);
    sc.v_tmp.resize(static_cast<size_t>(max_batch) * hp.dec_n_kv_heads * hp.dec_head_dim);
    sc.attn_out.resize(static_cast<size_t>(max_batch) * hp.dec_d_model);
    sc.delta.resize(static_cast<size_t>(max_batch) * hp.dec_d_model);
    sc.gate.resize(static_cast<size_t>(max_batch) * hp.dec_d_ff);
    sc.up.resize(static_cast<size_t>(max_batch) * hp.dec_d_ff);
    sc.logits.resize(static_cast<size_t>(hp.vocab_size));

    const DecCtx ctx{&hp, &w, &cache, t_enc};
    int pos = 0;
    int32_t next_tok = forward_step_argmax(ctx, prefix, pos, sc);
    pos += static_cast<int>(prefix.size());

    std::vector<int32_t> step_tok(1);
    while (next_tok != hp.eos_token_id && pos < hp.max_length) {
        if (out.detected_language.empty()) {
            if (auto it = hp.id_to_language.find(next_tok); it != hp.id_to_language.end()) {
                out.detected_language = it->second;
            }
        }
        out.token_ids.push_back(next_tok);
        step_tok[0] = next_tok;
        next_tok = forward_step_argmax(ctx, step_tok, pos, sc);
        ++pos;
    }
    return out;
}

std::string detokenize_cohere_tokens(const CohereHparams& hp, const CohereWeights& w,
                                     const std::vector<int32_t>& token_ids, const std::string& language) {
    const bool no_space = !language.empty() && hp.no_space_languages.contains(language);
    std::string raw;
    for (int32_t id : token_ids) {
        if (id < 0 || static_cast<size_t>(id) >= w.vocab.size() || id == hp.unk_token_id) continue;
        const std::string_view piece = w.vocab[static_cast<size_t>(id)];
        if (!is_special_piece(piece)) append_detok_piece(piece, no_space, raw);
    }
    if (!raw.empty() && raw.front() == ' ') raw.erase(raw.begin());
    while (!raw.empty() && raw.back() == ' ') raw.pop_back();
    return raw;
}

}  // namespace tona::models::audio::cohere_v2
