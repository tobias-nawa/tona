// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared synthetic minimal Cohere Transcribe 2.0 GGUF fixture builder for audio unit tests.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "cpu/ops/gemm_q8.h"
#include "gguf/quant.h"
#include "models/audio/dsp/fft.h"
#include "models/audio/dsp/mel.h"

namespace tona::models::audio::test {

class CohereGgufBuilder {
public:
    void kv_str(const std::string& k, const std::string& v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 8);
        append_str(kv_buf_, v);
        ++n_kv_;
    }
    void kv_i32(const std::string& k, int32_t v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 5);
        append_raw(kv_buf_, &v, sizeof(v));
        ++n_kv_;
    }
    void kv_f32(const std::string& k, float v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 6);
        append_raw(kv_buf_, &v, sizeof(v));
        ++n_kv_;
    }
    void kv_i32_arr(const std::string& k, const std::vector<int32_t>& vals) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 9);
        append_u32(kv_buf_, 5);
        append_u64(kv_buf_, vals.size());
        for (int32_t v : vals) append_raw(kv_buf_, &v, sizeof(v));
        ++n_kv_;
    }
    void kv_str_arr(const std::string& k, const std::vector<std::string>& vals) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 9);
        append_u32(kv_buf_, 8);
        append_u64(kv_buf_, vals.size());
        for (const auto& s : vals) append_str(kv_buf_, s);
        ++n_kv_;
    }
    void tensor_f32(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        add_tensor(name, dims, 0, std::move(raw));
    }
    void tensor_f16(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
        std::vector<uint16_t> h(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) h[i] = fp32_to_fp16(vals[i]);
        std::vector<uint8_t> raw(h.size() * sizeof(uint16_t));
        std::memcpy(raw.data(), h.data(), raw.size());
        add_tensor(name, dims, 1, std::move(raw));
    }
    void tensor_q8(const std::string& name, uint64_t k, uint64_t n, float fill_val) {
        tensor_q8_rows(name, k, n, std::vector<float>(static_cast<size_t>(n), fill_val));
    }

    void tensor_q8_rows(const std::string& name, uint64_t k, uint64_t n, const std::vector<float>& row_vals) {
        const uint64_t nb = k / 32;
        std::vector<cpu::ops::BlockQ8_0> blocks(static_cast<size_t>(n * nb));
        for (uint64_t r = 0; r < n; ++r) {
            const float val = row_vals[static_cast<size_t>(r)];
            const float d = std::fabs(val) / 127.0f;
            const int8_t qv = (val == 0.0f) ? 0 : (val > 0.0f ? 127 : -127);
            for (uint64_t b = 0; b < nb; ++b) {
                auto& blk = blocks[static_cast<size_t>(r * nb + b)];
                blk.d = fp32_to_fp16(d);
                std::memset(blk.qs, qv, sizeof(blk.qs));
            }
        }
        std::vector<uint8_t> raw(blocks.size() * sizeof(cpu::ops::BlockQ8_0));
        std::memcpy(raw.data(), blocks.data(), raw.size());
        add_tensor(name, {k, n}, 8, std::move(raw));
    }

    void write(const std::string& path) const {
        std::vector<uint8_t> header;
        header.insert(header.end(), {'G', 'G', 'U', 'F'});
        append_u32(header, 3);
        append_u64(header, tensors_.size());
        append_u64(header, n_kv_);
        header.insert(header.end(), kv_buf_.begin(), kv_buf_.end());
        uint64_t offset = 0;
        for (const auto& t : tensors_) {
            append_str(header, t.name);
            append_u32(header, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) append_u64(header, d);
            append_u32(header, t.type);
            append_u64(header, offset);
            offset = align32(offset + t.data.size());
        }
        const size_t pad = static_cast<size_t>(align32(header.size()) - header.size());
        header.insert(header.end(), pad, 0);

        std::ofstream os(path, std::ios::binary);
        os.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        for (const auto& t : tensors_) {
            os.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
            const size_t tpad = static_cast<size_t>(align32(t.data.size()) - t.data.size());
            if (tpad > 0) {
                const std::vector<char> zeros(tpad, 0);
                os.write(zeros.data(), static_cast<std::streamsize>(tpad));
            }
        }
    }

private:
    struct TensorRec {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type = 0;
        std::vector<uint8_t> data;
    };

    static uint64_t align32(uint64_t v) { return (v + 31) & ~uint64_t{31}; }
    static void append_raw(std::vector<uint8_t>& b, const void* p, size_t n) {
        const auto* u = static_cast<const uint8_t*>(p);
        b.insert(b.end(), u, u + n);
    }
    static void append_u32(std::vector<uint8_t>& b, uint32_t v) { append_raw(b, &v, sizeof(v)); }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) { append_raw(b, &v, sizeof(v)); }
    static void append_str(std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, s.size());
        append_raw(b, s.data(), s.size());
    }
    void add_tensor(const std::string& name, const std::vector<uint64_t>& dims, uint32_t type,
                    std::vector<uint8_t> data) {
        tensors_.push_back(TensorRec{name, dims, type, std::move(data)});
    }

    std::vector<uint8_t> kv_buf_;
    uint64_t n_kv_ = 0;
    std::vector<TensorRec> tensors_;
};

struct TinyCohereDims {
    static constexpr int kMels = 32;
    static constexpr int kSubC = 8;
    static constexpr int kEncD = 32;
    static constexpr int kEncFF = 64;
    static constexpr int kEncHeads = 2;
    static constexpr int kEncHD = 16;
    static constexpr int kDecD = 32;
    static constexpr int kDecFF = 64;
    static constexpr int kDecHeads = 2;
    static constexpr int kDecKvHeads = 1;
    static constexpr int kDecHD = 16;
    static constexpr int kVocab = 12;
    static constexpr int kCtcClasses = 8;  // labels 0..6, blank=7
    static constexpr int kBndH = 16;
};

inline void add_cohere_enc_block(CohereGgufBuilder& b, int idx, int d, int d_ff, int head_dim, int k) {
    const std::string p = "enc.blocks." + std::to_string(idx) + ".";
    const std::vector<float> ones_d(static_cast<size_t>(d), 1.0f);
    const std::vector<float> zeros_d(static_cast<size_t>(d), 0.0f);
    const std::vector<float> zeros_ff(static_cast<size_t>(d_ff), 0.0f);
    const std::vector<float> ones_hd(static_cast<size_t>(head_dim), 1.0f);

    for (const char* ff : {"ff1", "ff2"}) {
        const std::string fp = p + ff + ".";
        b.tensor_f32(p + "norm_" + ff + ".weight", {static_cast<uint64_t>(d)}, ones_d);
        b.tensor_q8(fp + "gate_proj.weight", d, d_ff, 0.01f);
        b.tensor_f32(fp + "gate_proj.bias", {static_cast<uint64_t>(d_ff)}, zeros_ff);
        b.tensor_q8(fp + "up_proj.weight", d, d_ff, 0.01f);
        b.tensor_f32(fp + "up_proj.bias", {static_cast<uint64_t>(d_ff)}, zeros_ff);
        b.tensor_q8(fp + "down_proj.weight", d_ff, d, 0.01f);
        b.tensor_f32(fp + "down_proj.bias", {static_cast<uint64_t>(d)}, zeros_d);
    }

    b.tensor_f32(p + "norm_attn.weight", {static_cast<uint64_t>(d)}, ones_d);
    b.tensor_q8(p + "attn.linear_q.weight", d, d, 0.02f);
    b.tensor_q8(p + "attn.linear_k.weight", d, d, 0.02f);
    b.tensor_q8(p + "attn.linear_v.weight", d, d, 0.02f);
    b.tensor_q8(p + "attn.linear_out.weight", d, d, 0.02f);
    b.tensor_f32(p + "attn.linear_out.bias", {static_cast<uint64_t>(d)}, zeros_d);
    b.tensor_f32(p + "attn.q_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_hd);
    b.tensor_f32(p + "attn.k_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_hd);

    b.tensor_f32(p + "norm_conv.weight", {static_cast<uint64_t>(d)}, ones_d);
    b.tensor_q8(p + "conv.pointwise1.weight", d, uint64_t{2} * static_cast<uint64_t>(d), 0.01f);
    b.tensor_f32(p + "conv.pointwise1.bias", {uint64_t{2} * static_cast<uint64_t>(d)},
                 std::vector<float>(size_t{2} * static_cast<size_t>(d), 0.0f));
    b.tensor_f32(p + "conv.depthwise.weight", {static_cast<uint64_t>(k), 1, static_cast<uint64_t>(d)},
                 std::vector<float>(static_cast<size_t>(k) * static_cast<size_t>(d), 0.05f));
    b.tensor_f32(p + "conv.depthwise.bias", {static_cast<uint64_t>(d)}, zeros_d);
    b.tensor_f32(p + "conv.bn.weight", {static_cast<uint64_t>(d)}, ones_d);
    b.tensor_f32(p + "conv.bn.bias", {static_cast<uint64_t>(d)}, zeros_d);
    b.tensor_f32(p + "conv.bn.running_mean", {static_cast<uint64_t>(d)}, zeros_d);
    b.tensor_f32(p + "conv.bn.running_var", {static_cast<uint64_t>(d)}, ones_d);
    b.tensor_q8(p + "conv.pointwise2.weight", d, d, 0.01f);
    b.tensor_f32(p + "conv.pointwise2.bias", {static_cast<uint64_t>(d)}, zeros_d);
}

inline void add_cohere_cross_weight(CohereGgufBuilder& b, const std::string& name, uint64_t d, uint32_t type) {
    if (type == 0) {
        b.tensor_f32(name, {d, d}, std::vector<float>(static_cast<size_t>(d * d), 0.02f));
    } else if (type == 1) {
        b.tensor_f16(name, {d, d}, std::vector<float>(static_cast<size_t>(d * d), 0.02f));
    } else {
        b.tensor_q8(name, d, d, 0.02f);
    }
}

inline void add_cohere_dec_block(CohereGgufBuilder& b, int idx, uint32_t cross_kv_type) {
    constexpr int d = TinyCohereDims::kDecD;
    constexpr int kv_dim = TinyCohereDims::kDecKvHeads * TinyCohereDims::kDecHD;
    constexpr int d_ff = TinyCohereDims::kDecFF;
    constexpr int head_dim = TinyCohereDims::kDecHD;
    const std::string p = "dec.blocks." + std::to_string(idx) + ".";
    const std::vector<float> ones_d(static_cast<size_t>(d), 1.0f);
    const std::vector<float> ones_hd(static_cast<size_t>(head_dim), 1.0f);

    b.tensor_f32(p + "norm_self.weight", {static_cast<uint64_t>(d)}, ones_d);
    b.tensor_q8(p + "self_attn.q.weight", d, d, 0.02f);
    b.tensor_q8(p + "self_attn.k.weight", d, kv_dim, 0.02f);
    b.tensor_q8(p + "self_attn.v.weight", d, kv_dim, 0.02f);
    b.tensor_q8(p + "self_attn.out.weight", d, d, 0.02f);
    b.tensor_f32(p + "self_attn.q_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_hd);
    b.tensor_f32(p + "self_attn.k_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_hd);

    b.tensor_f32(p + "norm_cross.weight", {static_cast<uint64_t>(d)}, ones_d);
    b.tensor_q8(p + "cross_attn.q.weight", d, d, 0.02f);
    add_cohere_cross_weight(b, p + "cross_attn.k.weight", static_cast<uint64_t>(d), cross_kv_type);
    add_cohere_cross_weight(b, p + "cross_attn.v.weight", static_cast<uint64_t>(d), cross_kv_type);
    b.tensor_q8(p + "cross_attn.out.weight", d, d, 0.02f);
    b.tensor_f32(p + "cross_attn.q_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_hd);
    b.tensor_f32(p + "cross_attn.k_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_hd);

    b.tensor_f32(p + "norm_ff.weight", {static_cast<uint64_t>(d)}, ones_d);
    b.tensor_q8(p + "ffn.gate_proj.weight", d, d_ff, 0.02f);
    b.tensor_q8(p + "ffn.up_proj.weight", d, d_ff, 0.02f);
    b.tensor_q8(p + "ffn.down_proj.weight", d_ff, d, 0.02f);
}

inline void add_tiny_cohere_metadata(CohereGgufBuilder& b) {
    b.kv_str("general.architecture", "cohere_v2");
    b.kv_i32("stt.frontend.sample_rate", 16000);
    b.kv_i32("stt.frontend.n_fft", 512);
    b.kv_i32("stt.frontend.win_length", 400);
    b.kv_i32("stt.frontend.hop_length", 160);
    b.kv_i32("stt.frontend.num_mels", TinyCohereDims::kMels);
    b.kv_f32("stt.frontend.pre_emphasis", 0.97f);
    b.kv_f32("stt.frontend.f_min", 0.0f);
    b.kv_f32("stt.frontend.f_max", 8000.0f);

    b.kv_i32("stt.cohere_v2.encoder.n_layers", 3);
    b.kv_i32("stt.cohere_v2.encoder.d_model", TinyCohereDims::kEncD);
    b.kv_i32("stt.cohere_v2.encoder.n_heads", TinyCohereDims::kEncHeads);
    b.kv_i32("stt.cohere_v2.encoder.head_dim", TinyCohereDims::kEncHD);
    b.kv_i32("stt.cohere_v2.encoder.d_ff", TinyCohereDims::kEncFF);
    b.kv_f32("stt.cohere_v2.encoder.ffn_residual_scale", 0.5f);
    b.kv_f32("stt.cohere_v2.encoder.rms_norm_eps", 1e-6f);
    b.kv_f32("stt.cohere_v2.encoder.rope_theta", 10000.0f);
    b.kv_i32("stt.cohere_v2.encoder.conv_kernel", 5);
    b.kv_f32("stt.cohere_v2.encoder.conv_bn_eps", 1e-5f);
    b.kv_i32("stt.cohere_v2.encoder.subsampling_factor", 8);
    b.kv_i32("stt.cohere_v2.encoder.subsampling_channels", TinyCohereDims::kSubC);

    b.kv_i32("stt.cohere_v2.decoder.n_layers", 2);
    b.kv_i32("stt.cohere_v2.decoder.d_model", TinyCohereDims::kDecD);
    b.kv_i32("stt.cohere_v2.decoder.n_heads", TinyCohereDims::kDecHeads);
    b.kv_i32("stt.cohere_v2.decoder.n_kv_heads", TinyCohereDims::kDecKvHeads);
    b.kv_i32("stt.cohere_v2.decoder.head_dim", TinyCohereDims::kDecHD);
    b.kv_i32("stt.cohere_v2.decoder.cross_n_heads", TinyCohereDims::kDecHeads);
    b.kv_i32("stt.cohere_v2.decoder.d_ff", TinyCohereDims::kDecFF);
    b.kv_f32("stt.cohere_v2.decoder.rms_norm_eps", 1e-6f);
    b.kv_f32("stt.cohere_v2.decoder.rope_theta", 10000.0f);
    b.kv_i32("stt.cohere_v2.decoder.vocab_size", TinyCohereDims::kVocab);
    b.kv_i32("tokenizer.ggml.eos_token_id", 3);
    b.kv_i32("tokenizer.ggml.unknown_token_id", 0);
    b.kv_i32("stt.cohere_v2.generation.max_length", 12);

    b.kv_i32_arr("stt.cohere_v2.prompt.prefix_token_ids", {1, 2, 4, 5});
    b.kv_str_arr("stt.cohere_v2.prompt.languages", {"en", "de"});
    b.kv_i32_arr("stt.cohere_v2.prompt.language_token_ids", {6, 7});
    b.kv_i32("stt.cohere_v2.prompt.auto_language_token_id", 8);
    b.kv_str_arr("stt.cohere_v2.prompt.transcript_styles", {"verbatim"});
    b.kv_i32_arr("stt.cohere_v2.prompt.transcript_style_token_ids", {9});
    b.kv_str("stt.cohere_v2.prompt.default_transcript_style", "verbatim");
    b.kv_str_arr("stt.cohere_v2.no_space_languages", {"ja", "zh"});

    b.kv_f32("stt.cohere_v2.chunk.max_audio_clip_s", 2.0f);
    b.kv_f32("stt.cohere_v2.chunk.overlap_s", 0.4f);
    b.kv_i32("stt.cohere_v2.chunk.energy_window_samples", 160);
}

inline void add_tiny_cohere_ts_metadata(CohereGgufBuilder& b) {
    b.kv_i32("stt.cohere_v2.ts.ctc.layer", 0);
    b.kv_i32("stt.cohere_v2.ts.ctc.n_classes", TinyCohereDims::kCtcClasses);
    b.kv_i32("stt.cohere_v2.ctc.blank_id", 7);
    b.kv_i32("stt.cohere_v2.ts.boundary.layer", 1);
    b.kv_i32("stt.cohere_v2.ts.boundary.hidden_size", TinyCohereDims::kBndH);
    b.kv_i32("stt.cohere_v2.ts.boundary.kernel_size", 5);
    b.kv_i32_arr("stt.cohere_v2.ts.boundary.dilations", {1, 2});
    b.kv_i32("stt.cohere_v2.ts.boundary.mel_proj_kernel", 5);
    b.kv_i32("stt.cohere_v2.ts.boundary.group_norm_groups", 1);
    b.kv_f32("stt.cohere_v2.ts.boundary.group_norm_eps", 1e-5f);
    b.kv_i32("stt.cohere_v2.ts.subsampling_factor", 8);
    b.kv_i32("stt.cohere_v2.ts.window_frames", 16);
    b.kv_f32("stt.cohere_v2.ts.penalty", 0.05f);
    b.kv_i32("stt.cohere_v2.ts.min_duration_frames", 4);

    b.kv_str_arr("tokenizer.ggml.tokens",
                 {"<unk>", "\xE2\x96\x81", "<|startofcontext|>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>",
                  "<|en|>", "<|de|>", "<|unklang|>", "<|verbatim|>", "\xE2\x96\x81hello", "\xE2\x96\x81world"});
    b.kv_i32_arr("stt.cohere_v2.ctc.token_to_label", {0, -1, -2, -2, -2, -2, -2, -2, -2, -2, 1, 2});
}

inline void build_tiny_cohere_gguf(const std::string& path, uint32_t block0_cross_type = 8) {
    CohereGgufBuilder b;
    add_tiny_cohere_metadata(b);
    add_tiny_cohere_ts_metadata(b);

    constexpr size_t kMels = TinyCohereDims::kMels;
    constexpr size_t kSubC = TinyCohereDims::kSubC;
    constexpr size_t kEncD = TinyCohereDims::kEncD;
    constexpr size_t kDecD = TinyCohereDims::kDecD;
    constexpr size_t kBndH = TinyCohereDims::kBndH;
    constexpr size_t kCtcCls = TinyCohereDims::kCtcClasses;

    b.tensor_f32("enc.pre_encode.conv.0.weight", {3, 3, 1, kSubC}, std::vector<float>(9 * kSubC, 0.05f));
    b.tensor_f32("enc.pre_encode.conv.0.bias", {kSubC}, std::vector<float>(kSubC, 0.01f));
    b.tensor_f32("enc.pre_encode.conv.2.weight", {3, 3, 1, kSubC}, std::vector<float>(9 * kSubC, 0.05f));
    b.tensor_f32("enc.pre_encode.conv.2.bias", {kSubC}, std::vector<float>(kSubC, 0.0f));
    b.tensor_f32("enc.pre_encode.conv.3.weight", {1, 1, kSubC, kSubC}, std::vector<float>(kSubC * kSubC, 0.05f));
    b.tensor_f32("enc.pre_encode.conv.3.bias", {kSubC}, std::vector<float>(kSubC, 0.0f));
    b.tensor_f32("enc.pre_encode.conv.5.weight", {3, 3, 1, kSubC}, std::vector<float>(9 * kSubC, 0.05f));
    b.tensor_f32("enc.pre_encode.conv.5.bias", {kSubC}, std::vector<float>(kSubC, 0.0f));
    b.tensor_f32("enc.pre_encode.conv.6.weight", {1, 1, kSubC, kSubC}, std::vector<float>(kSubC * kSubC, 0.05f));
    b.tensor_f32("enc.pre_encode.conv.6.bias", {kSubC}, std::vector<float>(kSubC, 0.0f));
    b.tensor_q8("enc.pre_encode.out.weight", kSubC * 4, kEncD, 0.05f);
    b.tensor_f32("enc.pre_encode.out.bias", {kEncD}, std::vector<float>(kEncD, 0.0f));

    for (int l = 0; l < 3; ++l) {
        add_cohere_enc_block(b, l, TinyCohereDims::kEncD, TinyCohereDims::kEncFF, TinyCohereDims::kEncHD, 5);
    }
    b.tensor_f32("enc.final_norm.weight", {kEncD}, std::vector<float>(kEncD, 1.0f));
    b.tensor_q8("enc_dec_proj.weight", kEncD, kDecD, 0.05f);

    std::vector<float> emb_rows(TinyCohereDims::kVocab, 0.01f);
    emb_rows[10] = 0.8f;
    emb_rows[11] = 0.4f;
    b.tensor_q8_rows("dec.embed.token.weight", kDecD, TinyCohereDims::kVocab, emb_rows);
    add_cohere_dec_block(b, 0, block0_cross_type);
    add_cohere_dec_block(b, 1, 8);
    b.tensor_f32("dec.final_norm.weight", {kDecD}, std::vector<float>(kDecD, 1.0f));

    b.tensor_f32("ts.ctc.weight", {kEncD, kCtcCls}, std::vector<float>(kEncD * kCtcCls, 0.01f));
    b.tensor_f32("ts.ctc.bias", {kCtcCls}, {0.0f, 1.5f, 1.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f});

    b.tensor_f32("ts.boundary.enc_proj.weight", {kEncD, kBndH}, std::vector<float>(kEncD * kBndH, 0.02f));
    b.tensor_f32("ts.boundary.enc_proj.bias", {kBndH}, std::vector<float>(kBndH, 0.0f));
    b.tensor_f32("ts.boundary.subframe_emb", {kBndH, 8}, std::vector<float>(kBndH * 8, 0.01f));
    b.tensor_f32("ts.boundary.mel_proj.weight", {5, kMels, kBndH}, std::vector<float>(5 * kMels * kBndH, 0.01f));
    b.tensor_f32("ts.boundary.mel_proj.bias", {kBndH}, std::vector<float>(kBndH, 0.0f));
    for (int i = 0; i < 2; ++i) {
        const std::string p = "ts.boundary.blocks." + std::to_string(i) + ".";
        b.tensor_f32(p + "norm.weight", {kBndH}, std::vector<float>(kBndH, 1.0f));
        b.tensor_f32(p + "norm.bias", {kBndH}, std::vector<float>(kBndH, 0.0f));
        b.tensor_f32(p + "conv.weight", {5, kBndH, kBndH}, std::vector<float>(5 * kBndH * kBndH, 0.01f));
        b.tensor_f32(p + "conv.bias", {kBndH}, std::vector<float>(kBndH, 0.0f));
        b.tensor_f32(p + "pw.weight", {kBndH, kBndH}, std::vector<float>(kBndH * kBndH, 0.01f));
        b.tensor_f32(p + "pw.bias", {kBndH}, std::vector<float>(kBndH, 0.0f));
    }
    b.tensor_f32("ts.boundary.classifier.weight", {kBndH, 2}, std::vector<float>(kBndH * 2, 0.05f));
    b.tensor_f32("ts.boundary.classifier.bias", {2}, {-0.2f, -0.1f});

    b.tensor_f32("frontend.window", {400}, dsp::make_hann_window(400, false));
    b.tensor_f32("frontend.mel_filterbank", {257, kMels},
                 dsp::make_slaney_mel_filterbank(16000, 512, TinyCohereDims::kMels, 0.0f, 8000.0f));

    b.write(path);
}

}  // namespace tona::models::audio::test
