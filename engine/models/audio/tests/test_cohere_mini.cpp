// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Synthetic tiny Cohere Transcribe 2.0 GGUF end-to-end test: GGUF load, subsampler, Conformer encoder,
// GQA + Cross-Attn decoder, Layer-8 CTC + Layer-24 boundary timestamps, chunker/stitcher, and 1 vs 4 thread
// determinism.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gguf/quant.h"
#include "models/audio/cohere_v2/chunker.h"
#include "models/audio/dsp/fft.h"
#include "models/audio/dsp/mel.h"
#include "models/audio/ops/gemm_q8.h"
#include "models/audio/registry.h"

namespace {

using namespace tona;
using namespace tona::models::audio;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

class GgufBuilder {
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
    void tensor_q8(const std::string& name, uint64_t k, uint64_t n, float fill_val) {
        tensor_q8_rows(name, k, n, std::vector<float>(static_cast<size_t>(n), fill_val));
    }

    void tensor_q8_rows(const std::string& name, uint64_t k, uint64_t n, const std::vector<float>& row_vals) {
        const uint64_t nb = k / 32;
        std::vector<ops::BlockQ8_0> blocks(static_cast<size_t>(n * nb));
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
        std::vector<uint8_t> raw(blocks.size() * sizeof(ops::BlockQ8_0));
        std::memcpy(raw.data(), blocks.data(), raw.size());
        add_tensor(name, {k, n}, 8, raw);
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

void add_enc_block(GgufBuilder& b, int idx, int d, int d_ff, int head_dim, int k) {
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

void add_dec_block(GgufBuilder& b, int idx, int d, int kv_dim, int d_ff, int head_dim) {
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
    b.tensor_q8(p + "cross_attn.k.weight", d, d, 0.02f);
    b.tensor_q8(p + "cross_attn.v.weight", d, d, 0.02f);
    b.tensor_q8(p + "cross_attn.out.weight", d, d, 0.02f);
    b.tensor_f32(p + "cross_attn.q_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_hd);
    b.tensor_f32(p + "cross_attn.k_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_hd);

    b.tensor_f32(p + "norm_ff.weight", {static_cast<uint64_t>(d)}, ones_d);
    b.tensor_q8(p + "ffn.gate_proj.weight", d, d_ff, 0.02f);
    b.tensor_q8(p + "ffn.up_proj.weight", d, d_ff, 0.02f);
    b.tensor_q8(p + "ffn.down_proj.weight", d_ff, d, 0.02f);
}

struct TinyDims {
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

void add_tiny_metadata(GgufBuilder& b) {
    b.kv_str("general.architecture", "cohere_v2");
    b.kv_i32("stt.frontend.sample_rate", 16000);
    b.kv_i32("stt.frontend.n_fft", 512);
    b.kv_i32("stt.frontend.win_length", 400);
    b.kv_i32("stt.frontend.hop_length", 160);
    b.kv_i32("stt.frontend.num_mels", TinyDims::kMels);
    b.kv_f32("stt.frontend.pre_emphasis", 0.97f);
    b.kv_f32("stt.frontend.f_min", 0.0f);
    b.kv_f32("stt.frontend.f_max", 8000.0f);

    b.kv_i32("stt.cohere_v2.encoder.n_layers", 3);
    b.kv_i32("stt.cohere_v2.encoder.d_model", TinyDims::kEncD);
    b.kv_i32("stt.cohere_v2.encoder.n_heads", TinyDims::kEncHeads);
    b.kv_i32("stt.cohere_v2.encoder.head_dim", TinyDims::kEncHD);
    b.kv_i32("stt.cohere_v2.encoder.d_ff", TinyDims::kEncFF);
    b.kv_f32("stt.cohere_v2.encoder.ffn_residual_scale", 0.5f);
    b.kv_f32("stt.cohere_v2.encoder.rms_norm_eps", 1e-6f);
    b.kv_f32("stt.cohere_v2.encoder.rope_theta", 10000.0f);
    b.kv_i32("stt.cohere_v2.encoder.conv_kernel", 5);
    b.kv_f32("stt.cohere_v2.encoder.conv_bn_eps", 1e-5f);
    b.kv_i32("stt.cohere_v2.encoder.subsampling_factor", 8);
    b.kv_i32("stt.cohere_v2.encoder.subsampling_channels", TinyDims::kSubC);

    b.kv_i32("stt.cohere_v2.decoder.n_layers", 2);
    b.kv_i32("stt.cohere_v2.decoder.d_model", TinyDims::kDecD);
    b.kv_i32("stt.cohere_v2.decoder.n_heads", TinyDims::kDecHeads);
    b.kv_i32("stt.cohere_v2.decoder.n_kv_heads", TinyDims::kDecKvHeads);
    b.kv_i32("stt.cohere_v2.decoder.head_dim", TinyDims::kDecHD);
    b.kv_i32("stt.cohere_v2.decoder.cross_n_heads", TinyDims::kDecHeads);
    b.kv_i32("stt.cohere_v2.decoder.d_ff", TinyDims::kDecFF);
    b.kv_f32("stt.cohere_v2.decoder.rms_norm_eps", 1e-6f);
    b.kv_f32("stt.cohere_v2.decoder.rope_theta", 10000.0f);
    b.kv_i32("stt.cohere_v2.decoder.vocab_size", TinyDims::kVocab);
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

void add_tiny_ts_metadata_and_vocab(GgufBuilder& b) {
    b.kv_i32("stt.cohere_v2.ts.ctc.layer", 0);
    b.kv_i32("stt.cohere_v2.ts.ctc.n_classes", TinyDims::kCtcClasses);
    b.kv_i32("stt.cohere_v2.ctc.blank_id", 7);
    b.kv_i32("stt.cohere_v2.ts.boundary.layer", 1);
    b.kv_i32("stt.cohere_v2.ts.boundary.hidden_size", TinyDims::kBndH);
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

void build_tiny_cohere_gguf(const std::string& path) {
    GgufBuilder b;
    add_tiny_metadata(b);
    add_tiny_ts_metadata_and_vocab(b);

    constexpr size_t kMels = TinyDims::kMels;
    constexpr size_t kSubC = TinyDims::kSubC;
    constexpr size_t kEncD = TinyDims::kEncD;
    constexpr size_t kDecD = TinyDims::kDecD;
    constexpr size_t kBndH = TinyDims::kBndH;
    constexpr size_t kCtcCls = TinyDims::kCtcClasses;

    // Subsampler (32 mels -> 16 -> 8 -> 4, flat_dim = 8 * 4 = 32)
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

    for (int l = 0; l < 3; ++l) add_enc_block(b, l, TinyDims::kEncD, TinyDims::kEncFF, TinyDims::kEncHD, 5);
    b.tensor_f32("enc.final_norm.weight", {kEncD}, std::vector<float>(kEncD, 1.0f));
    b.tensor_q8("enc_dec_proj.weight", kEncD, kDecD, 0.05f);

    std::vector<float> emb_rows(TinyDims::kVocab, 0.01f);
    emb_rows[10] = 0.8f;
    emb_rows[11] = 0.4f;
    b.tensor_q8_rows("dec.embed.token.weight", kDecD, TinyDims::kVocab, emb_rows);
    for (int l = 0; l < 2; ++l) {
        add_dec_block(b, l, TinyDims::kDecD, TinyDims::kDecKvHeads * TinyDims::kDecHD, TinyDims::kDecFF,
                      TinyDims::kDecHD);
    }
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
                 dsp::make_slaney_mel_filterbank(16000, 512, TinyDims::kMels, 0.0f, 8000.0f));

    b.write(path);
}

void test_chunker_and_stitcher() {
    // 5.0 s signal with silence around 1.8 s so chunker centers cut near 1.8 s.
    std::vector<float> pcm(size_t{5} * 16000, 0.3f);
    for (size_t i = static_cast<size_t>(1.7 * 16000); i < static_cast<size_t>(1.9 * 16000); ++i) {
        pcm[i] = 0.0f;
    }
    cohere_v2::ChunkerConfig cfg{16000, 2.0f, 0.4f, 160};
    const auto spans = cohere_v2::plan_energy_chunks(pcm.data(), pcm.size(), cfg);
    check(spans.size() >= 3, "chunker produces multiple chunks for 5s audio with 2s max clip");
    check(spans[0].cut_sample >= static_cast<size_t>(1.65 * 16000) &&
              spans[0].cut_sample <= static_cast<size_t>(1.95 * 16000),
          "chunker places first quiet cut inside silent gap");

    // Stitch overlapping chunks sharing "quick brown"
    cohere_v2::ChunkResult c0;
    c0.start_ms = 0;
    c0.end_ms = 2000;
    c0.cut_ms = 1800;
    c0.words = {{"The", 100, 300}, {"quick", 1500, 1750}, {"brown", 1760, 1980}};
    c0.text = "The quick brown";

    cohere_v2::ChunkResult c1;
    c1.start_ms = 1600;
    c1.end_ms = 3600;
    c1.cut_ms = 0;
    c1.words = {{"quick", 1610, 1770}, {"brown", 1780, 2000}, {"fox", 2050, 2400}};
    c1.text = "quick brown fox";

    std::string merged;
    std::vector<AudioWord> words;
    cohere_v2::stitch_chunk_results({c0, c1}, false, merged, words);
    check(merged == "The quick brown fox", "stitcher deduplicates overlapping boundary words");
    check(words.size() == 4, "stitcher preserves 4 unique words");
}

}  // namespace

int main() {
    test_chunker_and_stitcher();

    const std::filesystem::path gguf_path = std::filesystem::temp_directory_path() / "tona_cohere_mini_test.gguf";
    build_tiny_cohere_gguf(gguf_path.string());

    auto model = load_cpu_model(gguf_path.string());
    check(model != nullptr, "load_cpu_model returns non-null cohere_v2 model");
    check(model->architecture() == "cohere_v2", "architecture() == cohere_v2");
    check(model->backend() == "cpu", "backend() == cpu");
    check(model->role() == AudioRole::Asr, "role() == Asr");

    // Short 1.0 s clip
    std::vector<float> pcm(16000, 0.0f);
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.25f * std::sin(2.0f * 3.14159265f * 300.0f * static_cast<float>(i) / 16000.0f);
    }

    AudioRunOptions o1;
    o1.language = "en";
    o1.n_threads = 1;
    o1.deterministic = true;
    o1.word_timestamps = true;
    const AudioTranscript t1 = model->transcribe(pcm.data(), pcm.size(), o1);
    check(!t1.text.empty(), "tiny cohere_v2 produces non-empty transcript");
    check(t1.language == "en", "tiny cohere_v2 preserves requested language");
    check(!t1.words.empty(), "tiny cohere_v2 produces word timestamps");
    for (size_t i = 0; i < t1.words.size(); ++i) {
        check(t1.words[i].end_ms >= t1.words[i].start_ms, "word end_ms >= start_ms");
        if (i > 0) check(t1.words[i].start_ms >= t1.words[i - 1].end_ms, "word timestamps are monotonic");
    }

    // Determinism across 1 vs 4 threads
    AudioRunOptions o4 = o1;
    o4.n_threads = 4;
    const AudioTranscript t4 = model->transcribe(pcm.data(), pcm.size(), o4);
    check(t1.text == t4.text, "1 vs 4 threads produce identical transcript");
    check(t1.words.size() == t4.words.size(), "1 vs 4 threads produce identical word count");
    for (size_t i = 0; i < std::min(t1.words.size(), t4.words.size()); ++i) {
        check(t1.words[i].text == t4.words[i].text && t1.words[i].start_ms == t4.words[i].start_ms &&
                  t1.words[i].end_ms == t4.words[i].end_ms,
              "1 vs 4 threads produce bit-identical word timestamps");
    }

    // Long clip (> max_audio_clip_s = 2.0 s) exercising chunking + stitching
    std::vector<float> long_pcm(size_t{3} * 16000 + 8000, 0.0f);
    for (size_t i = 0; i < long_pcm.size(); ++i) {
        long_pcm[i] = 0.2f * std::sin(2.0f * 3.14159265f * 260.0f * static_cast<float>(i) / 16000.0f);
    }
    const AudioTranscript t_long1 = model->transcribe(long_pcm.data(), long_pcm.size(), o1);
    const AudioTranscript t_long4 = model->transcribe(long_pcm.data(), long_pcm.size(), o4);
    check(!t_long1.text.empty(), "long clip produces non-empty stitched transcript");
    check(t_long1.text == t_long4.text, "long clip is deterministic across 1 vs 4 threads");

    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);

    if (g_failures > 0) {
        std::fprintf(stderr, "test_cohere_mini: %d failures\n", g_failures);
        return 1;
    }
    std::printf("test_cohere_mini: OK\n");
    return 0;
}
