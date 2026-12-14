// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared synthetic minimal Parakeet GGUF fixture builder for audio unit tests.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gguf/quant.h"
#include "models/audio/ops/gemm_q8.h"

namespace tona::models::audio::test {

struct MiniParakeetOptions {
    bool with_vad = true;
    float vad_out_bias = 0.0f;
    float max_segment_s = 30.0f;
    float min_segment_s = 1.0f;
    float min_pause_s = 0.2f;
    float scan_block_s = 120.0f;
};

class MiniGgufBuilder {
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

    void kv_u64(const std::string& k, uint64_t v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 10);
        append_raw(kv_buf_, &v, sizeof(v));
        ++n_kv_;
    }

    void kv_i64(const std::string& k, int64_t v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 11);
        append_raw(kv_buf_, &v, sizeof(v));
        ++n_kv_;
    }

    void kv_f32(const std::string& k, float v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 6);
        append_raw(kv_buf_, &v, sizeof(v));
        ++n_kv_;
    }

    void kv_bool(const std::string& k, bool v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 7);
        kv_buf_.push_back(v ? 1 : 0);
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

    void kv_i64_arr(const std::string& k, const std::vector<int64_t>& vals) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 9);
        append_u32(kv_buf_, 11);
        append_u64(kv_buf_, vals.size());
        for (int64_t v : vals) append_raw(kv_buf_, &v, sizeof(v));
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
        tensors_.push_back(Entry{name, dims, 0, std::move(raw)});
    }

    void tensor_f16(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
        std::vector<uint16_t> h(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) h[i] = fp32_to_fp16(vals[i]);
        std::vector<uint8_t> raw(h.size() * sizeof(uint16_t));
        std::memcpy(raw.data(), h.data(), raw.size());
        tensors_.push_back(Entry{name, dims, 1, std::move(raw)});
    }

    void tensor_q8(const std::string& name, uint64_t k, uint64_t n, float fill_val) {
        const uint64_t nb = k / 32;
        std::vector<ops::BlockQ8_0> blocks(static_cast<size_t>(n * nb));
        const float d = std::fabs(fill_val) / 127.0f;
        const int8_t qv = (fill_val == 0.0f) ? 0 : (fill_val > 0.0f ? 127 : -127);
        for (auto& blk : blocks) {
            blk.d = fp32_to_fp16(d);
            std::memset(blk.qs, qv, sizeof(blk.qs));
        }
        std::vector<uint8_t> raw(blocks.size() * sizeof(ops::BlockQ8_0));
        std::memcpy(raw.data(), blocks.data(), raw.size());
        tensors_.push_back(Entry{name, {k, n}, 8, std::move(raw)});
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
            offset += align32(t.raw.size());
        }
        header.resize(align32(header.size()), 0);
        std::ofstream os(path, std::ios::binary);
        os.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        for (const auto& t : tensors_) {
            os.write(reinterpret_cast<const char*>(t.raw.data()), static_cast<std::streamsize>(t.raw.size()));
            const size_t pad = align32(t.raw.size()) - t.raw.size();
            if (pad > 0) {
                const std::vector<char> z(pad, 0);
                os.write(z.data(), static_cast<std::streamsize>(pad));
            }
        }
    }

private:
    struct Entry {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> raw;
    };

    static size_t align32(size_t n) { return (n + 31) & ~size_t(31); }
    static void append_raw(std::vector<uint8_t>& b, const void* p, size_t n) {
        const auto* u = static_cast<const uint8_t*>(p);
        b.insert(b.end(), u, u + n);
    }
    static void append_u32(std::vector<uint8_t>& b, uint32_t v) { append_raw(b, &v, 4); }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) { append_raw(b, &v, 8); }
    static void append_str(std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, s.size());
        append_raw(b, s.data(), s.size());
    }

    uint64_t n_kv_ = 0;
    std::vector<uint8_t> kv_buf_;
    std::vector<Entry> tensors_;
};

struct MiniDims {
    static constexpr size_t kMels = 16;  // 16 / 8 = 2 freq bins after subsampling
    static constexpr size_t kSubC = 16;  // 16 * 2 = 32 flat_dim (multiple of 32 for Q8_0)
    static constexpr size_t kD = 32;     // d_model (multiple of 32)
    static constexpr size_t kHeads = 2;  // head_dim = 16
    static constexpr size_t kDff = 64;
    static constexpr size_t kPredH = 32;
    static constexpr size_t kVocab = 5;  // 0:<unk>, 1:▁hello, 2:▁tona, 3:!, 4:<blank>
    static constexpr size_t kExtra = 5;  // durations [0, 1, 2, 3, 4]
    static constexpr size_t kVadH = 8;
};

inline void add_mini_hparams(MiniGgufBuilder& b, const MiniParakeetOptions& opts) {
    b.kv_str("general.architecture", "parakeet");
    b.kv_i32("stt.frontend.sample_rate", 16000);
    b.kv_i32("stt.frontend.n_fft", 512);
    b.kv_i32("stt.frontend.win_length", 400);
    b.kv_i32("stt.frontend.hop_length", 160);
    b.kv_i32("stt.frontend.num_mels", static_cast<int32_t>(MiniDims::kMels));
    b.kv_f32("stt.frontend.pre_emphasis", 0.97f);
    b.kv_f32("stt.frontend.f_min", 0.0f);
    b.kv_f32("stt.frontend.f_max", 8000.0f);
    b.kv_i32("stt.parakeet.encoder.n_layers", 1);
    b.kv_i32("stt.parakeet.encoder.d_model", static_cast<int32_t>(MiniDims::kD));
    b.kv_i32("stt.parakeet.encoder.n_heads", static_cast<int32_t>(MiniDims::kHeads));
    b.kv_i32("stt.parakeet.encoder.d_ff", static_cast<int32_t>(MiniDims::kDff));
    b.kv_i32("stt.parakeet.encoder.conv_kernel", 5);
    b.kv_i32("stt.parakeet.encoder.subsampling_factor", 8);
    b.kv_i32("stt.parakeet.encoder.subsampling_channels", static_cast<int32_t>(MiniDims::kSubC));
    b.kv_bool("stt.parakeet.encoder.xscaling", false);
    b.kv_i32("stt.parakeet.predictor.hidden", static_cast<int32_t>(MiniDims::kPredH));
    b.kv_i32("stt.parakeet.predictor.n_layers", 2);
    b.kv_i32("stt.parakeet.predictor.vocab", static_cast<int32_t>(MiniDims::kVocab));
    b.kv_i32("tokenizer.ggml.blank_token_id", 4);
    b.kv_i32("tokenizer.ggml.unknown_token_id", 0);
    b.kv_i32("stt.parakeet.joint.hidden", static_cast<int32_t>(MiniDims::kPredH));
    b.kv_i32("stt.parakeet.joint.num_extra_outputs", static_cast<int32_t>(MiniDims::kExtra));
    b.kv_i32_arr("stt.parakeet.tdt.durations", {0, 1, 2, 3, 4});
    b.kv_i32("stt.parakeet.tdt.max_symbols", 4);
    b.kv_i32("stt.parakeet.vad.hidden", static_cast<int32_t>(MiniDims::kVadH));
    b.kv_i32("stt.parakeet.vad.context_kernel", 3);
    b.kv_f32("stt.parakeet.segmenter.max_segment_seconds", opts.max_segment_s);
    b.kv_f32("stt.parakeet.segmenter.min_segment_seconds", opts.min_segment_s);
    b.kv_f32("stt.parakeet.segmenter.min_pause_seconds", opts.min_pause_s);
    b.kv_f32("stt.parakeet.segmenter.scan_block_seconds", opts.scan_block_s);
    b.kv_str_arr("tokenizer.ggml.tokens", {"<unk>", "\xE2\x96\x81hello", "\xE2\x96\x81tona", "!", "<blank>"});
}

inline void add_mini_encoder_weights(MiniGgufBuilder& b) {
    constexpr size_t kSubC = MiniDims::kSubC;
    constexpr size_t kD = MiniDims::kD;
    constexpr size_t kHeads = MiniDims::kHeads;
    constexpr size_t kDff = MiniDims::kDff;
    b.tensor_f32("enc.pre_encode.conv.0.weight", {3, 3, 1, kSubC}, std::vector<float>(9 * kSubC, 0.05f));
    b.tensor_f32("enc.pre_encode.conv.0.bias", {kSubC}, std::vector<float>(kSubC, 0.01f));
    b.tensor_f32("enc.pre_encode.conv.2.weight", {3, 3, 1, kSubC}, std::vector<float>(9 * kSubC, 0.05f));
    b.tensor_f32("enc.pre_encode.conv.2.bias", {kSubC}, std::vector<float>(kSubC, 0.0f));
    b.tensor_f32("enc.pre_encode.conv.3.weight", {1, 1, kSubC, kSubC}, std::vector<float>(kSubC * kSubC, 0.02f));
    b.tensor_f32("enc.pre_encode.conv.3.bias", {kSubC}, std::vector<float>(kSubC, 0.0f));
    b.tensor_f32("enc.pre_encode.conv.5.weight", {3, 3, 1, kSubC}, std::vector<float>(9 * kSubC, 0.05f));
    b.tensor_f32("enc.pre_encode.conv.5.bias", {kSubC}, std::vector<float>(kSubC, 0.0f));
    b.tensor_f32("enc.pre_encode.conv.6.weight", {1, 1, kSubC, kSubC}, std::vector<float>(kSubC * kSubC, 0.02f));
    b.tensor_f32("enc.pre_encode.conv.6.bias", {kSubC}, std::vector<float>(kSubC, 0.0f));
    b.tensor_q8("enc.pre_encode.out.weight", kSubC * 2, kD, 0.05f);
    b.tensor_f32("enc.pre_encode.out.bias", {kD}, std::vector<float>(kD, 0.0f));

    const std::string p = "enc.blocks.0.";
    for (const char* n : {"norm_ff1", "norm_attn", "norm_conv", "norm_ff2", "norm_out"}) {
        b.tensor_f32(p + n + ".weight", {kD}, std::vector<float>(kD, 1.0f));
        b.tensor_f32(p + n + ".bias", {kD}, std::vector<float>(kD, 0.0f));
    }
    b.tensor_q8(p + "ff1.linear1.weight", kD, kDff, 0.02f);
    b.tensor_q8(p + "ff1.linear2.weight", kDff, kD, 0.02f);
    b.tensor_q8(p + "attn.linear_q.weight", kD, kD, 0.02f);
    b.tensor_q8(p + "attn.linear_k.weight", kD, kD, 0.02f);
    b.tensor_q8(p + "attn.linear_v.weight", kD, kD, 0.02f);
    b.tensor_q8(p + "attn.linear_out.weight", kD, kD, 0.02f);
    b.tensor_q8(p + "attn.linear_pos.weight", kD, kD, 0.02f);
    b.tensor_f32(p + "attn.pos_bias_u", {kD / kHeads, kHeads}, std::vector<float>(kD, 0.01f));
    b.tensor_f32(p + "attn.pos_bias_v", {kD / kHeads, kHeads}, std::vector<float>(kD, 0.01f));
    b.tensor_f16(p + "conv.pointwise1.weight", {1, kD, 2 * kD}, std::vector<float>(2 * kD * kD, 0.02f));
    b.tensor_f32(p + "conv.depthwise.weight", {5, 1, kD}, std::vector<float>(5 * kD, 0.05f));
    b.tensor_f16(p + "conv.pointwise2.weight", {1, kD, kD}, std::vector<float>(kD * kD, 0.02f));
    b.tensor_f32(p + "conv.bn.weight", {kD}, std::vector<float>(kD, 1.0f));
    b.tensor_f32(p + "conv.bn.bias", {kD}, std::vector<float>(kD, 0.0f));
    b.tensor_f32(p + "conv.bn.running_mean", {kD}, std::vector<float>(kD, 0.0f));
    b.tensor_f32(p + "conv.bn.running_var", {kD}, std::vector<float>(kD, 1.0f));
    b.tensor_q8(p + "ff2.linear1.weight", kD, kDff, 0.02f);
    b.tensor_q8(p + "ff2.linear2.weight", kDff, kD, 0.02f);
}

inline void add_mini_head_weights(MiniGgufBuilder& b, const MiniParakeetOptions& opts) {
    constexpr size_t kD = MiniDims::kD;
    constexpr size_t kPredH = MiniDims::kPredH;
    constexpr size_t kVocab = MiniDims::kVocab;
    constexpr size_t kExtra = MiniDims::kExtra;
    constexpr size_t kVadH = MiniDims::kVadH;
    b.tensor_q8("pred.embed.weight", kPredH, kVocab, 0.05f);
    for (int l = 0; l < 2; ++l) {
        const std::string lp = "pred.lstm." + std::to_string(l) + ".";
        b.tensor_q8(lp + "Wx", kPredH, 4 * kPredH, 0.02f);
        b.tensor_q8(lp + "Wh", kPredH, 4 * kPredH, 0.02f);
        b.tensor_f32(lp + "bias", {4 * kPredH}, std::vector<float>(4 * kPredH, 0.0f));
    }
    b.tensor_q8("joint.enc.weight", kD, kPredH, 0.01f);
    b.tensor_f32("joint.enc.bias", {kPredH}, std::vector<float>(kPredH, 0.0f));
    b.tensor_q8("joint.pred.weight", kPredH, kPredH, 0.01f);
    b.tensor_f32("joint.pred.bias", {kPredH}, std::vector<float>(kPredH, 0.0f));
    b.tensor_q8("joint.out.weight", kPredH, kVocab + kExtra, 0.001f);
    std::vector<float> j_bias(kVocab + kExtra, 0.0f);
    j_bias[1] = 5.0f;           // token 1 ("▁hello")
    j_bias[kVocab + 2] = 5.0f;  // duration index 2 -> advance 2 frames
    b.tensor_f32("joint.out.bias", {kVocab + kExtra}, j_bias);

    if (opts.with_vad) {
        b.tensor_f32("vad.proj.weight", {1, kD, kVadH}, std::vector<float>(kD * kVadH, 0.02f));
        b.tensor_f32("vad.proj.bias", {kVadH}, std::vector<float>(kVadH, 0.0f));
        b.tensor_f32("vad.ctx.weight", {3, kVadH, kVadH}, std::vector<float>(3 * kVadH * kVadH, 0.02f));
        b.tensor_f32("vad.ctx.bias", {kVadH}, std::vector<float>(kVadH, 0.0f));
        b.tensor_f32("vad.out.weight", {1, kVadH}, std::vector<float>(kVadH, 0.05f));
        b.tensor_f32("vad.out.bias", {1}, {opts.vad_out_bias});
    }
}

inline void write_mini_parakeet_gguf(const std::string& path, const MiniParakeetOptions& opts = {}) {
    MiniGgufBuilder b;
    add_mini_hparams(b, opts);
    add_mini_encoder_weights(b);
    add_mini_head_weights(b, opts);
    b.write(path);
}

}  // namespace tona::models::audio::test
