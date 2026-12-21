// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Writes small synthetic GGUF files for the unit tests of the model loaders.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gguf/quant.h"

namespace tona::testing {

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

    void kv_f64_arr(const std::string& k, const std::vector<double>& vals) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 9);
        append_u32(kv_buf_, 12);
        append_u64(kv_buf_, vals.size());
        for (double v : vals) append_raw(kv_buf_, &v, sizeof(v));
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

    // Q8_0 [k, n] with every quant equal to the sign of fill_val (scale |fill_val| / 127)
    void tensor_q8(const std::string& name, uint64_t k, uint64_t n, float fill_val) {
        const uint64_t nb = k / 32;
        const uint16_t d = fp32_to_fp16(std::fabs(fill_val) / 127.0f);
        const int8_t qv = (fill_val == 0.0f) ? 0 : (fill_val > 0.0f ? 127 : -127);
        std::vector<uint8_t> raw;
        for (uint64_t i = 0; i < n * nb; ++i) {
            append_raw(raw, &d, sizeof(d));
            raw.insert(raw.end(), 32, static_cast<uint8_t>(qv));
        }
        tensors_.push_back(Entry{name, {k, n}, 8, std::move(raw)});
    }

    // Any ggml type from bytes the caller has packed
    void tensor_raw(const std::string& name, const std::vector<uint64_t>& dims, uint32_t type,
                    std::vector<uint8_t> raw) {
        tensors_.push_back(Entry{name, dims, type, std::move(raw)});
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

}  // namespace tona::testing
