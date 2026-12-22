// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared pieces of the int8 KV tests: one cache in the three forms the kernels can see it (F16 tensors that hold what
// the int8 cache hands back, int8 rows in VRAM, int8 rows split between VRAM and pinned host memory).
#pragma once
#include <cuda_fp16.h>

#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "backends/cuda/tests/kv_split_test_support.h"
#include "models/kv_int8.h"

namespace tona::cuda::kvtest {

enum class Mode { F16, Whole, Split };

struct Int8Cache {
    int nkv = 0, hd = 0;
    int64_t ctx = 0, hot = 0;
    int row8 = 0;
    std::vector<uint8_t> oracle;  // the rows as the CPU oracle writes them, ctx * row8 bytes
    KvPair k16, v16;              // F16 tensors of the oracle's round trip: the same values the int8 reads give
    KvPair rows;                  // the int8 rows, whole in rows.flat or split at `hot`

    void make(int n_kv, int head_dim, int64_t cells, int64_t hot_at) {
        nkv = n_kv, hd = head_dim, ctx = cells, hot = hot_at;
        row8 = static_cast<int>(tona::kv8::row_bytes(nkv, hd));
        const size_t per = static_cast<size_t>(nkv) * hd;
        const auto k = random_float(static_cast<size_t>(ctx) * per), v = random_float(k.size());
        oracle.assign(static_cast<size_t>(ctx) * row8, 0);
        std::vector<__half> kh(k.size()), vh(k.size());
        for (int64_t c = 0; c < ctx; ++c) {
            uint8_t* r = oracle.data() + static_cast<size_t>(c) * row8;
            tona::kv8::write_row(k.data() + c * per, v.data() + c * per, nkv, hd, r);
            for (int h = 0; h < nkv; ++h) {
                for (int d = 0; d < hd; ++d) {
                    kh[c * per + h * hd + d] = __float2half(tona::kv8::read_value(r, nkv, hd, h, false, d));
                    vh[c * per + h * hd + d] = __float2half(tona::kv8::read_value(r, nkv, hd, h, true, d));
                }
            }
        }
        k16.make(ctx, hot, per * 2, &kh);
        v16.make(ctx, hot, per * 2, &vh);
        rows.make(ctx, hot, static_cast<size_t>(row8), nullptr);
        rows.load_raw(oracle.data(), oracle.size());
    }

    // Point the cache fields of an argument struct at this cache in the given form
    template <class A>
    void bind(A& a, Mode m) const {
        if (m == Mode::F16) {
            a.kv_k = k16.flat.as<__half>();
            a.kv_v = v16.flat.as<__half>();
            return;
        }
        a.kv_v = nullptr;
        a.kv_row8 = row8;
        if (m == Mode::Whole) {
            a.kv_k = rows.flat.as<__half>();
            return;
        }
        a.kv_k = rows.hot.as<__half>();
        a.kv_k_cold = rows.cold.dev_as<__half>();
        a.kv_hot = hot;
    }
};

inline bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

inline float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return a.size() == b.size() ? m : 1e30f;
}

// run(mode) returns the output of one kernel launch over the cache. The split cache must give the bits of the whole
// int8 cache. A kernel that reads through the halves path (exact) must give the bits of the F16 tensors that hold the
// rounded values; a kernel that reads floats differs from it only by the half rounding of those values.
inline void compare_modes(const std::function<std::vector<float>(Mode)>& run, bool exact, const std::string& what,
                          int64_t hot) {
    const auto ref = run(Mode::F16), whole = run(Mode::Whole), split = run(Mode::Split);
    check(same_bits(whole, split), (what + ": split equals whole").c_str(), hot);
    if (exact) {
        check(same_bits(ref, whole), (what + ": int8 equals F16 of the same values").c_str(), hot);
    } else {
        check(max_diff(ref, whole) < 2e-3f, (what + ": int8 within half rounding of F16").c_str(), hot);
    }
}

}  // namespace tona::cuda::kvtest
