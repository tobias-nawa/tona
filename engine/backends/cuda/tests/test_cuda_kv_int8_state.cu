// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// int8 KV rows in the sequence state of the three CUDA models: the stash (host snapshot) and unstash of a cache that is
// split between VRAM and pinned RAM, that grew past its first allocation, and that is copied into another sequence.
// The snapshot of an int8 cache must be the same bytes whatever the split point, and a layout of the other format
// must refuse it. Needs the GPU, no model file.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "backends/cuda/models/nemotron_h/nh_seq.h"
#include "backends/cuda/models/qwen4exp/q4_seq.h"
#include "backends/cuda/seq.h"
#include "backends/cuda/tests/kv_int8_test_support.h"

namespace {

using namespace tona::cuda;
using namespace tona::cuda::kvtest;

constexpr int64_t kCtx = 20000;  // past the first allocation of the VRAM part (16,384 cells)
constexpr int kLayers = 2, kNkv = 2;

// Row-aligned fill of every layer: the oracle rows, VRAM part and host part
template <class S>
void fill(S& s, const std::vector<uint8_t>& rows, size_t row8) {
    const size_t hot_bytes = static_cast<size_t>(std::min<int64_t>(kCtx, s.kv_hot)) * row8;
    for (size_t i = 0; i < s.kv_k.size(); ++i) {
        cuda_check(cudaMemcpy(s.kv_k[i].raw(), rows.data(), hot_bytes, cudaMemcpyHostToDevice), "fill hot");
        if (rows.size() > hot_bytes)
            std::memcpy(s.kv_k_cold[i].template as<uint8_t>(), rows.data() + hot_bytes, rows.size() - hot_bytes);
    }
}

template <class S>
std::vector<uint8_t> layer_bytes(const S& s, size_t layer, size_t row8) {
    std::vector<uint8_t> out(static_cast<size_t>(kCtx) * row8);
    const size_t hot_bytes = static_cast<size_t>(std::min<int64_t>(kCtx, s.kv_hot)) * row8;
    cuda_check(cudaMemcpy(out.data(), s.kv_k[layer].raw(), hot_bytes, cudaMemcpyDeviceToHost), "read hot");
    if (out.size() > hot_bytes)
        std::memcpy(out.data() + hot_bytes, s.kv_k_cold[layer].template as<uint8_t>(), out.size() - hot_bytes);
    return out;
}

template <class S>
bool layers_equal(const S& s, const std::vector<uint8_t>& rows, size_t row8) {
    for (size_t i = 0; i < s.kv_k.size(); ++i)
        if (layer_bytes(s, i, row8) != rows) return false;
    return true;
}

std::vector<uint8_t> oracle_rows(int hd) {
    Int8Cache c;
    c.make(kNkv, hd, kCtx, kCtx);
    return c.oracle;
}

// One model's state behind the four operations of the test
template <class S>
struct Hooks {
    std::function<S(int64_t hot)> make;
    std::function<void(const S&, tona::backend::HostSnap&)> stash;
    std::function<void(S&, const tona::backend::HostSnap&)> unstash;
    std::function<bool(const tona::backend::HostSnap&)> fits;  // the own layout accepts it, the other format refuses
};

template <class S>
void roundtrip(const char* name, int64_t hot, size_t row8, const std::vector<uint8_t>& rows, const Hooks<S>& hk) {
    const auto& make = hk.make;
    const auto& stash = hk.stash;
    const auto& unstash = hk.unstash;
    const auto& fits = hk.fits;
    S a = make(hot);
    fill(a, rows, row8);
    a.has_saved = true;
    a.snap_pos = kCtx;
    a.snap_tokens.assign(static_cast<size_t>(kCtx), 1);
    tona::backend::HostSnap snap;
    stash(a, snap);
    check(snap.kv.size() == static_cast<size_t>(kCtx) * row8 * kLayers, (std::string(name) + ": snapshot size").c_str(),
          hot);
    check(fits(snap), (std::string(name) + ": own layout accepts the snapshot").c_str(), hot);
    // The snapshot does not depend on where the cache is split
    S whole = make(INT64_MAX);
    fill(whole, rows, row8);
    whole.has_saved = true;
    whole.snap_pos = kCtx;
    whole.snap_tokens = a.snap_tokens;
    tona::backend::HostSnap snap_whole;
    stash(whole, snap_whole);
    check(snap_whole.kv == snap.kv, (std::string(name) + ": snapshot bytes do not depend on the split").c_str(), hot);
    // Copy into another sequence
    S b = make(hot);
    unstash(b, snap);
    check(layers_equal(b, rows, row8), (std::string(name) + ": restored cache equals the original").c_str(), hot);
}

void ornith(int64_t hot) {
    const size_t row8 = static_cast<size_t>(tona::kv8::row_bytes(kNkv, 256));
    const auto rows = oracle_rows(256);
    tona::Qwen35Hparams h{};
    SeqLayout l;
    l.n_attn = kLayers;
    l.kv_half_one = static_cast<size_t>(kNkv) * 256 * 2;
    l.kv_row8 = static_cast<int>(row8);
    SeqLayout f16 = l;
    f16.kv_row8 = 0;
    auto make = [&](int64_t at) {
        l.kv_hot = at;
        SeqState s = make_seq(h, l, kCtx, nullptr);
        ensure_seq_kv(s, l, kCtx, kCtx, nullptr);
        return s;
    };
    roundtrip<SeqState>(
        "ornith", hot, row8, rows,
        Hooks<SeqState>{
            make, [&](const SeqState& s, tona::backend::HostSnap& o) { stash_seq(s, l, o, nullptr); },
            [&](SeqState& s, const tona::backend::HostSnap& in) { unstash_seq(s, l, in, {kCtx, {}}, nullptr); },
            [&](const tona::backend::HostSnap& sn) {
                return snap_fits_seq(l, sn, {kCtx, {}}) && !snap_fits_seq(f16, sn, {kCtx, {}});
            }});
}

void bolt(int64_t hot) {
    const size_t row8 = static_cast<size_t>(tona::kv8::row_bytes(kNkv, 128));
    const auto rows = oracle_rows(128);
    tona::NemotronHparams h{};
    NhSeqLayout l;
    l.n_attn = kLayers;
    l.attn_kv = {kNkv, kNkv};
    l.kv_row8 = {static_cast<int>(row8), static_cast<int>(row8)};
    l.kv_k_cell = {row8, row8};
    l.kv_v_cell = {0, 0};
    l.kv_row_bytes = 2 * row8;
    NhSeqLayout f16 = l;
    f16.kv_row8 = {0, 0};
    f16.kv_k_cell = {static_cast<size_t>(kNkv) * 128 * 2, static_cast<size_t>(kNkv) * 128 * 2};
    f16.kv_v_cell = f16.kv_k_cell;
    f16.kv_row_bytes = 2 * (f16.kv_k_cell[0] + f16.kv_v_cell[0]);
    auto make = [&](int64_t at) {
        l.kv_hot = at;
        NhSeqState s = make_nh_seq(h, l, kCtx, nullptr);
        ensure_nh_seq_kv(s, l, kCtx, kCtx, nullptr);
        return s;
    };
    roundtrip<NhSeqState>(
        "bolt", hot, row8, rows,
        Hooks<NhSeqState>{
            make, [&](const NhSeqState& s, tona::backend::HostSnap& o) { stash_nh_seq(s, h, l, o, nullptr); },
            [&](NhSeqState& s, const tona::backend::HostSnap& in) { unstash_nh_seq(s, h, l, in, kCtx, nullptr); },
            [&](const tona::backend::HostSnap& sn) {
                return snap_fits_nh_seq(h, l, sn, kCtx) && !snap_fits_nh_seq(h, f16, sn, kCtx);
            }});
}

void coder(int64_t hot) {
    const size_t row8 = static_cast<size_t>(tona::kv8::row_bytes(kNkv, 256));
    const auto rows = oracle_rows(256);
    tona::Hparams h{};
    h.idx_block = 64;
    h.idx_dim = 32;
    Q4SeqLayout l;
    l.n_qsa = kLayers;
    l.kv_half_one = static_cast<size_t>(kNkv) * 256 * 2;
    l.kv_row8 = static_cast<int>(row8);
    Q4SeqLayout f16 = l;
    f16.kv_row8 = 0;
    auto make = [&](int64_t at) {
        l.kv_hot = at;
        Q4SeqState s = make_q4_seq(h, l, kCtx, nullptr);
        ensure_q4_seq_kv(s, l, kCtx, kCtx, nullptr);
        return s;
    };
    roundtrip<Q4SeqState>(
        "coder", hot, row8, rows,
        Hooks<Q4SeqState>{
            make, [&](const Q4SeqState& s, tona::backend::HostSnap& o) { stash_q4_seq(s, h, l, o, nullptr); },
            [&](Q4SeqState& s, const tona::backend::HostSnap& in) { unstash_q4_seq(s, h, l, in, {kCtx, {}}, nullptr); },
            [&](const tona::backend::HostSnap& sn) {
                return snap_fits_q4_seq(h, l, sn, {kCtx, {}}) && !snap_fits_q4_seq(h, f16, sn, {kCtx, {}});
            }});
}

}  // namespace

int main() {
    for (const int64_t hot : {int64_t{37}, int64_t{16384}, int64_t{18000}}) {
        ornith(hot);
        bolt(hot);
        coder(hot);
    }
    std::printf(g_failed == 0 ? "kv int8 state: ok\n" : "kv int8 state: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
