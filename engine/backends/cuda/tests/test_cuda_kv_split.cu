// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// KV cache split by position (kernels/kv_split.h): every kernel that reads or writes the cache must give the bits it
// gives on the cache that sits whole in VRAM, with the split point inside a tile of the kernel and with prompts that
// cross it. The cold part is mapped pinned host memory, read in place over PCIe. Needs the GPU, no model file.
// The cases of Ornith (head dim 256) first; Bolt and the Coder follow in their own sections.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/flash_attn_tc.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(11);
int g_failed = 0;

void check(bool ok, const char* what, int64_t hot) {
    if (ok) return;
    std::printf("FAIL %s (hot %lld)\n", what, static_cast<long long>(hot));
    ++g_failed;
}

std::vector<__half> random_half(size_t n) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half(d(rng));
    return v;
}

std::vector<float> random_float(size_t n) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// One K or V tensor of a layer: the whole cache in VRAM, and the same cells split at `hot`
struct KvPair {
    DevBuf flat, hot;
    PinnedBuf cold;
    int64_t hot_cells = 0;
    size_t cell_bytes = 0;

    void make(int64_t ctx, int64_t hot_at, size_t cell, const std::vector<__half>* fill) {
        hot_cells = hot_at;
        cell_bytes = cell;
        flat.alloc(static_cast<size_t>(ctx) * cell);
        hot.alloc(std::max<size_t>(static_cast<size_t>(hot_at) * cell, 16));
        cold.alloc_mapped(std::max<size_t>(static_cast<size_t>(ctx - hot_at) * cell, 16));
        cuda_check(cudaMemset(flat.raw(), 0, flat.bytes()), "zero flat");
        cuda_check(cudaMemset(hot.raw(), 0, hot.bytes()), "zero hot");
        std::memset(cold.as<uint8_t>(), 0, cold.bytes());
        if (fill) load(*fill);
    }
    void load(const std::vector<__half>& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(v.data());
        cuda_check(cudaMemcpy(flat.raw(), p, v.size() * sizeof(__half), cudaMemcpyHostToDevice), "flat");
        cuda_check(cudaMemcpy(hot.raw(), p, static_cast<size_t>(hot_cells) * cell_bytes, cudaMemcpyHostToDevice),
                   "hot");
        std::memcpy(cold.as<uint8_t>(), p + static_cast<size_t>(hot_cells) * cell_bytes,
                    v.size() * sizeof(__half) - static_cast<size_t>(hot_cells) * cell_bytes);
    }
    // The cache as one array again: VRAM part first, then the host part
    std::vector<uint8_t> joined(int64_t ctx) const {
        std::vector<uint8_t> out(static_cast<size_t>(ctx) * cell_bytes);
        cuda_check(
            cudaMemcpy(out.data(), hot.raw(), static_cast<size_t>(hot_cells) * cell_bytes, cudaMemcpyDeviceToHost),
            "join hot");
        std::memcpy(out.data() + static_cast<size_t>(hot_cells) * cell_bytes, cold.as<uint8_t>(),
                    out.size() - static_cast<size_t>(hot_cells) * cell_bytes);
        return out;
    }
};

std::vector<float> download_f(const DevBuf& b, size_t n) {
    std::vector<float> v(n);
    cuda_check(cudaMemcpy(v.data(), b.raw(), n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    return v;
}

DevBuf upload_f(const std::vector<float>& v) {
    DevBuf b(v.size() * sizeof(float));
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    return b;
}

constexpr int kNh = 16, kNkv = 2, kHd = 256;

// Decode attention of Ornith at pass widths 1 and 4 over `ctx` cells, the split point at `hot`
void decode_case(int64_t ctx, int64_t hot) {
    const size_t cell = static_cast<size_t>(kNkv) * kHd * sizeof(__half);
    const auto k = random_half(static_cast<size_t>(ctx) * kNkv * kHd), v = random_half(k.size());
    KvPair kp, vp;
    kp.make(ctx, hot, cell, &k);
    vp.make(ctx, hot, cell, &v);
    for (const int nb : {1, 4}) {
        const DevBuf q = upload_f(random_float(static_cast<size_t>(nb) * kNh * kHd));
        kern::StepParams sp{};
        sp.pos = static_cast<int32_t>(ctx - nb);
        sp.nb = nb;
        DevBuf step(sizeof(sp));
        cuda_check(cudaMemcpy(step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice), "step");
        const int splits = kern::attn_splits();
        const size_t out_n = static_cast<size_t>(nb) * kNh * kHd;
        std::vector<float> ref, got;
        for (const bool split : {false, true}) {
            DevBuf po(static_cast<size_t>(nb) * kNh * splits * kHd * sizeof(float));
            DevBuf pm(static_cast<size_t>(nb) * kNh * splits * 2 * sizeof(float));
            DevBuf out(out_n * sizeof(float));
            kern::AttnDecodeArgs a{q.as<float>(),
                                   split ? kp.hot.as<__half>() : kp.flat.as<__half>(),
                                   split ? vp.hot.as<__half>() : vp.flat.as<__half>(),
                                   step.as<kern::StepParams>(),
                                   po.as<float>(),
                                   pm.as<float>(),
                                   out.as<float>(),
                                   kNh,
                                   kNkv,
                                   kHd,
                                   nb};
            if (split) {
                a.kv_k_cold = kp.cold.dev_as<__half>();
                a.kv_v_cold = vp.cold.dev_as<__half>();
                a.kv_hot = hot;
            }
            kern::launch_gqa_decode(a, nullptr);
            cuda_check(cudaDeviceSynchronize(), "decode");
            (split ? got : ref) = download_f(out, out_n);
        }
        check(std::memcmp(ref.data(), got.data(), out_n * sizeof(float)) == 0, nb == 1 ? "decode nb=1" : "decode nb=4",
              hot);
    }
}

// Prefill attention of Ornith: n_tok tokens from pos0 on, flash kernel with tensor cores and the plain one
void prefill_case(int64_t pos0, int n_tok, int64_t hot) {
    const int64_t ctx = pos0 + n_tok;
    const size_t cell = static_cast<size_t>(kNkv) * kHd * sizeof(__half);
    const auto k = random_half(static_cast<size_t>(ctx) * kNkv * kHd), v = random_half(k.size());
    KvPair kp, vp;
    kp.make(ctx, hot, cell, &k);
    vp.make(ctx, hot, cell, &v);
    const DevBuf q = upload_f(random_float(static_cast<size_t>(n_tok) * kNh * kHd));
    const size_t out_n = static_cast<size_t>(n_tok) * kNh * kHd;
    for (const bool tc : {true, false}) {
        std::vector<float> ref, got;
        for (const bool split : {false, true}) {
            DevBuf out(out_n * sizeof(float));
            kern::AttnPrefillArgs a{q.as<float>(),
                                    split ? kp.hot.as<__half>() : kp.flat.as<__half>(),
                                    split ? vp.hot.as<__half>() : vp.flat.as<__half>(),
                                    out.as<float>(),
                                    kNh,
                                    kNkv,
                                    kHd,
                                    static_cast<int>(pos0),
                                    n_tok};
            if (split) {
                a.kv_k_cold = kp.cold.dev_as<__half>();
                a.kv_v_cold = vp.cold.dev_as<__half>();
                a.kv_hot = hot;
            }
            if (tc) {
                kern::launch_gqa_prefill_tc_256(a, nullptr);
            } else {
                kern::k_gqa_prefill_256<16><<<dim3(n_tok, kNkv), (kNh / kNkv) * 32, 0, nullptr>>>(a);
            }
            cuda_check(cudaDeviceSynchronize(), "prefill");
            (split ? got : ref) = download_f(out, out_n);
        }
        check(std::memcmp(ref.data(), got.data(), out_n * sizeof(float)) == 0,
              tc ? "prefill tensor-core" : "prefill plain", hot);
    }
}

// The write kernel: tokens pos0 .. pos0 + n_tok - 1 into a flat cache and into the split one
void write_case(int64_t pos0, int n_tok, int64_t hot) {
    const int64_t ctx = pos0 + n_tok;
    const size_t cell = static_cast<size_t>(kNkv) * kHd * sizeof(__half);
    KvPair kp, vp;
    kp.make(ctx, hot, cell, nullptr);
    vp.make(ctx, hot, cell, nullptr);
    const DevBuf kin = upload_f(random_float(static_cast<size_t>(n_tok) * kNkv * kHd));
    const DevBuf vin = upload_f(random_float(static_cast<size_t>(n_tok) * kNkv * kHd));
    std::vector<double> freq(32);
    for (size_t i = 0; i < freq.size(); ++i) freq[i] = 1.0 / (1.0 + static_cast<double>(i));
    DevBuf inv(freq.size() * sizeof(double));
    cuda_check(cudaMemcpy(inv.raw(), freq.data(), inv.bytes(), cudaMemcpyHostToDevice), "freq");
    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = n_tok;
    DevBuf step(sizeof(sp));
    cuda_check(cudaMemcpy(step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice), "step");
    for (const bool split : {false, true}) {
        kern::AttnPrepArgs a{nullptr,
                             kin.as<float>(),
                             vin.as<float>(),
                             nullptr,
                             nullptr,
                             inv.as<double>(),
                             step.as<kern::StepParams>(),
                             nullptr,
                             nullptr,
                             split ? kp.hot.as<__half>() : kp.flat.as<__half>(),
                             split ? vp.hot.as<__half>() : vp.flat.as<__half>(),
                             kNh,
                             kNkv,
                             kHd,
                             64,
                             1.0f,
                             1e-6f};
        if (split) {
            a.kv_k_cold = kp.cold.dev_as<__half>();
            a.kv_v_cold = vp.cold.dev_as<__half>();
            a.kv_hot = hot;
        }
        kern::k_attn_prep_kv<<<dim3(kNkv, n_tok), 256, 0, nullptr>>>(a);
        cuda_check(cudaDeviceSynchronize(), "write");
    }
    for (const KvPair* p : {&kp, &vp}) {
        std::vector<uint8_t> flat(static_cast<size_t>(ctx) * cell);
        cuda_check(cudaMemcpy(flat.data(), p->flat.raw(), flat.size(), cudaMemcpyDeviceToHost), "flat back");
        check(flat == p->joined(ctx), p == &kp ? "write K" : "write V", hot);
    }
}

}  // namespace

int main() {
    // Split points inside a tile of 16 cells (decode), of 32 (tensor-core prefill) and on tile edges
    for (const int64_t hot : {int64_t{37}, int64_t{1000}, int64_t{1024}, int64_t{4093}}) {
        decode_case(4200, hot);
        decode_case(hot + 5, hot);    // the context ends just past the split
        prefill_case(900, 300, hot);  // a prompt that starts below and ends above the split
        prefill_case(0, 600, hot);
        write_case(hot - 3, 8, hot);  // a chunk of tokens that crosses the split
        write_case(hot + 1, 4, hot);
    }
    decode_case(2048, 2048);  // nothing cold: the split path reads the VRAM part only
    std::printf(g_failed == 0 ? "kv split: ok\n" : "kv split: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
