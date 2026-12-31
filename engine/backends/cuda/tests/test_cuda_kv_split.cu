// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// KV cache split by position (kernels/kv_split.h): every kernel that reads or writes the cache must give the bits it
// gives on the cache that sits whole in VRAM, with the split point inside a tile of the kernel and with prompts that
// cross it. The cold part is mapped pinned host memory, read in place over PCIe. Needs the GPU, no model file.
// Ornith (head dim 256) and Bolt (head dim 128, two KV heads per layer here); the Coder follows in its own section.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/flash_attn_tc.h"
#include "backends/cuda/kernels/nh_fattn_128.h"
#include "backends/cuda/kernels/nh_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/tests/kv_split_test_support.h"

namespace {

using namespace tona::cuda;
using namespace tona::cuda::kvtest;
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

// Bolt: head dim 128, decode with the fixed-split kernel, prefill with the 128 tensor-core kernel, plain K/V store
constexpr int kBNh = 32, kBNkv = 2, kBHd = 128;

void bolt_decode_case(int64_t ctx, int64_t hot) {
    const size_t cell = static_cast<size_t>(kBNkv) * kBHd * sizeof(__half);
    const auto k = random_half(static_cast<size_t>(ctx) * kBNkv * kBHd), v = random_half(k.size());
    KvPair kp, vp;
    kp.make(ctx, hot, cell, &k);
    vp.make(ctx, hot, cell, &v);
    const int nb = 3;
    const DevBuf q = upload_f(random_float(static_cast<size_t>(nb) * kBNh * kBHd));
    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(ctx - nb);
    sp.nb = nb;
    DevBuf step(sizeof(sp));
    cuda_check(cudaMemcpy(step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice), "step");
    const int splits = kern::attn_splits();
    const size_t out_n = static_cast<size_t>(nb) * kBNh * kBHd;
    for (const bool plain : {false, true}) {
        std::vector<float> ref, got;
        for (const bool split : {false, true}) {
            DevBuf po(static_cast<size_t>(nb) * kBNh * splits * kBHd * sizeof(float));
            DevBuf pm(static_cast<size_t>(nb) * kBNh * splits * 2 * sizeof(float));
            DevBuf out(out_n * sizeof(float));
            kern::AttnDecodeArgs a{q.as<float>(),
                                   split ? kp.hot.as<__half>() : kp.flat.as<__half>(),
                                   split ? vp.hot.as<__half>() : vp.flat.as<__half>(),
                                   step.as<kern::StepParams>(),
                                   po.as<float>(),
                                   pm.as<float>(),
                                   out.as<float>(),
                                   kBNh,
                                   kBNkv,
                                   kBHd,
                                   nb};
            if (split) {
                a.kv_k_cold = kp.cold.dev_as<__half>();
                a.kv_v_cold = vp.cold.dev_as<__half>();
                a.kv_hot = hot;
            }
            if (plain) {
                kern::k_gqa_plain_gen<<<dim3(kBNh, nb), 32, 0, nullptr>>>(a);
            } else {
                kern::k_gqa_split_128<16><<<dim3(a.splits, kBNkv, nb), (kBNh / kBNkv) * 32, 0, nullptr>>>(a);
                kern::k_gqa_combine_128<<<dim3(kBNh, nb), 128, 0, nullptr>>>(a);
            }
            cuda_check(cudaDeviceSynchronize(), "bolt decode");
            (split ? got : ref) = download_f(out, out_n);
        }
        check(std::memcmp(ref.data(), got.data(), out_n * sizeof(float)) == 0,
              plain ? "bolt decode plain" : "bolt decode split-K", hot);
    }
}

void bolt_prefill_and_store_case(int64_t pos0, int n_tok, int64_t hot) {
    const int64_t ctx = pos0 + n_tok;
    const size_t cell = static_cast<size_t>(kBNkv) * kBHd * sizeof(__half);
    // store: tokens pos0 .. ctx - 1 from float rows into both caches
    KvPair wk, wv;
    wk.make(ctx, hot, cell, nullptr);
    wv.make(ctx, hot, cell, nullptr);
    const DevBuf kin = upload_f(random_float(static_cast<size_t>(n_tok) * kBNkv * kBHd));
    const DevBuf vin = upload_f(random_float(static_cast<size_t>(n_tok) * kBNkv * kBHd));
    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos0);
    sp.nb = n_tok;
    DevBuf step(sizeof(sp));
    cuda_check(cudaMemcpy(step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice), "step");
    for (const bool split : {false, true}) {
        kern::KvStorePlainArgs a{kin.as<float>(),
                                 vin.as<float>(),
                                 split ? wk.hot.as<__half>() : wk.flat.as<__half>(),
                                 split ? wv.hot.as<__half>() : wv.flat.as<__half>(),
                                 step.as<kern::StepParams>(),
                                 kBNkv,
                                 kBHd};
        if (split) {
            a.kv_k_cold = wk.cold.dev_as<__half>();
            a.kv_v_cold = wv.cold.dev_as<__half>();
            a.kv_hot = hot;
        }
        kern::k_kv_store_plain<<<dim3(kBNkv, n_tok), 128, 0, nullptr>>>(a);
        cuda_check(cudaDeviceSynchronize(), "bolt store");
    }
    for (const KvPair* p : {&wk, &wv}) {
        std::vector<uint8_t> flat(static_cast<size_t>(ctx) * cell);
        cuda_check(cudaMemcpy(flat.data(), p->flat.raw(), flat.size(), cudaMemcpyDeviceToHost), "flat back");
        check(flat == p->joined(ctx), "bolt store", hot);
    }
    // prefill attention over random caches
    const auto k = random_half(static_cast<size_t>(ctx) * kBNkv * kBHd), v = random_half(k.size());
    KvPair kp, vp;
    kp.make(ctx, hot, cell, &k);
    vp.make(ctx, hot, cell, &v);
    const DevBuf q = upload_f(random_float(static_cast<size_t>(n_tok) * kBNh * kBHd));
    const size_t out_n = static_cast<size_t>(n_tok) * kBNh * kBHd;
    std::vector<float> ref, got;
    for (const bool split : {false, true}) {
        DevBuf out(out_n * sizeof(float));
        kern::AttnPrefillArgs a{q.as<float>(),
                                split ? kp.hot.as<__half>() : kp.flat.as<__half>(),
                                split ? vp.hot.as<__half>() : vp.flat.as<__half>(),
                                out.as<float>(),
                                kBNh,
                                kBNkv,
                                kBHd,
                                static_cast<int>(pos0),
                                n_tok};
        if (split) {
            a.kv_k_cold = kp.cold.dev_as<__half>();
            a.kv_v_cold = vp.cold.dev_as<__half>();
            a.kv_hot = hot;
        }
        kern::launch_gqa_prefill_tc_128(a, nullptr);
        cuda_check(cudaDeviceSynchronize(), "bolt prefill");
        (split ? got : ref) = download_f(out, out_n);
    }
    check(std::memcmp(ref.data(), got.data(), out_n * sizeof(float)) == 0, "bolt prefill tensor-core", hot);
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
        bolt_decode_case(4200, hot);
        bolt_decode_case(hot + 5, hot);
        bolt_prefill_and_store_case(900, 300, hot);
        bolt_prefill_and_store_case(hot - 3, 8, hot);
    }
    decode_case(2048, 2048);  // nothing cold: the split path reads the VRAM part only
    std::printf(g_failed == 0 ? "kv split: ok\n" : "kv split: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
