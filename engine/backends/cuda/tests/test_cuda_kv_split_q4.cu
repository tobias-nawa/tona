// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// KV cache split by position for the Coder (qwen4exp): the sparse-cell attention of the QSA layers must give the bits
// it gives on the cache that sits whole in VRAM, on the dense path (all cells) and on the sparse path (picked cells),
// with the split point inside a tile. Needs the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_qsa_ops.h"
#include "backends/cuda/tests/kv_split_test_support.h"

namespace {

using namespace tona::cuda;
using namespace tona::cuda::kvtest;

struct Shape {
    int nh, nkv, hd;
};

struct Bufs {
    DevBuf po, pm, out;
};

void launch(const Shape& sh, bool prefill, int nb, kern::QsaSparseAttnArgs& a, Bufs& b) {
    if (sh.hd == 256 && prefill) {
        kern::k_qsa_sparse_prefill_256<256, 16><<<dim3(nb, sh.nkv), (sh.nh / sh.nkv) * 32, 0, nullptr>>>(a);
    } else if (sh.hd == 256) {
        kern::k_qsa_sparse_split_256<256, 16><<<dim3(a.splits, sh.nkv, nb), (sh.nh / sh.nkv) * 32, 0, nullptr>>>(a);
        kern::AttnDecodeArgs ca{
            nullptr, nullptr, nullptr, nullptr, b.po.as<float>(), b.pm.as<float>(), b.out.as<float>(),
            sh.nh,   sh.nkv,  sh.hd,   nb,      a.splits};
        kern::k_gqa_combine_256<<<dim3(sh.nh, nb), 256, 0, nullptr>>>(ca);
    } else {
        kern::k_qsa_sparse_gen<<<dim3(sh.nh, nb), 32, 0, nullptr>>>(a);
    }
}

// Decode (one position per row) or prefill (rows are consecutive positions) over `ctx` cells.
// sparse: the cells are a random pick of 700 of them, the dense path reads all
void sparse_attn_case(const Shape& sh, int64_t ctx, int64_t hot, bool prefill, bool sparse) {
    const int nb = prefill ? 40 : 3;
    const size_t cell = static_cast<size_t>(sh.nkv) * sh.hd * sizeof(__half);
    const auto k = random_half(static_cast<size_t>(ctx) * sh.nkv * sh.hd), v = random_half(k.size());
    KvPair kp, vp;
    kp.make(ctx, hot, cell, &k);
    vp.make(ctx, hot, cell, &v);
    const DevBuf q = upload_f(random_float(static_cast<size_t>(nb) * sh.nh * sh.hd));
    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(ctx - nb);
    sp.nb = nb;
    DevBuf step(sizeof(sp));
    cuda_check(cudaMemcpy(step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice), "step");
    const int max_cells = 700;
    std::vector<int32_t> cells(static_cast<size_t>(nb) * max_cells), n_cells(nb, max_cells);
    for (auto& c : cells) c = static_cast<int32_t>(rng() % static_cast<uint32_t>(ctx - nb));
    DevBuf dcells(cells.size() * sizeof(int32_t)), dn(nb * sizeof(int32_t));
    cuda_check(cudaMemcpy(dcells.raw(), cells.data(), cells.size() * 4, cudaMemcpyHostToDevice), "cells");
    cuda_check(cudaMemcpy(dn.raw(), n_cells.data(), nb * 4, cudaMemcpyHostToDevice), "n");
    const int splits = kern::qsa_splits();
    const size_t out_n = static_cast<size_t>(nb) * sh.nh * sh.hd;
    std::vector<float> ref, got;
    for (const bool split : {false, true}) {
        Bufs bufs{DevBuf(static_cast<size_t>(nb) * sh.nh * splits * sh.hd * sizeof(float)),
                  DevBuf(static_cast<size_t>(nb) * sh.nh * splits * 2 * sizeof(float)), DevBuf(out_n * sizeof(float))};
        // blk 1 and top_k 0 make every row sparse; blk 64 and a huge top_k make every row dense
        kern::QsaSparseAttnArgs a{q.as<float>(),
                                  split ? kp.hot.as<__half>() : kp.flat.as<__half>(),
                                  split ? vp.hot.as<__half>() : vp.flat.as<__half>(),
                                  dcells.as<int32_t>(),
                                  dn.as<int32_t>(),
                                  step.as<kern::StepParams>(),
                                  prefill ? nullptr : bufs.po.as<float>(),
                                  prefill ? nullptr : bufs.pm.as<float>(),
                                  bufs.out.as<float>(),
                                  sh.nh,
                                  sh.nkv,
                                  sh.hd,
                                  max_cells,
                                  sparse ? 1 : 64,
                                  sparse ? 0 : (1 << 30)};
        if (split) {
            a.kv_k_cold = kp.cold.dev_as<__half>();
            a.kv_v_cold = vp.cold.dev_as<__half>();
            a.kv_hot = hot;
        }
        launch(sh, prefill, nb, a, bufs);
        cuda_check(cudaDeviceSynchronize(), "q4 attention");
        (split ? got : ref) = download_f(bufs.out, out_n);
    }
    check(std::memcmp(ref.data(), got.data(), out_n * sizeof(float)) == 0, "q4 sparse-cell attention", hot);
}

}  // namespace

int main() {
    // The Coder has head dim 256; the general kernel serves the small synthetic models
    for (const int64_t hot : {int64_t{37}, int64_t{1000}, int64_t{1024}, int64_t{4093}}) {
        for (const bool sparse : {false, true}) {
            sparse_attn_case({16, 2, 256}, 4200, hot, false, sparse);
            sparse_attn_case({16, 2, 256}, 4200, hot, true, sparse);
            sparse_attn_case({16, 2, 256}, hot + 45, hot, false, sparse);
            sparse_attn_case({8, 2, 64}, 4200, hot, false, sparse);
        }
    }
    std::printf(g_failed == 0 ? "kv split q4: ok\n" : "kv split q4: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
