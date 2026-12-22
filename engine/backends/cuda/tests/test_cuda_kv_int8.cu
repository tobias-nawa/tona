// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// int8 KV rows (models/kv_int8.h) in the attention kernels of the three CUDA models, against the CPU oracle's rounding:
// every read path (decode at several widths, prefill with and without tensor cores, the general head-dim path,
// the sparse-cell path of the Coder) on a cache that is whole and on one that is split between VRAM and pinned RAM,
// and the two write kernels. Needs the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/flash_attn_tc.h"
#include "backends/cuda/kernels/nh_fattn_128.h"
#include "backends/cuda/kernels/nh_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/kernels/q4_qsa_attn.h"
#include "backends/cuda/tests/kv_int8_test_support.h"

namespace {

using namespace tona::cuda;
using namespace tona::cuda::kvtest;

struct Shape {
    int nh, nkv, hd;
};

DevBuf step_params(int64_t pos, int nb) {
    kern::StepParams sp{};
    sp.pos = static_cast<int32_t>(pos);
    sp.nb = nb;
    DevBuf step(sizeof(sp));
    cuda_check(cudaMemcpy(step.raw(), &sp, sizeof(sp), cudaMemcpyHostToDevice), "step");
    return step;
}

// Decode attention over `ctx` cells; head dim 256 takes the split-K kernel, others the general one
void decode_case(const Shape& sh, int64_t ctx, int64_t hot, int nb) {
    Int8Cache c;
    c.make(sh.nkv, sh.hd, ctx, hot);
    const DevBuf q = upload_f(random_float(static_cast<size_t>(nb) * sh.nh * sh.hd));
    const DevBuf step = step_params(ctx - nb, nb);
    const size_t out_n = static_cast<size_t>(nb) * sh.nh * sh.hd;
    const int splits = kern::attn_splits();
    auto run = [&](Mode m) {
        DevBuf po(static_cast<size_t>(nb) * sh.nh * splits * sh.hd * sizeof(float));
        DevBuf pm(static_cast<size_t>(nb) * sh.nh * splits * 2 * sizeof(float));
        DevBuf out(out_n * sizeof(float));
        kern::AttnDecodeArgs a{q.as<float>(),
                               nullptr,
                               nullptr,
                               step.as<kern::StepParams>(),
                               po.as<float>(),
                               pm.as<float>(),
                               out.as<float>(),
                               sh.nh,
                               sh.nkv,
                               sh.hd,
                               nb};
        c.bind(a, m);
        kern::launch_gqa_decode(a, nullptr);
        cuda_check(cudaDeviceSynchronize(), "decode");
        return download_f(out, out_n);
    };
    const std::string what = "decode hd" + std::to_string(sh.hd) + " nb" + std::to_string(nb);
    compare_modes(run, sh.hd == 256, what, hot);
}

// Bolt: head dim 128, the split-K kernel (halves path) and the plain one (floats path)
void bolt_decode_case(int64_t ctx, int64_t hot) {
    const Shape sh{32, 2, 128};
    const int nb = 3;
    Int8Cache c;
    c.make(sh.nkv, sh.hd, ctx, hot);
    const DevBuf q = upload_f(random_float(static_cast<size_t>(nb) * sh.nh * sh.hd));
    const DevBuf step = step_params(ctx - nb, nb);
    const size_t out_n = static_cast<size_t>(nb) * sh.nh * sh.hd;
    const int splits = kern::attn_splits();
    for (const bool plain : {false, true}) {
        auto run = [&](Mode m) {
            DevBuf po(static_cast<size_t>(nb) * sh.nh * splits * sh.hd * sizeof(float));
            DevBuf pm(static_cast<size_t>(nb) * sh.nh * splits * 2 * sizeof(float));
            DevBuf out(out_n * sizeof(float));
            kern::AttnDecodeArgs a{q.as<float>(),
                                   nullptr,
                                   nullptr,
                                   step.as<kern::StepParams>(),
                                   po.as<float>(),
                                   pm.as<float>(),
                                   out.as<float>(),
                                   sh.nh,
                                   sh.nkv,
                                   sh.hd,
                                   nb};
            c.bind(a, m);
            if (plain) {
                kern::k_gqa_plain_gen<<<dim3(sh.nh, nb), 32, 0, nullptr>>>(a);
            } else {
                kern::k_gqa_split_128<16><<<dim3(a.splits, sh.nkv, nb), (sh.nh / sh.nkv) * 32, 0, nullptr>>>(a);
                kern::k_gqa_combine_128<<<dim3(sh.nh, nb), 128, 0, nullptr>>>(a);
            }
            cuda_check(cudaDeviceSynchronize(), "bolt decode");
            return download_f(out, out_n);
        };
        compare_modes(run, !plain, plain ? "bolt decode plain" : "bolt decode split-K", hot);
    }
}

enum class Pf { Tc256, Plain256, Tc128 };

// Prefill attention: n_tok tokens from pos0 on
void prefill_case(Pf kind, int64_t pos0, int n_tok, int64_t hot) {
    const Shape sh = kind == Pf::Tc128 ? Shape{32, 2, 128} : Shape{16, 2, 256};
    const int64_t ctx = pos0 + n_tok;
    Int8Cache c;
    c.make(sh.nkv, sh.hd, ctx, hot);
    const DevBuf q = upload_f(random_float(static_cast<size_t>(n_tok) * sh.nh * sh.hd));
    const size_t out_n = static_cast<size_t>(n_tok) * sh.nh * sh.hd;
    auto run = [&](Mode m) {
        DevBuf out(out_n * sizeof(float));
        kern::AttnPrefillArgs a{q.as<float>(),          nullptr, nullptr, out.as<float>(), sh.nh, sh.nkv, sh.hd,
                                static_cast<int>(pos0), n_tok};
        c.bind(a, m);
        if (kind == Pf::Tc256) {
            kern::launch_gqa_prefill_tc_256(a, nullptr);
        } else if (kind == Pf::Tc128) {
            kern::launch_gqa_prefill_tc_128(a, nullptr);
        } else {
            kern::k_gqa_prefill_256<16><<<dim3(n_tok, sh.nkv), (sh.nh / sh.nkv) * 32, 0, nullptr>>>(a);
        }
        cuda_check(cudaDeviceSynchronize(), "prefill");
        return download_f(out, out_n);
    };
    const char* names[] = {"prefill tensor-core 256", "prefill plain 256", "prefill tensor-core 128"};
    compare_modes(run, true, names[static_cast<int>(kind)], hot);
}

struct QsaBufs {
    DevBuf po, pm, out;
};

void qsa_launch(const Shape& sh, bool prefill, int nb, kern::QsaSparseAttnArgs& a, QsaBufs& b) {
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

// The Coder's sparse-cell attention, decode or prefill, sparse (700 picked cells) or dense
void qsa_case(const Shape& sh, int64_t ctx, int64_t hot, bool prefill, bool sparse) {
    const int nb = prefill ? 40 : 3;
    Int8Cache c;
    c.make(sh.nkv, sh.hd, ctx, hot);
    const DevBuf q = upload_f(random_float(static_cast<size_t>(nb) * sh.nh * sh.hd));
    const DevBuf step = step_params(ctx - nb, nb);
    const int max_cells = 700;
    std::vector<int32_t> cells(static_cast<size_t>(nb) * max_cells), n_cells(nb, max_cells);
    for (auto& v : cells) v = static_cast<int32_t>(rng() % static_cast<uint32_t>(ctx - nb));
    DevBuf dcells(cells.size() * sizeof(int32_t)), dn(nb * sizeof(int32_t));
    cuda_check(cudaMemcpy(dcells.raw(), cells.data(), cells.size() * 4, cudaMemcpyHostToDevice), "cells");
    cuda_check(cudaMemcpy(dn.raw(), n_cells.data(), nb * 4, cudaMemcpyHostToDevice), "n");
    const size_t out_n = static_cast<size_t>(nb) * sh.nh * sh.hd;
    const int splits = kern::qsa_splits();
    auto run = [&](Mode m) {
        QsaBufs b{DevBuf(static_cast<size_t>(nb) * sh.nh * splits * sh.hd * sizeof(float)),
                  DevBuf(static_cast<size_t>(nb) * sh.nh * splits * 2 * sizeof(float)), DevBuf(out_n * sizeof(float))};
        kern::QsaSparseAttnArgs a{q.as<float>(),
                                  nullptr,
                                  nullptr,
                                  dcells.as<int32_t>(),
                                  dn.as<int32_t>(),
                                  step.as<kern::StepParams>(),
                                  prefill ? nullptr : b.po.as<float>(),
                                  prefill ? nullptr : b.pm.as<float>(),
                                  b.out.as<float>(),
                                  sh.nh,
                                  sh.nkv,
                                  sh.hd,
                                  max_cells,
                                  sparse ? 1 : 64,
                                  sparse ? 0 : (1 << 30)};
        c.bind(a, m);
        qsa_launch(sh, prefill, nb, a, b);
        cuda_check(cudaDeviceSynchronize(), "qsa");
        return download_f(b.out, out_n);
    };
    compare_modes(run, sh.hd == 256,
                  std::string("qsa ") + (prefill ? "prefill " : "decode ") + (sparse ? "sparse" : "dense"), hot);
}

// The device rounding of models/kv_int8.h against the host's on ties and near ties: Inkling, Ministral and the three
// models of this build write their rows through the same function, so a tie that rounds differently shows here.
__global__ void k_quantize_ties(const float* x, float scale, int8_t* q, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q[i] = tona::kv8::quantize(x[i], scale);
}

void tie_case() {
    std::vector<float> x;
    for (int k = -254; k <= 254; k++) {
        const float t = 0.5f * static_cast<float>(k);  // exact halves: -127.0 .. 127.0 and the ties between
        x.push_back(t);
        x.push_back(std::nextafter(t, 1e9f));
        x.push_back(std::nextafter(t, -1e9f));
    }
    const int n = static_cast<int>(x.size());
    DevBuf dx(x.size() * sizeof(float)), dq(x.size());
    cuda_check(cudaMemcpy(dx.raw(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "ties in");
    k_quantize_ties<<<(n + 127) / 128, 128>>>(static_cast<const float*>(dx.raw()), 1.0f, static_cast<int8_t*>(dq.raw()),
                                              n);
    cuda_check(cudaDeviceSynchronize(), "ties");
    std::vector<int8_t> q(x.size());
    cuda_check(cudaMemcpy(q.data(), dq.raw(), q.size(), cudaMemcpyDeviceToHost), "ties out");
    int wrong = 0;
    for (size_t i = 0; i < x.size(); i++) wrong += q[i] != tona::kv8::quantize(x[i], 1.0f);
    if (wrong != 0) {
        std::printf("FAIL ties: %d of %d values round differently on the device\n", wrong, n);
        g_failed++;
    }
}

}  // namespace

int main() {
    tie_case();
    for (const int64_t hot : {int64_t{37}, int64_t{1000}, int64_t{1024}, int64_t{4093}}) {
        for (const int nb : {1, 4}) decode_case({16, 2, 256}, 4200, hot, nb);
        decode_case({16, 2, 256}, hot + 5, hot, 1);
        decode_case({8, 2, 64}, 4200, hot, 1);  // the general kernel of the small models
        bolt_decode_case(4200, hot);
        for (const Pf k : {Pf::Tc256, Pf::Plain256, Pf::Tc128}) {
            prefill_case(k, 900, 300, hot);
            prefill_case(k, 0, 600, hot);
        }
        for (const bool sparse : {false, true}) {
            qsa_case({16, 2, 256}, 4200, hot, false, sparse);
            qsa_case({16, 2, 256}, 4200, hot, true, sparse);
            qsa_case({8, 2, 64}, 4200, hot, false, sparse);
        }
    }
    decode_case({16, 2, 256}, 2048, 2048, 1);  // nothing cold
    std::printf(g_failed == 0 ? "kv int8: ok\n" : "kv int8: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
