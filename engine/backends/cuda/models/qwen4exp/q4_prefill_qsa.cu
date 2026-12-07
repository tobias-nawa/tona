// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Block scoring and top-k of the QSA indexer in the batched prefill
#include <algorithm>
#include <cstdio>
#include <vector>

#include "backends/cuda/kernels/q4_qsa_score.h"
#include "backends/cuda/models/qwen4exp/q4_prefill.h"
#include "base/env.h"

namespace tona::cuda {

namespace {

// TONA_CUDA_QSA_SCORE: 1 = tiled FP32 kernel (default), 0 = the per-token double kernel, 2 = check: run both and print
// how many tokens select a different block set (the double kernel's result stays in place)
int qsa_score_mode() { return env::integer("TONA_CUDA_QSA_SCORE", 1); }

void score_double(const kern::QsaScoreArgs& sa, int n_tok, int n_pool_max, cudaStream_t st) {
    kern::launch_qsa_score_blocks(sa, n_pool_max, n_tok, st);
    kern::k_qsa_topk_blocks<<<n_tok, 256, 0, st>>>(sa);
}

void score_tiled(const kern::QsaScoreArgs& sa, int n_tok, int n_pool_max, cudaStream_t st) {
    kern::k_qsa_score_tiled<<<dim3((n_pool_max + kern::kQsaTile - 1) / kern::kQsaTile,
                                   (n_tok + kern::kQsaTile - 1) / kern::kQsaTile),
                              256, 0, st>>>(sa, n_tok, n_pool_max);
    kern::k_qsa_topk_blocks<<<n_tok, 256, 0, st>>>(sa);
}

// The selected cells of every token, sorted, and their counts
void fetch_cells(const kern::QsaScoreArgs& sa, int n_tok, cudaStream_t st, std::vector<int32_t>& cells,
                 std::vector<int32_t>& n_cells) {
    cells.resize(static_cast<size_t>(n_tok) * sa.max_cells);
    n_cells.resize(static_cast<size_t>(n_tok));
    cuda_check(cudaMemcpyAsync(cells.data(), sa.cells, cells.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st),
               "qsa chk cells");
    cuda_check(
        cudaMemcpyAsync(n_cells.data(), sa.n_cells, n_cells.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st),
        "qsa chk n");
    cuda_check(cudaStreamSynchronize(st), "qsa chk sync");
    for (int t = 0; t < n_tok; ++t)
        std::sort(cells.begin() + static_cast<long>(t) * sa.max_cells,
                  cells.begin() + static_cast<long>(t) * sa.max_cells + n_cells[static_cast<size_t>(t)]);
}

void score_check(const kern::QsaScoreArgs& sa, int n_tok, int n_pool_max, cudaStream_t st) {
    std::vector<int32_t> ca, na, cb, nb;
    score_tiled(sa, n_tok, n_pool_max, st);
    fetch_cells(sa, n_tok, st, ca, na);
    score_double(sa, n_tok, n_pool_max, st);
    fetch_cells(sa, n_tok, st, cb, nb);
    int diff = 0;
    for (int t = 0; t < n_tok; ++t) {
        const size_t o = static_cast<size_t>(t) * sa.max_cells;
        if (na[static_cast<size_t>(t)] != nb[static_cast<size_t>(t)] ||
            !std::equal(ca.begin() + static_cast<long>(o),
                        ca.begin() + static_cast<long>(o) + na[static_cast<size_t>(t)],
                        cb.begin() + static_cast<long>(o)))
            ++diff;
    }
    std::fprintf(stderr, "QSACHK tokens %d differ %d\n", n_tok, diff);
}

}  // namespace

void Q4PrefillEngine::qsa_score_topk(const kern::QsaScoreArgs& sa, int n_tok, int n_pool_max, cudaStream_t st) {
    const int mode = qsa_score_mode();
    if (mode == 0 || sa.idim != kern::kQsaDim || n_pool_max <= 0)
        score_double(sa, n_tok, n_pool_max, st);
    else if (mode == 2)
        score_check(sa, n_tok, n_pool_max, st);
    else
        score_tiled(sa, n_tok, n_pool_max, st);
}

}  // namespace tona::cuda
