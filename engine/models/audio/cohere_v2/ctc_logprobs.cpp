// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/cohere_v2/ctc_logprobs.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "cpu/ops/gemm_blocked.h"
#include "cpu/team_pool.h"

namespace tona::models::audio::cohere_v2 {

CtcLogProbs compute_ctc_log_probs(const CohereHparams& hp, const CohereWeights& w, const float* ctc_hidden, int t_enc,
                                  const std::vector<int32_t>& labels, int n_threads) {
    const int n_cls = hp.ts_ctc_n_classes;
    const int n_lbl = static_cast<int>(labels.size());
    std::vector<float> logits(static_cast<size_t>(t_enc) * n_cls);
    cpu::ops::gemm_f32_blocked(cpu::ops::GemmF32Args{ctc_hidden, w.ctc_w, w.ctc_b, logits.data(), t_enc, hp.enc_d_model,
                                                     n_cls, n_threads, false});

    CtcLogProbs lp{std::vector<float>(static_cast<size_t>(t_enc)),
                   std::vector<float>(static_cast<size_t>(t_enc) * n_lbl)};
    // Each frame is independent, so frames run on all threads; the sum of a frame is still one serial pass
    const auto frame = [&](int64_t t) {
        const float* row = logits.data() + static_cast<size_t>(t) * n_cls;
        float max_v = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < n_cls; ++c) max_v = std::max(max_v, row[c]);
        double sum_e = 0.0;
        for (int c = 0; c < n_cls; ++c) sum_e += std::exp(static_cast<double>(row[c] - max_v));
        const float lse = max_v + static_cast<float>(std::log(sum_e));
        lp.blank[static_cast<size_t>(t)] = row[hp.ts_ctc_blank_id] - lse;
        float* dst = lp.label.data() + static_cast<size_t>(t) * n_lbl;
        for (int k = 0; k < n_lbl; ++k) {
            const int32_t lbl = labels[static_cast<size_t>(k)];
            dst[k] = (lbl >= 0 && lbl < n_cls) ? (row[lbl] - lse) : -20.0f;
        }
    };
    const int nt = (n_threads > 1 && t_enc > 1) ? std::min(n_threads, t_enc) : 1;
    if (nt <= 1) {
        for (int t = 0; t < t_enc; ++t) frame(t);
    } else {
        tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) { team.blocks(t_enc, frame); });
    }
    return lp;
}

}  // namespace tona::models::audio::cohere_v2
