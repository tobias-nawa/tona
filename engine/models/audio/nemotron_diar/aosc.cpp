// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/nemotron_diar/aosc.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace tona::models::audio::nemotron_diar {

namespace {

constexpr float kProbEps = 1e-6f;
constexpr float kDisabledScore = -1e30f;

// Averages each upsample_factor consecutive 10 ms probabilities into one 80 ms frame prediction.
std::vector<float> pool_10ms_to_80ms(const float* probs_10ms, int t_80ms, int up_factor, int n_spk) {
    std::vector<float> out(static_cast<size_t>(t_80ms) * n_spk, 0.0f);
    const float inv_u = 1.0f / static_cast<float>(up_factor);
    for (int t = 0; t < t_80ms; ++t) {
        float* dst = out.data() + static_cast<size_t>(t) * n_spk;
        for (int u = 0; u < up_factor; ++u) {
            const float* src =
                probs_10ms + (static_cast<size_t>(t) * static_cast<size_t>(up_factor) + static_cast<size_t>(u)) * n_spk;
            for (int s = 0; s < n_spk; ++s) dst[s] += src[s];
        }
        for (int s = 0; s < n_spk; ++s) dst[s] *= inv_u;
    }
    return out;
}

void update_silence_profile(const NemotronDiarHparams& hp, AoscState& state, const float* emb, const float* preds,
                            int n_frames) {
    const int d = hp.d_model;
    const int n_spk = hp.max_speakers;
    for (int t = 0; t < n_frames; ++t) {
        const float* p = preds + static_cast<size_t>(t) * n_spk;
        float sum_p = 0.0f;
        for (int s = 0; s < n_spk; ++s) sum_p += p[s];
        if (!(sum_p < hp.sil_threshold)) continue;
        const float* e = emb + static_cast<size_t>(t) * d;
        const int64_t next_n = state.n_sil_frames + 1;
        const float w_old = static_cast<float>(state.n_sil_frames) / static_cast<float>(next_n);
        const float w_new = 1.0f / static_cast<float>(next_n);
        for (int i = 0; i < d; ++i) {
            state.mean_sil_emb[static_cast<size_t>(i)] =
                state.mean_sil_emb[static_cast<size_t>(i)] * w_old + e[i] * w_new;
        }
        state.n_sil_frames = next_n;
    }
}

// Computes AOSC log-likelihood scores S[t, s] = log(p_s) + sum_{j!=s} log(1 - p_j) - log(0.5) with recency boost.
std::vector<float> compute_log_scores(const NemotronDiarHparams& hp, const float* preds, int n_frames, int n_old) {
    const int n_spk = hp.max_speakers;
    const float neg_log_half = -std::log(0.5f);
    std::vector<float> scores(static_cast<size_t>(n_frames) * n_spk, kDisabledScore);
    for (int t = 0; t < n_frames; ++t) {
        const float* p = preds + static_cast<size_t>(t) * n_spk;
        float log_1mp_sum = 0.0f;
        bool row_finite = true;
        for (int j = 0; j < n_spk; ++j) {
            if (!std::isfinite(p[j])) {
                row_finite = false;
                break;
            }
            const float pj = std::clamp(p[j], kProbEps, 1.0f - kProbEps);
            log_1mp_sum += std::log(1.0f - pj);
        }
        if (!row_finite) continue;
        for (int s = 0; s < n_spk; ++s) {
            if (!(p[s] > hp.pred_score_threshold)) continue;
            const float ps = std::clamp(p[s], kProbEps, 1.0f - kProbEps);
            float sc = std::log(ps) - std::log(1.0f - ps) + log_1mp_sum + neg_log_half;
            if (t >= n_old) sc += hp.scores_boost_latest;
            if (std::isfinite(sc)) scores[static_cast<size_t>(t) * n_spk + s] = sc;
        }
    }
    return scores;
}

// Filters non-positive overlapping scores per speaker once min_pos_scores_per_spk clean frames are available.
void disable_low_scores(std::vector<float>& scores, int n_frames, int n_spk, int min_pos_per_spk) {
    std::vector<int> idx(static_cast<size_t>(n_frames));
    for (int s = 0; s < n_spk; ++s) {
        int n_pos = 0;
        for (int t = 0; t < n_frames; ++t) {
            if (scores[static_cast<size_t>(t) * n_spk + s] > 0.0f) ++n_pos;
        }
        if (n_pos >= min_pos_per_spk) {
            for (int t = 0; t < n_frames; ++t) {
                float& v = scores[static_cast<size_t>(t) * n_spk + s];
                if (v <= 0.0f) v = kDisabledScore;
            }
            continue;
        }
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
            return scores[static_cast<size_t>(a) * n_spk + s] > scores[static_cast<size_t>(b) * n_spk + s];
        });
        for (int k = min_pos_per_spk; k < n_frames; ++k) {
            scores[static_cast<size_t>(idx[static_cast<size_t>(k)]) * n_spk + s] = kDisabledScore;
        }
    }
}

void boost_topk_per_speaker(std::vector<float>& scores, int n_frames, int n_spk, int topk, float boost) {
    if (topk <= 0 || boost == 0.0f) return;
    std::vector<int> idx(static_cast<size_t>(n_frames));
    for (int s = 0; s < n_spk; ++s) {
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
            return scores[static_cast<size_t>(a) * n_spk + s] > scores[static_cast<size_t>(b) * n_spk + s];
        });
        const int lim = std::min(topk, n_frames);
        for (int k = 0; k < lim; ++k) {
            float& v = scores[static_cast<size_t>(idx[static_cast<size_t>(k)]) * n_spk + s];
            if (v > kDisabledScore * 0.5f) v += boost;
        }
    }
}

struct ScoreEntry {
    float score = kDisabledScore;
    int spk = 0;
    int frame = 0;
};

void pack_compressed_cache(const NemotronDiarHparams& hp, AoscState& state,
                           const std::vector<std::vector<int>>& selected_by_spk) {
    const int d = hp.d_model;
    const int n_spk = hp.max_speakers;
    const int target = hp.spkcache_len;
    std::vector<float> new_emb(static_cast<size_t>(target) * d, 0.0f);
    std::vector<float> new_preds(static_cast<size_t>(target) * n_spk, 0.0f);

    int out_pos = 0;
    for (int s = 0; s < n_spk; ++s) {
        for (int frame : selected_by_spk[static_cast<size_t>(s)]) {
            if (out_pos >= target) break;
            if (frame >= 0 && frame < state.spkcache_frames) {
                std::copy_n(state.spkcache.data() + static_cast<size_t>(frame) * d, d,
                            new_emb.data() + static_cast<size_t>(out_pos) * d);
                std::copy_n(state.spkcache_preds.data() + static_cast<size_t>(frame) * n_spk, n_spk,
                            new_preds.data() + static_cast<size_t>(out_pos) * n_spk);
            } else {
                std::copy_n(state.mean_sil_emb.data(), d, new_emb.data() + static_cast<size_t>(out_pos) * d);
            }
            ++out_pos;
        }
        for (int k = 0; k < hp.spkcache_sil_frames_per_spk && out_pos < target; ++k) {
            std::copy_n(state.mean_sil_emb.data(), d, new_emb.data() + static_cast<size_t>(out_pos) * d);
            ++out_pos;
        }
    }
    while (out_pos < target) {
        std::copy_n(state.mean_sil_emb.data(), d, new_emb.data() + static_cast<size_t>(out_pos) * d);
        ++out_pos;
    }

    state.spkcache = std::move(new_emb);
    state.spkcache_preds = std::move(new_preds);
    state.spkcache_frames = target;
}

struct RawSegment {
    int start_frame = 0;
    int end_frame = 0;
};

std::vector<RawSegment> threshold_speaker_track(const float* probs_10ms, int n_frames, int n_spk, int spk,
                                                const HysteresisConfig& cfg) {
    std::vector<RawSegment> segs;
    bool active = false;
    int start = 0;
    for (int t = 0; t < n_frames; ++t) {
        const float p = probs_10ms[static_cast<size_t>(t) * n_spk + spk];
        if (!active && p >= cfg.onset) {
            active = true;
            start = t;
        } else if (active && p < cfg.offset) {
            segs.push_back(RawSegment{start, t});
            active = false;
        }
    }
    if (active) segs.push_back(RawSegment{start, n_frames});
    return segs;
}

std::vector<RawSegment> apply_pad_merge_filter(const std::vector<RawSegment>& raw, int n_frames,
                                               const HysteresisConfig& cfg) {
    const int pad_on = cfg.pad_onset_ms / cfg.frame_ms;
    const int pad_off = cfg.pad_offset_ms / cfg.frame_ms;
    const int min_off = cfg.min_duration_off_ms / cfg.frame_ms;
    const int min_on = cfg.min_duration_on_ms / cfg.frame_ms;

    std::vector<RawSegment> merged;
    for (const RawSegment& s : raw) {
        const int st = std::max(0, s.start_frame - pad_on);
        const int en = std::min(n_frames, s.end_frame + pad_off);
        if (en <= st) continue;
        if (!merged.empty() && st - merged.back().end_frame < min_off) {
            merged.back().end_frame = std::max(merged.back().end_frame, en);
        } else {
            merged.push_back(RawSegment{st, en});
        }
    }
    std::vector<RawSegment> kept;
    for (const RawSegment& s : merged) {
        if (s.end_frame - s.start_frame >= min_on) kept.push_back(s);
    }
    return kept;
}

float mean_track_prob(const float* probs_10ms, int n_spk, int spk, int start_f, int end_f) {
    if (end_f <= start_f) return 0.0f;
    double sum = 0.0;
    for (int t = start_f; t < end_f; ++t) {
        sum += static_cast<double>(probs_10ms[static_cast<size_t>(t) * n_spk + spk]);
    }
    return static_cast<float>(sum / static_cast<double>(end_f - start_f));
}

}  // namespace

AoscState init_aosc_state(const NemotronDiarHparams& hp, const float* sil_emb) {
    AoscState state;
    if (sil_emb) {
        state.mean_sil_emb.assign(sil_emb, sil_emb + hp.d_model);
    } else {
        state.mean_sil_emb.assign(static_cast<size_t>(hp.d_model), 0.0f);
    }
    return state;
}

void compress_spkcache(const NemotronDiarHparams& hp, AoscState& state, int n_old_cache_frames) {
    if (state.spkcache_frames <= hp.spkcache_len) return;
    const int n_frames = state.spkcache_frames;
    const int n_spk = hp.max_speakers;
    const int64_t per_spk_total = static_cast<int64_t>(hp.spkcache_len) / n_spk;
    const int64_t sil_per_spk = std::clamp<int64_t>(hp.spkcache_sil_frames_per_spk, 0, per_spk_total);
    const int per_spk_speech = static_cast<int>(std::max<int64_t>(1, per_spk_total - sil_per_spk));
    const int target_speech =
        static_cast<int>(std::max<int64_t>(0, static_cast<int64_t>(hp.spkcache_len) - n_spk * sil_per_spk));

    auto rate_to_count = [&](float rate) {
        if (!std::isfinite(rate) || rate <= 0.0f) return 0;
        const double scaled = std::floor(static_cast<double>(per_spk_speech) * static_cast<double>(rate));
        return static_cast<int>(std::clamp(scaled, 0.0, static_cast<double>(std::numeric_limits<int>::max())));
    };
    const int strong_k = rate_to_count(hp.strong_boost_rate);
    const int weak_k = rate_to_count(hp.weak_boost_rate);
    const int min_pos = rate_to_count(hp.min_pos_scores_rate);
    const float boost_unit = -std::log(0.5f);

    std::vector<float> scores = compute_log_scores(hp, state.spkcache_preds.data(), n_frames, n_old_cache_frames);
    disable_low_scores(scores, n_frames, n_spk, min_pos);
    boost_topk_per_speaker(scores, n_frames, n_spk, weak_k, boost_unit);
    boost_topk_per_speaker(scores, n_frames, n_spk, strong_k, boost_unit);

    std::vector<ScoreEntry> entries;
    entries.reserve(static_cast<size_t>(n_frames) * n_spk);
    for (int t = 0; t < n_frames; ++t) {
        for (int s = 0; s < n_spk; ++s) {
            const float sc = scores[static_cast<size_t>(t) * n_spk + s];
            entries.push_back(ScoreEntry{sc, s, t});
        }
    }
    std::stable_sort(entries.begin(), entries.end(), [](const ScoreEntry& a, const ScoreEntry& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.spk != b.spk) return a.spk < b.spk;
        return a.frame < b.frame;
    });

    std::vector<std::vector<int>> by_spk(static_cast<size_t>(n_spk));
    const int keep = std::min(target_speech, static_cast<int>(entries.size()));
    for (int i = 0; i < keep; ++i) {
        const ScoreEntry& e = entries[static_cast<size_t>(i)];
        const int frame_idx = (e.score > kDisabledScore * 0.5f) ? e.frame : hp.max_index;
        by_spk[static_cast<size_t>(e.spk)].push_back(frame_idx);
    }
    for (auto& vec : by_spk) std::sort(vec.begin(), vec.end());
    pack_compressed_cache(hp, state, by_spk);
}

void update_aosc_state(const NemotronDiarHparams& hp, AoscState& state, const AoscUpdateArgs& args) {
    const int d = hp.d_model;
    const int n_spk = hp.max_speakers;
    const float* fifo_preds_cur = args.preds_80ms + static_cast<size_t>(args.old_cache_frames) * n_spk;
    const float* chunk_preds_cur =
        args.preds_80ms + static_cast<size_t>(args.old_cache_frames + args.old_fifo_frames) * n_spk;

    if (args.old_cache_frames > 0 && state.spkcache_preds.empty()) {
        state.spkcache_preds.assign(args.preds_80ms,
                                    args.preds_80ms + static_cast<size_t>(args.old_cache_frames) * n_spk);
    }
    state.fifo_preds.assign(fifo_preds_cur, fifo_preds_cur + static_cast<size_t>(args.old_fifo_frames) * n_spk);
    state.fifo.insert(state.fifo.end(), args.chunk_emb,
                      args.chunk_emb + static_cast<size_t>(args.valid_chunk_frames) * d);
    state.fifo_preds.insert(state.fifo_preds.end(), chunk_preds_cur,
                            chunk_preds_cur + static_cast<size_t>(args.valid_chunk_frames) * n_spk);
    state.fifo_frames += args.valid_chunk_frames;

    if (state.fifo_frames <= hp.fifo_len) return;

    const int pop_len =
        std::min(state.fifo_frames, std::max(hp.spkcache_update_period, state.fifo_frames - hp.fifo_len));
    update_silence_profile(hp, state, state.fifo.data(), state.fifo_preds.data(), pop_len);

    const int n_old_cache = state.spkcache_frames;
    state.spkcache.insert(state.spkcache.end(), state.fifo.begin(),
                          state.fifo.begin() + static_cast<ptrdiff_t>(pop_len) * d);
    state.spkcache_preds.insert(state.spkcache_preds.end(), state.fifo_preds.begin(),
                                state.fifo_preds.begin() + static_cast<ptrdiff_t>(pop_len) * n_spk);
    state.spkcache_frames += pop_len;

    state.fifo.erase(state.fifo.begin(), state.fifo.begin() + static_cast<ptrdiff_t>(pop_len) * d);
    state.fifo_preds.erase(state.fifo_preds.begin(),
                           state.fifo_preds.begin() + static_cast<ptrdiff_t>(pop_len) * n_spk);
    state.fifo_frames -= pop_len;

    if (state.spkcache_frames > hp.spkcache_len) {
        compress_spkcache(hp, state, n_old_cache);
    }
}

std::vector<float> run_streaming_aosc(const NemotronDiarHparams& hp, const float* sil_emb, const float* all_emb,
                                      int total_frames_80ms, const ChunkForwardFn& forward_fn, int& out_frames_10ms) {
    out_frames_10ms = 0;
    if (total_frames_80ms <= 0) return {};

    const int d = hp.d_model;
    const int n_spk = hp.max_speakers;
    const int up = hp.upsample_factor;
    const int64_t total_10ms = static_cast<int64_t>(total_frames_80ms) * static_cast<int64_t>(up);
    if (up <= 0 || hp.chunk_len <= 0 || total_10ms <= 0 || total_10ms > std::numeric_limits<int>::max()) {
        throw std::runtime_error("nemotron_diar: upsampled frame count overflows int");
    }
    AoscState state = init_aosc_state(hp, sil_emb);

    std::vector<float> all_probs_10ms;
    all_probs_10ms.reserve(static_cast<size_t>(total_10ms) * n_spk);

    std::vector<float> seq_buf;
    for (int64_t pos = 0; pos < total_frames_80ms; pos += hp.chunk_len) {
        const int valid_len = static_cast<int>(std::min<int64_t>(hp.chunk_len, total_frames_80ms - pos));
        const int rc_len =
            static_cast<int>(std::min<int64_t>(hp.chunk_right_context, total_frames_80ms - pos - valid_len));
        const int chunk_total = valid_len + rc_len;
        const int old_cache = state.spkcache_frames;
        const int old_fifo = state.fifo_frames;
        const int t_in = old_cache + old_fifo + chunk_total;

        seq_buf.resize(static_cast<size_t>(t_in) * d);
        float* dst = seq_buf.data();
        if (old_cache > 0) {
            std::copy_n(state.spkcache.data(), static_cast<size_t>(old_cache) * d, dst);
            dst += static_cast<size_t>(old_cache) * d;
        }
        if (old_fifo > 0) {
            std::copy_n(state.fifo.data(), static_cast<size_t>(old_fifo) * d, dst);
            dst += static_cast<size_t>(old_fifo) * d;
        }
        const float* chunk_ptr = all_emb + static_cast<size_t>(pos) * d;
        std::copy_n(chunk_ptr, static_cast<size_t>(chunk_total) * d, dst);

        const bool is_last = (pos + valid_len >= total_frames_80ms);
        const bool need_cache_preds = (!is_last && old_cache > 0 && state.spkcache_preds.empty());
        const int head_start = is_last ? (old_cache + old_fifo) : (need_cache_preds ? 0 : old_cache);
        const int head_end = old_cache + old_fifo + valid_len;
        const int head_count = head_end - head_start;

        const std::vector<float> probs_10ms = forward_fn(seq_buf.data(), t_in, head_start, head_count);
        const size_t emit_offset = static_cast<size_t>(old_cache + old_fifo - head_start) * up * n_spk;
        const size_t emit_elems = static_cast<size_t>(valid_len) * up * n_spk;
        all_probs_10ms.insert(all_probs_10ms.end(), probs_10ms.begin() + static_cast<ptrdiff_t>(emit_offset),
                              probs_10ms.begin() + static_cast<ptrdiff_t>(emit_offset + emit_elems));

        if (!is_last) {
            const std::vector<float> slice_80ms = pool_10ms_to_80ms(probs_10ms.data(), head_count, up, n_spk);
            std::vector<float> preds_80ms(static_cast<size_t>(head_end) * n_spk, 0.0f);
            std::copy(slice_80ms.begin(), slice_80ms.end(),
                      preds_80ms.begin() + static_cast<ptrdiff_t>(head_start) * n_spk);
            update_aosc_state(hp, state, AoscUpdateArgs{chunk_ptr, valid_len, preds_80ms.data(), old_cache, old_fifo});
        }
    }

    out_frames_10ms = static_cast<int>(total_10ms);
    return all_probs_10ms;
}

std::vector<AudioSpeakerSpan> extract_speaker_spans(const float* probs_10ms, int n_frames_10ms, int n_speakers,
                                                    const HysteresisConfig& cfg) {
    std::vector<AudioSpeakerSpan> spans;
    if (!probs_10ms || n_frames_10ms <= 0 || n_speakers <= 0 || cfg.frame_ms <= 0) return spans;
    for (int s = 0; s < n_speakers; ++s) {
        const std::vector<RawSegment> raw = threshold_speaker_track(probs_10ms, n_frames_10ms, n_speakers, s, cfg);
        const std::vector<RawSegment> kept = apply_pad_merge_filter(raw, n_frames_10ms, cfg);
        for (const RawSegment& seg : kept) {
            AudioSpeakerSpan span;
            span.speaker_id = s + 1;
            span.start_ms = static_cast<int64_t>(seg.start_frame) * cfg.frame_ms;
            span.end_ms = static_cast<int64_t>(seg.end_frame) * cfg.frame_ms;
            span.confidence = mean_track_prob(probs_10ms, n_speakers, s, seg.start_frame, seg.end_frame);
            spans.push_back(span);
        }
    }
    return spans;
}

}  // namespace tona::models::audio::nemotron_diar
