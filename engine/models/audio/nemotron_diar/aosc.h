// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Arrival-Order Speaker Cache (AOSC) streaming engine and hysteresis turn extraction for Nemotron-3-Diarization.
#pragma once

#include <functional>
#include <vector>

#include "models/audio/nemotron_diar/model.h"
#include "models/audio/registry.h"

namespace tona::models::audio::nemotron_diar {

struct HysteresisConfig {
    float onset = 0.5f;
    float offset = 0.5f;
    int frame_ms = 10;
    int pad_onset_ms = 0;
    int pad_offset_ms = 0;
    int min_duration_on_ms = 100;
    int min_duration_off_ms = 150;
};

struct AoscState {
    std::vector<float> spkcache;        // [spkcache_frames, d_model]
    std::vector<float> spkcache_preds;  // [spkcache_frames, max_speakers]
    int spkcache_frames = 0;

    std::vector<float> fifo;        // [fifo_frames, d_model]
    std::vector<float> fifo_preds;  // [fifo_frames, max_speakers]
    int fifo_frames = 0;

    std::vector<float> mean_sil_emb;  // [d_model]
    int64_t n_sil_frames = 0;
};

// Callback evaluating encoder on [t_total, d_model] and diarization head on [head_start, head_start + head_count).
using ChunkForwardFn =
    std::function<std::vector<float>(const float* seq_emb, int t_total, int head_start, int head_count)>;

// Initializes AOSC state with the model's learnable silence embedding.
AoscState init_aosc_state(const NemotronDiarHparams& hp, const float* sil_emb);

// Compresses spkcache down to hp.spkcache_len frames in arrival-order speaker blocks with silence separators.
void compress_spkcache(const NemotronDiarHparams& hp, AoscState& state, int n_old_cache_frames);

struct AoscUpdateArgs {
    const float* chunk_emb = nullptr;
    int valid_chunk_frames = 0;
    const float* preds_80ms = nullptr;
    int old_cache_frames = 0;
    int old_fifo_frames = 0;
};

// Updates FIFO and AOSC speaker cache after processing one streaming chunk.
void update_aosc_state(const NemotronDiarHparams& hp, AoscState& state, const AoscUpdateArgs& args);

// Runs the streaming chunk loop with AOSC cache maintenance and returns 10 ms probabilities [out_frames_10ms, n_spk].
std::vector<float> run_streaming_aosc(const NemotronDiarHparams& hp, const float* sil_emb, const float* all_emb,
                                      int total_frames_80ms, const ChunkForwardFn& forward_fn, int& out_frames_10ms);

// Converts 10 ms speaker activity probabilities [n_frames_10ms, n_spk] into speaker spans via hysteresis thresholding.
std::vector<AudioSpeakerSpan> extract_speaker_spans(const float* probs_10ms, int n_frames_10ms, int n_speakers,
                                                    const HysteresisConfig& cfg = {});

}  // namespace tona::models::audio::nemotron_diar
