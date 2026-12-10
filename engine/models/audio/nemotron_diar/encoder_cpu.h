// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Nemotron-3-Diarization CPU frontend, feature stacking, 31-layer RoPE Transformer, and subpixel diarization head.
#pragma once

#include <cstddef>
#include <vector>

#include "models/audio/dsp/mel.h"
#include "models/audio/nemotron_diar/model.h"

namespace tona::models::audio::nemotron_diar {

struct EncoderHeadSlice {
    int head_start = 0;
    int head_count = 0;
};

// Computes log-mel features using GGUF-embedded window and mel filterbank.
dsp::MelSpectrogram compute_diar_mel(const NemotronDiarHparams& hp, const NemotronDiarWeights& w, const float* pcm16k,
                                     size_t n_samples);

// Stacks subsampling_factor consecutive mel frames, projects via pre_encode.proj, and applies embed.norm.
// Returns row-major [out_frames_80ms, d_model].
std::vector<float> pre_encode_cpu(const NemotronDiarHparams& hp, const NemotronDiarWeights& w,
                                  const dsp::MelSpectrogram& mel, int& out_frames_80ms, int n_threads);

// Runs the 31-layer Pre-LN RoPE Transformer encoder on [t_total, d_model] and the subpixel diarization head on
// slice [head_start, head_start + head_count) (preserving exact Conv1d boundary context).
// Returns 10 ms sigmoid speaker probabilities [head_count * upsample_factor, max_speakers].
std::vector<float> run_encoder_and_head_cpu(const NemotronDiarHparams& hp, const NemotronDiarWeights& w,
                                            const float* seq_emb, int t_total, EncoderHeadSlice slice, int n_threads);

}  // namespace tona::models::audio::nemotron_diar
