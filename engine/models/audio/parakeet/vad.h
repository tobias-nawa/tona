// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Built-in 3-layer F32 VAD head and pause-guided long-form segmenter for Parakeet Ultra.
#pragma once

#include <cstddef>
#include <vector>

#include "models/audio/parakeet/model.h"

namespace tona::models::audio::parakeet {

struct SampleSpan {
    size_t start = 0;
    size_t end = 0;
};

// Runs the 3-layer F32 VAD head (vad.proj + SiLU -> vad.ctx + SiLU -> vad.out + sigmoid)
// on subsampler features [t_sub, d_model], returning per-frame speech probabilities in (0, 1).
std::vector<float> run_vad_head(const ParakeetHparams& hp, const ParakeetWeights& w, const float* sub_out, int t_sub,
                                int n_threads);

// Segments audio longer than max_segment_s into pause-aligned chunks <= max_segment_s using the built-in VAD head.
std::vector<SampleSpan> segment_long_audio(const ParakeetHparams& hp, const ParakeetWeights& w, const float* pcm16k,
                                           size_t n_samples, int n_threads);

}  // namespace tona::models::audio::parakeet
