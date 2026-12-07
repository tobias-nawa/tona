// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic word-timestamp overlap speaker assignment for diarization merge (issue #47).
#pragma once

#include <string>
#include <vector>

#include "media/audio/types.h"

namespace tona::audio {

// Formats a 1-based speaker_id as "SPEAKER_00", "SPEAKER_01", etc. Returns empty string for <= 0.
std::string format_speaker_label(int speaker_id);

// Assigns speakers from diarization spans onto word and segment timestamps by maximum temporal overlap.
// When word timestamps are present, segments are split at speaker turns so every segment carries one speaker.
// If max_speakers > 0, only the top max_speakers speakers by total active duration are kept.
void merge_speakers(TranscriptionResult& result, const std::vector<SpeakerSpan>& spans, int max_speakers = 0);

}  // namespace tona::audio
