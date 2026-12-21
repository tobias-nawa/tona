// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/cohere_v2/span_decode.h"

#include <cmath>

#include "models/audio/cohere_v2/decoder_cpu.h"
#include "models/audio/cohere_v2/encoder_cpu.h"
#include "models/audio/cohere_v2/timestamps.h"

namespace tona::models::audio::cohere_v2 {

namespace {

int64_t sample_to_ms(size_t sample, int sample_rate) {
    return static_cast<int64_t>(std::llround(static_cast<double>(sample) * 1000.0 / sample_rate));
}

}  // namespace

bool transcribe_one_chunk(const TranscribeCtx& ctx, const float* pcm16k, const ChunkSpan& span,
                          std::string& detected_lang, ChunkResult& out) {
    detected_lang.clear();
    if (span.end <= span.start) return false;
    const dsp::MelSpectrogram mel =
        dsp::compute_mel_spectrogram(pcm16k + span.start, span.end - span.start, *ctx.mel_cfg);
    if (mel.n_frames <= 0) return false;

    const EncoderOutput enc = run_encoder_cpu(*ctx.hp, *ctx.w, mel, ctx.need_ts, ctx.n_threads);
    if (enc.t_enc <= 0) return false;

    const DecodeResult dec =
        run_decoder_cpu(*ctx.hp, *ctx.w, enc.enc_proj.data(), enc.t_enc, ctx.opts->language, ctx.n_threads);
    detected_lang = dec.detected_language;
    if (dec.token_ids.empty()) return false;

    out.start_ms = sample_to_ms(span.start, ctx.hp->sample_rate);
    out.end_ms = sample_to_ms(span.end, ctx.hp->sample_rate);
    out.cut_ms = (span.cut_sample > 0) ? sample_to_ms(span.cut_sample, ctx.hp->sample_rate) : 0;
    out.text = detokenize_cohere_tokens(*ctx.hp, *ctx.w, dec.token_ids, detected_lang);
    if (ctx.need_ts) {
        out.words = align_word_timestamps(
            *ctx.hp, *ctx.w, TimestampInput{&dec.token_ids, &enc, &mel, &detected_lang, out.start_ms, ctx.n_threads});
    }
    return !out.text.empty() || !out.words.empty();
}

}  // namespace tona::models::audio::cohere_v2
