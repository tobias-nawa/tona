// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/container_decode.h"

#include <algorithm>
#include <string>

#include "media/audio/aac_system.h"
#include "media/audio/alac_decode.h"
#include "media/audio/mp4_demux.h"

namespace tona::audio {

bool PcmSink::push(const float* interleaved, size_t frames, int channels) {
    mix_interleaved_to_mono(interleaved, frames, channels, mono_);
    return resampler_.push(mono_.data(), mono_.size());
}

AudioError audio_too_long_error() {
    return {AudioErrorKind::PayloadTooLarge, "audio_too_long", "Decoded audio exceeds maximum supported duration"};
}

AudioError aac_unsupported_error() {
#ifdef _WIN32
    return {
        AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
        "AAC audio is not readable on this system: Windows Media Foundation is missing (Windows N editions need the "
        "Media Feature Pack), or convert the file to WAV, MP3, FLAC, OGG, or WebM with Opus."};
#else
    return {
        AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
        "AAC audio is not readable on this system: install the fdk-aac library (fdk-aac-free on Fedora, libfdk-aac2 "
        "or libfdk-aac2t64 on Debian and Ubuntu), or convert the file to WAV, MP3, FLAC, OGG, or WebM with Opus."};
#endif
}

namespace {

AudioResult<std::vector<float>> failure(AudioError err) {
    AudioResult<std::vector<float>> res;
    res.error = std::move(err);
    return res;
}

AudioError invalid(const std::string& why) {
    return {AudioErrorKind::InvalidInput, "audio_decode_failed", "Could not read the audio file: " + why};
}

}  // namespace

AudioResult<std::vector<float>> decode_alac_packets_pcm16k(std::string_view cookie,
                                                           const std::vector<std::string_view>& packets,
                                                           size_t max_output_samples) {
    AlacConfig cfg;
    if (!parse_alac_cookie(cookie, cfg)) return failure(invalid("the ALAC settings are missing or invalid"));
    AlacDecoder dec(cfg);
    PcmSink sink(static_cast<int>(cfg.sample_rate), std::min(max_output_samples, kMaxDecodedSamples));
    const float scale = 1.0f / static_cast<float>(1ULL << (cfg.bit_depth - 1));
    std::vector<int32_t> pcm;
    std::vector<float> fl;
    for (const std::string_view packet : packets) {
        size_t frames = 0;
        if (!dec.decode_packet(packet, pcm, frames)) return failure(invalid("an ALAC packet is damaged or truncated"));
        fl.resize(pcm.size());
        for (size_t i = 0; i < pcm.size(); i++) fl[i] = static_cast<float>(pcm[i]) * scale;
        if (!sink.push(fl.data(), frames, cfg.channels)) return failure(audio_too_long_error());
    }
    if (!sink.finish()) return failure(audio_too_long_error());
    AudioResult<std::vector<float>> res;
    res.value = std::move(sink.output());
    if (res.value.empty()) return failure(invalid("the file holds no audio samples"));
    return res;
}

bool mp4_holds_alac(std::string_view bytes) {
    Mp4AudioTrack track;
    std::string why;
    return parse_mp4_audio(bytes, track, why) && track.codec == "alac";
}

AudioResult<std::vector<float>> decode_mp4_pcm16k(std::string_view bytes, size_t max_output_samples) {
    Mp4AudioTrack track;
    std::string why;
    if (!parse_mp4_audio(bytes, track, why)) return failure(invalid(why));
    if (track.codec == "mp4a") return decode_aac_mp4(bytes, max_output_samples);
    if (track.codec != "alac") {
        return failure({AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                        "Unsupported audio codec '" + track.codec +
                            "' in this MP4 file. Built-in decoding reads ALAC and AAC in M4A; convert other audio to "
                            "WAV, MP3, FLAC, OGG Vorbis, or OGG Opus."});
    }
    std::vector<std::string_view> packets;
    packets.reserve(track.samples.size());
    for (const Mp4Sample& s : track.samples) packets.push_back(bytes.substr(s.offset, s.size));
    return decode_alac_packets_pcm16k(track.codec_config, packets, max_output_samples);
}

AudioResult<std::vector<float>> decode_container_pcm16k(std::string_view bytes, AudioContainer container,
                                                        size_t max_output_samples) {
    switch (container) {
        case AudioContainer::Mp4M4a:
            return decode_mp4_pcm16k(bytes, max_output_samples);
        case AudioContainer::AiffCaf:
            return decode_aiff_caf_pcm16k(bytes, max_output_samples);
        case AudioContainer::AacAdts:
            return decode_aac_adts(bytes, max_output_samples);
        default:
            return failure({AudioErrorKind::UnsupportedFormat, "unsupported_audio_format",
                            std::string("Unsupported audio format (") + container_name(container) + ")."});
    }
}

}  // namespace tona::audio
