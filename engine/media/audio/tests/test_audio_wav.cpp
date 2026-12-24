// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for native in-process audio decoding (WAV, MP3, FLAC, OGG Vorbis, OGG Opus, platform M4A) and resampling.
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>
#include <vector>

#include "media/audio/native_decode.h"
#include "media/audio/tests/win_helper_precondition.h"
#include "media/audio/wav.h"
#include "testing/sanitizer.h"
#include "testing/test_support.h"

using namespace tona::audio;

namespace {

void push_u16(std::string& s, uint16_t v) {
    s.push_back(static_cast<char>(v & 0xFFU));
    s.push_back(static_cast<char>((v >> 8) & 0xFFU));
}

void push_u32(std::string& s, uint32_t v) {
    s.push_back(static_cast<char>(v & 0xFFU));
    s.push_back(static_cast<char>((v >> 8) & 0xFFU));
    s.push_back(static_cast<char>((v >> 16) & 0xFFU));
    s.push_back(static_cast<char>((v >> 24) & 0xFFU));
}

std::string make_wav(uint16_t tag, uint16_t channels, uint32_t rate, uint16_t bits, const std::string& payload,
                     bool with_junk = false) {
    std::string body = "WAVE";
    if (with_junk) {
        body += "JUNK";
        push_u32(body, 3);  // odd size tests RIFF word-alignment padding
        body += "abc";
        body.push_back('\0');
    }
    body += "fmt ";
    const uint32_t fmt_size = (tag == 0xFFFE) ? 40 : 16;
    push_u32(body, fmt_size);
    push_u16(body, tag);
    push_u16(body, channels);
    push_u32(body, rate);
    push_u32(body, rate * channels * (bits / 8));
    push_u16(body, static_cast<uint16_t>(channels * (bits / 8)));
    push_u16(body, bits);
    if (tag == 0xFFFE) {
        push_u16(body, 22);
        push_u16(body, bits);
        push_u32(body, 0);
        push_u16(body, 1);  // PCM subformat GUID prefix
        body.append(14, '\0');
    }
    body += "data";
    push_u32(body, static_cast<uint32_t>(payload.size()));
    body += payload;

    std::string out = "RIFF";
    push_u32(out, static_cast<uint32_t>(body.size()));
    out += body;
    return out;
}

std::string read_fixture(const std::filesystem::path& dir, const char* name) {
    std::ifstream in(dir / name, std::ios::binary);
    EXPECT(in.good());
    return std::string((std::istreambuf_iterator<char>(in)), {});
}

// Single-frequency DFT magnitude normalized to [0, 1] for verifying decoded 440 Hz test tones.
double tone_magnitude(const std::vector<float>& pcm, double freq_hz, int sample_rate) {
    if (pcm.empty()) return 0.0;
    double re = 0.0;
    double im = 0.0;
    const double step = 2.0 * std::numbers::pi * freq_hz / static_cast<double>(sample_rate);
    for (size_t i = 0; i < pcm.size(); i++) {
        const double angle = step * static_cast<double>(i);
        re += static_cast<double>(pcm[i]) * std::cos(angle);
        im += static_cast<double>(pcm[i]) * std::sin(angle);
    }
    return 2.0 * std::hypot(re, im) / static_cast<double>(pcm.size());
}

void check_finite_and_440hz(const std::vector<float>& pcm) {
    EXPECT(pcm.size() >= 2000 && pcm.size() <= 3600);
    for (float s : pcm) EXPECT(std::isfinite(s) && s >= -1.0f && s <= 1.0f);
    const double mag_440 = tone_magnitude(pcm, 440.0, kTargetSampleRate);
    const double mag_1000 = tone_magnitude(pcm, 1000.0, kTargetSampleRate);
    EXPECT(mag_440 > 0.25);
    EXPECT(mag_440 > mag_1000 * 4.0);
}

void test_pcm16_mono_and_stereo() {
    std::string mono_bytes;
    for (int16_t s : {int16_t{0}, int16_t{16384}, int16_t{-16384}, int16_t{32767}})
        push_u16(mono_bytes, static_cast<uint16_t>(s));
    const std::string wav = make_wav(1, 1, 16000, 16, mono_bytes, true);
    EXPECT(is_wav_container(wav));

    const auto decoded = decode_wav_mono(wav);
    EXPECT(decoded.ok());
    EXPECT(decoded.value.sample_rate == 16000);
    EXPECT(decoded.value.samples.size() == 4);
    EXPECT(std::abs(decoded.value.samples[0] - 0.0f) < 1e-4f);
    EXPECT(std::abs(decoded.value.samples[1] - 0.5f) < 1e-4f);
    EXPECT(std::abs(decoded.value.samples[2] + 0.5f) < 1e-4f);

    std::string stereo_bytes;
    for (int16_t s : {int16_t{16384}, int16_t{-16384}, int16_t{16384}, int16_t{16384}})
        push_u16(stereo_bytes, static_cast<uint16_t>(s));
    const auto stereo = decode_wav_mono(make_wav(1, 2, 48000, 16, stereo_bytes));
    EXPECT(stereo.ok() && stereo.value.samples.size() == 2);
    EXPECT(std::abs(stereo.value.samples[0] - 0.0f) < 1e-4f);
    EXPECT(std::abs(stereo.value.samples[1] - 0.5f) < 1e-4f);
}

void test_other_bit_depths_and_extensible() {
    std::string pcm8;
    pcm8.push_back(static_cast<char>(128));
    pcm8.push_back(static_cast<char>(192));
    const auto d8 = decode_wav_mono(make_wav(1, 1, 16000, 8, pcm8));
    EXPECT(d8.ok() && d8.value.samples.size() == 2);
    EXPECT(std::abs(d8.value.samples[0] - 0.0f) < 1e-4f && std::abs(d8.value.samples[1] - 0.5f) < 1e-4f);

    std::string pcm24;
    for (int32_t v : {4194304, -4194304}) {
        const auto u = static_cast<uint32_t>(v);
        pcm24.push_back(static_cast<char>(u & 0xFFU));
        pcm24.push_back(static_cast<char>((u >> 8) & 0xFFU));
        pcm24.push_back(static_cast<char>((u >> 16) & 0xFFU));
    }
    const auto d24 = decode_wav_mono(make_wav(1, 1, 16000, 24, pcm24));
    EXPECT(d24.ok() && d24.value.samples.size() == 2);
    EXPECT(std::abs(d24.value.samples[0] - 0.5f) < 1e-4f && std::abs(d24.value.samples[1] + 0.5f) < 1e-4f);

    std::string pcm32;
    push_u32(pcm32, static_cast<uint32_t>(1073741824));
    const auto d32 = decode_wav_mono(make_wav(1, 1, 16000, 32, pcm32));
    EXPECT(d32.ok() && std::abs(d32.value.samples[0] - 0.5f) < 1e-4f);

    std::string flt(8, '\0');
    const float vals[2] = {0.25f, 2.5f};
    std::memcpy(flt.data(), vals, sizeof(vals));
    const auto df = decode_wav_mono(make_wav(3, 1, 16000, 32, flt));
    EXPECT(df.ok() && std::abs(df.value.samples[0] - 0.25f) < 1e-5f && std::abs(df.value.samples[1] - 1.0f) < 1e-5f);

    std::string ext_pcm;
    push_u16(ext_pcm, static_cast<uint16_t>(16384));
    const auto de = decode_wav_mono(make_wav(0xFFFE, 1, 16000, 16, ext_pcm));
    EXPECT(de.ok() && std::abs(de.value.samples[0] - 0.5f) < 1e-4f);
}

void test_resample_quality_and_streaming_equivalence() {
    constexpr int kSrcRate = 48000;
    constexpr int kDstRate = 16000;
    std::vector<float> in(kSrcRate / 4);  // 250 ms 440 Hz tone
    for (size_t i = 0; i < in.size(); i++) {
        in[i] = static_cast<float>(std::sin(2.0 * std::numbers::pi * 440.0 * static_cast<double>(i) / kSrcRate));
    }
    const auto out = resample_mono(in, kSrcRate, kDstRate);
    EXPECT(out.size() == kDstRate / 4);
    double max_err = 0.0;
    for (size_t i = 32; i + 32 < out.size(); i++) {
        const double t = (static_cast<double>(i) + 0.5) / kDstRate - 0.5 / kSrcRate;
        const double expected = std::sin(2.0 * std::numbers::pi * 440.0 * t);
        max_err = std::max(max_err, std::abs(static_cast<double>(out[i]) - expected));
    }
    EXPECT(max_err < 0.02);

    // Chunked StreamingResampler matches single-shot resample_mono bit-for-bit across arbitrary chunk sizes.
    StreamingResampler stream(kSrcRate, kDstRate, kMaxDecodedSamples);
    size_t off = 0;
    for (size_t step : {size_t{17}, size_t{503}, size_t{2048}, size_t{1999}, in.size()}) {
        const size_t n = std::min(step, in.size() - off);
        EXPECT(stream.push(in.data() + off, n));
        off += n;
        if (off >= in.size()) break;
    }
    EXPECT(stream.finish() && stream.output() == out);

    // Anti-aliasing check: 12 kHz tone at 48 kHz (above 8 kHz target Nyquist) is attenuated after downsampling.
    std::vector<float> hi_tone(kSrcRate / 5);
    for (size_t i = 0; i < hi_tone.size(); i++) {
        hi_tone[i] = static_cast<float>(std::sin(2.0 * std::numbers::pi * 12000.0 * static_cast<double>(i) / kSrcRate));
    }
    const auto aliased = resample_mono(hi_tone, kSrcRate, kDstRate);
    double rms = 0.0;
    for (size_t i = 32; i + 32 < aliased.size(); i++) rms += static_cast<double>(aliased[i]) * aliased[i];
    rms = std::sqrt(rms / static_cast<double>(aliased.size() - 64));
    EXPECT(rms < 0.05);

    // Identity, 44.1 kHz -> 16 kHz, upsample, and overflow cap checks.
    EXPECT(resample_mono(out, kDstRate, kDstRate) == out);
    EXPECT(resample_mono(out, 8000, 16000).size() == out.size() * 2);
    EXPECT(resample_mono(std::vector<float>(4410, 0.5f), 44100, 16000).size() == 1600);
    EXPECT(resample_mono({}, 16000, 16000).empty());

    StreamingResampler capped(48000, 16000, 100);
    EXPECT(!capped.push(in.data(), in.size()) && capped.overflowed());
}

void test_wav_streaming_parity_and_48k_duration_cap() {
    // 12,000 source frames at 48 kHz (250 ms, spans 3 x 4,096-frame blocks) -> 4,000 frames at 16 kHz.
    constexpr size_t kSrcFrames = 12000;
    std::string payload;
    payload.reserve(kSrcFrames * 4);  // stereo 16-bit PCM
    for (size_t i = 0; i < kSrcFrames; i++) {
        const double l = 0.6 * std::sin(2.0 * std::numbers::pi * 440.0 * static_cast<double>(i) / 48000.0);
        const double r = 0.4 * std::cos(2.0 * std::numbers::pi * 880.0 * static_cast<double>(i) / 48000.0);
        push_u16(payload, static_cast<uint16_t>(static_cast<int16_t>(l * 32767.0)));
        push_u16(payload, static_cast<uint16_t>(static_cast<int16_t>(r * 32767.0)));
    }
    const std::string wav48k = make_wav(1, 2, 48000, 16, payload);

    // Source frames (12,000) exceed max_output_samples (5,000), while projected 16 kHz frames (4,000) fit.
    // Must NOT return a false 413 PayloadTooLarge (regression for >40-min 48 kHz WAV).
    const auto streamed = decode_audio_to_pcm16k(wav48k, "long48k.wav", 5000);
    EXPECT(streamed.ok() && streamed.value.size() == 4000);

    // Must match decode_wav_mono + resample_mono bit-for-bit.
    const auto full = decode_wav_mono(wav48k);
    EXPECT(full.ok() && full.value.samples.size() == kSrcFrames);
    const auto ref = resample_mono(full.value.samples, 48000, 16000);
    EXPECT(streamed.value == ref);

    // When projected 16 kHz frames (4,000) exceed the cap (3,000), must fail with PayloadTooLarge before decode.
    const auto over = decode_audio_to_pcm16k(wav48k, "over48k.wav", 3000);
    EXPECT(!over.ok() && over.error.kind == AudioErrorKind::PayloadTooLarge);
}

void test_container_detection() {
    EXPECT(detect_audio_container("RIFF1234WAVE") == AudioContainer::Wav);
    EXPECT(detect_audio_container("fLaC\x00\x00\x00\x22") == AudioContainer::Flac);
    EXPECT(detect_audio_container("ID3\x04\x00\x00\x00") == AudioContainer::Mp3);
    EXPECT(detect_audio_container(std::string_view("\xFF\xFB\x90\x00", 4)) == AudioContainer::Mp3);
    EXPECT(detect_audio_container(std::string_view("\xFF\xF1\x50\x80", 4)) == AudioContainer::AacAdts);
    EXPECT(detect_audio_container(std::string_view("\x00\x00\x00\x18"
                                                   "ftypM4A ",
                                                   12)) == AudioContainer::Mp4M4a);
    EXPECT(detect_audio_container(std::string_view("\x1A\x45\xDF\xA3\x93\x42", 6)) == AudioContainer::WebmMkv);
    EXPECT(detect_audio_container("FORM1234AIFF") == AudioContainer::AiffCaf);
    EXPECT(detect_audio_container("caff\x00\x01\x00\x00") == AudioContainer::AiffCaf);

    std::string ogg_opus(28, '\0');
    ogg_opus.replace(0, 4, "OggS");
    ogg_opus[26] = 1;
    ogg_opus[27] = 19;
    ogg_opus += "OpusHead\x01\x01";
    EXPECT(detect_audio_container(ogg_opus) == AudioContainer::OggOpus);

    std::string ogg_vorbis(28, '\0');
    ogg_vorbis.replace(0, 4, "OggS");
    ogg_vorbis[26] = 1;
    ogg_vorbis[27] = 30;
    ogg_vorbis.push_back('\x01');
    ogg_vorbis += "vorbis";
    EXPECT(detect_audio_container(ogg_vorbis) == AudioContainer::OggVorbis);

    EXPECT(detect_audio_container("arbitrary", "recording.mp3") == AudioContainer::Mp3);
    EXPECT(detect_audio_container("arbitrary", "recording.FLAC") == AudioContainer::Flac);
    EXPECT(detect_audio_container("arbitrary", "recording.ogg") == AudioContainer::OggVorbis);
    EXPECT(detect_audio_container("arbitrary", "recording.m4a") == AudioContainer::Mp4M4a);
    EXPECT(detect_audio_container("arbitrary", "recording.xyz") == AudioContainer::Unknown);
}

// The M4A fixture through the AAC route of this platform.
void check_m4a(const std::filesystem::path& fixture_dir) {
    const std::string m4a = read_fixture(fixture_dir, "sine_440hz.m4a");
    const auto r_m4a = decode_audio_to_pcm16k(m4a, "sine_440hz.m4a");
#if defined(__APPLE__)
    EXPECT(r_m4a.ok());
    check_finite_and_440hz(r_m4a.value);
#elif defined(_WIN32)
    // The helper is tona.exe, started without PATH: where Windows has the AAC decoder and the build's tona.exe imports
    // no DLL beyond Windows (static release, or shared OpenSSL loaded late), the M4A decodes. Otherwise (N editions
    // without Media Foundation, a dev build with shared OpenSSL) the answer is UnsupportedFormat with its message.
    // TONA_REQUIRE_M4A=1 makes it mandatory whatever the build: the proof run against the tona.exe of a release
    const bool required = std::getenv("TONA_REQUIRE_M4A") != nullptr;
#if defined(TONA_HELPER_NEEDS_NO_PATH)
    const bool must_decode = required || !tona::audio::test::lacks_aac_decoder();
#else
    const bool must_decode = required;
#endif
    if (must_decode) EXPECT(r_m4a.ok());
    if (r_m4a.ok()) {
        check_finite_and_440hz(r_m4a.value);
    } else {
        EXPECT(r_m4a.error.kind == AudioErrorKind::UnsupportedFormat && !r_m4a.error.message.empty());
    }
#else
    if (tona::test::kHelperCannotStart) {
        // The container is read in this process above; the AAC helper child cannot start under the sanitizer (its
        // 1 GiB address-space limit excludes the shadow memory), so its answer says nothing here. The AAC decoder
        // runs under the sanitizer in test_aac_system_library (audio_containers).
        tona::test::note_skipped_under_asan("the AAC helper result of the M4A file", "the helper cannot start");
    } else {
        EXPECT(r_m4a.ok() || r_m4a.error.kind == AudioErrorKind::UnsupportedFormat);
        EXPECT(r_m4a.ok() || r_m4a.error.code == "unsupported_audio_format");
        EXPECT(r_m4a.ok() || r_m4a.error.message.starts_with("AAC audio is not readable on this system"));
    }
#endif
}

void test_native_codec_fixtures(const std::filesystem::path& fixture_dir) {
    const std::string wav = read_fixture(fixture_dir, "sine_440hz.wav");
    const auto r_wav = decode_audio_to_pcm16k(wav, "sine_440hz.wav");
    EXPECT(r_wav.ok());
    check_finite_and_440hz(r_wav.value);

    const std::string mp3 = read_fixture(fixture_dir, "sine_440hz.mp3");
    const auto r_mp3 = decode_audio_to_pcm16k(mp3, "sine_440hz.mp3");
    EXPECT(r_mp3.ok());
    check_finite_and_440hz(r_mp3.value);
    // Magic-only detection without filename extension works identically.
    const auto r_mp3_noext = decode_audio_to_pcm16k(mp3);
    EXPECT(r_mp3_noext.ok() && r_mp3_noext.value == r_mp3.value);

    // Strip ID3v2 header to verify raw MPEG frame-sync detection too.
    const size_t sync = mp3.find("\xFF\xFB");
    EXPECT(sync != std::string::npos);
    const auto r_mp3_raw = decode_audio_to_pcm16k(std::string_view(mp3).substr(sync));
    EXPECT(r_mp3_raw.ok());
    check_finite_and_440hz(r_mp3_raw.value);

    const std::string flac = read_fixture(fixture_dir, "sine_440hz.flac");
    const auto r_flac = decode_audio_to_pcm16k(flac, "sine_440hz.flac");
    EXPECT(r_flac.ok());
    check_finite_and_440hz(r_flac.value);

    const std::string ogg = read_fixture(fixture_dir, "sine_440hz.ogg");
    const auto r_ogg = decode_audio_to_pcm16k(ogg, "sine_440hz.ogg");
    EXPECT(r_ogg.ok());
    check_finite_and_440hz(r_ogg.value);

    const std::string opus = read_fixture(fixture_dir, "sine_440hz.opus");
    const auto r_opus = decode_audio_to_pcm16k(opus, "sine_440hz.opus");
    EXPECT(r_opus.ok());
    check_finite_and_440hz(r_opus.value);
    const auto r_opus_as_ogg = decode_audio_to_pcm16k(opus, "voice.ogg");
    EXPECT(r_opus_as_ogg.ok() && r_opus_as_ogg.value == r_opus.value);

    // Cap enforcement aborts streaming decode before unbounded allocation for every codec.
    EXPECT(!decode_audio_to_pcm16k(mp3, "a.mp3", 200).ok() &&
           decode_audio_to_pcm16k(mp3, "a.mp3", 200).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(!decode_audio_to_pcm16k(flac, "a.flac", 200).ok() &&
           decode_audio_to_pcm16k(flac, "a.flac", 200).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(!decode_audio_to_pcm16k(ogg, "a.ogg", 200).ok() &&
           decode_audio_to_pcm16k(ogg, "a.ogg", 200).error.kind == AudioErrorKind::PayloadTooLarge);
    EXPECT(!decode_audio_to_pcm16k(opus, "a.opus", 200).ok() &&
           decode_audio_to_pcm16k(opus, "a.opus", 200).error.kind == AudioErrorKind::PayloadTooLarge);

    check_m4a(fixture_dir);
}

void test_malformed_and_unsupported_inputs() {
    EXPECT(!decode_wav_mono("not-a-wav").ok());
    EXPECT(!decode_wav_mono(make_wav(1, 0, 16000, 16, "xx")).ok());
    EXPECT(!decode_wav_mono(make_wav(1, 1, 500, 16, "xx")).ok());
    EXPECT(!decode_wav_mono(make_wav(6, 1, 16000, 16, "xx")).ok());
    EXPECT(!decode_wav_mono(make_wav(1, 1, 16000, 16, "")).ok());
    EXPECT(!decode_audio_to_pcm16k("").ok());

    const auto bad_mp3 = decode_audio_to_pcm16k("ID3dummy-mp3-bytes", "clip.mp3");
    EXPECT(!bad_mp3.ok() && bad_mp3.error.kind == AudioErrorKind::InvalidInput);
    const auto bad_flac = decode_audio_to_pcm16k("fLaCtruncated-garbage", "clip.flac");
    EXPECT(!bad_flac.ok() && bad_flac.error.kind == AudioErrorKind::InvalidInput);
    const auto bad_ogg = decode_audio_to_pcm16k("OggS\x00\x02truncated", "clip.ogg");
    EXPECT(!bad_ogg.ok() && bad_ogg.error.kind == AudioErrorKind::InvalidInput);

    // Unsupported containers and non-audio playlists return UnsupportedFormat cleanly (zero subprocesses).
    const auto webm = decode_audio_to_pcm16k(std::string_view("\x1A\x45\xDF\xA3\x93\x42", 6), "clip.webm");
    EXPECT(!webm.ok() && webm.error.kind == AudioErrorKind::InvalidInput);  // read by the WebM reader, then damaged

    const std::string hls =
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:10\n#EXTINF:10.0,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n";
    const auto r_hls = decode_audio_to_pcm16k(hls, "list.m3u8");
    EXPECT(!r_hls.ok() && r_hls.error.kind == AudioErrorKind::UnsupportedFormat);
    const std::string sdp =
        "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=x\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\nm=audio 5004 RTP/AVP 0\r\n";
    const auto r_sdp = decode_audio_to_pcm16k(sdp, "stream.sdp");
    EXPECT(!r_sdp.ok() && r_sdp.error.kind == AudioErrorKind::UnsupportedFormat);

    // Low-sample-rate 8-bit WAV whose resampled 16 kHz output exceeds kMaxDecodedSamples is rejected before allocation.
    const std::string low_rate_payload(7500000, static_cast<char>(128));
    const std::string low_rate_wav = make_wav(1, 1, 1000, 8, low_rate_payload);
    const auto capped = decode_audio_to_pcm16k(low_rate_wav, "long.wav");
    EXPECT(!capped.ok() && capped.error.kind == AudioErrorKind::PayloadTooLarge);
    const std::vector<float> big_in(7500000, 0.0f);
    EXPECT(resample_mono(big_in, 1000, 16000).empty());
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path fixture_dir =
        (argc > 1 && argv[1][0] != '\0') ? std::filesystem::path(argv[1]) : std::filesystem::path();
    return tona::test::run("test_audio_wav", [&] {
        test_pcm16_mono_and_stereo();
        test_other_bit_depths_and_extensible();
        test_resample_quality_and_streaming_equivalence();
        test_wav_streaming_parity_and_48k_duration_cap();
        test_container_detection();
        if (!fixture_dir.empty()) test_native_codec_fixtures(fixture_dir);
        test_malformed_and_unsupported_inputs();
    });
}
