// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for native in-process OGG Opus decoding (RFC 3533 / RFC 7845 + libopus).
#include <opus_multistream.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <string>
#include <vector>

#include "media/audio/alac_decode.h"
#include "media/audio/container_decode.h"
#include "media/audio/native_decode.h"
#include "media/audio/opus_decode.h"
#include "media/audio/wav.h"
#include "testing/test_support.h"

using namespace tona::audio;

namespace {

constexpr int kOpusRate = 48000;
constexpr int kFrameSamples = 960;  // 20 ms at 48 kHz

void push_u16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFU));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFU));
}

void push_u32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFU));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFU));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFU));
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFU));
}

void push_u64(std::vector<uint8_t>& v, uint64_t x) {
    push_u32(v, static_cast<uint32_t>(x & 0xFFFFFFFFULL));
    push_u32(v, static_cast<uint32_t>((x >> 32) & 0xFFFFFFFFULL));
}

uint32_t ogg_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0;
    for (size_t i = 0; i < len; i++) {
        crc ^= static_cast<uint32_t>(data[i]) << 24;
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x80000000U) != 0 ? ((crc << 1) ^ 0x04C11DB7U) : (crc << 1);
        }
    }
    return crc;
}

std::string make_ogg_page(uint8_t header_type, int64_t granule, uint32_t serial, uint32_t seq,
                          const std::vector<uint8_t>& segs, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> page;
    page.insert(page.end(), {'O', 'g', 'g', 'S', 0, header_type});
    push_u64(page, static_cast<uint64_t>(granule));
    push_u32(page, serial);
    push_u32(page, seq);
    push_u32(page, 0);  // CRC placeholder
    page.push_back(static_cast<uint8_t>(segs.size()));
    page.insert(page.end(), segs.begin(), segs.end());
    page.insert(page.end(), payload.begin(), payload.end());
    const uint32_t crc = ogg_crc32(page.data(), page.size());
    page[22] = static_cast<uint8_t>(crc & 0xFFU);
    page[23] = static_cast<uint8_t>((crc >> 8) & 0xFFU);
    page[24] = static_cast<uint8_t>((crc >> 16) & 0xFFU);
    page[25] = static_cast<uint8_t>((crc >> 24) & 0xFFU);
    return std::string(reinterpret_cast<const char*>(page.data()), page.size());
}

std::string make_packet_page(uint8_t header_type, int64_t granule, uint32_t serial, uint32_t seq,
                             const std::vector<std::vector<uint8_t>>& packets) {
    std::vector<uint8_t> segs;
    std::vector<uint8_t> payload;
    for (const auto& pkt : packets) {
        size_t rem = pkt.size();
        while (rem >= 255) {
            segs.push_back(255);
            rem -= 255;
        }
        segs.push_back(static_cast<uint8_t>(rem));
        payload.insert(payload.end(), pkt.begin(), pkt.end());
    }
    return make_ogg_page(header_type, granule, serial, seq, segs, payload);
}

std::vector<uint8_t> make_opus_head(uint8_t channels, uint16_t pre_skip, int16_t gain_q78 = 0, uint8_t family = 0,
                                    uint8_t streams = 1, uint8_t coupled = 0) {
    std::vector<uint8_t> h = {'O', 'p', 'u', 's', 'H', 'e', 'a', 'd', 1, channels};
    push_u16(h, pre_skip);
    push_u32(h, kOpusRate);
    push_u16(h, static_cast<uint16_t>(gain_q78));
    h.push_back(family);
    if (family != 0) {
        h.push_back(streams);
        h.push_back(coupled);
        for (uint8_t c = 0; c < channels; c++) h.push_back(c);
    }
    return h;
}

std::vector<uint8_t> make_opus_tags(size_t extra_vendor_bytes = 0) {
    std::vector<uint8_t> t = {'O', 'p', 'u', 's', 'T', 'a', 'g', 's'};
    const uint32_t vlen = static_cast<uint32_t>(4 + extra_vendor_bytes);
    push_u32(t, vlen);
    t.insert(t.end(), {'t', 'o', 'n', 'a'});
    t.insert(t.end(), extra_vendor_bytes, static_cast<uint8_t>('x'));
    push_u32(t, 0);  // 0 user comments
    return t;
}

struct EncodedOpus {
    std::vector<std::vector<uint8_t>> packets;
    uint16_t pre_skip = 0;
    uint64_t total_decoded = 0;
};

EncodedOpus encode_sine_opus(int channels, size_t signal_frames, float amp, bool invert_right = false) {
    const int streams = (channels <= 2) ? 1 : (channels + 1) / 2;
    const int coupled = channels / 2;
    std::array<unsigned char, 8> map{};
    for (int c = 0; c < channels; c++) map[static_cast<size_t>(c)] = static_cast<unsigned char>(c);

    int err = OPUS_OK;
    OpusMSEncoder* enc = opus_multistream_encoder_create(kOpusRate, channels, streams, coupled, map.data(),
                                                         OPUS_APPLICATION_AUDIO, &err);
    EXPECT(enc != nullptr && err == OPUS_OK);
    if (!enc) return {};
    opus_int32 lookahead = 0;
    EXPECT(opus_multistream_encoder_ctl(enc, OPUS_GET_LOOKAHEAD(&lookahead)) == OPUS_OK);

    EncodedOpus out;
    out.pre_skip = static_cast<uint16_t>(lookahead);
    const size_t padded_frames = ((signal_frames + out.pre_skip + kFrameSamples - 1) / kFrameSamples) * kFrameSamples;
    std::vector<float> pcm(padded_frames * static_cast<size_t>(channels), 0.0f);
    for (size_t i = 0; i < signal_frames; i++) {
        const float s =
            amp * static_cast<float>(std::sin(2.0 * std::numbers::pi * 440.0 * static_cast<double>(i) / kOpusRate));
        for (int c = 0; c < channels; c++) {
            const float sign = (invert_right && c == 1) ? -1.0f : 1.0f;
            pcm[i * static_cast<size_t>(channels) + static_cast<size_t>(c)] = s * sign;
        }
    }

    std::vector<uint8_t> pkt(4000);
    for (size_t off = 0; off < padded_frames; off += kFrameSamples) {
        const opus_int32 nbytes =
            opus_multistream_encode_float(enc, pcm.data() + off * static_cast<size_t>(channels), kFrameSamples,
                                          pkt.data(), static_cast<opus_int32>(pkt.size()));
        EXPECT(nbytes > 0);
        out.packets.emplace_back(pkt.begin(), pkt.begin() + nbytes);
        out.total_decoded += kFrameSamples;
    }
    opus_multistream_encoder_destroy(enc);
    return out;
}

std::string wrap_ogg_opus(const std::vector<uint8_t>& head, const std::vector<uint8_t>& tags,
                          const std::vector<std::vector<uint8_t>>& packets, int64_t eos_granule,
                          uint32_t serial = 0x11223344U) {
    std::string s;
    s += make_packet_page(0x02, 0, serial, 0, {head});
    s += make_packet_page(0x00, 0, serial, 1, {tags});
    s += make_packet_page(0x04, eos_granule, serial, 2, packets);
    return s;
}

double tone_magnitude(const std::vector<float>& pcm, double freq_hz) {
    if (pcm.empty()) return 0.0;
    double re = 0.0;
    double im = 0.0;
    const double step = 2.0 * std::numbers::pi * freq_hz / static_cast<double>(kTargetSampleRate);
    for (size_t i = 0; i < pcm.size(); i++) {
        const double a = step * static_cast<double>(i);
        re += static_cast<double>(pcm[i]) * std::cos(a);
        im += static_cast<double>(pcm[i]) * std::sin(a);
    }
    return 2.0 * std::hypot(re, im) / static_cast<double>(pcm.size());
}

double rms_energy(const std::vector<float>& pcm) {
    if (pcm.empty()) return 0.0;
    double sum = 0.0;
    for (float s : pcm) sum += static_cast<double>(s) * s;
    return std::sqrt(sum / static_cast<double>(pcm.size()));
}

void check_440hz(const std::vector<float>& pcm, size_t expected_len) {
    EXPECT(pcm.size() >= expected_len - 2 && pcm.size() <= expected_len + 2);
    for (float s : pcm) EXPECT(std::isfinite(s) && s >= -1.0f && s <= 1.0f);
    const double m440 = tone_magnitude(pcm, 440.0);
    const double m1000 = tone_magnitude(pcm, 1000.0);
    EXPECT(m440 > 0.25);
    EXPECT(m440 > m1000 * 4.0);
}

void test_mono_roundtrip_and_sniffing() {
    constexpr size_t kFrames48k = 9600;  // 200 ms -> 3200 samples at 16 kHz
    const EncodedOpus enc = encode_sine_opus(1, kFrames48k, 0.7f);
    const std::string ogg = wrap_ogg_opus(make_opus_head(1, enc.pre_skip), make_opus_tags(), enc.packets,
                                          static_cast<int64_t>(kFrames48k + enc.pre_skip));

    EXPECT(detect_audio_container(ogg, "voice.opus") == AudioContainer::OggOpus);
    EXPECT(detect_audio_container(ogg, "voice.ogg") == AudioContainer::OggOpus);
    EXPECT(detect_audio_container(ogg) == AudioContainer::OggOpus);

    const auto r_opus = decode_audio_to_pcm16k(ogg, "voice.opus");
    EXPECT(r_opus.ok());
    check_440hz(r_opus.value, 3200);
    EXPECT(rms_energy(r_opus.value) > 0.35);

    const auto r_ogg_ext = decode_audio_to_pcm16k(ogg, "voice.ogg");
    EXPECT(r_ogg_ext.ok() && r_ogg_ext.value == r_opus.value);
    const auto r_noext = decode_audio_to_pcm16k(ogg);
    EXPECT(r_noext.ok() && r_noext.value == r_opus.value);

    const auto capped = decode_audio_to_pcm16k(ogg, "voice.opus", 200);
    EXPECT(!capped.ok() && capped.error.kind == AudioErrorKind::PayloadTooLarge &&
           capped.error.code == "audio_too_long");
}

void test_stereo_and_multichannel_family1() {
    constexpr size_t kFrames48k = 9600;
    const EncodedOpus st = encode_sine_opus(2, kFrames48k, 0.7f, false);
    const std::string st_ogg = wrap_ogg_opus(make_opus_head(2, st.pre_skip), make_opus_tags(), st.packets,
                                             static_cast<int64_t>(kFrames48k + st.pre_skip));
    const auto r_st = decode_opus_pcm16k(st_ogg);
    EXPECT(r_st.ok());
    check_440hz(r_st.value, 3200);

    // Inverted right channel cancels to near-zero after mono downmix.
    const EncodedOpus inv = encode_sine_opus(2, kFrames48k, 0.7f, true);
    const std::string inv_ogg = wrap_ogg_opus(make_opus_head(2, inv.pre_skip), make_opus_tags(), inv.packets,
                                              static_cast<int64_t>(kFrames48k + inv.pre_skip));
    const auto r_inv = decode_opus_pcm16k(inv_ogg);
    EXPECT(r_inv.ok() && rms_energy(r_inv.value) < 0.05);

    // Channel mapping family 1 (4-channel quad: 2 coupled streams).
    const EncodedOpus q = encode_sine_opus(4, kFrames48k, 0.7f, false);
    const std::string q_ogg = wrap_ogg_opus(make_opus_head(4, q.pre_skip, 0, 1, 2, 2), make_opus_tags(), q.packets,
                                            static_cast<int64_t>(kFrames48k + q.pre_skip));
    const auto r_q = decode_opus_pcm16k(q_ogg);
    EXPECT(r_q.ok());
    check_440hz(r_q.value, 3200);
}

void test_output_gain_and_granule_trimming() {
    constexpr size_t kFrames48k = 9600;
    const EncodedOpus enc = encode_sine_opus(1, kFrames48k, 0.6f);
    const int64_t full_granule = static_cast<int64_t>(kFrames48k + enc.pre_skip);

    const auto r_unity = decode_opus_pcm16k(
        wrap_ogg_opus(make_opus_head(1, enc.pre_skip, 0), make_opus_tags(), enc.packets, full_granule));
    const auto r_att = decode_opus_pcm16k(
        wrap_ogg_opus(make_opus_head(1, enc.pre_skip, -1536), make_opus_tags(), enc.packets, full_granule));
    const auto r_boost = decode_opus_pcm16k(
        wrap_ogg_opus(make_opus_head(1, enc.pre_skip, 3072), make_opus_tags(), enc.packets, full_granule));
    EXPECT(r_unity.ok() && r_att.ok() && r_boost.ok());
    const double ratio = rms_energy(r_att.value) / rms_energy(r_unity.value);
    EXPECT(ratio > 0.45 && ratio < 0.56);  // -6.0 dB => ~0.501
    for (float s : r_boost.value) EXPECT(std::isfinite(s) && s >= -1.0f && s <= 1.0f);

    // Trim end to half duration via EOS granule_position.
    const int64_t half_granule = static_cast<int64_t>(kFrames48k / 2 + enc.pre_skip);
    const auto r_half =
        decode_opus_pcm16k(wrap_ogg_opus(make_opus_head(1, enc.pre_skip), make_opus_tags(), enc.packets, half_granule));
    EXPECT(r_half.ok());
    check_440hz(r_half.value, 1600);
}

void test_multipage_continuation_and_interleaved_serials() {
    constexpr size_t kFrames48k = 9600;
    const EncodedOpus enc = encode_sine_opus(1, kFrames48k, 0.7f);
    const uint32_t serial = 0xCAFEBABEU;
    std::string ogg;
    ogg += make_packet_page(0x02, 0, serial, 0, {make_opus_head(1, enc.pre_skip)});

    // Multi-page OpusTags spanning 3 pages (continuation flags) skipped without large allocation.
    const std::vector<uint8_t> big_tags = make_opus_tags(700);
    ogg += make_ogg_page(0x00, 0, serial, 1, {255}, std::vector<uint8_t>(big_tags.begin(), big_tags.begin() + 255));
    ogg +=
        make_ogg_page(0x01, 0, serial, 2, {255}, std::vector<uint8_t>(big_tags.begin() + 255, big_tags.begin() + 510));
    const std::vector<uint8_t> tail(big_tags.begin() + 510, big_tags.end());
    ogg += make_ogg_page(0x01, 0, serial, 3, {static_cast<uint8_t>(tail.size())}, tail);

    // Interleaved page from another logical bitstream is ignored cleanly.
    ogg += make_packet_page(0x00, 0, 0xDEADBEEFU, 0, {{'x', 'y', 'z'}});

    // Split audio packets across two pages; omit EOS on a truncated variant as well.
    const size_t split = enc.packets.size() / 2;
    const std::vector<std::vector<uint8_t>> p1(enc.packets.begin(),
                                               enc.packets.begin() + static_cast<ptrdiff_t>(split));
    const std::vector<std::vector<uint8_t>> p2(enc.packets.begin() + static_cast<ptrdiff_t>(split), enc.packets.end());
    ogg += make_packet_page(0x00, static_cast<int64_t>(split * kFrameSamples), serial, 4, p1);
    const std::string truncated = ogg;
    ogg += make_packet_page(0x04, static_cast<int64_t>(kFrames48k + enc.pre_skip), serial, 5, p2);

    const auto full = decode_opus_pcm16k(ogg);
    EXPECT(full.ok());
    check_440hz(full.value, 3200);

    const auto trunc_res = decode_opus_pcm16k(truncated);
    EXPECT(trunc_res.ok() && !trunc_res.value.empty());
}

void test_malformed_and_dos_inputs() {
    EXPECT(!decode_audio_to_pcm16k("not-an-ogg", "clip.opus").ok());
    EXPECT(!decode_opus_pcm16k("OggS\x01\x02truncated").ok());

    const uint32_t ser = 1;
    // Missing BOS flag on first page.
    EXPECT(!decode_opus_pcm16k(make_packet_page(0x00, 0, ser, 0, {make_opus_head(1, 0)})).ok());

    // Invalid OpusHead variations: version 0, version 0x10, 0 channels, 9 channels, family 0 with 3 ch, bad family 2.
    for (const auto& bad_head : std::vector<std::vector<uint8_t>>{
             {'O', 'p', 'u', 's', 'H', 'e', 'a', 'd', 1},
             {'O', 'p', 'u', 's', 'H', 'e', 'a', 'd', 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
             {'O', 'p', 'u', 's', 'H', 'e', 'a', 'd', 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
             make_opus_head(0, 0),
             make_opus_head(9, 0),
             make_opus_head(3, 0, 0, 0),
             make_opus_head(2, 0, 0, 2, 1, 1),
             make_opus_head(2, 0, 0, 1, 0, 0),
             make_opus_head(2, 0, 0, 1, 1, 2),
         }) {
        const std::string s = wrap_ogg_opus(bad_head, make_opus_tags(), {{0xF8}}, 960, ser);
        const auto r = decode_opus_pcm16k(s);
        EXPECT(!r.ok() && r.error.kind == AudioErrorKind::InvalidInput);
    }

    // Bad OpusTags magic, missing tags (EOS on head), bad continuation on tags.
    const auto head = make_opus_head(1, 0);
    EXPECT(!decode_opus_pcm16k(make_packet_page(0x06, 0, ser, 0, {head})).ok());
    EXPECT(!decode_opus_pcm16k(wrap_ogg_opus(head, {'B', 'a', 'd', 'T', 'a', 'g', 's', '!'}, {{0xF8}}, 960, ser)).ok());
    std::string bad_cont;
    bad_cont += make_packet_page(0x02, 0, ser, 0, {head});
    bad_cont += make_packet_page(0x01, 0, ser, 1, {make_opus_tags()});
    EXPECT(!decode_opus_pcm16k(bad_cont).ok());

    // Pre-skip exceeds decoded samples and granule smaller than pre-skip.
    const EncodedOpus tiny = encode_sine_opus(1, 960, 0.5f);
    EXPECT(
        !decode_opus_pcm16k(wrap_ogg_opus(make_opus_head(1, 60000), make_opus_tags(), tiny.packets, 1920, ser)).ok());
    EXPECT(!decode_opus_pcm16k(wrap_ogg_opus(make_opus_head(1, 500), make_opus_tags(), tiny.packets, 400, ser)).ok());

    // Oversized audio packet (> 256 KiB) rejected cleanly before unbounded allocation.
    std::string giant;
    giant += make_packet_page(0x02, 0, ser, 0, {head});
    giant += make_packet_page(0x00, 0, ser, 1, {make_opus_tags()});
    const std::vector<uint8_t> full_segs(255, 255);
    const std::vector<uint8_t> full_payload(size_t{255} * size_t{255}, 0xAA);
    for (uint32_t seq = 2; seq < 8; seq++) {
        giant += make_ogg_page(seq == 2 ? 0x00 : 0x01, -1, ser, seq, full_segs, full_payload);
    }
    const auto r_giant = decode_opus_pcm16k(giant);
    EXPECT(!r_giant.ok() && r_giant.error.kind == AudioErrorKind::InvalidInput);
}

void test_aiff_and_alac_and_webm_bounds() {
    // AIFF SSND chunk declaring 0xFFFFFFFF bytes must stop after the tail instead of wrapping on 32-bit targets.
    std::string aiff_big(
        "FORM\x00\x00\x00\x10"
        "AIFF"
        "SSND\xff\xff\xff\xff"
        "\x00\x00\x00\x00\x00\x00\x00\x00",
        28);
    EXPECT(!decode_aiff_caf_pcm16k(aiff_big, kMaxDecodedSamples).ok());

    // WebM known-size Cluster whose child block spills past the Cluster end into a trailing element must not overrun.
    std::string webm;
    webm.append("\x1a\x45\xdf\xa3\x84\x42\x82\x84webm", 12);              // EBML header with DocType=webm
    webm.append("\x18\x53\x80\x67\x01\xff\xff\xff\xff\xff\xff\xff", 12);  // unknown-size Segment
    webm.append("\x16\x54\xae\x6b\x80", 5);                               // empty Tracks
    webm.append("\x1f\x43\xb6\x75\x84\xa3\x90", 7);  // Cluster (size 4) + SimpleBlock (size 16 > 4)
    webm.append(20, '\x00');
    EXPECT(!decode_webm_pcm16k(webm, kMaxDecodedSamples).ok());

    // 32-bit ALAC cookie + crafted compressed packet must not trigger signed overflow UB in lpc_predict.
    std::string cookie(24, '\x00');
    cookie[3] = 8;   // frame_length = 8
    cookie[5] = 32;  // bit_depth = 32
    cookie[6] = 40;  // pb
    cookie[7] = 10;  // mb
    cookie[8] = 14;  // kb
    cookie[9] = 1;   // mono
    cookie[22] = 0xac;
    cookie[23] = 0x44;  // 44100 Hz
    std::string pkt(32, '\xff');
    pkt[0] = 0x00;  // SCE tag + zero header
    std::vector<int32_t> pcm;
    size_t frames = 0;
    AlacConfig cfg;
    EXPECT(parse_alac_cookie(cookie, cfg));
    AlacDecoder dec(cfg);
    (void)dec.decode_packet(pkt, pcm, frames);
}

}  // namespace

int main() {
    return tona::test::run("test_audio_opus", [&] {
        test_mono_roundtrip_and_sniffing();
        test_stereo_and_multichannel_family1();
        test_output_gain_and_granule_trimming();
        test_multipage_continuation_and_interleaved_serials();
        test_malformed_and_dos_inputs();
        test_aiff_and_alac_and_webm_bounds();
    });
}
