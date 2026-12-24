// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/mp4_demux.h"

#include <algorithm>
#include <cstring>

namespace tona::audio {

namespace {

constexpr size_t kMaxBoxes = 4096;
constexpr uint64_t kMaxSamples = 4ULL << 20;  // 4M packets are over 100 hours of ALAC

uint32_t rd32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | p[3];
}
uint64_t rd64(const uint8_t* p) { return (static_cast<uint64_t>(rd32(p)) << 32) | rd32(p + 4); }

struct Box {
    std::string type;
    std::string_view payload;
};

class Walker {
public:
    explicit Walker(std::string_view all) : all_(all) {}

    // Lists the direct children of `region`. Returns false on a malformed box.
    bool children(std::string_view region, std::vector<Box>& out) {
        size_t off = 0;
        while (off < region.size()) {
            if (++boxes_ > kMaxBoxes) return false;
            if (region.size() - off < 8) return false;
            const auto* p = reinterpret_cast<const uint8_t*>(region.data()) + off;
            uint64_t size = rd32(p);
            size_t hdr = 8;
            if (size == 1) {
                if (region.size() - off < 16) return false;
                size = rd64(p + 8);
                hdr = 16;
            } else if (size == 0) {
                size = region.size() - off;
            }
            if (size < hdr || size > region.size() - off) return false;
            out.push_back({std::string(reinterpret_cast<const char*>(p + 4), 4),
                           region.substr(off + hdr, static_cast<size_t>(size) - hdr)});
            off += static_cast<size_t>(size);
        }
        return true;
    }

private:
    std::string_view all_;
    size_t boxes_ = 0;
};

const Box* find(const std::vector<Box>& v, const char* type) {
    for (const Box& b : v) {
        if (b.type == type) return &b;
    }
    return nullptr;
}

struct Tables {
    std::vector<uint32_t> sizes;  // per sample; empty when uniform
    uint32_t uniform = 0;
    uint64_t count = 0;
    std::vector<uint64_t> chunk_offsets;
    struct Run {
        uint32_t first_chunk, per_chunk;
    };
    std::vector<Run> runs;
};

bool read_stsz(std::string_view d, Tables& t) {
    if (d.size() < 12) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(d.data());
    t.uniform = rd32(p + 4);
    t.count = rd32(p + 8);
    if (t.count > kMaxSamples) return false;
    if (t.uniform != 0) return true;
    if (d.size() - 12 < t.count * 4) return false;
    t.sizes.resize(static_cast<size_t>(t.count));
    for (uint64_t i = 0; i < t.count; i++) t.sizes[static_cast<size_t>(i)] = rd32(p + 12 + i * 4);
    return true;
}

bool read_chunk_offsets(std::string_view d, bool wide, Tables& t) {
    if (d.size() < 8) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(d.data());
    const uint64_t n = rd32(p + 4);
    const size_t w = wide ? 8 : 4;
    if (n > kMaxSamples || d.size() - 8 < n * w) return false;
    t.chunk_offsets.resize(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; i++)
        t.chunk_offsets[static_cast<size_t>(i)] = wide ? rd64(p + 8 + i * w) : rd32(p + 8 + i * w);
    return true;
}

bool read_stsc(std::string_view d, Tables& t) {
    if (d.size() < 8) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(d.data());
    const uint64_t n = rd32(p + 4);
    if (n > kMaxSamples || d.size() - 8 < n * 12) return false;
    for (uint64_t i = 0; i < n; i++) t.runs.push_back({rd32(p + 8 + i * 12), rd32(p + 12 + i * 12)});
    return true;
}

uint32_t samples_in_chunk(const Tables& t, size_t& ri, uint32_t chunk_no) {
    while (ri + 1 < t.runs.size() && t.runs[ri + 1].first_chunk <= chunk_no) ri++;
    return t.runs[ri].first_chunk <= chunk_no ? t.runs[ri].per_chunk : 0;
}

bool build_samples(const Tables& t, std::string_view all, std::vector<Mp4Sample>& out, std::string& error) {
    if (t.count == 0 || t.chunk_offsets.empty() || t.runs.empty()) {
        error = "the file has no audio samples (fragmented MP4 is not supported)";
        return false;
    }
    uint64_t index = 0;
    size_t ri = 0;
    const uint64_t cap = std::min<uint64_t>(t.count, all.size() / 2 + 1);
    for (size_t ci = 0; ci < t.chunk_offsets.size() && index < t.count; ci++) {
        const uint32_t per = samples_in_chunk(t, ri, static_cast<uint32_t>(ci + 1));
        uint64_t off = t.chunk_offsets[ci];
        for (uint32_t k = 0; k < per && index < t.count; k++, index++) {
            const uint32_t size = t.uniform != 0 ? t.uniform : t.sizes[static_cast<size_t>(index)];
            if (out.size() >= cap || size == 0) {
                error = "the audio sample tables are inconsistent";
                return false;
            }
            if (off > all.size() || size > all.size() - off) {
                error = "a sample lies outside the file (truncated)";
                return false;
            }
            out.push_back({off, size});
            off += size;
        }
    }
    return !out.empty();
}

// AudioSampleEntry: 6 reserved, 2 data-ref index, 8 reserved, 2 channels, 2 sample size, 4 skip, 4 rate (16.16).
bool read_sample_entry(std::string_view stsd, Walker& w, Mp4AudioTrack& track) {
    if (stsd.size() < 16) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(stsd.data());
    const uint32_t esize = rd32(p + 8);
    if (esize < 36 || esize > stsd.size() - 8) return false;
    track.codec.assign(reinterpret_cast<const char*>(p + 12), 4);
    const uint8_t* e = p + 8;
    track.channels = (static_cast<uint32_t>(e[24]) << 8) | e[25];
    track.sample_rate = rd32(e + 32) >> 16;
    std::vector<Box> kids;
    if (!w.children(stsd.substr(8 + 36, esize - 36), kids)) return true;  // codec stays known without a config
    for (const Box& b : kids) {
        if (b.type == "alac" || b.type == "esds") {
            track.codec_config.assign(b.payload);
            break;
        }
    }
    return true;
}

bool is_audio_track(const Box& trak, Walker& w, const Box*& stbl_out, std::vector<Box>& keep) {
    std::vector<Box> tk;
    if (!w.children(trak.payload, tk)) return false;
    const Box* mdia = find(tk, "mdia");
    if (mdia == nullptr) return false;
    std::vector<Box> md;
    if (!w.children(mdia->payload, md)) return false;
    const Box* hdlr = find(md, "hdlr");
    const Box* minf = find(md, "minf");
    if (hdlr == nullptr || minf == nullptr || hdlr->payload.size() < 12 || hdlr->payload.substr(8, 4) != "soun")
        return false;
    std::vector<Box> mi;
    if (!w.children(minf->payload, mi)) return false;
    const Box* stbl = find(mi, "stbl");
    if (stbl == nullptr) return false;
    keep.clear();
    if (!w.children(stbl->payload, keep)) return false;
    stbl_out = stbl;
    return true;
}

}  // namespace

namespace {

bool read_track(const std::vector<Box>& stbl_children, Walker& w, std::string_view all, Mp4AudioTrack& track,
                std::string& error) {
    const Box* stsd = find(stbl_children, "stsd");
    if (stsd == nullptr || !read_sample_entry(stsd->payload, w, track)) {
        error = "the audio sample description is damaged";
        return false;
    }
    const Box* stsz = find(stbl_children, "stsz");
    const Box* stsc = find(stbl_children, "stsc");
    const Box* co = find(stbl_children, "stco");
    const bool wide = co == nullptr;
    if (wide) co = find(stbl_children, "co64");
    Tables t;
    if (stsz == nullptr || stsc == nullptr || co == nullptr || !read_stsz(stsz->payload, t) ||
        !read_stsc(stsc->payload, t) || !read_chunk_offsets(co->payload, wide, t)) {
        error = "the audio sample tables are missing or damaged";
        return false;
    }
    return build_samples(t, all, track.samples, error);
}

}  // namespace

bool parse_mp4_audio(std::string_view bytes, Mp4AudioTrack& track, std::string& error) {
    Walker w(bytes);
    std::vector<Box> top;
    const Box* moov = nullptr;
    std::vector<Box> mv;
    if (w.children(bytes, top)) moov = find(top, "moov");
    if (moov == nullptr || !w.children(moov->payload, mv)) {
        error = "the MP4 box structure is damaged, truncated, or has no moov box";
        return false;
    }
    for (const Box& trak : mv) {
        const Box* stbl = nullptr;
        std::vector<Box> st;
        if (trak.type != "trak" || !is_audio_track(trak, w, stbl, st)) continue;
        return read_track(st, w, bytes, track, error);
    }
    error = "the file has no audio track";
    return false;
}

}  // namespace tona::audio
