// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/audio/alac_decode.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace tona::audio {

namespace {

constexpr int kElementSce = 0;
constexpr int kElementCpe = 1;
constexpr int kElementLfe = 3;
constexpr int kElementDse = 4;
constexpr int kElementFil = 6;
constexpr int kElementEnd = 7;
constexpr int kRiceThreshold = 8;  // unary prefixes above this escape to a raw value
constexpr uint32_t kHistoryCap = 0xFFFF;

class BitReader {
public:
    explicit BitReader(std::string_view d) : d_(reinterpret_cast<const uint8_t*>(d.data())), nbits_(d.size() * 8) {}

    uint32_t get(int n) {
        if (n <= 0) return 0;
        if (pos_ + static_cast<size_t>(n) > nbits_) {
            overrun_ = true;
            pos_ = nbits_;
            return 0;
        }
        const uint32_t v = read_at(pos_, n);
        pos_ += static_cast<size_t>(n);
        return v;
    }
    // Bits past the end read as zero and do not mark an overrun (the decoder may look ahead of the last symbol).
    uint32_t peek(int n) const {
        const size_t avail = nbits_ - pos_;
        if (avail >= static_cast<size_t>(n)) return read_at(pos_, n);
        if (avail == 0) return 0;
        return read_at(pos_, static_cast<int>(avail)) << (n - static_cast<int>(avail));
    }
    void skip(size_t n) {
        if (pos_ + n > nbits_) {
            overrun_ = true;
            pos_ = nbits_;
        } else {
            pos_ += n;
        }
    }
    void align() { pos_ = (pos_ + 7) & ~static_cast<size_t>(7); }
    bool overrun() const { return overrun_ || pos_ > nbits_; }
    size_t bits_left() const { return nbits_ - pos_; }

private:
    uint32_t read_at(size_t pos, int n) const {
        const size_t byte = pos >> 3;
        const int off = static_cast<int>(pos & 7U);
        const int need = off + n;
        const int nbytes = (need + 7) / 8;
        uint64_t v = 0;
        for (int i = 0; i < nbytes; i++) v = (v << 8) | d_[byte + static_cast<size_t>(i)];
        v >>= (nbytes * 8 - need);
        return static_cast<uint32_t>(v & ((1ULL << n) - 1ULL));
    }

    const uint8_t* d_;
    size_t nbits_;
    size_t pos_ = 0;
    bool overrun_ = false;
};

int32_t sign_extend(uint32_t v, int bits) {
    if (bits < 1) return 0;  // a width of a crafted file; the callers reject it, this keeps the shift defined
    if (bits >= 32) return static_cast<int32_t>(v);
    const uint32_t m = 1U << (bits - 1);
    v &= (m << 1) - 1U;
    return static_cast<int32_t>((v ^ m) - m);
}

int ilog2(uint32_t v) {
    int r = 0;
    while (v >>= 1) r++;
    return r;
}

uint32_t be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | p[3];
}

bool config_from(const uint8_t* p, AlacConfig& out) {
    AlacConfig c;
    c.frame_length = be32(p);
    c.bit_depth = p[5];
    c.pb = p[6];
    c.mb = p[7];
    c.kb = p[8];
    c.channels = p[9];
    c.sample_rate = be32(p + 20);
    const bool depth_ok = c.bit_depth == 16 || c.bit_depth == 20 || c.bit_depth == 24 || c.bit_depth == 32;
    if (c.frame_length == 0 || c.frame_length > kAlacMaxFrameLength || !depth_ok || c.channels == 0 ||
        c.channels > kAlacMaxChannels || c.sample_rate < 1000 || c.sample_rate > 384000 || c.kb > 31) {
        return false;
    }
    out = c;
    return true;
}

// Reads one Golomb-Rice symbol with the escape rule of the format.
uint32_t decode_scalar(BitReader& br, int k, int bps) {
    uint32_t x = 0;
    while (x < 9 && br.get(1) != 0 && !br.overrun()) x++;
    if (x > kRiceThreshold) return br.get(bps);
    if (k != 1) {
        const uint32_t extra = br.peek(k);
        x = (x << k) - x;
        if (extra > 1) {
            x += extra - 1;
            br.skip(static_cast<size_t>(k));
        } else {
            br.skip(static_cast<size_t>(std::max(0, k - 1)));
        }
    }
    return x;
}

bool rice_decompress(BitReader& br, std::vector<int32_t>& out, size_t n, int bps, uint32_t mult,
                     const AlacConfig& cfg) {
    uint32_t history = cfg.mb;
    uint32_t sign_modifier = 0;
    size_t x = 0;
    while (x < n) {
        if (br.overrun()) return false;
        int k = std::min(ilog2((history >> 9) + 3), static_cast<int>(cfg.kb));
        const uint32_t xm = sign_modifier + decode_scalar(br, k, bps);
        int32_t val = static_cast<int32_t>((xm + 1) / 2);
        if ((xm & 1U) != 0) val = -val;
        out[x++] = val;
        if (xm > kHistoryCap) {
            history = kHistoryCap;
        } else {
            history = history + xm * mult - ((history * mult) >> 9);
        }
        sign_modifier = 0;
        if (history < 128 && x < n) {
            k = std::min(7 - ilog2(history) + static_cast<int>((history + 16) >> 6), static_cast<int>(cfg.kb));
            const uint32_t run = decode_scalar(br, k, 16);
            if (run > 0) {
                // The format lets a run of zeros end exactly at the frame end (silence after speech); only a run past
                // it is damaged. Format: Apple's open-sourced ALAC codec (Apache-2.0), adaptive Golomb decoder; no code
                // copied.
                if (run > n - x) return false;
                std::fill_n(out.begin() + static_cast<std::ptrdiff_t>(x), run, 0);
                x += run;
            }
            if (run <= 0xFFFF) sign_modifier = 1;
            history = 0;
        }
    }
    return !br.overrun();
}

int sign_only(int32_t v) { return (v > 0) - (v < 0); }

struct LpcParams {
    int bps = 16;
    int order = 0;
    int quant = 0;
    std::array<int16_t, 32> coef{};
};

void lpc_predict(const std::vector<int32_t>& err, std::vector<int32_t>& out, size_t n, LpcParams& lp) {
    const int bps = lp.bps;
    const int order = lp.order;
    const int quant = lp.quant;
    auto& coef = lp.coef;
    out[0] = err[0];
    if (n <= 1) return;
    if (order == 0) {
        std::copy(err.begin() + 1, err.begin() + static_cast<std::ptrdiff_t>(n), out.begin() + 1);
        return;
    }
    const auto wrap = [bps](int64_t v) { return sign_extend(static_cast<uint32_t>(v), bps); };
    if (order == 31) {
        for (size_t i = 1; i < n; i++) out[i] = wrap(static_cast<int64_t>(out[i - 1]) + err[i]);
        return;
    }
    size_t i = 1;
    for (; i <= static_cast<size_t>(order) && i < n; i++) out[i] = wrap(static_cast<int64_t>(out[i - 1]) + err[i]);
    for (; i < n; i++) {
        const int32_t* pred = &out[i - static_cast<size_t>(order)];
        const int32_t d = out[i - static_cast<size_t>(order) - 1];
        int64_t acc = 0;
        for (int j = 0; j < order; j++) acc += (static_cast<int64_t>(pred[j]) - d) * coef[static_cast<size_t>(j)];
        acc = quant > 0 ? (acc + (1LL << (quant - 1))) >> quant : acc;
        int64_t error_val = err[i];
        out[i] = wrap(acc + d + error_val);
        const int64_t esign = sign_only(err[i]);
        if (esign == 0) continue;
        for (int j = 0; j < order && error_val * esign > 0; j++) {
            int64_t diff = static_cast<int64_t>(d) - pred[j];
            const int64_t sign = static_cast<int64_t>((diff > 0) - (diff < 0)) * esign;
            coef[static_cast<size_t>(j)] = static_cast<int16_t>(coef[static_cast<size_t>(j)] - sign);
            diff *= sign;
            error_val -= (diff >> quant) * (j + 1);
        }
    }
}

}  // namespace

bool parse_alac_cookie(std::string_view cookie, AlacConfig& out) {
    const auto* p = reinterpret_cast<const uint8_t*>(cookie.data());
    if (cookie.size() == 24) return config_from(p, out);
    if (cookie.size() == 28 && be32(p) == 0) return config_from(p + 4, out);  // box payload: version word + config
    // Layout: [12-byte 'frma' atom]? ['alac' atom: size, "alac", 4-byte version, 24-byte config]. Take the last
    // "alac" tag that is followed by a zero version word and a valid config.
    for (size_t i = 0; i + 4 + 4 + 24 <= cookie.size(); i++) {
        if (std::memcmp(p + i, "alac", 4) != 0 || be32(p + i + 4) != 0) continue;
        if (config_from(p + i + 8, out)) return true;
    }
    return false;
}

AlacDecoder::AlacDecoder(const AlacConfig& cfg) : cfg_(cfg) {
    for (int c = 0; c < 2; c++) {
        err_[c].assign(cfg.frame_length, 0);
        out_[c].assign(cfg.frame_length, 0);
        extra_[c].assign(cfg.frame_length, 0);
    }
}

namespace {

struct Buffers {
    std::vector<int32_t>* err;
    std::vector<int32_t>* out;
    std::vector<uint32_t>* extra;
};

struct Mix {
    int shift = 0;
    int left_weight = 0;
};

struct ElementCtx {
    const AlacConfig& cfg;
    int channels;
    int extra_bits;
    size_t n;
};

// One compressed element: per-channel predictor headers, optional low bits, then residuals and the adaptive filter.
bool decode_compressed_channels(BitReader& br, const ElementCtx& ctx, Buffers& b, Mix& mix) {
    mix.shift = static_cast<int>(br.get(8));
    mix.left_weight = static_cast<int>(br.get(8));
    if (mix.shift > 31) return false;
    std::array<LpcParams, 2> lpc{};
    std::array<uint32_t, 2> mult{};
    const int bps = ctx.cfg.bit_depth - ctx.extra_bits + ctx.channels - 1;
    for (int c = 0; c < ctx.channels; c++) {
        LpcParams& lp = lpc[static_cast<size_t>(c)];
        if (br.get(4) != 0) return false;  // prediction type; only type 0 exists
        lp.bps = bps;
        lp.quant = static_cast<int>(br.get(4));
        mult[static_cast<size_t>(c)] = br.get(3) * ctx.cfg.pb / 4;
        lp.order = static_cast<int>(br.get(5));
        for (int i = lp.order - 1; i >= 0; i--) lp.coef[static_cast<size_t>(i)] = static_cast<int16_t>(br.get(16));
    }
    if (ctx.extra_bits != 0) {
        for (size_t i = 0; i < ctx.n; i++) {
            for (int c = 0; c < ctx.channels; c++) b.extra[c][i] = br.get(ctx.extra_bits);
        }
    }
    for (int c = 0; c < ctx.channels; c++) {
        const auto cs = static_cast<size_t>(c);
        if (!rice_decompress(br, b.err[c], ctx.n, bps, mult[cs], ctx.cfg)) return false;
        lpc_predict(b.err[c], b.out[c], ctx.n, lpc[cs]);
    }
    return true;
}

// Undoes the mid/side step of a stereo pair (left = side + (mid - side * weight >> shift), right = mid - ...).
void unmix_stereo(Buffers& b, size_t n, const Mix& mix) {
    for (size_t i = 0; i < n; i++) {
        int64_t a = b.out[0][i];
        int64_t d = b.out[1][i];
        a -= (d * mix.left_weight) >> mix.shift;
        d += a;
        b.out[0][i] = static_cast<int32_t>(d);
        b.out[1][i] = static_cast<int32_t>(a);
    }
}

void add_low_bits(Buffers& b, int channels, size_t n, int extra) {
    for (int c = 0; c < channels; c++) {
        for (size_t i = 0; i < n; i++) {
            b.out[c][i] = static_cast<int32_t>((static_cast<uint32_t>(b.out[c][i]) << extra) | b.extra[c][i]);
        }
    }
}

bool decode_element(BitReader& br, const AlacConfig& cfg, int channels, Buffers& b, size_t& samples) {
    br.skip(16);  // element instance tag and unused header bits
    const bool has_size = br.get(1) != 0;
    const int extra_bits = static_cast<int>(br.get(2)) << 3;
    const bool compressed = br.get(1) == 0;
    const int bps = cfg.bit_depth - extra_bits + channels - 1;
    if (bps > 32 || bps < 1) return false;
    size_t n = cfg.frame_length;
    if (has_size) n = br.get(32);
    if (n == 0 || n > cfg.frame_length) return false;
    Mix mix;
    int extra = extra_bits;
    if (compressed) {
        if (!decode_compressed_channels(br, ElementCtx{cfg, channels, extra_bits, n}, b, mix)) return false;
    } else {
        for (size_t i = 0; i < n; i++) {
            for (int c = 0; c < channels; c++) b.out[c][i] = sign_extend(br.get(cfg.bit_depth), cfg.bit_depth);
        }
        extra = 0;
    }
    if (br.overrun()) return false;
    if (channels == 2 && mix.left_weight != 0) unmix_stereo(b, n, mix);
    if (extra != 0) add_low_bits(b, channels, n, extra);
    samples = n;
    return true;
}

int element_channels(int tag) {
    if (tag == kElementCpe) return 2;
    return (tag == kElementSce || tag == kElementLfe) ? 1 : 0;
}

// Skips a data stream (DSE) or fill (FIL) element.
bool skip_filler(BitReader& br, int tag) {
    br.skip(4);  // element instance tag
    size_t count = 0;
    if (tag == kElementDse) {
        const bool align = br.get(1) != 0;
        count = br.get(8);
        if (count == 255) count += br.get(8);
        if (align) br.align();
    } else {
        count = br.get(4);
        if (count == 15) count += br.get(8);
    }
    br.skip(count * 8);
    return !br.overrun();
}

}  // namespace

namespace {

// Reads elements until END (or all channels are done) and copies each decoded channel into `planar`.
bool read_elements(BitReader& br, const AlacConfig& cfg, Buffers& bufs, std::vector<int32_t>& planar, size_t& frames) {
    const int total = cfg.channels;
    int ch_done = 0;
    while (ch_done < total) {
        const int tag = static_cast<int>(br.get(3));
        if (br.overrun()) return false;
        if (tag == kElementEnd) break;
        if (tag == kElementDse || tag == kElementFil) {
            if (!skip_filler(br, tag)) return false;
            continue;
        }
        const int ch = element_channels(tag);
        if (ch == 0 || ch_done + ch > total) return false;
        size_t samples = 0;
        if (!decode_element(br, cfg, ch, bufs, samples)) return false;
        if (frames != 0 && samples != frames) return false;
        frames = samples;
        for (int c = 0; c < ch; c++) {
            const auto dst = static_cast<std::ptrdiff_t>(static_cast<size_t>(ch_done + c) * cfg.frame_length);
            std::copy_n(bufs.out[c].begin(), samples, planar.begin() + dst);
        }
        ch_done += ch;
    }
    return ch_done == total && frames != 0;
}

}  // namespace

bool AlacDecoder::decode_packet(std::string_view packet, std::vector<int32_t>& interleaved, size_t& frames) {
    BitReader br(packet);
    const auto total = static_cast<size_t>(cfg_.channels);
    frames = 0;
    interleaved.clear();
    std::vector<int32_t> planar(total * cfg_.frame_length, 0);
    Buffers bufs{err_, out_, extra_};
    if (!read_elements(br, cfg_, bufs, planar, frames)) return false;
    interleaved.resize(frames * total);
    for (size_t c = 0; c < total; c++) {
        const int32_t* src = &planar[c * cfg_.frame_length];
        for (size_t i = 0; i < frames; i++) interleaved[i * total + c] = src[i];
    }
    return true;
}

}  // namespace tona::audio
