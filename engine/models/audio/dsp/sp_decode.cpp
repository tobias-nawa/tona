// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/dsp/sp_decode.h"

#include <algorithm>
#include <string_view>

namespace tona::models::audio::dsp {

namespace {

constexpr std::string_view kSpSpace = "\xE2\x96\x81";  // U+2581 LOWER ONE EIGHTH BLOCK

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

bool decode_byte_token(std::string_view piece, char& byte_out) {
    if (piece.size() != 6 || !piece.starts_with("<0x") || piece[5] != '>') return false;
    const int hi = hex_nibble(piece[3]);
    const int lo = hex_nibble(piece[4]);
    if (hi < 0 || lo < 0) return false;
    byte_out = static_cast<char>((hi << 4) | lo);
    return true;
}

bool is_special_piece(std::string_view piece) {
    if (piece.empty()) return true;
    if (piece.size() >= 4 && piece.starts_with("<|") && piece.ends_with("|>")) return true;
    return piece == "<unk>" || piece == "<pad>" || piece == "<blank>" || piece == "<s>" || piece == "</s>";
}

struct WordAccum {
    std::string text;
    int64_t t0 = 0;
    int64_t t1 = 0;
    std::vector<AudioWord>& words;
};

void flush_word(WordAccum& acc) {
    if (acc.text.empty()) return;
    acc.words.push_back(AudioWord{std::move(acc.text), acc.t0, acc.t1});
    acc.text.clear();
}

void append_decoded_piece(std::string_view piece, int64_t t0, int64_t t1, WordAccum& acc) {
    char raw_byte = 0;
    if (decode_byte_token(piece, raw_byte)) {
        if (raw_byte == ' ') {
            flush_word(acc);
            return;
        }
        if (acc.text.empty()) acc.t0 = t0;
        acc.text.push_back(raw_byte);
        acc.t1 = std::max(acc.t1, t1);
        return;
    }

    size_t pos = 0;
    while (pos < piece.size()) {
        const size_t sp = piece.find(kSpSpace, pos);
        if (sp == pos) {
            flush_word(acc);
            pos += kSpSpace.size();
            continue;
        }
        const size_t end = (sp == std::string_view::npos) ? piece.size() : sp;
        if (acc.text.empty()) acc.t0 = t0;
        acc.text.append(piece.substr(pos, end - pos));
        acc.t1 = std::max(acc.t1, t1);
        pos = end;
    }
}

}  // namespace

std::string decode_sp_tokens(const std::vector<std::string>& vocab, const std::vector<TimedToken>& tokens,
                             const SpDecodeConfig& cfg, std::vector<AudioWord>& words_out) {
    words_out.clear();
    WordAccum acc{"", 0, 0, words_out};

    for (const auto& tok : tokens) {
        if (tok.id < 0 || static_cast<size_t>(tok.id) >= vocab.size()) continue;
        if (tok.id == cfg.blank_id || tok.id == cfg.unk_id) continue;
        const std::string_view piece = vocab[static_cast<size_t>(tok.id)];
        if (is_special_piece(piece)) continue;
        const int64_t t0 = cfg.offset_ms + static_cast<int64_t>(tok.start_frame) * cfg.frame_ms;
        const int64_t t1 = cfg.offset_ms + static_cast<int64_t>(tok.end_frame) * cfg.frame_ms;
        append_decoded_piece(piece, t0, std::max(t0, t1), acc);
    }
    flush_word(acc);

    std::string full;
    for (size_t i = 0; i < words_out.size(); ++i) {
        if (i > 0) full.push_back(' ');
        full.append(words_out[i].text);
    }
    return full;
}

}  // namespace tona::models::audio::dsp
