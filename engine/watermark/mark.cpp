// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "watermark/mark.h"

#include <algorithm>
#include <cstring>

namespace tona::watermark {

// Finalizer of MurmurHash3 (public domain): a bijection with good avalanche. Not a cryptographic PRF; the key is
// public.
uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

uint64_t context_hash(const int32_t* tokens) {
    uint64_t h = kKey;
    for (int i = 0; i < kContext; i++) h = mix64(h + 0x9e3779b97f4a7c15ULL + (uint32_t)tokens[i]);
    return h;
}

uint32_t layer_bits(uint64_t ctx, int32_t token) {
    // Distinct tokens give distinct inputs and mix64 is a bijection, so no two candidates share a hash
    const uint64_t h = mix64(ctx ^ ((uint64_t)(uint32_t)token * 0xd6e8feb86659fd93ULL));
    return (uint32_t)(h >> 20) & ((1u << kLayers) - 1);
}

void reweight_layer(double* p, const uint32_t* bits, size_t n, int layer) {
    double g_mean = 0;
    for (size_t i = 0; i < n; i++) g_mean += p[i] * (double)((bits[i] >> layer) & 1u);
    for (size_t i = 0; i < n; i++) p[i] *= 1.0 + (double)((bits[i] >> layer) & 1u) - g_mean;
}

void reweight(const int32_t* tokens, double* p, size_t n, uint64_t ctx) {
    thread_local std::vector<uint32_t> bits;
    bits.resize(n);
    for (size_t i = 0; i < n; i++) bits[i] = layer_bits(ctx, tokens[i]);
    for (int l = 0; l < kLayers; l++) reweight_layer(p, bits.data(), n, l);
    // Rounding only: every layer keeps the sum at 1
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += p[i];
    if (sum > 0)
        for (size_t i = 0; i < n; i++) p[i] /= sum;
}

namespace {

// Three backticks in a row open or close a fence; any other character resets the count
void scan_ticks(Cursor& c, const std::string& piece) {
    for (const char ch : piece) {
        if (ch != '`') {
            c.ticks = 0;
        } else if (++c.ticks == 3) {
            c.in_fence = !c.in_fence;
            c.ticks = 0;
        }
    }
}

}  // namespace

void Cursor::advance(const GateTables& t, int32_t token) {
    if (token == t.think_open)
        in_think = true;
    else if (token == t.think_end)
        in_think = false;
    else if (token == t.call_open)
        in_call = true;
    else if (token == t.call_end)
        in_call = false;
    const auto it = t.tick_pieces.find(token);
    if (it != t.tick_pieces.end())
        scan_ticks(*this, it->second);
    else
        ticks = 0;
    if (n < kContext) n++;
    std::memmove(win, win + 1, sizeof(win) - sizeof(win[0]));
    win[kContext - 1] = token;
}

}  // namespace tona::watermark
