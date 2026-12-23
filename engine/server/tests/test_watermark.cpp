// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The text mark (watermark/mark.h, detect.h): the distribution of a step stays the model's, marked text is found,
// text without the mark is not, the gates (reasoning, tool call, code fence) switch it off, edits weaken it gradually.
#include <cmath>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "server/sampling.h"
#include "testing/sanitizer.h"
#include "testing/test_support.h"
#include "watermark/detect.h"
#include "watermark/mark.h"

namespace wm = tona::watermark;
using tona::server::Dist;

namespace {

// A language model stand-in: at every position a fresh distribution over 40 candidates out of a vocabulary of 5000,
// Zipf-like with a random exponent, so entropy varies from step to step as in prose (about 1 to 4 bits)
Dist step_dist(std::mt19937_64& rng) {
    const double s = 0.6 + 0.8 * std::uniform_real_distribution<double>(0, 1)(rng);
    Dist d;
    double sum = 0;
    std::unordered_set<int32_t> used;
    while (d.tok.size() < 40) {
        const int32_t t = (int32_t)(rng() % 5000);
        if (!used.insert(t).second) continue;
        d.tok.push_back(t);
        d.p.push_back(std::pow((double)d.tok.size(), -s));
        sum += d.p.back();
    }
    for (double& p : d.p) p /= sum;
    return d;
}

// The generator's loop on the stand-in: draw, with the mark on prose (same rules as Generator::mark_dist)
std::vector<int32_t> generate(std::mt19937_64& rng, size_t n, bool mark, const wm::GateTables& gates) {
    std::vector<int32_t> out;
    wm::Cursor cur;
    std::unordered_set<uint64_t> seen;
    while (out.size() < n) {
        Dist d = step_dist(rng);
        if (mark && cur.active() && seen.insert(cur.ctx()).second)
            wm::reweight(d.tok.data(), d.p.data(), d.tok.size(), cur.ctx());
        const int32_t t = tona::server::sample(d, rng);
        out.push_back(t);
        cur.advance(gates, t);
    }
    return out;
}

void test_binomial_tail() {
    EXPECT(std::fabs(wm::binomial_tail(10, 8) - 56.0 / 1024) < 1e-12);
    EXPECT(std::fabs(wm::binomial_tail(10, 3) - (1 - 56.0 / 1024)) < 1e-12);
    EXPECT(wm::binomial_tail(10, 0) == 1 && wm::binomial_tail(10, 11) == 0);
    EXPECT(std::fabs(wm::binomial_tail(1, 1) - 0.5) < 1e-15);
    // Far in the tail: 6000 flips, 3500 set; log10 p is about -34
    const double p = wm::binomial_tail(6000, 3500);
    EXPECT(p > 1e-40 && p < 1e-28);
    EXPECT(wm::binomial_tail(6000, 3000) > 0.5 && wm::binomial_tail(6000, 3000) < 0.52);
}

void test_bits_are_fair_and_independent() {
    std::mt19937_64 rng(1);
    const int N = 200000;
    std::vector<int> ones(wm::kLayers);
    double cross = 0;
    for (int i = 0; i < N; i++) {
        const uint32_t b = wm::layer_bits(wm::mix64(rng()), (int32_t)(rng() % 150000));
        EXPECT(b < (1u << wm::kLayers));
        for (int l = 0; l < wm::kLayers; l++) ones[l] += (b >> l) & 1;
        cross += (double)(((b >> 0) & 1) == ((b >> 7) & 1)) - 0.5;
    }
    for (int l = 0; l < wm::kLayers; l++) EXPECT(std::fabs(ones[l] / (double)N - 0.5) < 0.006);  // > 5 sigma
    EXPECT(std::fabs(cross / N) < 0.006);
    // Different contexts and different tokens give different bits
    const int32_t a[4] = {1, 2, 3, 4}, b[4] = {1, 2, 3, 5}, c[4] = {4, 3, 2, 1};
    EXPECT(wm::context_hash(a) != wm::context_hash(b) && wm::context_hash(a) != wm::context_hash(c));
}

// Proof by enumeration for one layer: over all 2^n bit assignments the mean of the new distribution is the old one
void test_one_layer_is_unbiased_exactly() {
    const std::vector<double> p0 = {0.5, 0.25, 0.15, 0.1};
    std::vector<double> mean(4, 0);
    for (uint32_t m = 0; m < 16; m++) {
        std::vector<double> p = p0;
        const uint32_t bits[4] = {m & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1};
        wm::reweight_layer(p.data(), bits, 4, 0);
        double sum = 0;
        for (int i = 0; i < 4; i++) {
            EXPECT(p[i] >= 0);
            sum += p[i], mean[i] += p[i] / 16;
        }
        EXPECT(std::fabs(sum - 1) < 1e-12);
    }
    for (int i = 0; i < 4; i++) EXPECT(std::fabs(mean[i] - p0[i]) < 1e-12);
}

// The whole step: over many contexts the marked distribution averages to the model's, and draws follow it
void test_step_keeps_the_distribution() {
    std::mt19937_64 rng(7);
    const std::vector<int32_t> tok = {11, 12, 13, 14, 15};
    const std::vector<double> p0 = {0.4, 0.3, 0.15, 0.1, 0.05};
    const int N = 200000;
    std::vector<double> mean(5, 0), freq(5, 0);
    for (int i = 0; i < N; i++) {
        std::vector<double> p = p0;
        wm::reweight(tok.data(), p.data(), 5, wm::mix64(rng()));
        double sum = 0;
        for (int k = 0; k < 5; k++) mean[k] += p[k] / N, sum += p[k];
        EXPECT(std::fabs(sum - 1) < 1e-9);
        Dist d;
        d.tok = tok, d.p = p;
        freq[(size_t)(tona::server::sample(d, rng) - 11)] += 1.0 / N;
    }
    for (int k = 0; k < 5; k++) {
        EXPECT(std::fabs(mean[k] - p0[(size_t)k]) < 0.004);  // sd of the mean ~ 0.0005 to 0.002
        EXPECT(std::fabs(freq[(size_t)k] - p0[(size_t)k]) < 0.005);
    }
}

void test_marked_text_is_found() {
    const wm::GateTables gates;
    std::mt19937_64 rng(3);
    for (const size_t n : {200u, 500u}) {
        int found = 0;
        double p_sum = 0;
        const int trials = 60;
        for (int i = 0; i < trials; i++) {
            const wm::Result r = wm::detect(generate(rng, n, true, gates), gates);
            found += wm::verdict(r) == wm::Verdict::marked, p_sum += std::log10(std::max(r.p_value, 1e-300));
            EXPECT(r.scored > n * 9 / 10);
        }
        std::printf("marked, %zu tokens: %d of %d found, mean log10 p = %.1f\n", n, found, trials, p_sum / trials);
        EXPECT(found >= (n == 200 ? trials * 8 / 10 : trials * 95 / 100));
    }
}

void test_unmarked_text_is_not_flagged() {
    const wm::GateTables gates;
    std::mt19937_64 rng(4);
    int flagged = 0, below_001 = 0;
    // The calibration needs thousands of texts; under a sanitizer each text costs 20 times more, and the calibration
    // does not depend on the build, so a tenth of them still runs every line of the generator and the detector.
    const int trials = tona::test::kAddressSanitized ? 300 : 3000;
    for (int i = 0; i < trials; i++) {
        const wm::Result r = wm::detect(generate(rng, 300, false, gates), gates);
        flagged += wm::verdict(r) == wm::Verdict::marked, below_001 += r.p_value <= 0.01;
    }
    EXPECT(flagged == 0);
    // The p-value is calibrated: about 1 % of unmarked texts fall below 0.01
    if (tona::test::kAddressSanitized)
        tona::test::note_skipped_under_asan("the calibration bounds of the p-value", "300 texts are too few for them");
    else
        EXPECT(below_001 >= 10 && below_001 <= 60);
    std::printf("unmarked: %d of %d below p 0.01, %d flagged at %.0e\n", below_001, trials, flagged, wm::kAlpha);
}

// Edits: a share of the tokens replaced by other tokens; each one also spoils the contexts of the next kContext tokens
void test_edits_weaken_gradually() {
    const wm::GateTables gates;
    std::mt19937_64 rng(5);
    double mean_hits[3] = {};
    const double shares[3] = {0.0, 0.1, 0.3};
    const int trials = 40;
    int found[3] = {};
    for (int i = 0; i < trials; i++) {
        const std::vector<int32_t> text = generate(rng, 500, true, gates);
        for (int s = 0; s < 3; s++) {
            std::vector<int32_t> e = text;
            for (int32_t& t : e)
                if (std::uniform_real_distribution<double>(0, 1)(rng) < shares[s]) t = (int32_t)(rng() % 5000);
            const wm::Result r = wm::detect(e, gates);
            mean_hits[s] += r.mean / trials;
            found[s] += wm::verdict(r) == wm::Verdict::marked;
        }
    }
    std::printf("edits of 0/10/30%% of the tokens: mean bit %.3f / %.3f / %.3f, found %d/%d/%d of %d\n", mean_hits[0],
                mean_hits[1], mean_hits[2], found[0], found[1], found[2], trials);
    EXPECT(mean_hits[0] > mean_hits[1] && mean_hits[1] > mean_hits[2] && mean_hits[2] > 0.5);
    EXPECT(found[0] >= trials * 95 / 100 && found[1] >= trials * 8 / 10);
}

// Gate tokens sit above the stand-in vocabulary (5000), so a drawn token never switches a gate by chance
void test_gates_switch_the_mark_off() {
    wm::GateTables gates;
    gates.think_open = 7000, gates.think_end = 7001, gates.call_open = 7002, gates.call_end = 7003;
    gates.tick_pieces = {{7010, "```"}, {7011, "``"}, {7012, "`"}, {7013, "```python"}};
    std::mt19937_64 rng(6);
    // Prose, then each gated span of 300 tokens drawn without the mark, then prose again
    const auto span = [&](int32_t open, int32_t close, size_t n) {
        std::vector<int32_t> v = {open};
        for (size_t i = 0; i < n; i++) v.push_back((int32_t)(rng() % 5000));
        v.push_back(close);
        return v;
    };
    const std::vector<std::vector<int32_t>> spans = {span(7000, 7001, 300), span(7002, 7003, 300),
                                                     span(7010, 7010, 300), span(7013, 7010, 300), span(7011, 7012, 0)};
    for (size_t k = 0; k < 4; k++) {
        std::vector<int32_t> text = generate(rng, 200, true, gates);
        const size_t before = wm::detect(text, gates).scored;
        text.insert(text.end(), spans[k].begin(), spans[k].end());
        const size_t after = wm::detect(text, gates).scored;
        // The span itself adds almost nothing (the first token of the span and the token after it count)
        EXPECT(after >= before && after - before <= 2 + wm::kContext);
    }
    // "``" then "`" is a fence too
    std::vector<int32_t> text = generate(rng, 100, true, gates);
    for (const int32_t t : {7011, 7012}) text.push_back(t);
    for (int i = 0; i < 100; i++) text.push_back((int32_t)(rng() % 5000));
    const size_t scored = wm::detect(text, gates).scored;
    EXPECT(scored <= 100 + 2 + wm::kContext + 1);
}

// Human prose of three public-domain books, tokenized by words (a hash of the word and of each punctuation mark)
std::vector<std::vector<int32_t>> human_texts(const std::string& file) {
    std::ifstream f(file);
    EXPECT(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string all = ss.str();
    std::vector<std::vector<int32_t>> out;
    size_t pos = all.find("=====");
    while (pos != std::string::npos) {
        const size_t next = all.find("=====", pos + 5);
        const std::string part = all.substr(pos + 5, next == std::string::npos ? std::string::npos : next - pos - 5);
        std::vector<int32_t> ids;
        std::string w;
        const auto flush = [&] {
            if (!w.empty()) ids.push_back((int32_t)(std::hash<std::string>{}(w) % 100000)), w.clear();
        };
        for (const char c : part) {
            if (std::isalpha((unsigned char)c) || c == '\'') {
                w += (char)std::tolower((unsigned char)c);
            } else {
                flush();
                if (!std::isspace((unsigned char)c)) ids.push_back(100000 + (int32_t)(unsigned char)c);
            }
        }
        flush();
        out.push_back(std::move(ids));
        pos = next;
    }
    return out;
}

void test_human_prose_is_not_flagged(const std::string& file) {
    const wm::GateTables gates;
    const auto texts = human_texts(file);
    EXPECT(texts.size() == 3);
    size_t windows = 0, flagged = 0, below_001 = 0;
    for (const auto& t : texts) {
        EXPECT(t.size() > 3000);
        const wm::Result whole = wm::detect(t, gates);
        EXPECT(wm::verdict(whole) == wm::Verdict::none && whole.p_value > 1e-3);
        for (size_t at = 0; at + 200 <= t.size(); at += 50) {
            const wm::Result r =
                wm::detect(std::vector<int32_t>(t.begin() + (ptrdiff_t)at, t.begin() + (ptrdiff_t)at + 200), gates);
            windows++, flagged += wm::verdict(r) == wm::Verdict::marked, below_001 += r.p_value <= 0.01;
        }
    }
    std::printf("human prose: %zu windows of 200 tokens, %zu below p 0.01, %zu flagged\n", windows, below_001, flagged);
    EXPECT(flagged == 0 && below_001 <= windows / 20);
    // Too short to tell
    EXPECT(wm::verdict(wm::detect(std::vector<int32_t>(texts[0].begin(), texts[0].begin() + 20), gates)) ==
           wm::Verdict::too_short);
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::run("test_watermark", [&] {
        test_binomial_tail();
        test_bits_are_fair_and_independent();
        test_one_layer_is_unbiased_exactly();
        test_step_keeps_the_distribution();
        test_marked_text_is_found();
        test_unmarked_text_is_not_flagged();
        test_edits_weaken_gradually();
        test_gates_switch_the_mark_off();
        if (argc > 1) test_human_prose_is_not_flagged(argv[1]);
    });
}
