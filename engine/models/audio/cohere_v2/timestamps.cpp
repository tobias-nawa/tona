// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/audio/cohere_v2/timestamps.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>
#include <utility>

#include "cpu/ops/conv.h"
#include "cpu/ops/gemm_f16.h"
#include "cpu/ops/norm_act.h"

namespace tona::models::audio::cohere_v2 {

namespace {

constexpr std::string_view kSpSpace = "\xE2\x96\x81";

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

bool decode_byte_piece(std::string_view piece, char& out) {
    if (piece.size() != 6 || !piece.starts_with("<0x") || piece[5] != '>') return false;
    const int hi = hex_nibble(piece[3]);
    const int lo = hex_nibble(piece[4]);
    if (hi < 0 || lo < 0) return false;
    out = static_cast<char>((hi << 4) | lo);
    return true;
}

bool is_special_piece(std::string_view piece) {
    if (piece.empty()) return true;
    if (piece.size() >= 4 && piece.starts_with("<|") && piece.ends_with("|>")) return true;
    return piece == "<unk>" || piece == "<pad>" || piece == "<blank>" || piece == "<s>" || piece == "</s>";
}

struct WordGroup {
    std::string text;
    int first_lbl = -1;
    int last_lbl = -1;
};

struct GroupedTokens {
    std::vector<WordGroup> words;
    std::vector<int32_t> ctc_labels;
};

void attach_label(WordGroup& wg, int32_t ctc_lbl, std::vector<int32_t>& ctc_labels) {
    if (ctc_lbl < 0) return;
    const int idx = static_cast<int>(ctc_labels.size());
    ctc_labels.push_back(ctc_lbl);
    if (wg.first_lbl < 0) wg.first_lbl = idx;
    wg.last_lbl = idx;
}

void flush_group(WordGroup& cur, std::vector<WordGroup>& out) {
    if (cur.text.empty()) return;
    out.push_back(std::move(cur));
    cur = WordGroup{};
}

void append_piece(std::string_view piece, int32_t ctc_lbl, bool no_space, WordGroup& cur, GroupedTokens& res) {
    if (no_space) flush_group(cur, res.words);
    bool attached = false;
    size_t pos = 0;
    while (pos < piece.size()) {
        const size_t sp = piece.find(kSpSpace, pos);
        if (sp == pos) {
            if (!no_space) flush_group(cur, res.words);
            pos += kSpSpace.size();
            continue;
        }
        const size_t end = (sp == std::string_view::npos) ? piece.size() : sp;
        cur.text.append(piece.substr(pos, end - pos));
        if (!no_space && !attached) {
            attach_label(cur, ctc_lbl, res.ctc_labels);
            attached = true;
        }
        pos = end;
    }
    if (no_space && !cur.text.empty()) {
        attach_label(cur, ctc_lbl, res.ctc_labels);
        flush_group(cur, res.words);
    }
}

GroupedTokens group_tokens_to_words(const CohereHparams& hp, const CohereWeights& w,
                                    const std::vector<int32_t>& token_ids, bool no_space) {
    GroupedTokens res;
    WordGroup cur;
    for (int32_t id : token_ids) {
        if (id < 0 || static_cast<size_t>(id) >= w.vocab.size() || id == hp.unk_token_id) continue;
        const std::string_view piece = w.vocab[static_cast<size_t>(id)];
        if (is_special_piece(piece)) continue;
        const int32_t ctc_lbl = (static_cast<size_t>(id) < w.ctc_token_to_label.size())
                                    ? w.ctc_token_to_label[static_cast<size_t>(id)]
                                    : -1;
        char raw_byte = 0;
        if (decode_byte_piece(piece, raw_byte)) {
            if (raw_byte == ' ') {
                flush_group(cur, res.words);
                continue;
            }
            if (no_space && (static_cast<unsigned char>(raw_byte) & 0xC0) != 0x80) flush_group(cur, res.words);
            cur.text.push_back(raw_byte);
            attach_label(cur, ctc_lbl, res.ctc_labels);
        } else {
            append_piece(piece, ctc_lbl, no_space, cur, res);
        }
    }
    flush_group(cur, res.words);
    return res;
}

struct FrameSpan {
    int start = 0;
    int end = 0;
};

struct CtcLogProbs {
    std::vector<float> blank;
    std::vector<float> label;
};

CtcLogProbs compute_ctc_log_probs(const CohereHparams& hp, const CohereWeights& w, const float* ctc_hidden, int t_enc,
                                  const std::vector<int32_t>& labels, int n_threads) {
    const int n_cls = hp.ts_ctc_n_classes;
    const int n_lbl = static_cast<int>(labels.size());
    std::vector<float> logits(static_cast<size_t>(t_enc) * n_cls);
    cpu::ops::gemm_f32(cpu::ops::GemmF32Args{ctc_hidden, w.ctc_w, w.ctc_b, logits.data(), t_enc, hp.enc_d_model, n_cls,
                                             n_threads, false});

    CtcLogProbs lp{std::vector<float>(static_cast<size_t>(t_enc)),
                   std::vector<float>(static_cast<size_t>(t_enc) * n_lbl)};
    for (int t = 0; t < t_enc; ++t) {
        const float* row = logits.data() + static_cast<size_t>(t) * n_cls;
        float max_v = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < n_cls; ++c) max_v = std::max(max_v, row[c]);
        double sum_e = 0.0;
        for (int c = 0; c < n_cls; ++c) sum_e += std::exp(static_cast<double>(row[c] - max_v));
        const float lse = max_v + static_cast<float>(std::log(sum_e));
        lp.blank[static_cast<size_t>(t)] = row[hp.ts_ctc_blank_id] - lse;
        float* dst = lp.label.data() + static_cast<size_t>(t) * n_lbl;
        for (int k = 0; k < n_lbl; ++k) {
            const int32_t lbl = labels[static_cast<size_t>(k)];
            dst[k] = (lbl >= 0 && lbl < n_cls) ? (row[lbl] - lse) : -20.0f;
        }
    }
    return lp;
}

std::vector<FrameSpan> extract_label_spans(const std::vector<int>& path, int n_lbl, int t_enc) {
    std::vector<FrameSpan> spans(static_cast<size_t>(n_lbl), {-1, -1});
    for (int t = 0; t < t_enc; ++t) {
        const int st = path[static_cast<size_t>(t)];
        if ((st & 1) == 0) continue;
        auto& sp = spans[static_cast<size_t>(st / 2)];
        if (sp.start < 0) sp.start = t;
        sp.end = t + 1;
    }
    for (int k = 0; k < n_lbl; ++k) {
        auto& sp = spans[static_cast<size_t>(k)];
        if (sp.start >= 0) continue;
        const int f = (k > 0) ? spans[static_cast<size_t>(k - 1)].end : 0;
        sp = {std::min(f, t_enc - 1), std::min(f + 1, t_enc)};
    }
    return spans;
}

void viterbi_step(const std::vector<int32_t>& labels, const float* lbl_row, float lp_blank,
                  const std::vector<float>& prev, std::vector<float>& curr, uint8_t* bp_row) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int n_states = static_cast<int>(prev.size());
    std::fill(curr.begin(), curr.end(), neg_inf);
    for (int s = 0; s < n_states; ++s) {
        float best = prev[static_cast<size_t>(s)];
        uint8_t from = 0;
        if (s >= 1 && prev[static_cast<size_t>(s - 1)] > best) {
            best = prev[static_cast<size_t>(s - 1)];
            from = 1;
        }
        const bool can_skip = (s >= 2) && ((s & 1) == 1) &&
                              (labels[static_cast<size_t>(s / 2)] != labels[static_cast<size_t>(s / 2 - 1)]);
        if (can_skip && prev[static_cast<size_t>(s - 2)] > best) {
            best = prev[static_cast<size_t>(s - 2)];
            from = 2;
        }
        if (best == neg_inf) continue;
        curr[static_cast<size_t>(s)] = best + (((s & 1) == 0) ? lp_blank : lbl_row[s / 2]);
        bp_row[s] = from;
    }
}

std::vector<FrameSpan> run_ctc_viterbi(const CohereHparams& hp, const CohereWeights& w, const float* ctc_hidden,
                                       int t_enc, const std::vector<int32_t>& labels, int n_threads) {
    const int n_lbl = static_cast<int>(labels.size());
    if (n_lbl == 0 || t_enc <= 0) return {};
    if (t_enc < n_lbl) {
        std::vector<FrameSpan> fb(static_cast<size_t>(n_lbl));
        for (int k = 0; k < n_lbl; ++k) {
            const int s = static_cast<int>(static_cast<int64_t>(k) * t_enc / n_lbl);
            const int e = static_cast<int>(static_cast<int64_t>(k + 1) * t_enc / n_lbl);
            fb[static_cast<size_t>(k)] = {s, std::max(s + 1, e)};
        }
        return fb;
    }

    const CtcLogProbs lp = compute_ctc_log_probs(hp, w, ctc_hidden, t_enc, labels, n_threads);
    const int n_states = 2 * n_lbl + 1;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::vector<float> prev(static_cast<size_t>(n_states), neg_inf);
    std::vector<float> curr(static_cast<size_t>(n_states), neg_inf);
    std::vector<uint8_t> bp(static_cast<size_t>(t_enc) * n_states, 0);

    prev[0] = lp.blank[0];
    prev[1] = lp.label[0];
    for (int t = 1; t < t_enc; ++t) {
        viterbi_step(labels, lp.label.data() + static_cast<size_t>(t) * n_lbl, lp.blank[static_cast<size_t>(t)], prev,
                     curr, bp.data() + static_cast<size_t>(t) * n_states);
        prev.swap(curr);
    }

    int state = (prev[static_cast<size_t>(n_states - 1)] >= prev[static_cast<size_t>(n_states - 2)]) ? (n_states - 1)
                                                                                                     : (n_states - 2);
    std::vector<int> path(static_cast<size_t>(t_enc), 0);
    for (int t = t_enc - 1; t >= 0; --t) {
        path[static_cast<size_t>(t)] = state;
        state = std::max(0, state - static_cast<int>(bp[static_cast<size_t>(t) * n_states + state]));
    }
    return extract_label_spans(path, n_lbl, t_enc);
}

int clamp_i(int64_t v, int64_t lo, int64_t hi) { return static_cast<int>(std::clamp(v, lo, hi)); }

std::vector<FrameSpan> words_to_coarse_10ms(const std::vector<WordGroup>& words,
                                            const std::vector<FrameSpan>& lbl_spans, int sub_factor, int t_mel) {
    const size_t nw = words.size();
    const int64_t sub64 = std::max<int64_t>(1, sub_factor);
    const int64_t t_mel64 = std::max<int64_t>(1, t_mel);
    std::vector<FrameSpan> out(nw, {-1, -1});
    for (size_t i = 0; i < nw; ++i) {
        const auto& wg = words[i];
        if (wg.first_lbl < 0 || wg.last_lbl < wg.first_lbl) continue;
        const int s = clamp_i(lbl_spans[static_cast<size_t>(wg.first_lbl)].start * sub64, 0, t_mel64 - 1);
        const int e = clamp_i(lbl_spans[static_cast<size_t>(wg.last_lbl)].end * sub64, int64_t{s} + 1, t_mel64);
        out[i] = {s, e};
    }
    for (size_t i = 0; i < nw; ++i) {
        if (out[i].start >= 0) continue;
        const int prev_e = (i > 0 && out[i - 1].end >= 0) ? out[i - 1].end : 0;
        int next_s = t_mel;
        for (size_t j = i + 1; j < nw && next_s == t_mel; ++j) {
            if (out[j].start >= 0) next_s = out[j].start;
        }
        const int s = std::clamp(prev_e, 0, std::max(0, t_mel - 1));
        const int e = std::clamp(std::max(s + 1, next_s), s + 1, std::max(1, t_mel));
        out[i] = {s, e};
    }
    return out;
}

inline float log_sigmoid_f32(float z) {
    return (z >= 0.0f) ? -std::log1p(std::exp(-z)) : (z - std::log1p(std::exp(z)));
}

struct BoundaryScores {
    std::vector<float> start_lp;
    std::vector<float> end_lp;
};

BoundaryScores run_boundary_head(const CohereHparams& hp, const CohereWeights& w, const float* bnd_hidden, int t_enc,
                                 const dsp::MelSpectrogram& mel, int n_threads) {
    const int t_mel = mel.n_frames;
    const int h = hp.ts_boundary_hidden;
    const int sub = hp.ts_subsampling_factor;

    std::vector<float> enc_proj(static_cast<size_t>(t_enc) * h);
    cpu::ops::gemm_f32(cpu::ops::GemmF32Args{bnd_hidden, w.bnd_enc_proj_w, w.bnd_enc_proj_b, enc_proj.data(), t_enc,
                                             hp.enc_d_model, h, n_threads, false});

    std::vector<float> x(static_cast<size_t>(t_mel) * h);
    for (int f = 0; f < t_mel; ++f) {
        const float* ep = enc_proj.data() + static_cast<size_t>(std::min(f / sub, t_enc - 1)) * h;
        const float* se = w.bnd_subframe_emb + static_cast<size_t>(f % sub) * h;
        float* dst = x.data() + static_cast<size_t>(f) * h;
        for (int c = 0; c < h; ++c) dst[c] = ep[c] + se[c];
    }

    std::vector<float> mel_proj(x.size());
    const bool mel_pk = !w.bnd_mel_proj_w_packed.empty();
    cpu::ops::conv1d_f32(
        cpu::ops::Conv1dArgs{mel.data.data(), mel_pk ? w.bnd_mel_proj_w_packed.data() : w.bnd_mel_proj_w,
                             w.bnd_mel_proj_b, mel_proj.data(), t_mel, mel.n_mels, h, hp.ts_boundary_mel_kernel, 1,
                             hp.ts_boundary_mel_kernel / 2, 1, nullptr, n_threads, mel_pk});
    for (size_t i = 0; i < x.size(); ++i) x[i] += mel_proj[i];
    std::vector<float> buf_norm(x.size()), buf_conv(x.size()), buf_pw(x.size());
    for (size_t b = 0; b < w.bnd_blocks.size(); ++b) {
        const auto& blk = w.bnd_blocks[b];
        const int dil = (b < hp.ts_boundary_dilations.size()) ? hp.ts_boundary_dilations[b] : 1;
        const int64_t pad = static_cast<int64_t>(hp.ts_boundary_kernel / 2) * dil;
        cpu::ops::group_norm(cpu::ops::GroupNormArgs{x.data(), blk.norm_w, blk.norm_b, buf_norm.data(), t_mel, h,
                                                     hp.ts_boundary_gn_groups, hp.ts_boundary_gn_eps});
        const bool c_pk = !blk.conv_w_packed.empty();
        cpu::ops::conv1d_f32(cpu::ops::Conv1dArgs{buf_norm.data(), c_pk ? blk.conv_w_packed.data() : blk.conv_w,
                                                  blk.conv_b, buf_conv.data(), t_mel, h, h, hp.ts_boundary_kernel, 1,
                                                  pad, dil, nullptr, n_threads, c_pk});
        cpu::ops::gelu_erf_inplace(buf_conv.data(), buf_conv.size());
        cpu::ops::gemm_f32(
            cpu::ops::GemmF32Args{buf_conv.data(), blk.pw_w, blk.pw_b, buf_pw.data(), t_mel, h, h, n_threads, false});
        for (size_t i = 0; i < x.size(); ++i) x[i] += buf_pw[i];
    }

    std::vector<float> logits(static_cast<size_t>(t_mel) * 2);
    cpu::ops::gemm_f32(
        cpu::ops::GemmF32Args{x.data(), w.bnd_cls_w, w.bnd_cls_b, logits.data(), t_mel, h, 2, n_threads, false});

    BoundaryScores out{std::vector<float>(static_cast<size_t>(t_mel)), std::vector<float>(static_cast<size_t>(t_mel))};
    for (int f = 0; f < t_mel; ++f) {
        out.start_lp[static_cast<size_t>(f)] = log_sigmoid_f32(logits[static_cast<size_t>(f) * 2]);
        out.end_lp[static_cast<size_t>(f)] = log_sigmoid_f32(logits[static_cast<size_t>(f) * 2 + 1]);
    }
    return out;
}

struct PrefixMax {
    std::vector<float> val;
    std::vector<int> arg;
};

void build_prefix_max(const std::vector<float>& src, PrefixMax& out) {
    float best = -std::numeric_limits<float>::infinity();
    int best_i = -1;
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i] > best) {
            best = src[i];
            best_i = static_cast<int>(i);
        }
        out.val[i] = best;
        out.arg[i] = best_i;
    }
}

struct DpStepCtx {
    const BoundaryScores* scores = nullptr;
    int t_mel = 0;
    int min_dur = 1;
    int win = 48;
    float pen = 0.05f;
};

std::pair<int, int> clamped_window(int anchor, int win, int min_v, int max_v) {
    const int64_t w = std::max<int64_t>(0, win);
    return {clamp_i(static_cast<int64_t>(anchor) - w, min_v, static_cast<int64_t>(max_v) + 1),
            clamp_i(static_cast<int64_t>(anchor) + w, static_cast<int64_t>(min_v) - 1, max_v)};
}

void score_word_starts(const DpStepCtx& ctx, int anchor_s, bool is_first, const PrefixMax& prev_end,
                       std::vector<float>& dp_start, std::vector<int>& bp_row) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::fill(dp_start.begin(), dp_start.end(), neg_inf);
    auto [lo, hi] = clamped_window(anchor_s, ctx.win, 0, ctx.t_mel - ctx.min_dur);
    for (int pass = 0; pass < 2; ++pass) {
        bool any = false;
        for (int t = lo; t <= hi; ++t) {
            const float prior = is_first ? 0.0f : prev_end.val[static_cast<size_t>(t)];
            if (prior == neg_inf) continue;
            dp_start[static_cast<size_t>(t)] = prior + ctx.scores->start_lp[static_cast<size_t>(t)] -
                                               ctx.pen * static_cast<float>(std::abs(t - anchor_s));
            bp_row[static_cast<size_t>(t)] = is_first ? -1 : prev_end.arg[static_cast<size_t>(t)];
            any = true;
        }
        if (any) break;
        lo = 0;
        hi = ctx.t_mel - ctx.min_dur;
    }
}

void score_word_ends(const DpStepCtx& ctx, int anchor_e, const PrefixMax& pstart, std::vector<float>& dp_end,
                     std::vector<int>& bp_row) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::fill(dp_end.begin(), dp_end.end(), neg_inf);
    auto [lo, hi] = clamped_window(anchor_e, ctx.win, ctx.min_dur, ctx.t_mel);
    for (int pass = 0; pass < 2; ++pass) {
        bool any = false;
        for (int t = lo; t <= hi; ++t) {
            const float best_s = pstart.val[static_cast<size_t>(t - ctx.min_dur)];
            if (best_s == neg_inf) continue;
            const int sc_idx = std::min(t, ctx.t_mel - 1);
            dp_end[static_cast<size_t>(t)] = best_s + ctx.scores->end_lp[static_cast<size_t>(sc_idx)] -
                                             ctx.pen * static_cast<float>(std::abs(t - anchor_e));
            bp_row[static_cast<size_t>(t)] = pstart.arg[static_cast<size_t>(t - ctx.min_dur)];
            any = true;
        }
        if (any) break;
        lo = ctx.min_dur;
        hi = ctx.t_mel;
    }
}

void refine_boundaries_dp(std::vector<FrameSpan>& spans, const BoundaryScores& scores, int t_mel,
                          const CohereHparams& hp) {
    const size_t nw = spans.size();
    if (nw == 0 || t_mel <= 1) return;

    const int min_dur = std::max(1, std::min(hp.ts_min_duration_frames, std::max(1, t_mel / static_cast<int>(nw))));
    const DpStepCtx ctx{&scores, t_mel, min_dur, hp.ts_window_frames, hp.ts_penalty};
    const float neg_inf = -std::numeric_limits<float>::infinity();

    const size_t tm = static_cast<size_t>(t_mel);
    std::vector<std::vector<int>> bp_prev_end(nw, std::vector<int>(tm, -1));
    std::vector<std::vector<int>> bp_start(nw, std::vector<int>(tm + 1, -1));
    std::vector<float> dp_start(tm, neg_inf);
    std::vector<float> dp_end(tm + 1, neg_inf);
    PrefixMax pmax_end{dp_end, std::vector<int>(tm + 1, -1)};
    PrefixMax pmax_start{dp_start, std::vector<int>(tm, -1)};

    for (size_t i = 0; i < nw; ++i) {
        if (i > 0) build_prefix_max(dp_end, pmax_end);
        score_word_starts(ctx, std::clamp(spans[i].start, 0, t_mel - 1), i == 0, pmax_end, dp_start, bp_prev_end[i]);
        build_prefix_max(dp_start, pmax_start);
        score_word_ends(ctx, std::clamp(spans[i].end, min_dur, t_mel), pmax_start, dp_end, bp_start[i]);
    }

    int cur_e = -1;
    float best_final = neg_inf;
    for (int t = min_dur; t <= t_mel; ++t) {
        if (dp_end[static_cast<size_t>(t)] > best_final) {
            best_final = dp_end[static_cast<size_t>(t)];
            cur_e = t;
        }
    }
    if (cur_e < 0) return;

    std::vector<FrameSpan> refined(nw);
    for (size_t rev = nw; rev > 0; --rev) {
        const size_t i = rev - 1;
        const int s = bp_start[i][static_cast<size_t>(cur_e)];
        if (s < 0) return;
        refined[i] = {s, cur_e};
        cur_e = bp_prev_end[i][static_cast<size_t>(s)];
        if (i > 0 && cur_e < 0) return;
    }
    spans.swap(refined);
}

std::vector<FrameSpan> uniform_spans(size_t nw, int t_mel) {
    std::vector<FrameSpan> spans(nw);
    for (size_t i = 0; i < nw; ++i) {
        const int s = static_cast<int>(static_cast<int64_t>(i) * t_mel / static_cast<int64_t>(nw));
        const int e = std::max(s + 1, static_cast<int>(static_cast<int64_t>(i + 1) * t_mel / static_cast<int64_t>(nw)));
        spans[i] = {s, std::min(e, std::max(1, t_mel))};
    }
    return spans;
}

std::vector<FrameSpan> compute_word_spans(const CohereHparams& hp, const CohereWeights& w, const GroupedTokens& grouped,
                                          const TimestampInput& input) {
    const int t_mel = input.mel->n_frames;
    const bool use_ctc =
        hp.has_ctc && !input.enc->ctc_hidden.empty() && !grouped.ctc_labels.empty() && input.enc->t_enc > 0;
    if (!use_ctc) return uniform_spans(grouped.words.size(), t_mel);
    const auto lbl =
        run_ctc_viterbi(hp, w, input.enc->ctc_hidden.data(), input.enc->t_enc, grouped.ctc_labels, input.n_threads);
    auto spans = words_to_coarse_10ms(grouped.words, lbl, hp.ts_subsampling_factor, std::max(1, t_mel));
    if (hp.has_boundary && !input.enc->boundary_hidden.empty() && t_mel > 1) {
        const auto bs =
            run_boundary_head(hp, w, input.enc->boundary_hidden.data(), input.enc->t_enc, *input.mel, input.n_threads);
        refine_boundaries_dp(spans, bs, t_mel, hp);
    }
    return spans;
}

}  // namespace

std::vector<AudioWord> align_word_timestamps(const CohereHparams& hp, const CohereWeights& w,
                                             const TimestampInput& input) {
    std::vector<AudioWord> words;
    if (!input.token_ids || input.token_ids->empty() || !input.enc || !input.mel) return words;
    const bool no_space = input.language && !input.language->empty() && hp.no_space_languages.contains(*input.language);
    const GroupedTokens grouped = group_tokens_to_words(hp, w, *input.token_ids, no_space);
    if (grouped.words.empty()) return words;

    const auto spans = compute_word_spans(hp, w, grouped, input);
    const int64_t mel_frame_ms = (static_cast<int64_t>(hp.hop_length) * 1000) / hp.sample_rate;
    words.reserve(grouped.words.size());
    for (size_t i = 0; i < grouped.words.size(); ++i) {
        const int64_t t0 = input.offset_ms + static_cast<int64_t>(spans[i].start) * mel_frame_ms;
        const int64_t t1 = input.offset_ms + static_cast<int64_t>(spans[i].end) * mel_frame_ms;
        words.push_back(AudioWord{grouped.words[i].text, t0, std::max(t0, t1)});
    }
    return words;
}

}  // namespace tona::models::audio::cohere_v2
