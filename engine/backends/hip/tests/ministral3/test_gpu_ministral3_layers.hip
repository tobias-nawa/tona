// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Layer by layer: every layer of the HIP backend of Ministral 3 against the CPU oracle on the input that the backend
// itself had for that layer, so the error of one layer is not the sum of the layers before it. The oracle rounds its
// activations to int8 like the decode kernels (set_q8_act) and holds K and V in f32 against the F16 cache of the
// backend. The deviation of a layer is the 2-norm of the difference relative to the 2-norm of the change the layer made
// to the residual (out - in): the rounding noise of single elements averages out, a fault in the layer's own work does
// not.
//
// Pass: (1) an injected 1% in the attention output of any single layer moves the deviation of that layer's attention to
// more than twice its clean deviation (measured on the mini: 3e-3 clean, 1.05e-2 with the fault); (2) gate, up and down
// of the feed-forward, each on the card's own input, agree with the oracle to the accumulation error of an f32 dot
// product, sqrt(n) * 2^-23 (measured: 1.0e-7 to 1.9e-7). The deviation of a whole layer is printed, not judged: its
// feed-forward share contains the attention error of the same layer, which is larger than the change the feed-forward
// makes, so dividing by that change shows about 1e-2 although the feed-forward is exact.
// The wide pass (prefill) is checked the same way with FP8 off, 64 tokens in one pass: attention clean 6e-4 to 1e-3, a
// 1% error 1.0e-2 (caught). With FP8 on the clean deviation is 3e-2 to 5e-2, so a 1% fault there cannot be seen per
// layer: the FP8 path is judged by the mean nll over real text. Usage: test_gpu_ministral3_layers [MODEL.gguf]. Needs
// the GPU.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "backends/hip/models/ministral3/forward.h"
#include "models/ministral3/ministral3.h"
#include "models/ministral3/ref/ref_ministral3.h"
#include "models/ref/ref_ops.h"
#include "testing/test_support.h"

namespace {

using Rows = std::vector<std::vector<float>>;

struct Run {
    std::vector<double> worst, worst_attn, worst_ffn;  // per layer: the whole layer, its attention, its feed-forward
    std::vector<double> worst_gate, worst_up, worst_down;  // the three projections of the feed-forward
    int tokens = 0;
};

double layer_deviation(const std::vector<float>& card, const std::vector<float>& oracle, const std::vector<float>& in) {
    double diff = 0, change = 1e-30;
    for (size_t i = 0; i < card.size(); i++) {
        diff += (double)(card[i] - oracle[i]) * (card[i] - oracle[i]);
        change += (double)(oracle[i] - in[i]) * (oracle[i] - in[i]);
    }
    return std::sqrt(diff / change);
}

double relative_2norm(const std::vector<float>& a, const std::vector<float>& ref) {
    double diff = 0, norm = 1e-30;
    for (size_t i = 0; i < a.size(); i++)
        diff += (double)(a[i] - ref[i]) * (a[i] - ref[i]), norm += (double)ref[i] * ref[i];
    return std::sqrt(diff / norm);
}

// The three projections of one feed-forward block on the card's own inputs: the oracle's gate and up from the card's
// residual after the attention, its down from the card's gate and up (the product of their SiLU and the up)
void ffn_projections(const tona::Mistral3Model& m, uint32_t l, const std::vector<float>& mid,
                     const tona::gpu::ministral3::Forward::FfnTaps& t, Run& r) {
    const auto& h = m.hp();
    const tona::Mistral3Layer& L = m.layers()[l];
    std::vector<float> xn = mid;
    const std::vector<float> w = tona::ref::dequant(*L.ffn_norm, 0, (int64_t)h.d);
    tona::ref::rms_norm(xn.data(), (int64_t)h.d, h.rms_eps, w.data());
    std::vector<float> g(h.d_ff), u(h.d_ff), act(h.d_ff), down(h.d);
    tona::ref::matvec(*L.ffn_gate, xn.data(), g.data());
    tona::ref::matvec(*L.ffn_up, xn.data(), u.data());
    for (uint32_t i = 0; i < h.d_ff; i++) act[i] = tona::ref::silu(t.gate[l][i]) * t.up[l][i];
    tona::ref::matvec(*L.ffn_down, act.data(), down.data());
    r.worst_gate[l] = std::max(r.worst_gate[l], relative_2norm(t.gate[l], g));
    r.worst_up[l] = std::max(r.worst_up[l], relative_2norm(t.up[l], u));
    r.worst_down[l] = std::max(r.worst_down[l], relative_2norm(t.down[l], down));
}

// One pass over `seq`; with fault_layer >= 0 the oracle carries a 1% error in the attention output of that layer
Run run(const tona::Mistral3Model& m, const std::vector<int32_t>& seq, int fault_layer) {
    const auto& h = m.hp();
    tona::gpu::ministral3::Forward gpu(m, (int64_t)seq.size() + 8);
    Rows rows;
    gpu.set_residual_tap(&rows);
    tona::ref::Mistral3Oracle oracle(m, std::nullopt);
    tona::ref::set_q8_act(true);
    if (fault_layer >= 0) {
        tona::test::set_env("TONA_REF_FAULT_LAYER", std::to_string(fault_layer).c_str());
        tona::test::set_env("TONA_REF_FAULT_SCALE", "1.01");
    }
    tona::ref::set_fault(fault_layer >= 0);
    Run r;
    r.worst.assign(h.n_layer, 0.0), r.worst_attn = r.worst_ffn = r.worst_gate = r.worst_up = r.worst_down = r.worst;
    std::vector<float> logits(h.vocab);
    for (const int32_t token : seq) {
        rows.clear();
        gpu.run(&token, 1, 1, logits.data());
        tona::ref::Trace tr;
        tr.forced_residual.assign(rows.begin(), rows.end() - 1);
        oracle.step(token, &tr);
        const Rows mid = gpu.take_mid();
        const auto ffn = gpu.take_ffn();
        for (uint32_t l = 0; l < h.n_layer; l++) ffn_projections(m, l, mid[l], ffn, r);
        std::vector<float> in = tona::ref::dequant(*m.tok_embd(), token, h.d);
        for (uint32_t l = 0; l < h.n_layer; l++) {
            r.worst[l] = std::max(r.worst[l], layer_deviation(rows[l], tr.residual[l], in));
            r.worst_attn[l] = std::max(r.worst_attn[l], layer_deviation(mid[l], tr.residual_mid[l], in));
            r.worst_ffn[l] = std::max(r.worst_ffn[l], layer_deviation(rows[l], tr.residual[l], tr.residual_mid[l]));
            in = rows[l];
        }
        r.tokens++;
    }
    tona::ref::set_fault(false);
    return r;
}

// The wide pass (prefill of all tokens in one pass) against the oracle on the card's own inputs, token by token: the
// worst deviation of each layer's attention, with fp8 on or off and a 1% error in the attention output of
// `fault_layer` of the oracle (-1: none)
using Fp8Fault = tona::gpu::ministral3::Forward::Fp8Fault;

std::vector<double> run_wide(const tona::Mistral3Model& m, const std::vector<int32_t>& seq, int fp8, int fault_layer,
                             const Fp8Fault& card_fault = {}) {
    const auto& h = m.hp();
    tona::test::set_env("TONA_M3_FP8", fp8 ? "1" : "0");
    tona::gpu::ministral3::Forward gpu(m, (int64_t)seq.size() + 8);
    Rows rows;
    gpu.set_residual_tap(&rows);
    gpu.set_fp8_fault(card_fault);
    gpu.run(seq.data(), (int)seq.size(), 0, nullptr);
    const Rows mid = gpu.take_mid();
    tona::ref::Mistral3Oracle oracle(m, std::nullopt);
    tona::ref::set_q8_act(false);  // the wide pass takes F16 or FP8 inputs, not int8
    if (fault_layer >= 0) {
        tona::test::set_env("TONA_REF_FAULT_LAYER", std::to_string(fault_layer).c_str());
        tona::test::set_env("TONA_REF_FAULT_SCALE", "1.01");
    }
    tona::ref::set_fault(fault_layer >= 0);
    std::vector<double> worst(h.n_layer, 0.0);
    const auto row = [&](const Rows& r, uint32_t l, size_t t) {
        return std::vector<float>(r[l].begin() + (long)(t * h.d), r[l].begin() + (long)((t + 1) * h.d));
    };
    for (size_t t = 0; t < seq.size(); t++) {
        tona::ref::Trace tr;
        for (uint32_t l = 0; l + 1 < h.n_layer; l++) tr.forced_residual.push_back(row(rows, l, t));
        oracle.step(seq[t], &tr);
        std::vector<float> in = tona::ref::dequant(*m.tok_embd(), seq[t], h.d);
        for (uint32_t l = 0; l < h.n_layer; l++) {
            worst[l] = std::max(worst[l], layer_deviation(row(mid, l, t), tr.residual_mid[l], in));
            in = row(rows, l, t);
        }
    }
    tona::ref::set_fault(false);
    return worst;
}

// The FP8 path of the wide pass, with FP8 on: the clean attention deviation of every layer stays below one step of the
// E4M3 format (3 mantissa bits, 2^-3 of the value; measured 3.2e-2 to 5.2e-2), and a fault of the card's own FP8 rows
// exceeds it: the scale of one FP8 input row of the attention projections doubled, and one row that was not converted
// (zero)
int fp8_path_check(const tona::Mistral3Model& m, const std::vector<int32_t>& seq, bool& skipped) {
    {
        tona::gpu::ministral3::Forward probe(m, (int64_t)seq.size() + 8);
        if (!probe.fp8_active()) {
            std::printf("wide pass, fp8: SKIPPED, this card has no FP8 path (nothing was checked)\n");
            skipped = true;
            return 0;
        }
    }
    const double bound = std::ldexp(1.0, -3);
    int fails = 0;
    const std::vector<double> clean = run_wide(m, seq, 1, -1);
    for (uint32_t l = 0; l < m.hp().n_layer; l++) {
        Fp8Fault wrong_scale{(int)l, (int)seq.size() / 2, 2.0f, false},
            skipped{(int)l, (int)seq.size() / 2, 1.0f, true};
        const double scale_dev = run_wide(m, seq, 1, -1, wrong_scale)[l],
                     skip_dev = run_wide(m, seq, 1, -1, skipped)[l];
        const bool ok = clean[l] <= bound && scale_dev > bound && skip_dev > bound;
        std::printf(
            "wide pass, fp8 on, layer %2u: attention clean %.3e, row scale x2 %.3e, row skipped %.3e (bound %.3e)  "
            "%s\n",
            l, clean[l], scale_dev, skip_dev, bound, ok ? "ok" : "FAILED");
        fails += !ok;
    }
    return fails;
}

}  // namespace

int run_all(int argc, char** argv);

// An exception that nothing catches ends the program with no word (0xC0000409 on Windows, and the lines printed so far
// stay in the buffer of a redirected stdout): each print comes out at once, and the reason is said
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // _IOLBF with size 0 is an invalid argument of the Windows runtime
    try {
        return run_all(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_gpu_ministral3_layers: uncaught exception: %s\n", e.what());
        return 2;
    }
}

int run_all(int argc, char** argv) {
    tona::test::set_env("TONA_KV_FORMAT", "f16");
    if (argc < 2) {
        // The limits were measured on the six-layer mini fixture; a smaller built-in model is red
        std::fprintf(stderr,
                     "usage: test_gpu_ministral3_layers <six-layer mini fixture.gguf> (tools/backend_mini_check.py)\n");
        return 2;
    }
    const std::string path = argv[1];
    const tona::Mistral3Model m(path);
    std::vector<int32_t> seq(64);
    for (size_t i = 0; i < seq.size(); i++) seq[i] = (int32_t)((i * 7 + 3) % m.hp().vocab);
    const Run clean = run(m, seq, -1);
    int fails = 0;
    const double accumulation = std::sqrt((double)std::max(m.hp().d, m.hp().d_ff)) * std::ldexp(1.0, -23);
    for (uint32_t l = 0; l < m.hp().n_layer; l++) {
        const Run bad = run(m, seq, (int)l);
        std::printf("          feed-forward projections on the card's inputs: gate %.3e, up %.3e, down %.3e\n",
                    clean.worst_gate[l], clean.worst_up[l], clean.worst_down[l]);
        const bool exact = std::max({clean.worst_gate[l], clean.worst_up[l], clean.worst_down[l]}) <= accumulation;
        const bool caught = bad.worst_attn[l] > 2 * clean.worst_attn[l];
        std::printf(
            "layer %2u: clean %.3e (attention %.3e, whole-layer feed-forward share %.3e), with 1%% in its attention "
            "output %.3e "
            "(attention %.3e)  %s\n",
            l, clean.worst[l], clean.worst_attn[l], clean.worst_ffn[l], bad.worst[l], bad.worst_attn[l],
            caught ? "caught" : "NOT CAUGHT");
        fails += !caught + !exact;
        if (!exact) std::printf("          feed-forward projections off by more than %.2e\n", accumulation);
    }
    // The wide pass: with FP8 off a 1% fault in the attention must stand out of the clean deviation; with FP8 on the
    // numbers are printed (the FP8 noise of a row is a share of the layer's change, a fault below it cannot be seen)
    for (const int fp8 : {0, 1}) {
        const std::vector<double> wide_clean = run_wide(m, seq, fp8, -1);
        for (uint32_t l = 0; l < m.hp().n_layer; l++) {
            const std::vector<double> wide_bad = run_wide(m, seq, fp8, (int)l);
            const bool caught = wide_bad[l] > 2 * wide_clean[l];
            std::printf("wide pass, fp8 %s, layer %2u: attention clean %.3e, with 1%% fault %.3e  %s\n",
                        fp8 ? "on " : "off", l, wide_clean[l], wide_bad[l], caught ? "caught" : "not caught");
            fails += !fp8 && !caught;
        }
    }
    bool fp8_skipped = false;
    fails += fp8_path_check(m, seq, fp8_skipped);
    if (fp8_skipped) std::printf("NOT RUN: the FP8 section\n");
    if (fails)
        std::printf("FAILED: %d\n", fails);
    else
        std::printf(fp8_skipped ? "all passed (without the FP8 section)\n" : "all passed\n");
    return fails != 0;
}
