// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Checks a backend against the CPU reference (cpu/ref.cpp, f32) step by step: every prompt token and then greedy
// continuation from the backend's own top-1, comparing the logits of each step (largest absolute difference, relative
// to the largest reference logit, and top-1). Backend-neutral: takes any backend the program links (--backend).
// With --widths SEED, the same tokens then run again in passes of random width (1 ... BMAX) with a random number of
// them accepted (commit(m < nb) rolls the rest back), a save point / load and a stash round trip on the way, and on
// up to two slots at once when the backend has them (TONA_SEQS); every logit row must equal the width-1 run bitwise
// (the contract of TONA_DETERMINISTIC). TONA_CHECK_NLL_ONLY=SEG: only the prefill nll (tona_check_nll_only.h).
// With --prefill SEED (backends with prefill_chunk() > 0): the first two thirds of the tokens through the prefill in
// one call and in random pieces must leave byte-equal states (stash; docs/use/prompt-cache.md), and the decode steps
// after the prefill are compared with the width-1 run (top-1, relative deviation, -log p of each prefilled token).
// With --ref N only the first N steps run on the CPU reference, the rest follow the backend's own top-1: on a real
// model the reference takes seconds per token, while the widths and prefill checks need long traces. Usage: tona-check
// MODEL.gguf "PROMPT" [--backend NAME|auto] [-n TOKENS] [--ctx N] [--widths SEED] [--prefill SEED] [--ref N]
// [--mtp MTP.gguf (--dump OUT | --golden FILE) [-n N] [--mtp-steps N] [--mtp-prompt forward|fill|prefill]]. With
// --mtp the MTP head is checked instead (tools/tona_check_mtp.h): --dump writes a golden file of its picks and logits,
// --golden replays one, also one made by another backend, and compares. TONA_REF_TRACE_OUT=file (Ornith): the oracle
// residual per layer, for tools/tap_compare.py. Exit code 1 if a step's top-1 differs, a row of the widths run is not
// bit-identical or a cut changes the state.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "apps/tona_check_layers.h"
#include "apps/tona_check_mtp.h"
#include "apps/tona_check_nll_only.h"
#include "apps/tona_check_stats.h"
#include "apps/tona_check_trace.h"
#include "backends/builtin.h"
#include "base/env.h"
#include "core/host_logits.h"
#include "core/registry.h"
#include "gguf/tokenizer.h"
#include "models/model_registry.h"
#include "models/qwen35moe/qwen35moe.h"
#include "models/qwen4exp/qwen4exp.h"
#include "models/ref/ref.h"
#include "models/ref/ref_ops.h"

using tona::check::dump_nll;
using tona::check::quantile;

namespace {

struct Options {
    std::string model, prompt, backend = "auto";
    int n_gen = 8;
    int64_t ctx = 4096;
    int64_t widths_seed = -1;   // < 0: no widths run
    int64_t prefill_seed = -1;  // < 0: no prefill run
    int64_t ref_steps = -1;     // < 0: every step against the CPU reference
    double flip_margin = -1;    // >= 0: a top-1 flip counts only where the reference's margin exceeds 2 * this (logits)
    bool layers = false, layers_prefill = false;  // --layers [prefill]: each layer of the card against the oracle
    bool noise = false, fault = false,
         forced = false;  // the oracle with int8 activation rounding against the exact one, no backend run
    std::string mtp = {}, dump = {}, golden = {};
    int mtp_steps = 3;
    std::string mtp_prompt = "forward";
};

// The options of --mtp and the files it reads or writes; false when `a` is none of them
bool parse_mtp_option(Options& o, const std::string& a, const std::string& v) {
    if (a == "--mtp")
        o.mtp = v;
    else if (a == "--dump")
        o.dump = v;
    else if (a == "--golden")
        o.golden = v;
    else if (a == "--mtp-steps")
        o.mtp_steps = std::stoi(v);
    else if (a == "--mtp-prompt")
        o.mtp_prompt = v;
    else
        return false;
    return true;
}

Options parse(int argc, char** argv) {
    if (argc < 3)
        throw std::invalid_argument("usage: tona-check MODEL.gguf \"PROMPT\" [--backend NAME] [-n N] [--ctx N]");
    Options o{argv[1], tona::check::read_prompt_arg(argv[2])};
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--backend")
            o.backend = v;
        else if (a == "-n")
            o.n_gen = std::stoi(v);
        else if (a == "--ctx")
            o.ctx = std::stoll(v);
        else if (a == "--widths")
            o.widths_seed = std::stoll(v);
        else if (a == "--prefill")
            o.prefill_seed = std::stoll(v);
        else if (a == "--ref")
            o.ref_steps = std::stoll(v);
        else if (a == "--flip-margin")
            o.flip_margin = std::stod(v);
        else if (a == "--layers")
            o.layers = v != "0", o.fault = v == "fault", o.layers_prefill = v == "prefill";
        else if (a == "--noise")
            o.noise = v != "0", o.fault = v == "fault", o.forced = v == "forced";
        else if (!parse_mtp_option(o, a, v))
            throw std::invalid_argument("unknown option " + a);
    }
    return o;
}

int argmax(const float* v, size_t n) { return (int)(std::max_element(v, v + n) - v); }

struct Tally {
    int steps = 0, same_top1 = 0, decisive = 0;  // decisive: flips where the reference's margin exceeds 2 * flip_margin
    double worst = 0, worst_abs = 0, flip_margin = -1, worst_nll = 0;
};

// Compares one step and prints it; returns the backend's top-1. Only the first `vocab` entries count: an oracle may
// return padded rows (Inkling: -inf beyond the tokenizer), which would make every relative deviation zero.
int compare(const float* be, const std::vector<float>& ref, size_t vocab, int32_t token, Tally& t) {
    const size_t n = std::min(ref.size(), vocab);
    double max_diff = 0, max_ref = 0;
    for (size_t i = 0; i < n; i++) {
        max_diff = std::max(max_diff, (double)std::fabs(be[i] - ref[i]));
        max_ref = std::max(max_ref, (double)std::fabs(ref[i]));
    }
    const int tb = argmax(be, n), tr = argmax(ref.data(), n);
    const double rel = max_diff / std::max(max_ref, 1e-30);
    const std::string flip = tb == tr ? ""
                                      : std::format("  <-- differs (CPU margin {:.3f}, backend margin {:.3f})",
                                                    ref[tr] - ref[tb], be[tb] - be[tr]);
    std::fprintf(stderr, "  step %d (token %d): max |d| %.4f (relative %.2e), top-1 backend %d CPU %d%s\n", t.steps,
                 token, max_diff, rel, tb, tr, flip.c_str());
    t.steps++;
    t.same_top1 += tb == tr;
    // A flip moves the gap between two logits by at most twice the noise of one logit
    t.decisive += tb != tr && t.flip_margin >= 0 && ref[tr] - ref[tb] > 2 * t.flip_margin;
    t.worst = std::max(t.worst, rel);
    t.worst_abs = std::max(t.worst_abs, max_diff);
    return tb;
}

// The width-1 run: every token and the backend's logits after it
struct Trace {
    std::vector<int32_t> seq;
    std::vector<std::vector<float>> logits;
    std::vector<double>
        ref_nll;  // -log p of seq[i + 1] under the oracle after step i; NaN where the oracle did not run
};

struct Lane {
    size_t p = 0;  // next token of the trace
};

struct WidthTally {
    int passes = 0, rows = 0, bad = 0;
};

// Slot 0 saves at a third of the trace, goes back to it from two thirds, then stashes, resets and unstashes
void save_point_trip(tona::backend::Backend& be, Lane& l, const Trace& tr, size_t& saved_at, bool& done) {
    be.use_slot(0);
    const size_t n = tr.seq.size();
    if (saved_at == 0 && l.p >= n / 3) {
        be.save_state();
        saved_at = l.p;
    } else if (saved_at > 0 && !done && l.p >= 2 * n / 3) {
        be.load_state();
        tona::backend::HostSnap snap;
        be.stash(snap);
        be.reset();
        be.unstash(snap);
        if ((size_t)be.pos() != saved_at) throw std::runtime_error("widths: unstash lands at the wrong position");
        l.p = saved_at;
        done = true;
    }
}

int widths(tona::backend::Backend& be, const Trace& tr, unsigned seed, size_t vocab) {
    std::mt19937 rng(seed);
    const int k = std::min(be.seqs(), 2);
    std::vector<Lane> lanes(k);
    for (int s = 0; s < k; s++) be.use_slot(s), be.reset();
    WidthTally w;
    size_t saved_at = 0;
    bool done = false;
    for (;;) {
        save_point_trip(be, lanes[0], tr, saved_at, done);
        std::vector<int> slots, n;
        std::vector<int32_t> tok;
        for (int s = 0; s < k; s++) {
            const size_t left = tr.seq.size() - lanes[s].p;
            if (left == 0) continue;
            const int nb = (int)std::min<size_t>(left, 1 + rng() % tona::check::pass_cap(be, tok.size(), k - 1 - s));
            slots.push_back(s), n.push_back(nb);
            tok.insert(tok.end(), tr.seq.begin() + lanes[s].p, tr.seq.begin() + lanes[s].p + nb);
        }
        if (slots.empty()) break;
        const float* lg = be.forward_multi(slots.data(), n.data(), (int)slots.size(), tok.data());
        for (size_t i = 0; i < slots.size(); i++) {
            Lane& l = lanes[slots[i]];
            for (int t = 0; t < n[i]; t++, lg += vocab, w.rows++)
                w.bad += std::memcmp(lg, tr.logits[l.p + t].data(), vocab * sizeof(float)) != 0;
            const int m = 1 + (int)(rng() % n[i]);
            be.use_slot(slots[i]);
            be.commit(m);
            l.p += m;
        }
        w.passes++;
    }
    std::fprintf(stderr, "Widths (seed %u, %d slots): %d passes, %d rows, %d not bit-identical, save point at %zu\n",
                 seed, k, w.passes, w.rows, w.bad, saved_at);
    return w.bad == 0 && done ? 0 : 1;
}

// The state after prefilling the first n tokens of the trace, cut at the given positions
tona::backend::HostSnap prefill_state(tona::backend::Backend& be, const Trace& tr, int n, std::vector<int> cuts) {
    be.use_slot(0);
    be.reset();
    cuts.push_back(n);
    int at = 0;
    for (int c : cuts) {
        if (c > at) be.prefill(tr.seq.data() + at, c - at, nullptr);
        at = std::max(at, c);
    }
    be.save_state();
    tona::backend::HostSnap s;
    be.stash(s);
    return s;
}

bool same_state(const tona::backend::HostSnap& a, const tona::backend::HostSnap& b) {
    return a.state == b.state && a.kv == b.kv && a.pool == b.pool && a.tokens == b.tokens;
}

// -log p of the next token from the width-1 run's logits
double trace_nll(const Trace& tr, int i, size_t vocab) {
    return tona::backend::neg_log_p(tr.logits[i].data(), vocab, tr.seq[i + 1]);
}

// Prefill, then the rest of the trace token by token against the width-1 run; the -log p of the prefilled tokens
// TONA_CHECK_NLL_DECODE=FILE: "pos nll" of the prompt positions as the decode steps saw them (see dump_nll)
void dump_decode_nll(const Trace& tr, size_t prompt, size_t vocab) {
    if (!std::getenv("TONA_CHECK_NLL_DECODE")) return;
    std::vector<float> nll;
    for (size_t i = 0; i + 1 < prompt; i++) nll.push_back((float)trace_nll(tr, (int)i, vocab));
    dump_nll(nll, (int)prompt, "TONA_CHECK_NLL_DECODE");
}

int prefill_quality(tona::backend::Backend& be, const Trace& tr, int n, size_t vocab) {
    be.use_slot(0);
    be.reset();
    std::vector<float> nll;
    be.prefill(tr.seq.data(), n, &nll);
    dump_nll(nll, n);
    // The maximum alone cannot tell a tie (one spike) from a drift: also the means of both paths, how many tokens
    // differ by more than 0.01 nat (the rule of thumb in docs/backends/README.md) and the first of them
    double nll_diff = 0, sum_pre = 0, sum_dec = 0, sum_abs = 0;
    int over = 0, first = -1;
    std::vector<double> diffs, signed_diffs;
    for (int i = 0; i + 1 < n; i++) {
        const double dec = trace_nll(tr, i, vocab), d = std::fabs(nll[i] - dec);
        diffs.push_back(d), signed_diffs.push_back(nll[i] - dec);
        nll_diff = std::max(nll_diff, d);
        sum_pre += nll[i], sum_dec += dec, sum_abs += d;
        if (d > 0.01 && over++ == 0) first = i + 1;
    }
    const double m = std::max(1, n - 1);
    // Against the oracle (where it ran): which of the two paths is closer to the f32 reference
    double pre_ref = 0, dec_ref = 0;
    int n_ref = 0;
    for (int i = 0; i + 1 < n && i < (int)tr.ref_nll.size(); i++) {
        if (std::isnan(tr.ref_nll[i])) continue;
        pre_ref += std::fabs(nll[i] - tr.ref_nll[i]), dec_ref += std::fabs(trace_nll(tr, i, vocab) - tr.ref_nll[i]);
        n_ref++;
    }
    if (n_ref > 0)
        std::fprintf(stderr, "Against the oracle over %d tokens: mean |d nll| prefill %.3e, decode %.3e\n", n_ref,
                     pre_ref / n_ref, dec_ref / n_ref);
    std::fprintf(stderr, "Prefill minus decode nll: mean %+.5f, %s\n", (sum_pre - sum_dec) / std::max(1, n - 1),
                 tona::check::interval_text(signed_diffs).c_str());
    std::fprintf(stderr, "Prefill |d nll| per token: median %.3e, 95th percentile %.3e, 99th %.3e, max %.3e\n",
                 quantile(diffs, 0.5), quantile(diffs, 0.95), quantile(diffs, 0.99), nll_diff);
    std::fprintf(stderr,
                 "Prefill -log p per token: mean %.5f (prefill) against %.5f (decode), mean |d| %.2e; %d tokens over "
                 "0.01, the first at position %d\n",
                 sum_pre / m, sum_dec / m, sum_abs / m, over, first);
    Tally t;
    t.steps = n;
    for (size_t i = n; i < tr.seq.size(); i++) {
        const float* lg = be.forward(&tr.seq[i], 1);
        compare(lg, tr.logits[i], vocab, tr.seq[i], t);
        be.commit(1);
    }
    std::fprintf(stderr,
                 "Prefill against decode: %d tokens prefilled, max |d nll| %.2e; then %d steps, top-1 equal in %d, "
                 "worst relative deviation %.2e\n",
                 n, nll_diff, t.steps - n, t.same_top1, t.worst);
    return 0;
}

int prefill_check(tona::backend::Backend& be, const Trace& tr, unsigned seed, size_t vocab) {
    if (be.prefill_chunk() <= 0) throw std::runtime_error("--prefill: the backend has no prefill kernels");
    const int n = (int)tr.seq.size() * 2 / 3;
    const tona::backend::HostSnap whole = prefill_state(be, tr, n, {});
    std::mt19937 rng(seed);
    int differ = 0;
    for (int round = 0; round < 3; round++) {
        std::vector<int> cuts;
        for (int c = 1 + (int)(rng() % 40); c < n; c += 1 + (int)(rng() % be.prefill_chunk())) cuts.push_back(c);
        const bool same = same_state(whole, prefill_state(be, tr, n, cuts));
        std::fprintf(stderr, "Cut invariance (seed %u, round %d): %zu cuts, state %s\n", seed, round, cuts.size(),
                     same ? "byte-equal" : "DIFFERS");
        differ += !same;
    }
    prefill_quality(be, tr, n, vocab);
    return differ == 0 ? 0 : 1;
}

// --mtp: the MTP head instead of the trunk (tools/tona_check_mtp.h)
int run_mtp(const Options& o, const tona::ModelBase& model, const tona::Tokenizer& tok,
            tona::backend::CreateOptions co) {
    if (o.dump.empty() && o.golden.empty()) throw std::invalid_argument("--mtp needs --dump or --golden");
    const tona::check::MtpOptions mo{o.prompt, o.n_gen, o.mtp_steps, 8, o.dump, o.golden, 0.1, o.mtp_prompt};
    if (o.mtp == "embedded") {  // the MTP layer inside the model file (Ornith)
        if (model.mtp_source() != tona::MtpSource::EmbeddedInModel)
            throw std::invalid_argument("--mtp embedded: the model file has no MTP layer");
        auto be = tona::backend::registry::create(o.backend, model, co);
        return tona::check::mtp_check(*be, tok, mo, tona::model_as<tona::Qwen35MoeModel>(model).hp().vocab);
    }
    const tona::Qwen4ExpModel& coder = tona::model_as<tona::Qwen4ExpModel>(model);  // the MTP file is the Coder's
    const tona::MtpHead head(o.mtp, coder.hp());
    co.mtp = &head;
    auto be = tona::backend::registry::create(o.backend, model, co);
    return tona::check::mtp_check(*be, tok, mo, coder.hp().vocab);
}

// With --flip-margin only the flips that the measured noise cannot explain fail the run
bool top1_ok(const Options& o, const Tally& t) {
    if (o.flip_margin < 0) return t.same_top1 == t.steps;
    std::fprintf(stderr, "Flips: %d of %d are decisive (reference margin over 2 * %.3e)\n", t.decisive,
                 t.steps - t.same_top1, o.flip_margin);
    return t.decisive == 0;
}

// --noise: the oracle with int8 activation rounding (what the GPU decode kernels apply) against the exact oracle on the
// greedy trace of the exact one. The worst deviation is the noise the rounding alone puts on the logits; the bounds of
// tools/backend_mini_check.py are multiples of it.
void set_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

// The exact oracle holds K and V in f32; the rounded one in the format of TONA_REF_KV8 and TONA_REF_Q8KV, the cache the
// GPU decode reads. Both oracles read these at construction, so the exact one is built with them cleared.
struct NoisePair {
    std::unique_ptr<tona::ModelBase> exact_model;
    std::unique_ptr<tona::ref::Oracle> exact, rounded;
};

NoisePair make_noise_pair(const Options& o, const tona::ModelBase& model) {
    NoisePair p;
    const char* kv = std::getenv("TONA_REF_KV8");
    const std::string kv_value = kv ? kv : "";
    set_env("TONA_REF_KV8", "");
    p.exact_model = tona::load_model(o.model);
    p.exact = tona::ref::make_oracle(*p.exact_model);
    set_env("TONA_REF_KV8", kv_value);
    p.rounded = tona::ref::make_oracle(model);
    return p;
}

int run_noise(const Options& o, const tona::ModelBase& model, const tona::Tokenizer& tok) {
    const NoisePair pair = make_noise_pair(o, model);
    const auto& exact = pair.exact;
    const auto& rounded = pair.rounded;
    const std::vector<int32_t> ids = tok.encode(o.prompt);
    const size_t vocab = model.dims().vocab;
    Tally t;
    t.flip_margin = 0;
    tona::ref::RouteTape& tape = tona::ref::route_tape();
    tape.visits = tape.flips = 0;
    const bool q8kv = tona::env::flag("TONA_REF_Q8KV");
    int32_t next = -1;
    std::vector<double> dnll;
    double mean_nll = 0;
    for (size_t i = 0; i < ids.size() + (size_t)o.n_gen; i++) {
        const int32_t token = i < ids.size() ? ids[i] : next;
        // --noise fault: both oracles round; the second carries TONA_REF_FAULT_*, to see what the bound catches
        tona::ref::set_q8_act(o.fault);
        tona::ref::set_q8_kv(o.fault && q8kv);
        if (o.forced) tape.start(tona::ref::RouteTape::Mode::Record);
        const std::vector<float> ex = exact->step(token);
        if (o.forced) tape.start(tona::ref::RouteTape::Mode::Replay);
        tona::ref::set_q8_act(true);
        tona::ref::set_q8_kv(q8kv);
        tona::ref::set_fault(o.fault);
        const std::vector<float> ro = rounded->step(token);
        tona::ref::set_fault(false);
        tape.start(tona::ref::RouteTape::Mode::Off);
        compare(ro.data(), ex, vocab, token, t);
        next = argmax(ex.data(), std::min(ex.size(), vocab));
        const int32_t target = i + 1 < ids.size() ? ids[i + 1] : next;
        const double nll_ex = tona::backend::neg_log_p(ex.data(), vocab, target);
        const double d = tona::backend::neg_log_p(ro.data(), vocab, target) - nll_ex;
        t.worst_nll = std::max(t.worst_nll, std::fabs(d));
        dnll.push_back(d), mean_nll += nll_ex;
    }
    std::fprintf(stderr, "Noise nll: rounded minus exact mean %+.5f, %s, mean nll of the exact oracle %.5f\n",
                 std::accumulate(dnll.begin(), dnll.end(), 0.0) / (double)dnll.size(),
                 tona::check::interval_text(dnll).c_str(), mean_nll / (double)dnll.size());
    std::fprintf(
        stderr, "Noise: %d steps, top-1 equal in %d, worst relative deviation %.6e, worst |d| %.6e, max |d nll| %.6e\n",
        t.steps, t.same_top1, t.worst, t.worst_abs, t.worst_nll);
    if (o.forced)
        std::fprintf(stderr, "Forced experts: %d visits, %d where the rounded oracle chose otherwise\n", tape.visits,
                     tape.flips);
    return 0;
}

// The widths run and the prefill run if asked for; the number of failed ones
int widths_and_prefill(const Options& o, tona::backend::Backend& be, const Trace& tr, size_t vocab) {
    const int wide = o.widths_seed < 0 ? 0 : widths(be, tr, (unsigned)o.widths_seed, vocab);
    const int pre = o.prefill_seed < 0 ? 0 : prefill_check(be, tr, (unsigned)o.prefill_seed, vocab);
    return wide + pre;
}

int run(int argc, char** argv) {
    const Options o = parse(argc, argv);
    tona::backend::register_builtin();
    const auto model_ptr = tona::load_model(o.model);
    const tona::ModelBase& model = *model_ptr;
    const tona::Tokenizer tok(model.gguf());
    tona::backend::CreateOptions co;
    co.max_ctx = o.ctx;
    if (!o.mtp.empty()) return run_mtp(o, model, tok, co);
    if (o.noise) return run_noise(o, model, tok);
    auto be = tona::backend::registry::create(o.backend, model, co);
    std::vector<int32_t> ids = tok.encode(o.prompt);
    if (const int64_t seg = tona::env::integer("TONA_CHECK_NLL_ONLY", 0); seg > 0)
        return tona::check::run_nll_only(*be, ids, seg);
    tona::check::require_host_logits_fit(ids.size(), model.dims().vocab);
    // Its own mapping: the reference backend unmaps the model file once the weights are on the GPU
    const auto ref_model = tona::load_model(o.model);
    const auto ref_oracle = tona::ref::make_oracle(*ref_model);
    tona::ref::Oracle& ref = *ref_oracle;
    std::fprintf(stderr, "Backend %s, %zu prompt tokens, %d generated\n", be->info().name.c_str(), ids.size(), o.n_gen);
    Tally t{.flip_margin = o.flip_margin};
    Trace tr;
    tona::check::TraceFile trace_out;
    const size_t vocab = model.dims().vocab;  // the rows the server reads (not the padded rows of the tensors)
    int32_t next = -1;
    const tona::check::LayersRun lr{(size_t)o.n_gen, vocab, model.dims().n_layer, o.fault, o.layers_prefill};
    if (o.layers) return tona::check::run_layers(*be, ref, ids, lr) ? 0 : 1;
    for (size_t i = 0; i < ids.size() + (size_t)o.n_gen; i++) {
        const int32_t token = i < ids.size() ? ids[i] : next;
        const float* lg = be->forward(&token, 1);
        tr.seq.push_back(token);
        tr.logits.emplace_back(lg, lg + vocab);
        std::vector<float> rl;
        if (o.ref_steps < 0 || (int64_t)i < o.ref_steps) {
            rl = tona::check::ref_step(ref, token, trace_out);
            next = compare(lg, rl, vocab, token, t);
        } else {
            next = argmax(lg, vocab);
        }
        const int32_t target = i + 1 < ids.size() ? ids[i + 1] : next;
        tr.ref_nll.push_back(rl.empty() ? std::nan("") : tona::backend::neg_log_p(rl.data(), vocab, target));
        be->commit(1);
    }
    dump_decode_nll(tr, ids.size(), vocab);
    std::vector<double> card_nll;
    for (size_t i = 0; i + 1 < ids.size(); i++) card_nll.push_back(trace_nll(tr, (int)i, vocab));
    tona::check::report_card_vs_oracle(card_nll, tr.ref_nll);
    std::fprintf(stderr, "Check: %d steps, top-1 equal in %d, worst relative deviation %.2e, worst |d| %.3e\n", t.steps,
                 t.same_top1, t.worst, t.worst_abs);
    const int failed = widths_and_prefill(o, *be, tr, vocab);
    return top1_ok(o, t) && failed == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 2;
    }
}
