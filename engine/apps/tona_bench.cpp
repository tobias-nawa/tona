// Speed of a backend through the Backend interface alone, without server, sampling or tokenizer: per round a reset,
// a prefill of P tokens (the backend's own prefill), then D decoded tokens in passes of width B, each pass committing
// all B (the time of a pass whose B tokens are all accepted). Tokens are the argmax of the previous pass, so the
// inputs follow the model as in greedy decoding. One warmup round first (kernel pipelines, first touch of the weights)
// is printed but not counted. Prints every round and the median and range over the rounds. With --mtp the MTP head
// runs after every pass as in the server (a fill with the pass's last argmax, then K chained steps), timed apart from
// the pass: the costs the width choice of speculative decoding needs.
// With --slots K (the backend started with at least K sequences) every pass is one forward_multi over K slots of
// WIDTH tokens each, every slot prefilled with its own prompt: the time of the batched pass the server's cost table
// (PassCosts::multi) stands for.
// Usage: tona-bench MODEL.gguf [--backend NAME|auto] [-p PREFILL] [-d DECODE] [-b WIDTH] [-r ROUNDS] [--ctx N]
//        [--mtp MTP.gguf|embedded] [-k STEPS] [--slots K] [--sweep] [--commit]
// --commit: after one prefill, the time of commit(m) for m < W after a pass of W tokens (the rollback: the state backup
// restored and the recurrence replayed for m tokens) against commit(W), one line per W and m (median of 3).
// --sweep: after one prefill of P tokens per slot, the pass time of every width W with K * W <= BMAX (3 passes each,
// the median), one line per width: the table PassCosts::multi is checked against.
#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/builtin.h"
#include "core/registry.h"
#include "models/model_registry.h"
#include "models/qwen4exp/qwen4exp.h"

namespace {

struct Options {
    std::string model, backend = "auto", mtp;
    int prefill = 512, decode = 64, width = 1, rounds = 3, steps = 3, slots = 1;
    bool sweep = false, commit = false;
    int64_t ctx = 4096;
};

// An option with a number or a name after it: false if `a` is none of them
bool set_option(Options& o, const std::string& a, const std::string& v) {
    if (a == "--backend") return o.backend = v, true;
    if (a == "--mtp") return o.mtp = v, true;
    if (a == "--ctx") return o.ctx = std::stoll(v), true;
    int* number = a == "-p"        ? &o.prefill
                  : a == "-d"      ? &o.decode
                  : a == "-b"      ? &o.width
                  : a == "-r"      ? &o.rounds
                  : a == "-k"      ? &o.steps
                  : a == "--slots" ? &o.slots
                                   : nullptr;
    if (number) *number = std::stoi(v);
    return number != nullptr;
}

Options parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("usage: tona-bench MODEL.gguf [-p N] [-d N] [-b N] [-r N] [--ctx N]");
    Options o;
    o.model = argv[1];
    for (int i = 2; i < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--sweep" || a == "--commit") {
            (a == "--sweep" ? o.sweep : o.commit) = true, i--;
            continue;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value after " + a);
        if (!set_option(o, a, argv[i + 1])) throw std::invalid_argument("unknown option " + a);
    }
    return o;
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int32_t argmax(const float* v, size_t n) { return (int32_t)(std::max_element(v, v + n) - v); }

struct Round {
    double prefill_tps = 0, decode_tps = 0, pass_ms = 0, fill_ms = 0, step_ms = 0;
};

// The head after a pass: a fill with the next token, then o.steps chained steps on its own picks; adds the times
void run_head(tona::backend::Backend& be, const Options& o, int32_t next, Round& r) {
    double t0 = now_s();
    tona::backend::MtpPick pk = be.mtp_fill(next);
    r.fill_ms += (now_s() - t0) * 1e3;
    t0 = now_s();
    for (int k = 0; k < o.steps && pk.token >= 0; k++) pk = be.mtp_step(pk.token);
    r.step_ms += (now_s() - t0) * 1e3;
}

// Prompt tokens: a fixed spread over the vocabulary, the same in every round
Round one_round(tona::backend::Backend& be, const Options& o, size_t vocab) {
    be.reset();
    std::vector<int32_t> prompt(o.prefill);
    for (int i = 0; i < o.prefill; i++) prompt[i] = (int32_t)((uint64_t)(i + 1) * 2654435761u % vocab);
    Round r;
    double t0 = now_s();
    be.prefill(prompt.data(), o.prefill, nullptr);
    r.prefill_tps = o.prefill / (now_s() - t0);
    std::vector<int32_t> tok(o.width, prompt.back());
    const int passes = o.decode / o.width;
    double t_pass = 0;
    t0 = now_s();
    for (int i = 0; i < passes; i++) {
        const double tp = now_s();
        const float* lg = be.forward(tok.data(), o.width);
        for (int b = 0; b < o.width; b++) tok[b] = argmax(lg + (size_t)b * vocab, vocab);
        be.commit(o.width);
        t_pass += now_s() - tp;
        if (!o.mtp.empty()) run_head(be, o, tok[o.width - 1], r);
    }
    r.decode_tps = passes * o.width / (now_s() - t0);
    r.pass_ms = t_pass * 1e3 / passes, r.fill_ms /= passes, r.step_ms /= passes * std::max(1, o.steps);
    return r;
}

// K slots, each prefilled with its own prompt, then passes of one forward_multi over all slots (WIDTH tokens each, all
// committed); decode_tps counts the tokens of all slots, pass_ms is the time of one batched pass
Round multi_round(tona::backend::Backend& be, const Options& o, size_t vocab) {
    const int k = o.slots;
    std::vector<int> slot(k), n(k, o.width);
    std::vector<int32_t> tok((size_t)k * o.width);
    Round r;
    double t0 = now_s();
    for (int s = 0; s < k; s++) {
        slot[s] = s;
        be.use_slot(s);
        be.reset();
        std::vector<int32_t> prompt(o.prefill);
        for (int i = 0; i < o.prefill; i++) prompt[i] = (int32_t)((uint64_t)(i + 1 + 977 * s) * 2654435761u % vocab);
        be.prefill(prompt.data(), o.prefill, nullptr);
        std::fill(tok.begin() + (size_t)s * o.width, tok.begin() + (size_t)(s + 1) * o.width, prompt.back());
    }
    r.prefill_tps = (double)k * o.prefill / (now_s() - t0);
    const int passes = o.decode / o.width;
    double t_pass = 0;
    t0 = now_s();
    for (int i = 0; i < passes; i++) {
        const double tp = now_s();
        const float* lg = be.forward_multi(slot.data(), n.data(), k, tok.data());
        for (size_t b = 0; b < tok.size(); b++) tok[b] = argmax(lg + b * vocab, vocab);
        for (int s = 0; s < k; s++) be.use_slot(s), be.commit(o.width);
        t_pass += now_s() - tp;
    }
    r.decode_tps = (double)passes * o.width * k / (now_s() - t0);
    r.pass_ms = t_pass * 1e3 / passes;
    return r;
}

// One prefill per slot, then the pass time of every width that fits BMAX over the slots (the median of 3 passes)
void sweep(tona::backend::Backend& be, const Options& o, size_t vocab) {
    const int k = o.slots;
    std::vector<int> slot(k);
    std::vector<int32_t> tok((size_t)tona::backend::BMAX);
    for (int s = 0; s < k; s++) {
        slot[s] = s;
        be.use_slot(s);
        be.reset();
        std::vector<int32_t> prompt(o.prefill);
        for (int i = 0; i < o.prefill; i++) prompt[i] = (int32_t)((uint64_t)(i + 1 + 977 * s) * 2654435761u % vocab);
        be.prefill(prompt.data(), o.prefill, nullptr);
    }
    for (int w = 1; k * w <= tona::backend::BMAX; w++) {
        std::vector<int> n(k, w);
        std::vector<double> ms;
        for (int r = 0; r < 3; r++) {
            std::vector<int32_t> in((size_t)k * w, tok[0]);
            const double t0 = now_s();
            be.forward_multi(slot.data(), n.data(), k, in.data());
            for (int s = 0; s < k; s++) be.use_slot(s), be.commit(w);
            ms.push_back((now_s() - t0) * 1e3);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("sweep slots %d width %d pos %lld pass_ms %.2f (%.2f ... %.2f)\n", k, w, (long long)be.pos(), ms[1],
                    ms[0], ms[2]);
    }
}

void summary(const char* what, std::vector<double> v, const char* unit = "tok/s") {
    std::sort(v.begin(), v.end());
    std::printf("%s: median %.2f %s, range %.2f ... %.2f (%zu rounds)\n", what, v[v.size() / 2], unit, v.front(),
                v.back(), v.size());
}

// The cost of a rejected draft: commit(m) with m below the width of the pass, against the full commit
void commit_sweep(tona::backend::Backend& be, const Options& o, size_t vocab) {
    std::vector<int32_t> prompt(o.prefill);
    for (int i = 0; i < o.prefill; i++) prompt[i] = (int32_t)((uint64_t)(i + 1) * 2654435761u % vocab);
    be.reset();
    be.prefill(prompt.data(), o.prefill, nullptr);
    for (int w = 2; w <= tona::backend::BMAX; w++) {
        for (int m = 1; m <= w; m++) {
            if (m != 1 && m != w && m != w / 2 && m != w - 1) continue;
            std::vector<double> ms;
            for (int r = 0; r < 3; r++) {
                const std::vector<int32_t> in((size_t)w, prompt.back());
                be.forward(in.data(), w);
                const double t0 = now_s();
                be.commit(m);
                ms.push_back((now_s() - t0) * 1e3);
            }
            std::sort(ms.begin(), ms.end());
            std::printf("commit width %d accept %d pos %lld commit_ms %.3f (%.3f ... %.3f)\n", w, m,
                        (long long)be.pos(), ms[1], ms[0], ms[2]);
        }
    }
}

int run(int argc, char** argv) {
    const Options o = parse(argc, argv);
    if (o.width < 1 || o.decode < o.width || o.prefill < 1) throw std::invalid_argument("need 1 <= -b <= -d, -p >= 1");
    tona::backend::register_builtin();
    const auto model_ptr = tona::load_model(o.model);
    const tona::ModelBase& model = *model_ptr;
    tona::backend::CreateOptions co;
    co.max_ctx = o.ctx;
    // --mtp embedded: the MTP layer inside the model file (Ornith), which the backend loads by itself
    std::unique_ptr<tona::MtpHead> head;
    if (!o.mtp.empty() && o.mtp != "embedded")
        head = std::make_unique<tona::MtpHead>(o.mtp, tona::model_as<tona::Qwen4ExpModel>(model).hp()),
        co.mtp = head.get();
    auto be = tona::backend::registry::create(o.backend, model, co);
    if (!o.mtp.empty() && !be->has_mtp()) throw std::invalid_argument("--mtp: the backend has no MTP head");
    const size_t vocab = (size_t)model.lm_head()->dims[1];
    std::printf("Backend %s, prefill %d, decode %d in passes of %d, %d slots, %d rounds\n", be->info().name.c_str(),
                o.prefill, o.decode, o.width, o.slots, o.rounds);
    std::vector<double> pre, dec, pms, fms, sms;
    if (o.slots > be->seqs()) throw std::invalid_argument("--slots: the backend has fewer sequences (TONA_SEQS)");
    if (o.sweep) return sweep(*be, o, vocab), 0;
    if (o.commit) return commit_sweep(*be, o, vocab), 0;
    const auto round = [&] { return o.slots > 1 ? multi_round(*be, o, vocab) : one_round(*be, o, vocab); };
    const Round w = round();
    std::printf("  warmup: prefill %.2f tok/s, decode %.2f tok/s (not counted)\n", w.prefill_tps, w.decode_tps);
    for (int i = 0; i < o.rounds; i++) {
        const Round r = round();
        std::printf("  round %d: prefill %.2f tok/s, decode %.2f tok/s, pass %.2f ms, MTP fill %.2f ms, step %.2f ms\n",
                    i + 1, r.prefill_tps, r.decode_tps, r.pass_ms, r.fill_ms, r.step_ms);
        pre.push_back(r.prefill_tps), dec.push_back(r.decode_tps), pms.push_back(r.pass_ms), fms.push_back(r.fill_ms),
            sms.push_back(r.step_ms);
    }
    summary("prefill", pre);
    summary("decode", dec);
    summary("pass", pms, "ms");
    if (!o.mtp.empty()) summary("MTP fill", fms, "ms"), summary("MTP step", sms, "ms");
#ifndef _WIN32
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);  // major faults: pages read back from disk (dropped weights, n-gram rows)
    std::printf("page-ins: %ld major faults over the whole run\n", ru.ru_majflt);
#endif
    return 0;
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
