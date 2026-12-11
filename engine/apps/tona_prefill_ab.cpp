// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Quality of a prefill variant (docs/backends/README.md#checks, item 2): texts prefilled in one call, then a tail of
// tokens teacher-forced in passes of one token, once with environment A and once with environment B. The tail rows of A
// are kept in memory; per tail token one line in the format of TONA_MULTI_DUMP, so scripts/nll-compare.py applies the
// fixed rule unchanged:
//   text position nll_A nll_B KL(A||B) top1_equal
// The prefill is where the variant acts; the tail shows what it does to the decode that follows it.
// Usage: tona-prefill-ab MODEL.gguf --env-a NAME=VALUE --env-b NAME=VALUE [-p PREFILL] [-n TAIL] [--ctx N] IDS...
//   IDS: token ids separated by white space (tona-tokenize prints them one per line), at least PREFILL + TAIL + 1
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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
    std::string model, env_a, env_b;
    std::vector<std::string> files;
    int prefill = 16384, tail = 10000;
    int64_t ctx = 28000;
};

// One option with a value; false when `a` is not an option of this tool
bool take_option(Options& o, const std::string& a, const std::string& v) {
    if (a == "--env-a")
        o.env_a = v;
    else if (a == "--env-b")
        o.env_b = v;
    else if (a == "-p")
        o.prefill = std::stoi(v);
    else if (a == "-n")
        o.tail = std::stoi(v);
    else if (a == "--ctx")
        o.ctx = std::stoll(v);
    else
        return false;
    return true;
}

Options parse(int argc, char** argv) {
    if (argc < 2)
        throw std::invalid_argument("usage: tona-prefill-ab MODEL.gguf --env-a A=1 --env-b B=1 [-p N] [-n N] IDS...");
    Options o;
    o.model = argv[1];
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (i + 1 < argc && take_option(o, a, argv[i + 1]))
            i++;
        else
            o.files.push_back(a);
    }
    if (o.env_a.find('=') == std::string::npos || o.env_b.find('=') == std::string::npos || o.files.empty())
        throw std::invalid_argument("need --env-a NAME=VALUE, --env-b NAME=VALUE and at least one ids file");
    return o;
}

void set_env(const std::string& nv) {
    const size_t eq = nv.find('=');
#ifdef _WIN32
    _putenv_s(nv.substr(0, eq).c_str(), nv.substr(eq + 1).c_str());
#else
    setenv(nv.substr(0, eq).c_str(), nv.substr(eq + 1).c_str(), 1);
#endif
}

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<int32_t> ids;
    long v;
    while (f >> v) ids.push_back(static_cast<int32_t>(v));
    return ids;
}

// log-softmax in double
std::vector<double> log_probs(const float* lg, size_t n) {
    double mx = lg[0];
    for (size_t i = 1; i < n; i++) mx = std::max(mx, static_cast<double>(lg[i]));
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += std::exp(static_cast<double>(lg[i]) - mx);
    const double lse = mx + std::log(sum);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; i++) out[i] = static_cast<double>(lg[i]) - lse;
    return out;
}

void compare_row(int text, int64_t pos, const float* a, const float* b, size_t vocab, int32_t target) {
    const std::vector<double> la = log_probs(a, vocab), lb = log_probs(b, vocab);
    double kl = 0;
    size_t ta = 0, tb = 0;
    for (size_t i = 0; i < vocab; i++) {
        kl += std::exp(la[i]) * (la[i] - lb[i]);
        if (la[i] > la[ta]) ta = i;
        if (lb[i] > lb[tb]) tb = i;
    }
    std::printf("%d %lld %.6f %.6f %.6e %d\n", text, static_cast<long long>(pos), -la[static_cast<size_t>(target)],
                -lb[static_cast<size_t>(target)], kl, ta == tb ? 1 : 0);
}

// Prefill and tail of one arm; each tail row goes to `sink(i, row)`
template <typename Sink>
void run_arm(tona::backend::Backend& be, const std::vector<int32_t>& t, const Options& o, size_t vocab, Sink sink) {
    be.reset();
    be.prefill(t.data(), o.prefill);
    for (int j = 0; j < o.tail; j++) {
        const size_t i = static_cast<size_t>(o.prefill) + static_cast<size_t>(j);
        sink(j, be.forward(&t[i], 1));
        be.commit(1);
    }
    (void)vocab;
}

int run(int argc, char** argv) {
    const Options o = parse(argc, argv);
    tona::backend::register_builtin();
    const auto model_ptr = tona::load_model_as<tona::Qwen4ExpModel>(o.model);
    const tona::Qwen4ExpModel& model = *model_ptr;
    tona::backend::CreateOptions co;
    co.max_ctx = o.ctx;
    auto be = tona::backend::registry::create("auto", model, co);
    const size_t vocab = model.hp().vocab;
    for (size_t k = 0; k < o.files.size(); k++) {
        const std::vector<int32_t> t = read_ids(o.files[k]);
        if (static_cast<int64_t>(t.size()) < static_cast<int64_t>(o.prefill) + o.tail + 1)
            throw std::runtime_error(o.files[k] + " has fewer than PREFILL + TAIL + 1 ids");
        std::fprintf(stderr, "text %zu: %s, prefill %d, tail %d\n", k, o.files[k].c_str(), o.prefill, o.tail);
        std::vector<float> rows(static_cast<size_t>(o.tail) * vocab);
        set_env(o.env_a);
        run_arm(*be, t, o, vocab, [&](int j, const float* lg) {
            std::copy(lg, lg + vocab, rows.begin() + static_cast<ptrdiff_t>(j) * static_cast<ptrdiff_t>(vocab));
        });
        set_env(o.env_b);
        run_arm(*be, t, o, vocab, [&](int j, const float* lg) {
            const size_t i = static_cast<size_t>(o.prefill) + static_cast<size_t>(j);
            compare_row(static_cast<int>(k), static_cast<int64_t>(i), rows.data() + static_cast<size_t>(j) * vocab, lg,
                        vocab, t[i + 1]);
        });
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tona-prefill-ab: %s\n", e.what());
        return 1;
    }
}
