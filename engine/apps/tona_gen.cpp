// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Greedy generation through the Backend interface, for any backend and architecture the program links: the prompt
// through the backend's prefill, then N tokens decoded one per pass from the argmax. Prints the text on stdout and the
// token ids, the prefill and decode rates on stderr. Backend-specific probes (expert slots, verify widths, drafters)
// are the backend's own tools (tona-hip-gen for HIP).
// Usage: tona-gen MODEL.gguf "PROMPT" [--backend NAME|auto] [-n TOKENS] [--ctx N] [--ignore-eos]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/builtin.h"
#include "base/tona_args.h"
#include "core/registry.h"
#include "gguf/tokenizer.h"
#include "models/model_registry.h"

namespace {

struct Options {
    std::string model, prompt, backend = "auto";
    int n_gen = 32;
    int64_t ctx = 4096;
    bool ignore_eos = false;
};

Options parse(int argc, char** argv) {
    if (argc < 3)
        throw std::invalid_argument(
            "usage: tona-gen MODEL.gguf \"PROMPT\" [--backend NAME|auto] [-n N] [--ctx N] [--ignore-eos]");
    Options o{argv[1], argv[2]};
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        const bool has_value = i + 1 < argc;
        if (a == "--backend" && has_value)
            o.backend = argv[++i];
        else if (a == "-n" && has_value)
            o.n_gen = tona::tools::parse_int(argv[++i]);
        else if (a == "--ctx" && has_value)
            o.ctx = tona::tools::parse_int64(argv[++i]);
        else if (a == "--ignore-eos")
            o.ignore_eos = true;
        else
            throw std::invalid_argument("unknown argument " + a);
    }
    return o;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int32_t argmax(const float* v, size_t n) { return (int32_t)(std::max_element(v, v + n) - v); }

int run(int argc, char** argv) {
    const Options o = parse(argc, argv);
    tona::backend::register_builtin();
    const auto model = tona::load_model(o.model);
    const tona::Tokenizer tok(model->gguf());
    std::vector<int32_t> ids = tok.encode(o.prompt);
    if (ids.empty() || (int64_t)ids.size() + o.n_gen > o.ctx)
        throw std::invalid_argument("the prompt is empty or prompt plus -n does not fit --ctx");
    tona::backend::CreateOptions co;
    co.max_ctx = o.ctx;
    const auto be = tona::backend::registry::create(o.backend, *model, co);
    const size_t vocab = model->moe_shape().vocab;
    std::fprintf(stderr, "backend %s, prompt %zu tokens\n", be->info().name.c_str(), ids.size());

    auto t0 = std::chrono::steady_clock::now();
    if (ids.size() > 1) be->prefill(ids.data(), (int)ids.size() - 1);
    const double prefill_s = seconds_since(t0);
    int32_t next = ids.back();
    std::vector<int32_t> out;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < o.n_gen; i++) {
        next = argmax(be->forward(&next, 1), vocab);
        be->commit(1);
        out.push_back(next);
        if (!o.ignore_eos && next == tok.eos()) break;
    }
    const double decode_s = seconds_since(t0);
    std::fputs(tok.decode(out).c_str(), stdout);
    std::fputs("\n", stdout);
    std::fprintf(stderr, "ids:");
    for (int32_t id : out) std::fprintf(stderr, " %d", id);
    std::fprintf(stderr, "\nprefill %.1f tok/s (%zu tokens), decode %.2f tok/s (%zu tokens, passes of 1)\n",
                 (double)(ids.size() - 1) / std::max(prefill_s, 1e-9), ids.size() - 1, (double)out.size() / decode_s,
                 out.size());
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
