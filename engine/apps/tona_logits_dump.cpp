// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dumps the logits of a model for a fixed token sequence, teacher-forced, so another engine's logits on the same ids
// can be compared with them (tools/logits_compare.py). Works for every architecture with a backend or an oracle. Usage:
// tona-logits-dump MODEL.gguf IDS.txt OUT.bin [--last K] [--width W] [--ctx N] [--oracle] [--max N] [--prefill]
// [--nll-out FILE]
//   IDS.txt: token ids separated by white space (tona-tokenize prints them one per line). The ids are fed in passes of
//   W tokens (default 1, at most 8); the logits of the last K positions (default 64) are written. --oracle runs the CPU
//   oracle instead of the backend; --max N cuts the sequence to its first N ids; --prefill runs the ids before the last
//   K through the backend's prefill (one call) and only the last K in passes, so those rows are the decode after a
//   kernel-prefilled prompt. --trace OUT.bin --trace-pos P[,P...] (oracle only): also writes the named intermediate
//   tensors at those positions, in the record format of tools/llama_logits_dump.cpp.
//   --nll-out FILE: also (with --prefill: instead) writes "position -log p of the next id" per line; with --prefill the
//   whole text goes through the backend's prefill and every row's -log p comes from it.
// OUT.bin: uint32 vocab, uint32 count, then per position int32 index and vocab float32 (the logits that predict the id
//   at index + 1).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/builtin.h"
#include "base/tona_args.h"
#include "core/host_logits.h"
#include "core/registry.h"
#include "models/model_registry.h"
#include "models/ref/ref.h"

namespace {

struct Options {
    std::string model, ids, out;
    int last = 64, width = 1, max_ids = 1 << 30;
    int64_t ctx = 0;
    bool oracle = false, prefill = false;
    std::string nll_out = {};
    std::string trace = {};
    std::set<size_t> trace_pos = {};
};

std::set<size_t> parse_positions(char* list) {
    std::set<size_t> pos;
    for (char* tok = std::strtok(list, ","); tok; tok = std::strtok(nullptr, ","))
        pos.insert((size_t)tona::tools::parse_int64(tok));
    return pos;
}

// An option with a value; false if the name is not one
bool parse_value(Options& o, const char* name, char* value) {
    if (!std::strcmp(name, "--last")) return o.last = tona::tools::parse_int(value), true;
    if (!std::strcmp(name, "--width")) return o.width = tona::tools::parse_int(value), true;
    if (!std::strcmp(name, "--max")) return o.max_ids = tona::tools::parse_int(value), true;
    if (!std::strcmp(name, "--ctx")) return o.ctx = tona::tools::parse_int64(value), true;
    if (!std::strcmp(name, "--nll-out")) return o.nll_out = value, true;
    if (!std::strcmp(name, "--trace")) return o.trace = value, true;
    if (!std::strcmp(name, "--trace-pos")) return o.trace_pos = parse_positions(value), true;
    return false;
}

Options parse(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("usage: tona-logits-dump MODEL.gguf IDS.txt OUT.bin [options]");
    Options o{argv[1], argv[2], argv[3]};
    for (int i = 4; i < argc; i++) {
        if (!std::strcmp(argv[i], "--oracle"))
            o.oracle = true;
        else if (!std::strcmp(argv[i], "--prefill"))
            o.prefill = true;
        else if (i + 1 >= argc || !parse_value(o, argv[i], argv[i + 1]))
            throw std::invalid_argument(std::string("unknown option: ") + argv[i]);
        else
            i++;
    }
    if (o.width < 1 || o.width > 8) throw std::invalid_argument("--width: 1 to 8");
    return o;
}

// "position -log p(ids[position + 1])" per line, the input of scripts/nll-pair.py
void write_nll(const std::string& path, const std::vector<float>& nll, size_t n) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error(path + ": cannot write");
    for (size_t i = 0; i + 1 < n; i++) f << i << ' ' << nll[i] << '\n';
}

std::vector<int32_t> read_ids(const std::string& path, int max_ids) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(path + ": cannot read");
    std::vector<int32_t> ids;
    for (long v; f >> v && (int)ids.size() < max_ids;) ids.push_back((int32_t)v);
    return ids;
}

// The rows of the last K positions, as they come
class Dump {
public:
    Dump(const std::string& path, size_t vocab, size_t n, int last)
        : vocab_(vocab), first_(n > (size_t)last ? n - last : 0) {
        out_.open(path, std::ios::binary);
        if (!out_) throw std::runtime_error(path + ": cannot write");
        const uint32_t head[2] = {(uint32_t)vocab, (uint32_t)(n - first_)};
        out_.write(reinterpret_cast<const char*>(head), sizeof head);
    }
    void row(size_t index, const float* logits) {
        if (index < first_) return;
        const int32_t i = (int32_t)index;
        out_.write(reinterpret_cast<const char*>(&i), sizeof i);
        out_.write(reinterpret_cast<const char*>(logits), (std::streamsize)(vocab_ * sizeof(float)));
    }

private:
    std::ofstream out_;
    size_t vocab_, first_;
};

// One record per named tensor: position, name length, name, count, floats
void write_trace(std::ofstream& out, size_t pos, const tona::ref::Trace& tr) {
    for (const auto& [name, v] : tr.named) {
        const uint32_t head[2] = {(uint32_t)pos, (uint32_t)name.size()}, count = (uint32_t)v.size();
        out.write(reinterpret_cast<const char*>(head), sizeof head);
        out.write(name.data(), (std::streamsize)name.size());
        out.write(reinterpret_cast<const char*>(&count), sizeof count);
        out.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(float)));
    }
}

// Oracles that fill the MoE parts: the routed plus shared output of each block as "ffn_out-<layer>" (llama.cpp's cb
// name) and the chosen experts as "experts-<layer>"
void note_moe(tona::ref::Trace& tr) {
    for (size_t l = 0; l < tr.moe_routed.size() && l < tr.moe_shared.size(); l++) {
        std::vector<float> y(tr.moe_routed[l].size());
        for (size_t j = 0; j < y.size(); j++) y[j] = tr.moe_routed[l][j] + tr.moe_shared[l][j];
        tr.named.emplace_back("ffn_out-" + std::to_string(l), std::move(y));
    }
    for (size_t l = 0; l < tr.router_gap.size(); l++)
        tr.named.emplace_back("router_gap-" + std::to_string(l), std::vector<float>{tr.router_gap[l]});
    for (size_t l = 0; l < tr.experts.size(); l++)
        tr.named.emplace_back("experts-" + std::to_string(l),
                              std::vector<float>(tr.experts[l].begin(), tr.experts[l].end()));
}

void run_oracle(const tona::ModelBase& model, const Options& o, const std::vector<int32_t>& ids, Dump& dump) {
    const auto fw = tona::ref::make_oracle(model);
    std::ofstream trace_out;
    if (!o.trace.empty()) trace_out.open(o.trace, std::ios::binary);
    for (size_t i = 0; i < ids.size(); i++) {
        tona::ref::Trace tr;
        tr.want_named = o.trace_pos.contains(i);
        tr.want_moe = tr.want_named;
        const std::vector<float> lg = fw->step(ids[i], tr.want_named ? &tr : nullptr);
        if (tr.want_named) note_moe(tr);
        if (tr.want_named) write_trace(trace_out, i, tr);
        dump.row(i, lg.data());
        if ((i + 1) % 16 == 0) std::fprintf(stderr, "%zu/%zu\n", i + 1, ids.size());
    }
}

void run_backend(const tona::ModelBase& model, const Options& o, const std::vector<int32_t>& ids, Dump& dump) {
    tona::backend::register_builtin();
    tona::backend::CreateOptions co;
    co.max_ctx = o.ctx > 0 ? o.ctx : (int64_t)ids.size() + 16;
    const auto be = tona::backend::registry::create("auto", model, co);
    std::fprintf(stderr, "backend %s, %zu ids, passes of %d\n", be->info().name.c_str(), ids.size(), o.width);
    const size_t vocab = model.dims().vocab;
    size_t start = 0;
    if (o.prefill && !o.nll_out.empty()) {  // the whole text through the prefill, -log p of every token
        std::vector<float> nll;
        be->prefill(ids.data(), (int)ids.size(), &nll);
        write_nll(o.nll_out, nll, ids.size());
        return;
    }
    std::vector<float> nll(ids.size(), 0.0f);
    if (o.prefill) {
        start = ids.size() > (size_t)o.last ? ids.size() - (size_t)o.last : 0;
        const auto t0 = std::chrono::steady_clock::now();
        if (start > 0) be->prefill(ids.data(), (int)start, nullptr);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "prefill: %zu tokens in %.2f s (%.0f tokens/s)\n", start, sec, (double)start / sec);
    }
    for (size_t i = start; i < ids.size(); i += (size_t)o.width) {
        const int nb = (int)std::min<size_t>((size_t)o.width, ids.size() - i);
        const float* lg = be->forward(&ids[i], nb);
        for (int j = 0; j < nb; j++) {
            dump.row(i + (size_t)j, lg + (size_t)j * vocab);
            if (!o.nll_out.empty() && i + (size_t)j + 1 < ids.size())
                nll[i + (size_t)j] = (float)tona::backend::neg_log_p(lg + (size_t)j * vocab, vocab, ids[i + j + 1]);
        }
        be->commit(nb);
        if ((i / o.width + 1) % 256 == 0) std::fprintf(stderr, "%zu/%zu\n", i + (size_t)nb, ids.size());
    }
    if (!o.nll_out.empty()) write_nll(o.nll_out, nll, ids.size());
}

int run(int argc, char** argv) {
    const Options o = parse(argc, argv);
    const std::unique_ptr<tona::ModelBase> model = tona::load_model(o.model);
    const std::vector<int32_t> ids = read_ids(o.ids, o.max_ids);
    if (ids.empty()) throw std::runtime_error("no ids");
    Dump dump(o.out, model->dims().vocab, ids.size(), o.last);
    if (o.oracle)
        run_oracle(*model, o, ids, dump);
    else
        run_backend(*model, o, ids, dump);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
