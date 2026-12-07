// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Logits of the CPU reference for a fixed token sequence, teacher-forced, in the file format of tona-logits-dump
// (uint32 vocab, uint32 count, then per position int32 index and vocab float32). Needs no GPU. With TRACE.bin the
// residual after every layer is written too: per position n_layer rows of float32 (the width follows from the size).
// Usage: tona-ref-dump MODEL.gguf IDS.txt OUT.bin [TRACE.bin]
#include <cstdio>
#include <exception>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "models/model_registry.h"
#include "models/ref/ref.h"

namespace {

int run(const char* model_path, const char* ids_path, const char* out_path, const char* trace_path) {
    const std::unique_ptr<tona::ModelBase> model = tona::load_model(model_path);
    std::ifstream f(ids_path);
    if (!f) throw std::runtime_error(std::string(ids_path) + ": cannot read");
    std::vector<int32_t> ids;
    for (long v; f >> v;) ids.push_back((int32_t)v);
    if (ids.empty()) throw std::runtime_error("no ids");
    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error(std::string(out_path) + ": cannot write");
    const uint32_t head[2] = {model->moe_shape().vocab, (uint32_t)ids.size()};
    out.write(reinterpret_cast<const char*>(head), sizeof head);
    std::ofstream trace_out;
    if (trace_path) trace_out.open(trace_path, std::ios::binary);
    const auto oracle = tona::ref::make_oracle(*model);
    for (size_t i = 0; i < ids.size(); i++) {
        tona::ref::Trace trace;
        const std::vector<float> lg = oracle->step(ids[i], trace_path ? &trace : nullptr);
        for (const auto& r : trace.residual)
            trace_out.write(reinterpret_cast<const char*>(r.data()), (std::streamsize)(r.size() * sizeof(float)));
        const int32_t idx = (int32_t)i;
        out.write(reinterpret_cast<const char*>(&idx), sizeof idx);
        out.write(reinterpret_cast<const char*>(lg.data()), (std::streamsize)(lg.size() * sizeof(float)));
        if ((i + 1) % 64 == 0) std::fprintf(stderr, "%zu/%zu\n", i + 1, ids.size());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4 && argc != 5)
            throw std::invalid_argument("usage: tona-ref-dump MODEL.gguf IDS.txt OUT.bin [TRACE.bin]");
        return run(argv[1], argv[2], argv[3], argc == 5 ? argv[4] : nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tona-ref-dump: %s\n", e.what());
        return 1;
    }
}
