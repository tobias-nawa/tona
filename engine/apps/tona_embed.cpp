// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Embeds texts with the Qwen3 embedding model and prints vectors and timing.
// Usage: tona-embed MODEL.gguf --in TEXTS.jsonl [--out VECTORS.jsonl] [--ids-out IDS.jsonl] [--backend cpu|cuda|auto]
// [--repeat N]
//   TEXTS.jsonl: one JSON string per line. VECTORS.jsonl: {"i", "embedding"} per line; --ids-out FILE adds the
//   token ids of every text as {"i", "ids"} per line.
//   stderr: one JSON line per repeat with tokens, seconds and tokens per second (the embedder's time, not tokenizing).
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#include "backends/builtin.h"
#include "core/registry.h"
#include "models/qwen3_embed/service.h"
#include "third_party/nlohmann/json.hpp"

namespace {

using nlohmann::json;

std::vector<std::string> read_texts(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(path + ": cannot read");
    std::vector<std::string> texts;
    for (std::string line; std::getline(f, line);)
        if (!line.empty()) texts.push_back(json::parse(line).get<std::string>());
    return texts;
}

struct Args {
    std::string model, in, out, ids_out, backend = "auto";
    int repeat = 1;
};

bool parse(int argc, char** argv, Args& a) {
    if (argc < 2) return false;
    a.model = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--in")
            a.in = v;
        else if (k == "--out")
            a.out = v;
        else if (k == "--ids-out")
            a.ids_out = v;
        else if (k == "--backend")
            a.backend = v;
        else if (k == "--repeat")
            a.repeat = std::stoi(v);
        else
            return false;
    }
    return !a.in.empty() && a.repeat >= 1;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) {
        fprintf(stderr,
                "Usage: tona-embed MODEL.gguf --in TEXTS.jsonl [--out VECTORS.jsonl] [--ids-out IDS.jsonl] [--backend "
                "cpu|cuda|auto] [--repeat N]\n");
        return 2;
    }
    try {
        tona::backend::register_builtin();
        auto model = std::make_unique<tona::qwen3_embed::Model>(a.model);
        auto embedder = tona::backend::registry::create_embed(a.backend, *model);
        tona::qwen3_embed::EmbeddingService svc(std::move(model), std::move(embedder));
        const std::vector<std::string> texts = read_texts(a.in);
        tona::qwen3_embed::Embedded r;
        for (int rep = 0; rep < a.repeat; rep++) {
            r = svc.embed(texts);
            fprintf(stderr, "%s\n",
                    json({{"backend", svc.backend()},
                          {"texts", texts.size()},
                          {"tokens", r.tokens},
                          {"seconds", r.seconds},
                          {"tokens_per_s", r.seconds > 0 ? (double)r.tokens / r.seconds : 0.0}})
                        .dump()
                        .c_str());
        }
        if (!a.ids_out.empty()) {
            std::ofstream o(a.ids_out);
            for (size_t i = 0; i < texts.size(); i++)
                o << json({{"i", i}, {"ids", svc.model().encode(texts[i])}}).dump() << "\n";
        }
        if (!a.out.empty()) {
            std::ofstream o(a.out);
            for (size_t i = 0; i < r.vectors.size(); i++)
                o << json({{"i", i}, {"embedding", r.vectors[i]}}).dump() << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
