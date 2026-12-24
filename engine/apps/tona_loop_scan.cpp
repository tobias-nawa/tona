// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Longest exactly periodic run in wanted text: every file is tokenized with the model's vocabulary and fed through the
// loop detector (server/signals/loop_guard.h). Prints per file the tokens and the longest run (unit of up to 256
// tokens, first copy included), then the distribution. The bound of the detector must lie well above the longest of
// these. Binary files (a NUL byte in the first 4 KiB) are skipped. Usage: tona-loop-scan MODEL.gguf FILE...  or  @LIST
// (one path per line)
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "server/signals/loop_guard.h"

namespace {

struct Found {
    int span = 0, period = 0;
    size_t tokens = 0;
    std::string name;
};

Found scan(const std::string& name, const std::vector<int32_t>& toks) {
    tona::server::LoopGuard g;
    Found f;
    f.name = name, f.tokens = toks.size();
    for (const int32_t t : toks) {
        const auto st = g.feed(t);
        if (st.span > f.span) f.span = st.span, f.period = st.period;
    }
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    try {
        tona::Gguf g(argv[1]);
        tona::Tokenizer tok(g);
        std::vector<std::string> paths(argv + 2, argv + argc);
        if (paths.size() == 1 && paths[0][0] == '@') {
            std::ifstream list(paths[0].substr(1));
            paths.clear();
            for (std::string l; std::getline(list, l);) paths.push_back(l);
        }
        std::vector<Found> all;
        for (const std::string& path : paths) {
            std::ifstream in(path, std::ios::binary);
            if (!in) continue;
            std::ostringstream ss;
            ss << in.rdbuf();
            const std::string text = ss.str();
            if (text.substr(0, 4096).find('\0') != std::string::npos) continue;
            all.push_back(scan(path, tok.encode(text)));
        }
        std::sort(all.begin(), all.end(), [](const Found& a, const Found& b) { return a.span > b.span; });
        for (size_t i = 0; i < std::min<size_t>(all.size(), 25); i++)
            std::printf("%6d tokens in a run, unit %3d, file of %7zu tokens: %s\n", all[i].span, all[i].period,
                        all[i].tokens, all[i].name.c_str());
        std::printf("%zu files\n", all.size());
        for (const double q : {0.5, 0.9, 0.99, 0.999, 0.9999})
            std::printf("quantile %.3f of the longest run: %d tokens\n", q,
                        all[(size_t)((1 - q) * (double)(all.size() - 1))].span);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
