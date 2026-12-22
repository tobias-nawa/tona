// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the phrase tables of project memory make of each sentence of a labeled set (#1642), for the comparison with the
// judges. Usage: tona-memory-gate SETS.tsv   (split<TAB>language<TAB>class<TAB>text, as engine/context/tests/data/
// memory_judge_sets.tsv). Prints "row<TAB>predicted class<TAB>explicit": the class of the first candidate the gate
// finds (rule, decision, fact, dead_end) or none. \n and \t in the text are escapes.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

#include "context/memory/memory_gate.h"
#include "context/memory/memory_judge_prompt.h"

namespace {

std::string unescape(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size() && (s[i + 1] == 'n' || s[i + 1] == 't' || s[i + 1] == '\\')) {
            out.push_back(s[i + 1] == 'n' ? '\n' : s[i + 1] == 't' ? '\t' : '\\');
            i++;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--prompt") return std::cout << tona::context::kJudgePrompt << "\n", 0;
    if (argc != 2) return std::fprintf(stderr, "usage: tona-memory-gate SETS.tsv | --prompt\n"), 2;
    std::ifstream in(argv[1]);
    if (!in) return std::fprintf(stderr, "cannot read %s\n", argv[1]), 2;
    size_t row = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        size_t at[3], from = 0;
        bool ok = true;
        for (size_t& a : at) {
            a = line.find('\t', from);
            if (a == std::string::npos)
                ok = false;
            else
                from = a + 1;
        }
        if (!ok) continue;
        const auto found = tona::context::gate_user_message(unescape(line.substr(at[2] + 1)));
        std::string cls = "none";
        bool explicit_request = false;
        for (const auto& g : found) {
            if (g.forget) continue;
            cls = tona::context::memory_kind_name(g.kind);
            explicit_request = g.explicit_request;
            break;
        }
        std::cout << row++ << '\t' << cls << '\t' << (explicit_request ? 1 : 0) << '\n';
    }
    return 0;
}
