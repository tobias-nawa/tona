// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/detect_cmd.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>

#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "nlohmann/json.hpp"
#include "watermark/detect.h"

namespace tona::client {

namespace fs = std::filesystem;
using nlohmann::json;
namespace wm = tona::watermark;

namespace {

constexpr std::uintmax_t kMaxText = 64u << 20;

struct Options {
    std::vector<std::string> models, files;
    bool as_json = false;
    size_t first = 0;  // only the first N tokens (0: all); the power of the test at a given length
};

bool parse(const std::vector<std::string>& args, Options& o, std::string& err) {
    for (size_t i = 0; i < args.size(); i++) {
        if (args[i] == "--json") {
            o.as_json = true;
        } else if (args[i] == "--first" && i + 1 < args.size()) {
            o.first = (size_t)std::strtoull(args[++i].c_str(), nullptr, 10);
        } else if (args[i] == "--model" && i + 1 < args.size()) {
            o.models.push_back(args[++i]);
        } else if (args[i] != "-" && args[i].starts_with("--")) {
            err = "unknown option " + args[i];
            return false;
        } else {
            o.files.push_back(args[i]);
        }
    }
    if (o.files.empty()) err = "no file given (a path, or - for standard input)";
    return err.empty();
}

// The first shard (or the only file) of each model; the drafters carry no tokenizer of their own worth testing
std::vector<std::string> installed_models(const std::string& dir) {
    std::vector<std::string> out;
    std::error_code ec;
    if (!fs::exists(dir, ec)) return out;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (it->path().extension() != ".gguf" || name.starts_with("mtp-") || name.starts_with("dflash-")) continue;
        if (name.contains("-of-") && !name.contains("-00001-of-")) continue;
        out.push_back(it->path().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

struct Vocab {
    std::string model;
    std::unique_ptr<Tokenizer> tok;
    wm::GateTables gates;
};

// Models that share a vocabulary give the same ids, so the text is scored once for them (and the p-value is not
// multiplied for a test that is no new test)
std::vector<Vocab> load_vocabs(const std::vector<std::string>& models, std::string& warn) {
    std::vector<Vocab> out;
    std::set<std::vector<int32_t>> seen;
    for (const std::string& path : models) {
        try {
            Gguf g(path);
            auto tok = std::make_unique<Tokenizer>(g);
            std::vector<int32_t> fp = tok->encode("The quick brown fox, jumps over 12,345 lazy dogs.\n```py\n");
            fp.push_back(tok->n_vocab());
            if (!seen.insert(fp).second) continue;
            Vocab v;
            v.model = path, v.gates = wm::gate_tables(*tok), v.tok = std::move(tok);
            out.push_back(std::move(v));
        } catch (const std::exception& e) {
            warn += path + ": " + e.what() + "\n";
        }
    }
    return out;
}

bool read_text(const std::string& file, std::string& text, std::string& err) {
    if (file == "-") {
        if (!read_detect_stream(std::cin, static_cast<size_t>(kMaxText), text, err)) {
            err = "standard input: " + err;
            return false;
        }
        return true;
    }
    std::error_code ec;
    if (!fs::is_regular_file(file, ec) || ec) {
        err = file + ": not a readable text file of at most 64 MB";
        return false;
    }
    const std::uintmax_t sz = fs::file_size(file, ec);
    if (ec || sz > kMaxText) {
        err = file + ": not a readable text file of at most 64 MB";
        return false;
    }
    std::ifstream f(file, std::ios::binary);
    if (!f) {
        err = file + ": could not open file";
        return false;
    }
    if (!read_detect_stream(f, static_cast<size_t>(kMaxText), text, err)) {
        err = file + ": " + err;
        return false;
    }
    return true;
}

struct Best {
    wm::Result r;
    std::string model;
};

Best score_text(const std::vector<Vocab>& vocabs, const std::string& text, size_t first) {
    Best best;
    for (const Vocab& v : vocabs) {
        // Special tokens in the text stay text: a human text that contains "<think>" must not switch the gates
        std::vector<int32_t> ids = v.tok->encode(text, Tokenizer::Special::none);
        if (first && ids.size() > first) ids.resize(first);
        const wm::Result r = wm::detect(ids, v.gates);
        if (best.model.empty() || r.p_value < best.r.p_value) best.r = r, best.model = v.model;
    }
    return best;
}

std::string rate_text(const wm::Result& r, int tests) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "p = %.2g; a text without the mark is flagged at most once in %.0f",
                  r.p_value * tests, 1 / wm::kAlpha);
    return buf;
}

void print_plain(std::ostream& out, const std::string& file, const Best& b, int tests, bool several) {
    const wm::Verdict v = wm::verdict(b.r, tests);
    if (several) out << file << ":\n";
    char score[64];
    std::snprintf(score, sizeof score, "%.3f (0.500 without a mark)", b.r.mean);
    out << "score: " << score << "\n"
        << "tokens: " << b.r.tokens << ", counted: " << b.r.scored << "\n"
        << "false-positive rate: " << rate_text(b.r, tests) << "\n"
        << "verdict: " << wm::verdict_text(v) << "\n";
}

json to_json(const std::string& file, const Best& b, int tests) {
    return {{"file", file},
            {"score", b.r.mean},
            {"tokens", b.r.tokens},
            {"counted", b.r.scored},
            {"p_value", b.r.p_value * tests},
            {"false_positive_rate", wm::kAlpha},
            {"tokenizers", tests},
            {"verdict", wm::verdict_text(wm::verdict(b.r, tests))}};
}

}  // namespace

bool read_detect_stream(std::istream& in, size_t max_bytes, std::string& out, std::string& err) {
    out.clear();
    err.clear();
    if (in.bad() || (in.fail() && !in.eof())) {
        err = "read error";
        return false;
    }
    std::array<char, 65536> buf{};
    while (in) {
        const size_t rem = max_bytes - out.size();
        const size_t want = rem >= buf.size() ? buf.size() : rem + 1;
        in.read(buf.data(), static_cast<std::streamsize>(want));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            if (static_cast<size_t>(got) > rem) {
                out.clear();
                err = "exceeds size limit (" + std::to_string(max_bytes) + " bytes)";
                return false;
            }
            out.append(buf.data(), static_cast<size_t>(got));
        }
        if (in.bad()) {
            out.clear();
            err = "read error";
            return false;
        }
        if (got <= 0) break;
    }
    return true;
}

int run_detect(const Env& env, const std::vector<std::string>& args, Io& io) {
    Options o;
    std::string err;
    if (!parse(args, o, err))
        return *io.err << "tona detect: " << err
                       << "\nusage: tona detect [--model FILE.gguf] [--first N] [--json] <file|->...\n",
               kExitUsage;
    std::string warn;
    const std::vector<Vocab> vocabs = load_vocabs(o.models.empty() ? installed_models(env.models_dir) : o.models, warn);
    if (vocabs.empty())
        return *io.err << warn << "tona detect: no tokenizer found; the detector needs a model of Tona ("
                       << env.models_dir << "), or name one with --model FILE.gguf\n",
               kExitFailed;
    const int tests = (int)vocabs.size();
    int code = kExitOk;
    for (const std::string& file : o.files) {
        std::string text;
        if (!read_text(file, text, err)) {
            *io.err << "tona detect: " << err << "\n", code = kExitFailed;
            continue;
        }
        const Best b = score_text(vocabs, text, o.first);
        if (o.as_json)
            *io.out << to_json(file, b, tests).dump() << "\n";
        else
            print_plain(*io.out, file, b, tests, o.files.size() > 1);
    }
    return code;
}

}  // namespace tona::client
