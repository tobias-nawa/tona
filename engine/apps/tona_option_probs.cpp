// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Offline judgments by option probabilities (#1642, #1643): for every line of a TSV, the model's probability for each
// of a list of option tokens after one forward pass over a prompt template. The shared start of the template is run
// once per file and restored from the backend's save point. Usage:
//   tona-option-probs MODEL.gguf --template FILE --options FILE --in FILE [--out FILE] [--backend NAME|auto] [--ctx N]
//                     [--bos] [--chat [--chat-suffix TEXT]]
// --chat: the template file is the content of one user message; the prompt is built with the chat format of the
//   loaded model (thinking off), ends at the start of the assistant turn, and --chat-suffix TEXT follows it.
// --template: the prompt, with {{text}} and optionally {{context}} where each line's fields go. Everything before the
//   first placeholder is the shared prefix (end it with a line break so that both token lists join the same way).
//   Chat markers of the model go into the file as text; special tokens inside a line's fields stay plain text.
// --options: one option per line, "label<TAB>token text". The text must encode to one token.
// --in: "id<TAB>text[<TAB>context]" per line; \n, \t and \\ in a field are escapes; lines that start with # are
// skipped.
// --out (default stdout): "id, mass, top, p per option in the file's order, tokens, seconds" per line, with a # header.
//   mass is the probability the model gave to the options together, top the token it preferred (an answer outside the
//   options shows there).
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/builtin.h"
#include "base/tona_args.h"
#include "core/option_probs.h"
#include "core/registry.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"

namespace {

using tona::Tokenizer;

struct Options {
    std::string model, tmpl, options, in, out, backend = "auto";
    int64_t ctx = 4096;
    bool bos = false;
    bool chat = false;
    std::string chat_suffix;
};

Options parse(int argc, char** argv) {
    if (argc < 2)
        throw std::invalid_argument("usage: tona-option-probs MODEL.gguf --template F --options F --in F [...]");
    Options o;
    o.model = argv[1];
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        const bool has_value = i + 1 < argc;
        if (a == "--bos")
            o.bos = true;
        else if (a == "--chat")
            o.chat = true;
        else if (a == "--chat-suffix" && has_value)
            o.chat_suffix = argv[++i];
        else if (a == "--template" && has_value)
            o.tmpl = argv[++i];
        else if (a == "--options" && has_value)
            o.options = argv[++i];
        else if (a == "--in" && has_value)
            o.in = argv[++i];
        else if (a == "--out" && has_value)
            o.out = argv[++i];
        else if (a == "--backend" && has_value)
            o.backend = argv[++i];
        else if (a == "--ctx" && has_value)
            o.ctx = tona::tools::parse_int64(argv[++i]);
        else
            throw std::invalid_argument("unknown argument " + a);
    }
    if (o.tmpl.empty() || o.options.empty() || o.in.empty())
        throw std::invalid_argument("--template, --options and --in are needed");
    return o;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(path + ": cannot read");
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> out;
    size_t at = 0;
    for (;;) {
        const size_t t = line.find('\t', at);
        out.push_back(line.substr(at, t == std::string::npos ? std::string::npos : t - at));
        if (t == std::string::npos) return out;
        at = t + 1;
    }
}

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

struct Template {
    std::string prefix;  // before the first placeholder
    std::string rest;    // after it, with the placeholders still in
};

Template split_template(const std::string& t) {
    const size_t a = t.find("{{text}}"), b = t.find("{{context}}");
    const size_t first = std::min(a, b);
    if (first == std::string::npos) throw std::invalid_argument("the template has no {{text}}");
    return {t.substr(0, first), t.substr(first)};
}

// The rest of the template for one line, as the tokens it encodes to: the fields are foreign text, so a special token
// written in a sentence stays text.
std::vector<int32_t> encode_rest(const Tokenizer& tok, const std::string& rest, const std::string& text,
                                 const std::string& context) {
    std::string whole;
    std::vector<Tokenizer::ByteRange> content;
    for (size_t i = 0; i < rest.size();) {
        const bool is_text = rest.compare(i, 8, "{{text}}") == 0;
        const bool is_ctx = rest.compare(i, 11, "{{context}}") == 0;
        if (is_text || is_ctx) {
            const std::string& v = is_text ? text : context;
            content.emplace_back(whole.size(), whole.size() + v.size());
            whole += v;
            i += is_text ? 8 : 11;
        } else {
            whole.push_back(rest[i++]);
        }
    }
    if (tok.can_encode_marked()) return tok.encode_marked(whole, content);
    std::vector<int32_t> out;
    size_t at = 0;
    for (const auto& [from, to] : content) {
        for (const int32_t id : tok.encode(whole.substr(at, from - at), Tokenizer::Special::all)) out.push_back(id);
        for (const int32_t id : tok.encode(whole.substr(from, to - from), Tokenizer::Special::none)) out.push_back(id);
        at = to;
    }
    for (const int32_t id : tok.encode(whole.substr(at), Tokenizer::Special::all)) out.push_back(id);
    return out;
}

struct OptionList {
    std::vector<std::string> labels;
    std::vector<int32_t> tokens;
};

OptionList read_options(const Tokenizer& tok, const std::string& path) {
    OptionList o;
    std::istringstream in(read_file(path));
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        const auto f = split_tabs(line);
        if (f.size() != 2) throw std::runtime_error(path + ": expected label<TAB>token text");
        const std::vector<int32_t> ids = tok.encode(unescape(f[1]), Tokenizer::Special::all);
        if (ids.size() != 1)
            throw std::runtime_error(path + ": option '" + f[0] + "' is " + std::to_string(ids.size()) +
                                     " tokens, not one");
        o.labels.push_back(f[0]);
        o.tokens.push_back(ids[0]);
    }
    if (o.tokens.empty()) throw std::runtime_error(path + ": no options");
    return o;
}

int run(int argc, char** argv) {
    const Options o = parse(argc, argv);
    tona::backend::register_builtin();
    const auto model = tona::load_model(o.model);
    const Tokenizer tok(model->gguf());
    const OptionList opts = read_options(tok, o.options);
    std::string tmpl_text = read_file(o.tmpl);
    if (o.chat) {
        // The placeholders stay literal in the rendered conversation, so the shared-prefix split works as before
        const tona::server::Message user{"user", tmpl_text, "", {}, ""};
        tmpl_text = tona::server::render_chat(tona::server::chat_format(model->chat_family()), {user},
                                              tona::server::json::array(), false) +
                    o.chat_suffix;
    }
    const Template tpl = split_template(tmpl_text);
    tona::backend::CreateOptions co;
    co.max_ctx = o.ctx;
    const auto be = tona::backend::registry::create(o.backend, *model, co);
    tona::backend::OptionScorer scorer(*be, model->dims().vocab, opts.tokens);
    std::vector<int32_t> prefix;
    if (o.bos && tok.bos() >= 0) prefix.push_back(tok.bos());
    for (const int32_t id : tok.encode(tpl.prefix, Tokenizer::Special::all)) prefix.push_back(id);
    scorer.set_prefix(prefix);
    std::fprintf(stderr, "backend %s, prefix %zu tokens, prefix reused: %s\n", be->info().name.c_str(), prefix.size(),
                 scorer.reuses_prefix() ? "yes" : "no (this backend has no save point)");

    std::ofstream file;
    if (!o.out.empty()) file.open(o.out);
    std::ostream& out = o.out.empty() ? std::cout : file;
    out << "# id\tmass\ttop";
    for (const auto& l : opts.labels) out << "\tp_" << l;
    out << "\ttokens\tseconds\n";
    std::istringstream in(read_file(o.in));
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        const auto f = split_tabs(line);
        if (f.size() < 2) throw std::runtime_error(o.in + ": expected id<TAB>text[<TAB>context]");
        const std::vector<int32_t> rest =
            encode_rest(tok, tpl.rest, unescape(f[1]), f.size() > 2 ? unescape(f[2]) : "");
        const auto t0 = std::chrono::steady_clock::now();
        const tona::backend::OptionScore s = scorer.score(rest);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::string top = tok.decode(s.top, false);
        for (char& c : top)
            if (c == '\t' || c == '\n') c = ' ';
        out << f[0] << '\t' << s.mass << '\t' << top;
        for (const double p : s.p) out << '\t' << p;
        out << '\t' << rest.size() << '\t' << sec << '\n';
    }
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
