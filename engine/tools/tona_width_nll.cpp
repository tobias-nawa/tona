// Quality of a lossy pass or kernel variant through the Backend interface (docs/backends/README.md#checks, item 2):
// texts teacher-forced through two backends. Default: A runs passes of 1 token and B runs passes of W tokens after
// setting --env NAME=VALUE, both live at once. --same-width runs A at width W as well (for comparing two kernels under
// TONA_DETERMINISTIC=1 where pass widths are bit-identical). --seq FILE runs A first, streams its logits to FILE,
// destroys A, and then runs B against FILE so a 32 GB Mac keeps only one backend in Metal working set at a time.
// Per predicted token one line in the format of TONA_MULTI_DUMP, so scripts/nll-compare.py applies the fixed rule
// unchanged:
//   text position nll_A nll_B KL(A||B) top1_equal
// Usage: tona-width-nll MODEL.gguf --env NAME=VALUE [-n TOKENS] [-w WIDTH] [-p PREFILL] [--ctx N]
//                       [--same-width] [--seq FILE] TEXT...
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/builtin.h"
#include "backend/registry.h"
#include "model/model_registry.h"
#include "model/tokenizer.h"

namespace {

struct Options {
    std::string model, env, seq;
    std::vector<std::string> texts;
    int tokens = 10000, width = 4, prefill = 8;
    int64_t ctx = 10240;
    bool same_width = false;
};

const char* next_arg(int& i, int argc, char** argv, const char* flag) {
    if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + flag);
    return argv[++i];
}

Options parse(int argc, char** argv) {
    if (argc < 2)
        throw std::invalid_argument("usage: tona-width-nll MODEL.gguf --env NAME=VALUE [-n N] [-w W] TEXT...");
    Options o;
    o.model = argv[1];
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--env")
            o.env = next_arg(i, argc, argv, "--env");
        else if (a == "--seq")
            o.seq = next_arg(i, argc, argv, "--seq");
        else if (a == "--same-width")
            o.same_width = true;
        else if (a == "-n")
            o.tokens = std::stoi(next_arg(i, argc, argv, "-n"));
        else if (a == "-w")
            o.width = std::stoi(next_arg(i, argc, argv, "-w"));
        else if (a == "-p")
            o.prefill = std::stoi(next_arg(i, argc, argv, "-p"));
        else if (a == "--ctx")
            o.ctx = std::stoll(next_arg(i, argc, argv, "--ctx"));
        else
            o.texts.push_back(a);
    }
    return o;
}

void check(const Options& o) {
    const int min_w = o.same_width ? 1 : 2;
    if (o.env.find('=') == std::string::npos || o.texts.empty() || o.width < min_w)
        throw std::invalid_argument("need --env NAME=VALUE, valid -w and at least one text file");
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// log-softmax in double
std::vector<double> log_probs(const float* lg, size_t n) {
    double mx = lg[0];
    for (size_t i = 1; i < n; i++) mx = std::max(mx, (double)lg[i]);
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += std::exp((double)lg[i] - mx);
    const double lse = mx + std::log(sum);
    std::vector<double> out(n);
    for (size_t i = 0; i < n; i++) out[i] = (double)lg[i] - lse;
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
    std::printf("%d %lld %.6f %.6f %.6e %d\n", text, (long long)pos, -la[target], -lb[target], kl, ta == tb ? 1 : 0);
}

void apply_env(const std::string& kv) {
    const size_t eq = kv.find('=');
    setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);  // read when B's passes are built
}

std::vector<std::vector<int32_t>> encode_texts(const tona::Tokenizer& tok, const Options& o) {
    std::vector<std::vector<int32_t>> out;
    for (size_t k = 0; k < o.texts.size(); k++) {
        std::vector<int32_t> t = tok.encode(read_file(o.texts[k]), tona::Tokenizer::Special::none);
        if ((int64_t)t.size() > o.tokens + o.prefill + 1) t.resize(o.tokens + o.prefill + 1);
        if ((int64_t)t.size() + 1 > o.ctx) throw std::runtime_error("--ctx is smaller than the text");
        std::fprintf(stderr, "text %zu: %s, %zu tokens\n", k, o.texts[k].c_str(), t.size());
        out.push_back(std::move(t));
    }
    return out;
}

// One text in lockstep: the same prefill in both, then W tokens per step
void run_text(tona::backend::Backend& a, tona::backend::Backend& b, const std::vector<int32_t>& t, int text,
              const Options& o, size_t vocab) {
    a.reset(), b.reset();
    a.prefill(t.data(), o.prefill), b.prefill(t.data(), o.prefill);
    std::vector<float> rows((size_t)o.width * vocab);
    for (size_t i = o.prefill; i + o.width < t.size(); i += o.width) {
        if (o.same_width) {
            const float* lg = a.forward(&t[i], o.width);
            std::copy(lg, lg + (size_t)o.width * vocab, rows.begin());
            a.commit(o.width);
        } else {
            for (int j = 0; j < o.width; j++) {
                const float* lg = a.forward(&t[i + j], 1);
                std::copy(lg, lg + vocab, rows.begin() + (ptrdiff_t)(j * vocab));
                a.commit(1);
            }
        }
        const float* lb = b.forward(&t[i], o.width);
        for (int j = 0; j < o.width; j++)
            compare_row(text, (int64_t)i + j, rows.data() + j * vocab, lb + j * vocab, vocab, t[i + j + 1]);
        b.commit(o.width);
    }
}

void dump_text(tona::backend::Backend& a, const std::vector<int32_t>& t, const Options& o, size_t vocab, FILE* f) {
    a.reset();
    a.prefill(t.data(), o.prefill);
    for (size_t i = o.prefill; i + o.width < t.size(); i += o.width) {
        if (o.same_width) {
            const float* lg = a.forward(&t[i], o.width);
            if (std::fwrite(lg, sizeof(float), (size_t)o.width * vocab, f) != (size_t)o.width * vocab)
                throw std::runtime_error("short write to --seq file");
            a.commit(o.width);
        } else {
            for (int j = 0; j < o.width; j++) {
                const float* lg = a.forward(&t[i + j], 1);
                if (std::fwrite(lg, sizeof(float), vocab, f) != vocab)
                    throw std::runtime_error("short write to --seq file");
                a.commit(1);
            }
        }
    }
}

void compare_text(tona::backend::Backend& b, const std::vector<int32_t>& t, int text, const Options& o, size_t vocab,
                  FILE* f) {
    b.reset();
    b.prefill(t.data(), o.prefill);
    std::vector<float> rows((size_t)o.width * vocab);
    for (size_t i = o.prefill; i + o.width < t.size(); i += o.width) {
        if (std::fread(rows.data(), sizeof(float), (size_t)o.width * vocab, f) != (size_t)o.width * vocab)
            throw std::runtime_error("short read from --seq file");
        const float* lb = b.forward(&t[i], o.width);
        for (int j = 0; j < o.width; j++)
            compare_row(text, (int64_t)i + j, rows.data() + j * vocab, lb + j * vocab, vocab, t[i + j + 1]);
        b.commit(o.width);
    }
}

struct SeqFile {
    std::string path;
    FILE* f = nullptr;
    ~SeqFile() {
        if (f) std::fclose(f);
        if (!path.empty()) std::remove(path.c_str());
    }
};

void run_sequential(const tona::ModelBase& model, const std::vector<std::vector<int32_t>>& texts, const Options& o) {
    tona::backend::CreateOptions co;
    co.max_ctx = o.ctx;
    const size_t vocab = model.moe_shape().vocab;
    SeqFile tmp{o.seq, std::fopen(o.seq.c_str(), "wb")};
    if (!tmp.f) throw std::runtime_error("cannot open --seq file " + o.seq);
    {
        auto a = tona::backend::registry::create("auto", model, co);
        std::fprintf(stderr, "A %s (seq, width %d)\n", a->info().name.c_str(), o.same_width ? o.width : 1);
        for (const auto& t : texts) dump_text(*a, t, o, vocab, tmp.f);
    }
    std::fclose(tmp.f);
    tmp.f = std::fopen(o.seq.c_str(), "rb");
    if (!tmp.f) throw std::runtime_error("cannot reopen --seq file " + o.seq);
    apply_env(o.env);
    auto b = tona::backend::registry::create("auto", model, co);
    std::fprintf(stderr, "B %s with %s (seq, width %d)\n", b->info().name.c_str(), o.env.c_str(), o.width);
    for (size_t k = 0; k < texts.size(); k++) compare_text(*b, texts[k], (int)k, o, vocab, tmp.f);
}

int run(int argc, char** argv) {
    const Options o = parse(argc, argv);
    check(o);
    tona::backend::register_builtin();
    const auto model_ptr = tona::load_model(o.model);
    const tona::ModelBase& model = *model_ptr;
    const tona::Tokenizer tok(model.gguf());
    const auto texts = encode_texts(tok, o);
    if (!o.seq.empty()) {
        run_sequential(model, texts, o);
        return 0;
    }
    tona::backend::CreateOptions co;
    co.max_ctx = o.ctx;
    auto a = tona::backend::registry::create("auto", model, co);
    apply_env(o.env);
    auto b = tona::backend::registry::create("auto", model, co);
    const size_t vocab = model.moe_shape().vocab;
    std::fprintf(stderr, "A %s, B %s with %s, passes of %d\n", a->info().name.c_str(), b->info().name.c_str(),
                 o.env.c_str(), o.width);
    for (size_t k = 0; k < texts.size(); k++) run_text(*a, *b, texts[k], (int)k, o, vocab);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tona-width-nll: %s\n", e.what());
        return 1;
    }
}
