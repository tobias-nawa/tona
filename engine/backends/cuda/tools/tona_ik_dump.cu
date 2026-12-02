// Runs the Inkling forward on the CUDA backend (IkForward) for a fixed token sequence, teacher-forced, and writes the
// logits and the named intermediate tensors in the formats of tona-logits-dump, so that tools/logits_compare.py and
// tools/trace_compare.py compare it with the CPU oracle or llama.cpp. Usage:
// tona-ik-dump MODEL.gguf IDS.txt OUT.bin [--last K] [--ctx N] [--trace OUT.bin --trace-pos P[,P...]]
// [--check-schedule] [--time N]
//   --time N: no dump; times the prompt (one token per step, or wide chunks of W tokens with --prefill W) and N greedy
//   decode steps.
//   --chunk-probe: no dump; times chunks of 128 to 2,048 tokens at depths up to 24,000 (samples of the chunk cost
//   model).
//   --check-schedule: also runs one oracle step and compares the visits it ran with Inkling2Hparams::schedule().
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/ik/ik_forward.h"
#include "models/inkling/ref/ref_inkling2_loop.h"
#include "models/model_registry.h"

namespace {

struct Options {
    std::string model, ids, out, trace;
    int last = 64;
    int64_t ctx = 0;
    std::set<size_t> trace_pos;
    int time_n = 0, width = 0, prefill = 0;
    int nll_tail = 0, offset = 0;
    bool nll_ab = false, wide_hash = false, chunk_probe = false;
    bool check_schedule = false, oracle = false;
};

bool parse_flag(Options& o, const std::string& a) {
    if (a == "--check-schedule") return o.check_schedule = true;
    if (a == "--oracle") return o.oracle = true;
    if (a == "--nll-ab") return o.nll_ab = true;
    if (a == "--wide-hash") return o.wide_hash = true;
    if (a == "--chunk-probe") return o.chunk_probe = true;
    return false;
}

bool parse_option(Options& o, const std::string& a, char* value) {
    if (parse_flag(o, a)) return true;
    if (!value) return false;
    if (a == "--time")
        o.time_n = std::atoi(value);
    else if (a == "--prefill")
        o.prefill = std::atoi(value);
    else if (a == "--nll-tail")
        o.nll_tail = std::atoi(value);
    else if (a == "--offset")
        o.offset = std::atoi(value);
    else if (a == "--width")
        o.width = std::atoi(value);
    else if (a == "--last")
        o.last = std::atoi(value);
    else if (a == "--ctx")
        o.ctx = std::atoll(value);
    else if (a == "--trace")
        o.trace = value;
    else if (a == "--trace-pos")
        for (char* t = std::strtok(value, ","); t; t = std::strtok(nullptr, ","))
            o.trace_pos.insert((size_t)std::atoll(t));
    else
        return false;
    return true;
}

Options parse(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("usage: tona-ik-dump MODEL.gguf IDS.txt OUT.bin [options]");
    Options o{argv[1], argv[2], argv[3], {}};
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i];
        const bool flag =
            a == "--check-schedule" || a == "--oracle" || a == "--nll-ab" || a == "--wide-hash" || a == "--chunk-probe";
        if (!parse_option(o, a, flag || i + 1 >= argc ? nullptr : argv[i + 1]))
            throw std::invalid_argument("unknown option: " + a);
        if (!flag) i++;
    }
    return o;
}

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(path + ": cannot read");
    std::vector<int32_t> ids;
    for (long v; f >> v;) ids.push_back((int32_t)v);
    return ids;
}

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

// The oracle's own visits against the shared schedule, on the real hyperparameters
int check_schedule(const tona::Inkling2LoopModel& model, int32_t token) {
    tona::ref::Inkling2Oracle oracle(model);
    tona::ref::Trace tr;
    oracle.step(token, &tr);
    const auto list = model.hp().schedule();
    int bad = tr.visits.size() != list.size();
    for (size_t v = 0; v < list.size() && v < tr.visits.size(); ++v) {
        const auto& o = tr.visits[v];
        const auto& s = list[v];
        bad += !(o.layer == s.layer && o.slot == s.slot && o.pass == s.pass && o.messages == s.messages &&
                 o.starts_pass == s.starts_pass && o.pushed_block == s.pushes_block);
    }
    std::fprintf(stderr, "schedule against the oracle's %zu visits: %d mismatches\n", tr.visits.size(), bad);
    return bad;
}

// Rates of the sequential prompt pass and of N greedy decode steps; every step ends with the logits on the host
int time_run(tona::cuda::IkForward& fw, const std::vector<int32_t>& ids, int n_decode, int chunk) {
    using Clock = std::chrono::steady_clock;
    const auto sec = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    std::vector<float> lg;
    fw.warm();  // uploads the weights and sizes the buffers
    const auto t0 = Clock::now();
    size_t done = 0;
    for (; chunk > 0 && done + (size_t)chunk < ids.size(); done += (size_t)chunk)  // --prefill W: wide chunks
        fw.forward(ids.data() + done, chunk, 0, nullptr);
    for (; done < ids.size(); done++) lg = fw.step(ids[done]);
    const auto t1 = Clock::now();
    fw.prof_clear();  // the profile (TONA_IK_PROF) covers the decode steps only
    for (int i = 0; i < n_decode; i++) {
        const auto top = std::max_element(lg.begin(), lg.end());
        lg = fw.step((int32_t)(top - lg.begin()));
    }
    const auto t2 = Clock::now();
    std::printf("prompt %zu tokens: %.2f tok/s; decode %d tokens: %.2f tok/s\n", ids.size(),
                (double)ids.size() / sec(t0, t1), n_decode, n_decode / sec(t1, t2));
    return 0;
}

// -log p of the next token at every position, from logits rows of `vocab` floats of which the first `real` count
void add_nll(std::vector<double>& nll, std::vector<int>& top, const float* lg, size_t real, int32_t next) {
    double mx = -1e300, sum = 0;
    size_t arg = 0;
    for (size_t k = 0; k < real; k++)
        if (lg[k] > mx) mx = lg[k], arg = k;
    for (size_t k = 0; k < real; k++) sum += std::exp((double)lg[k] - mx);
    nll.push_back(std::log(sum) + mx - (double)lg[(size_t)next]);
    top.push_back((int)arg);
}

// Teacher-forced -log p of a text through the narrow path (passes of 8) and the wide path (chunks of 128, or `--width
// W`): the mean difference with its 95 % interval (the rule of docs/backends/README.md#checks) and the top-1 agreement
// `tail` > 0: the wide arm takes the logits of the last `tail` tokens of each chunk only (a chunk of 2,048 tokens does
// not fit its logits in VRAM) and the narrow arm is compared at those positions
int nll_ab(tona::cuda::IkForward& fw, const std::vector<int32_t>& ids, size_t vocab, size_t real, size_t wide,
           size_t tail) {
    fw.warm();
    std::vector<double> nll[2];
    std::vector<int> top[2];
    std::vector<size_t> at;  // positions of the wide arm's rows
    for (int arm = 0; arm < 2; arm++) {
        fw.reset();
        const size_t w = arm ? wide : 8;
        std::vector<float> lg(std::min(w, tail ? tail : w) * vocab);
        for (size_t i = 0; i < ids.size(); i += w) {
            const size_t c = std::min(w, ids.size() - i), nl = arm && tail ? std::min(c, tail) : c;
            fw.forward(ids.data() + i, (int)c, (int)nl, lg.data());
            for (size_t t = c - nl; t < c && i + t + 1 < ids.size(); t++) {
                add_nll(nll[arm], top[arm], lg.data() + (t - (c - nl)) * vocab, real, ids[i + t + 1]);
                if (arm) at.push_back(i + t);
            }
        }
    }
    if (tail) {  // the narrow rows at the positions of the wide ones
        std::vector<double> n0;
        std::vector<int> t0;
        for (const size_t p : at) n0.push_back(nll[0][p]), t0.push_back(top[0][p]);
        nll[0] = n0, top[0] = t0;
    }
    if (const char* dump =
            std::getenv("TONA_NLL_DUMP")) {  // per-token -log p of both arms, for paired comparisons of builds
        std::ofstream out(dump, std::ios::binary);
        for (int arm = 0; arm < 2; arm++)
            out.write(reinterpret_cast<const char*>(nll[arm].data()),
                      (std::streamsize)(nll[arm].size() * sizeof(double)));
    }
    const size_t n = nll[0].size();
    double sum = 0, sq = 0, abs_sum = 0;
    size_t same = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = nll[1][i] - nll[0][i];
        sum += d, sq += d * d, abs_sum += std::fabs(d), same += top[0][i] == top[1][i];
    }
    const double mean = sum / (double)n, sd = std::sqrt((sq - sum * mean) / (double)(n - 1));
    const double half = 1.96 * sd / std::sqrt((double)n);
    std::printf(
        "tokens %zu: mean nll narrow %.4f wide %.4f; mean d(-log p) wide - narrow %+.5f, 95%% interval [%+.5f, %+.5f], "
        "mean |d| %.4f, top-1 equal %.2f %%\n",
        n, std::accumulate(nll[0].begin(), nll[0].end(), 0.0) / (double)n,
        std::accumulate(nll[1].begin(), nll[1].end(), 0.0) / (double)n, mean, mean - half, mean + half,
        abs_sum / (double)n, 100.0 * (double)same / (double)n);
    return 0;
}

// FNV-1a over the bytes of the logits the wide path returns for the last `tail` tokens of every chunk of `wide` tokens:
// two builds that print the same hash computed the same bits
int wide_hash(tona::cuda::IkForward& fw, const std::vector<int32_t>& ids, size_t vocab, size_t wide, size_t tail) {
    fw.warm();
    fw.reset();
    std::vector<float> lg(std::min(wide, tail ? tail : wide) * vocab);
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < ids.size(); i += wide) {
        const size_t c = std::min(wide, ids.size() - i), nl = tail ? std::min(c, tail) : c;
        fw.forward(ids.data() + i, (int)c, (int)nl, lg.data());
        const auto* b = reinterpret_cast<const unsigned char*>(lg.data());
        for (size_t k = 0; k < nl * vocab * sizeof(float); k++) h = (h ^ b[k]) * 1099511628211ULL;
    }
    std::printf("wide logits: %zu tokens, fnv64 %016llx\n", ids.size(), (unsigned long long)h);
    return 0;
}

// The prompt in chunks of w tokens without logits (what the server's prefill asks for), three rounds
int prefill_run(tona::cuda::IkForward& fw, const std::vector<int32_t>& ids, int w) {
    fw.warm();
    for (int round = 0; round < 3; round++) {
        fw.reset();
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ids.size(); i += (size_t)w)
            fw.forward(ids.data() + i, (int)std::min<size_t>((size_t)w, ids.size() - i), 0, nullptr);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("prefill chunk %d, round %d: %zu tokens, %.1f tok/s\n", w, round, ids.size(),
                    (double)ids.size() / sec);
    }
    return 0;
}

// Time of chunks of 128 to 2,048 tokens at growing depths, one line per chunk: the samples of the chunk cost model
// t(T, d) = F + (p0 + a d) T (the depth d is the number of positions before the chunk)
int chunk_probe(tona::cuda::IkForward& fw, const tona::Inkling2Hparams& h, const std::vector<int32_t>& ids) {
    size_t globals = 0;  // K and V of the global visits, F16 (ik_kv_row_bytes)
    for (const tona::Inkling2Visit& v : h.schedule()) globals += !h.is_local(v.layer);
    std::printf("kv_bytes_per_position %zu (%zu global visits, %u KV heads, head dim %u)\n",
                globals * 2 * h.n_head_kv * h.head_dim * 2, globals, (unsigned)h.n_head_kv, (unsigned)h.head_dim);
    fw.warm();
    const std::vector<int> widths = {128, 256, 512, 1024, 2048};
    const std::vector<size_t> targets = {0, 1024, 4096, 8192, 16384, 24000};
    for (int round = 0; round < 2; round++) {
        fw.reset();
        size_t done = 0;
        for (const size_t target : targets) {
            while (done + 2048 <= target) {  // untimed: fill up to the target depth
                fw.forward(ids.data() + done, 2048, 0, nullptr);
                done += 2048;
            }
            if (done < target) {
                fw.forward(ids.data() + done, (int)(target - done), 0, nullptr);
                done = target;
            }
            for (const int w : widths) {
                if (done + (size_t)w > ids.size()) break;
                const auto t0 = std::chrono::steady_clock::now();
                fw.forward(ids.data() + done, w, 0, nullptr);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("probe round %d tokens %d depth %zu ms %.3f\n", round, w, done, ms);
                done += (size_t)w;
            }
        }
    }
    return 0;
}

// The prompt in passes of w tokens against one token per step: the largest and the mean deviation of the logits
int width_run(tona::cuda::IkForward& fw, const std::vector<int32_t>& ids, int w) {
    fw.warm();
    std::vector<std::vector<float>> ref;
    for (const int32_t id : ids) ref.push_back(fw.step(id));
    fw.reset();
    double worst = 0, sum = 0;
    size_t n = 0, bad = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < ids.size(); i += (size_t)w) {
        const int c = (int)std::min<size_t>((size_t)w, ids.size() - i), nl = c;
        std::vector<float> lg((size_t)nl * ref[0].size());
        fw.forward(ids.data() + i, c, nl, lg.data());
        for (int t = 0; t < nl; t++, n++) {  // the logits of the last nl tokens of the pass
            const std::vector<float>& a = ref[i + (size_t)(c - nl + t)];
            const float* b = lg.data() + (size_t)t * a.size();
            double d = 0;
            for (size_t k = 0; k < a.size(); k++)
                if (std::isfinite(a[k])) d = std::max(d, (double)std::fabs(a[k] - b[k]));
            worst = std::max(worst, d), sum += d, bad += std::memcmp(a.data(), b, a.size() * 4) != 0;
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf(
        "width %d: %.1f tok/s with the logits of every token; %zu tokens, %zu not bit-identical, max |d| %.3g, mean "
        "max |d| %.3g\n",
        w, (double)n / sec, n, bad, worst, sum / (double)n);
    return 0;
}

// Teacher-forced pass over ids; the logits of the last o.last positions and the traces at o.trace_pos go to the files
void dump(const Options& o, const std::vector<int32_t>& ids, size_t vocab, tona::cuda::IkForward* fw,
          tona::ref::Inkling2Oracle* oracle) {
    const size_t first = ids.size() > (size_t)o.last ? ids.size() - (size_t)o.last : 0;
    std::ofstream out(o.out, std::ios::binary), trace_out;
    if (!out) throw std::runtime_error(o.out + ": cannot write");
    if (!o.trace.empty()) trace_out.open(o.trace, std::ios::binary);
    const uint32_t head[2] = {(uint32_t)vocab, (uint32_t)(ids.size() - first)};
    out.write(reinterpret_cast<const char*>(head), sizeof head);
    for (size_t i = 0; i < ids.size(); i++) {
        tona::ref::Trace tr;
        tr.want_named = o.trace_pos.contains(i);
        const std::vector<float> lg = oracle ? oracle->step(ids[i], &tr) : fw->step(ids[i], &tr);
        if (tr.want_named) write_trace(trace_out, i, tr);
        if (i >= first) {
            const int32_t idx = (int32_t)i;
            out.write(reinterpret_cast<const char*>(&idx), sizeof idx);
            out.write(reinterpret_cast<const char*>(lg.data()), (std::streamsize)(vocab * sizeof(float)));
        }
        if ((i + 1) % 16 == 0) std::fprintf(stderr, "%zu/%zu\n", i + 1, ids.size());
    }
}

// The modes that only need the forward: they return their exit code
int run_forward_mode(const Options& o, tona::cuda::IkForward& fw, const tona::Inkling2LoopModel& model,
                     const std::vector<int32_t>& ids) {
    if (o.nll_ab)
        return nll_ab(fw, ids, (size_t)model.hp().vocab, (size_t)model.hp().vocab_real,
                      o.width > 0 ? (size_t)o.width : 128, (size_t)o.nll_tail);
    if (o.wide_hash)
        return wide_hash(fw, ids, (size_t)model.hp().vocab, o.width > 0 ? (size_t)o.width : 128, (size_t)o.nll_tail);
    if (o.chunk_probe) return chunk_probe(fw, model.hp(), ids);
    if (o.prefill > 0 && o.time_n > 0) return time_run(fw, ids, o.time_n, o.prefill);
    if (o.prefill > 0) return prefill_run(fw, ids, o.prefill);
    if (o.width > 0) return width_run(fw, ids, o.width);
    if (o.time_n > 0) return time_run(fw, ids, o.time_n, 0);
    return -1;
}

int run(const Options& o) {
    const auto base = tona::load_model(o.model);
    const auto& model = tona::model_as<tona::Inkling2LoopModel>(*base);
    std::vector<int32_t> ids = read_ids(o.ids);
    ids.erase(ids.begin(), ids.begin() + std::min<size_t>((size_t)o.offset, ids.size()));  // --offset: shift the chunks
    if (o.check_schedule && check_schedule(model, ids.empty() ? 1 : ids[0])) return 1;
    std::unique_ptr<tona::cuda::IkForward> fw;
    std::unique_ptr<tona::ref::Inkling2Oracle> oracle;
    if (o.oracle)
        oracle = std::make_unique<tona::ref::Inkling2Oracle>(model);
    else
        fw = std::make_unique<tona::cuda::IkForward>(model, o.ctx > 0 ? o.ctx : (int64_t)ids.size() + o.time_n + 16);
    if (fw) fw->warm();
    if (fw) {
        const int rc = run_forward_mode(o, *fw, model, ids);
        if (rc >= 0) return rc;
    }
    dump(o, ids, model.hp().vocab, fw.get(), oracle.get());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tona-ik-dump: %s\n", e.what());
        return 1;
    }
}
