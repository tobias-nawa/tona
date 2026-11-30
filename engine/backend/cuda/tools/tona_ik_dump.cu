// Runs the Inkling forward on the CUDA backend (IkForward) for a fixed token sequence, teacher-forced, and writes the
// logits and the named intermediate tensors in the formats of tona-logits-dump, so that tools/logits_compare.py and
// tools/trace_compare.py compare it with the CPU oracle or llama.cpp. Usage:
// tona-ik-dump MODEL.gguf IDS.txt OUT.bin [--last K] [--ctx N] [--trace OUT.bin --trace-pos P[,P...]]
// [--check-schedule]
//   --check-schedule: also runs one oracle step and compares the visits it ran with Inkling2Hparams::schedule().
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/cuda/ik_forward.h"
#include "cpu/ref_inkling2_loop.h"
#include "model/model_registry.h"

namespace {

struct Options {
    std::string model, ids, out, trace;
    int last = 64;
    int64_t ctx = 0;
    std::set<size_t> trace_pos;
    bool check_schedule = false, oracle = false;
};

Options parse(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("usage: tona-ik-dump MODEL.gguf IDS.txt OUT.bin [options]");
    Options o{argv[1], argv[2], argv[3], {}};
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--check-schedule") {
            o.check_schedule = true;
        } else if (a == "--oracle") {
            o.oracle = true;
        } else if (i + 1 < argc && a == "--last") {
            o.last = std::atoi(argv[++i]);
        } else if (i + 1 < argc && a == "--ctx") {
            o.ctx = std::atoll(argv[++i]);
        } else if (i + 1 < argc && a == "--trace") {
            o.trace = argv[++i];
        } else if (i + 1 < argc && a == "--trace-pos") {
            for (char* t = std::strtok(argv[++i], ","); t; t = std::strtok(nullptr, ","))
                o.trace_pos.insert((size_t)std::atoll(t));
        } else {
            throw std::invalid_argument("unknown option: " + a);
        }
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

int run(const Options& o) {
    const auto base = tona::load_model(o.model);
    const auto& model = tona::model_as<tona::Inkling2LoopModel>(*base);
    const std::vector<int32_t> ids = read_ids(o.ids);
    if (o.check_schedule && check_schedule(model, ids.empty() ? 1 : ids[0])) return 1;
    std::unique_ptr<tona::cuda::IkForward> fw;
    std::unique_ptr<tona::ref::Inkling2Oracle> oracle;
    if (o.oracle)
        oracle = std::make_unique<tona::ref::Inkling2Oracle>(model);
    else
        fw = std::make_unique<tona::cuda::IkForward>(model, o.ctx > 0 ? o.ctx : (int64_t)ids.size() + 16);
    const size_t vocab = model.hp().vocab, first = ids.size() > (size_t)o.last ? ids.size() - (size_t)o.last : 0;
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
