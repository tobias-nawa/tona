// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU-only property matrix over the VRAM planners that choose a context (#1630): every model of data/modeldb/offer.json
// that a planner without a GPU can run, for cards of 8 to 32 GB with memory held by other programs and host RAM of
// 16 to 64 GB. It asserts properties, not numbers:
//   offered   a model the setup offers for the hardware class gets at least the smallest context step of the setup
//             (installer/core/context_plan.cpp) or the plan refuses with a message
//   monotone  more free VRAM or more host RAM never gives a smaller context, and a plan that works keeps working
//   budget    the planned bytes stay inside the free VRAM minus the reserve, the offloaded experts inside the host RAM,
//             and the context inside the request
// Planners covered: tona::inkling::plan_vram (HIP, shared) and tona::cuda::plan_ik_vram (CUDA), both for
// inkling-2-mini-iq3_s. The other offered models have no planner that chooses a context from free memory (their
// context is the request; the planners of engine/backends/cuda/plan.h, q4_plan.h, kolibri1/plan.h and nh_plan.h only
// decide expert slots), and Metal has none (unified memory; arena_plan.h places expert pins, not a context). The
// offered models without a planner here are printed.
// Arguments: path of offer.json, path of installer/core/context_plan.cpp.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "backends/cuda/plan.h"
#include "core/memory/vram_reserve.h"
#include "models/inkling/inkling2_loop.h"
#if __has_include("models/inkling/kv_format.h")
#include "models/inkling/kv_format.h"
#endif
#include "models/inkling/vram_plan.h"

namespace {

constexpr int64_t kMiB = 1024ll * 1024ll;
constexpr int64_t kGiB = 1024ll * kMiB;

int g_fail = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

std::string slurp(const char* path) {
    std::ifstream in(path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Offered models by hardware class "pc-<vram>gb-vram-<ram>gb-ram": the model id -> {(vram GB, ram GB)}
using Offered = std::map<std::string, std::set<std::pair<int, int>>>;

Offered read_offers(const std::string& text) {
    Offered out;
    static const std::regex row(
        R"re("hw_class":\s*"pc-(\d+)gb-vram-(\d+)gb-ram",\s*"recommended":\s*"([^"]+)"(?:,\s*"alternative":\s*(?:"([^"]+)"|null))?)re");
    for (std::sregex_iterator it(text.begin(), text.end(), row), end; it != end; ++it) {
        const auto cls = std::make_pair(std::stoi((*it)[1]), std::stoi((*it)[2]));
        out[(*it)[3]].insert(cls);
        if ((*it)[4].matched) out[(*it)[4]].insert(cls);
    }
    return out;
}

// The smallest of `static const std::vector<int> steps = {65536, ...}` in context_plan.cpp: the smallest context the
// setup lets the user pick
int smallest_context_step(const std::string& text) {
    static const std::regex steps(R"(steps\s*=\s*\{\s*(\d+))");
    std::smatch m;
    return std::regex_search(text, m, steps) ? std::stoi(m[1]) : 0;
}

// What a planner says for one input: a plan, or the reason it refuses
struct Outcome {
    bool ok = false;
    std::string why;
    int64_t ctx = 0;
    int64_t vram_used = 0;  // weights, buffers, drafter, resident experts and the KV cache of ctx
    int64_t host_experts = 0;
    int64_t usable = 0;  // free VRAM minus the reserve
};

struct Input {
    int vram_gb, held_mb, ram_gb;
    int64_t wanted;
    bool drafter;
    std::string text() const {
        return std::to_string(vram_gb) + " GB card, " + std::to_string(held_mb) + " MB held, " +
               std::to_string(ram_gb) + " GB RAM, wanted " + std::to_string(wanted) +
               (drafter ? ", drafter" : ", no drafter");
    }
};

// Inkling-2-Mini IQ3_S (offer.json: inkling-2-mini-iq3_s, 11.43 GB file): ~1.5 GiB dense weights and ~9.5 GiB routed
// experts (128 per layer, 24 layers; the middle 12 loop 3 times), ~0.9 GiB of chunk buffers and local KV rings,
// ~0.6 GiB DSpark drafter and the global KV per position from the model code (kv_per_position below). These are the
// geometry of the planner tests (hip/tests/test_inkling_vram_plan.cpp, cuda/tests/test_inkling_cuda_plan.cpp); the
// native context is 1,048,576.
constexpr int64_t kDense = 3 * kGiB / 2;
constexpr int64_t kExperts = 19 * kGiB / 2;
constexpr int64_t kFixed = 900 * kMiB;
constexpr int64_t kDrafter = 640 * kMiB;
constexpr int64_t kNativeCtx = 1048576;
constexpr int kLayers = 24, kLoopStart = 6, kLoopEnd = 18, kExpertCount = 128;

// The attention geometry of the shipped GGUF header: 24 layers, global layers 5, 11, 17 and 23, the middle 12 layers
// loop 3 times, 8 KV heads of 128 values
tona::Inkling2Hparams inkling_hparams() {
    tona::Inkling2Hparams h;
    h.n_layer = kLayers;
    h.loop_start = kLoopStart, h.loop_end = kLoopEnd, h.loop_count = 3;
    h.n_head_kv = 8, h.head_dim = 128;
    h.local.assign(kLayers, true);
    for (const size_t g : {5, 11, 17, 23}) h.local[g] = false;
    return h;
}

// Bytes of global KV per context position, the number the backends pass to their planners. Without the shared
// kv_format.h the row is F16 K and V per global visit (Forward::bytes_per_position, hip/runtime/inkling/decode.hip,
// ik_kv_row_bytes in the CUDA backend); with it the matrix follows the format the backends use (int8 or F16).
int64_t kv_per_position() {
    const tona::Inkling2Hparams h = inkling_hparams();
    check(h.n_global_visits() == 8, "Inkling reads 8 global visits per token");
#if __has_include("models/inkling/kv_format.h")
    return tona::inkling::kv_bytes_per_position(h, tona::inkling::kv_format_for(h, tona::inkling::KvPlatform::Cuda));
#else
    return (int64_t)h.n_global_visits() * h.n_head_kv * h.head_dim * 4;
#endif
}
// A card reports its memory minus what the firmware and driver keep; other programs hold `held_mb` of the rest
constexpr int64_t kCardOverhead = 256 * kMiB;
// Host RAM left for the engine: the system and a desktop take 4 GiB, the engine keeps 1 GiB of headroom
// (make_init_plan in hip/runtime/inkling/backend.hip, ik_make_budget in cuda/models/inkling2/ik_backend.cu)
constexpr int64_t kSystemRam = 4 * kGiB;
constexpr int64_t kHeadroom = 1 * kGiB;

int64_t card_total(const Input& in) { return (int64_t)in.vram_gb * kGiB - kCardOverhead; }
int64_t card_free(const Input& in) { return card_total(in) - (int64_t)in.held_mb * kMiB; }
int64_t host_free(const Input& in) { return std::max<int64_t>(1, (int64_t)in.ram_gb * kGiB - kSystemRam - kHeadroom); }

Outcome run_hip(const Input& in) {
    tona::inkling::VramBudget b;
    b.free_vram = card_free(in);
    const auto cfg = tona::backend::VramReserveConfig::from_env(tona::backend::Priority::Balanced, card_total(in));
    b.reserve = tona::backend::startup_vram_reserve_bytes(cfg, b.free_vram, 0);
    b.non_expert_weights = kDense;
    b.expert_weights = kExperts;
    b.fixed_buffers = kFixed;
    b.drafter_bytes = in.drafter ? kDrafter : 0;
    b.bytes_per_pos = kv_per_position();
    b.wanted_ctx = in.wanted;
    b.n_expert = kExpertCount;
    b.free_host_ram = host_free(in);
    b.n_layer = kLayers;
    b.loop_start = kLoopStart;
    b.loop_end = kLoopEnd;
    Outcome o;
    try {
        const auto p = tona::inkling::plan_vram(b);
        o.ok = true;
        o.ctx = p.max_ctx;
        o.vram_used = b.non_expert_weights + b.fixed_buffers + b.drafter_bytes + (int64_t)p.vram_expert_bytes +
                      p.max_ctx * b.bytes_per_pos;
        o.host_experts = (int64_t)p.host_expert_bytes;
        o.usable = b.free_vram - b.reserve;
        o.usable = b.free_vram - b.reserve;
        o.why = "reserve " + std::to_string(b.reserve / kMiB) + " MiB";
    } catch (const std::exception& e) {
        o.why = e.what();
    }
    return o;
}

Outcome run_cuda(const Input& in) {
    tona::cuda::IkVramBudget b{};
    b.free_vram = card_free(in);
    b.reserve =
        (int64_t)tona::cuda::cuda_startup_reserve_bytes((size_t)b.free_vram, (size_t)card_total(in), false, false);
    b.dense_weights = kDense;
    b.expert_weights = kExperts;
    b.state_and_work = kFixed;
    b.drafter_vram = in.drafter ? kDrafter : 0;
    b.kv_per_pos = kv_per_position();
    b.wanted_ctx = in.wanted;
    b.native_ctx = kNativeCtx;
    b.n_expert = kExpertCount;
    b.n_layer = kLayers;
    b.loop_start = kLoopStart;
    b.loop_end = kLoopEnd;
    b.loop_count = 3;
    b.free_host_ram = host_free(in);
    Outcome o;
    try {
        const auto p = tona::cuda::plan_ik_vram(b);
        o.ok = true;
        o.ctx = p.max_ctx;
        o.vram_used =
            b.dense_weights + b.state_and_work + b.drafter_vram + p.vram_expert_bytes + p.max_ctx * b.kv_per_pos;
        o.host_experts = p.host_expert_bytes;
        o.usable = b.free_vram - b.reserve;
        o.why = "reserve " + std::to_string(b.reserve / kMiB) + " MiB";
    } catch (const std::exception& e) {
        o.why = e.what();
    }
    return o;
}

struct Planner {
    const char* name;
    std::function<Outcome(const Input&)> run;
};

// Counts an assertion; true when it is violated
bool violated(bool cond) {
    ++g_checks;
    return cond;
}

void report(const std::string& planner, const Input& in, const Outcome& o, const std::string& what) {
    const std::string line =
        planner + " " + what + ": " + in.text() + " -> " + (o.ok ? "ctx " + std::to_string(o.ctx) : "refused") + " (" +
        o.why +
        (o.ok ? ", uses " + std::to_string(o.vram_used / kMiB) + " of " + std::to_string(o.usable / kMiB) + " MiB"
              : "") +
        ")";
    check(false, line);
}

constexpr int kCards[] = {8, 12, 16, 24, 32};
constexpr int kHeld[] = {500, 1536, 3072};  // 0.5, 1.5 and 3 GB, in MB
constexpr int kRams[] = {16, 32, 64};

using Grid = std::map<std::tuple<int, int, int>, Outcome>;  // card GB, held MB, RAM GB

struct Run {
    const Planner& pl;
    const std::set<std::pair<int, int>>& offered;
    int min_step;
    int64_t want;
    bool drafter;
};

void check_one(const Run& r, const Input& in, const Outcome& o) {
    if (o.ok) {
        if (violated(o.vram_used > o.usable))
            report(r.pl.name, in, o, "plans more than the free VRAM minus the reserve");
        if (violated(o.host_experts > host_free(in))) report(r.pl.name, in, o, "plans more than the host RAM");
        if (violated(o.ctx > r.want)) report(r.pl.name, in, o, "plans more context than asked");
    }
    if (r.offered.contains({in.vram_gb, in.ram_gb}) && violated(!o.ok ? o.why.empty() : o.ctx < r.min_step))
        report(r.pl.name, in, o, "offered but below the smallest context step without a reason");
}

// A refusal counts as context 0. Each case is compared with its neighbor that has more memory: the next bigger
// card, one step less held, or the next larger host RAM.
void check_monotone(const Run& r, const Grid& all) {
    auto ctx_of = [&](int c, int h, int ram) {
        const Outcome& o = all.at({c, h, ram});
        return o.ok ? o.ctx : 0;
    };
    auto worse = [&](int c, int h, int ram, int bc, int bh, int bram, const char* what) {
        if (violated(ctx_of(c, h, ram) > ctx_of(bc, bh, bram)))
            report(r.pl.name, Input{c, h, ram, r.want, r.drafter}, all.at({c, h, ram}), what);
    };
    for (size_t c = 0; c < std::size(kCards); ++c)
        for (size_t h = 0; h < std::size(kHeld); ++h)
            for (size_t m = 0; m < std::size(kRams); ++m) {
                const int cc = kCards[c], hh = kHeld[h], mm = kRams[m];
                if (h > 0) worse(cc, hh, mm, cc, kHeld[h - 1], mm, "gives more context than with less memory held");
                if (c + 1 < std::size(kCards))
                    worse(cc, hh, mm, kCards[c + 1], hh, mm, "gives more context than the larger card");
                if (m + 1 < std::size(kRams))
                    worse(cc, hh, mm, cc, hh, kRams[m + 1], "gives more context than with more host RAM");
            }
}

void check_planner(const Planner& pl, const std::set<std::pair<int, int>>& offered, int min_step, int& cases) {
    const int64_t wants[] = {min_step, 2 * (int64_t)min_step, 4 * (int64_t)min_step};
    for (const bool dr : {true, false})
        for (const int64_t want : wants) {
            const Run r{pl, offered, min_step, want, dr};
            Grid all;
            for (const int c : kCards)
                for (const int h : kHeld)
                    for (const int ram : kRams) {
                        const Input in{c, h, ram, want, dr};
                        all[{c, h, ram}] = pl.run(in);
                        check_one(r, in, all[{c, h, ram}]);
                        ++cases;
                    }
            check_monotone(r, all);
        }
}

int run(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_inkling_plan_matrix offer.json context_plan.cpp\n");
        return 2;
    }
    const Offered offers = read_offers(slurp(argv[1]));
    const int min_step = smallest_context_step(slurp(argv[2]));
    check(!offers.empty(), "offer.json: no hardware class rows read");
    check(min_step > 0, "context_plan.cpp: smallest context step not found");
    if (offers.empty() || min_step <= 0) return 1;

    const std::map<std::string, std::vector<Planner>> planners = {
        {"inkling-2-mini-iq3_s", {{"hip/shared plan_vram", run_hip}, {"cuda plan_ik_vram", run_cuda}}}};
    int cases = 0;
    for (const auto& [model, classes] : offers) {
        const auto it = planners.find(model);
        if (it == planners.end()) {
            std::printf("no context planner for %s (offered for %zu classes)\n", model.c_str(), classes.size());
            continue;
        }
        for (const Planner& pl : it->second) check_planner(pl, classes, min_step, cases);
    }
    std::printf("plan matrix: %d cases, %d checks, %d failed, smallest context step %d\n", cases, g_checks, g_fail,
                min_step);
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        return 1;
    }
}
