// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/kv_plan.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <vector>

#include "backends/cuda/host_rows_switch.h"
#include "backends/cuda/models/inkling2/ik_host_path.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "backends/cuda/plan.h"
#include "backends/metal/host_math.h"
#include "core/context_plan.h"
#include "core/experts/inkling_mini_profile.h"
#include "core/experts/pick_order.h"
#include "core/memory/kv_rows.h"
#include "core/memory/priority.h"
#include "core/memory/start_terms.h"
#include "core/memory/unified_pool.h"
#include "core/memory/vram_reserve.h"
#include "core/model_memory.h"
#include "core/pcie_rate.h"
#include "core/setup/inkling_geometry.h"
#include "core/setup/kv_head.h"
#include "core/setup/ministral_cuda.h"
#include "core/setup/ministral_geometry.h"
#include "core/setup/ministral_hip.h"
#include "core/setup/second_chat_plan.h"
#include "models/context_floors.h"
#include "models/inkling/host_read_price.h"
#include "models/inkling/host_ring_plan.h"
#include "models/inkling/pass_choice.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_plan.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;
// Smallest context named when the card holds less than the floor; below it nothing starts (check() says so)
constexpr int kContextBottom = 4096;

kvrows::Backend backend_of(const std::string& name) {
    return name == "cuda" ? kvrows::Backend::Cuda : name == "metal" ? kvrows::Backend::Metal : kvrows::Backend::Hip;
}

const kvrows::BackendRow& row_of(const std::string& backend, const std::string& model) {
    return kvrows::row_for(kvrows::model_of(model), backend_of(backend));
}

// Graphics memory the cache may take: the card less the dense weights, the extra agents' state, the minimum of expert
// slots, at most the model's share; with a stepped cache the others grow later (core/memory/seq_kv_terms.h)
double vram_allowance_gb(const kvrows::BackendRow& r, const Settings& s, int agents) {
    const ModelMemoryProfile& mem = model_memory_of(s);
    const double base = mem.vram_base_gb + std::max(0, agents - 1) * mem.vram_seq_gb;
    const double ctx_gb = s.backend == "cuda" ? tona::backend::kCudaContextBytes / GB : 0;  // the engine's context
    const double card = s.vram_gb - engine_reserve_gb(s) - ctx_gb;  // what the engine has: free memory less reserve
    const double start_room = card - base - mem.min_slots * mem.vram_slot_gb;
    double policy = card - base;
    if (r.vram_share > 0) policy = r.vram_share * (card - (r.share_after_base ? mem.vram_base_gb : 0.0));
    return std::max(0.0, std::min(start_room, policy));
}

// Models whose engine planner lowers a request to what the card holds: Inkling and Ministral
bool engine_plans(const std::string& model) { return model == "inkling-2-mini-iq3_s" || model == "ministral-3-14b"; }

bool in_vram(const kvrows::BackendRow& r) { return r.placement == kvrows::Placement::Vram; }

double vram_ctx_max(const std::string& backend, const Settings& s, int agents) {
    const kvrows::BackendRow& r = row_of(backend, s.model);
    const double pos = kv_bytes_per_pos(backend, s.model, s.drafter) * kv_full_copies(backend, s.model, agents);
    return vram_allowance_gb(r, s, agents) * GB / pos;
}

constexpr int kTopContext = 262144;
// Host RAM the engine may map for experts that stay out of the card: the RAM of the setup less the engine's headroom
int64_t free_host_bytes(const Settings& s) { return inkling::free_host_bytes_after_headroom(s.ram_gb * GB); }

// The drafter's share of the load that does not grow with the planned context: its weights, rings and scratch. HIP
// charges its cache per planned position (drafter_row_bytes, like the main rows: backends/hip/runtime/inkling/
// backend.hip); Metal charges the whole cache for the requested context, and knows its scratch and feature buffer
// exactly, so the shared 32 MiB estimate gives way to the sum over their shapes.
int64_t drafter_bytes(const InklingFiles& f, bool unified, double vram_gb, int64_t wanted) {
    if (!unified)
        return inkling::dspark_fixed_bytes(f.drafter_weights, f.drafter_kv_heads, f.drafter_key_length,
                                           f.drafter_window, f.drafter_max_block);
    const int64_t n = inkling::dspark_estimate_bytes(f.drafter_weights, f.drafter_kv_heads, f.drafter_key_length,
                                                     f.drafter_window, f.drafter_max_block, wanted);
    const inkling::DsparkShape dr{f.drafter_ff, f.drafter_targets, f.drafter_kv_heads * f.drafter_key_length,
                                  f.drafter_key_length};
    const int chunk = tona::metal::metal_prefill_chunk(static_cast<uint64_t>(vram_gb * GB));
    return n - inkling::kDsparkScratchEstimate + inkling::metal_dspark_scratch_bytes(f.shape, dr, chunk);
}

// The work buffers, rings and states outside the global caches. Metal has its own, with the embedding table and the
// pass width the backend picks from the working set.
int64_t fixed_buffer_bytes(const InklingFiles& f, bool unified, double vram_gb) {
    if (!unified) return inkling::hip_fixed_buffer_bytes(f.shape, inkling::kHipPromptChunk);
    return inkling::metal_fixed_buffer_bytes(f.shape,
                                             tona::metal::metal_prefill_chunk(static_cast<uint64_t>(vram_gb * GB))) +
           static_cast<int64_t>(tona::metal::kDequantGemmLimitBytes);
}

int64_t drafter_row_bytes(const InklingFiles& f, bool unified) {
    return unified ? 0 : inkling::dspark_bytes_per_position(f.drafter_kv_heads, f.drafter_key_length);
}

// The CUDA planner's budget for Inkling, fed as ik_make_budget feeds it (backends/cuda/models/inkling2/ik_backend.cu)
tona::cuda::IkVramBudget cuda_budget(const Settings& s, int64_t card, int64_t reserve, int64_t wanted, int64_t kv_row,
                                     int cuda_pass) {
    const InklingFiles& f = kInklingFiles;
    const bool drafter = !(s.drafter == "none" || s.drafter.empty());
    tona::cuda::IkVramBudget b;
    b.free_vram = card, b.reserve = reserve, b.dense_weights = f.dense_bytes, b.auto_ctx = s.ctx_auto;
    b.expert_weights = std::accumulate(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end(), int64_t{0});
    b.state_and_work = inkling::cuda_fixed_bytes(f.shape, cuda_pass, drafter ? static_cast<int>(f.drafter_targets) : 0,
                                                 drafter, kInklingDenseRoundLoss);
    b.drafter_vram = drafter ? inkling::kCudaDrafterWeightBytes + inkling::kCudaDrafterExtraBytes : 0;
    // the engine charges the drafter's cache per planned position beside the main rows (ik_backend.cu, kv_per_pos)
    b.kv_per_pos = kv_row + (drafter ? drafter_row_bytes(f, false) : 0), b.wanted_ctx = wanted;
    b.native_ctx = f.native_ctx, b.n_expert = f.n_expert;
    b.n_layer = f.n_layer, b.loop_start = f.loop_start, b.loop_end = f.loop_end, b.loop_count = f.loop_count;
    b.layer_expert_bytes.assign(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end());
    b.free_host_ram = free_host_bytes(s);
    if (s.gpu_fp8)
        b.dense_fp8_bytes = inkling::cuda_fp8_bytes(f.shape, cuda_pass),
        b.fp8_prefill_gain = inkling::kCudaFp8PrefillGain;
    inkling::HostReadShape shape;
    shape.n_layer = f.n_layer, shape.loop_start = f.loop_start, shape.loop_end = f.loop_end;
    shape.loop_count = f.loop_count, shape.n_expert = f.n_expert, shape.n_used = static_cast<int>(f.shape.n_used);
    shape.dense_bytes = f.dense_bytes,
    shape.layer_expert_bytes.assign(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end());
    // a card whose bandwidth is not known plans as the card of the reference start (448 GB/s)
    const double device_bytes_per_s = (s.gpu_gbs > 0 ? s.gpu_gbs : inkling::kCudaReferenceDeviceGbs) * 1e9;
    // the card's own host read rate is measured by the engine at its start; the setup takes the link the card reports
    // (reference link when it does not) times the share of it that a kernel reads at, times the share a pass reaches
    const double link = s.host_link_gbs > 0
                            ? s.host_link_gbs * 1e9
                            : pcie_bytes_per_s(inkling::kCudaReferenceLinkGen, inkling::kCudaReferenceLinkWidth);
    // the order the engine keeps experts in: the profile that ships with the model, as hip_engine_terms reads it
    const backend::ShippedExpertProfile& shipped = backend::inkling_mini_profile();
    b.cold_share = backend::default_pick_order(shipped.key, shipped, [](const std::string&) {}).cold_share;
    // the ring of the host experts: its bytes beside the weights, and its copy time for the pass choice
    inkling::RingShape ring;
    ring.n_layer = f.n_layer, ring.loop_start = f.loop_start, ring.loop_end = f.loop_end,
    ring.loop_count = f.loop_count;
    ring.n_expert = f.n_expert, ring.pass_compute_seconds = inkling::cuda_pass_compute_seconds(cuda_pass);
    ring.wide_graphs = inkling::cuda_wide_graph_count(cuda_pass);
    ring.layer_bytes.assign(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end());
    ring.tensor_bytes.assign(f.layer_largest_tensor_bytes.begin(), f.layer_largest_tensor_bytes.end());
    const double copy = link * inkling::kCudaCopyLinkShare;
    tona::cuda::ik_set_host_path(ring, b, copy, link * inkling::kCudaMappedReadLinkShare);
    b.decode_loss = inkling::make_decode_loss(
        shape, device_bytes_per_s,
        link * inkling::kCudaMappedReadLinkShare * inkling::decode_host_share(tona::cuda::host_rows_enabled()),
        b.cold_share);
    return b;
}

}  // namespace

// What the HIP engine plans with beyond the card's bytes: its runtime and arena ends (the setup counts what the engine
// measures after its probe), "auto" when the user left the context there, and the share of the router's picks that the
// missing experts take (the profile that ships with the model, read as the engine reads it)
static void hip_engine_terms(const Settings& s, int64_t card, tona::inkling::VramBudget& b) {
    const backend::ShippedExpertProfile& shipped = backend::inkling_mini_profile();
    const InklingFiles& f = kInklingFiles;
    b.runtime_bytes = backend::kHipRuntimeBytes + backend::hip_plan_shortfall_bytes(card), b.auto_ctx = s.ctx_auto;
    b.cold_share = backend::default_pick_order(shipped.key, shipped, [](const std::string&) {}).cold_share;
    // the price of an expert in host RAM: the card's memory rate and its link (the engine measures both at its start;
    // the setup takes the card's table row and the link it reports, the reference card's when unknown)
    inkling::HostReadShape shape;
    shape.n_layer = f.n_layer, shape.loop_start = f.loop_start, shape.loop_end = f.loop_end;
    shape.loop_count = f.loop_count, shape.n_expert = f.n_expert, shape.n_used = static_cast<int>(f.shape.n_used);
    shape.dense_bytes = f.dense_bytes;
    shape.layer_expert_bytes.assign(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end());
    const double device = (s.gpu_gbs > 0 ? s.gpu_gbs : inkling::kHipReferenceDeviceGbs) * 1e9;
    const double link =
        (s.host_link_gbs > 0 ? s.host_link_gbs * 1e9
                             : pcie_bytes_per_s(inkling::kHipReferenceLinkGen, inkling::kHipReferenceLinkWidth)) *
        inkling::kHipCopyLinkShare;
    b.decode_loss = inkling::make_decode_loss(std::move(shape), device, link, b.cold_share);
}

// The CUDA engine's context: with `cuda_pass` 0 the pass it chooses (ik_choose_pass, models/inkling/pass_choice.h)
static int64_t cuda_engine_ctx(const Settings& s, int64_t card, int64_t reserve, int64_t wanted, int64_t kv_row,
                               int cuda_pass) {
    int pass = cuda_pass;
    if (pass == 0) {
        auto placed = [&](int p) {
            try {
                return tona::cuda::plan_ik_vram(cuda_budget(s, card, reserve, wanted, kv_row, p)).vram_experts_by_layer;
            } catch (const std::runtime_error&) {
                return std::vector<int>{};
            }
        };
        const std::vector<int> narrow = placed(inkling::kCudaDefaultPass), wide = placed(inkling::kCudaFullCardPass);
        pass = inkling::kCudaDefaultPass;
        const auto priced = cuda_budget(s, card, reserve, wanted, kv_row, inkling::kCudaDefaultPass);
        const inkling::PassRates rates = tona::cuda::ik_pass_rates(priced, narrow, wide);
        if (!wide.empty() &&
            (narrow.empty() ||
             inkling::pass_tradeoff(priced.decode_loss(narrow), priced.decode_loss(wide), rates).wide_pays))
            pass = inkling::kCudaFullCardPass;
    }
    const auto budget = cuda_budget(s, card, reserve, wanted, kv_row, pass);
    const int64_t planned = tona::cuda::plan_ik_vram(budget).max_ctx;
    // a request that fits has room to spare; else the engine's start gives up positions against its plan
    return planned >= wanted ? planned
                             : std::max<int64_t>(0, planned - inkling::kCudaPlanShortfallBytes /
                                                                  std::max<int64_t>(1, budget.kv_per_pos));
}

namespace {

// Ministral on the Mac: the largest context whose start (models/ministral3/vram_geometry.h) holds the room
int64_t ministral_metal_ctx(const Settings& s, int64_t pool, int64_t wanted) {
    const int chunk = tona::metal::metal_prefill_chunk(static_cast<uint64_t>(s.vram_gb * GB));
    const auto row = static_cast<int64_t>(kv_bytes_per_pos("metal", s.model, s.drafter));
    const ministral3::MetalLoad load{kMinistralShape, kMinistralWeightBytes, chunk, row, std::max(1, s.seqs), true};
    return ministral3::metal_planned_ctx(load, pool, 0, wanted, 1);  // the margin is in the room
}

// Ministral: the Mac, CUDA and HIP formulas, elsewhere what the weights and the reserve leave
int64_t other_engine_ctx(const std::string& backend, const Settings& s, int64_t card, int64_t wanted) {
    if (backend == "metal" && s.model == "ministral-3-14b") return ministral_metal_ctx(s, card, wanted);
    if (backend == "cuda" && s.model == "ministral-3-14b") return ministral_cuda_ctx(s, card, wanted);
    if (backend == "hip" && s.model == "ministral-3-14b") return ministral_hip_ctx(s, card, wanted);
    const ModelMemoryProfile& mem = model_memory_of(s);
    return std::min<int64_t>(
        wanted, std::max<int64_t>(0, (card - static_cast<int64_t>((mem.vram_base_gb + engine_reserve_gb(s)) * GB)) /
                                         static_cast<int64_t>(kv_bytes_per_pos(backend, s.model, s.drafter))));
}

}  // namespace

// The context the engine's own planner gives for a request of `wanted` positions; 0 where the engine does not start.
// Inkling: models/inkling/vram_plan.h on HIP and backends/cuda/models/inkling2/ik_vram_plan.h on CUDA, fed as the
// backends feed them (card as the cap, reserve floor, dense and expert bytes of the file, the buffers by the shared
// functions of models/inkling/vram_geometry.h, the drafter as the backend counts it, the cache row of the main model).
// Ministral: other_engine_ctx.
int64_t kv_engine_ctx(const std::string& backend, const Settings& s, int64_t wanted, int64_t row_bytes, int cuda_pass) {
    const kvrows::BackendRow& row = row_of(backend, s.model);
    // Unified memory: the weights, the cache and every other buffer share one pool, the smaller of what the GPU may
    // hold (the working set) and the RAM limit (the machine less the engine's reserve). Nothing is kept apart for a
    // second tier, and no experts wait in host RAM.
    const bool unified = backend == "metal";
    const int64_t card = static_cast<int64_t>((unified ? unified_room_gb(s) : s.vram_gb) * GB);
    if (s.model != "inkling-2-mini-iq3_s") return other_engine_ctx(backend, s, card, wanted);
    const InklingFiles& f = kInklingFiles;
    const bool drafter = !(s.drafter == "none" || s.drafter.empty());
    const auto reserve = unified ? int64_t{0} : static_cast<int64_t>(engine_reserve_gb(s) * GB);
    const int64_t host_ram = unified ? 1 : free_host_bytes(s);  // 1 byte: no host tier, an offload is refused
    const int64_t experts = std::accumulate(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end(), int64_t{0});
    const std::vector<int64_t> per_layer(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end());
    try {
        if (backend == "cuda")
            return cuda_engine_ctx(s, card - tona::backend::kCudaContextBytes, reserve, wanted,
                                   row_bytes > 0 ? row_bytes : row.pos_bytes, cuda_pass);
        tona::inkling::VramBudget b;
        if (backend == "hip") hip_engine_terms(s, card, b);
        b.free_vram = card, b.reserve = reserve, b.non_expert_weights = f.dense_bytes, b.expert_weights = experts;
        if (unified) b.non_expert_weights += inkling::metal_embedding_bytes(f.shape);  // mapped with the weights
        b.fixed_buffers = fixed_buffer_bytes(f, unified, s.vram_gb);
        b.drafter_bytes = drafter ? drafter_bytes(f, unified, s.vram_gb, wanted) : 0;
        const int64_t drafter_row = drafter ? drafter_row_bytes(f, unified) : 0;
        b.cap_bytes_per_pos = row_bytes > 0 ? row_bytes : row.pos_bytes;
        b.bytes_per_pos = b.cap_bytes_per_pos + drafter_row, b.wanted_ctx = wanted, b.n_expert = f.n_expert,
        b.n_layer = f.n_layer;
        b.loop_start = f.loop_start, b.loop_end = f.loop_end, b.free_host_ram = host_ram;
        b.layer_expert_bytes = per_layer;
        return tona::inkling::plan_vram(b).max_ctx;
    } catch (const std::exception&) {
        return 0;  // the engine refuses to start: the card holds neither the weights nor 2,048 positions
    }
}

namespace {

// The request that makes the engine give its largest context: HIP lowers by itself, so it is asked at the top; CUDA
// takes the full-VRAM layout only for a request that fits, so the largest fitting one is searched (never below the top)
int engine_request(const std::string& backend, const Settings& s) {
    const int64_t at_top = kv_engine_ctx(backend, s, kTopContext);
    if (at_top == 0 && kv_engine_ctx(backend, s, kContextBottom) == 0) return kContextBottom;
    int lo = kContextBottom, hi = kTopContext;
    while (hi - lo > kContextGrain) {
        const int mid = (lo + hi) / 2 / kContextGrain * kContextGrain;
        (kv_engine_ctx(backend, s, mid) >= mid ? lo : hi) = mid;
    }
    return kv_engine_ctx(backend, s, lo) > at_top ? lo : kTopContext;
}

}  // namespace

double kv_bytes_per_pos(const std::string& backend, const std::string& model, const std::string& drafter) {
    const kvrows::BackendRow& r = row_of(backend, model);
    return static_cast<double>(r.pos_bytes + (drafter == "none" || drafter.empty() ? 0 : r.drafter_bytes));
}

int kv_max_agents(const std::string& backend, const std::string& model) {
    return std::clamp(row_of(backend, model).max_agents, 1, kMaxAgents);
}

// Context per agent for a cache in RAM: the largest context that fits above the pinned experts (plan_context), with
// the first positions in graphics memory (kv_hot_cells, the engine's head) off the RAM. Where not even the first step
// fits, the RAM limit is below the experts' and the floor is kContextFloor per wanted agent, shared by the agents.
static int ram_only_ctx(const std::string& backend, const Settings& s, int agents) {
    const int hot = static_cast<int>(std::min<int64_t>(kv_hot_cells(backend, s, agents), kTopContext));
    const int stepped = plan_context(
        {s.ram_gb, model_memory_of(s).pin_all_gb(), kv_bytes_per_pos(backend, s.model, s.drafter), agents, false, hot});
    // The floor is what the engine hands out with fewer experts pinned; a larger card never gets less
    const int shared = std::max(kContextFloor, kContextFloor * (s.ram_gb >= kTwoAgentRamGb ? 2 : 1) / agents);
    return std::max(stepped, shared);
}

// Context the graphics memory holds for the bytes per position that always live there (the indexer pools of Qwen4 and
// the Coder), next to a cache that sits in RAM or split: the card less the dense weights and the experts' minimum
// slots, divided by the pools of all agents. The RAM limit above stays; the smaller of the two decides.
static int ram_ctx(const std::string& backend, const Settings& s, int agents) {
    const int by_ram = ram_only_ctx(backend, s, agents);
    const kvrows::BackendRow& r = row_of(backend, s.model);
    const bool drafting = !(s.drafter == "none" || s.drafter.empty());
    const int64_t pool = r.vram_only_bytes + (drafting ? r.drafter_vram_bytes : 0);
    if (pool <= 0) return by_ram;
    const double room_gb = vram_allowance_gb(row_of(backend, s.model), s, agents);
    // No room for one agent: check() says so; on a known card the extra agents' pools get none
    if (room_gb <= 0) return agents > 1 && s.vram_gb > 0 ? 0 : by_ram;
    const double by_vram = room_gb * GB / (pool * kv_full_copies(backend, s.model, agents));
    return static_cast<int>(std::min<double>(by_ram, by_vram));
}

int plan_kv_context(const std::string& backend, const Settings& s) {
    // audio models only: no cache to size (no model named: plans like the Coder)
    if (s.model.empty() && !s.models.empty()) return kTopContext;
    const kvrows::BackendRow& r = row_of(backend, s.model);
    const int agents = std::clamp(s.seqs, 1, kv_max_agents(backend, s.model));
    if (!in_vram(r)) return static_cast<int>(ornith_rule_ctx(s, agents, ram_ctx(backend, s, agents)));
    if (engine_plans(s.model)) return engine_request(backend, s);
    const int fit = static_cast<int>(std::min<double>(kTopContext, vram_ctx_max(backend, s, agents)));
    return std::max(kContextBottom, fit / kContextGrain * kContextGrain);
}

int kv_shown_ctx(const Settings& s, int engine_ctx) {
    if (!s.ctx_auto || engine_ctx <= 0) return engine_ctx;
    const int step = static_cast<int>(kContextDisplayStep);
    return std::max(step, engine_ctx / step * step);
}

int kv_expected_ctx(const std::string& backend, const Settings& s) {
    if (backend != "hip" && backend != "cuda") return s.ctx;
    if (s.model.empty() || !in_vram(row_of(backend, s.model))) return s.ctx;
    const int agents = std::clamp(s.seqs, 1, kv_max_agents(backend, s.model));
    if (engine_plans(s.model)) return static_cast<int>(kv_engine_ctx(backend, s, s.ctx));
    return static_cast<int>(std::min<double>(s.ctx, vram_ctx_max(backend, s, agents)));
}

int fit_agents(const std::string& backend, const Settings& s, int wanted) {
    const int cap = std::clamp(wanted, 1, kv_max_agents(backend, s.model));
    if (!in_vram(row_of(backend, s.model))) {
        // The cache is in RAM: the experts stay pinned first, so the RAM left decides how many agents get a usable
        // context
        int n = cap;
        while (n > 1 && ram_ctx(backend, s, n) < kAgentContextMin) n--;
        return n;
    }
    // The first agent takes what the card holds; another only while every agent keeps a context a coding agent can work
    // in (its instructions and tools take a large part of less)
    int n = cap;
    while (n > 1 && vram_ctx_max(backend, s, n) < kAgentContextMin) n--;
    return n;
}

// Smallest card memory in GB (steps of half a GB) for which the engine gives `ctx` positions per agent to these
// settings
static double memory_for_gb(const std::string& backend, const Settings& s, int ctx) {
    Settings t = s;
    for (int half = 8; half <= 256; half++) {
        const double gb = half / 2.0;
        t.vram_gb = gb;
        t.ctx = plan_kv_context(backend, t);
        if (kv_expected_ctx(backend, t) >= ctx) return gb;
    }
    return 128;
}

namespace {
backend::VramReserveConfig reserve_config_of(const Settings& s) {
    const auto total = static_cast<int64_t>(s.vram_total_gb * GB);
    if (s.backend != "cuda") return backend::VramReserveConfig::from_env(backend::priority(), total);
    // The CUDA engine keeps its own floor, smaller on a card without a screen (cuda_startup_reserve)
    backend::VramReserveConfig cfg = backend::VramReserveConfig::from_env(
        backend::priority(), total, false, tona::cuda::cuda_default_reserve_mb(!s.vram_headless));
    cfg.floor_bytes = std::max<int64_t>(128ll << 20, cfg.floor_bytes);
    return cfg;
}
}  // namespace

double engine_reserve_gb(const Settings& s) {
    const backend::VramReserveConfig cfg = reserve_config_of(s);
    if (s.backend == "metal") return static_cast<double>(cfg.floor_bytes) / backend::kUnifiedMarginDivisor / GB;
    const auto free_bytes = static_cast<int64_t>(std::max(0.0, s.vram_total_gb - s.vram_used_gb) * GB);
    return static_cast<double>(backend::startup_vram_reserve_bytes(cfg, free_bytes)) / GB;
}

Settings idle_card(const Settings& s) {
    Settings t = s;
    if (s.vram_total_gb > 0 && !s.vram_limit)
        t.vram_gb = std::floor((s.vram_total_gb - s.vram_reserved_gb) * 10) / 10, t.vram_used_gb = 0;
    return t;
}

double engine_ram_limit_gb(double total_gb) {
    return std::max(8.0, std::floor(total_gb - backend::effective_ram_reserve_gb(backend::priority(), total_gb)));
}

std::string desktop_use_note(const Settings& s) {
    const backend::VramReserveConfig cfg = reserve_config_of(s);
    // Large: the programs hold at least twice the engine's floor, memory that an idle card would give to the context
    if (s.vram_total_gb <= 0 || s.vram_used_gb < 2.0 * static_cast<double>(cfg.floor_bytes) / GB) return "";
    return std::format(
        "Programs that are open now hold {:.1f} GB of the graphics memory, so the context shown is "
        "smaller than on an idle card. Closing them gives more context.",
        s.vram_used_gb);
}

int kv_card_context(const std::string& model, const std::string& drafter, double card_gb, double ram_gb) {
    Settings s;
    s.backend = "hip", s.model = model, s.seqs = 1;
    s.vram_gb = std::floor(card_gb * 1.073741824 * 10) / 10;  // an idle card: the engine takes its reserve off
    s.ram_gb = engine_ram_limit_gb(ram_gb * 1.073741824);
    s.drafter = drafter;
    // The card has to hold the dense weights and the experts one token reads (the preflight's rule, model_memory.h):
    // with less, every token reads experts from RAM, a speed nobody has measured. The engine's own planner may still
    // start there with a smaller cache row, so a context from it is not a recommendation.
    if (in_vram(row_of(s.backend, model)) && s.vram_gb - engine_reserve_gb(s) < model_memory_of(s).vram_min_gb(1))
        return 0;
    s.ctx = plan_kv_context(s.backend, s);
    return kv_expected_ctx(s.backend, s);
}

int kv_unified_context(const Settings& s, double resident_gb) {
    if (engine_plans(s.model))
        return static_cast<int>(std::min<int64_t>(kv_engine_ctx("metal", s, kTopContext), kTopContext));
    // The other models have no planner of their own on the Mac: the weights the model keeps resident and the cache
    // come out of the one pool, as the Mac's "auto" context counts them, but without its floor: where not even the
    // first position fits, the model does not start
    if (kvrows::model_of(s.model).id != s.model) return kContextFloor;  // no cache row: an audio or document model
    const double pos = kv_bytes_per_pos("metal", s.model, s.drafter) * std::max(1, s.seqs);  // every agent's cache
    const double left = (unified_room_gb(s) - resident_gb) * GB;
    return pos > 0 ? static_cast<int>(std::clamp(left / pos, 0.0, static_cast<double>(kTopContext))) / kContextGrain *
                         kContextGrain
                   : kContextFloor;
}

int kv_unified_context(const std::string& model, const std::string& drafter, double working_set_gib, double ram_gib,
                       double resident_gb) {
    Settings s;
    s.backend = "metal", s.model = model, s.seqs = 1, s.drafter = drafter;
    s.vram_gb = std::floor(working_set_gib * 1.073741824 * 10) / 10;
    s.ram_gb = engine_ram_limit_gb(ram_gib * 1.073741824);
    return kv_unified_context(s, resident_gb);
}

std::vector<Note> kv_context_notes(const std::string& backend, const Settings& s) {
    std::vector<Note> n;
    if (s.model.empty() || !in_vram(row_of(backend, s.model))) return n;
    const int agents = std::max(1, s.seqs);
    const int ctx = kv_expected_ctx(backend, s);  // the report shows it against the request
    if (ctx < kContextUseful)
        n.push_back(
            {true, std::format("This model does not fit in the graphics memory of the card: it needs about {:.1f} GB, "
                               "the card gives {:.1f} GB. Choose a smaller model.",
                               memory_for_gb(backend, s, kContextUseful), s.vram_gb)});
    else if (ctx < kContextFloor)
        n.push_back({false, std::format("about {}K of context: enough for chat and documents, too little for coding "
                                        "agents (they need {}K, which takes about {:.1f} GB)",
                                        ctx / 1024, kContextFloor / 1024, memory_for_gb(backend, s, kContextFloor))});
    else if (ctx < kAgentContextMin)
        n.push_back(
            {false, std::format("the card holds a context of about {}K for {} {}; the engine lowers a larger one "
                                "to that",
                                ctx / 1024, agents, agents == 1 ? "agent" : "agents")});
    if (const std::string t = second_chat_note(backend, s); !t.empty()) n.push_back({false, t});
    const int most = kv_max_agents(backend, s.model);
    if (agents < most && ctx >= kContextFloor) {
        const double each = vram_ctx_max(backend, s, agents + 1);
        n.push_back(
            {false, std::format("{} agents would each get about {}K{}; set the agents in the setup to change it "
                                "(a card with more memory holds more)",
                                agents + 1, static_cast<int>(each / 1024),
                                each < kAgentContextMin ? ", too little for a coding agent" : "")});
    }
    return n;
}

}  // namespace tona::install
