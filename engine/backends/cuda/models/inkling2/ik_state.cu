// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// State of an IkForward sequence outside a pass: save point, host export and import, rollback of the convolution
// histories, warm-up. The state is the convolution histories of every visit slot and the rings of the local layers;
// the global caches hold one row per position and are only ever appended, so going back is a position.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "backends/cuda/cache_rule/state_block_copy.h"
#include "backends/cuda/kv/kv_pieces.h"
#include "backends/cuda/models/inkling2/ik_impl.h"
#include "backends/cuda/models/inkling2/ik_shape_check.h"
#include "models/inkling/kv_format.h"

namespace tona::cuda {

std::vector<DevBuf*> IkForward::Impl::hist_bufs() {
    std::vector<DevBuf*> v;
    for (IkSlot& s : slots)
        for (DevBuf* b : {&s.hist_k, &s.hist_v, &s.hist_o, &s.hist_f}) v.push_back(b);
    return v;
}

std::vector<DevBuf*> IkForward::Impl::state_bufs() {
    std::vector<DevBuf*> v = hist_bufs();
    for (IkSlot& s : slots)
        if (s.local) v.push_back(&s.kc), v.push_back(&s.vc);
    return v;
}

std::vector<IkSlot*> IkForward::Impl::global_slots() {
    std::vector<IkSlot*> v;
    for (IkSlot& s : slots)
        if (!s.local) v.push_back(&s);
    return v;
}

void IkForward::Impl::invalidate_graphs() {
    if (capturing) return;
    for (auto& g : graph_narrow) g.second.reset();
    for (auto& g : graph_wide) g.second.reset();
}

void IkForward::Impl::recover() {
    (void)cudaGetLastError();
    capturing = false;
    st = main_stream.get();
    invalidate_graphs();
    graph_narrow.clear();
    graph_wide.clear();
    graph_starts.clear();
    cuda_check(cudaDeviceSynchronize(), "ik recover sync");
    reset();
}

void IkForward::recover() { p_->recover(); }

void IkForward::Impl::reset() {
    pos = 0;
    prof.clear();
    n_blocks = n_bank = prelude_blocks = 0;
    // all slots: IkSlot is a per-layer ring set of the single sequence, not a request slot
    for (IkSlot& s : slots) {
        for (DevBuf* b : {&s.hist_k, &s.hist_v, &s.hist_o, &s.hist_f})
            cuda_check(cudaMemset(b->raw(), 0, b->bytes()), "memset");
        // Local KV rings are exported in full by state_bufs(); zero them so prior sequences cannot leak into HostSnap.
        if (s.local) {
            cuda_check(cudaMemset(s.kc.raw(), 0, s.kc.bytes()), "memset local kc");
            cuda_check(cudaMemset(s.vc.raw(), 0, s.vc.bytes()), "memset local vc");
        }
    }
}

namespace {

size_t total_bytes(const std::vector<DevBuf*>& bufs) {
    size_t n = 0;
    for (const DevBuf* b : bufs) n += b->bytes();
    return n;
}

// Every buffer to or from one contiguous device block
void gather(const std::vector<DevBuf*>& bufs, DevBuf& block, cudaStream_t st) {
    if (block.bytes() < total_bytes(bufs)) block.alloc(total_bytes(bufs));
    size_t off = 0;
    for (const DevBuf* b : bufs) {
        cuda_check(cudaMemcpyAsync(block.as<uint8_t>() + off, b->raw(), b->bytes(), cudaMemcpyDeviceToDevice, st),
                   "save state");
        off += b->bytes();
    }
}

void scatter(const DevBuf& block, const std::vector<DevBuf*>& bufs, cudaStream_t st) {
    size_t off = 0;
    for (DevBuf* b : bufs) {
        cuda_check(cudaMemcpyAsync(b->raw(), block.as<uint8_t>() + off, b->bytes(), cudaMemcpyDeviceToDevice, st),
                   "restore state");
        off += b->bytes();
    }
}

}  // namespace

size_t IkForward::state_bytes() const { return total_bytes(p_->state_bufs()); }

size_t IkForward::kv_row_bytes() const { return (size_t)inkling::kv_bytes_per_position(p_->h, p_->kv_fmt); }

int64_t IkForward::pos() const { return p_->pos; }
void IkForward::reset() { p_->reset(); }
void IkForward::prof_clear() { p_->prof.clear(); }

int IkForward::max_pass() const { return p_->max_pass; }
IkForward::~IkForward() = default;
int64_t IkForward::max_ctx() const { return p_->max_ctx; }

int64_t IkForward::kv_rows() const { return p_->kv_rows; }

std::string IkForward::work_report() const {
    std::vector<std::pair<std::string, size_t>> v;
    for (const auto& kv : p_->scratch_) v.emplace_back(kv.first, kv.second.bytes());
    v.emplace_back("gpairs", p_->gpairs.bytes());
    v.emplace_back("gtasks", p_->gtasks.bytes());
    v.emplace_back("feat_buf", p_->feat_buf.bytes());
    const std::pair<const char*, const IkQuantX*> qs[] = {
        {"qx_in", &p_->qx_in},   {"qx_o", &p_->qx_o},       {"qx_y", &p_->qx_y},
        {"qx_act", &p_->qx_act}, {"qx_head", &p_->qx_head}, {"qx_head_wide", &p_->qx_head_wide}};
    for (const auto& [name, q] : qs) v.emplace_back(std::string(name), q->xq.bytes() + q->meta.bytes() + q->xh.bytes());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string s = "pass " + std::to_string(p_->max_pass) + ":";
    for (const auto& [name, bytes] : v)
        if (bytes >= (1u << 20)) s += " " + name + "=" + std::to_string(bytes >> 10) + "KiB";
    return s;
}

size_t IkForward::work_bytes() const {
    size_t n = p_->gpairs.bytes() + p_->gtasks.bytes() + p_->gcount.bytes() + p_->feat_buf.bytes();
    for (const auto& kv : p_->scratch_) n += kv.second.bytes();
    for (const IkQuantX* q : {&p_->qx_in, &p_->qx_o, &p_->qx_y, &p_->qx_act, &p_->qx_head, &p_->qx_head_wide})
        n += q->xq.bytes() + q->meta.bytes() + q->xh.bytes();
    return n;
}

size_t IkForward::kv_bytes_held() const { return p_->kv_block.bytes(); }

void IkForward::warm_graphs() { p_->warm_graphs(); }

void IkForward::prepare_snapshots() {
    save();
    mark_hist();
    reset();
}

void IkForward::seal() {
    p_->sealed = true;
    p_->sealed_allocs = dev_alloc_count().load();
}

uint64_t IkForward::allocs_since_seal() const { return dev_alloc_count().load() - p_->sealed_allocs; }

void IkForward::resize_kv(int64_t rows) {
    cuda_check(cudaStreamSynchronize(p_->st), "resize kv");
    p_->invalidate_graphs();  // the graphs hold the old cache addresses
    p_->kv_rows = rows;
    p_->max_ctx = rows;
    p_->row0 = 0, p_->region_rows = rows;
    p_->carve_kv();
}

// One allocation holds the global cache of every visit: for the int8 formats one section of kv_rows rows per visit, for
// F16 a K and a V section. Each section starts on 256 bytes as an allocation of its own did, and a piece of the state
// block names it with the rule "the rows below the position" (core/memory/state_block.h), the gap behind it as padding.
void IkForward::Impl::carve_kv() {
    const size_t rows = static_cast<size_t>(kv_rows);
    const size_t row =
        kv_int8 ? static_cast<size_t>(kv8::row_bytes((int)h.n_head_kv, (int)h.head_dim, kv8::row_format_of(kv_fmt)))
                : static_cast<size_t>(h.n_head_kv) * h.head_dim * 2;
    const size_t section = rows * row, step = (section + 255) / 256 * 256;
    const size_t planes = kv_int8 ? 1 : 2;
    const std::vector<IkSlot*> g = global_slots();
    for (IkSlot* s : g) s->kv8.reset(), s->kc.reset(), s->vc.reset();
    kv_block.reset();
    kv_state = tona::backend::StateBlock(g.size() * planes * step);
    if (g.empty() || section == 0) return;
    kv_block.alloc(g.size() * planes * step);
    size_t at = 0;
    auto take = [&](DevBuf& b, const char* name) {
        b.bind(kv_block.as<uint8_t>() + at, section);
        kv_state.add({name, at, section, tona::backend::StateRule::RowsPrefix, section, row});
        if (step > section) kv_state.add({"padding", at + section, step - section, tona::backend::StateRule::Scratch});
        at += step;
    };
    for (IkSlot* s : g) {
        if (kv_int8) {
            take(s->kv8, "kv8");
        } else {
            take(s->kc, "kc");
            take(s->vc, "vc");
        }
    }
    kv_state.seal();
}

void* IkForward::kv_block() const { return p_->kv_block.raw(); }
size_t IkForward::kv_block_bytes() const { return p_->kv_block.bytes(); }
bool IkForward::save_kv_block(const std::vector<tona::backend::RowSpan>& live, std::vector<uint8_t>& host) const {
    return save_block(p_->kv_state, p_->kv_block.raw(), live, host, p_->st);
}
void IkForward::restore_kv_block(const std::vector<tona::backend::RowSpan>& live, std::vector<uint8_t>& host) {
    restore_block(p_->kv_state, p_->kv_block.raw(), live, host, p_->st);
}

void IkForward::set_pos(int64_t pos) { p_->pos = pos; }

void IkForward::warm() { p_->warm_up(); }

void IkForward::save() {
    gather(p_->state_bufs(), p_->saved, p_->st);
    cuda_check(cudaStreamSynchronize(p_->st), "save");
}

void IkForward::restore() {
    scatter(p_->saved, p_->state_bufs(), p_->st);
    cuda_check(cudaStreamSynchronize(p_->st), "restore");
}

void IkForward::export_saved(uint8_t* host) const {
    cuda_check(cudaMemcpy(host, p_->saved.raw(), state_bytes(), cudaMemcpyDeviceToHost), "export state");
}

void IkForward::import_saved(const uint8_t* host) {
    if (p_->saved.bytes() < state_bytes()) p_->saved.alloc(state_bytes());
    cuda_check(cudaMemcpy(p_->saved.raw(), host, state_bytes(), cudaMemcpyHostToDevice), "import state");
}

std::vector<KvPlane> IkForward::kv_planes() const {
    const std::vector<IkSlot*> slots = p_->global_slots();
    const std::vector<size_t> w =
        kv_uniform_widths(slots.size(), p_->kv_int8, slots.empty() ? 0 : kv_row_bytes() / slots.size());
    std::vector<KvPlane> v;
    size_t i = 0;
    for (IkSlot* s : slots) {
        if (p_->kv_int8) {
            v.push_back({s->kv8.as<uint8_t>() + (size_t)p_->row0 * w[i], nullptr, w[i], SIZE_MAX}), i++;
            continue;
        }
        v.push_back({s->kc.as<uint8_t>() + (size_t)p_->row0 * w[i], nullptr, w[i], SIZE_MAX}), i++;
        v.push_back({s->vc.as<uint8_t>() + (size_t)p_->row0 * w[i], nullptr, w[i], SIZE_MAX}), i++;
    }
    return v;
}

void IkForward::mark_hist() {
    gather(p_->hist_bufs(), p_->hist_mark, p_->st);
    cuda_check(cudaStreamSynchronize(p_->st), "mark");
}

void IkForward::rewind_hist() {
    scatter(p_->hist_mark, p_->hist_bufs(), p_->st);
    cuda_check(cudaStreamSynchronize(p_->st), "rewind");
}

void IkForward::commit_hist(int m) {
    const size_t kv = (size_t)p_->h.n_head_kv * p_->h.head_dim, d = p_->h.d, hist = (size_t)(p_->h.conv - 1);
    for (IkSlot& s : p_->slots) {
        cuda_check(cudaMemcpyAsync(s.hist_k.raw(), s.trail_k.as<float>() + (size_t)m * kv, hist * kv * 4,
                                   cudaMemcpyDeviceToDevice, p_->st),
                   "commit hist_k");
        cuda_check(cudaMemcpyAsync(s.hist_v.raw(), s.trail_v.as<float>() + (size_t)m * kv, hist * kv * 4,
                                   cudaMemcpyDeviceToDevice, p_->st),
                   "commit hist_v");
        cuda_check(cudaMemcpyAsync(s.hist_o.raw(), s.trail_o.as<float>() + (size_t)m * d, hist * d * 4,
                                   cudaMemcpyDeviceToDevice, p_->st),
                   "commit hist_o");
        cuda_check(cudaMemcpyAsync(s.hist_f.raw(), s.trail_f.as<float>() + (size_t)m * d, hist * d * 4,
                                   cudaMemcpyDeviceToDevice, p_->st),
                   "commit hist_f");
    }
}

int IkForward::Impl::vram_experts_for(uint32_t layer) const {
    const int E = (int)h.n_expert;
    if (layer < vram_experts_by_layer.size()) return std::clamp(vram_experts_by_layer[layer], 0, E);
    return vram_experts < 0 ? E : std::clamp(vram_experts, 0, E);
}

bool IkForward::Impl::all_experts_resident() const {
    const int E = (int)h.n_expert;
    if (!vram_experts_by_layer.empty()) {
        for (const int n : vram_experts_by_layer)
            if (n < E) return false;
        return true;
    }
    return vram_experts < 0 || vram_experts >= E;
}

// The mapped host block of an expert tensor (empty when all its experts are in VRAM): the staged read keys on where a
// pick lives, not on its id, so any order of the experts in VRAM works
void IkForward::Impl::exp_host_range(const TensorInfo& t, const uint8_t*& lo, const uint8_t*& hi) const {
    lo = hi = nullptr;
    const auto it = off_exp_.find(&t);
    if (it == off_exp_.end() || it->second.host.bytes() == 0) return;
    lo = it->second.host.dev_as<uint8_t>();
    hi = lo + it->second.host.bytes();
}

const uint8_t* const* IkForward::Impl::exp_ptrs(uint32_t layer, const TensorInfo& t) {
    const int E = (int)h.n_expert;
    const int vram_n = vram_experts_for(layer);
    if (vram_n >= E) return nullptr;
    auto it = off_exp_.find(&t);
    if (it != off_exp_.end()) return it->second.ptrs.as<const uint8_t*>();
    const size_t ebytes = t.bytes / (size_t)E;
    const size_t vb = (size_t)vram_n * ebytes;
    const size_t hb = t.bytes - vb;
    // The experts that stay in VRAM are the most picked ones of this layer; their slot is their rank
    if (expert_order.hot_first.empty()) expert_order = ik_expert_order(m);
    const std::vector<int> no_order;
    inkling::ExpertSplit split = inkling::split_experts(
        layer < expert_order.hot_first.size() ? expert_order.hot_first[layer] : no_order, vram_n, E);
    const std::vector<int>& slot = split.vram_slot;
    IkOffloadExp ox;
    const auto* src = static_cast<const uint8_t*>(t.data);
    if (vb > 0) {
        ox.vram.alloc(vb);
        // One copy per expert, pageable source: the load runs once, and the host block below is the only pinned one
        for (int e = 0; e < E; ++e)
            if (slot[(size_t)e] >= 0)
                cuda_check(cudaMemcpy(ox.vram.as<uint8_t>() + (size_t)slot[(size_t)e] * ebytes,
                                      src + (size_t)e * ebytes, ebytes, cudaMemcpyHostToDevice),
                           "upload vram experts");
    }
    if (hb > 0) {
        ox.host.alloc_mapped(hb);
        host_exp_bytes += hb;
    }
    std::vector<const uint8_t*> htab((size_t)E);
    const uint8_t* vbase = ox.vram.as<uint8_t>();
    const uint8_t* hbase = ox.host.dev_as<uint8_t>();
    int host_slot = 0;
    for (int e = 0; e < E; ++e) {
        if (slot[(size_t)e] >= 0) {
            htab[(size_t)e] = vbase + (size_t)slot[(size_t)e] * ebytes;
            continue;
        }
        std::memcpy(ox.host.as<uint8_t>() + (size_t)host_slot * ebytes, src + (size_t)e * ebytes, ebytes);
        htab[(size_t)e] = hbase + (size_t)host_slot * ebytes;
        ++host_slot;
    }
    ox.split = std::move(split);
    m.gguf().drop(t);
    ox.ptrs.alloc((size_t)E * sizeof(const uint8_t*));
    cuda_check(cudaMemcpy(ox.ptrs.raw(), static_cast<const void*>(htab.data()), (size_t)E * sizeof(const uint8_t*),
                          cudaMemcpyHostToDevice),
               "upload expert ptr table");
    return off_exp_.emplace(&t, std::move(ox)).first->second.ptrs.as<const uint8_t*>();
}

size_t IkForward::host_bytes() const { return p_->host_exp_bytes; }

int IkForward::vram_experts() const {
    return p_->vram_experts < 0 ? (int)p_->h.n_expert : std::min(p_->vram_experts, (int)p_->h.n_expert);
}

void IkForward::set_feat_taps(std::vector<int64_t> taps) {
    ik_check_target_layers(taps, p_->h.n_visits());
    p_->feat_taps = std::move(taps);
    const size_t need = static_cast<size_t>(p_->max_pass) * p_->feat_taps.size() * p_->h.d * sizeof(float);
    if (p_->feat_buf.bytes() < need) {
        p_->invalidate_graphs();
        p_->feat_buf.alloc(need);
    }
    p_->feat_buf.zero(p_->st);
}

const float* IkForward::feat_dev() const { return p_->feat_buf.as<float>(); }
const void* IkForward::lm_head_buf() const { return &p_->raw(*p_->m.output()); }
uint32_t IkForward::lm_head_type() const { return p_->m.output()->type; }
void* IkForward::stream_raw() const { return p_->st; }

// Sizes every buffer for the widest pass, then runs one token eagerly: only after that a graph may be captured
void IkForward::Impl::warm_up() {
    const int wide = (int)std::min<int64_t>(max_pass, max_ctx);  // the KV cache holds max_ctx positions
    const std::vector<int32_t> toks((size_t)max_pass, 0);
    std::vector<float> lg((size_t)8 * h.vocab);
    // under TONA_CUDA_ALLOC_CHECK: the device memory each warm-up pass takes, and the FP8 copies of dense weights so
    // far
    const bool check = env::flag("TONA_CUDA_ALLOC_CHECK");
    auto free_now = [] {
        size_t f = 0, t = 0;
        (void)cudaMemGetInfo(&f, &t);
        return f;
    };
    size_t last = check ? free_now() : 0;
    auto note = [&](const char* what, int n) {
        if (!check) return;
        const size_t f = free_now();
        size_t fp8 = 0, rawb = 0, f32b = 0, bf16b = 0, scr = 0;
        // the granule loss bound per size class: round_up(size, 2 MiB) - size summed over every buffer
        constexpr size_t kGranule = size_t{2} << 20;
        size_t cls_n[3] = {}, cls_loss[3] = {};
        auto tally = [&](size_t bytes) {
            const int c = bytes < (size_t{1} << 20) ? 0 : bytes < kGranule ? 1 : 2;
            ++cls_n[c], cls_loss[c] += (kGranule - bytes % kGranule) % kGranule;
        };
        for (const auto& kv : fp8_w_) fp8 += kv.second.w8.bytes() + kv.second.sw.bytes();
        for (const auto& kv : fp8_w_) tally(kv.second.w8.bytes()), tally(kv.second.sw.bytes());
        for (const auto& kv : raw_) rawb += kv.second.bytes(), tally(kv.second.bytes());
        for (const auto& kv : f32_) f32b += kv.second.bytes(), tally(kv.second.bytes());
        for (const auto& kv : bf16_) bf16b += kv.second.bytes(), tally(kv.second.bytes());
        for (const auto& kv : scratch_) scr += kv.second.bytes(), tally(kv.second.bytes());
        std::fprintf(stderr,
                     "cuda inkling2: warm-up %s %d: %lld MiB taken, FP8 copies %zu MiB, uploaded tensors %zu MiB, F32 "
                     "copies %zu MiB, BF16 copies %zu MiB, scratch %zu MiB; granule loss bound (2 MiB): <1 MiB %zu "
                     "buffers %zu MiB, 1 to 2 MiB %zu buffers %zu MiB, >=2 MiB %zu buffers %zu MiB\n",
                     what, n, (long long)(last > f ? (last - f) >> 20 : 0), fp8 >> 20, rawb >> 20, f32b >> 20,
                     bf16b >> 20, scr >> 20, cls_n[0], cls_loss[0] >> 20, cls_n[1], cls_loss[1] >> 20, cls_n[2],
                     cls_loss[2] >> 20);
        last = f;
    };
    run(toks.data(), wide, std::min(8, wide), lg.data(), nullptr);
    note("wide pass", wide);
    reset();
    run(toks.data(), 8, 8, lg.data(), nullptr);  // the narrow passes allocate their buffers after the wide one
    note("verify pass", 8);
    reset();
    run(toks.data(), 1, 1, lg.data(), nullptr);
    note("decode pass", 1);
    reset();
    // The shapes the server sends and the buffers they need: a prefill chunk without logits, the narrow passes
    for (int n = 128; n <= wide; n *= 2) run(toks.data(), n, 0, lg.data(), nullptr), note("prefill chunk", n), reset();
    run(toks.data(), 8, 0, lg.data(), nullptr);
    note("short chunk", 8);
    reset();
    warmed = true;
}

// Captures the graphs of the shapes the server uses (decode, verify, prefill chunks), so a request captures none
void IkForward::Impl::warm_graphs() {
    const int wide = (int)std::min<int64_t>(max_pass, max_ctx);
    const std::vector<int32_t> toks((size_t)max_pass, 0);
    std::vector<float> lg((size_t)8 * h.vocab);
    // under TONA_CUDA_ALLOC_CHECK: the memory each captured graph takes (the plan counts graphs x this)
    const bool check = env::flag("TONA_CUDA_ALLOC_CHECK");
    auto free_now = [] {
        size_t f = 0, t = 0;
        (void)cudaMemGetInfo(&f, &t);
        return f;
    };
    size_t last = check ? free_now() : 0;
    int graphs = 0;
    std::string per_graph;
    for (int n = 1; n <= 8; ++n)
        for (int n_log : {0, n}) {
            if (n_log == 0 && n > 1) continue;  // a short tail of a prompt is rare: it runs without a graph
            run(toks.data(), n, n_log, lg.data(), nullptr);
            reset();
            run(toks.data(), n, n_log, lg.data(), nullptr);  // the first call captures, the second replays
            reset();
            ++graphs;
            if (!check) continue;
            const size_t f = free_now();
            per_graph += " " + std::to_string(last > f ? (last - f) >> 20 : 0);
            last = f;
        }
    if (check)
        std::fprintf(stderr, "cuda inkling2: %d graphs, MiB each in capture order:%s\n", graphs, per_graph.c_str());
    for (int n = 128; n <= wide; n *= 2) {
        run(toks.data(), n, 0, lg.data(), nullptr);
        reset();
    }
}

}  // namespace tona::cuda
