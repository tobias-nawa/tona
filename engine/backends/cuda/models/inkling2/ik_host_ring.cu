// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device ring of the experts that stay in host memory (ik_host_ring.h): which passes copy, the copy of each visit
// and the pointer tables that point into the ring.
#include <cmath>

#include "backends/cuda/models/inkling2/ik_impl.h"

namespace tona::cuda {

namespace {
// Tokens from which a pass copies the missing experts of every layer: from there a pass picks at least half of the
// experts of a layer (1 - (1 - 1/E)^(n_used * tokens) >= 1/2), so copying all of them moves at most twice the bytes
// that the picks need, once, in large blocks, instead of reading each tile's expert again over the link
int ring_min_tokens(int n_expert, int n_used) {
    return (int)std::ceil(std::log(2.0) / ((double)n_used * std::log((double)n_expert / (n_expert - 1))));
}
}  // namespace

// Bytes of the experts of this layer that are not in VRAM: gate and down together
size_t IkForward::Impl::host_expert_bytes(uint32_t layer) const {
    const MoeWeights& w = m.layers()[layer].moe;
    const int E = (int)h.n_expert, missing = E - vram_experts_for(layer);
    if (missing <= 0 || !w.gate_exps || !w.down_exps) return 0;
    return (w.gate_exps->bytes / (size_t)E + w.down_exps->bytes / (size_t)E) * (size_t)missing;
}

void IkForward::Impl::ring_begin_pass() {
    ring.on = false, ring.cur = -1;
    static const bool allowed = env::integer("TONA_IK_HOST_RING", 1) != 0;
    if (!allowed || !wide_pass || nt < ring_min_tokens((int)h.n_expert, (int)h.n_used)) return;
    size_t need = 0;
    for (const Inkling2Visit& v : sched) need = std::max(need, host_expert_bytes(v.layer));
    if (need == 0) return;
    if (ring.slot[0].bytes() < need) {
        if (capturing) return;  // a graph is only captured after an eager pass has sized the ring
        for (DevBuf& s : ring.slot) s.alloc(need);
    }
    cuda_check(cudaEventRecord(ring.fork.get(), st), "ring fork");
    cuda_check(cudaStreamWaitEvent(ring.copy.get(), ring.fork.get(), 0), "ring fork wait");
    for (CudaEvent& e : ring.freed) cuda_check(cudaEventRecord(e.get(), st), "ring free");
    ring.slot_of.assign(sched.size(), -1), ring.seq = 0, ring.on = true;
    ring_queue_from(0);
}

// Copies the host experts of visit vi into the next slot, after the compute that used that slot has finished
void IkForward::Impl::ring_queue_copy(size_t vi) {
    const MoeWeights& w = m.layers()[sched[vi].layer].moe;
    exp_ptrs(sched[vi].layer, *w.gate_exps);  // loads the tensors and the host blocks on first use
    exp_ptrs(sched[vi].layer, *w.down_exps);
    const IkOffloadExp& g = off_exp_.at(w.gate_exps);
    const IkOffloadExp& d = off_exp_.at(w.down_exps);
    const int s = ring.seq++ & 1;
    cudaStream_t cp = ring.copy.get();
    cuda_check(cudaStreamWaitEvent(cp, ring.freed[(size_t)s].get(), 0), "ring slot wait");
    uint8_t* dst = ring.slot[(size_t)s].as<uint8_t>();
    cuda_check(cudaMemcpyAsync(dst, g.host.as<void>(), g.host.bytes(), cudaMemcpyHostToDevice, cp), "ring gate");
    cuda_check(cudaMemcpyAsync(dst + g.host.bytes(), d.host.as<void>(), d.host.bytes(), cudaMemcpyHostToDevice, cp),
               "ring down");
    cuda_check(cudaEventRecord(ring.copied[(size_t)s].get(), cp), "ring copied");
    ring.slot_of[vi] = s;
}

// Queues the copy of the first visit from vi on that has host experts and no copy yet
void IkForward::Impl::ring_queue_from(size_t vi) {
    for (; vi < sched.size(); ++vi)
        if (host_expert_bytes(sched[vi].layer) > 0) {
            if (ring.slot_of[vi] < 0) ring_queue_copy(vi);
            return;
        }
}

void IkForward::Impl::ring_before_visit(size_t vi) {
    if (!ring.on) return;
    ring.cur = -1;
    if (host_expert_bytes(sched[vi].layer) == 0) return;
    if (ring.slot_of[vi] < 0) ring_queue_copy(vi);
    ring_queue_from(vi + 1);  // the next visit's copy runs while this one computes
    ring.cur = ring.slot_of[vi];
    cuda_check(cudaStreamWaitEvent(st, ring.copied[(size_t)ring.cur].get(), 0), "ring wait");
}

void IkForward::Impl::ring_after_experts() {
    if (ring.on && ring.cur >= 0) cuda_check(cudaEventRecord(ring.freed[(size_t)ring.cur].get(), st), "ring free");
}

void IkForward::Impl::ring_end_pass() {
    if (!ring.on) return;
    cuda_check(cudaEventRecord(ring.join.get(), ring.copy.get()), "ring join");
    cuda_check(cudaStreamWaitEvent(st, ring.join.get(), 0), "ring join wait");
    ring.on = false, ring.cur = -1;
}

// The pointers of all experts of a tensor for the visit in flight: the resident ones as in exp_ptrs, the others in the
// ring slot (gate first, then down)
const uint8_t* const* IkForward::Impl::expert_table(uint32_t layer, const TensorInfo& t, bool down) {
    if (!ring.on || ring.cur < 0) return exp_ptrs(layer, t);
    const auto key = std::make_pair(static_cast<const void*>(&t), ring.cur);
    auto it = ring.tables.find(key);
    if (it != ring.tables.end()) return it->second.as<const uint8_t*>();
    if (capturing) throw std::logic_error("IkForward: a ring table is built outside the graph capture");
    const MoeWeights& w = m.layers()[layer].moe;
    const IkOffloadExp& ox = off_exp_.at(&t);
    const int E = (int)h.n_expert, vn = vram_experts_for(layer);
    const size_t eb = t.bytes / (size_t)E, off = down ? off_exp_.at(w.gate_exps).host.bytes() : 0;
    std::vector<const uint8_t*> tab((size_t)E);
    for (int e = 0; e < vn; ++e) tab[(size_t)e] = ox.vram.as<uint8_t>() + (size_t)e * eb;
    for (int e = vn; e < E; ++e)
        tab[(size_t)e] = ring.slot[(size_t)ring.cur].as<uint8_t>() + off + (size_t)(e - vn) * eb;
    DevBuf& dev = ring.tables[key];
    dev.alloc((size_t)E * sizeof(const uint8_t*));
    cuda_check(cudaMemcpy(dev.raw(), tab.data(), (size_t)E * sizeof(const uint8_t*), cudaMemcpyHostToDevice),
               "ring table");
    return dev.as<const uint8_t*>();
}

}  // namespace tona::cuda
