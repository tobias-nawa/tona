// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device ring of the experts that stay in host memory (ik_host_ring.h): which passes copy, the copy of each part
// and the pointer tables that point into the ring.
#include <cmath>
#include <cstdio>

#include "backends/cuda/models/inkling2/ik_impl.h"
#include "models/inkling/host_ring.h"

namespace tona::cuda {

namespace {
// One pass over a mapped host block with a grid that fills the card: how fast the GPU reads host memory directly, the
// way the GEMM does when it takes experts from the table of host pointers
__global__ void k_ring_probe_read(const uint4* p, size_t n, unsigned* sink) {
    unsigned x = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (x == 0x9e3779b9u) *sink = x;  // keeps the loads
}
}  // namespace

// The host-to-device rate of this card and slot, in bytes per second: one copy of a host block, timed by events
double IkForward::Impl::ring_link_rate() {
    for (const Inkling2Visit& v : sched) {
        const MoeWeights& w = m.layers()[v.layer].moe;
        if (host_expert_bytes(v.layer) == 0) continue;
        exp_ptrs(v.layer, *w.gate_exps);
        const PinnedBuf& host = off_exp_.at(w.gate_exps).host;
        DevBuf probe;
        probe.alloc(host.bytes());
        CudaEvent a(cudaEventDefault), b(cudaEventDefault);  // default events carry no timing
        for (int rep = 0; rep < 2; ++rep) {                  // the first copy warms the path
            cuda_check(cudaEventRecord(a.get(), st), "ring probe");
            cuda_check(cudaMemcpyAsync(probe.raw(), host.as<void>(), host.bytes(), cudaMemcpyHostToDevice, st),
                       "ring probe");
            cuda_check(cudaEventRecord(b.get(), st), "ring probe");
            cuda_check(cudaEventSynchronize(b.get()), "ring probe");
        }
        float ms = 0.f;
        cuda_check(cudaEventElapsedTime(&ms, a.get(), b.get()), "ring probe");
        return (double)host.bytes() / ((double)ms * 1e-3);
    }
    return 0.0;
}

// The rate at which the GPU reads a host block directly, bytes per second
double IkForward::Impl::ring_direct_rate() {
    for (const Inkling2Visit& v : sched) {
        const MoeWeights& w = m.layers()[v.layer].moe;
        if (host_expert_bytes(v.layer) == 0) continue;
        exp_ptrs(v.layer, *w.gate_exps);
        const PinnedBuf& host = off_exp_.at(w.gate_exps).host;
        DevBuf sink;
        sink.alloc(sizeof(unsigned));
        CudaEvent a(cudaEventDefault), b(cudaEventDefault);  // default events carry no timing
        const size_t n = host.bytes() / sizeof(uint4);
        int sms = 0;
        cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "ring probe");
        for (int rep = 0; rep < 2; ++rep) {
            cuda_check(cudaEventRecord(a.get(), st), "ring probe");
            k_ring_probe_read<<<8 * std::max(1, sms), 256, 0, st>>>(host.as<uint4>(), n, sink.as<unsigned>());
            cuda_check(cudaEventRecord(b.get(), st), "ring probe");
            cuda_check(cudaEventSynchronize(b.get()), "ring probe");
        }
        float ms = 0.f;
        cuda_check(cudaEventElapsedTime(&ms, a.get(), b.get()), "ring probe");
        return (double)(n * sizeof(uint4)) / ((double)ms * 1e-3);
    }
    return 0.0;
}

// Bytes of the experts of this layer that are not in VRAM: gate and down together
size_t IkForward::Impl::host_expert_bytes(uint32_t layer) const {
    const MoeWeights& w = m.layers()[layer].moe;
    const int E = (int)h.n_expert, missing = E - vram_experts_for(layer);
    if (missing <= 0 || !w.gate_exps || !w.down_exps) return 0;
    return (w.gate_exps->bytes / (size_t)E + w.down_exps->bytes / (size_t)E) * (size_t)missing;
}

// Sizes the slots and lists the parts of a pass: per visit with host experts, the gate parts, then the down parts
void IkForward::Impl::ring_plan() {
    const int E = (int)h.n_expert;
    int most_missing = 0;
    size_t eb = 0;
    for (const Inkling2Visit& v : sched) {
        const MoeWeights& w = m.layers()[v.layer].moe;
        if (host_expert_bytes(v.layer) == 0) continue;
        most_missing = std::max(most_missing, E - vram_experts_for(v.layer));
        eb = std::max({eb, w.gate_exps->bytes / (size_t)E, w.down_exps->bytes / (size_t)E});
    }
    ring.planned = true;
    if (most_missing == 0) return;
    size_t missing_bytes = 0, visits = 0;
    for (const Inkling2Visit& v : sched)
        missing_bytes += host_expert_bytes(v.layer), visits += host_expert_bytes(v.layer) > 0;
    const double link = ring_link_rate(), direct = ring_direct_rate();
    double mean_missing = 0.0;
    for (const Inkling2Visit& v : sched)
        mean_missing += host_expert_bytes(v.layer) > 0 ? E - vram_experts_for(v.layer) : 0;
    ring.min_tokens = tona::inkling::ring_min_tokens(mean_missing / (double)std::max<size_t>(1, visits), E,
                                                     (int)h.n_used, direct, link);
    // the plan reserved the bytes of its own number of parts: the ring is never coarser than that
    const int measured =
        link > 0 ? tona::inkling::ring_parts(tona::inkling::ring_copy_seconds((double)missing_bytes, link), visits) : 1;
    const int parts =
        (int)env::integer("TONA_IK_RING_PARTS", tona::inkling::ring_parts_used(measured, ring_parts_planned));
    ring.part_experts = tona::inkling::ring_part_experts(most_missing, parts);
    ring.first_unit.assign(sched.size(), -1);
    size_t tensors = 0, with_host = 0, covered = 0;
    for (size_t vi = 0; vi < sched.size(); ++vi) {
        const int vn = vram_experts_for(sched[vi].layer);
        if (host_expert_bytes(sched[vi].layer) == 0) continue;
        ring.first_unit[vi] = (int)ring.units.size();
        const MoeWeights& mw = m.layers()[sched[vi].layer].moe;
        for (bool down : {false, true}) {
            ++with_host;
            if (!ring_covers(down ? *mw.down_exps : *mw.gate_exps, down)) continue;  // the matvec reads these directly
            ++covered;
            for (int lo = 0; lo < E - vn; lo += (int)ring.part_experts) {  // places in the host block, not expert ids
                ring.units.push_back({(uint32_t)vi, down, lo, std::min(E - vn, lo + (int)ring.part_experts)});
                ++tensors;
            }
        }
    }
    for (DevBuf& s : ring.slot) s.alloc(ring.part_experts * eb);
    // one pointer per expert for every unit and slot it can meet
    ring.table_mem.alloc(tensors * 2 * (size_t)E * sizeof(const uint8_t*));
    ring.tables.clear(), ring.tables_used = 0;
    std::fprintf(stderr,
                 "ik host ring: link %.1f GB/s, direct read %.1f GB/s, from %d tokens, %d parts per layer: 2 slots of "
                 "%.1f MiB (%zu experts), %zu parts per "
                 "pass, tables %.0f KiB; covers %zu of %zu expert tensors with host experts\n",
                 link / 1e9, direct / 1e9, ring.min_tokens, parts, (double)ring.slot[0].bytes() / (1 << 20),
                 ring.part_experts, ring.units.size(), (double)ring.table_mem.bytes() / 1024, covered, with_host);
}

void IkForward::Impl::ring_begin_pass() {
    ring.on = false, ring.cur = -1;
    static const bool allowed = env::integer("TONA_IK_HOST_RING", 1) != 0;
    if (!allowed || !wide_pass) return;
    if (!ring.planned) {
        if (capturing) return;  // a graph is only captured after an eager pass has sized the ring
        ring_plan();
    }
    if (ring.units.empty() || nt < ring.min_tokens) return;
    cuda_check(cudaEventRecord(ring.fork.get(), st), "ring fork");
    cuda_check(cudaStreamWaitEvent(ring.copy.get(), ring.fork.get(), 0), "ring fork wait");
    for (CudaEvent& e : ring.freed) cuda_check(cudaEventRecord(e.get(), st), "ring free");
    ring.on = true;
    for (size_t u = 0; u < 2 && u < ring.units.size(); ++u) ring_queue_copy(u);
}

// Copies the part `unit` into its slot, after the compute that used that slot has finished
void IkForward::Impl::ring_queue_copy(size_t unit) {
    const IkRingUnit& u = ring.units[unit];
    const MoeWeights& w = m.layers()[sched[u.visit].layer].moe;
    const TensorInfo& t = u.down ? *w.down_exps : *w.gate_exps;
    exp_ptrs(sched[u.visit].layer, t);  // loads the tensor and its host block on first use
    const IkOffloadExp& ox = off_exp_.at(&t);
    const size_t eb = t.bytes / (size_t)h.n_expert;
    const int s = (int)(unit & 1);
    cudaStream_t cp = ring.copy.get();
    cuda_check(cudaStreamWaitEvent(cp, ring.freed[(size_t)s].get(), 0), "ring slot wait");
    cuda_check(cudaMemcpyAsync(ring.slot[(size_t)s].raw(), ox.host.as<uint8_t>() + (size_t)u.lo * eb,
                               (size_t)(u.hi - u.lo) * eb, cudaMemcpyHostToDevice, cp),
               "ring copy");
    cuda_check(cudaEventRecord(ring.copied[(size_t)s].get(), cp), "ring copied");
}

void IkForward::Impl::ring_before_visit(size_t vi) { ring.cur = ring.on ? ring.first_unit[vi] : -1; }

void IkForward::Impl::ring_end_pass() {
    if (!ring.on) return;
    cuda_check(cudaEventRecord(ring.join.get(), ring.copy.get()), "ring join");
    cuda_check(cudaStreamWaitEvent(st, ring.join.get(), 0), "ring join wait");
    ring.on = false, ring.cur = -1;
}

// The pointers of the experts of the part in slot s (their places in the host block are [u.lo, u.hi)); null for every
// other expert, so that the launch computes only these (ik_task_outside)
const uint8_t* const* IkForward::Impl::ring_table(const TensorInfo& t, const IkRingUnit& u, int slot) {
    const auto key = std::make_tuple(static_cast<const void*>(&t), u.lo, slot);
    auto it = ring.tables.find(key);
    if (it != ring.tables.end()) return ring.table_mem.as<const uint8_t*>() + it->second / sizeof(const uint8_t*);
    const IkOffloadExp& ox = off_exp_.at(&t);
    const std::vector<int64_t> off = inkling::ring_part_offsets(ox.split, u.lo, u.hi, (int64_t)(t.bytes / h.n_expert));
    std::vector<const uint8_t*> tab(off.size(), nullptr);
    for (size_t e = 0; e < off.size(); ++e)
        if (off[e] >= 0) tab[e] = ring.slot[(size_t)slot].as<uint8_t>() + off[e];
    return ring_store_table(key, tab);
}

// The pointers of the experts in VRAM (as in exp_ptrs), null for those in the host block
const uint8_t* const* IkForward::Impl::ring_resident_table(const TensorInfo& t, const IkRingUnit&) {
    const auto key = std::make_tuple(static_cast<const void*>(&t), -1, 0);
    auto it = ring.tables.find(key);
    if (it != ring.tables.end()) return ring.table_mem.as<const uint8_t*>() + it->second / sizeof(const uint8_t*);
    const IkOffloadExp& ox = off_exp_.at(&t);
    const std::vector<int64_t> off = inkling::resident_offsets(ox.split, (int64_t)(t.bytes / h.n_expert));
    std::vector<const uint8_t*> tab(off.size(), nullptr);
    for (size_t e = 0; e < off.size(); ++e)
        if (off[e] >= 0) tab[e] = ox.vram.as<uint8_t>() + off[e];
    return ring_store_table(key, tab);
}

const uint8_t* const* IkForward::Impl::ring_store_table(const std::tuple<const void*, int, int>& key,
                                                        const std::vector<const uint8_t*>& tab) {
    if (capturing) throw std::logic_error("IkForward: a ring table is built outside the graph capture");
    const size_t bytes = tab.size() * sizeof(const uint8_t*);
    if (ring.tables_used + bytes > ring.table_mem.bytes())
        throw std::logic_error("IkForward: ring table space used up");
    const size_t at = ring.tables[key] = ring.tables_used;
    ring.tables_used += bytes;
    cuda_check(cudaMemcpy(ring.table_mem.as<uint8_t>() + at, tab.data(), bytes, cudaMemcpyHostToDevice), "ring table");
    return ring.table_mem.as<const uint8_t*>() + at / sizeof(const uint8_t*);
}

// Whether the grouped GEMM computes this expert tensor in a wide pass (it skips the tiles of experts without a
// pointer); the matvec of the others has no such filter, so those tensors are read through the plain table
bool IkForward::Impl::ring_covers(const TensorInfo& t, bool down) const {
    const int d = (int)h.d, ff = (int)h.expert_ff;
    return ik_experts_use_gemm(t.type, down ? ff : d, down ? d : 2 * ff);
}

// The expert GEMM of one tensor: the resident experts first, then each part as it arrives. Without the ring (narrow
// passes, no host experts) one launch over the table as it is.
void IkForward::Impl::launch_experts_ringed(uint32_t type, kern::MatvecArgs a, const __half* xh, const TensorInfo& t,
                                            bool down) {
    if (!ring.on || ring.cur < 0 || !ring_covers(t, down)) return launch_experts(type, a, xh);
    a.exp_ptrs = ring_resident_table(t, ring.units[(size_t)ring.cur]);
    launch_experts(type, a, xh);
    for (size_t u = (size_t)ring.cur;
         u < ring.units.size() && ring.units[u].visit == ring.units[(size_t)ring.cur].visit; ++u) {
        if (ring.units[u].down != down) continue;
        const int s = (int)(u & 1);
        cuda_check(cudaStreamWaitEvent(st, ring.copied[(size_t)s].get(), 0), "ring wait");
        a.exp_ptrs = ring_table(t, ring.units[u], s);
        launch_experts(type, a, xh);
        cuda_check(cudaEventRecord(ring.freed[(size_t)s].get(), st), "ring free");
        if (u + 2 < ring.units.size()) ring_queue_copy(u + 2);
    }
}

}  // namespace tona::cuda
