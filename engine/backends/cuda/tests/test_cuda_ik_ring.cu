// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The grouped expert GEMM of Inkling through the device ring of the host experts, against the same GEMM over one table
// of all experts: the experts in VRAM are a random permutation of the ids (the most picked ones, not [0, n)), the host
// block holds the others in index order, the parts are copied into a slot and each part runs with a table that has
// pointers only for its own experts. Every row of every pair must come out with the same bits. Types of the expert
// tensors of the Inkling GGUF files (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, Q2_0). Needs the GPU, no
// model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/ik_gemm.h"
#include "gguf/quant.h"
#include "models/inkling/host_ring_split.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(5);

struct TypeInfo {
    uint32_t type;
    const char* name;
    int block_bytes;
    int scale_offset;  // the fp16 scale field of a block
};

const TypeInfo kTypes[] = {{16, "IQ2_XXS", 66, 0}, {17, "IQ2_XS", 74, 0}, {18, "IQ3_XXS", 98, 0}, {19, "IQ1_S", 50, 0},
                           {20, "IQ4_NL", 18, 0},  {21, "IQ3_S", 110, 0}, {22, "IQ2_S", 82, 0},   {42, "Q2_0", 18, 0}};

std::vector<uint8_t> random_rows(const TypeInfo& ti, int64_t rows, int k) {
    std::vector<uint8_t> w((size_t)(tona::type_row_bytes(ti.type, k) * rows));
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> d(0.001f, 0.02f);
    for (auto& v : w) v = (uint8_t)byte(rng);
    for (size_t b = 0; b * ti.block_bytes < w.size(); ++b) {
        const __half h = __float2half(d(rng));
        std::memcpy(&w[b * ti.block_bytes + ti.scale_offset], &h, 2);
    }
    return w;
}

template <class T>
DevBuf upload(const T* p, size_t n) {
    DevBuf b(std::max<size_t>(n * sizeof(T), 4));
    cuda_check(cudaMemcpy(b.raw(), p, n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return b;
}

constexpr int kExperts = 16, kVram = 6, kRows = 96, kK = 1024, kTokens = 40, kUsed = 3, kPart = 3, kBm = 32;

struct Run {
    const TypeInfo& ti;
    DevBuf dx, dids, dpairs, dtasks, dn, dy;
    IkGemmArgs a{};
    explicit Run(const TypeInfo& t) : ti(t) {}
};

// One launch of the grouped GEMM over `table` into the rows of y that its experts own
void launch(Run& r, const uint8_t* const* table) {
    r.a.exp_ptrs = table;
    ik_gemm_launch<kBm, 64>(r.ti.type, r.a, r.a.n_tasks, nullptr);
}

int check_type(const TypeInfo& ti) {
    const int64_t eb = tona::type_row_bytes(ti.type, kK) * kRows;
    const auto weights = random_rows(ti, (int64_t)kRows * kExperts, kK);
    std::vector<int> hot(kExperts);
    std::iota(hot.begin(), hot.end(), 0);
    std::shuffle(hot.begin(), hot.end(), rng);
    const tona::inkling::ExpertSplit split = tona::inkling::split_experts(hot, kVram, kExperts);
    // the VRAM block by rank, the host block by place in it
    std::vector<uint8_t> vram((size_t)(kVram * eb)), host((size_t)((kExperts - kVram) * eb));
    for (int e = 0; e < kExperts; ++e) {
        const uint8_t* src = &weights[(size_t)(e * eb)];
        if (split.vram_slot[(size_t)e] >= 0)
            std::memcpy(&vram[(size_t)(split.vram_slot[(size_t)e] * eb)], src, (size_t)eb);
    }
    for (size_t r = 0; r < split.host_ids.size(); ++r)
        std::memcpy(&host[r * (size_t)eb], &weights[(size_t)(split.host_ids[r] * eb)], (size_t)eb);
    DevBuf dvram = upload(vram.data(), vram.size()), dhost = upload(host.data(), host.size());
    DevBuf dslot((size_t)(kPart * eb));

    Run run(ti);
    std::vector<__half> xh((size_t)kTokens * kK);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : xh) v = __float2half(nd(rng));
    const int np = kTokens * kUsed;
    std::vector<int> ids((size_t)np);
    for (int p = 0; p < np; ++p) ids[(size_t)p] = (p / kUsed * 5 + p % kUsed * 7 + p / 3) % kExperts;
    run.dx = upload(xh.data(), xh.size()), run.dids = upload(ids.data(), ids.size());
    run.dpairs = DevBuf((size_t)np * 4), run.dn = DevBuf(4);
    run.dtasks = DevBuf((size_t)(np / kBm + kExperts + 2) * sizeof(IkGemmTask));
    run.dy = DevBuf((size_t)np * kRows * 4);
    k_ik_group<kBm><<<1, 256>>>(run.dids.as<int>(), np, kExperts, run.dpairs.as<int32_t>(), run.dtasks.as<IkGemmTask>(),
                                run.dn.as<int>());
    IkGemmArgs& a = run.a;
    a.xh = run.dx.as<__half>(), a.pairs = run.dpairs.as<int32_t>(), a.tasks = run.dtasks.as<IkGemmTask>();
    a.n_tasks_dev = run.dn.as<int>(), a.y = run.dy.as<float>(), a.k = kK, a.out_rows = kRows, a.x_div = kUsed;
    a.row_bytes = tona::type_row_bytes(ti.type, kK), a.exp_bytes = eb, a.n_tasks = np / kBm + kExperts;

    auto table = [&](const std::vector<int64_t>& off, const uint8_t* base) {
        std::vector<const uint8_t*> t(off.size(), nullptr);
        for (size_t e = 0; e < off.size(); ++e)
            if (off[e] >= 0) t[e] = base + off[e];
        return upload(t.data(), t.size());
    };
    // the reference: one table of all experts, the VRAM ones at their rank and the host ones at their place
    const std::vector<int64_t> res = tona::inkling::resident_offsets(split, eb);
    std::vector<const uint8_t*> all(kExperts);
    for (size_t r = 0; r < split.host_ids.size(); ++r)
        all[(size_t)split.host_ids[r]] = dhost.as<uint8_t>() + r * (size_t)eb;
    for (int e = 0; e < kExperts; ++e)
        if (res[(size_t)e] >= 0) all[(size_t)e] = dvram.as<uint8_t>() + res[(size_t)e];
    DevBuf dall = upload(all.data(), all.size());
    cuda_check(cudaMemset(run.dy.raw(), 0xFF, run.dy.bytes()), "poison");
    launch(run, dall.as<const uint8_t*>());
    cuda_check(cudaDeviceSynchronize(), "reference");
    std::vector<float> ref((size_t)np * kRows), got(ref.size());
    cuda_check(cudaMemcpy(ref.data(), run.dy.raw(), ref.size() * 4, cudaMemcpyDeviceToHost), "ref");

    // the ring: the resident table, then each part copied into the slot, with a table for its experts only
    cuda_check(cudaMemset(run.dy.raw(), 0xFF, run.dy.bytes()), "poison");
    DevBuf dres = table(res, dvram.as<uint8_t>());
    launch(run, dres.as<const uint8_t*>());
    const int missing = kExperts - kVram;
    for (int lo = 0; lo < missing; lo += kPart) {
        const int hi = std::min(missing, lo + kPart);
        cuda_check(
            cudaMemcpy(dslot.raw(), host.data() + (size_t)(lo * eb), (size_t)((hi - lo) * eb), cudaMemcpyHostToDevice),
            "part");
        DevBuf dpart = table(tona::inkling::ring_part_offsets(split, lo, hi, eb), dslot.as<uint8_t>());
        launch(run, dpart.as<const uint8_t*>());
        cuda_check(cudaDeviceSynchronize(), "part");
    }
    cuda_check(cudaMemcpy(got.data(), run.dy.raw(), got.size() * 4, cudaMemcpyDeviceToHost), "got");
    const bool same = std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0;
    std::printf("%s: ring parts of %d experts, %d of %d in VRAM (random order), %s\n", ti.name, kPart, kVram, kExperts,
                same ? "bit-equal" : "DIFFERENT");
    return same ? 0 : 1;
}

}  // namespace

int main() {
    int fails = 0;
    for (const TypeInfo& ti : kTypes) fails += check_type(ti);
    std::printf(fails ? "test_cuda_ik_ring: %d FAILED\n" : "test_cuda_ik_ring: ok\n", fails);
    return fails ? 1 : 0;
}
