// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Kolibri 1.1 HIP primitives:
//   1. kolibri::nvfp4_pack_head / nvfp4_read_val / nvfp4_dot128 against tona::ref::nvfp4_round (bit-exact)
//   2. backend::ExpertRoute with Gate::SigmoidRaw (raw-logit + bias selection, unrenormalized sigmoid weights)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "backends/hip/models/kolibri1/nvfp4_dev.h"
#include "backends/hip/models/kolibri1/pool_mask_table.h"
#include "core/experts/expert_route.h"
#include "models/ref/ref_ops.h"

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("failed: %s\n", what);
        fails++;
    }
}

void test_nvfp4_pack_matches_ref() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> a(128), b(128);
    // Cover tie-to-even midpoints, zero, negative values, and saturation in block 0
    const float edge[16] = {0.0f, -0.0f, 0.25f,  0.75f,  1.25f, 1.75f, 2.5f,   3.5f,
                            5.0f, 6.0f,  -0.25f, -1.75f, -3.5f, -6.0f, 100.0f, -100.0f};
    for (int i = 0; i < 16; i++) a[i] = edge[i];
    for (int i = 16; i < 128; i++) a[i] = dist(rng);
    for (int i = 0; i < 128; i++) b[i] = dist(rng);

    std::vector<float> ra = a, rb = b;
    tona::ref::nvfp4_round(ra.data(), 128);
    tona::ref::nvfp4_round(rb.data(), 128);

    uint8_t pa[tona::gpu::kolibri::kNvfp4HeadBytes]{};
    uint8_t pb[tona::gpu::kolibri::kNvfp4HeadBytes]{};
    tona::gpu::kolibri::nvfp4_pack_head(a.data(), pa);
    tona::gpu::kolibri::nvfp4_pack_head(b.data(), pb);

    bool exact = true;
    for (int i = 0; i < 128; i++) {
        const float got = tona::gpu::kolibri::nvfp4_read_val(pa, i);
        if (std::fabs(got - ra[i]) > 1e-6f) exact = false;
    }
    check(exact, "nvfp4_pack_head/read_val matches ref::nvfp4_round");

    double ref_dot = 0.0;
    for (int i = 0; i < 128; i++) ref_dot += (double)ra[i] * rb[i];
    const float got_dot = tona::gpu::kolibri::nvfp4_dot128(pa, pb);
    check(std::fabs(got_dot - (float)ref_dot) <= 1e-4f * std::max(1.0f, std::fabs((float)ref_dot)),
          "nvfp4_dot128 matches ref dot product");
}

void test_sigmoid_raw_routing() {
    using namespace tona::backend;
    constexpr int E = 16, K = 4, U = 16;
    const float logits[E] = {-2.0f, 0.5f, 1.2f, -0.3f, 0.5f, 2.0f, -1.0f, 0.1f,
                             0.0f,  0.8f, 0.8f, -0.5f, 1.5f, 0.2f, -3.0f, 0.9f};
    const float bias[E] = {5.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f,
                           0.0f, 0.1f, 0.1f, 0.0f, 0.0f, 0.0f,  0.0f, 0.0f};
    // Raw logit + bias: e=0 has -2+5=3.0 (rank 0!), e=12 has 1.5 (rank 1), e=2 has 1.2 (rank 2), e=5 has 1.0 (rank 3)
    const RoutePolicy pol{Gate::SigmoidRaw, 1.0f, bias};
    ExpertRoute route({E, K, 1, U, pol});
    const int bad = route.rank_token(0, logits, [](int) { return true; });
    check(bad == 0, "no bad logits");
    float ew[U] = {};
    uint32_t umask[U] = {};
    route.build_union(ew, umask);
    const auto& uni = route.uni();
    check(uni.size() == (size_t)K, "selected K experts");
    check(uni[0] == 0 && uni[1] == 12 && uni[2] == 2 && uni[3] == 5, "raw logit + bias ranking");
    // Weights must be unrenormalized sigmoid(logits[e])
    bool w_ok = true;
    for (int k = 0; k < K; k++) {
        const float expected = sigmoid_route::score(logits[uni[k]]);
        if (std::fabs(ew[k] - expected) > 1e-6f) w_ok = false;
    }
    check(w_ok, "unrenormalized sigmoid weights match");
}

struct FakePoolAlloc {
    int syncs = 0;
    int allocs = 0;
    int frees = 0;
    bool fail_alloc = false;

    void sync() { ++syncs; }
    uint8_t* alloc(size_t bytes) {
        if (fail_alloc) throw std::runtime_error("simulated OOM");
        ++allocs;
        return new uint8_t[bytes]();
    }
    void release(uint8_t* p) {
        ++frees;
        delete[] p;
    }
    uint8_t* ensure(tona::gpu::SlotPoolMaskTable& table, int slot, size_t bytes) {
        return table.ensure(
            slot, bytes, [this]() { sync(); }, [this](size_t n) { return alloc(n); },
            [this](uint8_t* p) { release(p); });
    }
};

void test_pool_mask_table_slot_isolation() {
    tona::gpu::SlotPoolMaskTable table;
    FakePoolAlloc a;

    // Slot 0 writes its Stage-1 pool mask before yielding mid-prefill.
    uint8_t* s0 = a.ensure(table, 0, 256);
    check(s0 != nullptr, "slot 0 allocated");
    check(table.slot_count() == 1 && table.bytes_for(0) == 256, "slot 0 size tracked");
    std::memset(s0, 0xA5, 256);

    // During slot 0's yield, slot 1 runs a larger prefill and grows its own pool mask twice.
    uint8_t* s1_small = a.ensure(table, 1, 128);
    check(s1_small != nullptr && s1_small != s0, "slot 1 isolated buffer");
    check(table.slot_count() == 2, "slot 1 tracked");
    std::memset(s1_small, 0x5A, 128);
    uint8_t* s1_big = a.ensure(table, 1, 512);
    check(s1_big != nullptr && s1_big != s0, "slot 1 grown isolated buffer");
    check(a.syncs == 1 && a.frees == 1, "slot 1 grew without freeing slot 0");
    std::memset(s1_big, 0x3C, 512);

    // Slot 0 resumes: same pointer, untouched contents, no extra sync or alloc.
    uint8_t* s0_resume = a.ensure(table, 0, 256);
    check(s0_resume == s0, "slot 0 pointer reused after yield");
    check(a.syncs == 1 && a.allocs == 3 && a.frees == 1, "no extra sync or alloc on resume");
    bool s0_intact = true;
    for (size_t i = 0; i < 256; ++i) s0_intact = s0_intact && (s0_resume[i] == 0xA5);
    check(s0_intact, "slot 0 pool_mask bytes survived slot 1 activity");

    table.clear();
    check(table.slot_count() == 0 && a.frees == a.allocs, "clear frees all slot pool_mask buffers");
}

void test_pool_mask_table_oom_and_bounds() {
    tona::gpu::SlotPoolMaskTable table;
    FakePoolAlloc a;

    (void)a.ensure(table, 0, 256);
    (void)a.ensure(table, 1, 128);

    // Failed growth on slot 1 leaves slot 1 clean (0 bytes) while preserving slot 0.
    a.fail_alloc = true;
    bool caught_oom = false;
    try {
        (void)a.ensure(table, 1, 1024);
    } catch (const std::runtime_error&) {
        caught_oom = true;
    }
    a.fail_alloc = false;
    check(caught_oom, "OOM throws runtime_error");
    check(table.bytes_for(1) == 0 && table.bytes_for(0) == 256, "OOM on slot 1 preserves slot 0");

    // Edge cases: negative slot throws, bytes == 0 returns nullptr, out-of-range bytes_for returns 0.
    bool caught_neg = false;
    try {
        (void)a.ensure(table, -1, 64);
    } catch (const std::out_of_range&) {
        caught_neg = true;
    }
    check(caught_neg, "negative slot throws out_of_range");
    check(a.ensure(table, 0, 0) == nullptr, "zero bytes returns nullptr");
    check(table.bytes_for(-1) == 0 && table.bytes_for(99) == 0, "out-of-range bytes_for returns 0");

    table.clear();
    check(a.frees == a.allocs, "all buffers freed");
}

}  // namespace

int main() {
    try {
        test_nvfp4_pack_matches_ref();
        test_sigmoid_raw_routing();
        test_pool_mask_table_slot_isolation();
        test_pool_mask_table_oom_and_bounds();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_kolibri_ops: unexpected exception: %s\n", e.what());
        return 1;
    }
    return fails ? 1 : 0;
}
