// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Kolibri 1.1 HIP primitives:
//   1. kolibri::nvfp4_pack_head / nvfp4_read_val / nvfp4_dot128 against tona::ref::nvfp4_round (bit-exact)
//   2. backend::ExpertRoute with Gate::SigmoidRaw (raw-logit + bias selection, unrenormalized sigmoid weights)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "backends/hip/models/kolibri1/nvfp4_dev.h"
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

}  // namespace

int main() {
    test_nvfp4_pack_matches_ref();
    test_sigmoid_raw_routing();
    return fails ? 1 : 0;
}
