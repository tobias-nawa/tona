// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for HIP inkling, DSpark, and mistral3 static kernel shape validation.
#include <stdexcept>

#include "backends/hip/models/ministral3/shape_check.h"
#include "backends/hip/runtime/inkling/shape_check.h"
#include "testing/test_support.h"

namespace {

template <class Fn>
bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

tona::Inkling2Hparams stock_inkling_hp() {
    tona::Inkling2Hparams h{};
    h.n_layer = 24;
    h.d = 2304;
    h.vocab = 201024;
    h.vocab_real = 200058;
    h.n_head = 24;
    h.n_head_kv = 8;
    h.head_dim = 128;
    h.conv = 4;
    h.rel = 16;
    h.n_expert = 128;
    h.n_used = 8;
    h.expert_ff = 1152;
    h.res_block = 6;
    h.loop_start = 6;
    h.loop_end = 18;
    h.loop_count = 3;
    h.gate_rank = 64;
    return h;
}

tona::gpu::inkling::DsparkShape stock_dspark() {
    tona::gpu::inkling::DsparkShape s{};
    s.n_layer = 3;
    s.n_targets = 4;
    s.d = 2304;
    s.target_d = 2304;
    s.ff = 4608;
    s.nh = 24;
    s.nkv = 8;
    s.hd = 128;
    s.rank = 128;
    s.markov_w1_rows = 201024;
    s.markov_w1_type = 30;
    s.vocab_real = 200058;
    return s;
}

tona::Mistral3Hparams stock_m3_hp() {
    tona::Mistral3Hparams h{};
    h.n_layer = 40;
    h.d = 5120;
    h.d_ff = 16384;
    h.n_head = 32;
    h.n_head_kv = 8;
    h.head_dim = 128;
    h.n_rot = 128;
    h.vocab = 131072;
    return h;
}

void test_hip_inkling_attn_shapes() {
    using tona::gpu::inkling::check_forward_shapes;
    const auto base = stock_inkling_hp();
    check_forward_shapes(base);

    auto h = base;
    h.d = 3072;
    check_forward_shapes(h);
    h.d = 3073;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));
    h.d = 0;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.vocab_real = h.vocab + 1;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.n_head = 25;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.head_dim = 64;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.conv = 9;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.rel = 33;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));
}

void test_hip_inkling_moe_loop_shapes() {
    using tona::gpu::inkling::check_forward_shapes;
    const auto base = stock_inkling_hp();

    auto h = base;
    h.n_expert = 129;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.n_used = 33;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.expert_ff = 0;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.res_block = 0;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.res_block = 1;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));

    h = base;
    h.loop_start = 20;
    EXPECT(throws_runtime([&] { check_forward_shapes(h); }));
}

void test_hip_dspark_shapes() {
    using tona::gpu::inkling::check_dspark_shapes;
    const auto base = stock_dspark();
    check_dspark_shapes(base);

    auto s = base;
    s.n_layer = 2;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.d = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.target_d = 1024;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.nkv = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.hd = 64;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.markov_w1_type = 0;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.rank = 257;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));

    s = base;
    s.markov_w1_rows = s.vocab_real - 1;
    EXPECT(throws_runtime([&] { check_dspark_shapes(s); }));
}

void test_hip_ministral3_shapes() {
    using tona::gpu::ministral3::m3_check_shapes;
    const auto base = stock_m3_hp();
    m3_check_shapes(base);

    auto h = base;
    h.d = 0;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

    h = base;
    h.n_head_kv = 0;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

    h = base;
    h.head_dim = 192;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

    h = base;
    h.n_rot = 258;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));

    h = base;
    h.n_rot = 63;
    EXPECT(throws_runtime([&] { m3_check_shapes(h); }));
}

}  // namespace

int main() {
    return tona::test::run("hip_shape_checks", [] {
        test_hip_inkling_attn_shapes();
        test_hip_inkling_moe_loop_shapes();
        test_hip_dspark_shapes();
        test_hip_ministral3_shapes();
    });
}
