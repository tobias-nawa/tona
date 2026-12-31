// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The planes of the saved KV rows per model: the bytes of one row of every plane add up to the row of the whole stash,
// no plane has width zero (a checkpoint file refuses it), and the order is K then V of every layer (no GPU needed).
#include <cstdint>
#include <numeric>
#include <vector>

#include "backends/cuda/kv/kv_layout_widths.h"
#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "models/inkling/kv_format.h"
#include "models/ministral3/kv_format.h"
#include "testing/test_support.h"

namespace {

using tona::cuda::kv_layer_widths;
using tona::cuda::kv_uniform_widths;

size_t total(const std::vector<size_t>& w) { return std::accumulate(w.begin(), w.end(), size_t{0}); }

bool no_zero(const std::vector<size_t>& w) {
    for (const size_t x : w)
        if (x == 0) return false;
    return true;
}

void test_ministral_all_formats() {
    tona::Mistral3Hparams h;
    h.n_layer = 40, h.n_head_kv = 8, h.head_dim = 128;
    for (const auto f : {tona::kv8::StateFormat::F16, tona::kv8::StateFormat::Int8, tona::kv8::StateFormat::Int4,
                         tona::kv8::StateFormat::K8V4}) {
        const bool one = tona::kv8::is_quantized(f);
        const auto w = kv_uniform_widths(h.n_layer, one, static_cast<size_t>(tona::ministral3::layer_row_bytes(h, f)));
        EXPECT(w.size() == (one ? h.n_layer : 2u * h.n_layer));
        EXPECT(no_zero(w));
        EXPECT(total(w) == static_cast<size_t>(tona::ministral3::kv_bytes_per_position(h, f)));
    }
}

void test_inkling_global_visits_and_drafter() {
    tona::Inkling2Hparams h;
    h.n_head_kv = 8, h.head_dim = 128;
    constexpr size_t kVisits = 5;
    for (const auto f : {tona::kv8::StateFormat::F16, tona::kv8::StateFormat::Int8, tona::kv8::StateFormat::Int4}) {
        const bool one = tona::kv8::is_quantized(f);
        const auto w = kv_uniform_widths(kVisits, one, static_cast<size_t>(tona::inkling::visit_row_bytes(h, f)));
        EXPECT(no_zero(w) && total(w) == kVisits * static_cast<size_t>(tona::inkling::visit_row_bytes(h, f)));
    }
    // The drafter: K and V of every layer that holds the whole context, F16, behind the planes of the target
    const auto d =
        kv_layer_widths(3, [](size_t) { return size_t{2} * 64 * 2; }, [](size_t) { return size_t{2} * 64 * 2; });
    EXPECT(d.size() == 6 && total(d) == size_t{3} * 2 * (size_t{2} * 64 * 2));
}

void test_a_tensor_without_bytes_has_no_plane() {
    const auto w = kv_layer_widths(4, [](size_t i) { return 100 + i; }, [](size_t) { return size_t{0}; });
    EXPECT(w.size() == 4 && w[0] == 100 && w[3] == 103);
    const auto m = kv_layer_widths(2, [](size_t) { return size_t{8}; }, [](size_t) { return size_t{4}; });
    EXPECT(m.size() == 4 && m[0] == 8 && m[1] == 4 && m[2] == 8 && m[3] == 4);
}

void test_ornith_and_coder_layouts() {
    tona::cuda::SeqLayout o;
    o.n_attn = 10, o.kv_half_one = 512;
    auto w = tona::cuda::kv_widths(o);
    EXPECT(w.size() == 20 && total(w) == o.kv_row() && no_zero(w));
    o.kv_row8 = 264;  // int8 rows: one plane per layer, K holds the whole row
    w = tona::cuda::kv_widths(o);
    EXPECT(w.size() == 10 && total(w) == o.kv_row() && no_zero(w));
    tona::cuda::Q4SeqLayout q;
    q.n_qsa = 7, q.kv_half_one = 1024;
    w = tona::cuda::kv_widths(q);
    EXPECT(w.size() == 14 && total(w) == q.kv_row() && no_zero(w));
    q.kv_row8 = 520;
    w = tona::cuda::kv_widths(q);
    EXPECT(w.size() == 7 && total(w) == q.kv_row() && no_zero(w));
}

void test_bolt_layers_differ_in_width() {
    tona::cuda::NhSeqLayout n;
    n.n_attn = 3, n.kv_k_cell = {100, 200, 300}, n.kv_v_cell = {100, 200, 300};
    n.kv_row_bytes = 1200;
    auto w = tona::cuda::kv_widths(n);
    EXPECT(w.size() == 6 && w[2] == 200 && total(w) == n.kv_row_bytes);
    n.kv_v_cell = {0, 0, 0};
    n.kv_k_cell = {400, 400, 400};
    n.kv_row_bytes = 1200;
    w = tona::cuda::kv_widths(n);
    EXPECT(w.size() == 3 && total(w) == n.kv_row_bytes);
}

void test_bienenelfe_one_plane_per_owning_layer() {
    tona::cuda::kolibri::KolibriSeqLayout k;
    k.n_kv_own = 4, k.kv_own_row = size_t{2} * 8 * 72, k.kv_row_bytes = 4 * k.kv_own_row;
    const auto w = tona::cuda::kolibri::kv_widths(k);
    EXPECT(w.size() == 4 && total(w) == k.kv_row_bytes && no_zero(w));
}

}  // namespace

int main() {
    test_ornith_and_coder_layouts();
    test_bolt_layers_differ_in_width();
    test_bienenelfe_one_plane_per_owning_layer();
    test_ministral_all_formats();
    test_inkling_global_visits_and_drafter();
    test_a_tensor_without_bytes_has_no_plane();
    return tona::test::finish("cuda_kv_plane_widths");
}
