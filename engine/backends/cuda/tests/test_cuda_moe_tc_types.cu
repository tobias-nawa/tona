// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The grouped tensor-core expert call reads the quant types of the layer it runs for, in the resident and the staged
// route. Two layers with different types (Q4_K/Q6_K and Q8_0): taking the types of layer 0 for layer 1 decoded the
// experts with the wrong kernel (#87). Needs no device and no model file.
#include <cstdio>

#include "backends/cuda/gemm/grouped_experts.h"
#include "backends/cuda/gemm/moe_tc_weights.h"

namespace {

using namespace tona::cuda;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

DevMoe layer(uint32_t gate, uint32_t up, uint32_t down, uint8_t* base) {
    DevMoe m;
    for (DevMat* x : {&m.gate_exps, &m.up_exps, &m.down_exps}) {
        x->ext_ptr = base;
        x->row_bytes = 144;
        x->exp_bytes = 1024;
    }
    m.gate_exps.type = gate;
    m.up_exps.type = up;
    m.down_exps.type = down;
    return m;
}

}  // namespace

int main() {
    uint8_t arena[16] = {};
    const DevMoe l0 = layer(12, 12, 14, arena);
    const DevMoe l1 = layer(8, 8, 8, arena);
    for (const DevMoe* m : {&l0, &l1}) {
        const TcWeights r = tc_weights_resident(*m);
        expect(r.type_g == m->gate_exps.type && r.type_u == m->up_exps.type && r.type_d == m->down_exps.type,
               "resident types follow the layer");
        const TcWeights s = tc_weights_staged(*m, arena, 4096, 1024, 2048);
        expect(s.type_g == m->gate_exps.type && s.type_u == m->up_exps.type && s.type_d == m->down_exps.type,
               "staged types follow the layer");
        expect(s.eb_g == 4096 && s.up == arena + 1024 && s.down == arena + 2048, "staged strides and offsets");
    }
    const TcWeights a = tc_weights_staged(l0, arena, 4096, 1024, 2048);
    const TcWeights b = tc_weights_staged(l1, arena, 4096, 1024, 2048);
    expect(a.type_d != b.type_d, "two layers keep their own down type");
    const GxWeights same_gu{arena, arena, arena, 500, 500 * 512, 500, 500 * 2560, 19, 19, 500, 500 * 512, 19};
    const GxWeights diff_gu{arena, arena, arena, 500, 500 * 512, 660, 660 * 2560, 19, 16, 660, 660 * 512, 16};
    const GxWeights f32_up{arena, arena, arena, 500, 500 * 512, 500, 500 * 2560, 19, 19, 10240, 10240 * 512, 0};
    expect(!gx_mixed_up(same_gu), "equal gate/up stays on fused path");
    expect(gx_mixed_up(diff_gu), "different gate/up selects mixed path");
    expect(GroupedExperts::supported(diff_gu, {2560, 512, 2560}), "mixed IQ1_S/IQ2_XXS supported");
    expect(gx_mixed_up(f32_up), "explicit F32 up selects mixed path");
    expect(!GroupedExperts::supported(f32_up, {2560, 512, 2560}), "F32 up rejected by GroupedExperts");
    if (failures == 0) std::printf("moe tc types: ok\n");
    return failures == 0 ? 0 : 1;
}
