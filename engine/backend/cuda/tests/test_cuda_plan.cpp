// Host-side unit tests for CUDA backend planning helpers (no GPU or CUDA toolkit required).
#include <cstdint>
#include <set>
#include <string>

#include "backend/cuda/plan.h"
#include "tests/test_support.h"

namespace {

using tona::Qwen35Hparams;
using tona::WeightPlan;
using namespace tona::cuda;

Qwen35Hparams ornith_hp() {
    Qwen35Hparams h;
    h.n_layer = 40;
    h.d = 2048;
    h.full_attn_interval = 4;
    h.dn_k_heads = 16;
    h.dn_v_heads = 32;
    h.dn_head_dim = 128;
    h.dn_conv = 4;
    h.n_head = 16;
    h.n_head_kv = 2;
    h.head_dim = 256;
    h.rope_dims = 64;
    h.n_expert = 256;
    h.n_expert_used = 8;
    h.expert_ff = 512;
    h.shexp_ff = 512;
    h.vocab = 248320;
    return h;
}

void test_arch_naming() {
    EXPECT(format_arch_name(12, 0) == "cuda-sm120");
    EXPECT(format_arch_name(8, 9) == "cuda-sm89");
    EXPECT(format_arch_name(8, 0) == "cuda-sm80");
}

void test_weight_types() {
    const std::set<uint32_t> t = supported_weight_types();
    for (uint32_t id : {0u, 1u, 8u, 12u, 13u, 14u, 16u, 18u, 20u, 21u, 22u, 23u, 30u, 42u}) {
        EXPECT(t.contains(id));
    }
    EXPECT(!t.contains(1019u));
}

void test_wait_clamping() {
    EXPECT(clamp_wait_ms(100, true) == 100);
    EXPECT(clamp_wait_ms(1, true) == 10);
    EXPECT(clamp_wait_ms(2000, true) == 500);
    EXPECT(clamp_wait_ms(2000, false) == 2000);
    EXPECT(clamp_wait_ms(50000, false) == 10000);
}

void test_ornith_layout_and_vram() {
    const SeqLayout l = compute_seq_layout(ornith_hp());
    EXPECT(l.n_dn == 30 && l.n_attn == 10);
    // 32 * 128 * 128 * 4 = 2 MiB per DeltaNet layer
    EXPECT(l.dn_state_one == 2097152ull);
    // 3 * (2 * 2048 + 4096) * 4 = 98304 bytes per DeltaNet layer
    EXPECT(l.dn_conv_one == 98304ull);
    // 10 attn layers * 2 (K+V) * 2 kv_heads * 256 hd * 2 bytes (F16) = 20480 bytes/tok
    EXPECT(l.kv_row() == 20480ull);

    WeightPlan wp;
    wp.embedding = 300ull * 1024 * 1024;
    wp.dense = 1400ull * 1024 * 1024;
    wp.experts = 9000ull * 1024 * 1024;
    const size_t free_16g = 15480ull * 1024 * 1024;
    const VramPlan fit = plan_resident_vram(wp, l, 4096, 1, free_16g);
    EXPECT(fit.fits);
    EXPECT(fit.kv_bytes == 4096ull * 20480ull);
    EXPECT(fit.state_bytes == 3ull * l.recurrent);

    // Oversized weights must be rejected cleanly before allocation
    wp.experts = 18000ull * 1024 * 1024;
    const VramPlan no_fit = plan_resident_vram(wp, l, 4096, 1, free_16g);
    EXPECT(!no_fit.fits);
}

}  // namespace

int main() {
    return tona::test::run("cuda plan", [] {
        test_arch_naming();
        test_weight_types();
        test_wait_clamping();
        test_ornith_layout_and_vram();
    });
}
