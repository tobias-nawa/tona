// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host-side unit tests for CUDA backend planning, offload budgeting, LRU slot cache, and watchdog stall rules.
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "backends/cuda/fp8_limits.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/offload/prefetch_gate.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/share_model.h"
#include "backends/cuda/split_pick.h"
#include "backends/cuda/tests/unit/test_cuda_early_bank.h"
#include "backends/cuda/tests/unit/test_cuda_lru.h"
#include "backends/cuda/tests/unit/test_cuda_plan_nh.h"
#include "backends/cuda/tests/unit/test_cuda_prefill_scratch.h"
#include "backends/cuda/tests/unit/test_cuda_stability.h"
#include "backends/cuda/tests/unit/test_cuda_subwarp_mask.h"
#include "testing/test_support.h"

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

void test_arch_and_types() {
    EXPECT(format_arch_name(12, 1) == "cuda-sm121");
    EXPECT(format_arch_name(12, 0) == "cuda-sm120");
    EXPECT(format_arch_name(8, 9) == "cuda-sm89");
    EXPECT(format_arch_name(8, 0) == "cuda-sm80");
    const size_t g = 1024ull * 1024 * 1024;
    EXPECT(effective_free_vram(15 * g, 16 * g, 96 * g, false) == 15 * g);     // discrete ignores host RAM
    EXPECT(effective_free_vram(85 * g, 121 * g, 116 * g, true) == 116 * g);   // UMA reclaims page cache
    EXPECT(effective_free_vram(118 * g, 121 * g, 116 * g, true) == 116 * g);  // UMA honors cgroup cap
    EXPECT(effective_free_vram(85 * g, 121 * g, 200 * g, true) == 121 * g);   // UMA clamps to cuda_total
    EXPECT(effective_free_vram(85 * g, 121 * g, 0, true) == 85 * g);          // fallback when free_ram unavailable
    const std::set<uint32_t> t = supported_weight_types();
    for (uint32_t id : {0u, 1u, 8u, 12u, 13u, 14u, 16u, 18u, 20u, 21u, 22u, 23u, 30u, 42u}) EXPECT(t.contains(id));
    EXPECT(!t.contains(1019u));
}

void test_wait_and_watchdog() {
    EXPECT(clamp_wait_ms(100, true) == 100);
    EXPECT(clamp_wait_ms(1, true) == 10);
    EXPECT(clamp_wait_ms(2000, true) == 500);
    EXPECT(clamp_wait_ms(2000, false) == 2000);
    EXPECT(clamp_wait_ms(50000, false) == 10000);

    WatchdogTracker wt;
    EXPECT(!wt.record_timeout(100.0));  // first timeout: recover
    EXPECT(!wt.record_timeout(161.0));  // outside 60 s window: recover
    EXPECT(wt.record_timeout(200.0));   // second within 60 s: EXIT_GPU_STALLED
}

void test_default_reserve() {
    EXPECT(cuda_default_reserve_mb(true) == 1024);
    // The headless reserve must cover the graphs of every pass width (~100 MiB) plus the lazily loaded cuBLASLt
    // kernels of a prefill that follows: 640 MiB passed on the 16 GB card, 512 MiB failed
    EXPECT(cuda_default_reserve_mb(false) >= 640);
    EXPECT(static_cast<size_t>(cuda_default_reserve_mb(false)) << 20 == kVramReserveBytes);
}

void test_share_model() {
    // This VM: the CPU takes 0.3 ms per expert after 0.1 ms, a copy 0.1 ms: everything goes over PCIe at every width
    ShareModel slow_cpu;
    slow_cpu.cpu0 = 0.1, slow_cpu.cpu_per = 0.3, slow_cpu.pcie_per = 0.1, slow_cpu.valid = true;
    for (int n = 1; n <= 16; ++n) EXPECT(slow_cpu.keep_for(n) == 0);
    // A fast CPU behind a slow link keeps a part, the larger the more misses
    ShareModel fast_cpu;
    fast_cpu.cpu0 = 0.02, fast_cpu.cpu_per = 0.05, fast_cpu.pcie_per = 0.2, fast_cpu.valid = true;
    EXPECT(fast_cpu.keep_for(1) == 1);
    EXPECT(fast_cpu.keep_for(8) >= 4 && fast_cpu.keep_for(8) <= 8);
    EXPECT(fast_cpu.keep_for(8) >= fast_cpu.keep_for(4));
    // A fixed setting wins over the model; an unusable calibration promotes everything
    EXPECT(choose_keep(2, fast_cpu, 8) == 2 && choose_keep(-1, fast_cpu, 8) == -1);
    EXPECT(choose_keep(kKeepAuto, fast_cpu, 8) == -1);  // 0.02 ms call against a 0.2 ms copy: all on the CPU
    EXPECT(choose_keep(kKeepAuto, ShareModel{}, 8) == 0);
    // more tokens per pass make a CPU call dearer: the share of the CPU never grows with nb
    ShareModel tok = fast_cpu;
    tok.cpu_tok = 0.04;
    for (int n = 1; n <= 8; ++n) EXPECT(tok.keep_for(n, 6) <= tok.keep_for(n, 1));
    EXPECT(tok.keep_for(1, 1) == 1 && tok.keep_for(1, 6) == 0);
    // a CPU call cheaper than one copy: all misses on the CPU, for every engine
    EXPECT(tok.cheap_cpu_call() && choose_keep(kKeepAuto, tok, 4, 6) == -1);
    EXPECT(!slow_cpu.cheap_cpu_call() && choose_keep(kKeepAuto, slow_cpu, 4, 6) == slow_cpu.keep_for(4, 6));
    // The per-token price applies to the tokens that route to a missed expert, not to the width of the pass: 8 misses
    // of 8 tokens that share 1.5 tokens per expert are priced like a pass of 1.5 tokens, so the CPU keeps more
    EXPECT(pairs_of({1.0f, 0.0f, 0.5f, 0.0f, 2.0f}) == 3 && pairs_of({}) == 0);
    EXPECT(tokens_per_miss(12, 8) == 1.5 && tokens_per_miss(0, 0) == 1.0 && tokens_per_miss(3, 8) == 1.0);
    ShareModel wide = fast_cpu;
    wide.cpu0 = 0.2, wide.cpu_per = 0.01, wide.cpu_tok = 0.04, wide.pcie_per = 0.1;
    EXPECT(wide.keep_for(8, tokens_per_miss(12, 8)) > wide.keep_for(8, 8));
    // A call also pays for every token of the pass that no expert uses (cpu_nb): the same misses cost more in a wide
    // pass
    ShareModel wide_pass = wide;
    wide_pass.cpu_nb = 0.05;
    EXPECT(wide_pass.cpu_call(4, 1.0, 8) > wide_pass.cpu_call(4, 1.0, 1) &&
           wide_pass.cost(8, 8, 1.0, 8) > wide.cost(8, 8, 1.0, 8));
    EXPECT(wide_pass.keep_for(8, 1.0, 8) <= wide.keep_for(8, 1.0, 8) && wide_pass.scaled(2.0).cpu_nb == 0.1);
}

void test_calibration_timing() {
    // Calibration timing: the first sample is dropped, a stall sample is taken again, the median is the result
    int calls = 0;
    const double cold = tona::cuda::robust_median([&] { return ++calls == 1 ? 9.0 : 0.04; });
    EXPECT(cold == 0.04 && calls == 6);  // 1 thrown away + 5 kept
    calls = 0;
    const double stall = tona::cuda::robust_median([&] { return (calls++ == 3) ? 8.0 : 0.05; });
    EXPECT(stall == 0.05 && calls == 7);  // the 8 ms sample (4th call) is replaced by one more sample
    calls = 0;
    const double slow = tona::cuda::robust_median([&] { return ++calls <= 40 ? 7.0 : 0.05; });
    EXPECT(slow == 7.0 && calls == 6);  // all samples slow: nothing to repeat, the median is what it is
    // CPU calls: steal on most samples, a clean one among them is the price
    calls = 0;
    const double clean = tona::cuda::robust_min([&] { return (calls++ == 6) ? 0.03 : 0.3; });
    EXPECT(clean == 0.03 && calls == 10);  // 1 thrown away + 9 kept
}

void test_resident_and_offload_plan() {
    const Qwen35Hparams hp = ornith_hp();
    const SeqLayout l = compute_seq_layout(hp);
    EXPECT(l.n_dn == 30 && l.n_attn == 10);
    EXPECT(l.dn_state_one == 2097152ull && l.dn_conv_one == 98304ull && l.kv_row() == 20480ull);

    WeightPlan wp;
    wp.embedding = 300ull * 1024 * 1024;
    wp.dense = 1400ull * 1024 * 1024;
    wp.expert_bytes = 2039808ull;  // Ornith Q4_K_M: ~2.04 MB/expert
    wp.experts = wp.expert_bytes * 40 * 256;

    // 21.7 GB Ornith on 16 GB card: cannot fit fully resident, fits offload with ~160+ slots/layer + pinned RAM.
    const size_t free_16g = 15850ull * 1024 * 1024;
    EXPECT(!plan_resident_vram(wp, l, 4096, 1, free_16g).fits);

    OffloadLimits lim;
    lim.max_ctx = 4096;
    lim.seqs = 1;
    lim.free_vram = free_16g;
    lim.free_ram_bytes = 64ull * 1024 * 1024 * 1024;
    const OffloadPlan op = plan_offload_vram(wp, hp, l, lim);
    EXPECT(op.dense_fits && !op.resident);
    EXPECT(op.slots_per_layer >= 170 && op.slots_per_layer < 256);
    EXPECT(op.pin_experts && op.host_embd && op.pinned_ram_bytes == wp.experts + wp.embedding);
    EXPECT(op.borrow_prefill_scratch && test_early_bank::borrow_ok(op, wp, hp, 2));

    // A RAM cap that Tona's own memory (slack, stash, page cache) already fills disables pinning
    lim.ram_cap_bytes = static_cast<size_t>(tona::backend::host_own_bytes(true));
    const OffloadPlan no_pin = plan_offload_vram(wp, hp, l, lim);
    EXPECT(no_pin.dense_fits && !no_pin.pin_experts && !no_pin.host_embd && no_pin.pinned_ram_bytes == 0);

    // Explicit TONA_VRAM_GB cap lowers slots_per_layer cleanly
    lim.vram_cap_bytes = 7ull * 1024 * 1024 * 1024;
    const OffloadPlan capped = plan_offload_vram(wp, hp, l, lim);
    EXPECT(capped.dense_fits && !capped.resident && capped.slots_per_layer < op.slots_per_layer);
}

void test_lru_cache() {
    LruCache c(8, 3);
    EXPECT(c.n_expert() == 8 && c.n_slots() == 3);
    EXPECT(c.lookup(0) == 0 && c.lookup(1) == 1 && c.lookup(2) == 2 && c.lookup(3) == -1 && !c.has_empty());
    c.touch_slot(0);  // order now: 1 (LRU), 2, 0 (MRU)
    std::vector<uint8_t> pinned(8, 0);
    EXPECT(c.pick_victim(pinned) == 1);
    pinned[1] = 1;  // pin expert 1 -> must pick slot 2 instead
    EXPECT(c.pick_victim(pinned) == 2);
    c.install(2, 5);
    EXPECT(c.lookup(2) == -1 && c.lookup(5) == 2);
    pinned[0] = pinned[1] = pinned[5] = 1;
    EXPECT(c.pick_victim(pinned) == -1);  // all slots pinned in this pass

    c.invalidate_all();
    EXPECT(c.has_empty() && c.lookup(0) == -1 && c.lookup(5) == -1);
    std::fill(pinned.begin(), pinned.end(), 0);
    EXPECT(c.pick_victim(pinned) == 0);
    c.install(0, 7);
    c.install(1, 6);
    c.install(2, 5);
    EXPECT(!c.has_empty() && c.lookup(7) == 0);
}

void test_mtp_and_prefill_plan() {
    Qwen35Hparams hp = ornith_hp();
    hp.n_mtp = 1;
    const SeqLayout l = compute_seq_layout(hp);

    WeightPlan wp;
    wp.embedding = 300ull * 1024 * 1024;
    wp.dense = 1400ull * 1024 * 1024;
    wp.dense_lm_head = 417ull * 1024 * 1024;
    wp.mtp = 530ull * 1024 * 1024;
    wp.expert_bytes = 2039808ull;
    wp.experts = wp.expert_bytes * 40 * 256;

    const size_t mtp_b = estimate_mtp_vram(wp, hp, l, {1}, 4096);
    EXPECT(mtp_b > wp.mtp && mtp_b < 750ull * 1024 * 1024);

    OffloadLimits lim;
    lim.max_ctx = 4096;
    lim.seqs = 1;
    lim.free_vram = 15850ull * 1024 * 1024;
    lim.free_ram_bytes = 64ull * 1024 * 1024 * 1024;
    const OffloadPlan op = plan_offload_vram(wp, hp, l, lim);
    EXPECT(op.dense_fits && op.mtp_enabled && op.mtp_vram_bytes == mtp_b);
    EXPECT(op.prefill_chunk == 2048 && op.borrow_prefill_scratch && test_early_bank::borrow_ok(op, wp, hp, 2));
    EXPECT(op.prefill_scratch_bytes == 0);
    EXPECT(op.slots_per_layer >= 155 && op.slots_per_layer < 256);

    lim.enable_mtp = false;
    lim.requested_prefill_chunk = -1;
    const OffloadPlan no_m3 = plan_offload_vram(wp, hp, l, lim);
    EXPECT(!no_m3.mtp_enabled && no_m3.prefill_chunk == 0 && no_m3.slots_per_layer > op.slots_per_layer);

    EXPECT(choose_prefill_chunk(512, 16ull << 30, 0) == 512);
    EXPECT(choose_prefill_chunk(16384, 8ull << 30, 0) == 512);
    EXPECT(choose_prefill_chunk(16384, 10ull << 30, 0) == 2048);
    EXPECT(choose_prefill_chunk(16384, 16ull << 30, 2048) == 2048);
    EXPECT(choose_nh_prefill_chunk(16384, 8ull << 30, 0) == 512);
    EXPECT(choose_nh_prefill_chunk(16384, 10ull << 30, 0) == 2048);

    const tona::backend::PassCosts pc = cuda_pass_costs_qwen35(true);
    EXPECT(pc.step > 0.0 && pc.fill > 0.0);
    for (int i = 1; i < tona::backend::BMAX; ++i) EXPECT(pc.pass[i + 1] > pc.pass[i]);

    // Offloaded with every miss promoted over PCIe: the gate is off (drafting wins at every width) and a wide verify
    // pass costs less than two plain passes, which the CPU path did not allow
    const tona::backend::PassCosts pp = cuda_pass_costs_nemotron_h(427.0, false, true);
    EXPECT(!pp.dflash_gate);
    EXPECT(pp.dflash_pass[4] < 2.0 * pp.dflash_pass[1]);
    for (int i = 1; i < tona::backend::BMAX; ++i) EXPECT(pp.dflash_pass[i + 1] > pp.dflash_pass[i]);
    EXPECT(cuda_pass_costs_nemotron_h(427.0, false, false).dflash_gate);
}

tona::Hparams coder_hp() {
    tona::Hparams h;
    h.n_layer = 48;
    h.d = 2560;
    h.n_hc = 4;
    h.hc_rank = 64;
    h.ple_conv = 4;
    h.ple_ngram = 3;
    h.dn_k_heads = 16;
    h.dn_v_heads = 32;
    h.dn_head_dim = 128;
    h.dn_conv = 4;
    h.n_head = 16;
    h.n_head_kv = 2;
    h.head_dim = 256;
    h.rope_dims = 64;
    h.idx_dim = 128;
    h.idx_heads = 16;
    h.idx_block = 32;
    h.idx_top_k = 2048;
    h.n_expert = 512;
    h.n_expert_used = 10;
    h.expert_ff = 768;
    h.shexp_ff = 768;
    h.vocab = 248320;
    h.full_attn_interval = 4;
    return h;
}

void test_q4_plan() {
    const tona::Hparams hp = coder_hp();
    const Q4SeqLayout sl = compute_q4_seq_layout(hp);
    EXPECT(sl.n_dn == 36 && sl.n_qsa == 12);
    EXPECT(sl.kv_row() == 12ull * 2 * 2 * 256 * 2);
    EXPECT(sl.ple_hist_bytes == 9ull * 4 * 2560 * 4);

    WeightPlan wp;
    wp.embedding = 600ull * 1024 * 1024;
    wp.dense = 2400ull * 1024 * 1024;
    wp.dense_lm_head = 500ull * 1024 * 1024;
    wp.expert_bytes = 1020000ull;  // IQ1_M ~1.0 MB/expert
    wp.experts = wp.expert_bytes * 48 * 512;

    const size_t mtp_wb = 4100ull * 1024 * 1024;
    OffloadLimits lim;
    lim.max_ctx = 16384;
    lim.seqs = 1;
    lim.free_vram = 15850ull * 1024 * 1024;
    lim.free_ram_bytes = 96ull * 1024 * 1024 * 1024;

    const OffloadPlan op = plan_q4_offload_vram(wp, hp, sl, lim, mtp_wb);
    EXPECT(op.dense_fits && !op.resident && op.mtp_enabled);
    EXPECT(op.host_embd && op.pin_experts);
    EXPECT(op.slots_per_layer >= 120 && op.slots_per_layer < 512);
    EXPECT(op.borrow_prefill_scratch && op.borrow_layers >= 1);

    const tona::backend::PassCosts pc = cuda_pass_costs_qwen4exp();
    EXPECT(pc.step > 0.0 && pc.fill > 0.0);
    for (int i = 1; i < tona::backend::BMAX; ++i) EXPECT(pc.pass[i + 1] > pc.pass[i]);

    // 116 GiB Unified Memory (DGX Spark GB10): 58 GB Coder IQ1_M + 4.1 GB MTP fits 100% resident.
    lim.max_ctx = 32768;
    lim.free_vram = 116ull * 1024 * 1024 * 1024;
    lim.free_ram_bytes = 116ull * 1024 * 1024 * 1024;
    const OffloadPlan uma = plan_q4_offload_vram(wp, hp, sl, lim, mtp_wb);
    EXPECT(uma.dense_fits && uma.resident && uma.mtp_enabled);
    EXPECT(uma.slots_per_layer == static_cast<int>(hp.n_expert));
    EXPECT(!uma.pin_experts && !uma.host_embd && !uma.borrow_prefill_scratch);

    test_plan_nh::test_q4_kv_split(hp, wp, sl, mtp_wb);
}

void test_q4_resident_mtp_plan() {
    // 24 GB GPU (RTX 4090) + Qwen4-35B-A3B Q4_K_M + MTP: maps tok_embd to host RAM so 256/256 experts + MTP stay
    // resident with sweep_chunks = 1 instead of silently dropping MTP.
    tona::Hparams q4_35 = coder_hp();
    q4_35.n_layer = 40;
    q4_35.d = 2048;
    q4_35.hc_rank = 256;
    q4_35.idx_heads = 4;
    q4_35.idx_block = 4;
    q4_35.n_expert = 256;
    q4_35.n_expert_used = 8;
    q4_35.expert_ff = 512;
    q4_35.shexp_ff = 512;
    const Q4SeqLayout sl35 = compute_q4_seq_layout(q4_35);
    WeightPlan wp35;
    wp35.embedding = 540ull * 1024 * 1024;
    wp35.dense = 2500ull * 1024 * 1024;
    wp35.dense_lm_head = 540ull * 1024 * 1024;
    wp35.expert_bytes = 1769472ull;
    wp35.experts = wp35.expert_bytes * 40 * 256;
    OffloadLimits lim4090;
    lim4090.max_ctx = 32768;
    lim4090.seqs = 1;
    lim4090.free_vram = 24100ull * 1024 * 1024;
    lim4090.free_ram_bytes = 44ull * 1024 * 1024 * 1024;
    const OffloadPlan r4090 = plan_q4_offload_vram(wp35, q4_35, sl35, lim4090, 930ull * 1024 * 1024);
    EXPECT(r4090.dense_fits && r4090.resident && r4090.mtp_enabled);
    EXPECT(r4090.slots_per_layer == 256 && r4090.sweep_chunks == 1);
    lim4090.free_vram = 23200ull * 1024 * 1024;
    const OffloadPlan tight = plan_q4_offload_vram(wp35, q4_35, sl35, lim4090, 930ull * 1024 * 1024);
    EXPECT(tight.dense_fits && tight.resident && tight.mtp_enabled && tight.host_embd);
    // 12 GB offload: chunk 1024 + 4-chunk sweep, ring skipped in auto mode so borrow_layers stays <= 3
    lim4090.free_vram = 12000ull * 1024 * 1024;
    lim4090.max_ctx = 16384;
    const OffloadPlan off12 = plan_q4_offload_vram(wp35, q4_35, sl35, lim4090, 0);
    EXPECT(off12.dense_fits && !off12.resident && off12.prefill_chunk == 1024 && off12.sweep_chunks == 4);
    EXPECT(off12.ring_depth == 0 && off12.borrow_prefill_scratch && off12.borrow_layers <= 3);
    const tona::backend::PassCosts pc_off = cuda_pass_costs_qwen4exp();
    const tona::backend::PassCosts pc_res = cuda_pass_costs_qwen4exp(true, 1008.0);
    EXPECT(pc_res.pass[1] < pc_off.pass[1] && pc_res.fill < pc_off.fill);
    test_plan_nh::test_resident_never_borrows(ornith_hp(), q4_35);
}

// The prefetch pauses where a copy costs more than 0.3 layers (copy / layer 0.49 on the 5060 Ti loses 6 to 8 %, 0.07 to
// 0.24 on the 4090 wins 5 to 12 %)
void test_prefetch_gate() {
    PrefetchGate g;
    EXPECT(g.allow(0.146, 0.0, 4));  // nothing measured yet
    double t = 100.0;
    for (int pass = 0; pass < 200; ++pass)
        for (uint32_t l = 0; l < 40; ++l) g.tick(l, 4, t += 0.36);  // 5060 Ti, Ornith, width 4
    EXPECT(std::fabs(g.layer_ms(4) - 0.36) < 0.01);
    EXPECT(!g.allow(0.146, 0.0, 4));  // 0.41 of a layer
    EXPECT(g.allow(0.095, 0.28, 4));  // the 4090 copy: 0.26
    EXPECT(g.allow(0.146, 0.0, 3));   // another width: unmeasured
    EXPECT(g.allow(0.0, 0.2, 4));     // no calibrated copy price
    // the CPU test: Coder 5060 Ti on (0.156 against 0.149 + 0.498), Ornith 5060 Ti off (0.146 against 0.17 + 0.034)
    PrefetchGate fresh;
    EXPECT(fresh.allow(0.156, 0.647, 4));
    EXPECT(!fresh.allow(0.146, 0.204, 4));
    // With cpu_keep == 0 misses are never sent to the CPU, so the CPU-price gate is skipped
    EXPECT(fresh.allow(0.146, 0.204, 4, 0));
    // a stall is no sample; a pass of another width restarts the sequence
    const double before = g.layer_ms(4);
    g.tick(0, 4, t += 1.0);
    g.tick(1, 4, t += 500.0);
    EXPECT(g.layer_ms(4) == before);
    g.tick(0, 4, t += 0.1);
    g.tick(1, 2, t + 5.0);
    EXPECT(g.layer_ms(2) == 0.0 && g.layer_ms(4) == before);
}

}  // namespace

void test_split_pick() {
    const int c[] = {32, 64, 128};
    const double flat[] = {10.0, 9.95, 10.0};  // within 1 % of the best: the default stays
    EXPECT(pick_split(c, flat, 3, 128) == 128);
    const double fast64[] = {10.0, 8.0, 10.0};
    EXPECT(pick_split(c, fast64, 3, 128) == 64);
    const double fast32[] = {7.0, 8.0, 10.0};
    EXPECT(pick_split(c, fast32, 3, 128) == 32 && pick_split(c, fast32, 3, 16) == 32);
    // the model on the GPUs it was fitted and checked on (measured best of the sweep in the comment)
    const int c4[] = {32, 64, 128, 256};
    EXPECT(split_formula(AttnModel{128, 1008.0, 16, 2, 256}, c4, 3) == 128);  // RTX 4090, Ornith: 128
    EXPECT(split_formula(AttnModel{128, 1008.0, 32, 4, 256}, c4, 3) == 64);   // RTX 4090, four KV heads: 64
    // RTX 5060 Ti, Ornith: the best is 64, the model says 128 (9 % off); the timing at start corrects it
    EXPECT(split_formula(AttnModel{36, 448.0, 16, 2, 256}, c4, 3) == 128);
    EXPECT(split_formula(AttnModel{36, 448.0, 32, 4, 256}, c4, 3) == 64);  // four KV heads: the best is 32 (5 % off)
    EXPECT(m3_attn_splits(128, 1008.0, 32, 8, 128) >= 16 && m3_attn_splits(0, 0.0, 32, 8, 128) == 16);
    EXPECT(m3_attn_splits(24, 256.0, 32, 8, 128) <= m3_attn_splits(128, 1008.0, 32, 8, 128));
    EXPECT(kolibri_attn_splits(128, 1008.0, 48, 4, 128) == 32 && kolibri_attn_splits(0, 0.0, 48, 4, 128) == 16);
}

void test_ornith_8gb_borrow_plan() {
    Qwen35Hparams hp = ornith_hp();
    hp.n_mtp = 1;
    const SeqLayout l = compute_seq_layout(hp);
    WeightPlan wp;
    wp.embedding = 300ull * 1024 * 1024;
    wp.dense = 1400ull * 1024 * 1024;
    wp.dense_lm_head = 417ull * 1024 * 1024;
    wp.mtp = 530ull * 1024 * 1024;
    wp.expert_bytes = 2039808ull;
    wp.experts = wp.expert_bytes * 40 * 256;
    OffloadLimits lim;
    lim.max_ctx = 16384;
    lim.seqs = 1;
    lim.free_vram = 8000ull * 1024 * 1024;
    lim.free_ram_bytes = 64ull * 1024 * 1024 * 1024;
    const OffloadPlan op = plan_offload_vram(wp, hp, l, lim);
    EXPECT(op.dense_fits && !op.resident);
    EXPECT(op.prefill_chunk == 2048 && op.borrow_prefill_scratch && op.prefill_scratch_bytes == 0);
    EXPECT(op.borrow_layers >= 1 && op.borrow_layers <= 10 && op.slots_per_layer >= 40);
}

void test_cuda_adaptive_startup_reserve() {
    constexpr size_t MiB = 1ull << 20;
    constexpr size_t GiB = 1ull << 30;
    tona::test::unset_env("TONA_VRAM_RESERVE_MB");
    tona::test::unset_env("TONA_VRAM_RESERVE_ADAPTIVE");
    tona::test::unset_env("TONA_DETERMINISTIC");

    // Display cards keep the 1 GiB floor free whatever the others hold: the free figure already excludes their use.
    EXPECT(cuda_startup_reserve_bytes(3 * GiB, 8 * GiB, true, false) == 1024 * MiB);
    EXPECT(cuda_startup_reserve_bytes(26 * GiB, 32 * GiB, true, false) == 1024 * MiB);
    // Quiet headless card: keeps 768 MiB floor.
    EXPECT(cuda_startup_reserve_bytes(16 * GiB, 16 * GiB, false, false) == 768 * MiB);
    // Integrated Unified Memory (GB10): passes through at floor even when free << total.
    const auto gb10 = cuda_startup_reserve(40 * GiB, 128 * GiB, false, true);
    EXPECT(!gb10.adaptive && gb10.effective_reserve_bytes == static_cast<int64_t>(768 * MiB));
    // TONA_DETERMINISTIC=1 freezes reserve at floor.
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    EXPECT(cuda_startup_reserve_bytes(20 * GiB, 32 * GiB, true, false) == 1024 * MiB);
    tona::test::unset_env("TONA_DETERMINISTIC");
}

void test_fp8_dequant_limits() {
    EXPECT(kMaxFp8DequantK == 24544);
    EXPECT(fp8_dequant_k_valid(24544) && !fp8_dequant_k_valid(24576) && !fp8_dequant_k_valid(24560));
    EXPECT(!fp8_dequant_k_valid(0) && !fp8_dequant_k_valid(-32));
    EXPECT(m3_fp8_supported(8, 9, 5120, 16384, 4096) && !m3_fp8_supported(8, 6, 5120, 16384, 4096));
    EXPECT(m3_fp8_supported(12, 0, 5120, 24544, 4096) && !m3_fp8_supported(12, 0, 5120, 24576, 4096));
    EXPECT(!m3_fp8_supported(12, 0, 5120, 32768, 4096) && !m3_fp8_supported(12, 0, 5120, 16384, 24576));
}

int main() {
    return tona::test::run("cuda plan", [] {
        test_arch_and_types();
        test_wait_and_watchdog();
        test_default_reserve();
        test_share_model();
        test_prefetch_gate();
        test_calibration_timing();
        test_split_pick();
        test_resident_and_offload_plan();
        test_lru_cache();
        test_lru::run_all();
        test_mtp_and_prefill_plan();
        test_ornith_8gb_borrow_plan();
        test_q4_plan();
        test_q4_resident_mtp_plan();
        test_plan_nh::test_nh_plan();
        test_prefill_scratch::run_all();
        test_cuda_adaptive_startup_reserve();
        test_fp8_dequant_limits();
        test_subwarp_mask::run_all();
        test_stability::run_all(ornith_hp());
    });
}
