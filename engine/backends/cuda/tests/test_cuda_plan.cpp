// Host-side unit tests for CUDA backend planning, offload budgeting, LRU slot cache, and watchdog stall rules.
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "backends/cuda/nh/nh_plan.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/prefetch_gate.h"
#include "backends/cuda/price_track.h"
#include "backends/cuda/q4_plan.h"
#include "backends/cuda/share_model.h"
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
    const OffloadPlan op = plan_offload_vram(wp, l.n_dn ? hp : hp, l, lim);
    EXPECT(op.dense_fits && !op.resident);
    EXPECT(op.slots_per_layer >= 170 && op.slots_per_layer < 256);
    EXPECT(op.pin_experts && op.host_embd && op.pinned_ram_bytes == wp.experts + wp.embedding);
    EXPECT(op.borrow_prefill_scratch && op.borrow_layers == 1);

    // Tight RAM cap disables pinning cleanly
    lim.ram_cap_bytes = 12ull * 1024 * 1024 * 1024;
    const OffloadPlan no_pin = plan_offload_vram(wp, hp, l, lim);
    EXPECT(no_pin.dense_fits && !no_pin.pin_experts && !no_pin.host_embd && no_pin.pinned_ram_bytes == 0);

    // Explicit TONA_VRAM_GB cap lowers slots_per_layer cleanly
    lim.vram_cap_bytes = 7ull * 1024 * 1024 * 1024;
    const OffloadPlan capped = plan_offload_vram(wp, hp, l, lim);
    EXPECT(capped.dense_fits && !capped.resident && capped.slots_per_layer < op.slots_per_layer);
}

void test_lru_cache() {
    LruCache c(8, 3);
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

    const size_t mtp_b = estimate_mtp_vram(wp, hp, l, 1, 4096);
    EXPECT(mtp_b > wp.mtp && mtp_b < 750ull * 1024 * 1024);

    OffloadLimits lim;
    lim.max_ctx = 4096;
    lim.seqs = 1;
    lim.free_vram = 15850ull * 1024 * 1024;
    lim.free_ram_bytes = 64ull * 1024 * 1024 * 1024;
    const OffloadPlan op = plan_offload_vram(wp, hp, l, lim);
    EXPECT(op.dense_fits && op.mtp_enabled && op.mtp_vram_bytes == mtp_b);
    EXPECT(op.prefill_chunk == 2048 && op.borrow_prefill_scratch && op.borrow_layers == 1);
    EXPECT(op.prefill_scratch_bytes == kCublasLtWorkspaceBytes);
    EXPECT(op.slots_per_layer >= 155 && op.slots_per_layer < 256);

    lim.enable_mtp = false;
    lim.requested_prefill_chunk = -1;
    const OffloadPlan no_m3 = plan_offload_vram(wp, hp, l, lim);
    EXPECT(!no_m3.mtp_enabled && no_m3.prefill_chunk == 0 && no_m3.slots_per_layer > op.slots_per_layer);

    EXPECT(choose_prefill_chunk(512, 16ull << 30, 0) == 512);
    EXPECT(choose_prefill_chunk(16384, 8ull << 30, 0) == 512);
    EXPECT(choose_prefill_chunk(16384, 16ull << 30, 2048) == 2048);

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
}

void test_nh_plan() {
    tona::NemotronHparams h;
    h.n_layer = 88;
    h.d = 4096;
    h.vocab = 131072;
    h.n_head = 32;
    h.head_dim = 128;
    h.ssm_inner = 8192;
    h.ssm_heads = 128;
    h.ssm_state = 128;
    h.ssm_groups = 8;
    h.ssm_conv = 4;
    h.latent = 1024;
    h.shexp_ff = 5376;
    h.n_expert_max = 496;
    h.expert_scale = 5.0f;

    tona::TensorInfo up_t{}, down_t{};
    up_t.bytes = 256ull * 1024 * 1024;
    down_t.bytes = 256ull * 1024 * 1024;
    std::vector<tona::NemotronLayer> layers(88);
    for (uint32_t l = 0; l < 88; ++l) {
        if (l < 40) {
            layers[l].kind = tona::BoltBlockKind::Mamba2;
        } else if (l < 48) {
            layers[l].kind = tona::BoltBlockKind::Attention;
            layers[l].n_kv = 2;
        } else {
            layers[l].kind = tona::BoltBlockKind::Moe;
            layers[l].n_expert = (l % 2 == 0) ? 256 : 496;
            layers[l].n_used = 16;
            layers[l].expert_ff = 2048;
            layers[l].moe.up_exps = &up_t;
            layers[l].moe.down_exps = &down_t;
        }
    }
    const NhSeqLayout sl = compute_nh_seq_layout(h, layers);
    EXPECT(sl.n_mamba == 40 && sl.n_attn == 8 && sl.n_moe == 40);
    EXPECT(sl.kv_row_bytes == 8ull * 2 * 2 * 128 * 2);

    WeightPlan wp;
    wp.embedding = 570ull * 1024 * 1024;
    wp.dense = 7200ull * 1024 * 1024;
    wp.dense_lm_head = 570ull * 1024 * 1024;
    wp.experts = 14000ull * 1024 * 1024;

    OffloadLimits lim;
    lim.max_ctx = 16384;
    lim.seqs = 1;
    lim.free_vram = 15850ull * 1024 * 1024;
    lim.free_ram_bytes = 64ull * 1024 * 1024 * 1024;
    const NhOffloadPlan op16 = plan_nh_offload_vram(wp, h, layers, sl, lim);
    EXPECT(op16.base.dense_fits && !op16.base.resident);
    EXPECT(op16.base.borrow_prefill_scratch && op16.base.borrow_layers >= 1);
    EXPECT(op16.moe.size() == 40 && op16.base.slots_per_layer > 32);

    lim.free_vram = 24000ull * 1024 * 1024;
    const NhOffloadPlan op24 = plan_nh_offload_vram(wp, h, layers, sl, lim);
    EXPECT(op24.base.dense_fits && op24.base.resident);

    const tona::backend::PassCosts pc = cuda_pass_costs_nemotron_h();
    for (int i = 1; i < tona::backend::BMAX; ++i) EXPECT(pc.pass[i + 1] > pc.pass[i]);

    // Offloaded with every miss promoted over PCIe: the gate is off (drafting wins at every width) and a wide verify
    // pass costs less than two plain passes, which the CPU path did not allow
    const tona::backend::PassCosts pp = cuda_pass_costs_nemotron_h(427.0, false, true);
    EXPECT(!pp.dflash_gate);
    EXPECT(pp.dflash_pass[4] < 2.0 * pp.dflash_pass[1]);
    for (int i = 1; i < tona::backend::BMAX; ++i) EXPECT(pp.dflash_pass[i + 1] > pp.dflash_pass[i]);
    EXPECT(cuda_pass_costs_nemotron_h(427.0, false, false).dflash_gate);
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
    // a stall is no sample; a pass of another width restarts the sequence
    const double before = g.layer_ms(4);
    g.tick(0, 4, t += 1.0);
    g.tick(1, 4, t += 500.0);
    EXPECT(g.layer_ms(4) == before);
    g.tick(0, 4, t += 0.1);
    g.tick(1, 2, t += 5.0);
    EXPECT(g.layer_ms(2) == 0.0 && g.layer_ms(4) == before);
}

// The CPU price at run time: a load that arrives after the calibration moves the scale (and the split with it), a
// single stall does not, the CPU is probed while the scale is high, and the idle price comes back
// The prices follow the layer time: a team called again within the time it takes to park has not parked
void test_hot_prices() {
    ShareModel m;
    m.cpu0 = 0.2, m.cpu_per = 0.05, m.pcie_per = 0.1, m.valid = true;
    m.hot_cpu0 = 0.03, m.hot_cpu_per = 0.01, m.park_us = 160;
    EXPECT(m.at(false, 0.0).cpu0 == 0.2);    // layer time not measured yet: the parked prices
    EXPECT(m.at(false, 400.0).cpu0 == 0.2);  // longer than the team spins: parked
    EXPECT(m.at(false, 120.0).cpu0 == 0.03);
    EXPECT(m.at(false, 120.0).cheap_cpu_call());
    EXPECT(!m.at(false, 400.0).cheap_cpu_call());
    ShareModel none = m;
    none.park_us = 0;  // calibration pinned or no hot set
    EXPECT(none.at(false, 120.0).cpu0 == 0.2);
}

void test_price_tracker() {
    ShareModel m;
    m.cpu0 = 0.096, m.cpu_per = 0.022, m.pcie_per = 0.1, m.valid = true;
    EXPECT(m.cheap_cpu_call());
    PriceTracker t;
    EXPECT(t.scale() == 1.0 && !t.probe_due());
    t.observe(m.cpu_call(4, 1) * 40.0, m.cpu_call(4, 1));  // one stall: no change
    t.observe(m.cpu_call(4, 1), m.cpu_call(4, 1));
    t.observe(m.cpu_call(4, 1), m.cpu_call(4, 1));
    EXPECT(t.scale() == 1.0);
    for (int i = 0; i < 20; ++i) t.observe(m.cpu_call(4, 1) * 100.0, m.cpu_call(4, 1));  // load: 100 times slower
    EXPECT(t.scale() > 50.0);
    const ShareModel loaded = m.scaled(t.scale());
    EXPECT(!loaded.cheap_cpu_call());
    EXPECT(loaded.keep_for(4) == 0);  // the copies carry the misses
    EXPECT(m.keep_for(4) == 0 || m.cheap_cpu_call());
    // while the copies carry the misses the CPU is not measured: a probe after kProbeEvery plans
    for (int i = 0; i < PriceTracker::kProbeEvery - 1; ++i) t.plan();
    EXPECT(!t.probe_due());
    t.plan();
    EXPECT(t.probe_due());
    t.observe(m.cpu_call(1, 1) * 100.0, m.cpu_call(1, 1));
    EXPECT(!t.probe_due());
    // the load ends: the probes measure the idle price again, the scale returns
    for (int i = 0; i < 30; ++i) t.observe(m.cpu_call(1, 1), m.cpu_call(1, 1));
    EXPECT(t.scale() < 1.5);
    EXPECT(m.scaled(t.scale()).cheap_cpu_call());
    // no load: a hot team (0.3 of the calibrated time) and a team that slept (3.5) must not move the scale
    PriceTracker idle;
    const double mix[] = {0.3, 0.3, 3.5, 2.9, 0.25, 3.0, 0.3, 3.4, 2.5, 0.3};
    for (int rep = 0; rep < 20; ++rep)
        for (const double x : mix) idle.observe(m.cpu_call(4, 1) * x, m.cpu_call(4, 1));
    EXPECT(idle.scale() == 1.0);
}

}  // namespace

int main() {
    return tona::test::run("cuda plan", [] {
        test_arch_and_types();
        test_wait_and_watchdog();
        test_default_reserve();
        test_share_model();
        test_prefetch_gate();
        test_hot_prices();
        test_price_tracker();
        test_calibration_timing();
        test_resident_and_offload_plan();
        test_lru_cache();
        test_mtp_and_prefill_plan();
        test_q4_plan();
        test_nh_plan();
    });
}
