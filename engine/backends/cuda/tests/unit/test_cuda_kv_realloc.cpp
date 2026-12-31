// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for CUDA layer-by-layer dynamic KV reallocation and shrink-before-alloc (no CUDA SDK required).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "backends/cuda/kernels/q4_idx_ring.h"
#include "backends/cuda/kv/kv_realloc.h"
#include "core/memory/kv_dynamic.h"
#include "testing/test_support.h"

namespace {

using tona::cuda::grow_kv_layers;
using tona::cuda::grow_kv_pair;
using tona::cuda::KvGrowSpec;
using tona::cuda::KvPairSpec;
using tona::cuda::KvShrinkSpec;
using tona::cuda::shrink_kv_layers;

struct MemTracker {
    size_t live = 0;
    size_t peak = 0;
    size_t min_live = SIZE_MAX;
    size_t alloc_count = 0;
    size_t fail_on_alloc = 0;  // 1-based allocation index to throw OOM, 0 = never
    size_t copy_sync_calls = 0;
    bool saw_zero_before_alloc = false;

    void reset_stats() {
        peak = live;
        min_live = live;
        alloc_count = 0;
        fail_on_alloc = 0;
        copy_sync_calls = 0;
        saw_zero_before_alloc = false;
    }
};

class FakeDevBuf {
public:
    FakeDevBuf() = default;
    FakeDevBuf(MemTracker* tr, size_t n) : tr_(tr) {
        if (tr_) {
            ++tr_->alloc_count;
            if (tr_->live == 0) tr_->saw_zero_before_alloc = true;
            if (tr_->fail_on_alloc != 0 && tr_->alloc_count == tr_->fail_on_alloc)
                throw std::runtime_error("CUDA cudaMalloc: out of memory");
            data_.assign(n, 0);
            tr_->live += n;
            tr_->peak = std::max(tr_->peak, tr_->live);
            tr_->min_live = std::min(tr_->min_live, tr_->live);
        }
    }
    ~FakeDevBuf() { reset(); }
    FakeDevBuf(const FakeDevBuf&) = delete;
    FakeDevBuf& operator=(const FakeDevBuf&) = delete;
    FakeDevBuf(FakeDevBuf&& o) noexcept : tr_(std::exchange(o.tr_, nullptr)), data_(std::move(o.data_)) {}
    FakeDevBuf& operator=(FakeDevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            tr_ = std::exchange(o.tr_, nullptr);
            data_ = std::move(o.data_);
        }
        return *this;
    }

    void reset() {
        if (tr_ && !data_.empty()) {
            tr_->live -= data_.size();
            tr_->min_live = std::min(tr_->min_live, tr_->live);
        }
        data_.clear();
        tr_ = nullptr;
    }
    uint8_t* raw() { return data_.empty() ? nullptr : data_.data(); }
    const uint8_t* raw() const { return data_.empty() ? nullptr : data_.data(); }
    size_t bytes() const { return data_.size(); }

private:
    MemTracker* tr_ = nullptr;
    std::vector<uint8_t> data_;
};

void fill_pattern(FakeDevBuf& b, uint8_t seed) {
    for (size_t i = 0; i < b.bytes(); ++i) b.raw()[i] = static_cast<uint8_t>((seed + i) & 0xFFu);
}

bool check_pattern(const FakeDevBuf& b, size_t n, uint8_t seed) {
    if (b.bytes() < n || !b.raw()) return false;
    for (size_t i = 0; i < n; ++i) {
        if (b.raw()[i] != static_cast<uint8_t>((seed + i) & 0xFFu)) return false;
    }
    return true;
}

void init_layers(MemTracker& tr, size_t n_layers, size_t init_bytes, std::vector<FakeDevBuf>& kv_k,
                 std::vector<FakeDevBuf>& kv_v) {
    kv_k.clear();
    kv_v.clear();
    for (size_t i = 0; i < n_layers; ++i) {
        kv_k.emplace_back(&tr, init_bytes);
        kv_v.emplace_back(&tr, init_bytes);
        fill_pattern(kv_k[i], static_cast<uint8_t>(10 + i));
        fill_pattern(kv_v[i], static_cast<uint8_t>(110 + i));
    }
}

void test_grow_layer_by_layer_bounds_peak_vram() {
    constexpr size_t kLayers = 10;
    constexpr size_t kRow = 4;
    constexpr int64_t kOldCap = 16;
    constexpr int64_t kNewCap = 32;
    constexpr size_t kOldBytes = kOldCap * kRow;
    constexpr size_t kNewBytes = kNewCap * kRow;
    constexpr size_t kCopyBytes = 10 * kRow;

    MemTracker tr;
    std::vector<FakeDevBuf> kv_k, kv_v;
    init_layers(tr, kLayers, kOldBytes, kv_k, kv_v);
    int64_t kv_cap = kOldCap;
    tr.reset_stats();

    auto alloc_fn = [&](size_t bytes) { return FakeDevBuf(&tr, bytes); };
    auto copy_fn = [&](FakeDevBuf& dst, const FakeDevBuf& src, size_t bytes, bool) {
        std::memcpy(dst.raw(), src.raw(), bytes);
        ++tr.copy_sync_calls;
    };

    grow_kv_layers(kv_k, kv_v, kv_cap, KvGrowSpec{kLayers, kNewCap, kNewBytes, kCopyBytes}, alloc_fn, copy_fn);

    EXPECT(kv_cap == kNewCap);
    EXPECT(tr.copy_sync_calls == 2 * kLayers);
    // Peak occurs while the last half-layer (V of layer 9) coexists with its old buffer: 2*L*new + 1*old.
    const size_t expected_peak = 2 * kLayers * kNewBytes + kOldBytes;
    const size_t naive_2x_peak = 2 * kLayers * (kOldBytes + kNewBytes);
    EXPECT(tr.peak == expected_peak);
    EXPECT(tr.peak < naive_2x_peak);
    EXPECT(tr.live == 2 * kLayers * kNewBytes);
    for (size_t i = 0; i < kLayers; ++i) {
        EXPECT(kv_k[i].bytes() == kNewBytes && kv_v[i].bytes() == kNewBytes);
        EXPECT(check_pattern(kv_k[i], kCopyBytes, static_cast<uint8_t>(10 + i)));
        EXPECT(check_pattern(kv_v[i], kCopyBytes, static_cast<uint8_t>(110 + i)));
    }
}

void test_grow_partial_oom_keeps_consistent_state_and_allows_retry_or_shrink() {
    constexpr size_t kLayers = 6;
    constexpr size_t kOldBytes = 64;
    constexpr size_t kNewBytes = 128;
    constexpr size_t kCopyBytes = 40;

    MemTracker tr;
    std::vector<FakeDevBuf> kv_k, kv_v;
    init_layers(tr, kLayers, kOldBytes, kv_k, kv_v);
    int64_t kv_cap = 16;
    tr.reset_stats();
    // Fail on layer 3 V (after 3 full layers = 6 allocs + layer 3 K = 7th alloc, so 8th alloc fails).
    tr.fail_on_alloc = 8;

    auto alloc_fn = [&](size_t bytes) { return FakeDevBuf(&tr, bytes); };
    auto copy_fn = [&](FakeDevBuf& dst, const FakeDevBuf& src, size_t bytes, bool) {
        std::memcpy(dst.raw(), src.raw(), bytes);
        ++tr.copy_sync_calls;
    };

    bool threw = false;
    try {
        grow_kv_layers(kv_k, kv_v, kv_cap, KvGrowSpec{kLayers, 32, kNewBytes, kCopyBytes}, alloc_fn, copy_fn);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw);
    EXPECT(kv_cap == 16);
    // 7 buffers grew to kNewBytes, 5 remain at kOldBytes; zero leaked bytes.
    EXPECT(tr.live == 7 * kNewBytes + 5 * kOldBytes);
    for (size_t i = 0; i < kLayers; ++i) {
        EXPECT(check_pattern(kv_k[i], kCopyBytes, static_cast<uint8_t>(10 + i)));
        EXPECT(check_pattern(kv_v[i], kCopyBytes, static_cast<uint8_t>(110 + i)));
    }

    // Retrying finishes only the remaining 5 buffers without reallocating the 7 already grown.
    tr.reset_stats();
    grow_kv_layers(kv_k, kv_v, kv_cap, KvGrowSpec{kLayers, 32, kNewBytes, kCopyBytes}, alloc_fn, copy_fn);
    EXPECT(kv_cap == 32);
    EXPECT(tr.alloc_count == 5);
    EXPECT(tr.live == 2 * kLayers * kNewBytes);
    for (size_t i = 0; i < kLayers; ++i) {
        EXPECT(check_pattern(kv_k[i], kCopyBytes, static_cast<uint8_t>(10 + i)));
        EXPECT(check_pattern(kv_v[i], kCopyBytes, static_cast<uint8_t>(110 + i)));
    }

    // Another partial grow at cap == init_cap followed by shrink must still reclaim partially grown layers.
    tr.reset_stats();
    tr.fail_on_alloc = 4;
    threw = false;
    try {
        grow_kv_layers(kv_k, kv_v, kv_cap, KvGrowSpec{kLayers, 64, 256, kCopyBytes}, alloc_fn, copy_fn);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw && kv_cap == 32);
    tr.reset_stats();
    EXPECT(shrink_kv_layers(kv_k, kv_v, kv_cap, KvShrinkSpec{32, kNewBytes}, alloc_fn));
    EXPECT(kv_cap == 32);
    EXPECT(tr.live == 2 * kLayers * kNewBytes);
}

void test_shrink_frees_before_alloc_and_handles_oom() {
    constexpr size_t kLayers = 8;
    constexpr size_t kInitBytes = 64;
    constexpr size_t kBigBytes = 256;

    MemTracker tr;
    std::vector<FakeDevBuf> kv_k, kv_v;
    init_layers(tr, kLayers, kBigBytes, kv_k, kv_v);
    int64_t kv_cap = 64;
    tr.reset_stats();

    auto alloc_fn = [&](size_t bytes) { return FakeDevBuf(&tr, bytes); };
    EXPECT(shrink_kv_layers(kv_k, kv_v, kv_cap, KvShrinkSpec{16, kInitBytes}, alloc_fn));
    EXPECT(kv_cap == 16);
    EXPECT(tr.saw_zero_before_alloc);
    EXPECT(tr.min_live == 0);
    // Peak never exceeds the pre-shrink size (no old + new coexistence).
    EXPECT(tr.peak == 2 * kLayers * kBigBytes);
    EXPECT(tr.live == 2 * kLayers * kInitBytes);

    // Calling shrink again when already at init_cap and uniform sizes is a no-op.
    tr.reset_stats();
    EXPECT(!shrink_kv_layers(kv_k, kv_v, kv_cap, KvShrinkSpec{16, kInitBytes}, alloc_fn));
    EXPECT(tr.alloc_count == 0);

    // Partial OOM during shrink leaves kv_cap == 0 with zero leaks, and a subsequent grow recovers cleanly.
    init_layers(tr, kLayers, kBigBytes, kv_k, kv_v);
    kv_cap = 64;
    tr.reset_stats();
    tr.fail_on_alloc = 5;
    bool threw = false;
    try {
        (void)shrink_kv_layers(kv_k, kv_v, kv_cap, KvShrinkSpec{16, kInitBytes}, alloc_fn);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw);
    EXPECT(kv_cap == 0);
    EXPECT(tr.live == 4 * kInitBytes);

    tr.reset_stats();
    auto noop_copy = [&](FakeDevBuf&, const FakeDevBuf&, size_t, bool) { ++tr.copy_sync_calls; };
    grow_kv_layers(kv_k, kv_v, kv_cap, KvGrowSpec{kLayers, 16, kInitBytes, 0}, alloc_fn, noop_copy);
    EXPECT(kv_cap == 16);
    EXPECT(tr.alloc_count == 2 * kLayers - 4);
    EXPECT(tr.live == 2 * kLayers * kInitBytes);
}

void test_q4_mtp_idx_raw_ring_rollback_and_save_load() {
    using namespace tona::cuda::kern;
    constexpr int kBlk = 4;
    constexpr int kBmax = 8;
    const int cap = q4_mtp_idx_raw_ring_cap(kBlk, kBmax);
    EXPECT(cap == 16 && cap >= kBlk + kBmax);
    EXPECT(q4_mtp_idx_raw_ring_cap(12, kBmax) == 20);
    EXPECT(q4_mtp_idx_raw_bytes(kBlk, kBmax, 128u) == static_cast<size_t>(cap) * 128u * sizeof(float));
    EXPECT(q4_idx_effective_cap(kBlk, 0) == kBlk);
    EXPECT(q4_idx_effective_cap(kBlk, cap) == cap);
    EXPECT(q4_idx_ring_slot(19, kBlk, 0) == 3);
    EXPECT(q4_idx_ring_slot(19, kBlk, cap) == 3);

    // Simulate committed keys 0..pos_c-1, BMAX speculative drafts, rollback to pos_c, then completing the block.
    for (int pos_c = 1; pos_c <= 20; ++pos_c) {
        std::vector<float> ring(static_cast<size_t>(cap), -999.0f);
        auto key_for = [](int pos, bool draft) { return (draft ? -1000.0f : 1.0f) * static_cast<float>(pos + 1); };
        for (int p = 0; p < pos_c; ++p) ring[static_cast<size_t>(q4_idx_ring_slot(p, kBlk, cap))] = key_for(p, false);

        // Save snapshot before speculative draft steps.
        const std::vector<float> saved = ring;

        // Run BMAX speculative draft steps starting at pos_c (which previously wrapped modulo 4 and clobbered [b0..)).
        for (int s = 0; s < kBmax; ++s) {
            const int p = pos_c + s;
            ring[static_cast<size_t>(q4_idx_ring_slot(p, kBlk, cap))] = key_for(p, true);
        }

        // Verify every committed key in the current incomplete block [b0, pos_c) survived untouched.
        const int b0 = (pos_c / kBlk) * kBlk;
        for (int p = b0; p < pos_c; ++p) {
            EXPECT(ring[static_cast<size_t>(q4_idx_ring_slot(p, kBlk, cap))] == key_for(p, false));
        }

        // Rollback to pos_c and complete the block through b0 + kBlk - 1; check pooled average matches clean run.
        const int block_end = b0 + kBlk;
        for (int p = pos_c; p < block_end; ++p) {
            ring[static_cast<size_t>(q4_idx_ring_slot(p, kBlk, cap))] = key_for(p, false);
        }
        float got_avg = 0.0f, ref_avg = 0.0f;
        for (int m = 0; m < kBlk; ++m) {
            got_avg += ring[static_cast<size_t>(q4_idx_ring_slot(b0 + m, kBlk, cap))];
            ref_avg += key_for(b0 + m, false);
        }
        EXPECT(got_avg == ref_avg);

        // Verify save_state / load_state restores ring even after > cap tokens advance past the snapshot.
        for (int s = 0; s < cap + kBmax; ++s) {
            const int p = pos_c + s;
            ring[static_cast<size_t>(q4_idx_ring_slot(p, kBlk, cap))] = key_for(p, true);
        }
        ring = saved;
        for (int p = b0; p < pos_c; ++p) {
            EXPECT(ring[static_cast<size_t>(q4_idx_ring_slot(p, kBlk, cap))] == key_for(p, false));
        }
    }
}

// kv_reserve between passes: a failed growth is an answer that ends cleanly, where the same failure inside a pass is an
// exception that costs the request (and the conversation, through recover()).
void test_reserve_between_passes_survives_out_of_memory() {
    constexpr size_t kLayers = 4;
    constexpr size_t kOldBytes = 64;
    constexpr size_t kNewBytes = 128;
    constexpr size_t kCopyBytes = 40;
    MemTracker tr;
    std::vector<FakeDevBuf> kv_k, kv_v;
    init_layers(tr, kLayers, kOldBytes, kv_k, kv_v);
    int64_t kv_cap = 16;
    auto alloc_fn = [&](size_t bytes) { return FakeDevBuf(&tr, bytes); };
    auto copy_fn = [&](FakeDevBuf& dst, const FakeDevBuf& src, size_t bytes, bool) {
        std::memcpy(dst.raw(), src.raw(), bytes);
    };
    const auto grow = [&] {
        grow_kv_layers(kv_k, kv_v, kv_cap, KvGrowSpec{kLayers, 32, kNewBytes, kCopyBytes}, alloc_fn, copy_fn);
    };
    const auto fits = [&] { return int64_t{20} <= kv_cap; };

    tr.reset_stats();
    tr.fail_on_alloc = 3;
    EXPECT(!tona::backend::kv_try_reserve(fits, grow));  // no exception, the caller ends the answer
    EXPECT(kv_cap == 16);
    for (size_t i = 0; i < kLayers; ++i) EXPECT(check_pattern(kv_k[i], kCopyBytes, static_cast<uint8_t>(10 + i)));

    tr.reset_stats();  // memory is back: the same call now grows
    EXPECT(tona::backend::kv_try_reserve(fits, grow) && kv_cap == 32);
    int calls = 0;
    const bool already_fit = tona::backend::kv_try_reserve(fits, [&] { ++calls; });
    EXPECT(already_fit && calls == 0);  // already fits: no growth attempt
}

// The MTP heads keep one K and one V plane per slot: a pair that cannot grow keeps its contents and the next call
// grows only the plane that is still small
void test_mtp_pair_grows_and_keeps_old_on_out_of_memory() {
    MemTracker tr;
    FakeDevBuf k(&tr, 32), v(&tr, 32);
    fill_pattern(k, 3), fill_pattern(v, 77);
    auto alloc_fn = [&](size_t bytes) { return FakeDevBuf(&tr, bytes); };
    auto copy_fn = [](FakeDevBuf& dst, const FakeDevBuf& src, size_t bytes) {
        std::memcpy(dst.raw(), src.raw(), bytes);
    };

    tr.reset_stats();
    tr.fail_on_alloc = 2;  // the second plane fails
    bool threw = false;
    try {
        grow_kv_pair(k, v, KvPairSpec{64, 32}, alloc_fn, copy_fn);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    // one plane at a time: the first plane is already grown, the second is as it was; both hold the old cell count
    EXPECT(threw && k.bytes() == 64 && v.bytes() == 32 && check_pattern(k, 32, 3) && check_pattern(v, 32, 77));

    tr.reset_stats();
    grow_kv_pair(k, v, KvPairSpec{64, 32}, alloc_fn, copy_fn);
    EXPECT(k.bytes() == 64 && v.bytes() == 64 && check_pattern(k, 32, 3) && check_pattern(v, 32, 77));
    tr.reset_stats();
    grow_kv_pair(k, v, KvPairSpec{64, 32}, alloc_fn, copy_fn);  // already large enough: nothing allocated
    EXPECT(tr.alloc_count == 0);
}

// The plan counts the final pair plus kv_growth_peak_cells of one plane: the highest the pair needs at once over every
// growth step to the full context equals that, for steps that end at a power of two and at any other maximum
void test_head_growth_peak_matches_the_plan() {
    constexpr size_t kRow = 8;
    for (const int64_t max_cells : {int64_t{262144}, int64_t{200000}, int64_t{65536}, int64_t{16384}, int64_t{10}}) {
        MemTracker tr;
        auto alloc_fn = [&](size_t bytes) { return FakeDevBuf(&tr, bytes); };
        auto copy_fn = [](FakeDevBuf& dst, const FakeDevBuf& src, size_t bytes) {
            std::memcpy(dst.raw(), src.raw(), bytes);
        };
        int64_t cap = tona::backend::kv_step_init(max_cells);
        FakeDevBuf k(&tr, static_cast<size_t>(cap) * kRow), v(&tr, static_cast<size_t>(cap) * kRow);
        tr.reset_stats();
        while (cap < max_cells) {
            const int64_t next = tona::backend::kv_next_step(cap, cap + 1, max_cells);
            grow_kv_pair(k, v, KvPairSpec{static_cast<size_t>(next) * kRow, static_cast<size_t>(cap) * kRow}, alloc_fn,
                         copy_fn);
            cap = next;
        }
        const size_t planned =
            (2 * static_cast<size_t>(max_cells) + static_cast<size_t>(tona::backend::kv_growth_peak_cells(max_cells))) *
            kRow;
        EXPECT(cap == max_cells && tr.live == 2 * static_cast<size_t>(max_cells) * kRow);
        EXPECT(tr.peak <= planned);
        if (max_cells > tona::backend::kv_step_init(max_cells)) EXPECT(tr.peak == planned);
    }
}

// An int8 head holds K and V in one plane and V has no bytes: the peak is the final K plane plus the old one, the
// plan's term with the K plane's bytes per cell (1,152 for Ornith, the Coder and Qwen 4)
void test_int8_head_growth_peak_matches_the_plan() {
    constexpr size_t kRow = 1152;
    for (const int64_t max_cells : {int64_t{262144}, int64_t{200000}, int64_t{16384}}) {
        MemTracker tr;
        auto alloc_fn = [&](size_t bytes) { return FakeDevBuf(&tr, bytes); };
        auto copy_fn = [](FakeDevBuf& dst, const FakeDevBuf& src, size_t bytes) {
            std::memcpy(dst.raw(), src.raw(), bytes);
        };
        int64_t cap = tona::backend::kv_step_init(max_cells);
        FakeDevBuf k(&tr, static_cast<size_t>(cap) * kRow), v(&tr, 0);
        tr.reset_stats();
        while (cap < max_cells) {
            const int64_t next = tona::backend::kv_next_step(cap, cap + 1, max_cells);
            grow_kv_pair(k, v, KvPairSpec{static_cast<size_t>(next) * kRow, static_cast<size_t>(cap) * kRow, 0, 0},
                         alloc_fn, copy_fn);
            cap = next;
        }
        const size_t planned =
            (static_cast<size_t>(max_cells) + static_cast<size_t>(tona::backend::kv_growth_peak_cells(max_cells))) *
            kRow;
        EXPECT(cap == max_cells && v.bytes() == 0 && tr.live == static_cast<size_t>(max_cells) * kRow);
        EXPECT(tr.peak <= planned);
        if (max_cells > tona::backend::kv_step_init(max_cells)) EXPECT(tr.peak == planned);
    }
}

}  // namespace

int main() {
    try {
        test_grow_layer_by_layer_bounds_peak_vram();
        test_grow_partial_oom_keeps_consistent_state_and_allows_retry_or_shrink();
        test_reserve_between_passes_survives_out_of_memory();
        test_mtp_pair_grows_and_keeps_old_on_out_of_memory();
        test_head_growth_peak_matches_the_plan();
        test_int8_head_growth_peak_matches_the_plan();
        test_shrink_frees_before_alloc_and_handles_oom();
        test_q4_mtp_idx_raw_ring_rollback_and_save_load();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cuda_kv_realloc: unexpected exception: %s\n", e.what());
        return 1;
    }
    return tona::test::finish("cuda_kv_realloc");
}
