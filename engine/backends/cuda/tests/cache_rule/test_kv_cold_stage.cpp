// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Staging of the cold KV cells during a prefill (backends/cuda/prefill/kv_cold_stage.h) against a fake device: the
// ranges, and that the host buffer holds every written cell at the four exits of a prefill (hand-over to others, abort,
// stash for a checkpoint, decode). The fake keeps two arrays; a "kernel" writes the cell index into the scratch or the
// host buffer.
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "backends/cuda/prefill/kv_cold_stage.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;

struct FakeDev {
    int64_t hot;
    std::vector<int64_t> host, scratch;  // cell - hot -> value (-1: never written)
    int copies_in = 0, copies_out = 0, syncs = 0;
    int64_t cells_in = 0, cells_out = 0;
    FakeDev(int64_t hot_, int64_t cold) : hot(hot_), host(static_cast<size_t>(cold), -1), scratch(host) {}
    void copy_in(const ColdRange& r) {
        for (int64_t c = r.lo; c < r.hi; ++c)
            scratch[static_cast<size_t>(c - hot)] = host[static_cast<size_t>(c - hot)];
        ++copies_in, cells_in += r.cells();
    }
    void copy_out(const ColdRange& r) {
        for (int64_t c = r.lo; c < r.hi; ++c)
            host[static_cast<size_t>(c - hot)] = scratch[static_cast<size_t>(c - hot)];
        ++copies_out, cells_out += r.cells();
    }
    void sync() { ++syncs; }
    // a layer's chunks write their cells: into the scratch when staged, into the host buffer otherwise
    void write_chunks(bool staged, int64_t base_pos, int64_t span, int64_t chunk, int layer) {
        for (int64_t c = base_pos; c < base_pos + span; ++c) {
            if (c < hot) continue;
            (staged ? scratch : host)[static_cast<size_t>(c - hot)] = c * 100 + layer;
        }
        (void)chunk;
    }
};

void test_ranges() {
    const ColdStageStep a = cold_stage_step(1000, 5000, 0, 800);  // sweep entirely hot
    EXPECT(!a.staged && a.shortfall == 0);
    const ColdStageStep b = cold_stage_step(1000, 5000, 600, 800);  // crosses the split: cells 1000..1399 are new
    EXPECT(b.staged && b.in.empty() && b.out.lo == 1000 && b.out.hi == 1400);
    const ColdStageStep c = cold_stage_step(1000, 5000, 3000, 1000);  // later sweep: earlier cells go in, new ones out
    EXPECT(c.staged && c.in.lo == 1000 && c.in.hi == 3000 && c.out.lo == 3000 && c.out.hi == 4000);
    const ColdStageStep d = cold_stage_step(1000, 2500, 3000, 1000);  // needs 3000 cells, the scratch has 2500
    EXPECT(!d.staged && d.shortfall == 500);
    EXPECT(!cold_stage_step(1000, 0, 3000, 1000).staged);  // no scratch
    EXPECT(cold_stage_cells(262144, 47616) == 214528 && cold_stage_cells(1000, 5000) == 0);
}

// A whole prefill of a layer-major sweep order, with the two layers' writes: the host buffer ends equal to a prefill
// without staging, and the cells in and out add up to the formula
void test_prefill_equals_unstaged() {
    const int64_t hot = 1000, max_ctx = 9000, sweep = 2048;
    const int layers = 3;
    FakeDev plain(hot, max_ctx - hot), staged(hot, max_ctx - hot);
    ColdStager st(hot, cold_stage_cells(max_ctx, hot));
    for (int64_t base = 0; base < 8500; base += sweep) {
        const int64_t span = std::min<int64_t>(sweep, 8500 - base);
        for (int l = 0; l < layers; ++l) {
            plain.write_chunks(false, base, span, 512, l);
            const ColdStageStep s = st.begin_layer(staged, base, span);
            staged.write_chunks(s.staged, base, span, 512, l);
            st.end_layer(staged);
            st.barrier(staged);
            st.require_clean("the next layer");
        }
    }
    EXPECT(plain.host == staged.host);
    // every layer of every sweep past the split moved its earlier cells in and its new cells out
    EXPECT(staged.cells_out == layers * (8500 - hot));
    EXPECT(staged.copies_out == staged.syncs);
}

void test_exits() {
    FakeDev dev(100, 900);
    ColdStager st(100, 900);
    // hand-over to others, checkpoint stash and decode all ask for a clean state: after end_layer and barrier it is
    st.begin_layer(dev, 100, 200);
    EXPECT(st.dirty() && st.in_layer());
    bool threw = false;
    try {
        st.require_clean("a hand-over");  // a hand-over inside a layer would let others read stale host cells
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw);
    dev.write_chunks(true, 100, 200, 100, 0);
    st.end_layer(dev);
    EXPECT(st.dirty());  // the copy back is queued, not complete
    threw = false;
    try {
        st.require_clean("a stash");
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw);
    st.barrier(dev);
    st.require_clean("a decode");
    EXPECT(dev.host[0] == int64_t{100} * 100 && dev.host[199] == int64_t{299} * 100);
    // an abort in the middle of a layer leaves the stager dirty: the engine does not advance the position then, so the
    // cells of the unfinished sweep are never read, and the next prefill starts from the position of the last sweep
    st.begin_layer(dev, 300, 100);
    threw = false;
    try {
        st.begin_layer(dev, 300, 100);  // a second layer cannot start over a layer that never ended
    } catch (const std::logic_error&) {
        threw = true;
    }
    EXPECT(threw);
}

}  // namespace

int main() {
    return tona::test::run("kv_cold_stage", [] {
        test_ranges();
        test_prefill_equals_unstaged();
        test_exits();
    });
}
