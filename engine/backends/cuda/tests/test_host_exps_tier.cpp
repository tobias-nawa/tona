// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backends/cuda/pin/host_exps_tier.h without a GPU: a layer is given back only while the streams are idle, a pause of a
// prefill between two layers (the yield) may see it go, and what the prefill reads after the pause is the same bytes
#include <cstdint>
#include <cstring>
#include <vector>

#include "backends/cuda/pin/host_exps_tier.h"
#include "core/memory/give_back_order.h"
#include "testing/test_support.h"

using tona::backend::PinPiece;
using tona::cuda::HostExpsTier;

#define EXPECT(c) tona::test::check((c), __FILE__, __LINE__, #c)

namespace {

constexpr int64_t GB = 1'000'000'000, MB = 1'000'000;
constexpr int kLayers = 6;

// A layer's experts: the model file (always there) and the pinned copy (there while the layer is held)
struct Model {
    std::vector<std::vector<uint8_t>> file, pinned;
    std::vector<const uint8_t*> ptr;  // what the host tier of the layer points at
    int released = 0, reloaded = 0;

    Model() : file(kLayers), pinned(kLayers), ptr(kLayers) {
        for (int l = 0; l < kLayers; l++) {
            file[static_cast<size_t>(l)].assign(64, static_cast<uint8_t>(10 + l));
            pin(static_cast<uint32_t>(l));
        }
    }
    void pin(uint32_t l) {
        pinned[l] = file[l];
        ptr[l] = pinned[l].data();
    }
    HostExpsTier::Hooks hooks() {
        HostExpsTier::Hooks h;
        h.release = [this](uint32_t l) {
            ptr[l] = file[l].data();  // first the pointer, then the memory goes
            std::fill(pinned[l].begin(), pinned[l].end(), uint8_t{0xEE});
            std::vector<uint8_t>().swap(pinned[l]);
            released++;
        };
        h.reload = [this](uint32_t l) {
            pin(l);
            reloaded++;
            return true;
        };
        return h;
    }
    bool bytes_are_the_file(uint32_t l) const { return std::memcmp(ptr[l], file[l].data(), 64) == 0; }
};

struct Rig {
    Model m;
    HostExpsTier tier;
    int64_t free_ram = 100 * GB, reserve = 0;
    double now = 0;

    Rig() {
        std::vector<PinPiece> pieces;
        pieces.reserve(kLayers);
        for (int l = 0; l < kLayers; l++) pieces.push_back({500 * MB, l});  // layer 0 is the least used
        // R as the tier computes it, so that the free RAM below is in units of it on any machine
        reserve = tona::backend::pin_governor_reserve(100 * GB, tona::backend::priority(),
                                                      tona::backend::total_ram_bytes() / 1e9);
        tier.set_sources({[this] { return free_ram; }, [this] { return now; }});
        tier.start(pieces, std::vector<bool>(kLayers, true), true, m.hooks(), 100 * GB);
    }
    void tick(bool idle, bool copies_idle) {
        now += 1;
        tier.tick(idle, copies_idle);
    }
};

// A copy still queued on a stream: nothing goes
void waits_for_the_streams() {
    Rig r;
    r.free_ram = r.reserve / 4;  // short of memory
    for (int i = 0; i < 5; i++) r.tick(false, false);
    EXPECT(r.m.released == 0 && r.tier.held_bytes() == int64_t{6} * 500 * MB);
    r.tick(false, true);
    EXPECT(r.m.released == 1 && !r.tier.held(0));  // the least used layer, one step
}

// The prefill pauses after layer 2: the others run and the tier may give layers back; the prefill reads the host
// pointer of its next layer anew and finds the same bytes as before
void a_yield_may_give_a_layer_back() {
    Rig r;
    const uint8_t* stale = r.m.ptr[0];  // what a prefill that kept a pointer across the pause would hold
    const std::vector<uint8_t> before = r.m.file[0];
    r.free_ram = r.reserve / 4;
    r.tick(false, true);  // during the pause: the streams are synchronized, the tier acts
    EXPECT(r.m.released == 1);
    EXPECT(r.m.ptr[0] != stale);  // a pointer kept across the pause would dangle: the prefill must not keep one
    EXPECT(r.m.bytes_are_the_file(0));
    EXPECT(std::memcmp(r.m.ptr[0], before.data(), 64) == 0);
}

// A layer comes back only in the idle tick, one per tick, the most used given-back one first
void comes_back_only_when_idle() {
    Rig r;
    r.free_ram = r.reserve / 4;
    for (int i = 0; i < 6; i++) r.tick(true, true);  // gives back, idle: all that is missing at once
    const int gone = r.m.released;
    EXPECT(gone >= 1);
    r.free_ram = 100 * GB;
    for (int i = 0; i < 200; i++) r.tick(false, true);  // plenty of RAM, an answer is running
    EXPECT(r.m.reloaded == 0);
    for (int i = 0; i < 200; i++) r.tick(true, true);
    EXPECT(r.m.reloaded == gone);  // all back, never past the start
    for (int l = 0; l < kLayers; l++) EXPECT(r.m.bytes_are_the_file(static_cast<uint32_t>(l)));
}

}  // namespace

int main() {
    return tona::test::run("host_exps_tier", [] {
        waits_for_the_streams();
        a_yield_may_give_a_layer_back();
        comes_back_only_when_idle();
    });
}
