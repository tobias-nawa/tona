// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The setup never shows a context above what a Metal start with TONA_CTX_AUTO=1 builds on an idle desktop
// (backends/metal/auto_ctx.h): for Ornith and Bolt, the models the start lowers by trial builds, on Macs of 16 to
// 64 GB. The start's bytes are the trial builds on the 32 GB M1 Max at its 2,048-token chunk; smaller Macs take a
// smaller chunk, so their fixed part is at most this one.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "backends/metal/auto_ctx_plan.h"
#include "core/flow.h"
#include "core/memory/priority.h"
#include "core/memory/unified_pool.h"
#include "core/module.h"
#include "core/setup/kv_plan.h"
#include "models/inkling/vram_geometry.h"
#include "testing/test_support.h"

namespace in = tona::install;
namespace mt = tona::metal;

namespace {

struct Start {
    const char* model;
    int64_t mapped;  // the weights file
    mt::CtxCost cost;
};
// research/measurements/2026-12-24-mac-auto-context.md, trial builds with the F16 cache; the bytes per position of the
// int8 planes are the planes alone (backends/metal/kv_q8.h), as the F16 trial matched the F16 planes to the byte:
// Ornith 10 layers and the MTP layer, Bolt 8 layers, 2 planes of 2 KV heads of hd * 9 / 8 bytes
constexpr Start kStarts[] = {{"ornith-1.5-35b-a3b", 21703000000, {972000000, 11 * 2 * 2 * 256 * 9 / 8}},
                             {"nemotron-bolt-74b-a9b-24gb", 22010000000, {1406000000, 8 * 2 * 2 * 128 * 9 / 8}}};

in::Hardware mac(double ram_gib) {
    in::Hardware h;
    h.os = "macos", h.distro_name = "macOS 27.0.1", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple";
    h.ram_total = static_cast<int64_t>(ram_gib * (1LL << 30)), h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.vendor = "Apple", g.name = "Apple M1 Max", g.arch = "apple-m1-max";
    g.vram_total = h.ram_total / 100 * 78;  // the working set the setup reads (flow.cpp: 78% of the memory)
    h.gpus = {g};
    return h;
}

// What the start may hold: pool_check.h usable_bytes, with this Mac's working set and RAM and an idle desktop
int64_t start_usable(const in::Hardware& h) {
    const tona::backend::Priority p = tona::backend::Priority::Balanced;
    const int64_t ram = h.ram_total;
    const int64_t reserve = static_cast<int64_t>(tona::backend::effective_ram_reserve_gb(p, ram / 1e9) * 1e9);
    const int64_t pool = tona::inkling::unified_pool_bytes(h.gpus[0].vram_total, ram, reserve);
    return tona::backend::unified_usable_bytes(pool, tona::backend::kIdleDesktopGpuBytes,
                                               tona::backend::vram_reserve_bytes(p));
}

void test_setup_never_above_the_start() {
    const bool print = std::getenv("TONA_PRINT_TABLE") != nullptr;
    const in::Module& m = in::metal_apple_module();
    for (const double ram : {16.0, 18.0, 24.0, 32.0, 64.0}) {
        const in::Hardware h = mac(ram);
        for (const Start& st : kStarts) {
            in::Settings s = m.recommend(h);
            s.model = st.model, s.drafter = in::default_drafter(st.model, s), s.seqs = 1;
            const int64_t setup = in::kv_start_context("metal", s);
            const int64_t start = mt::fit_ctx(int64_t{1} << 30, st.cost, st.mapped, start_usable(h));
            if (print)
                std::printf("Mac %.0f GB %-28s setup %7lld start %7lld\n", ram, st.model, (long long)setup,
                            (long long)start);
            EXPECT(setup <= 0 || setup <= start);
        }
    }
}

}  // namespace

int main() {
    return tona::test::run("auto_ctx_mac", [&] { test_setup_never_above_the_start(); });
}
