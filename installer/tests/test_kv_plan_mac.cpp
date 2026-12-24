// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cstdint>

#include "core/memory/kv_rows.h"
#include "models/inkling/kv_platform.h"
#include "models/kv_choice.h"
#include "models/ministral3/kv_platform.h"
#include "testing/test_support.h"

namespace kv = tona::kvrows;

namespace {

// The Mac rows against the engine: the cache format of each model on Metal is the start format of its row of
// models/kv_choice.h (the constant backends/metal/switches.h reads), and the bytes per position are what
// backends/metal/models/qwen4exp/seq.mm allocates: K and V of every attention layer in that element size, one pooled
// f32 indexer row per block and layer for Qwen4 and the Coder, and the raw f32 key of the MTP layer on top.
void test_metal_rows_follow_the_engine() {
    namespace k8 = tona::kv8;
    const size_t mac = k8::platform_index(tona::KvPlatform::Metal);
    const k8::StateFormat start = k8::int8_card_rows("").start[mac];
    EXPECT(start == k8::StateFormat::F16);
    const int64_t elem = start == k8::StateFormat::F16 ? 2 : 4;
    struct Want {
        const char* id;
        kv::Layout layout;
        kv::Indexer indexer;
        bool mtp;
    };
    const Want family[] = {{"coder-iq1_m", kv::kCoderLayout, kv::kQsaIndexer, true},
                           {"ornith-1.5-35b-a3b", kv::kOrnithLayout, kv::kNoIndexer, true},
                           {"qwen4-35b-a3b", kv::kOrnithLayout, kv::kQsaIndexer, true},
                           {"nemotron-bolt-74b-a9b-24gb", kv::kBoltLayout, kv::kNoIndexer, false}};
    for (const Want& w : family) {
        const int64_t layer = int64_t{2} * w.layout.n_kv * w.layout.head_dim * elem;
        const int64_t pool = int64_t{w.indexer.dim} * 4 / w.indexer.block;
        const kv::BackendRow& r = kv::model_of(w.id).metal;
        EXPECT(r.pos_bytes == w.layout.layers * (layer + pool));
        EXPECT(r.drafter_bytes == (w.mtp ? layer + pool + int64_t{w.indexer.dim} * 4 : 0));
    }
    EXPECT(kv::model_of("inkling-2-mini-iq3_s").metal.pos_bytes ==
           kv::kInklingLayout.layers * kv::row_bytes(kv::fmt_of(tona::inkling::kFormats.start[mac]),
                                                     kv::kInklingLayout.n_kv, kv::kInklingLayout.head_dim));
    EXPECT(kv::model_of("ministral-3-14b").metal.pos_bytes ==
           kv::kMinistralLayout.layers * kv::row_bytes(kv::fmt_of(tona::ministral3::kFormats.start[mac]),
                                                       kv::kMinistralLayout.n_kv, kv::kMinistralLayout.head_dim));
}

}  // namespace

int main() {
    return tona::test::run("kv_plan_mac", [&] { test_metal_rows_follow_the_engine(); });
}
