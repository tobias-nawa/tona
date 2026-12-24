// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV format of Inkling 2 Mini: row sizes the planners use, the state tag, and that the model fingerprint (which
// names the prompt-cache files) differs between the formats, so a state written in F16 is never read as int8.
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#include "gguf/hasher.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/kv_format.h"
#include "testing/test_support.h"

namespace {

using namespace tona::inkling;

// The shape of Inkling 2 Mini: 24 layers, core 6..18 three times, 8 global visits (4 layers, 2 of them in the core), 8
// KV heads of 128
tona::Inkling2Hparams real_shape() {
    tona::Inkling2Hparams h;
    h.n_layer = 24, h.n_head = 24, h.n_head_kv = 8, h.head_dim = 128;
    h.loop_start = 6, h.loop_end = 18, h.loop_count = 3;
    h.local.assign(24, true);
    for (uint32_t l : {2u, 8u, 14u, 22u}) h.local[l] = false;  // 2 in the prelude and coda, 2 in the core
    return h;
}

void test_row_sizes() {
    const auto h = real_shape();
    EXPECT(h.n_global_visits() == 8);
    EXPECT(kv_bytes_per_position(h, KvFormat::F16) == 32768);
    EXPECT(kv_bytes_per_position(h, KvFormat::Int8) == 18432);
    EXPECT(kv_bytes_per_position(h, KvFormat::Int4) == 10240);  // 4 bit for K and V
    // On a 16 GB card the KV bytes that hold 92,901 positions in F16 hold 165,000 and more in int8
    const int64_t kv_bytes = int64_t{92901} * 32768;
    EXPECT(kv_bytes / kv_bytes_per_position(h, KvFormat::Int8) >= 165000);
    EXPECT(kv_bytes / kv_bytes_per_position(h, KvFormat::Int4) >= 297000);  // before the 4,096 bytes of the drafter
}

void test_head_size_without_groups_keeps_f16() {
    auto h = real_shape();
    h.head_dim = 100;
    EXPECT(kv_format_for(h) == KvFormat::F16);
    EXPECT(kv_format_for(real_shape()) == kv_format());
}

void test_state_tag_and_fingerprint() {
    const auto h = real_shape();
    EXPECT(kv_state_tag(h, KvFormat::F16) != kv_state_tag(h, KvFormat::Int8));
    EXPECT(kv_state_tag(h, KvFormat::Int8) == kv_state_tag(h, KvFormat::Int8));
    tona::Hasher a, b, c;
    hash_kv_format(a, h, KvFormat::F16);
    hash_kv_format(b, h, KvFormat::Int8);
    hash_kv_format(c, h, KvFormat::Int8);
    EXPECT(a.digest() != b.digest());
    EXPECT(b.digest() == c.digest());
    auto other = h;
    other.n_head_kv = 4;
    tona::Hasher d;
    hash_kv_format(d, other, KvFormat::Int8);
    EXPECT(b.digest() != d.digest());
    // Every format has its own fingerprint, so a cache on disk of another format is refused (the checkpoint header
    // must carry the same fingerprint, test_checkpoint_file) and the prompt is computed again
    const KvFormat all[] = {KvFormat::F16, KvFormat::Int8, KvFormat::Int4};
    for (const KvFormat x : all)
        for (const KvFormat y : all) {
            tona::Hasher hx, hy;
            hash_kv_format(hx, h, x);
            hash_kv_format(hy, h, y);
            EXPECT((hx.digest() == hy.digest()) == (x == y));
            EXPECT((kv_state_tag(h, x) == kv_state_tag(h, y)) == (x == y));
        }
}

// The default of each platform when TONA_KV_FORMAT is unset, and the variable that overrides it on every platform: HIP
// and Metal start with 4 bit, CUDA with int8 until its own proof is in (kv_platform.h)
void test_platform_defaults_and_override() {
    tona::test::unset_env("TONA_KV_FORMAT");
    EXPECT(kv_format(KvPlatform::Hip) == KvFormat::Int4);
    EXPECT(kv_format(KvPlatform::Cuda) == KvFormat::Int8);
    EXPECT(kv_format(KvPlatform::Metal) == KvFormat::Int4);
    EXPECT(kv_format(KvPlatform::Cpu) == KvFormat::Int8);
    EXPECT(kv_format() == kv_default(build_platform()));
    const struct {
        const char* value;
        KvFormat want;
    } cases[] = {{"int8", KvFormat::Int8}, {"int4", KvFormat::Int4}, {"f16", KvFormat::F16}};
    for (const auto& c : cases) {
        tona::test::set_env("TONA_KV_FORMAT", c.value);
        for (const KvPlatform p : {KvPlatform::Hip, KvPlatform::Cuda, KvPlatform::Metal})
            EXPECT(kv_format(p) == c.want);
    }
    tona::test::set_env("TONA_KV_FORMAT", "int2");
    bool refused = false;
    try {
        kv_format(KvPlatform::Hip);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    EXPECT(refused);
    tona::test::unset_env("TONA_KV_FORMAT");
}

// A conversation stored by an rc.8 server or by TONA_KV_FORMAT=int8 carries the int8 fingerprint; the default HIP
// server (int4) has another one, so the file is refused and the prompt is computed again, and the other way round
void test_default_hip_refuses_int8_state() {
    tona::test::unset_env("TONA_KV_FORMAT");
    const auto h = real_shape();
    tona::Hasher stored, server;
    hash_kv_format(stored, h, KvFormat::Int8);
    hash_kv_format(server, h, kv_format_for(h, KvPlatform::Hip));
    EXPECT(stored.digest() != server.digest());
    EXPECT(kv_state_tag(h, KvFormat::Int8) != kv_state_tag(h, kv_format_for(h, KvPlatform::Hip)));
    tona::test::set_env("TONA_KV_FORMAT", "int8");
    tona::Hasher kept;
    hash_kv_format(kept, h, kv_format_for(h, KvPlatform::Hip));
    EXPECT(stored.digest() == kept.digest());  // the user who sets int8 keeps their conversations
    tona::test::unset_env("TONA_KV_FORMAT");
}

// The table behind TONA_KV_FORMAT (models/kv_choice.h): the starts of the platforms, and a format the model does not
// have gives its start and one notice
void test_choice_table() {
    using tona::kv8::Request;
    using tona::kv8::resolve;
    EXPECT(resolve(kFormats, KvPlatform::Hip, Request::Auto).format == KvFormat::Int4);
    EXPECT(resolve(kFormats, KvPlatform::Cuda, Request::Auto).format == KvFormat::Int8);
    EXPECT(resolve(kFormats, KvPlatform::Cuda, Request::Int4).format == KvFormat::Int4);
    const auto k = resolve(kFormats, KvPlatform::Metal, Request::K8V4);
    EXPECT(k.format == KvFormat::Int4);
    EXPECT(k.notice ==
           "Inkling 2 Mini does not support TONA_KV_FORMAT=k8v4 on Mac; it supports f16, int8 and int4 and "
           "uses int4.");
}

}  // namespace

int main() {
    return tona::test::guard("inkling_kv_format", [&] {
        test_row_sizes();
        test_head_size_without_groups_keeps_f16();
        test_state_tag_and_fingerprint();
        test_platform_defaults_and_override();
        test_default_hip_refuses_int8_state();
        test_choice_table();
        return tona::test::finish("kv_format");
    });
}
