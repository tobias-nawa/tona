// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The KV format of Ministral 3: the row sizes the planners use, that a head size without groups of 32 keeps F16, and
// that the model fingerprint (which names the prompt-cache files) differs between the formats, so a state written in
// F16 is never read as int8.
#include <cstdint>

#include "gguf/hasher.h"
#include "models/ministral3/kv_format.h"
#include "testing/test_support.h"

namespace {

using namespace tona::ministral3;

// Ministral 3 14B: 40 layers, 8 KV heads of 128
tona::Mistral3Hparams real_shape() {
    tona::Mistral3Hparams h;
    h.n_layer = 40, h.n_head = 32, h.n_head_kv = 8, h.head_dim = 128;
    return h;
}

void test_row_sizes() {
    const auto h = real_shape();
    EXPECT(kv_bytes_per_position(h, KvFormat::F16) == 163840);
    EXPECT(kv_bytes_per_position(h, KvFormat::Int8) == 92160);
    EXPECT(layer_row_bytes(h, KvFormat::Int8) == 2304);
    EXPECT(kv_bytes_per_position(h, KvFormat::K8V4) == 71680);  // K 8 bit, V 4 bit: 80,000 positions become 103,000
    EXPECT(layer_row_bytes(h, KvFormat::K8V4) == 1792);
}

// The platform's default: K8V4 on HIP (proven there), int8 on the others until they have their proof
void test_platform_default() {
    EXPECT(kv_default(KvPlatform::Hip) == KvFormat::K8V4);
    EXPECT(kv_default(KvPlatform::Cuda) == KvFormat::K8V4);
    EXPECT(kv_default(KvPlatform::Metal) == KvFormat::Int8);
    EXPECT(kv_default(KvPlatform::Cpu) == KvFormat::Int8);
    tona::test::unset_env("TONA_KV_FORMAT");
    EXPECT(kv_format_for(real_shape(), KvPlatform::Hip) == KvFormat::K8V4);
}

void test_head_size_without_groups_keeps_f16() {
    auto h = real_shape();
    h.head_dim = 100;
    EXPECT(kv_format_for(h) == KvFormat::F16);
    EXPECT(kv_format_for(real_shape()) == kv_format());
}

// A chat saved in the old format (int8 rows) names its files by the old fingerprint. The fingerprint of the configured
// format (the one the model hashes: kv_format_for) differs between int8, f16 and k8v4, so a server of the new default
// never finds the old file and computes the prompt again; test_disk_stale covers the loader that refuses a file of
// another fingerprint.
void test_old_chat_format_is_not_found() {
    const auto h = real_shape();
    // The platform is passed in, so the check holds on every build: the build's own platform and the environment
    // would decide the digests otherwise (a CPU build has one cache format, f32, and ignores the setting)
    const auto digest_with = [&](const char* kv, KvPlatform platform) {
        tona::test::ScopedEnv e("TONA_KV_FORMAT", kv);
        tona::Hasher x;
        hash_kv_format(x, h, kv_format_for(h, platform));
        return x.digest();
    };
    for (const KvPlatform platform : {KvPlatform::Hip, KvPlatform::Cuda, KvPlatform::Metal}) {
        const auto d_int8 = digest_with("int8", platform), d_k8v4 = digest_with("k8v4", platform),
                   d_f16 = digest_with("f16", platform);
        EXPECT(d_int8 != d_k8v4 && d_int8 != d_f16 && d_k8v4 != d_f16);
        EXPECT(d_int8 == digest_with("int8", platform));
        // The start of the platform is the format its files are named by when nothing is set
        tona::test::unset_env("TONA_KV_FORMAT");
        tona::Hasher start;
        hash_kv_format(start, h, kv_default(platform));
        EXPECT(start.digest() == digest_with(kv_default(platform) == KvFormat::K8V4 ? "k8v4" : "int8", platform));
        // A platform that starts with the new format never finds the old int8 files
        EXPECT((kv_default(platform) == KvFormat::K8V4) == (start.digest() != d_int8));
    }
    // The CPU reference holds f32 whatever the setting says, so every request gives one fingerprint
    EXPECT(digest_with("int8", KvPlatform::Cpu) == digest_with("k8v4", KvPlatform::Cpu));
    EXPECT(digest_with("int8", KvPlatform::Cpu) == digest_with("f16", KvPlatform::Cpu));
}

void test_fingerprint() {
    const auto h = real_shape();
    tona::Hasher a, b, c, d;
    hash_kv_format(a, h, KvFormat::F16);
    hash_kv_format(b, h, KvFormat::Int8);
    hash_kv_format(c, h, KvFormat::Int8);
    EXPECT(a.digest() != b.digest());
    EXPECT(b.digest() == c.digest());
    auto other = h;
    other.n_head_kv = 4;
    hash_kv_format(d, other, KvFormat::Int8);
    EXPECT(b.digest() != d.digest());
    // Every format has its own fingerprint: a cache on disk of another format is refused and the prompt computed again
    const KvFormat all[] = {KvFormat::F16, KvFormat::Int8, KvFormat::K8V4};
    for (const KvFormat x : all)
        for (const KvFormat y : all) {
            tona::Hasher hx, hy;
            hash_kv_format(hx, h, x);
            hash_kv_format(hy, h, y);
            EXPECT((hx.digest() == hy.digest()) == (x == y));
        }
}

// The table behind TONA_KV_FORMAT (models/kv_choice.h): the starts of the platforms, and int4 gives the start and one
// notice (4-bit keys lose quality on prose)
void test_choice_table() {
    using tona::kv8::Request;
    using tona::kv8::resolve;
    EXPECT(resolve(kFormats, KvPlatform::Hip, Request::Auto).format == KvFormat::K8V4);
    EXPECT(resolve(kFormats, KvPlatform::Cuda, Request::Auto).format == KvFormat::K8V4);
    EXPECT(resolve(kFormats, KvPlatform::Metal, Request::K8V4).format == KvFormat::K8V4);
    const auto i4 = resolve(kFormats, KvPlatform::Hip, Request::Int4);
    EXPECT(i4.format == KvFormat::K8V4);
    EXPECT(i4.notice ==
           "Ministral 3 does not support TONA_KV_FORMAT=int4 on AMD; it supports f16, int8 and k8v4 and uses "
           "k8v4.");
}

}  // namespace

int main() {
    return tona::test::guard("ministral3_kv_format", [&] {
        test_row_sizes();
        test_platform_default();
        test_head_size_without_groups_keeps_f16();
        test_fingerprint();
        test_old_chat_format_is_not_found();
        test_choice_table();
        return tona::test::finish("ministral3_kv_format");
    });
}
