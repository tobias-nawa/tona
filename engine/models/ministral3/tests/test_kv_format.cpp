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
    EXPECT(kv_default(KvPlatform::Cuda) == KvFormat::Int8);
    EXPECT(kv_default(KvPlatform::Metal) == KvFormat::Int8);
    EXPECT(kv_default(KvPlatform::Cpu) == KvFormat::Int8);
    EXPECT(kv_format_for(real_shape(), KvPlatform::Hip) == KvFormat::K8V4 || tona::env::text("TONA_MINISTRAL_KV"));
}

void test_head_size_without_groups_keeps_f16() {
    auto h = real_shape();
    h.head_dim = 100;
    EXPECT(kv_format_for(h) == KvFormat::F16);
    EXPECT(kv_format_for(real_shape()) == kv_format());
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

}  // namespace

int main() {
    test_row_sizes();
    test_platform_default();
    test_head_size_without_groups_keeps_f16();
    test_fingerprint();
    return tona::test::finish("ministral3_kv_format");
}
