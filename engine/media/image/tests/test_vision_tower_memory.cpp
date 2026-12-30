// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The VRAM formula of the GPU tower encoders on the tiny tower: every term by hand, resident and streamed.
#include "media/image/gpu/tower_memory.h"
#include "media/image/tests/vision_fixture.h"
#include "testing/test_support.h"

using namespace tona::vision;

int main() {
    return tona::test::run("vision_tower_memory", [] {
        tona::test::TempDir tmp("towermem");
        tona::test::TinyTower t;  // E 8, F 16, proj 6, F32 weights
        t.n_layer = 3;
        tona::test::write_tiny_mmproj(tmp.path() / "t.gguf", t);
        const Mmproj m((tmp.path() / "t.gguf").string());
        const int64_t E = 8, F = 16, proj = 6, M = 4 * E;
        const int64_t layer = (E * 3 * E + E * E + E * F + F * E) * 4;
        const int64_t merger = (M * M + M * proj) * 4;
        const int64_t params = 3 * (E + E + 3 * E + E + E + E + F + E) * 4 + (E + E + M + proj) * 4;
        const TowerVram res = tower_vram(m, 5, true), str = tower_vram(m, 5, false);
        EXPECT(res.weights == 3 * layer + merger);
        EXPECT(str.weights == layer + merger);
        EXPECT(res.params == params && str.params == params);
        const int64_t n = 20;  // 5 rows of the language model are 20 patches
        EXPECT(res.workspace == n * (6 * E + F) * 4 + n * 8 + 5 * proj * 4);
        EXPECT(res.total() == res.weights + res.params + res.workspace);
        // Streamed: everything but the F32 parameters can be lent for one image, a resident tower holds its matrices
        EXPECT(!res.lendable && res.lent() == 0 && res.held() == res.total());
        EXPECT(str.lendable && str.held() == str.params);
        EXPECT(str.lent() >= str.weights + str.workspace &&
               str.lent() - str.weights - str.workspace <= int64_t{16} * 256);
        EXPECT(tower_vram(m, 0, true).workspace == 0);
        EXPECT(tower_vram(m, 10, true).workspace == 2 * res.workspace);
    });
}
