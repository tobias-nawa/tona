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

        // Inkling2v, Pixtral, and Nemotron Omni VRAM formulas
        tona::test::write_tiny_inkling2v(tmp.path() / "ik.gguf", t);
        const Mmproj mik((tmp.path() / "ik.gguf").string());
        const TowerVram ik_r = tower_vram(mik, 5, true), ik_s = tower_vram(mik, 5, false);
        EXPECT(ik_r.weights > ik_s.weights && ik_s.lendable && ik_s.held() == ik_s.params);
        EXPECT(ik_r.workspace == (n + 1) * (6 * E + F) * 4 + (n + 1) * 8 + 5 * proj * 4);
        EXPECT(tower_vram(mik, 0, true).workspace == 0);

        tona::test::write_tiny_pixtral(tmp.path() / "px.gguf", t);
        const Mmproj mpx((tmp.path() / "px.gguf").string());
        const TowerVram px_r = tower_vram(mpx, 5, true), px_s = tower_vram(mpx, 5, false);
        EXPECT(px_r.weights > px_s.weights && px_s.lendable && px_s.held() == px_s.params);
        EXPECT(px_r.workspace == n * (6 * E + 2 * F) * 4 + n * 8 + int64_t{3} * 5 * proj * 4);

        tona::test::write_tiny_nemotron_omni(tmp.path() / "nm.gguf", t);
        const Mmproj mnm((tmp.path() / "nm.gguf").string());
        const TowerVram nm_r = tower_vram(mnm, 5, true), nm_s = tower_vram(mnm, 5, false);
        EXPECT(nm_r.weights > nm_s.weights && nm_s.lendable && nm_s.held() == nm_s.params);
        EXPECT(nm_r.workspace == (n + t.n_registers) * (6 * E + F) * 4 + 5 * (t.mlp_inter + proj) * 4);
    });
}
