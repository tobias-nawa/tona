// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP tower encoder against the CPU reference across all four projector families (qwen3vl_merger, inkling2v, pixtral,
// nemotron_omni): resident and streamed placement, lent scratch with sentinel check, and multiple image sizes.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "backends/hip/vision/encoder_hip.h"
#include "media/image/gpu/tower_memory.h"
#include "media/image/sha256.h"
#include "media/image/tests/vision_fixture.h"
#include "testing/test_support.h"

using namespace tona::vision;

namespace {

Image gradient(int w, int h) {
    Image im;
    im.w = w, im.h = h;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++) im.rgb.push_back(uint8_t((x * 17 + y * 29 + c * 61) % 256));
    return im;
}

Plan plan_of(const Mmproj& m, int w, int h, int rw = 0, int rh = 0) {
    Plan p;
    p.px_w = w, p.px_h = h, p.grid_w = w / m.dims().patch, p.grid_h = h / m.dims().patch;
    p.resize_w = rw, p.resize_h = rh;
    if (m.kind() == ProjectorKind::Pixtral) p.extra_rows = p.grid_h / 2 - 1;
    return p;
}

void compare(const std::vector<float>& a, const std::vector<float>& b, int width) {
    EXPECT(a.size() == b.size());
    for (size_t r = 0; r * width < a.size(); r++) {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < width; i++) {
            const double x = a[r * width + i], y = b[r * width + i];
            dot += x * y, na += x * x, nb += y * y;
        }
        EXPECT(dot / std::sqrt(na * nb) > 0.9999);
    }
    for (size_t i = 0; i < a.size(); i++) EXPECT(std::abs(a[i] - b[i]) < 1e-3 * (1.0 + std::abs(a[i])));
}

// The same image in memory lent for the call: the rows match the allocating path, and the sentinel survives.
void check_lent(HipEncoder& enc, const Mmproj& m, const Image& img, const Plan& p, const std::vector<float>& want) {
    const int64_t lent = tower_vram(m, p.tokens(), false).lent();
    const size_t sentinel = 4096;
    void* range = nullptr;
    EXPECT(hipMalloc(&range, size_t(lent) + sentinel) == hipSuccess);
    EXPECT(hipMemset(range, 0, size_t(lent) + sentinel) == hipSuccess);
    enc.set_scratch(range, size_t(lent));
    const std::vector<float> rows = enc.encode(img, p);
    enc.set_scratch(nullptr, 0);
    EXPECT(rows == want);
    std::vector<uint8_t> host(size_t(lent) + sentinel);
    EXPECT(hipMemcpy(host.data(), range, host.size(), hipMemcpyDeviceToHost) == hipSuccess);
    bool touched = false, clean = true;
    for (size_t i = 0; i < size_t(lent); i++) touched = touched || host[i] != 0;
    for (size_t i = size_t(lent); i < host.size(); i++) clean = clean && host[i] == 0;
    EXPECT(touched);
    EXPECT(clean);
    EXPECT(enc.resident_bytes() == 0);
    (void)hipFree(range);
}

void verify_side(HipEncoder& enc, const Mmproj& m, TowerPlacement where, int side) {
    const bool pad = (m.kind() == ProjectorKind::Inkling2v && side == 8);
    const int rw = pad ? 5 : side, rh = pad ? 7 : side;
    const Image img = gradient(rw, rh);
    const Plan p = plan_of(m, side, side, pad ? rw : 0, pad ? rh : 0);
    const std::vector<float> rows = enc.encode(img, p);
    printf("%s rows sha256 %s side %d %s\n", m.projector().c_str(),
           sha256_hex(rows.data(), rows.size() * sizeof(float)).c_str(), side,
           where == TowerPlacement::Resident ? "resident" : "streamed");
    compare(rows, encode_ref(m, img, p), m.dims().proj_dim);
    if (where == TowerPlacement::Streamed) check_lent(enc, m, img, p, rows);
}

void verify_tower(const Mmproj& m) {
    for (const TowerPlacement where : {TowerPlacement::Resident, TowerPlacement::Streamed}) {
        HipEncoder enc(m, where);
        const int64_t planned = tower_vram(m, 1, where == TowerPlacement::Resident).weights;
        if (where == TowerPlacement::Resident)
            EXPECT(int64_t(enc.resident_bytes()) == planned && enc.resident_bytes() > 0);
        else
            EXPECT(enc.resident_bytes() == 0);
        for (const int side : {8, 32}) verify_side(enc, m, where, side);
    }
}

}  // namespace

int main() {
    return tona::test::run("gpu_vision", [] {
        tona::test::TempDir tmp("gpuvision");
        tona::test::TinyTower two;
        two.n_layer = 2;  // streamed placement holds one layer, resident both
        tona::test::write_tiny_mmproj(tmp.path() / "qwen.gguf", two);
        tona::test::write_tiny_inkling2v(tmp.path() / "ik.gguf", two);
        tona::test::write_tiny_pixtral(tmp.path() / "px.gguf", two);
        tona::test::write_tiny_nemotron_omni(tmp.path() / "nm.gguf", two);
        verify_tower(Mmproj((tmp.path() / "qwen.gguf").string()));
        verify_tower(Mmproj((tmp.path() / "ik.gguf").string()));
        verify_tower(Mmproj((tmp.path() / "px.gguf").string()));
        verify_tower(Mmproj((tmp.path() / "nm.gguf").string()));
    });
}
