// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA tower encoder against the CPU reference on the tiny hand-written tower (F32 weights): resident and streamed
// placement, two image sizes. Row cosine and relative error stay far below the thresholds of the real tower because
// both sides compute in F32; the gap is the order of summation. Needs the GPU, no model.
#include <cmath>
#include <cstdio>

#include "backends/cuda/vision/encoder_cuda.h"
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

Plan plan_of(int w, int h) {
    Plan p;
    p.px_w = w, p.px_h = h, p.grid_w = w / 2, p.grid_h = h / 2;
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

}  // namespace

int main() {
    return tona::test::run("cuda_vision", [] {
        tona::test::TempDir tmp("gpuvision");
        tona::test::TinyTower two;
        two.n_layer = 2;  // streamed placement holds one layer, resident both
        tona::test::write_tiny_mmproj(tmp.path() / "t.gguf", two);
        const Mmproj m((tmp.path() / "t.gguf").string());
        size_t resident = 0;
        for (const TowerPlacement where : {TowerPlacement::Resident, TowerPlacement::Streamed}) {
            CudaEncoder enc(m, where);
            if (where == TowerPlacement::Resident) resident = enc.resident_bytes();
            // Streamed: the buffers of the layer in flight come with the first image, so only the merger is held now
            const int64_t planned = tower_vram(m, 1, where == TowerPlacement::Resident).weights;
            if (where == TowerPlacement::Resident)
                EXPECT(int64_t(enc.resident_bytes()) == planned);
            else
                EXPECT(int64_t(enc.resident_bytes()) < planned);
            EXPECT(enc.resident_bytes() > 0 && (where == TowerPlacement::Resident || enc.resident_bytes() < resident));
            for (const int side : {8, 32}) {
                const Image img = gradient(side, side);
                const Plan p = plan_of(side, side);
                const std::vector<float> rows = enc.encode(img, p);
                // Bit-exactness record for refactors of the encoder: the same digest before and after
                printf("rows sha256 %s side %d %s\n", sha256_hex(rows.data(), rows.size() * sizeof(float)).c_str(),
                       side, where == TowerPlacement::Resident ? "resident" : "streamed");
                compare(rows, encode_ref(m, img, p), m.dims().proj_dim);
            }
        }
    });
}
