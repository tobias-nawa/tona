// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA tower encoder against the CPU reference on the tiny hand-written tower (F32 weights): resident and streamed
// placement, two image sizes. Row cosine and relative error stay far below the thresholds of the real tower because
// both sides compute in F32; the gap is the order of summation. Needs the GPU, no model.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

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

// The same image in memory lent for the call: the rows are those of the allocating path, and the range was used
// (garbage written beyond what the encode touches stays; the sentinel after the range must survive)
void check_lent(CudaEncoder& enc, const Mmproj& m, const Image& img, const Plan& p, const std::vector<float>& want) {
    const int64_t lent = tower_vram(m, p.tokens(), false).lent();
    const size_t sentinel = 4096;
    void* range = nullptr;
    EXPECT(cudaMalloc(&range, size_t(lent) + sentinel) == cudaSuccess);
    EXPECT(cudaMemset(range, 0, size_t(lent) + sentinel) == cudaSuccess);
    enc.set_scratch(range, size_t(lent));
    const std::vector<float> rows = enc.encode(img, p);
    enc.set_scratch(nullptr, 0);
    EXPECT(rows == want);
    std::vector<uint8_t> host(size_t(lent) + sentinel);
    EXPECT(cudaMemcpy(host.data(), range, host.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    bool touched = false, clean = true;
    for (size_t i = 0; i < size_t(lent); i++) touched = touched || host[i] != 0;
    for (size_t i = size_t(lent); i < host.size(); i++) clean = clean && host[i] == 0;
    EXPECT(touched);
    EXPECT(clean);
    EXPECT(enc.resident_bytes() == 0);
    (void)cudaFree(range);
}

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
            // Streamed: the matrices and the buffers of an image exist only while it is encoded
            const int64_t planned = tower_vram(m, 1, where == TowerPlacement::Resident).weights;
            if (where == TowerPlacement::Resident)
                EXPECT(int64_t(enc.resident_bytes()) == planned && enc.resident_bytes() > 0);
            else
                EXPECT(enc.resident_bytes() == 0);
            for (const int side : {8, 32}) {
                const Image img = gradient(side, side);
                const Plan p = plan_of(side, side);
                const std::vector<float> rows = enc.encode(img, p);
                // Bit-exactness record for refactors of the encoder: the same digest before and after
                printf("rows sha256 %s side %d %s\n", sha256_hex(rows.data(), rows.size() * sizeof(float)).c_str(),
                       side, where == TowerPlacement::Resident ? "resident" : "streamed");
                compare(rows, encode_ref(m, img, p), m.dims().proj_dim);
                if (where == TowerPlacement::Streamed) check_lent(enc, m, img, p, rows);
            }
        }
    });
}
