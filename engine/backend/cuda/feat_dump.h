// Diagnostic for tools/fit_gate.py (TONA_FEAT_DUMP=<file>): per layer pass the router input x_l, the true router logits
// of layer l and the stale-gate logits of layer l + 1 (the router of l + 1 on x_l), as fp16. The tool fits the low-rank
// correction of the learned gate (gate_sidecar.h) from it. The file starts with the model hash, so the tool writes
// the sidecar for the right model. Slow (a host copy per layer): only for collecting data.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "backend/cuda/device.h"

namespace tona::cuda {

constexpr char kDumpMagic[8] = {'T', 'G', 'D', 'U', 'M', 'P', '0', '1'};

class FeatDump {
public:
    bool on() const { return f_ != nullptr; }
    ~FeatDump() {
        if (f_ != nullptr) std::fclose(f_);
    }

    void init(const char* path, size_t max_tokens, uint32_t d, uint32_t n_expert, uint32_t n_layer, uint64_t hash) {
        f_ = std::fopen(path, "wb");
        if (f_ == nullptr) return;
        d_ = d, e_ = n_expert;
        const uint32_t hdr[3] = {d, n_expert, n_layer};
        std::fwrite(kDumpMagic, 1, 8, f_);
        std::fwrite(&hash, 8, 1, f_);
        std::fwrite(hdr, 4, 3, f_);
        d_x_.alloc(max_tokens * d * sizeof(float));
        d_t_.alloc(max_tokens * n_expert * sizeof(float));
        d_s_.alloc(max_tokens * n_expert * sizeof(float));
        h_x_.alloc(max_tokens * d * sizeof(float));
        h_t_.alloc(max_tokens * n_expert * sizeof(float));
        h_s_.alloc(max_tokens * n_expert * sizeof(float));
    }
    // Before the lookahead matvec overwrites the logits of the layer
    void capture_true(const float* x, const float* true_logits, int nb, cudaStream_t st) {
        copy(d_x_.as<float>(), x, static_cast<size_t>(nb) * d_, st);
        copy(d_t_.as<float>(), true_logits, static_cast<size_t>(nb) * e_, st);
    }
    // After it, before the correction
    void capture_stale(const float* stale, int nb, cudaStream_t st) {
        copy(d_s_.as<float>(), stale, static_cast<size_t>(nb) * e_, st);
    }
    // Before the route event
    void d2h(int nb, cudaStream_t st) {
        host_copy(h_x_.as<float>(), d_x_.as<float>(), static_cast<size_t>(nb) * d_, st);
        host_copy(h_t_.as<float>(), d_t_.as<float>(), static_cast<size_t>(nb) * e_, st);
        host_copy(h_s_.as<float>(), d_s_.as<float>(), static_cast<size_t>(nb) * e_, st);
    }
    // After the route sync of layer l
    void write(uint32_t l, int nb) {
        std::vector<uint16_t> v;
        const auto put = [&](const float* p, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                const __half h = __float2half(p[i]);
                uint16_t u;
                std::memcpy(&u, &h, 2);
                v.push_back(u);
            }
        };
        const int32_t hdr[2] = {static_cast<int32_t>(l), nb};
        std::fwrite(hdr, 4, 2, f_);
        put(h_x_.as<float>(), static_cast<size_t>(nb) * d_);
        put(h_t_.as<float>(), static_cast<size_t>(nb) * e_);
        put(h_s_.as<float>(), static_cast<size_t>(nb) * e_);
        std::fwrite(v.data(), 2, v.size(), f_);
    }

private:
    static void copy(float* dst, const float* src, size_t n, cudaStream_t st) {
        cuda_check(cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyDeviceToDevice, st), "dump copy");
    }
    static void host_copy(float* dst, const float* src, size_t n, cudaStream_t st) {
        cuda_check(cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyDeviceToHost, st), "dump d2h");
    }
    std::FILE* f_ = nullptr;
    uint32_t d_ = 0, e_ = 0;
    DevBuf d_x_, d_t_, d_s_;
    PinnedBuf h_x_, h_t_, h_s_;
};

}  // namespace tona::cuda
