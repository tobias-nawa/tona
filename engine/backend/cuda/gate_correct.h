// The learned gate on the device: the matrices of the sidecar (gate_sidecar.h) and the two kernels that add the
// correction to the stale-gate logits of the lookahead. Off (the stale gate stays) without a sidecar file, with
// TONA_GATE=0, and when the file belongs to another model.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "backend/cuda/device.h"
#include "backend/cuda/gate_sidecar.h"
#include "backend/cuda/kernels/gate_lowrank.h"
#include "backend/env.h"

namespace tona::cuda {

class GateCorrection {
public:
    // Reads `<model>.gate` next to the model when it exists. `engine` names the log line.
    void load(const Gguf& g, uint32_t d, uint32_t n_expert, uint32_t n_layer, int max_tokens, const char* engine) {
        if (env::integer("TONA_GATE", 1) == 0) return;
        const std::string path = gate_sidecar_path(g);
        if (!std::filesystem::exists(path)) return;
        GateFile f;
        std::string why;
        if (!read_gate_file(path, GateModel{gate_model_hash(g), d, n_expert, n_layer}, f, why)) {
            std::fprintf(stderr, "cuda %s: learned gate %s ignored, stale gate stays: %s\n", engine, path.c_str(),
                         why.c_str());
            return;
        }
        d_a_.alloc(f.a.size() * 2);
        d_b_.alloc(f.b.size() * 2);
        d_t_.alloc(static_cast<size_t>(max_tokens) * f.rank * sizeof(float));
        cuda_check(cudaMemcpy(d_a_.raw(), f.a.data(), f.a.size() * 2, cudaMemcpyHostToDevice), "gate a");
        cuda_check(cudaMemcpy(d_b_.raw(), f.b.data(), f.b.size() * 2, cudaMemcpyHostToDevice), "gate b");
        f_ = std::move(f);
        on_ = true;
        std::fprintf(stderr, "cuda %s: learned gate rank %u, %u layers (%s)\n", engine, f_.rank, f_.n_pairs,
                     path.c_str());
    }
    bool on() const { return on_; }

    // Adds the correction for the pair (l, l + 1) to the logits of nb tokens whose router input is x
    void apply(uint32_t l, const float* x, float* logits, int nb, cudaStream_t st) const {
        const auto* a = static_cast<const __half*>(d_a_.raw()) + static_cast<size_t>(l) * f_.a_per();
        const auto* b = static_cast<const __half*>(d_b_.raw()) + static_cast<size_t>(l) * f_.b_per();
        float* t = d_t_.as<float>();
        kern::k_gate_project<<<dim3(f_.rank, nb), 128, 0, st>>>(a, x, t, static_cast<int>(f_.d),
                                                                static_cast<int>(f_.rank));
        kern::k_gate_expand<<<nb, 256, 0, st>>>(b, t, logits, static_cast<int>(f_.n_expert), static_cast<int>(f_.rank));
    }

private:
    bool on_ = false;
    GateFile f_;
    DevBuf d_a_, d_b_, d_t_;
};

}  // namespace tona::cuda
