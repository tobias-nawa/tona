// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 (kolibri1) as an ArchProgram: sandwich RMSNorm, 40 sliding-window ring-KV layers (full 128-dim NeoX
// RoPE), 10 token-level NVFP4 indexed sparse layers (NoPE, shared KV from layers 4/19/24/29), 2 leading dense SwiGLU
// layers and 48 MoE layers (384 experts, top-6 raw-logit sigmoid+bias unrenormalized, ungated shared expert).
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "backends/hip/runtime/arch_program.h"
#include "backends/hip/runtime/mega_build.h"
#include "core/memory/kv_rows.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::gpu {

struct Kolibri1PfRes;

void kolibri1_check_shapes(const Kolibri1Model& m, const backend::ExpertLayout& experts);

class Kolibri1Program final : public ArchProgram {
public:
    // The row of core/memory/kv_rows.h, so the table and this program name the same number
    int max_agents() const override { return kvrows::engine_slots("bienenelfe-1.1-iq2_xs", kvrows::Backend::Hip); }
    explicit Kolibri1Program(ProgramBuilder& pb);
    void alloc_buffers() override;
    void build_target() override;
    void build_mtp() override;
    void build_drafter() override;

private:
    struct Dims {
        int d, dense_ff, ff, sff, ne;
        int nh, nkv, hd, win, rcap;
        int topk, pblk, pblks, max_blk;
        float eps, base;
    };
    struct Bufs {
        float *R[2] = {nullptr, nullptr}, *xn = nullptr, *y = nullptr;
        Q8Vec qxn{};
        float *t_q = nullptr, *t_k = nullptr, *t_v = nullptr, *t_o = nullptr, *attn_part = nullptr;
        Q8Vec q_o{};
        uint8_t* q_route = nullptr;
        uint8_t* pool_mask = nullptr;
        float* scores = nullptr;
        int32_t* cells = nullptr;
        float *dg = nullptr, *du = nullptr, *dact = nullptr;
        Q8Vec q_dact{};
        int act_n = 0;
        float *eg = nullptr, *eu = nullptr, *act = nullptr;
        Q8Vec q_act{};
        float *ed = nullptr, *sh_d = nullptr, *router_out = nullptr, *pred_out = nullptr;
    };

    static Dims dims_of(const Kolibri1Hparams& h, int64_t max_ctx);

    void alloc_streams();
    void alloc_attn_buffers();
    void setup_kv();
    void alloc_moe_buffers();

    void layer(uint32_t l);
    void layer_sliding(uint32_t l, const Kolibri1Layer& S);
    void layer_sparse(uint32_t l, const Kolibri1Layer& S);
    void layer_dense_ffn(uint32_t l, const Kolibri1Layer& S);
    void layer_moe(uint32_t l, uint32_t ord, const Kolibri1Layer& S);
    void set_route_policy(uint32_t ord, const MoeWeights& W);
    std::pair<const void*, uint32_t> router_weights(uint32_t ord);
    void shared(uint32_t l, uint32_t ord, const MoeWeights& S);
    void head();

    ProgramBuilder& pb_;
    Mega& g_;
    const Kolibri1Model& m_;
    const Kolibri1Hparams& h_;
    const Dims dm_;
    Bufs b_;
    int cur_ = 0;  // active residual buffer index in b_.R[2]
    Kolibri1PfRes* res_ = nullptr;
    std::vector<std::pair<const void*, uint32_t>> router_dev_;
    std::vector<uint8_t*> sparse_kv_;
    std::vector<uint8_t*> sparse_blk_;
    std::vector<float*> sparse_raw_;
};

}  // namespace tona::gpu
