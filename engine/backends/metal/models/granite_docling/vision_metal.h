// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal GPU forward pass for the Granite Docling V2 SigLIP2 vision encoder, pixel-shuffle connector, DeepStack
// mergers, and optional density router.
#pragma once

#include <cstdint>
#include <vector>

#include "backends/metal/device.h"
#include "models/granite_docling/hparams.h"
#include "models/granite_docling/vision.h"

namespace tona::metal::gd {

struct VitWeight {
    Buf buf;
    bool is_f32 = false;
    uint32_t out_d = 0;
    uint32_t in_d = 0;
};

struct VitLayerBufs {
    Buf ln1_w, ln1_b;
    VitWeight q_w, k_w, v_w, o_w;
    Buf q_b, k_b, v_b, o_b;
    Buf ln2_w, ln2_b;
    VitWeight up_w, down_w;
    Buf up_b, down_b;
};

struct VitDsMergerBufs {
    Buf ln_w, ln_b;
    VitWeight fc1_w, fc2_w;
    Buf fc1_b, fc2_b;
};

struct VitConnPathBufs {
    VitWeight proj_w;
    std::vector<VitDsMergerBufs> deepstack_mergers;
};

struct VitRouterBufs {
    VitWeight att_w, fc1_w, fc2_w;
    Buf att_b, norm_w, norm_b, fc1_b, fc2_b;
};

struct VitGemmOp {
    const Buf& x;
    const VitWeight& w;
    const Buf& bias;
    const Buf& y;
    uint32_t m = 0;
    uint32_t ep = 0;
};

struct VitLnOp {
    const Buf& x;
    const Buf& w;
    const Buf& b;
    const Buf& y;
    uint32_t rows = 0;
    uint32_t dim = 0;
    float eps = 1e-5f;
};

struct TileGrid {
    uint32_t gh = 0;
    uint32_t gw = 0;
    uint32_t scale = 0;
    bool fine = false;
};

class VisionForward {
public:
    VisionForward(Device& dev, const GraniteDoclingVisionWeights& w, const GraniteDoclingVisionHparams& v);

    GraniteDoclingVisionOutput encode(const VisionTileInput& in);
    uint64_t weight_bytes() const { return weight_bytes_; }

private:
    struct ScratchDims {
        uint32_t n_patches = 0;
        uint32_t n_tokens = 0;
        uint32_t merged_d = 0;
    };

    VitWeight upload_mat(T t, uint32_t out_d, uint32_t in_d);
    Buf upload_vec(T t);
    VitConnPathBufs upload_path(const GraniteDoclingConnectorPathWeights& p, uint32_t scale);
    void ensure_scratch(uint32_t n_patches, uint32_t n_tokens, uint32_t merged_d);
    void gemm(Dispatch& d, const VitGemmOp& op);
    void layer_norm(Dispatch& d, const VitLnOp& op);
    void encode_vit_layer(Dispatch& d, uint32_t l, uint32_t n_patches);
    void encode_router(Dispatch& d, uint32_t n_patches);
    void encode_connector(Dispatch& d, const TileGrid& g);

    Device& dev_;
    GraniteDoclingVisionHparams v_;
    bool has_fine_ = false;
    bool has_router_ = false;
    uint64_t weight_bytes_ = 0;

    Buf dummy_bias_;
    VitWeight patch_w_;
    Buf patch_b_, pos_embd_dev_;
    std::vector<float> pos_embd_host_;
    std::vector<VitLayerBufs> layers_;
    Buf post_ln_w_, post_ln_b_;
    Buf conn_ln_in_w_, conn_ln_in_b_, conn_ln_mid_w_, conn_ln_mid_b_;
    VitWeight conn_mlp_fc2_w_;
    Buf conn_ln_out_w_, conn_ln_out_b_;
    VitConnPathBufs coarse_, fine_;
    VitRouterBufs router_;

    ScratchDims scratch_{};
    Buf patch_in_, pos_tmp_, hidden_, norm_buf_;
    Buf q_buf_, k_buf_, v_buf_, att_buf_, ffn_buf_;
    Buf shuf_buf_, proj_buf_, pos2d_buf_, out_buf_;
    Buf ds_h1_;
    std::vector<Buf> ds_shuf_, ds_out_;
    Buf router_att_, router_pool_, router_hid_, router_out_;
};

}  // namespace tona::metal::gd
