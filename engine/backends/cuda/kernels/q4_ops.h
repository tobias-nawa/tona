// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Multi-stream hyper-connection (HC), per-layer embedding (PLE), and MTP argument types and host launch declarations
// (kernels/tu/q4_ops.cu). Architecture-agnostic pure math (no ArchId or model headers).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_qsa_ops.h"

namespace tona::cuda::kern {

struct HcNormArgs {
    const float* R;
    const float* w;
    float* xn;
    __half* xn16;
    int d;
    int n_hc;
    float eps;
};

struct HcNormQ8Args {
    const float* R;
    const float* w;
    float* xn;
    int8_t* xq;
    Q8Meta* xmeta;
    int d;
    float eps;
};

struct HcMixArgs {
    const float* xn;
    const float* gate;
    float* mixed;
    __half* mixed16;
    int d;
    int n_hc;
};

struct HcMixQ8Args {
    const float* xn;
    const float* gate;
    float* mixed;
    int8_t* xq;
    Q8Meta* xmeta;
    int d;
    int n_hc;
};

struct HcCombineArgs {
    float* R;
    const float* y;
    const float* inject;
    int d;
    int n_hc;
    int nb;
};

struct MoeHcCombineArgs {
    MoeCombineArgs mc;
    float* R;
    const float* inject;
    int n_hc;
};

struct PleGateArgs {
    const float* R;
    const float* key;
    const float* val;
    const float* w_key;
    const float* w_qry;
    const float* w_conv;
    float* gated;
    float* normed;
    int d;
    int n_hc;
    float eps;
};

struct PleConvArgs {
    float* R;
    const float* gated;
    const float* normed;
    const float* cw;
    float* hist;  // [(K-1)*dil, hc_dim], oldest first
    int hc_dim;
    int k_size;
    int dil;
    int nb;
};

struct PleHistArgs {
    const float* normed;
    float* hist;
    int hc_dim;
    int k_size;
    int dil;
    int nb;
};

struct Q4MtpInArgs {
    const uint8_t* emb_table;
    uint32_t emb_type;
    int64_t emb_row_bytes;
    const float* enorm;      // [d]
    const float* hnorm;      // [n_hc * d]
    const float* h_in;       // [nb, n_hc, d]
    const uint8_t* h_valid;  // [nb]
    const int32_t* toks;     // [nb]
    float* mx_out;           // [nb, n_hc, 2*d]
    __half* mx_f16;          // optional [nb, n_hc, 2*d]
    int d;
    int n_hc;
    int nb;
    float eps;
};

void launch_bcast_hc(const float* emb, float* R, int d, int n_hc, int nb, cudaStream_t st);
void launch_hc_norm(const HcNormArgs& a, int nb, cudaStream_t st);
void launch_hc_norm_q8(const HcNormQ8Args& a, int n_hc, int nb, cudaStream_t st);
void launch_hc_silu_div(float* lo, __half* lo16, int n, float inv_hc, cudaStream_t st);
void launch_hc_silu_div_q8(float* lo, int8_t* xq, Q8Meta* xmeta, int total_subs, float inv_hc, cudaStream_t st);
void launch_hc_mix_gate(const HcMixArgs& a, int nb, cudaStream_t st);
void launch_hc_mix_gate_q8(const HcMixQ8Args& a, int nb, cudaStream_t st);
void launch_hc_combine(const HcCombineArgs& a, cudaStream_t st);
void launch_hc_combine_scalar(const HcCombineArgs& a, cudaStream_t st);
void launch_moe_hc_combine(const MoeHcCombineArgs& a, int nb, cudaStream_t st);
void launch_ple_gate_norm(const PleGateArgs& a, int nb, cudaStream_t st);
void launch_ple_conv_silu(const PleConvArgs& a, cudaStream_t st);
void launch_ple_hist_only(const PleHistArgs& a, cudaStream_t st);
void launch_q4_mtp_in(const Q4MtpInArgs& a, cudaStream_t st);

}  // namespace tona::cuda::kern
