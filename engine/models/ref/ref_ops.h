// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Operations of the CPU reference as pure functions on spans and tensors, shared by the oracles of every architecture
// (docs/architecture/model-architectures.md section 3.6). Math in F32, dot products in double, weights dequantized row
// by row: slow and simple, the arithmetic the GPU kernels are checked against. An oracle composes these; it adds no
// math of its own that another architecture could share.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gguf/gguf.h"
#include "gguf/quant.h"

namespace tona::ref {

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }  // as ggml_softplus

// TONA_REF_Q8ACT=ggml: the oracle also rounds the way llama.cpp's CPU graph stores values (activations of BF16 weights
// to BF16, K, V and the attention mask to F16), for the block-wise comparison against it
bool ggml_emulation();
// Switches the int8 activation rounding of TONA_REF_Q8ACT=1 on or off at run time (tona-check --noise)
void set_q8_act(bool on);
// Test-only: while on, an oracle applies the fault TONA_REF_FAULT_LAYER / TONA_REF_FAULT_SCALE (its attention output of
// that layer times the scale), to show that a bound of tools/backend_mini_check.py catches a wrong scale in one layer
void set_fault(bool on);
bool fault_on();
// The fault on the mixer output y of layer l: y times TONA_REF_FAULT_SCALE when set_fault(true) and l is
// TONA_REF_FAULT_LAYER
void apply_fault(uint32_t l, std::vector<float>& y);
inline float round_f16(float x) { return fp16_to_fp32(fp32_to_fp16(x)); }  // portable: MSVC has no _Float16
inline float round_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

// One row (n elements from the start of row `row`) or the whole tensor as F32
std::vector<float> dequant(const TensorInfo& t, int64_t row, int64_t n);
std::vector<float> dequant_all(const TensorInfo& t);

// y = W x for a matrix in ggml order [in, out]; expert picks the slice of an [in, out, E] tensor
void matvec(const TensorInfo& w, const float* x, float* y, int64_t expert = 0);

// x <- x / sqrt(mean(x^2) + eps) * w (w may be null), as ggml_rms_norm followed by ggml_mul
void rms_norm(float* x, int64_t n, float eps, const float* w = nullptr);

// NeoX RoPE on the first n_rot dimensions: pairs (i, i + n_rot/2), theta_i = pos * base^(-2i/n_rot), with the YaRN
// table of backend/rope_yarn.h (TONA_ROPE_YARN) as on the GPU
void rope(float* x, int64_t n_rot, int64_t pos, float base);

enum class OutGate { Sigmoid, Silu };  // the Coder gates the readout with sigmoid(z), Qwen3.5/Ornith with silu(z)

// Gated DeltaNet, one token: per V head the state is decayed, corrected by the delta rule and read out with q, then the
// readout is RMS-normalized per head and gated by sigmoid(z) or silu(z) (out_gate). q and k are already L2-normalized
// per head; V head j uses K head j mod k_heads (the GGUF's head order).
struct DeltaNetInputs {
    const float *q, *k, *v;     // after conv and L2 norm: [k_heads x S], [k_heads x S], [v_heads x S]
    const float* z;             // output gate logits [v_heads x S]
    const float *beta, *alpha;  // raw projections [v_heads]
    const float *dt_bias, *a;   // ssm_dt.bias and ssm_a (decay rate), [v_heads]
    const float* norm_w;        // per-head readout norm [S]
    int64_t k_heads, v_heads, head_dim;
    float eps;
    OutGate out_gate = OutGate::Sigmoid;
};
// state: [v_heads][S (value)][S (key)], updated in place; o: [v_heads x S]
void deltanet_recurrence(const DeltaNetInputs& in, float* state, float* o);
// Kept out-of-line so GCC does not alter FMA/loop codegen in deltanet_block's causal conv.
void check_deltanet_conv(int64_t conv);

// Softmax attention of one query token over cached cells. K and V hold [position][n_head_kv x head_dim]; query head
// h reads KV head h / (n_head / n_head_kv). Returns [n_head x head_dim].
struct AttendShape {
    int64_t n_head, n_head_kv, head_dim;
};
std::vector<float> attend_cells(const AttendShape& s, const float* q, const std::vector<float>& K,
                                const std::vector<float>& V, const std::vector<int64_t>& cells);

// Router with softmax over all experts: the n_used most probable (ties by lower index), weights renormalized to sum 1
struct Routing {
    std::vector<int> experts;
    std::vector<float> weights;  // per chosen expert, same order
};
Routing route_softmax_topk(const std::vector<float>& logits, int64_t n_used);

// Test-only (tona-check --noise): the experts chosen at every router call of a step are recorded, and a second oracle
// replays them in the same order instead of choosing its own, so that two oracles that differ by rounding noise run the
// same experts and a router near-tie cannot send them apart. Both routers (softmax and sigmoid) honor it. The weights
// of a replayed set are computed by the router's own formula from the replaying oracle's logits. Not thread-safe.
struct RouteTape {
    enum class Mode { Off, Record, Replay } mode = Mode::Off;
    std::vector<std::vector<int>> sets;  // Record: appended; Replay: read from `next`
    size_t next = 0;
    int visits = 0, flips = 0;  // Replay: calls, and calls where the oracle's own choice differed
    void start(Mode m) { mode = m, next = 0, m == Mode::Record ? sets.clear() : void(); }
};
RouteTape& route_tape();
// Switches the int8 rounding of K and V (TONA_REF_Q8KV) like set_q8_act does for the activations
void set_q8_kv(bool on);

// down(silu(gate(x)) * up(x)) for one expert (expert 0 for a plain 2D tensor such as the shared expert)
std::vector<float> swiglu_expert(const TensorInfo& gate, const TensorInfo& up, const TensorInfo& down, const float* x,
                                 int64_t expert);

// Round to NVFP4 (E2M1 values, one E4M3 scale per 16 values, nearest even, saturate at 6), in place (Kolibri QAT)
float e4m3_round(float v);
void nvfp4_round(float* x, int64_t n);

}  // namespace tona::ref
