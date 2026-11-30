#include <cstring>

#include "gpu/forward_util.h"
#include "gpu/inkling/weights.h"
#include "model/quant.h"

namespace tona::gpu::inkling {

void* Weights::device(size_t bytes) {
    void* p;
    HIPCHECK(hipMalloc(&p, bytes + kMatvecReadPad));
    allocs.push_back(p);
    vram += bytes;
    return p;
}

Weights::~Weights() {
    for (void* p : allocs) (void)hipFree(p);
}

DevMat Weights::mat(const TensorInfo* t) {
    if (!t) return {};
    void* p = device(t->bytes);
    HIPCHECK(hipMemcpy(p, t->data, t->bytes, hipMemcpyHostToDevice));
    return {p, t->type, (int64_t)t->dims[0], (int64_t)t->dims[1]};
}

DevExperts Weights::experts(const TensorInfo* t) {
    const DevMat m = mat(t);
    return {static_cast<const uint8_t*>(m.w), t->type, m.in, m.rows, bytes_per_expert(t)};
}

const float* Weights::f32(const TensorInfo* t) {
    if (!t) return nullptr;
    std::vector<float> v(t->elements());
    dequantize_row(t->type, t->data, v.data(), (int64_t)v.size());
    float* p = static_cast<float*>(device(v.size() * sizeof(float)));
    HIPCHECK(hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
    return p;
}

void Weights::layer(const Inkling2LoopModel& m, uint32_t il) {
    const Inkling2Layer& S = m.layers()[il];
    DevLayer& L = layers[il];
    L.local = S.local;
    L.q = mat(S.q), L.k = mat(S.k), L.v = mat(S.v), L.o = mat(S.o), L.gate = mat(S.gate);
    L.rel = mat(S.rel), L.sink = mat(S.sink);
    L.k_conv_proj = mat(S.k_conv_proj), L.v_conv_proj = mat(S.v_conv_proj);
    L.attn_norm = f32(S.attn_norm), L.q_inp_norm = f32(S.q_inp_norm);
    L.k_inp_norm = f32(S.k_inp_norm), L.v_inp_norm = f32(S.v_inp_norm);
    L.q_clip = f32(S.q_clip), L.rel_bias = f32(S.rel_bias), L.rel_clip = f32(S.rel_clip);
    L.k_conv = f32(S.k_conv), L.v_conv = f32(S.v_conv);
    L.post_conv = f32(S.post_conv), L.ffn_post_conv = f32(S.ffn_post_conv);
    L.attn_res_query = f32(S.attn_res_query), L.ffn_res_query = f32(S.ffn_res_query), L.ffn_norm = f32(S.ffn_norm);
    L.router = mat(S.moe.router), L.router_bias = f32(S.moe.router_bias);
    L.gate_up = experts(S.moe.gate_exps), L.down = experts(S.moe.down_exps);
    if (!S.loop.msg_query) return;
    L.msg_query = f32(S.loop.msg_query);
    for (int c = 0; c < 4; c++) L.ctrl[c] = {mat(S.loop.down[c]), mat(S.loop.gain[c]), mat(S.loop.forget[c])};
}

Weights::Weights(const Inkling2LoopModel& m) : layers(m.layers().size()) {
    for (uint32_t il = 0; il < layers.size(); il++) layer(m, il);
    tok_norm = f32(m.tok_embd_norm());
    output_norm = f32(m.output_norm());
    output_res_query = f32(m.output_res_query());
    output = mat(m.output());
    tok_embd = m.tok_embd()->data;
}

}  // namespace tona::gpu::inkling
