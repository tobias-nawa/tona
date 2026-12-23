// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backends/hip/kernels/forward_util.h"
#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/platform/gtt.h"
#include "backends/hip/runtime/inkling/device_arena.h"
#include "backends/hip/runtime/inkling/shape_check.h"
#include "backends/hip/runtime/inkling/weights.h"
#include "base/env.h"
#include "gguf/quant.h"

namespace tona::gpu::inkling {

void* Weights::device(size_t bytes) {
    void* p = arena.alloc(bytes, arena_block_bytes());
    vram += bytes;
    return p;
}

const uint8_t* Weights::alloc_host_mapped(size_t bytes, void*& host_out) {
    const size_t total = bytes + kMatvecReadPad;
    const int64_t room = tona::gpu::gtt_room();
    if (room == INT64_MAX || (int64_t)(host_bytes + total) <= room) {
        void* h = nullptr;
        if (hipHostMalloc(&h, total, hipHostMallocMapped | hipHostMallocNonCoherent) == hipSuccess && h) {
            host_allocs.push_back(h);
            host_out = h;
            host_bytes += bytes;
            void* dev = nullptr;
            HIPCHECK(hipHostGetDevicePointer(&dev, h, 0));
            return static_cast<const uint8_t*>(dev);
        }
    }
    void* h = tona::gpu::register_host_memory(total);
    used_registered_host = true;
    host_out = h;
    host_bytes += bytes;
    void* dev = nullptr;
    HIPCHECK(hipHostGetDevicePointer(&dev, h, 0));
    return static_cast<const uint8_t*>(dev);
}

void Weights::release_all() noexcept {
    for (void* p : host_allocs) (void)hipHostFree(p);
    host_allocs.clear();
    if (used_registered_host) {
        tona::gpu::release_registered_host_memory();
        used_registered_host = false;
    }
    arena.release();
}

Weights::~Weights() { release_all(); }

DevMat Weights::mat(const TensorInfo* t, bool cache_fp8) {
    if (!t) return {};
    if (!inkling_mat_aligned(t->type, static_cast<int64_t>(t->dims[0])))
        throw std::runtime_error("HIP inkling: quantized matrix row length must be a positive multiple of 32");
    void* p = device(t->bytes);
    HIPCHECK(hipMemcpy(p, t->data, t->bytes, hipMemcpyHostToDevice));
    DevMat dm{p, t->type, (int64_t)t->dims[0], (int64_t)t->dims[1]};
    if (cache_fp8 && (dm.in % 64) == 0 && dm.in <= 8192 && dequant_f16_supported(dm.type)) {
        auto* w8 = static_cast<uint8_t*>(device((size_t)dm.rows * (size_t)dm.in));
        auto* sw8 = static_cast<float*>(device((size_t)dm.rows * sizeof(float)));
        dequant_fp8({dm.type, dm.rows, dm.in, dm.in}, dm.w, w8, sw8, nullptr);
        dm.w8 = w8, dm.sw8 = sw8;
    }
    return dm;
}

// An F32 matrix of the file that is a widened BF16 matrix (the low 16 bits of every value are zero: the checkpoint
// stores the controllers and routers as BF16) is kept as BF16 in VRAM: half the bytes per decode pass, the same values.
// Any other matrix stays as it is.
DevMat Weights::mat_small(const TensorInfo* t) {
    static const bool bf16 = tona::env::integer("TONA_INKLING_BF16", 1) != 0;
    if (!t || !bf16 || t->type != 0) return mat(t);
    const size_t n = t->elements();
    const uint32_t* src = reinterpret_cast<const uint32_t*>(t->data);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; i++) {
        if (src[i] & 0xffffu) return mat(t);
        v[i] = (uint16_t)(src[i] >> 16);
    }
    void* p = device(n * 2);
    HIPCHECK(hipMemcpy(p, v.data(), n * 2, hipMemcpyHostToDevice));
    return {p, 30, (int64_t)t->dims[0], (int64_t)t->dims[1]};
}

DevExperts Weights::experts(const TensorInfo* t, int vram_n, const std::vector<int>& hot_first) {
    if (!inkling_mat_aligned(t->type, static_cast<int64_t>(t->dims[0])))
        throw std::runtime_error("HIP inkling: quantized expert row length must be a positive multiple of 32");
    const size_t ebytes = bytes_per_expert(t);
    const int E = (int)t->dims[2];
    vram_n = std::clamp(vram_n, 0, E);
    if (vram_n >= E) {
        const DevMat m = mat(t);
        return {static_cast<const uint8_t*>(m.w), nullptr, nullptr, t->type, m.in, m.rows, ebytes};
    }
    const auto* src = static_cast<const uint8_t*>(t->data);
    std::vector<int> slot((size_t)E, -1);  // device slot of a resident expert, in the order of hot_first
    for (int i = 0; i < vram_n; i++) slot[(size_t)hot_first[(size_t)i]] = i;
    uint8_t* vram_buf = nullptr;
    if (vram_n > 0) {
        vram_buf = static_cast<uint8_t*>(device((size_t)vram_n * ebytes));
        for (int e = 0; e < E; e++)
            if (slot[(size_t)e] >= 0)
                HIPCHECK(hipMemcpy(vram_buf + (size_t)slot[(size_t)e] * ebytes, src + (size_t)e * ebytes, ebytes,
                                   hipMemcpyHostToDevice));
    }
    const int host_n = E - vram_n;
    const size_t hb = (size_t)host_n * ebytes;
    void* host_cpu = nullptr;
    const uint8_t* host_dev = alloc_host_mapped(hb, host_cpu);
    host_ptr_tables.emplace_back((size_t)E);
    std::vector<const uint8_t*>& htab = host_ptr_tables.back();
    int host_slot = 0;
    for (int e = 0; e < E; e++) {
        if (slot[(size_t)e] >= 0) {
            htab[(size_t)e] = vram_buf + (size_t)slot[(size_t)e] * ebytes;
            continue;
        }
        std::memcpy(static_cast<uint8_t*>(host_cpu) + (size_t)host_slot * ebytes, src + (size_t)e * ebytes, ebytes);
        htab[(size_t)e] = host_dev + (size_t)host_slot * ebytes;
        host_slot++;
    }
    void* dtab = device((size_t)E * sizeof(const uint8_t*));
    HIPCHECK(hipMemcpy(dtab, static_cast<const void*>(htab.data()), (size_t)E * sizeof(const uint8_t*),
                       hipMemcpyHostToDevice));
    return {vram_buf,
            static_cast<const uint8_t* const*>(dtab),
            htab.data(),
            t->type,
            (int64_t)t->dims[0],
            (int64_t)t->dims[1],
            ebytes,
            vram_buf ? vram_buf + (size_t)vram_n * ebytes : nullptr};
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
    const bool fp8 = fp8_core_ && il >= m.hp().loop_start && il < m.hp().loop_end;
    L.local = S.local;
    L.q = mat(S.q, fp8), L.k = mat(S.k, fp8), L.v = mat(S.v, fp8), L.o = mat(S.o, fp8), L.gate = mat(S.gate, fp8);
    L.rel = mat_small(S.rel), L.sink = mat_small(S.sink);
    L.k_conv_proj = mat_small(S.k_conv_proj), L.v_conv_proj = mat_small(S.v_conv_proj);
    L.attn_norm = f32(S.attn_norm), L.q_inp_norm = f32(S.q_inp_norm);
    L.k_inp_norm = f32(S.k_inp_norm), L.v_inp_norm = f32(S.v_inp_norm);
    L.q_clip = f32(S.q_clip), L.rel_bias = f32(S.rel_bias), L.rel_clip = f32(S.rel_clip);
    L.k_conv = f32(S.k_conv), L.v_conv = f32(S.v_conv);
    L.post_conv = f32(S.post_conv), L.ffn_post_conv = f32(S.ffn_post_conv);
    L.attn_res_query = f32(S.attn_res_query), L.ffn_res_query = f32(S.ffn_res_query), L.ffn_norm = f32(S.ffn_norm);
    L.router = mat_small(S.moe.router), L.router_bias = f32(S.moe.router_bias);
    const int vram_n = il < vram_experts_per_layer.size() ? vram_experts_per_layer[il] : (int)m.hp().n_expert;
    L.gate_up = experts(S.moe.gate_exps, vram_n, expert_order.hot_first[il]);
    L.down = experts(S.moe.down_exps, vram_n, expert_order.hot_first[il]);
    if (!S.loop.msg_query) return;
    L.msg_query = f32(S.loop.msg_query);
    for (int c = 0; c < 4; c++)
        L.ctrl[c] = {mat_small(S.loop.down[c]), mat_small(S.loop.gain[c]), mat_small(S.loop.forget[c])};
}

namespace {

// The device bytes the constructor will ask for, before the first upload: the dense weights, the experts that stay in
// VRAM, and the padding after each buffer (a matrix may take up to three buffers with the FP8 copy)
size_t expected_device_bytes(const Inkling2LoopModel& m, const std::vector<int>& vram_experts) {
    size_t dense = 0, expert_total = 0;
    for (const TensorInfo& t : m.gguf().tensors()) dense += t.bytes;
    dense -= m.tok_embd()->bytes;
    size_t experts_in_vram = 0;
    for (size_t il = 0; il < m.layers().size(); il++) {
        const Inkling2Layer& L = m.layers()[il];
        size_t b = (L.moe.gate_exps ? L.moe.gate_exps->bytes : 0) + (L.moe.down_exps ? L.moe.down_exps->bytes : 0);
        const size_t n = std::max<size_t>(1, m.hp().n_expert);
        expert_total += b;
        experts_in_vram += b / n * (size_t)std::clamp<int>(vram_experts[il], 0, (int)n);
    }
    const size_t per_buffer = kMatvecReadPad + DeviceArena::kSliceAlign;
    return dense - expert_total + experts_in_vram + 3 * m.gguf().tensors().size() * per_buffer;
}

}  // namespace

Weights::Weights(const Inkling2LoopModel& m, std::vector<int> vram_experts_by_layer, bool fp8_core_cache)
    : layers(m.layers().size()),
      vram_experts_per_layer(vram_experts_by_layer.empty() ? std::vector<int>(m.layers().size(), (int)m.hp().n_expert)
                                                           : std::move(vram_experts_by_layer)),
      fp8_core_(fp8_core_cache) {
    expert_order = tona::inkling::expert_pick_order(m);
    if (env::text("TONA_EXPERT_PROFILE_OUT")) {  // what a profile built from this run belongs to
        const auto k = tona::inkling::expert_profile_key(m);
        std::fprintf(stderr, "inkling experts: profile key layers %u experts %u type %u in %u rows %u\n", k.layers,
                     k.experts, k.type, k.in, k.rows);
    }
    if (vram_experts_per_layer.size() != layers.size())
        vram_experts_per_layer.resize(layers.size(), (int)m.hp().n_expert);
    int64_t sum = 0;
    for (int v : vram_experts_per_layer) sum += std::clamp(v, 0, (int)m.hp().n_expert);
    vram_experts = layers.empty() ? 0 : (int)(sum / (int64_t)layers.size());
    try {
        arena.reserve(expected_device_bytes(m, vram_experts_per_layer));
        host_ptr_tables.reserve(layers.size() * 2);
        for (uint32_t il = 0; il < layers.size(); il++) layer(m, il);
        if (fp8_core_) HIPCHECK(hipDeviceSynchronize());
        tok_norm = f32(m.tok_embd_norm());
        output_norm = f32(m.output_norm());
        output_res_query = f32(m.output_res_query());
        output = mat(m.output());
        tok_embd = m.tok_embd()->data;
        if (host_bytes > 0) {
            const uint32_t cs = m.hp().loop_start, ce = m.hp().loop_end;
            const int core_e = cs < vram_experts_per_layer.size() ? vram_experts_per_layer[cs] : vram_experts;
            const int outer_e = cs > 0
                                    ? vram_experts_per_layer[0]
                                    : (ce < vram_experts_per_layer.size() ? vram_experts_per_layer[ce] : vram_experts);
            std::fprintf(stderr,
                         "inkling offload: core %d/%d, outer %d/%d experts/layer in VRAM (%.2f GB total), %.2f GB in "
                         "host RAM\n",
                         core_e, (int)m.hp().n_expert, outer_e, (int)m.hp().n_expert, vram / 1e9, host_bytes / 1e9);
        }
    } catch (...) {
        release_all();
        throw;
    }
}

}  // namespace tona::gpu::inkling
