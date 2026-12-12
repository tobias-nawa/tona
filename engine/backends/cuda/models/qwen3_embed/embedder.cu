// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA path of the Qwen3 embedder: weights stay Q8_0 in device memory, a batch of sequences is one forward pass over
// all its tokens (prefill only, no KV cache beyond the pass). Kernels: gemm.h, ops.h, attn.h.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <utility>

#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/models/qwen3_embed/attn.h"
#include "backends/cuda/models/qwen3_embed/gemm.h"
#include "backends/cuda/models/qwen3_embed/ops.h"
#include "gguf/quant.h"
#include "models/qwen3_embed/embedder.h"
#include "models/qwen3_embed/q8.h"

namespace tona::qwen3_embed {

namespace {

using namespace cu;

// Tokens of one pass; sequences are never split, so every sequence (at most kMaxSeqTokens) fits
constexpr int kPassTokens = 16384;
static_assert(kPassTokens % kBM == 0 && kPassTokens >= kMaxSeqTokens);

struct DevMat {
    Buf<int8_t> q;
    Buf<float> d;
    int n = 0, k = 0;
};

struct DevLayer {
    Buf<float> attn_norm, ffn_norm, q_norm, k_norm;
    DevMat q, k, v, o, gate, up, down;
};

// The Q8_0 matrix on the device: int8 values [n][k] and the scales per block of 32 along k, either [n][k/32] (rows of a
// table) or block-major [k/32][n] (a weight of a product, whose tile is then read with 16-byte copies)
DevMat upload_matrix(const TensorInfo& t, bool block_major) {
    DevMat m;
    m.k = (int)t.dims[0], m.n = (int)t.dims[1];
    const size_t nb = (size_t)m.k / kBlock;
    m.q.alloc((size_t)m.n * m.k);
    m.d.alloc((size_t)m.n * nb);
    std::vector<float> major(block_major ? (size_t)m.n * nb : 0);
    constexpr int kRows = 256;  // repack in pieces: the host copy stays small
    Q8Rows tmp;
    for (int r = 0; r < m.n; r += kRows) {
        const int n = std::min(kRows, m.n - r);
        unpack_q8_0(t, r, n, tmp);
        m.q.upload(tmp.q.data(), tmp.q.size(), (size_t)r * m.k);
        if (!block_major) m.d.upload(tmp.d.data(), tmp.d.size(), (size_t)r * nb);
        for (size_t i = 0; block_major && i < (size_t)n; i++)
            for (size_t b = 0; b < nb; b++) major[b * (size_t)m.n + (size_t)r + i] = tmp.d[i * nb + b];
    }
    if (block_major) m.d.upload(major.data(), major.size());
    return m;
}

Buf<float> upload_f32(T t) {
    Buf<float> b(t->elements());
    b.upload(reinterpret_cast<const float*>(t->data), t->elements());
    return b;
}

// Activation and scratch buffers of one pass
struct Work {
    Buf<float> h, q, k, out;
    Buf<__half> kh, vh;  // K after norm and RoPE, V: FP16 for the attention
    Buf<int8_t> aq, gq;  // activations of the products; gq: silu(gate) * up, a wider row than aq
    Buf<float> ad, gd;
    Buf<int32_t> ids, pos, seq0, last;
    Buf<AttnTile> tiles;
    void alloc(const Dims& dm) {
        const size_t n = kPassTokens;
        h.alloc(n * dm.d), q.alloc(n * dm.q_dim()), k.alloc(n * dm.kv_dim()), kh.alloc(n * dm.kv_dim()),
            vh.alloc(n * dm.kv_dim());
        out.alloc(n * dm.d), gq.alloc(n * dm.ff), gd.alloc(n * dm.ff / kBlock);
        const size_t kmax = std::max({(size_t)dm.d, (size_t)dm.q_dim(), (size_t)dm.ff});
        aq.alloc(n * kmax), ad.alloc(n * kmax / kBlock);  // scales: [k block][kPassTokens]
        ids.alloc(n), pos.alloc(n), seq0.alloc(n), last.alloc(n), tiles.alloc(n);
    }
};

void mm(const DevMat& m, const int8_t* aq, const float* ad, float* out, int tokens, bool acc) {
    GemmArgs g{aq, m.q.get(), ad, m.d.get(), out, tokens, m.n, m.k, acc ? 1 : 0};
    g.ad_ld = kPassTokens;
    launch_gemm(g, nullptr);
}

// The same product with the result as FP16
void mm_half(const DevMat& m, const int8_t* aq, const float* ad, __half* out, int tokens) {
    GemmArgs g{aq, m.q.get(), ad, m.d.get(), nullptr, tokens, m.n, m.k, 0};
    g.out16 = out, g.ad_ld = kPassTokens;
    launch_gemm(g, nullptr);
}

int blocks_for_warps(int warps) { return (warps + 7) / 8; }

// TONA_EMBED_PROF=1: device time per kind of kernel, printed after every embed() call. Events between the kernels; the
// kernels run back to back, so the gap before an event is the time of the kernel launched since the last one.
class Prof {
public:
    struct Scope {
        explicit Scope(Prof& p) noexcept : p_(&p) {}
        ~Scope() { p_->clear(); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        Prof* p_;
    };

    Prof() : on_(std::getenv("TONA_EMBED_PROF") != nullptr) {}
    ~Prof() = default;
    void clear() noexcept { marks_.clear(); }
    void tick(const char* name) {
        if (!on_) return;
        tona::cuda::CudaEvent e(0u);
        TONA_CK(cudaEventRecord(e.get()));
        marks_.emplace_back(name, std::move(e));
    }
    void report() {
        if (!on_ || marks_.empty()) return;
        const Scope clear_guard(*this);
        TONA_CK(cudaEventSynchronize(marks_.back().second.get()));
        std::map<std::string, float> ms;
        for (size_t i = 1; i < marks_.size(); i++) {
            float t = 0;
            TONA_CK(cudaEventElapsedTime(&t, marks_[i - 1].second.get(), marks_[i].second.get()));
            ms[marks_[i].first] += t;
        }
        for (const auto& [n, t] : ms) fprintf(stderr, "prof %-12s %9.2f ms\n", n.c_str(), t);
    }

private:
    bool on_;
    std::vector<std::pair<std::string, tona::cuda::CudaEvent>> marks_;
};

class CudaEmbedder final : public Embedder {
public:
    CudaEmbedder(const Model& m, int device) : m_(m), dm_(m.dims()) {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) throw std::runtime_error("no CUDA device");
        TONA_CK(cudaSetDevice(device));
        cudaDeviceProp p{};
        TONA_CK(cudaGetDeviceProperties(&p, device));
        name_ = std::format("cuda-sm{}{}", p.major, p.minor);
        if (dm_.head_dim != kAttnHeadDim) throw std::runtime_error("the CUDA path needs head_dim 128");
        if (dm_.n_head % dm_.n_head_kv || kAttnRows % (dm_.n_head / dm_.n_head_kv))
            throw std::runtime_error("the CUDA path needs a GQA group size that divides 64");
        if (dm_.d > 4096 || dm_.d % 128 || dm_.q_dim() % 128 || dm_.ff % 128 || dm_.kv_dim() % 64)
            throw std::runtime_error("the CUDA path needs d <= 4096 and widths that are multiples of 128");
        const RopeTable rt = make_rope_table((int)dm_.head_dim, dm_.rope_base, kMaxSeqTokens);
        cos_.alloc(rt.cos.size()), sin_.alloc(rt.sin.size());
        cos_.upload(rt.cos.data(), rt.cos.size()), sin_.upload(rt.sin.data(), rt.sin.size());
        emb_ = upload_matrix(*m.tok_embd(), false);
        out_norm_ = upload_f32(m.out_norm());
        for (const Layer& L : m.layers()) {
            DevLayer d;
            d.attn_norm = upload_f32(L.attn_norm), d.ffn_norm = upload_f32(L.ffn_norm);
            d.q_norm = upload_f32(L.attn.q_norm), d.k_norm = upload_f32(L.attn.k_norm);
            d.q = upload_matrix(*L.attn.q, true), d.k = upload_matrix(*L.attn.k, true),
            d.v = upload_matrix(*L.attn.v, true);
            d.o = upload_matrix(*L.attn.o, true);
            d.gate = upload_matrix(*L.gate, true), d.up = upload_matrix(*L.up, true),
            d.down = upload_matrix(*L.down, true);
            layers_.push_back(std::move(d));
        }
        w_.alloc(dm_);
    }

    std::string backend() const override { return name_; }
    double last_seconds() const override { return seconds_; }

    std::vector<std::vector<float>> embed(const std::vector<std::vector<int32_t>>& seqs) override {
        for (const auto& s : seqs) check_sequence(dm_, s);
        std::vector<std::vector<float>> out(seqs.size());
        seconds_ = 0;
        size_t first = 0;
        while (first < seqs.size()) {
            size_t end = first;
            int tokens = 0;
            while (end < seqs.size() && tokens + (int)seqs[end].size() <= kPassTokens)
                tokens += (int)seqs[end++].size();
            run_pass(seqs, first, end, tokens, out);
            first = end;
        }
        return out;
    }

private:
    void run_pass(const std::vector<std::vector<int32_t>>& seqs, size_t first, size_t end, int tokens,
                  std::vector<std::vector<float>>& out) {
        std::vector<int32_t> ids, pos, seq0, last;
        std::vector<int> lens;
        for (size_t s = first; s < end; s++) {
            lens.push_back((int)seqs[s].size());
            const int start = (int)ids.size();
            for (size_t i = 0; i < seqs[s].size(); i++)
                ids.push_back(seqs[s][i]), pos.push_back((int)i), seq0.push_back(start);
            last.push_back((int)ids.size() - 1);
        }
        const auto t0 = std::chrono::steady_clock::now();
        w_.ids.upload(ids.data(), ids.size()), w_.pos.upload(pos.data(), pos.size());
        w_.seq0.upload(seq0.data(), seq0.size()), w_.last.upload(last.data(), last.size());
        const auto tiles = build_attn_tiles(lens, (int)(dm_.n_head / dm_.n_head_kv));
        w_.tiles.upload(tiles.data(), tiles.size());
        n_tiles_ = (int)tiles.size();
        const Prof::Scope prof_guard(prof_);
        prof_.tick("start");
        forward(tokens, (int)last.size());
        prof_.report();
        std::vector<float> host((size_t)last.size() * dm_.d);
        TONA_CK(cudaMemcpy(host.data(), w_.out.get(), host.size() * sizeof(float), cudaMemcpyDeviceToHost));
        seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (size_t s = first; s < end; s++)
            out[s].assign(host.begin() + (s - first) * dm_.d, host.begin() + (s - first + 1) * dm_.d);
    }

    void forward(int t, int n_seq) {
        k_embed<<<t, 256>>>(emb_.q.get(), emb_.d.get(), w_.ids.get(), w_.h.get(), (int)dm_.d);
        prof_.tick("embed");
        for (const DevLayer& L : layers_) layer(L, t);
        k_final<<<n_seq, 256>>>(w_.h.get(), w_.last.get(), out_norm_.get(), w_.out.get(), (int)dm_.d, dm_.eps);
        prof_.tick("final");
        TONA_CK(cudaGetLastError());
        TONA_CK(cudaDeviceSynchronize());
    }

    void layer(const DevLayer& L, int t) {
        const int d = (int)dm_.d, nh = (int)dm_.n_head, nkv = (int)dm_.n_head_kv, hd = (int)dm_.head_dim;
        k_norm_quant<<<(t + 7) / 8, 256>>>(
            {w_.h.get(), L.attn_norm.get(), w_.aq.get(), w_.ad.get(), kPassTokens, d, dm_.eps, t});
        prof_.tick("norm_quant");
        mm(L.q, w_.aq.get(), w_.ad.get(), w_.q.get(), t, false),
            mm(L.k, w_.aq.get(), w_.ad.get(), w_.k.get(), t, false);
        mm_half(L.v, w_.aq.get(), w_.ad.get(), w_.vh.get(), t);
        prof_.tick("gemm_qkv");
        k_qk_norm_rope<<<blocks_for_warps(t * nkv), 256>>>(
            {w_.k.get(), w_.kh.get(), L.k_norm.get(), cos_.get(), sin_.get(), w_.pos.get(), t, nkv, hd, dm_.eps});
        prof_.tick("k_rope");
        launch_attention(
            {w_.q.get(), w_.kh.get(), w_.vh.get(), L.q_norm.get(), cos_.get(), sin_.get(), dm_.eps, w_.tiles.get(),
             nullptr, w_.aq.get(), w_.ad.get(), nh, nkv, 1.0f / std::sqrt((float)hd), kPassTokens},
            n_tiles_, nullptr);
        prof_.tick("attention");
        mm(L.o, w_.aq.get(), w_.ad.get(), w_.h.get(), t, true);
        prof_.tick("gemm_o");
        k_norm_quant<<<(t + 7) / 8, 256>>>(
            {w_.h.get(), L.ffn_norm.get(), w_.aq.get(), w_.ad.get(), kPassTokens, d, dm_.eps, t});
        prof_.tick("norm_quant");
        GemmArgs gu{w_.aq.get(), L.gate.q.get(), w_.ad.get(), L.gate.d.get(), nullptr, t, L.gate.n, L.gate.k, 0};
        gu.ad_ld = kPassTokens, gu.swiglu = 1, gu.wq2 = L.up.q.get(), gu.wd2 = L.up.d.get(), gu.oq = w_.gq.get(),
        gu.od = w_.gd.get();
        launch_gemm(gu, nullptr);
        prof_.tick("gemm_gate_up");
        mm(L.down, w_.gq.get(), w_.gd.get(), w_.h.get(), t, true);
        prof_.tick("gemm_down");
    }

    const Model& m_;
    Dims dm_;
    std::string name_;
    DevMat emb_;
    Buf<float> out_norm_, cos_, sin_;
    std::vector<DevLayer> layers_;
    Work w_;
    Prof prof_;
    double seconds_ = 0;
    int n_tiles_ = 0;
};

}  // namespace

}  // namespace tona::qwen3_embed

namespace tona::cuda {

std::unique_ptr<qwen3_embed::Embedder> create_qwen3_embed(const qwen3_embed::Model& m, int device) {
    return std::make_unique<qwen3_embed::CudaEmbedder>(m, device);
}

}  // namespace tona::cuda
