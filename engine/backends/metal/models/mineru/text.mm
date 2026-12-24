// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal language model of the MinerU reader: see text.h. Kernels in kernels/mineru_text.metal.
#include "backends/metal/models/mineru/text.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>

#include "backends/metal/device.h"
#include "backends/metal/guards.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/matmul.h"
#include "backends/metal/weights.h"
#include "gguf/gguf.h"
#include "models/mineru/oracle_ops.h"

namespace tona::metal::mineru {

using namespace tona::mineru;

namespace {

constexpr int kPageRows = 64;  // the list counts whole pages of 64 cache rows (gpu_plan.cpp text_pieces)
constexpr uint32_t kRowThreads = 256;
// Half of the 0.5 s a command buffer may take (AGENTS.md of the backend), for the error of the time estimate
constexpr double kBufferBudgetS = 0.25;

MTLSize grid1(uint64_t n) { return MTLSizeMake(n, 1, 1); }

// The pieces of the list in one shared buffer; take() gives a piece as a Buf of that buffer
class Pieces {
public:
    Pieces(Device& dev, const std::vector<ReaderPiece>& list) : dev_(dev), list_(list) {
        const int64_t need = pieces_bytes(list_);
        try {
            buf_ = dev_.floats(static_cast<uint64_t>((need + 3) / 4));
        } catch (const std::exception& e) {
            throw GpuFailed(e.what());
        }
        map_ = std::make_unique<PieceMap>(list_, buf_.b.contents, static_cast<int64_t>(buf_.b.length));
    }
    ~Pieces() { dev_.release(buf_); }
    Pieces(const Pieces&) = delete;
    Pieces& operator=(const Pieces&) = delete;
    template <class T>
    Buf take(const char* name, int64_t count) {
        const T* p = map_->take<T>(name, count);
        return buf_.at(
            static_cast<uint64_t>(reinterpret_cast<const uint8_t*>(p) - static_cast<const uint8_t*>(buf_.b.contents)));
    }
    void done() const { map_->done(); }

private:
    Device& dev_;
    std::vector<ReaderPiece> list_;
    Buf buf_;
    std::unique_ptr<PieceMap> map_;
};

struct Layer {
    Mat q, k, v, o, gate, up, down;
    Buf attn_norm, ffn_norm, q_bias, k_bias, v_bias, k_cache, v_cache;
};

void* host(const Buf& b) { return static_cast<uint8_t*>(b.b.contents) + b.off; }

}  // namespace

std::vector<ReaderPiece> metal_text_pieces(const ReaderBuild& b) {
    std::vector<ReaderPiece> out;
    for (const ReaderPiece& p : tona::mineru::text_pieces(b))
        if (p.name != "w.h" && p.name != "w.att" && p.name != "w.act") out.push_back(p);
    return out;
}

class MetalText final : public GpuText {
public:
    explicit MetalText(const ReaderBuild& b);
    int max_seqs() const override { return limits_.max_seqs; }
    size_t n_vocab() const override { return static_cast<size_t>(hp_.n_vocab); }
    void reset(int n_seqs) override;
    std::vector<const float*> forward(const std::vector<SeqChunk>& chunks) override;

private:
    Mat upload_mat(const TensorInfo& t, const std::string& name);
    Buf vec(const std::string& name, const TensorInfo* t);
    void reserve_pages(const std::vector<SeqChunk>& chunks);
    void run_pass(const std::vector<MrTextRow>& rows, const float* emb, const std::vector<int>& last_rows,
                  size_t first_out);
    void encode_layer(Dispatch& d, const Layer& l, uint32_t n);
    size_t layers_per_buffer(uint32_t n) const;
    void product(Dispatch& d, const Mat& m, const Buf& x, const Buf& y, uint32_t n) {
        MvConfig c;
        c.gemm = gemm_;
        c.vocab = static_cast<uint32_t>(hp_.n_vocab);  // the head takes no MMA mat-vec, as in the chat models
        try {
            mv(d, c, m, x, y, static_cast<int>(n));
        } catch (const std::exception& e) {
            throw GpuFailed(e.what());
        }
    }
    void norm(Dispatch& d, const Buf& w, const Buf& y, uint32_t n, bool last) {
        d.run("mr_rms_norm", {x_, last_, w, y}, MrNormParams{static_cast<uint32_t>(hp_.n_embd), last, hp_.rms_eps},
              grid1(n), grid1(kRowThreads));
    }
    void add(Dispatch& d, const Buf& x, const Buf& y, uint64_t count) {
        d.run("mr_add", {x, y}, u64(count), grid1((count + 255) / 256), grid1(256));
    }

    TextHparams hp_;
    ReaderLimits limits_;
    Device dev_;
    Pieces pieces_;
    std::vector<Layer> layers_;
    Mat embd_;
    Buf out_norm_, inv_freq_;
    // Work area, rows = max_rows. x: the residual; y, q: the normed rows and the q and attention rows (see
    // encode_layer)
    Buf x_, y_, q_, k_, v_, gate_, up_, qr_, info_, last_, logits_, table_;
    int pages_per_seq_ = 0;
    double s_per_row_layer_ = 0;  // seconds of the last pass per row and layer
    // GEMMs for a pass with prompt rows, mat-vecs for a decode pass (at most one row per sequence): the GEMM grid has a
    // threadgroup per 64 output rows, so one row left the GPU idle at 1.2 ms per layer (13 GB/s of weights)
    bool gemm_ = true;
    std::vector<int> free_pages_;
    std::vector<std::vector<int>> seq_pages_;
    std::vector<int> seq_len_;
};

static_assert(sizeof(MrTextRow) == 24, "the list of pieces counts text rows of 24 bytes");

Mat MetalText::upload_mat(const TensorInfo& t, const std::string& name) {
    Mat m = Weights::shape(t);
    if (m.kernel_type.empty()) throw GpuFailed("the reader's text model has a weight type without a Metal kernel");
    m.w = pieces_.take<uint8_t>(name.c_str(), static_cast<int64_t>(t.bytes));
    std::memcpy(host(m.w), t.data, t.bytes);
    return m;
}

Buf MetalText::vec(const std::string& name, const TensorInfo* t) {
    const std::vector<float> v = ref::f32_vector(*t);
    const Buf b = pieces_.take<float>(name.c_str(), static_cast<int64_t>(v.size()));
    std::memcpy(host(b), v.data(), v.size() * 4);
    return b;
}

MetalText::MetalText(const ReaderBuild& b) : hp_(*b.text), limits_(b.limits), pieces_(dev_, metal_text_pieces(b)) {
    const TextWeights& w = *b.text_weights;
    const int64_t d = hp_.n_embd, kvd = int64_t{hp_.n_head_kv} * hp_.head_dim, ff = hp_.n_ff, rows = limits_.max_rows;
    if (hp_.head_dim % 32 != 0 || hp_.head_dim > 128 || hp_.n_head % hp_.n_head_kv != 0)
        throw GpuFailed("the reader's attention kernel takes head sizes of 32 to 128 in steps of 32");
    const int64_t cache_rows = limits_.kv_tokens / kPageRows * kPageRows;
    embd_ = upload_mat(*w.tok_embd, "x.tok_embd");
    out_norm_ = vec("x.out_norm", w.out_norm);
    const Buf kv_k = pieces_.take<uint16_t>("kv.k", cache_rows * kvd * hp_.n_layer);
    const Buf kv_v = pieces_.take<uint16_t>("kv.v", cache_rows * kvd * hp_.n_layer);
    for (size_t li = 0; li < w.layers.size(); ++li) {
        const TextLayerWeights& l = w.layers[li];
        const std::string p = "x" + std::to_string(li) + ".";
        Layer y;
        y.q = upload_mat(*l.q, p + "q"), y.k = upload_mat(*l.k, p + "k"), y.v = upload_mat(*l.v, p + "v");
        y.o = upload_mat(*l.o, p + "o"), y.gate = upload_mat(*l.gate, p + "gate");
        y.up = upload_mat(*l.up, p + "up"), y.down = upload_mat(*l.down, p + "down");
        y.attn_norm = vec(p + "attn_norm", l.attn_norm), y.ffn_norm = vec(p + "ffn_norm", l.ffn_norm);
        y.q_bias = vec(p + "q_bias", l.q_bias), y.k_bias = vec(p + "k_bias", l.k_bias);
        y.v_bias = vec(p + "v_bias", l.v_bias);
        const uint64_t layer_bytes = static_cast<uint64_t>(cache_rows * kvd) * 2 * li;
        y.k_cache = kv_k.at(layer_bytes), y.v_cache = kv_v.at(layer_bytes);
        layers_.push_back(y);
    }
    std::vector<float> inv(static_cast<size_t>(hp_.head_dim / 2));
    for (size_t i = 0; i < inv.size(); ++i)
        inv[i] = 1.0f / std::pow(hp_.rope_base, static_cast<float>(2 * i) / static_cast<float>(hp_.head_dim));
    inv_freq_ = pieces_.take<float>("w.inv_freq", static_cast<int64_t>(inv.size()));
    std::memcpy(host(inv_freq_), inv.data(), inv.size() * 4);
    x_ = pieces_.take<float>("w.x", rows * d), y_ = pieces_.take<float>("w.y", rows * d);
    q_ = pieces_.take<float>("w.q", rows * d);
    k_ = pieces_.take<float>("w.k", rows * kvd), v_ = pieces_.take<float>("w.v", rows * kvd);
    gate_ = pieces_.take<float>("w.gate", rows * ff), up_ = pieces_.take<float>("w.up", rows * ff);
    qr_ = pieces_.take<uint16_t>("w.qr", rows * d);
    info_ = pieces_.take<MrTextRow>("w.info", rows);
    last_ = pieces_.take<int>("w.last_rows", limits_.max_seqs);
    logits_ = pieces_.take<float>("w.logits", int64_t{limits_.max_seqs} * hp_.n_vocab);
    pages_per_seq_ = (hp_.n_ctx + kPageRows - 1) / kPageRows;
    table_ = pieces_.take<int>("w.page_table", int64_t{limits_.max_seqs} * pages_per_seq_);
    pieces_.done();
    reset(0);
}

void MetalText::reset(int n_seqs) {
    seq_pages_.assign(static_cast<size_t>(std::max(n_seqs, 0)), {});
    seq_len_.assign(seq_pages_.size(), 0);
    free_pages_.clear();
    for (int p = limits_.kv_tokens / kPageRows - 1; p >= 0; --p) free_pages_.push_back(p);
}

// The F32 GEMMs read F32 rows, so the pieces of the list are used by turns: q holds the normed rows until the q, k, v
// products have read them and the o and down products after; y holds the q product until the rotation has read it, the
// attention output after it, then the normed rows of the MLP; gate holds the activation in place
void MetalText::encode_layer(Dispatch& d, const Layer& l, uint32_t n) {
    const uint64_t dn = uint64_t{n} * hp_.n_embd, ffn = uint64_t{n} * hp_.n_ff;
    norm(d, l.attn_norm, q_, n, false);
    product(d, l.k, q_, k_, n);
    product(d, l.v, q_, v_, n);
    product(d, l.q, q_, y_, n);
    const auto H = static_cast<uint32_t>(hp_.n_head), KV = static_cast<uint32_t>(hp_.n_head_kv);
    const auto hd = static_cast<uint32_t>(hp_.head_dim);
    const auto sec_t = static_cast<uint32_t>(hp_.mrope_sections[0]);
    d.run("mr_text_qkv", {y_, k_, v_, l.q_bias, l.k_bias, l.v_bias, info_, inv_freq_, qr_, l.k_cache, l.v_cache},
          MrQkvParams{H, KV, hd, sec_t, sec_t + static_cast<uint32_t>(hp_.mrope_sections[1])}, grid1(n),
          grid1(kRowThreads));
    d.run("mr_text_attn", {qr_, l.k_cache, l.v_cache, info_, table_, y_},
          MrAttnParams{H, KV, hd, static_cast<uint32_t>(pages_per_seq_), kPageRows, 1.0f / std::sqrt(float(hd))},
          MTLSizeMake(n, H, 1), grid1(kRowThreads));
    product(d, l.o, y_, q_, n);
    add(d, x_, q_, dn);
    norm(d, l.ffn_norm, y_, n, false);
    product(d, l.gate, y_, gate_, n);
    product(d, l.up, y_, up_, n);
    d.run("mr_silu_mul", {gate_, up_}, u64(ffn), grid1((ffn + 255) / 256), grid1(256));
    product(d, l.down, gate_, q_, n);
    add(d, x_, q_, dn);
}

// Layers per command buffer for a pass of n rows: as many as the last pass's time per row and layer says fit into
// kBufferBudgetS, one when nothing is measured yet. A decode step then commits once instead of once per layer.
size_t MetalText::layers_per_buffer(uint32_t n) const {
    if (s_per_row_layer_ <= 0) return 1;
    const double per_layer = s_per_row_layer_ * n;
    return std::clamp<size_t>(static_cast<size_t>(kBufferBudgetS / per_layer), 1, layers_.size() + 1);
}

// One pass over `rows` (at most max_rows): their embeddings in, the logits of the rows named in last_rows out from
// slot first_out on
void MetalText::run_pass(const std::vector<MrTextRow>& rows, const float* emb, const std::vector<int>& last_rows,
                         size_t first_out) {
    const auto n = static_cast<uint32_t>(rows.size());
    std::memcpy(host(x_), emb, size_t{n} * hp_.n_embd * 4);
    std::memcpy(host(info_), rows.data(), rows.size() * sizeof(MrTextRow));
    std::memcpy(host(last_), last_rows.data(), last_rows.size() * 4);
    gemm_ = n > static_cast<uint32_t>(limits_.max_seqs);
    const auto t0 = std::chrono::steady_clock::now();
    const size_t steps = layers_.size() + (last_rows.empty() ? 0 : 1), group = layers_per_buffer(n);
    std::vector<id<MTLCommandBuffer>> cbs;
    for (size_t li = 0; li < steps; li += group) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ComputeEncoderGuard guard{enc};
            Dispatch d{enc, dev_};
            for (size_t i = li; i < std::min(steps, li + group); ++i) {
                if (i < layers_.size()) {
                    encode_layer(d, layers_[i], n);
                    continue;
                }
                const auto m = static_cast<uint32_t>(last_rows.size());  // the head: the last row of every chunk
                norm(d, out_norm_, y_, m, true);
                product(d, embd_, y_, logits_.at(first_out * hp_.n_vocab * 4), m);
            }
            guard.end();
            [cb commit];
            cbs.push_back(cb);
        }
    }
    [cbs.back() waitUntilCompleted];  // one queue: the buffers before it are done too
    for (id<MTLCommandBuffer> cb : cbs)
        if (cb.error) throw GpuFailed(std::string("Metal reader text pass: ") + cb.error.description.UTF8String);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s_per_row_layer_ = s / (static_cast<double>(n) * static_cast<double>(steps));
}

// Pages first: a chunk that does not fit the cache is refused before anything is written
void MetalText::reserve_pages(const std::vector<SeqChunk>& chunks) {
    int need = 0;
    for (const SeqChunk& c : chunks) {
        if (c.seq < 0 || c.seq >= static_cast<int>(seq_len_.size()) || c.n <= 0) throw GpuFailed("bad chunk");
        const int total = seq_len_[static_cast<size_t>(c.seq)] + c.n;
        if (total > hp_.n_ctx) throw GpuFailed("the prompt and the answer do not fit the context");
        need += (total + kPageRows - 1) / kPageRows - static_cast<int>(seq_pages_[static_cast<size_t>(c.seq)].size());
    }
    if (need > static_cast<int>(free_pages_.size())) throw KvFull();
    for (const SeqChunk& c : chunks) {
        auto& pages = seq_pages_[static_cast<size_t>(c.seq)];
        const int total = seq_len_[static_cast<size_t>(c.seq)] + c.n;
        while (static_cast<int>(pages.size()) * kPageRows < total) {
            pages.push_back(free_pages_.back());
            free_pages_.pop_back();
        }
        std::memcpy(static_cast<int*>(host(table_)) + int64_t{c.seq} * pages_per_seq_, pages.data(), pages.size() * 4);
    }
}

std::vector<const float*> MetalText::forward(const std::vector<SeqChunk>& chunks) {
    if (chunks.empty() || static_cast<int>(chunks.size()) > limits_.max_seqs) throw GpuFailed("bad chunk list");
    reserve_pages(chunks);
    std::vector<MrTextRow> rows;
    std::vector<float> emb;
    std::vector<int> last;
    size_t done_chunks = 0;
    auto flush = [&] {
        if (rows.empty()) return;
        run_pass(rows, emb.data(), last, done_chunks - last.size());
        rows.clear(), emb.clear(), last.clear();
    };
    for (const SeqChunk& c : chunks) {
        auto& len = seq_len_[static_cast<size_t>(c.seq)];
        const auto& pages = seq_pages_[static_cast<size_t>(c.seq)];
        for (int i = 0; i < c.n; ++i) {
            if (static_cast<int>(rows.size()) == limits_.max_rows) flush();
            const int at = len + i;
            const int cache_row = pages[static_cast<size_t>(at / kPageRows)] * kPageRows + at % kPageRows;
            rows.push_back({c.seq, at, cache_row, c.pos[i].t, c.pos[i].h, c.pos[i].w});
            emb.insert(emb.end(), c.emb + int64_t{i} * hp_.n_embd, c.emb + int64_t{i + 1} * hp_.n_embd);
        }
        len += c.n;
        last.push_back(static_cast<int>(rows.size()) - 1);
        ++done_chunks;
    }
    flush();
    std::vector<const float*> out;
    const auto* logits = static_cast<const float*>(host(logits_));
    for (size_t i = 0; i < chunks.size(); ++i) out.push_back(logits + i * hp_.n_vocab);
    return out;
}

std::unique_ptr<GpuText> make_text(const ReaderBuild& build) {
    try {
        return std::make_unique<MetalText>(build);
    } catch (const GpuFailed&) {
        throw;
    } catch (const std::exception& e) {
        throw GpuFailed(e.what());
    }
}

}  // namespace tona::metal::mineru
