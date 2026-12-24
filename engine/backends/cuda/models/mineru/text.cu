// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA text model of the MinerU reader: see text.h.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "backends/cuda/models/mineru/arena.h"
#include "backends/cuda/models/mineru/text.h"
#include "backends/cuda/models/mineru/text_kernels.h"
#include "models/mineru/oracle_ops.h"

namespace tona::cuda::reader {

namespace {

using namespace tona::mineru;
using namespace tona::mineru::gpu;

constexpr uint32_t kGgmlQ8_0 = 8;
constexpr int kPageRows = 64;   // rows of one cache page (the convention of k_text_attention's page table)
constexpr int kSmallRows = 16;  // up to this many rows a pass uses the one-warp product

struct DevLayer {
    uint8_t *q, *k, *v, *o, *gate, *up, *down;
    float *attn_norm, *ffn_norm, *q_bias, *k_bias, *v_bias;
};

uint8_t* upload_q8(Arena& a, const std::string& name, const TensorInfo& t) {
    if (t.type != kGgmlQ8_0) throw GpuFailed("the text model of the reader needs Q8_0 weights: " + t.name);
    uint8_t* p = a.take<uint8_t>(name, static_cast<int64_t>(t.bytes));
    check(cudaMemcpy(p, t.data, t.bytes, cudaMemcpyHostToDevice), "weights to the card");
    return p;
}

float* upload_f32(Arena& a, const std::string& name, const TensorInfo& t) {
    const std::vector<float> v = ref::f32_vector(t);
    float* p = a.take<float>(name, static_cast<int64_t>(v.size()));
    check(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "parameters to the card");
    return p;
}

// Buffers of one pass, sized for max_rows rows
struct Work {
    float *x, *y, *q, *k, *v, *gate, *up, *logits;
    Half *h, *qr, *att, *act;
    TextRow* info;
    int *page_table, *last_rows;
    float* inv_freq;
};

struct Chunk {
    int seq, n;
    const float* emb;
    const Pos3* pos;
};

}  // namespace

class CudaText final : public GpuText {
public:
    CudaText(const ReaderBuild& b, const GpuArena& lent);
    ~CudaText() override { (void)cudaStreamDestroy(st_); }

    int max_seqs() const override { return limits_.max_seqs; }
    size_t n_vocab() const override { return static_cast<size_t>(hp_.n_vocab); }
    void reset(int n_seqs) override;
    std::vector<const float*> forward(const std::vector<SeqChunk>& chunks) override;

private:
    void upload(const TextWeights& tw);
    void reserve_rows(int seq, int n);
    void run_pass(const std::vector<Chunk>& chunks);
    void layer(const DevLayer& l, int rows, int max_visible);
    void gemm(const Half* x, const uint8_t* w, float* y, int rows, int n, int k);
    void attention(int rows, int max_visible);

    TextHparams hp_;
    ReaderLimits limits_;
    Arena arena_;
    cudaStream_t st_ = nullptr;
    int pages_per_seq_ = 0, n_pages_ = 0;
    std::vector<DevLayer> layers_;
    uint8_t* tok_embd_ = nullptr;
    float* out_norm_ = nullptr;
    Half *k_cache_ = nullptr, *v_cache_ = nullptr;  // [layer][cache row][kvd], layer pitch cache_rows_ * kvd
    int64_t cache_rows_ = 0;
    Work w_{};
    // Host state of the sequences: length, pages, and the free list of the shared pool
    std::vector<int> len_;
    std::vector<std::vector<int>> pages_;
    std::vector<int> free_pages_;
    int n_seqs_ = 0, layer_at_ = 0;
    size_t max_smem_ = 48 * 1024;  // dynamic shared memory of one block (opt-in maximum of the card)
    std::vector<float> logits_host_, result_;
    std::vector<TextRow> rows_host_;
};

int64_t text_bytes(const ReaderBuild& b) { return mineru::pieces_bytes(text_pieces(b)); }

CudaText::CudaText(const ReaderBuild& b, const GpuArena& lent)
    : hp_(*b.text), limits_(b.limits), arena_(lent, text_pieces(b)) {
    check(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking), "stream");
    int optin = 0;
    check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0), "device attribute");
    max_smem_ = static_cast<size_t>(optin) - 2048;  // the static shared arrays of the kernel
    try {
        upload(*b.text_weights);
    } catch (...) {
        (void)cudaStreamDestroy(st_);
        throw;
    }
}

void CudaText::upload(const TextWeights& tw) {
    if (hp_.head_dim != 64 && hp_.head_dim != 128) {
        throw GpuFailed("the reader text model has no kernel for this head size");
    }
    tok_embd_ = upload_q8(arena_, "x.tok_embd", *tw.tok_embd);
    out_norm_ = upload_f32(arena_, "x.out_norm", *tw.out_norm);
    for (size_t i = 0; i < tw.layers.size(); ++i) {
        const TextLayerWeights& l = tw.layers[i];
        const std::string x = "x" + std::to_string(i);
        layers_.push_back({upload_q8(arena_, x + ".q", *l.q), upload_q8(arena_, x + ".k", *l.k),
                           upload_q8(arena_, x + ".v", *l.v), upload_q8(arena_, x + ".o", *l.o),
                           upload_q8(arena_, x + ".gate", *l.gate), upload_q8(arena_, x + ".up", *l.up),
                           upload_q8(arena_, x + ".down", *l.down), upload_f32(arena_, x + ".attn_norm", *l.attn_norm),
                           upload_f32(arena_, x + ".ffn_norm", *l.ffn_norm),
                           upload_f32(arena_, x + ".q_bias", *l.q_bias), upload_f32(arena_, x + ".k_bias", *l.k_bias),
                           upload_f32(arena_, x + ".v_bias", *l.v_bias)});
    }
    pages_per_seq_ = (hp_.n_ctx + kPageRows - 1) / kPageRows;
    n_pages_ = limits_.kv_tokens / kPageRows;
    cache_rows_ = int64_t{n_pages_} * kPageRows;
    const int64_t kvd = int64_t{hp_.n_head_kv} * hp_.head_dim, per_layer = cache_rows_ * kvd;
    k_cache_ = arena_.take<Half>("kv.k", per_layer * hp_.n_layer);
    v_cache_ = arena_.take<Half>("kv.v", per_layer * hp_.n_layer);
    const int64_t R = limits_.max_rows, d = hp_.n_embd, ff = hp_.n_ff;
    w_.x = arena_.take<float>("w.x", R * d);
    w_.y = arena_.take<float>("w.y", R * d);
    w_.q = arena_.take<float>("w.q", R * d);
    w_.k = arena_.take<float>("w.k", R * kvd);
    w_.v = arena_.take<float>("w.v", R * kvd);
    w_.gate = arena_.take<float>("w.gate", R * ff);
    w_.up = arena_.take<float>("w.up", R * ff);
    w_.h = arena_.take<Half>("w.h", R * d);
    w_.qr = arena_.take<Half>("w.qr", R * d);
    w_.att = arena_.take<Half>("w.att", R * d);
    w_.act = arena_.take<Half>("w.act", R * ff);
    w_.info = arena_.take<TextRow>("w.info", R);
    w_.page_table = arena_.take<int>("w.page_table", int64_t{limits_.max_seqs} * pages_per_seq_);
    w_.last_rows = arena_.take<int>("w.last_rows", limits_.max_seqs);
    w_.logits = arena_.take<float>("w.logits", int64_t{limits_.max_seqs} * hp_.n_vocab);
    w_.inv_freq = arena_.take<float>("w.inv_freq", hp_.head_dim / 2);
    arena_.done();
    std::vector<float> inv(static_cast<size_t>(hp_.head_dim / 2));
    for (size_t i = 0; i < inv.size(); ++i) {
        inv[i] = 1.0f / std::pow(hp_.rope_base, static_cast<float>(2 * i) / static_cast<float>(hp_.head_dim));
    }
    check(cudaMemcpy(w_.inv_freq, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice), "rotary table");
    logits_host_.resize(static_cast<size_t>(limits_.max_seqs) * hp_.n_vocab);
    result_.resize(logits_host_.size());
    len_.assign(static_cast<size_t>(limits_.max_seqs), 0);
    pages_.assign(static_cast<size_t>(limits_.max_seqs), {});
    reset(1);
}

void CudaText::reset(int n_seqs) {
    if (n_seqs < 1 || n_seqs > limits_.max_seqs) throw GpuFailed("more sequences than the reader was planned for");
    n_seqs_ = n_seqs;
    std::fill(len_.begin(), len_.end(), 0);
    for (auto& p : pages_) p.clear();
    free_pages_.clear();
    for (int p = n_pages_ - 1; p >= 0; --p) free_pages_.push_back(p);
}

// Pages for n more rows of the sequence; KvFull before anything changed when the pool has too few
void CudaText::reserve_rows(int seq, int n) {
    const int have = static_cast<int>(pages_[static_cast<size_t>(seq)].size());
    const int need = (len_[static_cast<size_t>(seq)] + n + kPageRows - 1) / kPageRows - have;
    if (len_[static_cast<size_t>(seq)] + n > hp_.n_ctx) throw KvFull();
    if (need > static_cast<int>(free_pages_.size())) throw KvFull();
    for (int i = 0; i < need; ++i) {
        pages_[static_cast<size_t>(seq)].push_back(free_pages_.back());
        free_pages_.pop_back();
    }
}

void CudaText::gemm(const Half* x, const uint8_t* w, float* y, int rows, int n, int k) {
    // the matrix kernels take __half; Half is __half in CUDA
    if (rows <= kSmallRows) {
        k_gemm_q8_small<<<(n + 15) / 16, 32, 0, st_>>>(x, w, y, rows, n, k);
    } else {
        const dim3 grid(static_cast<unsigned>((n + kQ8Tile - 1) / kQ8Tile),
                        static_cast<unsigned>((rows + kQ8Tile - 1) / kQ8Tile));
        k_gemm_q8<<<grid, kQ8Threads, 0, st_>>>(x, w, y, rows, n, k);
    }
}

void CudaText::attention(int rows, int max_visible) {
    const TextAttnArgs a{w_.qr,
                         k_cache_ + int64_t{layer_at_} * cache_rows_ * hp_.n_head_kv * hp_.head_dim,
                         v_cache_ + int64_t{layer_at_} * cache_rows_ * hp_.n_head_kv * hp_.head_dim,
                         w_.info,
                         w_.page_table,
                         w_.att,
                         hp_.n_head,
                         hp_.n_head_kv,
                         hp_.head_dim,
                         pages_per_seq_,
                         kPageRows,
                         1.0f / std::sqrt(static_cast<float>(hp_.head_dim))};
    const size_t smem = static_cast<size_t>(max_visible) * sizeof(float);
    if (smem > max_smem_) throw GpuFailed("the context is longer than the attention scratch of this card holds");
    if (smem > 48 * 1024) {
        check(
            cudaFuncSetAttribute(k_text_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)),
            "attention scratch");
    }
    k_text_attention<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(hp_.n_head)), kRowThreads, smem, st_>>>(
        a);
}

void CudaText::layer(const DevLayer& l, int rows, int max_visible) {
    const int d = hp_.n_embd, ff = hp_.n_ff, kvd = hp_.n_head_kv * hp_.head_dim;
    const int64_t cnt = int64_t{rows} * d;
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>((cnt + 255) / 256, 8192));
    k_rms_norm_half<<<rows, kRowThreads, 0, st_>>>(w_.x, nullptr, l.attn_norm, w_.h, d, hp_.rms_eps);
    gemm(w_.h, l.q, w_.q, rows, d, d);
    gemm(w_.h, l.k, w_.k, rows, kvd, d);
    gemm(w_.h, l.v, w_.v, rows, kvd, d);
    const int64_t layer_off = int64_t{layer_at_} * cache_rows_ * kvd;
    const TextQkvArgs qa{w_.q,
                         w_.k,
                         w_.v,
                         l.q_bias,
                         l.k_bias,
                         l.v_bias,
                         w_.info,
                         w_.inv_freq,
                         w_.page_table,
                         w_.qr,
                         k_cache_ + layer_off,
                         v_cache_ + layer_off,
                         hp_.n_head,
                         hp_.n_head_kv,
                         hp_.head_dim,
                         hp_.mrope_sections[0],
                         hp_.mrope_sections[0] + hp_.mrope_sections[1]};
    k_text_qkv<<<rows, kRowThreads, 0, st_>>>(qa);
    attention(rows, max_visible);
    gemm(w_.att, l.o, w_.y, rows, d, d);
    k_add_residual<<<grid, 256, 0, st_>>>(w_.x, w_.y, cnt);
    k_rms_norm_half<<<rows, kRowThreads, 0, st_>>>(w_.x, nullptr, l.ffn_norm, w_.h, d, hp_.rms_eps);
    gemm(w_.h, l.gate, w_.gate, rows, ff, d);
    gemm(w_.h, l.up, w_.up, rows, ff, d);
    const int64_t fc = int64_t{rows} * ff;
    k_silu_mul_half<<<static_cast<unsigned>(std::min<int64_t>((fc + 255) / 256, 8192)), 256, 0, st_>>>(w_.gate, w_.up,
                                                                                                       w_.act, fc);
    gemm(w_.act, l.down, w_.y, rows, d, ff);
    k_add_residual<<<grid, 256, 0, st_>>>(w_.x, w_.y, cnt);
}

// One pass over the chunks (their rows together, at most max_rows): pages are reserved by the caller
void CudaText::run_pass(const std::vector<Chunk>& chunks) {
    const int d = hp_.n_embd;
    int rows = 0, max_visible = 0;
    rows_host_.clear();
    std::vector<int> last;
    std::vector<float> emb;
    for (const Chunk& c : chunks) {
        const std::vector<int>& pages = pages_[static_cast<size_t>(c.seq)];
        for (int i = 0; i < c.n; ++i) {
            const int at = len_[static_cast<size_t>(c.seq)] + i;
            const int row = pages[static_cast<size_t>(at / kPageRows)] * kPageRows + at % kPageRows;
            rows_host_.push_back({c.seq, at, row, c.pos[i].t, c.pos[i].h, c.pos[i].w});
            max_visible = std::max(max_visible, at + 1);
        }
        emb.insert(emb.end(), c.emb, c.emb + static_cast<size_t>(c.n) * d);
        rows += c.n;
        last.push_back(rows - 1);
    }
    std::vector<int> table(static_cast<size_t>(n_seqs_) * pages_per_seq_, 0);
    for (int s = 0; s < n_seqs_; ++s) {
        std::copy(pages_[static_cast<size_t>(s)].begin(), pages_[static_cast<size_t>(s)].end(),
                  table.begin() + static_cast<std::ptrdiff_t>(s) * pages_per_seq_);
    }
    check(cudaMemcpyAsync(w_.page_table, table.data(), table.size() * 4, cudaMemcpyHostToDevice, st_), "page table");
    check(cudaMemcpyAsync(w_.info, rows_host_.data(), rows_host_.size() * sizeof(TextRow), cudaMemcpyHostToDevice, st_),
          "rows");
    check(cudaMemcpyAsync(w_.x, emb.data(), emb.size() * 4, cudaMemcpyHostToDevice, st_), "embeddings");
    check(cudaMemcpyAsync(w_.last_rows, last.data(), last.size() * 4, cudaMemcpyHostToDevice, st_), "last rows");
    for (size_t il = 0; il < layers_.size(); ++il) {
        layer_at_ = static_cast<int>(il);
        layer(layers_[il], rows, max_visible);
        check(cudaStreamSynchronize(st_), "text layer");  // a launch never runs longer than one layer
        check(cudaGetLastError(), "text layer");
    }
    const int n_last = static_cast<int>(last.size());
    k_rms_norm_half<<<n_last, kRowThreads, 0, st_>>>(w_.x, w_.last_rows, out_norm_, w_.h, d, hp_.rms_eps);
    gemm(w_.h, tok_embd_, w_.logits, n_last, hp_.n_vocab, d);
    check(cudaMemcpyAsync(logits_host_.data(), w_.logits, static_cast<size_t>(n_last) * hp_.n_vocab * 4,
                          cudaMemcpyDeviceToHost, st_),
          "logits");
    check(cudaStreamSynchronize(st_), "logits");
    for (const Chunk& c : chunks) len_[static_cast<size_t>(c.seq)] += c.n;
}

std::vector<const float*> CudaText::forward(const std::vector<SeqChunk>& in) {
    if (in.empty() || static_cast<int>(in.size()) > n_seqs_) throw GpuFailed("a pass names more chunks than sequences");
    // The whole request must fit before any page is taken, so KvFull leaves the state as it was
    const std::vector<int> saved_len = len_;
    const auto saved_pages = pages_;
    const auto saved_free = free_pages_;
    try {
        for (const SeqChunk& c : in) reserve_rows(c.seq, c.n);
    } catch (const KvFull&) {
        pages_ = saved_pages;
        free_pages_ = saved_free;
        throw;
    }
    std::vector<const float*> out(in.size(), nullptr);
    // Chunks that do not fit one pass together are cut in rows: a long prompt goes through in pieces of max_rows
    std::vector<size_t> done(in.size(), 0);
    size_t finished = 0;
    while (finished < in.size()) {
        std::vector<Chunk> pass;
        int budget = limits_.max_rows;
        std::vector<size_t> idx;
        for (size_t i = 0; i < in.size() && budget > 0; ++i) {
            const int left = in[i].n - static_cast<int>(done[i]);
            if (left <= 0) continue;
            const int take = std::min(left, budget);
            pass.push_back({in[i].seq, take, in[i].emb + done[i] * hp_.n_embd, in[i].pos + done[i]});
            idx.push_back(i);
            budget -= take;
        }
        try {
            run_pass(pass);
        } catch (...) {
            len_ = saved_len;
            pages_ = saved_pages;
            free_pages_ = saved_free;
            throw;
        }
        for (size_t j = 0; j < idx.size(); ++j) {
            done[idx[j]] += static_cast<size_t>(pass[j].n);
            if (done[idx[j]] == static_cast<size_t>(in[idx[j]].n)) {
                float* dst = result_.data() + idx[j] * hp_.n_vocab;
                std::copy_n(logits_host_.data() + j * hp_.n_vocab, hp_.n_vocab, dst);
                out[idx[j]] = dst;
                ++finished;
            }
        }
    }
    return out;
}

std::unique_ptr<GpuText> make_text(const ReaderBuild& build, const GpuArena& arena) {
    return std::make_unique<CudaText>(build, arena);
}

}  // namespace tona::cuda::reader
