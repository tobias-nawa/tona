// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP language model of the MinerU reader: see text.h. Passes in models/mineru/gpu/reader_kernels.h.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

#include "backends/hip/kernels/gemm/gemm.h"
#include "backends/hip/models/mineru/arena.h"
#include "backends/hip/models/mineru/text.h"
#include "models/mineru/gpu/reader_kernels.h"
#include "models/mineru/oracle_ops.h"

namespace tona::gpu::mineru {

namespace {

using namespace tona::mineru;
using namespace tona::mineru::gpu;

constexpr int kPageRows = 64;  // rows of the cache per page

// One matrix as stored: the bytes on the card, the ggml type, the bytes of an output row
struct Mat {
    const uint8_t* w = nullptr;
    uint32_t type = 0;
    int64_t row_bytes = 0;
    int n = 0, k = 0;
};

struct Layer {
    Mat q, k, v, o, gate, up, down;
    float *attn_norm, *ffn_norm, *q_bias, *k_bias, *v_bias;
    Half *k_cache, *v_cache;
};

}  // namespace

class HipText final : public GpuText {
public:
    HipText(const ReaderBuild& b, const GpuArena& lent);
    ~HipText() override;
    int max_seqs() const override { return limits_.max_seqs; }
    size_t n_vocab() const override { return static_cast<size_t>(hp_.n_vocab); }
    void reset(int n_seqs) override;
    std::vector<const float*> forward(const std::vector<SeqChunk>& chunks) override;
    void reserve_pages(const std::vector<SeqChunk>& chunks);

private:
    Mat upload_mat(const TensorInfo& t);
    void run_pass(const std::vector<TextRow>& rows, const float* emb, const std::vector<int>& last_rows,
                  size_t first_out);
    void run_layer(const Layer& l, int64_t n, int max_at, const TextRow* info);
    void product(const Half* x, const Mat& m, float* y, int64_t t) {
        const GemmQSeg s{x, m.w, y, static_cast<int32_t>(t), m.n, m.k, m.k, m.n, m.row_bytes};
        try {
            tona::gpu::gemm_q(m.type, &s, 1, st_);
        } catch (const std::exception& e) {
            throw GpuFailed(e.what());
        }
    }

    TextHparams hp_;
    ReaderLimits limits_;
    Arena arena_;
    hipStream_t st_ = nullptr;
    std::vector<Layer> layers_;
    Mat embd_;
    float* out_norm_ = nullptr;
    float* inv_freq_ = nullptr;
    // Work area, rows = max_rows
    float *x_ = nullptr, *yq_ = nullptr, *yk_ = nullptr, *yv_ = nullptr, *gate_ = nullptr, *up_ = nullptr,
          *proj_ = nullptr, *logits_ = nullptr;
    Half *norm_ = nullptr, *qh_ = nullptr, *att_ = nullptr, *act_ = nullptr;
    TextRow* info_ = nullptr;
    int* last_ = nullptr;
    int* table_ = nullptr;
    float* host_logits_ = nullptr;  // pinned
    int pages_per_seq_ = 0;
    std::vector<int> free_pages_;
    std::vector<std::vector<int>> seq_pages_;
    std::vector<int> seq_len_;
};

int64_t text_bytes(const ReaderBuild& b) {
    const ReaderBytes need = reader_bytes(*b.text, *b.text_weights, *b.vision, *b.vision_weights, b.limits);
    return need.text_weights + need.text_kv + need.text_work + 256 * 256;
}

Mat HipText::upload_mat(const TensorInfo& t) {
    Mat m;
    m.type = t.type;
    m.k = static_cast<int>(t.dims[0]);
    m.n = static_cast<int>(t.dims.back());
    m.row_bytes = type_row_bytes(t.type, m.k);
    uint8_t* p = arena_.take<uint8_t>(static_cast<int64_t>(t.bytes));
    check(hipMemcpyAsync(p, t.data, t.bytes, hipMemcpyHostToDevice, st_), "text weights to the card");
    m.w = p;
    return m;
}

HipText::HipText(const ReaderBuild& b, const GpuArena& lent)
    : hp_(*b.text), limits_(b.limits), arena_(lent, text_bytes(b)) {
    if (hp_.n_ctx > kTextMaxVisible)
        throw GpuFailed("the context is longer than the attention kernel of the reader holds");
    check(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking), "stream");
    const TextWeights& w = *b.text_weights;
    const int64_t d = hp_.n_embd, kvd = int64_t{hp_.n_head_kv} * hp_.head_dim, ff = hp_.n_ff, rows = limits_.max_rows;
    const int64_t pool = limits_.kv_tokens;
    auto vec = [&](const TensorInfo* t) { return upload_f32(arena_, ref::f32_vector(*t), st_); };
    for (const TextLayerWeights& l : w.layers) {
        Layer y{};
        y.q = upload_mat(*l.q), y.k = upload_mat(*l.k), y.v = upload_mat(*l.v), y.o = upload_mat(*l.o);
        y.gate = upload_mat(*l.gate), y.up = upload_mat(*l.up), y.down = upload_mat(*l.down);
        y.attn_norm = vec(l.attn_norm), y.ffn_norm = vec(l.ffn_norm);
        y.q_bias = vec(l.q_bias), y.k_bias = vec(l.k_bias), y.v_bias = vec(l.v_bias);
        y.k_cache = arena_.take<Half>(pool * kvd);
        y.v_cache = arena_.take<Half>(pool * kvd);
        layers_.push_back(y);
    }
    embd_ = upload_mat(*w.tok_embd);
    out_norm_ = vec(w.out_norm);
    std::vector<float> inv(static_cast<size_t>(hp_.head_dim / 2));
    for (size_t i = 0; i < inv.size(); ++i) {
        inv[i] = 1.0f / std::pow(hp_.rope_base, static_cast<float>(2 * i) / static_cast<float>(hp_.head_dim));
    }
    inv_freq_ = upload_f32(arena_, inv, st_);
    x_ = arena_.take<float>(rows * d);
    yq_ = arena_.take<float>(rows * d);
    yk_ = arena_.take<float>(rows * kvd);
    yv_ = arena_.take<float>(rows * kvd);
    gate_ = arena_.take<float>(rows * ff);
    up_ = arena_.take<float>(rows * ff);
    proj_ = arena_.take<float>(rows * d);
    norm_ = arena_.take<Half>(rows * d);
    qh_ = arena_.take<Half>(rows * d);
    att_ = arena_.take<Half>(rows * d);
    act_ = arena_.take<Half>(rows * ff);
    info_ = arena_.take<TextRow>(rows);
    last_ = arena_.take<int>(limits_.max_seqs);
    logits_ = arena_.take<float>(int64_t{limits_.max_seqs} * hp_.n_vocab);
    pages_per_seq_ = (hp_.n_ctx + kPageRows - 1) / kPageRows;
    table_ = arena_.take<int>(int64_t{limits_.max_seqs} * pages_per_seq_);
    check(hipHostMalloc(reinterpret_cast<void**>(&host_logits_),
                        sizeof(float) * static_cast<size_t>(limits_.max_seqs) * hp_.n_vocab, hipHostMallocDefault),
          "pinned logits");
    check(hipStreamSynchronize(st_), "text weights to the card");
    reset(0);
}

HipText::~HipText() {
    (void)hipHostFree(host_logits_);
    (void)hipStreamDestroy(st_);
}

void HipText::reset(int n_seqs) {
    seq_pages_.assign(static_cast<size_t>(std::max(n_seqs, 0)), {});
    seq_len_.assign(seq_pages_.size(), 0);
    const int pages = limits_.kv_tokens / kPageRows;
    free_pages_.clear();
    for (int p = pages - 1; p >= 0; --p) free_pages_.push_back(p);
}

void HipText::run_layer(const Layer& l, int64_t n, int max_at, const TextRow* info) {
    const int d = hp_.n_embd, kvd = hp_.n_head_kv * hp_.head_dim, ff = hp_.n_ff;
    const unsigned rows = static_cast<unsigned>(n);
    auto grid = [](int64_t count) { return dim3(static_cast<unsigned>(std::min<int64_t>((count + 255) / 256, 8192))); };
    hipLaunchKernelGGL(k_rms_norm_half, dim3(rows), dim3(kRowThreads), 0, st_, x_, static_cast<const int*>(nullptr),
                       l.attn_norm, norm_, d, hp_.rms_eps);
    product(norm_, l.q, yq_, n);
    product(norm_, l.k, yk_, n);
    product(norm_, l.v, yv_, n);
    TextQkvArgs qa{yq_,
                   yk_,
                   yv_,
                   l.q_bias,
                   l.k_bias,
                   l.v_bias,
                   info,
                   inv_freq_,
                   table_,
                   qh_,
                   l.k_cache,
                   l.v_cache,
                   hp_.n_head,
                   hp_.n_head_kv,
                   hp_.head_dim,
                   hp_.mrope_sections[0],
                   hp_.mrope_sections[0] + hp_.mrope_sections[1]};
    hipLaunchKernelGGL(k_text_qkv, dim3(rows), dim3(kRowThreads), 0, st_, qa);
    TextAttnArgs aa{qh_,          l.k_cache,      l.v_cache,  info,
                    table_,       att_,           hp_.n_head, hp_.n_head_kv,
                    hp_.head_dim, pages_per_seq_, kPageRows,  1.0f / std::sqrt(static_cast<float>(hp_.head_dim))};
    hipLaunchKernelGGL(k_text_attention, dim3(rows, static_cast<unsigned>(hp_.n_head)), dim3(kRowThreads),
                       static_cast<size_t>(max_at + 1) * 4, st_, aa);
    product(att_, l.o, proj_, n);
    hipLaunchKernelGGL(k_add_residual, grid(n * d), dim3(256), 0, st_, x_, proj_, n * d);
    hipLaunchKernelGGL(k_rms_norm_half, dim3(rows), dim3(kRowThreads), 0, st_, x_, static_cast<const int*>(nullptr),
                       l.ffn_norm, norm_, d, hp_.rms_eps);
    product(norm_, l.gate, gate_, n);
    product(norm_, l.up, up_, n);
    hipLaunchKernelGGL(k_silu_mul_half, grid(n * ff), dim3(256), 0, st_, gate_, up_, act_, n * ff);
    product(act_, l.down, proj_, n);
    hipLaunchKernelGGL(k_add_residual, grid(n * d), dim3(256), 0, st_, x_, proj_, n * d);
    (void)kvd;
}

// One pass over `rows` (at most max_rows): the rows' embeddings in, the logits of the rows named in last_rows out into
// host_logits_ from slot first_out on
void HipText::run_pass(const std::vector<TextRow>& rows, const float* emb, const std::vector<int>& last_rows,
                       size_t first_out) {
    const int64_t n = static_cast<int64_t>(rows.size()), d = hp_.n_embd;
    int max_at = 0;
    for (const TextRow& r : rows) max_at = std::max(max_at, r.at);
    check(hipMemcpyAsync(x_, emb, static_cast<size_t>(n * d) * 4, hipMemcpyHostToDevice, st_), "rows");
    check(hipMemcpyAsync(info_, rows.data(), rows.size() * sizeof(TextRow), hipMemcpyHostToDevice, st_), "rows");
    for (const Layer& l : layers_) run_layer(l, n, max_at, info_);
    if (!last_rows.empty()) {
        const unsigned m = static_cast<unsigned>(last_rows.size());
        check(hipMemcpyAsync(last_, last_rows.data(), last_rows.size() * 4, hipMemcpyHostToDevice, st_), "rows");
        hipLaunchKernelGGL(k_rms_norm_half, dim3(m), dim3(kRowThreads), 0, st_, x_, static_cast<const int*>(last_),
                           out_norm_, norm_, hp_.n_embd, hp_.rms_eps);
        product(norm_, embd_, logits_, m);
        check(hipMemcpyAsync(host_logits_ + first_out * hp_.n_vocab, logits_, size_t{m} * hp_.n_vocab * 4,
                             hipMemcpyDeviceToHost, st_),
              "logits");
    }
    check(hipStreamSynchronize(st_), "text pass");
    check(hipGetLastError(), "text pass");
}

// Pages first: a chunk that does not fit the cache is refused before anything is written
void HipText::reserve_pages(const std::vector<SeqChunk>& chunks) {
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
        check(hipMemcpyAsync(table_ + int64_t{c.seq} * pages_per_seq_, pages.data(), pages.size() * 4,
                             hipMemcpyHostToDevice, st_),
              "page table");
    }
}

std::vector<const float*> HipText::forward(const std::vector<SeqChunk>& chunks) {
    if (chunks.empty() || static_cast<int>(chunks.size()) > limits_.max_seqs) throw GpuFailed("bad chunk list");
    reserve_pages(chunks);
    std::vector<TextRow> rows;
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
    for (size_t i = 0; i < chunks.size(); ++i) out.push_back(host_logits_ + i * hp_.n_vocab);
    return out;
}

std::unique_ptr<tona::mineru::GpuText> make_text(const ReaderBuild& build, const GpuArena& arena) {
    return std::make_unique<HipText>(build, arena);
}

}  // namespace tona::gpu::mineru
