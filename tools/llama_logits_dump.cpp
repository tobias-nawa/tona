// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The llama.cpp counterpart of tona-logits-dump: the logits of a fixed token sequence from the pinned llama.cpp,
// same output format (engine/apps/tona_logits_dump.cpp), so tools/logits_compare.py can set the two engines side
// by side. A separate program against libllama, outside engine/ because it is not part of the engine build
// (scripts/build-llama-logits-dump.sh).
// Usage: llama-logits-dump MODEL.gguf IDS.txt OUT.bin [--last K] [--mode hip-cpu-experts|cpu|hip] [--threads N]
//   hip-cpu-experts: attention, DeltaNet and the rest on the GPU, the routed experts in RAM (the way a 16 GB card runs
//   a 35B MoE); cpu: everything on the CPU (the baseline whose distance to the GPU modes is llama.cpp's own noise).
//   --kv-f32: keep K and V in F32 (llama.cpp's default F16 cache rounds them, which is a deviation of its own of about
//   1e-3 of the logits; the F32 reference check of tools/llama_reference.py needs this).
//   --no-flash: without the fused attention kernel, which rounds the queries to F16 on the CPU.
//   --no-repack: keep the CPU weights unrepacked (another summation order, a second CPU mode for the noise floor).
//   --trace OUT.bin --trace-pos P[,P...]: also writes the intermediate tensors named by the graph callback (cb names)
//   at the given positions (layer outputs, attention and MoE outputs, Q/K/V/R), for the block-wise comparison
//   (tools/trace_compare.py). Record: uint32 position, uint32 name length, name, uint32 count, count float32.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

namespace {

std::vector<llama_token> read_ids(const char* path) {
    std::ifstream f(path);
    std::vector<llama_token> ids;
    for (long v; f >> v;) ids.push_back((llama_token)v);
    return ids;
}

struct Options {
    const char *model = nullptr, *ids = nullptr, *out = nullptr, *mode = "hip-cpu-experts", *trace = nullptr;
    int last = 64, threads = 6;
    bool repack = true, kv_f32 = false, flash = true;
    std::set<size_t> trace_pos;
};

// The graph callback: copies the named tensors of the chunk being decoded at the traced positions
struct Tracer {
    std::ofstream out;
    std::set<size_t> pos;
    size_t chunk_first = 0, chunk_len = 0;
};

bool wanted(const char* name) {
    static const char* const kinds[] = {"l_out-", "ffn_inp-", "attn_out-",   "ffn_out-",      "Qcur-",          "Kcur-",
                                        "Vcur-",  "Rcur-",    "result_norm", "ffn_moe_topk-", "ffn_moe_logits-"};
    for (const char* k : kinds)
        if (!std::strncmp(name, k, std::strlen(k))) return true;
    return false;
}

void write_record(Tracer* tr, size_t p, const char* name, const float* v, size_t n) {
    const uint32_t head[2] = {(uint32_t)p, (uint32_t)std::strlen(name)};
    const uint32_t count = (uint32_t)n;
    tr->out.write(reinterpret_cast<const char*>(head), sizeof head);
    tr->out.write(name, head[1]);
    tr->out.write(reinterpret_cast<const char*>(&count), sizeof count);
    tr->out.write(reinterpret_cast<const char*>(v), (std::streamsize)(n * 4));
}

bool in_chunk(const Tracer* tr, size_t p) { return p >= tr->chunk_first && p < tr->chunk_first + tr->chunk_len; }

// The chosen expert ids are a view into the sorted ids: per token, ne[0] ids at stride nb[1]; written as floats so the
// record format stays one kind
void trace_ids(ggml_tensor* t, Tracer* tr) {
    for (size_t p : tr->pos) {
        if (!in_chunk(tr, p)) continue;
        std::vector<int32_t> raw((size_t)t->ne[0]);
        ggml_backend_tensor_get(t, raw.data(), (p - tr->chunk_first) * t->nb[1], raw.size() * 4);
        const std::vector<float> buf(raw.begin(), raw.end());
        write_record(tr, p, t->name, buf.data(), buf.size());
    }
}

bool trace_cb(ggml_tensor* t, bool ask, void* user) {
    auto* tr = static_cast<Tracer*>(user);
    if (!wanted(t->name)) return ask ? false : true;
    if (ask) return true;
    if (t->type == GGML_TYPE_I32 && !std::strncmp(t->name, "ffn_moe_topk-", 13)) {
        trace_ids(t, tr);
        return true;
    }
    // the token dimension is the last one that is not 1; the chunk's tokens are all in this tensor
    int nd = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++)
        if (t->ne[i] > 1) nd = i + 1;
    if (t->type != GGML_TYPE_F32 || nd < 2 || t->ne[nd - 1] != (int64_t)tr->chunk_len || !ggml_is_contiguous(t))
        return true;
    const size_t row = ggml_nbytes(t) / tr->chunk_len;
    std::vector<float> buf(row / 4);
    for (size_t p : tr->pos) {
        if (!in_chunk(tr, p)) continue;
        ggml_backend_tensor_get(t, buf.data(), (p - tr->chunk_first) * row, row);
        write_record(tr, p, t->name, buf.data(), buf.size());
    }
    return true;
}

// The options without a value
bool parse_flag(const char* arg, Options& o) {
    if (!std::strcmp(arg, "--no-repack")) return !(o.repack = false);
    if (!std::strcmp(arg, "--no-flash")) return !(o.flash = false);
    if (!std::strcmp(arg, "--kv-f32")) return o.kv_f32 = true;
    return false;
}

bool parse(int argc, char** argv, Options& o) {
    if (argc < 4) return false;
    o.model = argv[1], o.ids = argv[2], o.out = argv[3];
    for (int i = 4; i < argc; i += 2) {
        if (parse_flag(argv[i], o)) {
            i--;
            continue;
        }
        if (i + 1 >= argc) return false;
        if (!std::strcmp(argv[i], "--last"))
            o.last = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--mode"))
            o.mode = argv[i + 1];
        else if (!std::strcmp(argv[i], "--threads"))
            o.threads = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--trace"))
            o.trace = argv[i + 1];
        else if (!std::strcmp(argv[i], "--trace-pos"))
            for (char* tok = std::strtok(argv[i + 1], ","); tok; tok = std::strtok(nullptr, ","))
                o.trace_pos.insert((size_t)std::atol(tok));
        else
            return false;
    }
    return true;
}

llama_context_params context_params(const Options& o, size_t n_ids) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)n_ids + 16, cp.n_batch = 512, cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = o.threads;
    if (o.kv_f32) cp.type_k = cp.type_v = GGML_TYPE_F32;
    if (!o.flash) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return cp;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) {
        std::fprintf(stderr,
                     "usage: llama-logits-dump MODEL.gguf IDS.txt OUT.bin [--last K] [--mode M] [--threads N]\n");
        return 2;
    }
    const std::vector<llama_token> ids = read_ids(o.ids);
    if (ids.empty()) return 2;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    const llama_model_tensor_buft_override cpu_experts[] = {
        {"\\.ffn_(up|down|gate)_exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    const bool cpu = !std::strcmp(o.mode, "cpu");
    mp.n_gpu_layers = cpu ? 0 : 999;
    mp.use_extra_bufts = o.repack;
    if (!std::strcmp(o.mode, "hip-cpu-experts")) mp.tensor_buft_overrides = cpu_experts;
    llama_model* model = llama_model_load_from_file(o.model, mp);
    if (!model) return 1;
    llama_context_params cp = context_params(o, ids.size());
    Tracer tracer;
    if (o.trace) {
        tracer.out.open(o.trace, std::ios::binary);
        tracer.pos = o.trace_pos;
        cp.cb_eval = trace_cb, cp.cb_eval_user_data = &tracer;
    }
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const size_t n = ids.size(), first = n > (size_t)o.last ? n - (size_t)o.last : 0;
    std::ofstream out(o.out, std::ios::binary);
    const uint32_t head[2] = {(uint32_t)vocab, (uint32_t)(n - first)};
    out.write(reinterpret_cast<const char*>(head), sizeof head);
    llama_batch batch = llama_batch_init(512, 0, 1);
    for (size_t i = 0; i < n; i += 512) {
        const int m = (int)std::min<size_t>(512, n - i);
        batch.n_tokens = m;
        for (int j = 0; j < m; j++) {
            batch.token[j] = ids[i + (size_t)j], batch.pos[j] = (llama_pos)(i + (size_t)j);
            batch.n_seq_id[j] = 1, batch.seq_id[j][0] = 0;
            batch.logits[j] = i + (size_t)j >= first;
        }
        tracer.chunk_first = i, tracer.chunk_len = (size_t)m;
        if (llama_decode(ctx, batch) != 0) return 1;
        for (int j = 0; j < m; j++) {
            if (i + (size_t)j < first) continue;
            const int32_t idx = (int32_t)(i + (size_t)j);
            out.write(reinterpret_cast<const char*>(&idx), sizeof idx);
            out.write(reinterpret_cast<const char*>(llama_get_logits_ith(ctx, j)), (std::streamsize)vocab * 4);
        }
        std::fprintf(stderr, "%zu/%zu\n", i + (size_t)m, n);
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
