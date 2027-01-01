// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The wide passes of the Inkling forward (IkForward::Impl): dense matrices and the experts through the F16 tensor-core
// GEMM of kernels/ik_gemm.h, with the experts grouped so that each one is read once per pass.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/kernels/fp8_gemm.h"
#include "backends/cuda/kernels/ik_gemm.h"
#include "backends/cuda/models/inkling2/ik_impl.h"
#include "backends/cuda/models/inkling2/ik_shape_check.h"
#include "core/host_logits.h"

namespace tona::cuda {

namespace {
// Tokens per expert tile: the weights of an expert are decoded once per tile, so a wide pass wants fewer, taller tiles
int expert_bm(int nt) {
    static const int forced = (int)env::integer("TONA_IK_BM", 0);  // test switch: 32, 64 or 128 for every width
    // Measured on a 4,096-token prompt (research/measurements/2026-11-30-inkling-cuda-forward.md, run 4): 32 rows at
    // 512 tokens, 64 rows (with 128 weight rows per block) from 1,024; a tile taller than the tokens an expert gets
    // (nt / 16 on average) wastes its rows
    return forced ? forced : (nt >= 768 ? 64 : 32);
}
// Weight rows per block of the 64-row expert tile: the activation tile is read once for twice the rows (test switch
// TONA_IK_BN)
int expert_bn() {
    static const int bn = (int)env::integer("TONA_IK_BN", 128);
    return bn;
}

}  // namespace

const IkFp8Mat* IkForward::Impl::fp8_mat(const TensorInfo& t) {
    auto it = fp8_w_.find(&t);
    if (it != fp8_w_.end()) return it->second.w8.bytes() ? &it->second : nullptr;
    const int in = (int)t.dims[0], out = (int)t.dims[1];
    const DevBuf& rw = raw(t);
    IkFp8Mat fm;
    fm.w8.alloc(static_cast<size_t>(out) * in);
    fm.sw.alloc(static_cast<size_t>(out) * sizeof(float));
    if (!launch_dequant_to_fp8(
            {t.type, rw.as<uint8_t>(), fm.w8.as<uint8_t>(), fm.sw.as<float>(), type_row_bytes(t.type, in), out, in},
            st)) {
        fp8_w_.emplace(&t, IkFp8Mat{});
        return nullptr;
    }
    return &fp8_w_.emplace(&t, std::move(fm)).first->second;
}

// Dense: persistent FP8 E4M3 tensor-core GEMM on sm_89+ (zero per-pass weight dequant across loops), else F16 ik_gemm
void IkForward::Impl::gemm_dense(const TensorInfo& w, IkQuantX& q, int vec, float* y) {
    const int in = (int)w.dims[0], out = (int)w.dims[1];
    if (use_fp8_dense && out >= 512 && in >= 512 && (in % 32) == 0 && static_cast<size_t>(in) <= fp8_max_k_ &&
        static_cast<size_t>(out) * in <= 16ull * 1024 * 1024) {
        if (const IkFp8Mat* fm = fp8_mat(w)) {
            const int slot = stream_slot(st);
            uint8_t* x8 = fp8_x8_.as<uint8_t>() + static_cast<size_t>(slot) * max_pass * fp8_max_k_;
            float* sx = fp8_sx_.as<float>() + static_cast<size_t>(slot) * max_pass;
            const __half* xh = q.xh.as<__half>() + (size_t)vec * nt * in;
            launch_f16_to_fp8_rows(xh, x8, sx, nt, in, st);
            launch_fp8_gemm({x8, sx, fm->w8.as<uint8_t>(), fm->sw.as<float>(), y, nt, out, in}, st);
            prof.mark(kKindMv);
            return;
        }
    }
    IkGemmArgs a{};
    a.w = raw(w).as<uint8_t>(), a.xh = q.xh.as<__half>() + (size_t)vec * nt * in;
    a.y = y, a.row_bytes = type_row_bytes(w.type, in), a.exp_bytes = 0, a.k = in, a.out_rows = out, a.x_div = 1;
    a.n_tasks = (nt + 127) / 128, a.dense_n = nt;
    if (!ik_gemm_launch<128>(w.type, a, a.n_tasks, st)) throw std::runtime_error("IkForward: GEMM type");
    prof.mark(kKindMv);
}

// The pairs (token, expert) sorted by expert, with the tiles of up to expert_bm(nt) of them
void IkForward::Impl::group_experts(const int* ids, int n_pairs) {
    const int n_expert = (int)h.n_expert, bm = expert_bm(nt);
    if (gpairs.bytes() < (size_t)n_pairs * 4) gpairs.alloc((size_t)max_pass * h.n_used * 4);
    if (!gtasks.bytes()) gtasks.alloc(((size_t)max_pass * h.n_used / 32 + n_expert) * sizeof(IkGemmTask));
    if (!gcount.bytes()) gcount.alloc(4);
    int32_t* pr = gpairs.as<int32_t>();
    IkGemmTask* tk = gtasks.as<IkGemmTask>();
    if (bm == 128)
        k_ik_group<128><<<1, 256, 0, st>>>(ids, n_pairs, n_expert, pr, tk, gcount.as<int>());
    else if (bm == 64)
        k_ik_group<64><<<1, 256, 0, st>>>(ids, n_pairs, n_expert, pr, tk, gcount.as<int>());
    else
        k_ik_group<32><<<1, 256, 0, st>>>(ids, n_pairs, n_expert, pr, tk, gcount.as<int>());
}

// The expert matvec of the narrow passes, else the grouped GEMM over the pairs grouped by group_experts
void IkForward::Impl::launch_experts(uint32_t type, const kern::MatvecArgs& m, const __half* xh) {
    if (!wide_pass || !ik_experts_use_gemm(type, m.k, m.out_rows)) {
        kern::launch_matvec(type, m, st);
        return;
    }
    const int bm = expert_bm(nt);
    IkGemmArgs a{};
    a.w = m.w, a.exp_ptrs = m.exp_ptrs, a.xh = xh, a.pairs = gpairs.as<int32_t>(), a.tasks = gtasks.as<IkGemmTask>();
    a.y = m.y, a.row_bytes = m.row_bytes, a.exp_bytes = m.exp_bytes, a.k = m.k, a.out_rows = m.out_rows;
    a.n_tasks_dev = gcount.as<int>(), a.x_div = m.x_div, a.n_tasks = (int)(nt * h.n_used / bm + h.n_expert);
    const bool wide_n = expert_bn() == 128;
    const bool ok = bm == 128  ? ik_gemm_launch<128>(type, a, a.n_tasks, st)
                    : bm == 64 ? (wide_n ? ik_gemm_launch<64, 128>(type, a, a.n_tasks, st)
                                         : ik_gemm_launch<64>(type, a, a.n_tasks, st))
                               : ik_gemm_launch<32>(type, a, a.n_tasks, st);
    if (!ok) throw std::runtime_error("IkForward: expert GEMM type");
}

void IkForward::set_image_rows(const backend::ImageRows* rows) { p_->image_rows = rows; }
const backend::ImageRows* IkForward::image_rows() const { return p_->image_rows; }

// Mixed text + virtual image chunk: text rows get device tok_embd_norm bit-identically, then virtual rows overwrite
// cur so image embeddings never pass through tok_embd_norm (llama.cpp src/models/inkling2.cpp:284-287).
void IkForward::Impl::upload_image_rows(const int32_t* tokens, int n) {
    backend::check_prompt_ids(tokens, n, h.vocab_real, true, "IkForward::upload_image_rows");
    if (!host_rows.bytes()) {
        host_rows.alloc((size_t)max_pass * h.d * 4);
        host_taus.alloc((size_t)max_pass * 4);
        host_pos.alloc(8);
    }
    float *rows = host_rows.as<float>(), *taus = host_taus.as<float>();
    bool any_text = false;
    for (int i = 0; i < n; ++i) {
        if (backend::is_virtual_token(tokens[i])) {
            std::memset(rows + (size_t)i * h.d, 0, (size_t)h.d * sizeof(float));
        } else {
            any_text = true;
            const std::vector<float> row = ref::dequant(*m.tok_embd(), tokens[i], h.d);
            std::copy(row.begin(), row.end(), rows + (size_t)i * h.d);
        }
        taus[i] = 1.0f + h.log_alpha * std::log(std::max(1.0f, (float)(pos + i + 1) / (float)h.log_floor));
    }
    *host_pos.as<int64_t>() = pos;
    float* cur = sc("cur", (size_t)n * h.d);
    cuda_check(cudaMemcpyAsync(sc("tau", (size_t)n), taus, (size_t)n * 4, cudaMemcpyHostToDevice, st), "tau");
    cuda_check(cudaMemcpyAsync(pos_dev.raw(), host_pos.as<void>(), 8, cudaMemcpyHostToDevice, st), "pos");
    if (any_text) {
        cuda_check(cudaMemcpyAsync(cur, rows, (size_t)n * h.d * 4, cudaMemcpyHostToDevice, st), "embedding");
        rms(cur, m.tok_embd_norm(), n);
    }
    std::vector<float> span;
    for (int i = 0; i < n;) {
        if (!backend::is_virtual_token(tokens[i])) {
            ++i;
            continue;
        }
        int end = i + 1;
        while (end < n && backend::is_virtual_token(tokens[end])) ++end;
        span.resize((size_t)(end - i) * h.d);
        for (int k = i; k < end; ++k) {
            const float* src = backend::image_row(image_rows, tokens[k]);
            std::memcpy(span.data() + (size_t)(k - i) * h.d, src, (size_t)h.d * sizeof(float));
        }
        cuda_check(cudaMemcpyAsync(cur + (size_t)i * h.d, span.data(), span.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, st),
                   "ik image rows");
        i = end;
    }
}

void IkForward::Impl::run_inputs_and_pass(const int32_t* tokens, int n, int n_log) {
    const bool has_virt = image_rows && std::any_of(tokens, tokens + n, backend::is_virtual_token);
    if (!has_virt) {
        skip_tok_norm = false;
        upload_inputs(tokens, n);
        prof_window.before(n, (long)pos);
        launch_pass(graph_for(n, n_log));
        return;
    }
    upload_image_rows(tokens, n);
    prof_window.before(n, (long)pos);
    struct ResetNorm {
        bool& flag;
        ~ResetNorm() { flag = false; }
    } reset{skip_tok_norm};
    skip_tok_norm = true;
    launch_pass(nullptr);
}

}  // namespace tona::cuda
