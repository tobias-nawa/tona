// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The whole expert block of test_cuda_ik_moe.cu: quantize x, fused gate+up matvec over the routed experts, SITU,
// quantize the activation, down matvec, weighted sum (kept apart to stay under the file length limit)
namespace {

struct BlockCase {
    uint32_t gate_up_type, down_type;
    const char* name;
};

struct Quantized {
    DevBuf xq, meta;
    std::vector<float> deq;  // the int8 form times its scale: what the matvec multiplies with
};

Quantized quantize(const std::vector<float>& x, int n_vecs, int k) {
    Quantized q;
    DevBuf dx = upload(x);
    q.xq.alloc((size_t)n_vecs * k);
    q.meta.alloc((size_t)n_vecs * k / 32 * sizeof(kern::Q8Meta));
    kern::launch_quantize_q8(dx.as<float>(), q.xq.as<int8_t>(), q.meta.as<kern::Q8Meta>(), k, n_vecs, nullptr);
    cuda_check(cudaDeviceSynchronize(), "quantize");
    const auto xq = download<int8_t>(q.xq, (size_t)n_vecs * k);
    const auto meta = download<kern::Q8Meta>(q.meta, (size_t)n_vecs * k / 32);
    q.deq.resize(xq.size());
    for (size_t i = 0; i < xq.size(); ++i) q.deq[i] = meta[i / 32].d * (float)xq[i];
    return q;
}

uint16_t f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

// Random blocks with small finite scales: every format of the file keeps its fp16 scale at byte 0 (Q2_0, IQ4_NL: 18)
std::vector<uint8_t> random_tensor(uint32_t type, int64_t rows, int k, int block_bytes) {
    const int64_t rb = tona::type_row_bytes(type, k);
    std::vector<uint8_t> w((size_t)(rb * rows));
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> d(0.002f, 0.02f);
    for (auto& v : w) v = (uint8_t)byte(rng);
    for (size_t b = 0; b * block_bytes < w.size(); ++b) {
        const uint16_t h = f16_bits(d(rng));
        std::memcpy(&w[b * block_bytes], &h, 2);
    }
    return w;
}

int block_bytes_of(uint32_t type) {
    switch (type) {
        case 16:
            return 66;
        case 17:
            return 74;
        case 18:
            return 98;
        case 19:
            return 50;
        case 20:
            return 18;
        case 21:
            return 110;
        case 22:
            return 82;
        default:
            return 18;  // 42, Q2_0
    }
}

// Expert e of a stacked tensor [n_expert][rows][k] dequantized, row by row
std::vector<float> expert_rows(uint32_t type, const std::vector<uint8_t>& w, int e, int rows, int k) {
    const int64_t rb = tona::type_row_bytes(type, k);
    std::vector<float> f((size_t)rows * k);
    tona::dequantize_rows(type, w.data() + (size_t)e * rows * rb, 0, rows, k, f.data());
    return f;
}

std::vector<float> matvec_cpu(const std::vector<float>& rows_f, int rows, int k, const float* x) {
    std::vector<float> y((size_t)rows);
    for (int r = 0; r < rows; ++r) {
        double acc = 0;
        for (int i = 0; i < k; ++i) acc += (double)rows_f[(size_t)r * k + i] * x[i];
        y[(size_t)r] = (float)acc;
    }
    return y;
}

struct MvShape {
    int n_work, rows, k, x_div;  // x_div and the per-vector input follow MatvecArgs
};

// The GPU matvec over n_work routed vectors
std::vector<float> matvec_gpu(uint32_t type, const DevBuf& w, const Quantized& x, const DevBuf& ids, const MvShape& m) {
    const int n_work = m.n_work, rows = m.rows, k = m.k, x_div = m.x_div;
    DevBuf dy((size_t)n_work * rows * 4);
    kern::MatvecArgs a{};
    a.w = w.as<uint8_t>(), a.xq = x.xq.as<int8_t>(), a.meta = x.meta.as<kern::Q8Meta>(), a.y = dy.as<float>();
    a.row_bytes = tona::type_row_bytes(type, k), a.exp_bytes = a.row_bytes * rows, a.k = k, a.out_rows = rows;
    a.exp_ids = ids.as<int>(), a.n_used = kUsed, a.n_work = n_work, a.nb = 1, a.x_div = x_div;
    kern::launch_matvec(type, a, nullptr);
    cuda_check(cudaDeviceSynchronize(), "matvec");
    return download<float>(dy, (size_t)n_work * rows);
}

int check_block(const BlockCase& c) {
    const int n_tok = 2, n_work = n_tok * kUsed;
    const auto gu_w = random_tensor(c.gate_up_type, (int64_t)kExperts * 2 * kFf, kD, block_bytes_of(c.gate_up_type));
    const auto dn_w = random_tensor(c.down_type, (int64_t)kExperts * kD, kFf, block_bytes_of(c.down_type));
    const DevBuf dgu = upload(gu_w), ddn = upload(dn_w);
    std::vector<int> ids((size_t)n_work);
    for (int i = 0; i < n_work; ++i) ids[(size_t)i] = (i * 37 + 11) % kExperts;
    const auto weights = random_vec((size_t)n_work, 0.2f, 1.5f);
    const auto x = random_vec((size_t)n_tok * kD, -2, 2);
    const DevBuf dids = upload(ids), dwt = upload(weights);
    // GPU
    const Quantized qx = quantize(x, n_tok, kD);
    const auto gu = matvec_gpu(c.gate_up_type, dgu, qx, dids, {n_work, 2 * kFf, kD, kUsed});
    DevBuf dgu_y = upload(gu), dact((size_t)n_work * kFf * 4), dout((size_t)n_tok * kD * 4);
    k_ik_situ<<<(n_work * kFf + 255) / 256, 256>>>(dgu_y.as<float>(), dact.as<float>(), kFf, n_work, 4.0f, 25.0f);
    cuda_check(cudaDeviceSynchronize(), "situ");
    const auto act = download<float>(dact, (size_t)n_work * kFf);
    const Quantized qa = quantize(act, n_work, kFf);
    const auto y = matvec_gpu(c.down_type, ddn, qa, dids, {n_work, kD, kFf, 1});
    DevBuf dy = upload(y);
    k_ik_moe_combine<<<(n_tok * kD + 255) / 256, 256>>>(dy.as<float>(), dwt.as<float>(), dout.as<float>(), kD, kUsed,
                                                        n_tok);
    cuda_check(cudaDeviceSynchronize(), "combine");
    const auto got = download<float>(dout, (size_t)n_tok * kD);
    // CPU, with the same int8 inputs, from the GPU's gate+up output (so the SITU input is common) and its own chain
    std::vector<float> ref((size_t)n_tok * kD, 0.0f);
    double worst = 0, scale = 0, worst_gu = 0;
    for (int w = 0; w < n_work; ++w) {
        const int t = w / kUsed;
        const auto guc = matvec_cpu(expert_rows(c.gate_up_type, gu_w, ids[(size_t)w], 2 * kFf, kD), 2 * kFf, kD,
                                    &qx.deq[(size_t)t * kD]);
        double gu_scale = 0, gu_err = 0;
        for (size_t j = 0; j < guc.size(); ++j) gu_scale = std::max(gu_scale, (double)std::fabs(guc[j]));
        for (size_t j = 0; j < guc.size(); ++j)
            gu_err = std::max(gu_err, (double)std::fabs(gu[(size_t)w * 2 * kFf + j] - guc[j]) / gu_scale);
        worst_gu = std::max(worst_gu, gu_err);
        const auto yc =
            matvec_cpu(expert_rows(c.down_type, dn_w, ids[(size_t)w], kD, kFf), kD, kFf, &qa.deq[(size_t)w * kFf]);
        for (int j = 0; j < kD; ++j) ref[(size_t)t * kD + j] += weights[(size_t)w] * yc[(size_t)j];
    }
    for (size_t i = 0; i < ref.size(); ++i) scale = std::max(scale, (double)std::fabs(ref[i]));
    for (size_t i = 0; i < ref.size(); ++i) worst = std::max(worst, (double)std::fabs(got[i] - ref[i]) / scale);
    const bool ok = worst < 2e-5 && worst_gu < 2e-5;
    std::printf("expert block, %s: gate+up error %.2e, output error %.2e (relative to the largest value), %s\n", c.name,
                worst_gu, worst, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

}  // namespace
