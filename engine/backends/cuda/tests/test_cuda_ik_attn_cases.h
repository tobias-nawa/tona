// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The attention cases of test_cuda_ik_attn.cu (kept apart to stay under the file length limit)
namespace {

struct AttnCase {
    const char* name;
    int positions;  // tokens in the cache, the call is the last n_tok of them
    int window;     // 0: global
    bool ring;
    int n_tok;
    bool kv8 = false;  // the int8 cache (kv_int8.h): K and V on the grid of the cache, rows written by the host
};

struct AttnData {
    std::vector<float> q, r, sink, K, V, rel_bias;  // K, V: [position][n_kv x hd] already rounded to F16
    std::vector<uint16_t> kc, vc;                   // the cache as the kernel gets it (ring or linear)
    std::vector<uint8_t> k8;                        // the int8 cache, one row per position (c.kv8)
};

AttnData make_data(const AttnCase& c, int ring_len) {
    AttnData d;
    d.q = random_vec((size_t)c.n_tok * kNh * kHd, -1, 1);
    d.r = random_vec((size_t)c.n_tok * kNh * kRel, -1, 1);
    d.sink = random_vec((size_t)c.n_tok * kNh, 0, 2);
    d.rel_bias = random_vec((size_t)kExtent * kRel, -1, 1);
    const size_t row = (size_t)kNkv * kHd;
    d.K.resize((size_t)c.positions * row);
    d.V.resize(d.K.size());
    for (auto* vec : {&d.K, &d.V})
        for (auto& x : *vec) x = round_f16(std::uniform_real_distribution<float>(-1, 1)(rng));
    if (c.kv8) {  // the cache hands back what the host rounding gives; the kernel reads the host-written rows
        const int64_t rb = tona::kv8::row_bytes(kNkv, kHd, g_fmt);
        d.k8.assign((size_t)c.positions * (size_t)rb, 0);
        for (int p = 0; p < c.positions; ++p)
            tona::kv8::write_row(&d.K[(size_t)p * row], &d.V[(size_t)p * row], kNkv, kHd, d.k8.data() + p * rb, g_fmt);
        tona::kv8::round_trip(d.K.data(), c.positions * kNkv, kHd, tona::kv8::levels_of(g_fmt.k_bits));
        tona::kv8::round_trip(d.V.data(), c.positions * kNkv, kHd, tona::kv8::levels_of(g_fmt.v_bits));
    }
    const int slots = ring_len ? ring_len : c.positions;
    d.kc.assign((size_t)slots * row, 0);
    d.vc = d.kc;
    for (int p = 0; p < c.positions; ++p) {
        const size_t slot = ring_len ? p % ring_len : p;
        for (size_t i = 0; i < row; ++i) {
            const __half hk = __float2half(d.K[(size_t)p * row + i]), hv = __float2half(d.V[(size_t)p * row + i]);
            std::memcpy(&d.kc[slot * row + i], &hk, 2);
            std::memcpy(&d.vc[slot * row + i], &hv, 2);
        }
    }
    return d;
}

// The kernel for the tokens [t0, t0 + n) of the call
std::vector<float> run_kernel(const AttnCase& c, const AttnData& d, int ring_len, int t0, int n) {
    DevBuf dq = upload(d.q), dr = upload(d.r), dsink = upload(d.sink), dk = upload(d.kc), dv = upload(d.vc),
           db = upload(d.rel_bias), d8 = upload(d.k8);
    const size_t np = (size_t)n * kNh * kIkSplits;
    DevBuf po(np * kHd * 4), pm(np * 4), ps(np * 4), out((size_t)n * kNh * kHd * 4);
    IkAttnArgs a{dq.as<float>() + (size_t)t0 * kNh * kHd,
                 dr.as<float>() + (size_t)t0 * kNh * kRel,
                 dsink.as<float>() + (size_t)t0 * kNh,
                 dk.as<uint16_t>(),
                 dv.as<uint16_t>(),
                 db.as<float>(),
                 po.as<float>(),
                 pm.as<float>(),
                 ps.as<float>(),
                 out.as<float>(),
                 kNh,
                 kNkv,
                 kHd,
                 kRel,
                 kExtent,
                 n,
                 c.window,
                 ring_len,
                 (int64_t)(c.positions - c.n_tok + t0)};
    if (c.kv8) a.kv8 = d8.as<uint8_t>(), a.kv8_fmt = g_fmt;
    launch_ik_attention(a, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync");
    return download<float>(out, (size_t)n * kNh * kHd);
}

// The CPU reference for token t of the call
std::vector<float> run_cpu(const AttnCase& c, const AttnData& d, int t) {
    std::vector<float> bias((size_t)kExtent * kNh);
    for (int dist = 0; dist < kExtent; ++dist)
        for (int h = 0; h < kNh; ++h) {
            float acc = 0.0f;
            for (int i = 0; i < kRel; ++i)
                acc += d.rel_bias[(size_t)dist * kRel + i] * d.r[((size_t)t * kNh + h) * kRel + i];
            bias[(size_t)dist * kNh + h] = acc;
        }
    const int64_t last = c.positions - c.n_tok + t;
    const int64_t first = c.window ? std::max<int64_t>(0, last - c.window + 1) : 0;
    return tona::ref::attend_rel({kNh, kNkv, kHd, kExtent, first, last, false}, &d.q[(size_t)t * kNh * kHd], d.K, d.V,
                                 bias.data(), &d.sink[(size_t)t * kNh]);
}

int check_attention(const AttnCase& c) {
    const int ring_len = c.ring ? c.window + 8 : 0;
    const AttnData d = make_data(c, ring_len);
    const auto all = run_kernel(c, d, ring_len, 0, c.n_tok);
    int fails = 0;
    double worst = 0;
    const size_t per = (size_t)kNh * kHd;
    for (int t = 0; t < c.n_tok; ++t) {
        const auto ref = run_cpu(c, d, t);
        const std::vector<float> got(all.begin() + t * per, all.begin() + (t + 1) * per);
        worst = std::max(worst, worst_abs(got, ref));
        const auto alone = run_kernel(c, d, ring_len, t, 1);
        if (std::memcmp(alone.data(), got.data(), per * 4) != 0) {
            std::printf("  token %d alone differs from the call of %d\n", t, c.n_tok);
            ++fails;
        }
    }
    if (worst > 5e-5) ++fails;
    std::printf("attention %s, %d positions, %d tokens: worst abs error %.2e, %s\n", c.name, c.positions, c.n_tok,
                worst, fails ? "FAILED" : "ok");
    return fails;
}

// The tensor-core kernel of the wide passes against the CPU reference (F16 products: looser bound than the SIMT kernel)
int check_attention_tc(const AttnCase& c, bool with_gate) {
    const int ring_len = c.ring ? c.window + c.n_tok : 0;
    const AttnData d = make_data(c, ring_len);
    const auto gate = random_vec((size_t)c.n_tok * kNh * kHd, -3, 3);
    DevBuf dq = upload(d.q), dr = upload(d.r), dsink = upload(d.sink), dk = upload(d.kc), dv = upload(d.vc),
           db = upload(d.rel_bias), dg = upload(gate), d8 = upload(d.k8), out((size_t)c.n_tok * kNh * kHd * 4);
    IkAttnArgs a{dq.as<float>(),
                 dr.as<float>(),
                 dsink.as<float>(),
                 dk.as<uint16_t>(),
                 dv.as<uint16_t>(),
                 db.as<float>(),
                 nullptr,
                 nullptr,
                 nullptr,
                 out.as<float>(),
                 kNh,
                 kNkv,
                 kHd,
                 kRel,
                 kExtent,
                 c.n_tok,
                 c.window,
                 ring_len,
                 (int64_t)(c.positions - c.n_tok)};
    if (with_gate) a.gate = dg.as<float>();
    if (c.kv8) a.kv8 = d8.as<uint8_t>(), a.kv8_fmt = g_fmt;
    launch_ik_attention_tc(a, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync");
    const auto got = download<float>(out, (size_t)c.n_tok * kNh * kHd);
    double worst = 0;
    const size_t per = (size_t)kNh * kHd;
    for (int t = 0; t < c.n_tok; ++t) {
        auto ref = run_cpu(c, d, t);
        if (with_gate)
            for (size_t i = 0; i < per; ++i) ref[i] *= tona::ref::sigmoid(gate[(size_t)t * per + i]);
        const std::vector<float> row(got.begin() + t * per, got.begin() + (t + 1) * per);
        worst = std::max(worst, worst_abs(row, ref));
    }
    std::printf("attention tensor cores, %s%s, %d positions, %d tokens: worst abs error %.2e, %s\n", c.name,
                with_gate ? ", gate" : "", c.positions, c.n_tok, worst, worst > 1e-3 ? "FAILED" : "ok");
    return worst > 1e-3 ? 1 : 0;
}

}  // namespace
