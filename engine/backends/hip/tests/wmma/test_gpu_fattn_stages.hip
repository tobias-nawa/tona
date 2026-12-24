// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The packed attention tile (two or more tokens in the 16 rows of one tile, op_fattn_split) against width 1 (one token
// per tile), stage by stage on the same cache and the same queries: the partial scores of the eight waves, the
// probabilities, the running maximum, sum and rescale factor, the accumulator after the rescale and after P times V.
// It names the first stage, step and row whose bits differ. RDNA 3 differs in 17 of 27 decode cases of test_gpu_fattn,
// RDNA 4 does not, and the WMMA alone gives the same bits in every row (test_gpu_wmma_rows), so the cause is in the
// tile code. Variants: width 1 with zero pad rows (the product), width 1 with the pad rows filled with real data (do
// the pad rows reach the others?). Needs the GPU, no model. Usage: test_gpu_fattn_stages
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "backends/hip/kernels/fattn_tile.h"
#include "backends/hip/tools/tona_hip_check.h"

using tona::tools::DeviceBuffer;
namespace fa = tona::gpu::fa;

namespace {

constexpr int NKV = 2, KVH = 1, MAXSTEP = 16, CELLS_MAX = MAXSTEP * fa::CC;

struct Args {
    const uint8_t* kv;
    int64_t row;
    const float* q;  // 16 rows of HD floats, pad rows zero or filled
    float scale;
    int64_t ce;
    int tail_sub[16];  // per wave: cells at the end of the range the rows of this wave must not see
    float* tap;
    int fix = 0, g_sh = 0,
        nt = 0;          // fix: P times V once per token in a step where a token's cells end (the width-1 operand)
    int64_t cells0 = 0;  // cells the first packed token sees; token t sees one more per token
};

// Floats of one step in the tap buffer: partial scores, probabilities, m / l / arow, the accumulator after the rescale
// and after P times V
template <int HD>
constexpr int tap_floats() {
    return 8 * 16 * fa::CC + 16 * fa::CC + 3 * 16 + 2 * (HD / 16) * 16 * 16;
}

template <int HD>
__global__ void __launch_bounds__(fa::THREADS) k_stages(Args a) {
    using G = fa::Geo<HD>;
    __shared__ __attribute__((aligned(16))) float sm[G::BYTES / 4];
    const fa::Lds<HD> l = fa::lds_of<HD>(sm);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, r16 = lane & 15, kh = (lane >> 4) * 8;
    fa::half8 qa[G::STEPS] = {};
    fa::load_q<HD>(a.q + (int64_t)r16 * HD, a.scale, qa, lane);
    fa::reset_rows(l.mrow, l.lrow);
    fa::float8 acc = {};
    const fa::KvHead kvh{a.kv, a.row, NKV, KVH};
    const fa::TokenSpan span = a.fix ? fa::TokenSpan{a.cells0, a.nt, a.g_sh} : fa::TokenSpan{};
    int step = 0;
    for (int64_t c0 = 0; c0 < a.ce; c0 += fa::CC, step++) {
        float* tap = a.tap + (int64_t)step * tap_floats<HD>();
        const int rem = (int)(a.ce - c0), cn = std::min(fa::CC, rem), ts = a.tail_sub[w];
        const int valid_w = ts ? std::max(0, std::min(cn, rem - ts)) : cn;
        tona::gpu::lds_sync();
        fa::stage<HD>(kvh, l, c0, cn);
        tona::gpu::lds_sync();
        fa::scores<HD>(qa, l, lane);
        tona::gpu::lds_sync();
        for (int i = threadIdx.x; i < 8 * 16 * fa::CC; i += fa::THREADS) tap[i] = l.pt[i];
        fa::softmax<HD>(l, valid_w, lane);
        tona::gpu::lds_sync();
        float* t1 = tap + 8 * 16 * fa::CC;
        for (int i = threadIdx.x; i < 16 * fa::CC; i += fa::THREADS) t1[i] = (float)l.Ps[i];
        if (threadIdx.x < 16)
            t1[256 + threadIdx.x] = l.mrow[threadIdx.x], t1[272 + threadIdx.x] = l.lrow[threadIdx.x],
                     t1[288 + threadIdx.x] = l.arow[threadIdx.x];
        if (w < G::OUT_WAVES) {
            float* t2 = t1 + 304;
            const size_t plane = (size_t)(HD / 16) * 256;
#pragma unroll
            for (int e = 0; e < 8; e++)
                t2[(w * 16 + kh + e) * 16 + r16] = acc[e] * l.arow[kh + e];  // after the rescale
            fa::accumulate<HD>(acc, l, lane, span, c0, cn);
#pragma unroll
            for (int e = 0; e < 8; e++) t2[plane + (w * 16 + kh + e) * 16 + r16] = acc[e];
        }
    }
}

struct Cache {
    std::vector<uint8_t> bytes;
    int64_t row;
};

template <int HD>
Cache make_cache(std::mt19937& rng) {
    constexpr int NS = HD / 32;
    Cache c;
    c.row = (int64_t)NKV * 2 * HD + (int64_t)NKV * 2 * NS * 4;
    c.bytes.assign((size_t)CELLS_MAX * c.row, 0);
    for (int cell = 0; cell < CELLS_MAX; cell++) {
        uint8_t* r = &c.bytes[(size_t)cell * c.row];
        for (int i = 0; i < NKV * 2 * HD; i++) r[i] = (uint8_t)(int8_t)((int)(rng() % 255) - 127);
        for (int i = 0; i < NKV * 2 * NS; i++) {
            const float s = 0.002f + 0.048f * (float)(rng() & 0xffff) / 65536.0f;
            std::memcpy(r + (int64_t)NKV * 2 * HD + i * 4, &s, 4);
        }
    }
    return c;
}

struct Fix {
    int on = 0, g_sh = 0, nt = 0;
    int64_t cells0 = 0;
};

struct Run {
    std::vector<float> tap;
    int steps;
};

// One launch: the 16 query rows `q`, the cells [0, ce), the tail the rows of each wave must not see
template <int HD>
Run run_tile(const Cache& c, const std::vector<float>& q, const int* tail_sub, int64_t ce, const Fix& fix = {}) {
    DeviceBuffer dkv(c.bytes.size()), dq(q.size() * 4);
    const int steps = (int)((ce + fa::CC - 1) / fa::CC);
    std::vector<float> tap((size_t)steps * tap_floats<HD>(), 0.0f);
    DeviceBuffer dtap(tap.size() * 4);
    CHECK(hipMemcpy(dkv.get(), c.bytes.data(), c.bytes.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dq.get(), q.data(), q.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemset(dtap.get(), 0, tap.size() * 4));
    Args a{dkv.get<uint8_t>(), c.row, dq.get<float>(), 1.0f / std::sqrt((float)HD), ce, {}, dtap.get<float>()};
    std::memcpy(a.tail_sub, tail_sub, sizeof(a.tail_sub));
    a.fix = fix.on, a.g_sh = fix.g_sh, a.nt = fix.nt;
    a.cells0 = fix.cells0;
    k_stages<HD><<<1, fa::THREADS>>>(a);
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(tap.data(), dtap.get(), tap.size() * 4, hipMemcpyDeviceToHost));
    return {std::move(tap), steps};
}

enum Kind { PT, PS, VEC, ACC };
struct Stage {
    const char* name;
    Kind kind;
    size_t off;
};

constexpr Stage kStages[] = {{"partial scores", PT, 0},
                             {"probabilities", PS, 8 * 16 * fa::CC},
                             {"running max", VEC, 8 * 16 * fa::CC + 256},
                             {"running sum", VEC, 8 * 16 * fa::CC + 272},
                             {"rescale factor", VEC, 8 * 16 * fa::CC + 288},
                             {"accumulator after the rescale", ACC, 8 * 16 * fa::CC + 304},
                             {"accumulator after P times V", ACC, 8 * 16 * fa::CC + 304 + 0}};

// The values of row `row` of one stage in one step (the accumulators: the second plane follows the first)
template <int HD>
std::vector<float> row_values(const float* step, const Stage& s, int row, bool second, int valid) {
    std::vector<float> v;
    if (s.kind == PT)
        for (int p = 0; p < 8; p++)
            for (int c = 0; c < valid; c++)
                v.push_back(step[(p * 16 + row) * fa::CC + c]);  // masked cells hold other K
    if (s.kind == PS)
        for (int c = 0; c < fa::CC; c++) v.push_back(step[s.off + row * fa::CC + c]);
    if (s.kind == VEC) v.push_back(step[s.off + row]);
    if (s.kind == ACC)
        for (int w = 0; w < HD / 16; w++)
            for (int c = 0; c < 16; c++)
                v.push_back(step[s.off + (second ? (size_t)(HD / 16) * 256 : 0) + (w * 16 + row) * 16 + c]);
    return v;
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// What one case found: the first stage, step, row and index that differ, or none
struct Finding {
    bool found = false;
    std::string text;
};

template <int HD>
Finding first_difference(const Run& packed, const Run& single, int token, int row_p, int row_s, int64_t n_cells) {
    const int steps_w1 = single.steps;
    Finding f;
    for (int st = 0; st < packed.steps && !f.found; st++) {
        const int sw = std::min(st, steps_w1 - 1);  // after its last cell a token's accumulator must stay as it was
        const float* ps = &packed.tap[(size_t)st * tap_floats<HD>()];
        const float* ss = &single.tap[(size_t)sw * tap_floats<HD>()];
        const int valid = (int)std::clamp<int64_t>(n_cells - (int64_t)sw * fa::CC, 0, fa::CC);
        for (size_t k = 0; k < 7 && !f.found; k++) {
            if (st >= steps_w1 && k < 6) continue;  // past its cells only the accumulator is compared
            const bool second = k == 6;
            const std::vector<float> a = row_values<HD>(ps, kStages[k], row_p, second, valid);
            const std::vector<float> b = row_values<HD>(ss, kStages[k], row_s, second, valid);
            for (size_t i = 0; i < a.size() && !f.found; i++)
                if (bits(a[i]) != bits(b[i])) {
                    f.found = true;
                    char buf[256];
                    std::snprintf(
                        buf, sizeof(buf),
                        "token %d head %d, step %d (%s), stage \"%s\", value %zu: packed %.9g (%08x), width 1 "
                        "%.9g (%08x)",
                        token, row_s, st, st >= steps_w1 ? "past its cells" : "own cells", kStages[k].name, i, a[i],
                        bits(a[i]), b[i], bits(b[i]));
                    f.text = buf;
                }
        }
    }
    return f;
}

// One case: nt tokens of g heads each at positions pos0 + 0 .. nt - 1, packed against one run per token
struct Case {
    int g, nt;
    int64_t pos0;
    bool fill_pad, fix;  // fix: the packed run applies the P times V repair
};

// The queries of the packed tile (row r: token r >> g_sh, head r & (g - 1)) and the tail each wave must not see
template <int HD>
void packed_inputs(const Case& cs, const std::vector<float>& qs, std::vector<float>& q, int* tail) {
    const int g_sh = __builtin_ctz(cs.g);
    for (int r = 0; r < 16; r++) {
        const int tb = r >> g_sh, gh = r & (cs.g - 1);
        if (tb < cs.nt) std::memcpy(&q[(size_t)r * HD], &qs[((size_t)tb * cs.g + gh) * HD], HD * 4);
    }
    const int64_t ce = cs.pos0 + cs.nt;
    for (int w = 0; w < 16; w++) {
        const int tb = w >> g_sh;
        const int64_t n_w = cs.pos0 + tb + 1;
        tail[w] = tb >= cs.nt ? (1 << 29) : (ce > n_w ? (int)(ce - n_w) : 0);
    }
}

// The same tokens one by one; the pad rows (heads past g) are zero, or a copy of a real head when filled
template <int HD>
std::vector<float> single_inputs(const Case& cs, const std::vector<float>& qs, int token) {
    std::vector<float> q1(16 * HD, 0.0f);
    for (int h = 0; h < 16; h++)
        if (h < cs.g || cs.fill_pad)
            std::memcpy(&q1[(size_t)h * HD], &qs[((size_t)token * cs.g + h % cs.g) * HD], HD * 4);
    return q1;
}

template <int HD>
int run_case(const Cache& cache, std::mt19937& rng, const Case& cs) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> qs((size_t)cs.nt * cs.g * HD), q(16 * HD, 0.0f);
    for (auto& v : qs) v = nd(rng);
    int tail[16];
    packed_inputs<HD>(cs, qs, q, tail);
    Fix fix;
    fix.on = cs.fix, fix.g_sh = __builtin_ctz(cs.g), fix.nt = cs.nt;
    fix.cells0 = cs.pos0 + 1;
    const Run packed = run_tile<HD>(cache, q, tail, cs.pos0 + cs.nt, fix);
    for (int t = 0; t < cs.nt; t++) {
        const int tail1[16] = {};
        const Run single = run_tile<HD>(cache, single_inputs<HD>(cs, qs, t), tail1, cs.pos0 + t + 1);
        for (int h = 0; h < cs.g; h++) {
            const Finding f = first_difference<HD>(packed, single, t, t * cs.g + h, h, cs.pos0 + t + 1);
            if (!f.found) continue;
            std::printf("  HD %d, g %d, nt %d, pos0 %lld, %s pad rows%s: %s\n", HD, cs.g, cs.nt, (long long)cs.pos0,
                        cs.fill_pad ? "filled" : "zero", cs.fix ? ", WITH the P x V repair" : "", f.text.c_str());
            return 1;
        }
    }
    return 0;
}

template <int HD>
int run_all_cases(std::mt19937& rng, int* diffs_fix) {
    const Cache cache = make_cache<HD>(rng);
    int diffs = 0, cases = 0, fixed = 0;
    for (const int g : {1, 2, 4, 8})
        for (const int nt : {2, 16 / g})
            for (const int64_t pos0 : {19, 31, 32, 100})
                for (const bool fill : {false, true}) {
                    diffs += run_case<HD>(cache, rng, {g, nt, pos0, fill, false});
                    fixed += run_case<HD>(cache, rng, {g, nt, pos0, fill, true});
                    cases++;
                }
    std::printf("HD %d: %d of %d cases differ (packed against width 1), %d with the P x V repair\n", HD, diffs, cases,
                fixed);
    *diffs_fix += fixed;
    return diffs;
}

}  // namespace

int main() {
    std::mt19937 rng(11);
    int fixed = 0;
    const int d = run_all_cases<128>(rng, &fixed) + run_all_cases<256>(rng, &fixed);
    std::printf("fattn_stages: packed differs from width 1 in %d cases without the repair, %d with it\n", d, fixed);
    return fixed ? 1 : 0;  // the repair is the proposed behavior; without it the known RDNA 3 difference only prints
}
