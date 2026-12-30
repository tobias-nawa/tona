// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations in the one KV buffer of the HIP backend of Ministral 3 (core/memory/kv_regions.h, #1638): the
// logits of each are bit for bit those of the same conversation alone (TONA_DETERMINISTIC=1), with the second started
// while the first runs, with the second moved down to row 0 when the first leaves and it outgrows its region, and with
// the first growing into the rows of the second after that one left. A request past the border fails and leaves the
// other conversation's rows alone. Synthetic model (testing/mini_ministral3.h), int8 and F16 KV cache. Needs the GPU.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "backends/hip/models/ministral3/backend.h"
#include "models/ministral3/ministral3.h"
#include "testing/mini_ministral3.h"
#include "testing/test_support.h"

namespace {

using Logits = std::vector<std::vector<float>>;

struct Chat {
    Chat(int s, std::vector<int32_t> q, size_t p) : slot(s), seq(std::move(q)), prefill(p) {}
    int slot;
    std::vector<int32_t> seq;
    size_t prefill, done = 0;  // positions in the buffer so far
    Logits got;
};

std::vector<int32_t> tokens_of(size_t n, uint32_t mul, size_t vocab) {
    std::vector<int32_t> s(n);
    for (size_t i = 0; i < n; i++) s[i] = (int32_t)((i * mul + 5) % vocab);
    return s;
}

// The prompt as one prefill, then one pass per token with its logits
void begin(tona::backend::Backend& bk, Chat& c) {
    bk.use_slot(c.slot);
    if (!bk.kv_reserve((int64_t)c.prefill + 1)) throw std::runtime_error("no rows for the prompt");
    bk.prefill(c.seq.data(), (int)c.prefill);
    c.done = c.prefill;
}

// n passes; false when the rows are not there
bool steps(tona::backend::Backend& bk, Chat& c, size_t n, size_t vocab) {
    bk.use_slot(c.slot);
    for (size_t k = 0; k < n && c.done < c.seq.size(); k++) {
        if (!bk.kv_reserve((int64_t)c.done + 1)) return false;
        const float* lg = bk.forward(&c.seq[c.done], 1);
        c.got.emplace_back(lg, lg + vocab);
        bk.commit(1);
        c.done++;
    }
    return true;
}

Logits alone(tona::backend::Backend& bk, const Chat& proto, size_t vocab) {
    Chat c(0, proto.seq, proto.prefill);
    bk.use_slot(0);
    bk.reset();
    begin(bk, c);
    steps(bk, c, c.seq.size(), vocab);
    bk.use_slot(0);
    bk.reset();
    return c.got;
}

int differ(const Logits& a, const Logits& b, const char* what) {
    int bad = a.size() != b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); i++)
        bad += std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0;
    std::printf("  %s: %zu passes, %d not bit-identical\n", what, a.size(), bad);
    return bad;
}

// One loan of the whole cache block, overwritten with a pattern (not zero: a row that comes back wrong must differ)
int one_loan(tona::backend::Backend& bk, const char* what) {
    const size_t cap = bk.lend_capacity();
    void* p = cap ? bk.lend_scratch(cap) : nullptr;
    if (!p) {
        std::printf("  loan %s: refused (capacity %zu)\n", what, cap);
        return 1;
    }
    if (hipMemset(p, 0xA5, cap) != hipSuccess || hipDeviceSynchronize() != hipSuccess) std::abort();
    bk.return_scratch();
    return 0;
}

struct Refs {
    const Logits *a, *b;
};

// The page reader borrows the cache block between passes (Backend::lend_scratch): the used rows of both conversations
// wait in host memory, the block is overwritten with a pattern, the rows come back; every pass is bit for bit that of
// the run without a loan
int loan_scenario(tona::backend::Backend& bk, size_t V, const Chat& pa, const Chat& pb, const Refs& refs) {
    int bad = 0;
    Chat a = pa, b = pb;
    bk.deactivate_slot(1);
    bk.deactivate_slot(0);
    bad += one_loan(bk, "with no conversation");
    a.seq.resize(120), b.seq.resize(120);
    begin(bk, a);
    steps(bk, a, 10, V);
    bad += one_loan(bk, "with one conversation");
    begin(bk, b);
    steps(bk, b, 8, V);
    for (int round = 0; round < 3; round++) {
        bad += one_loan(bk, "with two conversations");
        steps(bk, a, 7, V), steps(bk, b, 5, V);
    }
    while (a.done < a.seq.size() || b.done < b.seq.size()) steps(bk, a, 5, V), steps(bk, b, 3, V);
    Logits ra5((*refs.a).begin(), (*refs.a).begin() + (ptrdiff_t)a.got.size()),
        rb5((*refs.b).begin(), (*refs.b).begin() + (ptrdiff_t)b.got.size());
    bad += differ(a.got, ra5, "A through the loans") + differ(b.got, rb5, "B through the loans");
    return bad;
}

int run(bool f16, const std::string& path) {
    if (f16)
        tona::test::set_env("TONA_KV_FORMAT", "f16");
    else
        tona::test::unset_env("TONA_KV_FORMAT");
    const tona::Mistral3Model m(path);
    const size_t V = m.hp().vocab;
    auto bk = tona::gpu::ministral3::create(m, 256);  // the mini model has a context of 256
    std::printf("ministral3 hip slots (%s KV), context %lld\n", f16 ? "F16" : "int8", (long long)bk->max_ctx());
    const Chat pa(0, tokens_of(240, 7, V), 24), pb(1, tokens_of(240, 11, V), 16);
    const Logits ref_a = alone(*bk, pa, V), ref_b = alone(*bk, pb, V);
    int bad = 0;

    // 1. B starts while A runs; both answer in turns
    Chat a = pa, b = pb;
    a.seq.resize(100), b.seq.resize(100);
    begin(*bk, a);
    steps(*bk, a, 8, V);
    begin(*bk, b);
    while (a.done < a.seq.size() || b.done < b.seq.size()) steps(*bk, a, 5, V), steps(*bk, b, 3, V);
    Logits ra(ref_a.begin(), ref_a.begin() + (ptrdiff_t)a.got.size()),
        rb(ref_b.begin(), ref_b.begin() + (ptrdiff_t)b.got.size());
    bad += differ(a.got, ra, "A beside B") + differ(b.got, rb, "B beside A");

    // 2. A leaves; B outgrows its region and moves down to row 0
    bk->deactivate_slot(0);
    b.seq = pb.seq;
    EXPECT(steps(*bk, b, 240, V));
    bad += differ(b.got, ref_b, "B moved to row 0");

    // 3. A starts again beside B, B leaves, A grows into its rows; B's request for more than its region reports A
    bk->deactivate_slot(1);
    bk->deactivate_slot(0);
    a = pa, b = pb;
    a.seq.resize(200), b.seq.resize(200);
    begin(*bk, a);
    steps(*bk, a, 8, V);
    begin(*bk, b);
    steps(*bk, b, 8, V);
    bk->use_slot(0);
    EXPECT(!bk->kv_reserve(200));  // beyond A's region while B holds the rest
    EXPECT(bk->kv_blocker() == 1);
    bk->use_slot(1);
    EXPECT(!bk->kv_reserve(200) && bk->kv_blocker() == 0);
    bk->deactivate_slot(1);
    a.seq = pa.seq;
    EXPECT(steps(*bk, a, 240, V));
    bad += differ(a.got, ref_a, "A grown into the rows of B");

    // 4. a pass over the border fails and the other conversation keeps its rows
    bk->deactivate_slot(0);
    a = pa, b = pb;
    a.seq.resize(60), b.seq.resize(60);
    begin(*bk, a);
    begin(*bk, b);
    bk->use_slot(0);
    bool threw = false;
    try {
        std::vector<int32_t> big(150, 1);
        bk->prefill(big.data(), 150);
    } catch (const std::exception&) {
        threw = true;
    }
    EXPECT(threw);
    b.seq = pb.seq;
    b.seq.resize(120);
    steps(*bk, a, 20, V);
    steps(*bk, b, 200, V);
    Logits rb2(ref_b.begin(), ref_b.begin() + (ptrdiff_t)b.got.size());
    bad += differ(b.got, rb2, "B after A's rejected prompt");

    bad += loan_scenario(*bk, V, pa, pb, {&ref_a, &ref_b});
    return bad;
}

}  // namespace

int main() {
    try {
        tona::test::set_env("TONA_DETERMINISTIC", "1");
        const std::string path = (std::filesystem::temp_directory_path() / "test_gpu_ministral3_slots.gguf").string();
        tona::testing::write_mini_ministral3(path, true);
        int fails = run(false, path);
        fails += run(true, path);
        std::filesystem::remove(path);
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_gpu_ministral3_slots: %s\n", e.what());
        return 1;
    }
}
