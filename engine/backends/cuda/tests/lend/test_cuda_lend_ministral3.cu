// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cache of Ministral 3 lent to the page reader (Backend::lend_scratch): a chat runs to a position, a loan
// overwrites the whole block with a pattern (rows above the position and padding included), the block comes back, and
// every later pass gives the logits of a run without a loan bit for bit (TONA_DETERMINISTIC=1), with the int8 and the
// F16 cache, after single passes, after a prefill, and with an uncommitted pass at the loan. Synthetic model
// (testing/mini_ministral3.h). Needs the GPU.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#include "backends/cuda/cuda.h"
#include "models/ministral3/ministral3.h"
#include "testing/inkling_slots_proof.h"
#include "testing/mini_ministral3.h"
#include "testing/test_support.h"

namespace {

constexpr int kLen = 64;
constexpr int kAt = 40;

using Logits = std::vector<std::vector<float>>;

int run_two_chats(tona::backend::Backend& bk, size_t V);

// Which byte the loan writes over the block: the default is the pattern; TONA_TEST_LEND_FILL=-1 only lends and returns
// (separates the copy of the rows from the effect of the pattern), 0 clears the block
int fill_byte() {
    const char* v = std::getenv("TONA_TEST_LEND_FILL");
    return v ? std::atoi(v) : 0xA5;
}

void loan_with_pattern(tona::backend::Backend& b) {
    void* p = b.lend_scratch(b.lend_capacity());
    EXPECT(p != nullptr);
    if (!p) return;
    if (fill_byte() >= 0) EXPECT(cudaMemset(p, fill_byte(), b.lend_capacity()) == cudaSuccess);
    EXPECT(cudaDeviceSynchronize() == cudaSuccess);
    b.return_scratch();
}

// Steps from `from` on, one token per pass, collecting the logits of each
void run_steps(tona::backend::Backend& b, const std::vector<int32_t>& seq, size_t from, size_t V, Logits& out) {
    for (size_t i = from; i < seq.size(); i++) {
        const float* lg = b.forward(&seq[i], 1);
        out.emplace_back(lg, lg + V);
        b.commit(1);
    }
}

int run(bool f16, const std::string& path) {
    if (f16)
        tona::test::set_env("TONA_KV_FORMAT", "f16");
    else
        tona::test::unset_env("TONA_KV_FORMAT");
    const tona::Mistral3Model m(path);
    const size_t V = m.hp().vocab;
    tona::backend::CreateOptions o;
    o.max_ctx = 128;
    auto bk = tona::cuda::create(m, o);
    std::vector<int32_t> seq(kLen);
    for (size_t i = 0; i < seq.size(); i++) seq[i] = static_cast<int32_t>((i * 7 + 3) % V);

    Logits ref;
    run_steps(*bk, seq, 0, V, ref);

    // 1. single passes, loan after kAt tokens
    bk->reset();
    Logits got;
    run_steps(*bk, {seq.begin(), seq.begin() + kAt}, 0, V, got);
    loan_with_pattern(*bk);
    run_steps(*bk, seq, kAt, V, got);
    int bad = 0;
    for (size_t i = 0; i < ref.size(); i++) bad += got[i] != ref[i];
    std::printf("  scenario 1 (single passes): %d not bit-identical (fill %d)\n", bad, fill_byte());

    // 2. a prefill to kAt, loan, then the rest by single passes. The prefill kernels write other rows than single
    // passes (other products), so the reference is the same prefill without a loan.
    bk->reset();
    bk->prefill(seq.data(), kAt, nullptr);
    Logits ref_prefill;
    run_steps(*bk, seq, kAt, V, ref_prefill);
    bk->reset();
    bk->prefill(seq.data(), kAt, nullptr);
    loan_with_pattern(*bk);
    Logits after_prefill;
    run_steps(*bk, seq, kAt, V, after_prefill);
    const int bad1 = bad;
    for (size_t i = 0; i < after_prefill.size(); i++) bad += after_prefill[i] != ref_prefill[i];
    std::printf("  scenario 2 (prefill): %d not bit-identical\n", bad - bad1);

    // 3. a pass of 3 that is not committed yet at the loan, then commit 3 and go on
    bk->reset();
    Logits third;
    run_steps(*bk, {seq.begin(), seq.begin() + kAt}, 0, V, third);
    bk->forward(&seq[kAt], 3);
    loan_with_pattern(*bk);
    bk->commit(3);
    third.resize(0);
    run_steps(*bk, seq, kAt + 3, V, third);
    const int bad2 = bad;
    for (size_t i = 0; i < third.size(); i++) bad += third[i] != ref[kAt + 3 + i];
    std::printf("  scenario 3 (pass of 3 in flight): %d not bit-identical\n", bad - bad2);

    bad += run_two_chats(*bk, V);
    std::printf("ministral3 cuda lend (%s KV): %zu rows, %d not bit-identical\n", f16 ? "F16" : "int8",
                ref.size() + after_prefill.size() + third.size(), bad);
    EXPECT(bad == 0);
    return bad != 0;
}

// Two conversations resident in one backend (regions of one cache, core/memory/kv_regions.h): both run, the turn
// changes every few passes, the loan comes after the first rounds and overwrites the whole block, and both go on with
// the logits of a run without a loan, bit for bit. The rows of BOTH regions must come back.
tona::testing::Logits two_chats(tona::backend::Backend& bk, size_t V, bool with_loan, tona::testing::Chat& a,
                                tona::testing::Chat& b) {
    using namespace tona::testing;
    a.got.clear(), b.got.clear(), a.done = b.done = 0;
    begin(bk, a);
    begin(bk, b);
    for (int round = 0; a.done < a.seq.size() || b.done < b.seq.size(); round++) {
        if (with_loan && round == 3) loan_with_pattern(bk);
        EXPECT(steps(bk, a, 3, V));
        EXPECT(steps(bk, b, 3, V));
    }
    bk.deactivate_slot(0);
    bk.deactivate_slot(1);
    Logits all = a.got;
    all.insert(all.end(), b.got.begin(), b.got.end());
    return all;
}

int run_two_chats(tona::backend::Backend& bk, size_t V) {
    using namespace tona::testing;
    if (bk.seqs() < 2) {
        std::printf("two chats: this backend runs one conversation, skipped\n");
        return 0;
    }
    bk.deactivate_slot(0);
    bk.deactivate_slot(1);
    Chat a(0, tokens_of(48, 7, V), 20), b(1, tokens_of(48, 11, V), 16);
    const Logits ref = two_chats(bk, V, false, a, b);
    const Logits got = two_chats(bk, V, true, a, b);
    int bad = 0;
    for (size_t i = 0; i < ref.size(); i++) bad += got[i] != ref[i];
    std::printf("two chats with a loan: %zu rows, %d not bit-identical\n", ref.size(), bad);
    EXPECT(ref.size() == got.size() && bad == 0);
    return bad;
}
}  // namespace

int main() {
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    const std::string path = (std::filesystem::temp_directory_path() / "test_cuda_lend_ministral3.gguf").string();
    tona::testing::write_mini_ministral3(path, true);
    int fails = run(false, path);
    fails += run(true, path);
    std::filesystem::remove(path);
    return fails || tona::test::finish("cuda_lend_ministral3") ? 1 : 0;
}
