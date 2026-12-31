// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The MTP head travels with a stashed conversation on Metal (backends/metal/mtp_stash.h), on the mini Ornith and the
// mini Coder with its head: conversation A, then B in the same slot, then A back from the stash drafts the same picks
// and logits bit for bit as A without the switch, with the same number of head passes (no catch-up). The stash
// without the head part (dring dropped) still works and catches up.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "models/qwen35moe/qwen35moe.h"
#include "models/qwen4exp/qwen4exp.h"
#include "testing/test_support.h"

namespace {

constexpr int kPrompt = 40, kSteps = 6;

struct Drafts {
    std::vector<int32_t> picks;
    std::vector<float> logits;
    int64_t passes = 0;
};

std::vector<int32_t> prompt(uint32_t vocab, int mul, int add) {
    std::vector<int32_t> t(kPrompt + kSteps);
    for (size_t i = 0; i < t.size(); i++) t[i] = static_cast<int32_t>((i * mul + add) % vocab);
    return t;
}

// From the save point after the prompt: a fill, then target pass, commit and fill for each next token
Drafts draft(tona::backend::Backend& be, const std::vector<int32_t>& t) {
    Drafts d;
    const int64_t p0 = be.stats().mtp_passes;
    for (int k = 0; k < kSteps; k++) {
        const tona::backend::MtpPick pk = be.mtp_fill(t[kPrompt + k]);
        d.picks.push_back(pk.token);
        const float* lg = be.mtp_logits();
        d.logits.insert(d.logits.end(), lg, lg + be.mtp_rows());
        be.forward(&t[kPrompt + k], 1);
        be.commit(1);
    }
    d.passes = be.stats().mtp_passes - p0;
    return d;
}

void start(tona::backend::Backend& be, const std::vector<int32_t>& t) {
    be.reset();
    be.prefill(t.data(), kPrompt, nullptr);
    be.save_state();
}

bool same(const Drafts& a, const Drafts& b) {
    return a.picks == b.picks && a.logits.size() == b.logits.size() &&
           std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)) == 0;
}

void check(const char* name, tona::backend::Backend& be, uint32_t vocab) {
    EXPECT(be.has_mtp());
    be.mtp_keep_logits(true);
    const std::vector<int32_t> a = prompt(vocab, 7, 3), b = prompt(vocab, 13, 5);
    // The head takes rows of its vocabulary in on demand (mtp_dyn): both conversations once first, so every compared
    // run sees the same rows
    for (const std::vector<int32_t>* t : {&a, &b}) start(be, *t), draft(be, *t);
    start(be, a);
    const Drafts alone = draft(be, a);

    start(be, a);
    tona::backend::HostSnap snap;
    be.stash(snap);
    EXPECT(!snap.dring.empty() && snap.bytes() <= be.stash_bytes());
    start(be, b);
    draft(be, b);
    start(be, a);  // the same history again: the same bytes, rows the head has not computed included (zeroed)
    tona::backend::HostSnap again;
    be.stash(again);
    EXPECT(again.dring.size() == snap.dring.size() &&
           std::memcmp(again.dring.data(), snap.dring.data(), snap.dring.size()) == 0);
    start(be, b);
    draft(be, b);
    be.unstash(snap);
    const Drafts back = draft(be, a);

    snap.dring.clear();  // a server that dropped the head part: the head catches up from 0
    start(be, b);
    be.unstash(snap);
    const Drafts caught = draft(be, a);

    EXPECT(same(alone, back) && back.passes == alone.passes);
    EXPECT(caught.passes > alone.passes);
    std::printf("  %-6s A alone %lld head passes; A, B, A back: %s, %lld passes; without the head part: %lld passes\n",
                name, (long long)alone.passes, same(alone, back) ? "same picks and logits" : "DIFFERENT",
                (long long)back.passes, (long long)caught.passes);
}

}  // namespace

static int run(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: test_mtp_stash_metal MINI_ORNITH.gguf MINI_CODER.gguf MINI_CODER_MTP.gguf\n");
        return 2;
    }
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    tona::test::set_env("TONA_SEQS", "1");
    tona::metal::register_backend();
    const std::string ornith = argv[1], coder = argv[2], coder_mtp = argv[3];
    return tona::test::run("mtp_stash_metal", [&] {
        tona::backend::CreateOptions opts{};
        opts.max_ctx = 256;
        const tona::Qwen35MoeModel om(ornith);
        check("ornith", *tona::metal::create(om, opts), om.hp().vocab);
        const tona::Qwen4ExpModel cm(coder);
        const tona::MtpHead head(coder_mtp, cm.hp());
        opts.mtp = &head;
        check("coder", *tona::metal::create(cm, opts), cm.hp().vocab);
    });
}

int main(int argc, char** argv) {
    return tona::test::guard("mtp_stash_metal", [&] { return run(argc, argv); });
}
