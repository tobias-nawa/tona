// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for the core/backend.h split (backend_types.h, backend_stats.h, backend_facets.h) and non-throwing facet
// capability queries (as_stashable / as_speculative).
#include <cstdint>
#include <vector>

#include "core/backend.h"
#include "testing/test_support.h"

namespace tona::test {
bool verify_backend_types_and_stats_standalone();
}  // namespace tona::test

namespace {

using namespace tona::backend;

class BareBackend : public Backend {
public:
    Info info() const override { return {"bare"}; }
    const Stats& stats() const override { return st_; }
    const float* forward(const int32_t*, int) override { return nullptr; }
    const float* forward_multi(const int*, const int*, int, const int32_t*) override { return nullptr; }
    void commit(int) override {}
    void prefill(const int32_t*, int, std::vector<float>*) override {}
    void reset() override {}
    int64_t pos() const override { return 0; }
    int64_t max_ctx() const override { return 64; }
    const std::vector<int32_t>& tokens() const override { return toks_; }

private:
    Stats st_;
    std::vector<int32_t> toks_;
};

class StashOnlyBackend final : public BareBackend {
public:
    void save_state() override { saved_ = true; }
    bool has_state() const override { return saved_; }
    size_t state_bytes() const override { return 256; }
    void stash(HostSnap& out) const override {
        out = {};
        out.pos = 1;
        out.tokens = {42};
    }

private:
    bool saved_ = false;
};

class SpecOnlyBackend final : public BareBackend {
public:
    bool has_mtp() const override { return mtp_on_; }
    const PassCosts* pass_costs() const override { return costs_on_ ? &costs_ : nullptr; }
    MtpPick mtp_fill(int32_t tok) override { return {tok + 1, 0.75}; }
    bool mtp_on_ = true;
    bool costs_on_ = false;

private:
    PassCosts costs_{};
};

class ExplicitOverrideBackend final : public BareBackend {
public:
    StashableBackend* as_stashable() override { return stash_on_ ? this : nullptr; }
    const StashableBackend* as_stashable() const override { return stash_on_ ? this : nullptr; }
    SpeculativeBackend* as_speculative() override { return spec_on_ ? this : nullptr; }
    const SpeculativeBackend* as_speculative() const override { return spec_on_ ? this : nullptr; }

    bool stash_on_ = true;
    bool spec_on_ = true;
};

void test_bare_backend_facets() {
    BareBackend b;
    const BareBackend& cb = b;
    EXPECT(b.modality() == Modality::Text);
    EXPECT(b.as_stashable() == nullptr);
    EXPECT(cb.as_stashable() == nullptr);
    EXPECT(b.as_speculative() == nullptr);
    EXPECT(cb.as_speculative() == nullptr);
}

void test_stashable_facet() {
    StashOnlyBackend b;
    const StashOnlyBackend& cb = b;
    StashableBackend* st = b.as_stashable();
    const StashableBackend* cst = cb.as_stashable();
    EXPECT(st != nullptr && cst != nullptr);
    EXPECT(b.as_speculative() == nullptr);
    EXPECT(cb.as_speculative() == nullptr);

    st->save_state();
    EXPECT(cst->has_state());
    EXPECT(cst->state_bytes() == 256);
    HostSnap snap;
    cst->stash(snap);
    EXPECT(snap.pos == 1 && snap.tokens.size() == 1 && snap.tokens[0] == 42);
}

void test_speculative_facet() {
    SpecOnlyBackend b;
    const SpecOnlyBackend& cb = b;
    EXPECT(b.as_stashable() == nullptr);
    SpeculativeBackend* sp = b.as_speculative();
    const SpeculativeBackend* csp = cb.as_speculative();
    EXPECT(sp != nullptr && csp != nullptr);
    EXPECT(csp->has_mtp());
    const MtpPick pk = sp->mtp_fill(10);
    EXPECT(pk.token == 11 && pk.q == 0.75);

    b.mtp_on_ = false;
    EXPECT(b.as_speculative() == nullptr);
    b.costs_on_ = true;
    EXPECT(b.as_speculative() != nullptr);
    EXPECT(cb.as_speculative() != nullptr);
}

void test_explicit_facet_overrides() {
    ExplicitOverrideBackend b;
    const ExplicitOverrideBackend& cb = b;
    EXPECT(b.as_stashable() != nullptr && cb.as_stashable() != nullptr);
    EXPECT(b.as_speculative() != nullptr && cb.as_speculative() != nullptr);

    b.stash_on_ = false;
    EXPECT(b.as_stashable() == nullptr && cb.as_stashable() == nullptr);
    EXPECT(b.as_speculative() != nullptr);

    b.spec_on_ = false;
    EXPECT(b.as_speculative() == nullptr && cb.as_speculative() == nullptr);
}

}  // namespace

int main() {
    return tona::test::run("backend_facets", [] {
        EXPECT(tona::test::verify_backend_types_and_stats_standalone());
        test_bare_backend_facets();
        test_stashable_facet();
        test_speculative_facet();
        test_explicit_facet_overrides();
    });
}
