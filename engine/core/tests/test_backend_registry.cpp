// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Backend selection: "auto" takes the usable backend with the best tier for the architecture, then the first in the
// auto order (never the registration order), a name takes only that backend, an unsupported architecture or weight type
// is refused with the reason, and every failure names the candidates
#include <cstdio>
#include <stdexcept>
#include <string>

#include "core/registry.h"
#include "models/audio/registry.h"
#include "models/qwen3_embed/embedder.h"
#include "testing/test_support.h"

namespace reg = tona::backend::registry;
using tona::ArchId;

namespace {

bool no(std::string& why) {
    why = "no such device";
    return false;
}
bool yes(std::string&) { return true; }
std::unique_ptr<tona::backend::Backend> none(const tona::ModelBase&, const tona::backend::CreateOptions&) {
    return nullptr;
}
constexpr uint32_t F32 = 0, Q8_0 = 8, IQ2_XXS = 16;

std::vector<reg::ArchSupport> coder_only() { return {{ArchId::Qwen4Exp, {F32, Q8_0}, reg::Tier::One}}; }

// The message of the exception pick(name, arch) throws, or "" if it does not throw
std::string error_of(const char* name, ArchId arch = ArchId::Qwen4Exp) {
    try {
        reg::pick(name, arch);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

// A model that only exists to carry an architecture and a tensor directory
class FakeModel final : public tona::ModelBase {
public:
    FakeModel(ArchId arch, const std::string& path) : ModelBase(arch, path) {}
    tona::WeightPlan plan() const override { return {}; }
    tona::T embedding_table() const override { return nullptr; }
    tona::T lm_head() const override { return nullptr; }
    tona::ChatFamily chat_family() const override { return tona::ChatFamily::Qwen3Coder; }
    tona::MtpSource mtp_source() const override { return tona::MtpSource::None; }
    void fingerprint(tona::Hasher&) const override {}
    std::string describe() const override { return "fake"; }
};

// A GGUF with one tensor of one block of the given name and ggml type (zeros) and one F32 norm
std::string write_model(const tona::test::TempDir& dir, const std::string& tensor, uint32_t type) {
    tona::test::GgufWriter w;
    w.header(2, 1);
    w.kv_str("general.architecture", "qwen4exp");
    w.tensor(tensor, {tona::ggml_type_info(type)->block_elems}, type, 0);
    w.tensor("blk.0.attn_norm.weight", {4}, F32, 96);
    w.align();
    w.b.resize(w.b.size() + 96 + 16, 0);
    const std::string path = (dir.path() / ("m" + std::to_string(type) + ".gguf")).string();
    w.save(path);
    return path;
}

// auto skips a backend whose probe fails; of the working ones of one tier the auto order decides, not the registration
void test_auto_follows_the_order() {
    EXPECT(error_of("auto").contains("without a backend"));
    reg::set_auto_order({"slow", "third", "second", "first", "bolt-only"});
    // A backend that is only taken by name leaves "auto" with nothing to take
    reg::add({"named", yes, coder_only(), none, false});
    EXPECT(error_of("auto").contains("no backend is taken automatically"));
    reg::add({"first", no, coder_only(), none});
    EXPECT(error_of("auto").contains("first: no such device"));
    reg::add({"second", yes, coder_only(), none});
    reg::add({"third", yes, coder_only(), none});
    EXPECT(reg::pick("auto", ArchId::Qwen4Exp).name == "third");
    EXPECT(reg::pick("", ArchId::Qwen4Exp).name == "third");
}

void test_names_pick_one_or_list_the_candidates() {
    EXPECT(reg::pick("third", ArchId::Qwen4Exp).name == "third");
    EXPECT(error_of("first").contains("first: no such device"));
    const std::string unknown = error_of("other");
    EXPECT(unknown.contains("unknown backend \"other\""));
    EXPECT(unknown.contains("first, second, third"));
}

void test_a_name_registers_once() {
    bool twice = false;
    try {
        reg::add({"second", yes, coder_only(), none});
    } catch (const std::logic_error&) {
        twice = true;
    }
    EXPECT(twice);
    EXPECT(reg::entries().size() == 4);
}

// A backend refuses an architecture it does not list, and auto moves on to the one that lists it
void test_architecture_refusal() {
    const std::string e = error_of("auto", ArchId::NemotronHMoe);
    EXPECT(e.contains("no usable backend"));
    for (const char* name : {"first", "second", "third"})
        EXPECT(e.contains(std::string(name) + ": no support for nemotron_h_moe"));
    EXPECT(error_of("second", ArchId::Qwen35Moe).contains("second: no support for qwen35moe"));

    reg::add({"bolt-only", yes, {{ArchId::NemotronHMoe, {F32, IQ2_XXS}, reg::Tier::Two}}, none});
    EXPECT(reg::pick("auto", ArchId::NemotronHMoe).name == "bolt-only");
    EXPECT(reg::pick("auto", ArchId::Qwen4Exp).name == "third");  // the new entry does not take the Coder
}

// create() names the first tensor whose type the backend has no kernel for
void test_weight_type_refusal(const tona::test::TempDir& dir) {
    const FakeModel ok(ArchId::Qwen4Exp, write_model(dir, "blk.1.ffn_up_exps.weight", Q8_0));
    EXPECT(reg::create("second", ok, {}) == nullptr);  // the fake backend returns no backend, without throwing

    const FakeModel bad(ArchId::Qwen4Exp, write_model(dir, "blk.1.ffn_up_exps.weight", IQ2_XXS));
    try {
        reg::create("second", bad, {});
        EXPECT(false);
    } catch (const std::runtime_error& e) {
        EXPECT(std::string(e.what()) ==
               "blk.1.ffn_up_exps.weight is IQ2_XXS; second has no kernel for it for qwen4exp");
    }
}

// A type list built from a table (the Metal backend's kernel suffixes): exactly its types
void test_quant_set_from_a_table() {
    const reg::QuantSet s(std::set<uint32_t>{0, 16, 1019});
    EXPECT(s.contains(16) && s.contains(1019) && !s.contains(12) && s.types().size() == 3);
}

void test_support_matrix() {
    const std::string m = reg::support_matrix();
    EXPECT(m.contains("second") && m.contains("tier 1"));
    EXPECT(m.contains("bolt-only") && m.contains("nemotron_h_moe") && m.contains("tier 2") && m.contains("IQ2_XXS"));
}

// A better tier wins over the auto order; a usable backend of the same tier missing from the order is a build error
void test_tier_before_order() {
    reg::add({"slow", yes, {{ArchId::Qwen4Exp, {F32, Q8_0}, reg::Tier::Three}}, none});
    EXPECT(reg::pick("auto", ArchId::Qwen4Exp).name == "third");
    reg::add({"unlisted", yes, coder_only(), none});
    bool refused = false;
    try {
        reg::pick("auto", ArchId::Qwen4Exp);
    } catch (const std::logic_error& e) {
        refused = std::string(e.what()).contains("unlisted is missing from the auto order");
    }
    EXPECT(refused);
}

// A backend with auto_pick false is never taken by "auto", only by its name
void test_named_only_backend() {
    EXPECT(reg::pick("auto", ArchId::Qwen4Exp).name == "third");
    EXPECT(reg::pick("named", ArchId::Qwen4Exp).name == "named");
}

// Minimal Backend subclass implementing only core required methods: optional stubs provide safe defaults/throws.
class MinimalBackend final : public tona::backend::Backend {
public:
    tona::backend::Info info() const override { return {"minimal", 0, 0, 0, false, 0}; }
    const tona::backend::Stats& stats() const override { return st_; }
    const float* forward(const int32_t*, int) override { return nullptr; }
    const float* forward_multi(const int*, const int*, int, const int32_t*) override { return nullptr; }
    void commit(int) override {}
    void prefill(const int32_t*, int, std::vector<float>*) override {}
    void reset() override { resets++; }
    int64_t pos() const override { return 0; }
    int64_t max_ctx() const override { return 128; }
    const std::vector<int32_t>& tokens() const override { return toks_; }
    int resets = 0;

private:
    tona::backend::Stats st_;
    std::vector<int32_t> toks_;
};

template <class Fn>
bool throws_runtime(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

void test_backend_optional_throws(MinimalBackend& b) {
    tona::backend::HostSnap snap;
    EXPECT(throws_runtime([&] { b.load_state(); }));
    EXPECT(throws_runtime([&] { b.stash(snap); }));
    EXPECT(throws_runtime([&] { b.unstash(snap); }));
    EXPECT(throws_runtime([&] { b.draft(0, nullptr, 1); }));
    EXPECT(throws_runtime([&] { (void)b.mtp_fill(0); }));
    EXPECT(throws_runtime([&] { (void)b.mtp_step(0); }));
    EXPECT(throws_runtime([&] { b.mtp_step_multi(nullptr, nullptr, 0, nullptr); }));
    bool slot_threw = false;
    try {
        b.use_slot(1);
    } catch (const std::logic_error&) {
        slot_threw = true;
    }
    EXPECT(slot_threw);
}

void test_backend_optional_defaults() {
    MinimalBackend b;
    tona::backend::HostSnap snap;
    EXPECT(b.prefill_chunk() == 0);
    EXPECT(!b.has_state());
    EXPECT(b.snap_tokens().empty());
    EXPECT(b.snap_tokens_of(0).empty());
    EXPECT(b.stash_bytes() == 0);
    EXPECT(!b.snap_fits(snap));
    EXPECT(b.state_bytes() == 0);
    EXPECT(b.dring_bytes() == 0);
    EXPECT(b.kv_row_bytes() == 0);
    EXPECT(b.seqs() == 1);
    EXPECT(b.slot() == 0);
    EXPECT(!b.needs_warm_up());
    EXPECT(!b.has_mtp());
    EXPECT(b.draft_logits() == nullptr);
    EXPECT(b.draft_gate() == nullptr);
    EXPECT(b.mtp_logits() == nullptr);
    EXPECT(b.mtp_rows() == 0);
    EXPECT(b.mtp_token(0) == -1);
    b.save_state();
    b.mtp_keep_logits(true);
    b.use_slot(0);
    b.recover();
    EXPECT(b.resets == 1);
    test_backend_optional_throws(b);
}

// Backward-compatible alias resolution (e.g. "hip-gfx1200" -> "hip") and duplicate-alias rejection
void test_backend_aliases() {
    reg::add({"aliased", yes, coder_only(), none, false, {"aliased-legacy"}});
    EXPECT(reg::pick("aliased", ArchId::Qwen4Exp).name == "aliased");
    EXPECT(reg::pick("aliased-legacy", ArchId::Qwen4Exp).name == "aliased");
    bool dup_alias = false;
    try {
        reg::add({"other-entry", yes, coder_only(), none, false, {"aliased-legacy"}});
    } catch (const std::logic_error&) {
        dup_alias = true;
    }
    EXPECT(dup_alias);
}

class StubEmbedder final : public tona::qwen3_embed::Embedder {
public:
    explicit StubEmbedder(std::string tag) : tag_(std::move(tag)) {}
    std::vector<std::vector<float>> embed(const std::vector<std::vector<int32_t>>&) override { return {}; }
    std::string backend() const override { return tag_; }

private:
    std::string tag_;
};

class StubAudio final : public tona::models::audio::AudioModel {
public:
    explicit StubAudio(std::string tag) : tag_(std::move(tag)) {}
    std::string architecture() const override { return "stub"; }
    std::string backend() const override { return tag_; }
    tona::models::audio::AudioRole role() const override { return tona::models::audio::AudioRole::Asr; }
    tona::models::audio::AudioTranscript transcribe(const float*, size_t,
                                                    const tona::models::audio::AudioRunOptions&) override {
        return {};
    }
    std::vector<tona::models::audio::AudioSpeakerSpan> diarize(const float*, size_t,
                                                               const tona::models::audio::AudioRunOptions&) override {
        return {};
    }

private:
    std::string tag_;
};

// Unified modality registries (Embed, Vision, Audio) on core/registry.h
void test_modality_registries() {
    EXPECT(!reg::has_embed("cuda") && !reg::has_embed("cpu"));
    EXPECT(throws_runtime([] { (void)reg::pick_embed("auto"); }));
    reg::add_embed({"cpu", yes,
                    [](const tona::qwen3_embed::Model&, int) { return std::make_unique<StubEmbedder>("cpu"); }, false});
    reg::add_embed({"cuda", no,
                    [](const tona::qwen3_embed::Model&, int) { return std::make_unique<StubEmbedder>("cuda"); }, true});
    EXPECT(reg::has_embed("cpu") && reg::has_embed("cuda"));
    EXPECT(reg::pick_embed("auto").name == "cpu");
    EXPECT(throws_runtime([] { (void)reg::pick_embed("cuda"); }));
    EXPECT(throws_runtime([] { (void)reg::pick_embed("bogus"); }));

    reg::add_embed({"cuda", yes,
                    [](const tona::qwen3_embed::Model&, int) { return std::make_unique<StubEmbedder>("cuda"); }, true});
    EXPECT(reg::pick_embed("auto").name == "cuda");
    EXPECT(reg::pick_embed("cpu").name == "cpu");
    reg::remove_embed("cuda");
    reg::remove_embed("cpu");
    EXPECT(!reg::has_embed("auto"));

    EXPECT(!reg::has_vision("hip"));
    reg::add_vision({"hip",
                     yes,
                     [](const tona::vision::Mmproj&, bool) { return std::shared_ptr<tona::vision::ImageEncoder>{}; },
                     true,
                     {"hip-gfx1200"}});
    EXPECT(reg::has_vision("hip") && reg::has_vision("hip-gfx1200") && reg::has_vision("auto"));
    reg::remove_vision("hip-gfx1200");
    EXPECT(!reg::has_vision("hip"));

    EXPECT(!reg::has_audio("cpu"));
    reg::add_audio({"cpu", yes, [](const std::string&, int) { return std::make_unique<StubAudio>("cpu"); }, false});
    reg::add_audio({"gpu", yes, [](const std::string&, int) { return std::make_unique<StubAudio>("gpu"); }, true});
    EXPECT(reg::pick_audio("auto").name == "gpu");
    auto a = reg::create_audio("cpu", "unused.gguf", 0);
    EXPECT(a && a->backend() == "cpu");
    reg::remove_audio("gpu");
    EXPECT(reg::pick_audio("auto").name == "cpu");
    reg::remove_audio("cpu");
    EXPECT(!reg::has_audio("auto"));
}

}  // namespace

int main() {
    return tona::test::run("backend registry", [] {
        const tona::test::TempDir dir("backend-registry");
        test_auto_follows_the_order();
        test_names_pick_one_or_list_the_candidates();
        test_a_name_registers_once();
        test_architecture_refusal();
        test_weight_type_refusal(dir);
        test_quant_set_from_a_table();
        test_support_matrix();
        test_named_only_backend();
        test_backend_optional_defaults();
        test_backend_aliases();
        test_modality_registries();
        test_tier_before_order();  // last: it leaves a backend behind that is missing from the auto order
    });
}
