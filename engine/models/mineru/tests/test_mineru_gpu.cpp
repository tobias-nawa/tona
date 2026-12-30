// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The shared part of the reader's GPU path on the synthetic pair, without a GPU: the plan (limits, bytes, placement),
// the inputs a backend gets (first-frame patches, merged patch kernel, rotary tables), the batched generation loop
// against the one-by-one loop, the fallback to one sequence when the shared cache is full, and the fallback to the CPU
// when the GPU path fails.
#include <cmath>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "models/mineru/fast_ops.h"
#include "models/mineru/generate.h"
#include "models/mineru/gpu_pieces.h"
#include "models/mineru/gpu_reader.h"
#include "models/mineru/oracle_engine.h"
#include "models/mineru/tests/mini_mineru_fixture.h"
#include "models/mineru/tests/test_images.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
namespace fx = tona::mineru::test;
using namespace tona;
using namespace tona::mineru;

namespace {

struct Pair {
    fs::path dir;
    std::string text, vision;
    Pair() {
        dir = fs::temp_directory_path() / "tona_mineru_gpu_test";
        fs::create_directories(dir);
        text = (dir / "t.gguf").string();
        vision = (dir / "v.gguf").string();
        fx::write_text(text, {});
        fx::write_vision(vision, {});
    }
    ~Pair() { fs::remove_all(dir); }
};

void test_plan(const Pair& pair) {
    const Gguf gt(pair.text), gv(pair.vision);
    const TextHparams th = read_text_hparams(gt);
    const VisionHparams vh = read_vision_hparams(gv);
    const TextWeights tw = bind_text(gt, th);
    const VisionWeights vw = bind_vision(gv, vh);
    const ReaderLimits lim = reader_limits(th, vh);
    EXPECT(lim.max_patches == kMaxPixels / (vh.patch * vh.patch));
    EXPECT(th.n_ctx <= kTextMaxVisible);  // a page never sees more positions than the attention kernel holds
    EXPECT(lim.max_rows == th.n_ctx / 4 && lim.kv_tokens == 2 * th.n_ctx);
    const ReaderBytes b = reader_bytes(th, tw, vh, vw, lim);
    EXPECT(b.tower_weights > 0 && b.tower_layer > 0 && b.tower_layer * vh.n_layer <= b.tower_weights);
    EXPECT(b.text_weights > 0 &&
           b.text_kv == static_cast<int64_t>(lim.kv_tokens) * th.n_layer * 2 * th.n_head_kv * th.head_dim * 2);
    EXPECT(b.tower_work > static_cast<int64_t>(lim.max_patches) * vh.n_embd * 4);
    // streaming holds two layers: it saves memory only from three layers on (the synthetic tower has two)
    EXPECT(b.tower_fixed > 0 && (vh.n_layer > 2 ? b.resident() > b.streamed() : b.resident() == b.streamed()));
    EXPECT(choose_placement(b, b.resident()) == GpuPlacement::Resident);
    if (b.resident() > b.streamed()) {
        EXPECT(choose_placement(b, b.resident() - 1) == GpuPlacement::Streamed);
        EXPECT(choose_placement(b, b.streamed()) == GpuPlacement::Streamed);
    }
    EXPECT(choose_placement(b, b.streamed() - 1) == GpuPlacement::None);
    EXPECT(choose_placement(b, 0) == GpuPlacement::None);
}

// The list of device allocations (gpu_pieces.h) against the plan's formula: unique names, and the same bytes up to the
// start of each piece on 256 bytes (the text work area also has 4096 bytes of slack per sequence in the formula)
void test_piece_lists(const Pair& pair) {
    const Gguf gt(pair.text), gv(pair.vision);
    const TextHparams th = read_text_hparams(gt);
    const VisionHparams vh = read_vision_hparams(gv);
    const TextWeights tw = bind_text(gt, th);
    const VisionWeights vw = bind_vision(gv, vh);
    for (const GpuPlacement placement : {GpuPlacement::Resident, GpuPlacement::Streamed}) {
        for (int seqs = 1; seqs <= 16; seqs *= 2) {
            ReaderLimits lim = reader_limits(th, vh);
            lim.max_seqs = seqs;
            const ReaderBytes need = reader_bytes(th, tw, vh, vw, lim);
            const ReaderBuild build{&th, &tw, &vh, &vw, lim, placement, {}};
            const auto tower = tower_pieces(build), text = text_pieces(build);
            std::set<std::string> names;
            for (const auto* list : {&tower, &text}) {
                names.clear();
                for (const ReaderPiece& p : *list) EXPECT(p.bytes > 0 && names.insert(p.name).second);
            }
            const int64_t weights = placement == GpuPlacement::Resident ? need.tower_weights : 2 * need.tower_layer;
            const int64_t tower_plan = weights + need.tower_fixed + need.tower_params + need.tower_work;
            const int64_t pad = 256 * static_cast<int64_t>(tower.size());
            EXPECT(pieces_bytes(tower) >= tower_plan && pieces_bytes(tower) <= tower_plan + pad);
            const int64_t text_plan = need.text_weights + need.text_kv + need.text_work;
            const int64_t text_pad = 256 * static_cast<int64_t>(text.size()) + int64_t{4096} * seqs;
            EXPECT(pieces_bytes(text) + text_pad >= text_plan && pieces_bytes(text) <= text_plan + text_pad);
        }
    }
}

// What the oracle computes for the patch embedding (its linear over the frame of every temporal kernel, summed)
// against the first frame times the merged kernel, on the rows of the image: the 4D kernel is read as rows of
// 14 * 14 * 3 weights, not as rows of its first dimension
void check_merged_kernel(const PreparedImage& img, const std::vector<float>& first, const std::vector<float>& merged,
                         const VisionHparams& vh, const VisionWeights& vw) {
    const int64_t n = static_cast<int64_t>(img.grid_h) * img.grid_w;
    const int64_t plane = static_cast<int64_t>(vh.patch) * vh.patch;
    const int64_t cols = 3 * plane, e = vh.n_embd;
    std::vector<float> want(static_cast<size_t>(n * e), 0.0f), part(want.size()), frame(static_cast<size_t>(n * cols));
    for (int t = 0; t < vh.temporal; ++t) {
        for (int64_t p = 0; p < n; ++p) {
            for (int c = 0; c < 3; ++c) {
                std::copy_n(img.pixels.data() + p * 3 * vh.temporal * plane + (c * vh.temporal + t) * plane, plane,
                            frame.data() + p * cols + c * plane);
            }
        }
        ref::linear(frame.data(), n, *vw.patch_embd[static_cast<size_t>(t)], nullptr, part.data(), 1);
        for (size_t i = 0; i < want.size(); ++i) want[i] += part[i];
    }
    double num = 0, den = 0;
    for (int64_t p = 0; p < n; ++p) {
        for (int64_t o = 0; o < e; ++o) {
            double acc = 0;
            for (int64_t c = 0; c < cols; ++c) acc += double(first[p * cols + c]) * merged[o * cols + c];
            const double d = acc - want[p * e + o];
            num += d * d;
            den += double(want[p * e + o]) * want[p * e + o];
        }
    }
    EXPECT(std::sqrt(num / den) < 1e-5);
}

void test_inputs(const Pair& pair) {
    const Gguf gv(pair.vision);
    const VisionHparams vh = read_vision_hparams(gv);
    const VisionWeights vw = bind_vision(gv, vh);
    const auto px = fx::page_like(280, 196);
    const PreparedImage img = prepare_image({px.data(), 280, 196}, vh);
    const std::vector<float> first = first_frame_patches(img, vh);
    const int64_t n = static_cast<int64_t>(img.grid_h) * img.grid_w;
    const int64_t plane = static_cast<int64_t>(vh.patch) * vh.patch;
    EXPECT(static_cast<int64_t>(first.size()) == n * 3 * plane);
    // The second frame is a copy of the first, so the merged kernel on the first frame equals the two kernels
    bool frames_equal = true;
    for (int64_t p = 0; p < n; ++p) {
        for (int c = 0; c < 3; ++c) {
            const float* a =
                img.pixels.data() + p * 3 * vh.temporal * plane + static_cast<int64_t>(c) * vh.temporal * plane;
            for (int64_t i = 0; i < plane; ++i) {
                frames_equal = frames_equal && a[i] == a[plane + i] && a[i] == first[(p * 3 + c) * plane + i];
            }
        }
    }
    EXPECT(frames_equal);
    const std::vector<float> merged = merged_patch_weights(vw, vh);
    EXPECT(static_cast<int64_t>(merged.size()) == static_cast<int64_t>(vh.n_embd) * 3 * plane);
    check_merged_kernel(img, first, merged, vh, vw);
    const RotaryTables rot = vision_rotary_tables(img.grid_h, img.grid_w, vh);
    EXPECT(rot.cos.size() == static_cast<size_t>(n) * vh.head_dim / 2 && rot.cos.size() == rot.sin.size());
    EXPECT(rot.cos[0] == 1.0f && rot.sin[0] == 0.0f);
    bool unit = true;
    for (size_t i = 0; i < rot.cos.size(); ++i)
        unit = unit && std::fabs(rot.cos[i] * rot.cos[i] + rot.sin[i] * rot.sin[i] - 1.0f) < 1e-5f;
    EXPECT(unit);
}

// Batched text of the oracle: one oracle engine per sequence, so the batched loop must give what the single one gives
class FakeBatch final : public Engine {
public:
    FakeBatch(const TextHparams& t, const TextWeights& tw, const VisionHparams& v, const VisionWeights& vw, int seqs,
              bool full_when_batched)
        : n_vocab_(static_cast<size_t>(t.n_vocab)), full_(full_when_batched) {
        for (int i = 0; i < seqs; ++i) engines_.push_back(make_oracle_engine(t, tw, v, vw, 2));
    }
    std::vector<float> encode_image(const PreparedImage& img, const std::atomic<bool>* c) override {
        return engines_[0]->encode_image(img, c);
    }
    void reset() override { reset_seqs(1); }
    void embed(int32_t t, float* out) const override { engines_[0]->embed(t, out); }
    const std::vector<float>& forward(const float* e, int n, const Pos3* p) override {
        return engines_[0]->forward(e, n, p);
    }
    int context_length() const override { return engines_[0]->context_length(); }
    size_t n_vocab() const override { return n_vocab_; }
    int max_seqs() const override { return static_cast<int>(engines_.size()); }
    void reset_seqs(int) override {
        for (auto& e : engines_) (*e).reset();
    }
    std::vector<const float*> forward_seqs(const std::vector<SeqChunk>& chunks) override {
        if (full_ && chunks.size() > 1) {
            ++refusals;
            throw KvFull();
        }
        std::vector<const float*> out;
        out.reserve(chunks.size());
        for (const SeqChunk& c : chunks)
            out.push_back(engines_[static_cast<size_t>(c.seq)]->forward(c.emb, c.n, c.pos).data());
        return out;
    }
    int refusals = 0;

private:
    std::vector<std::unique_ptr<Engine>> engines_;
    size_t n_vocab_;
    bool full_;
};

struct Loaded {
    Gguf gt, gv;
    TextHparams th;
    VisionHparams vh;
    TextWeights tw;
    VisionWeights vw;
    Tokenizer tok;
    SpecialTokens sp;
    explicit Loaded(const Pair& p)
        : gt(p.text),
          gv(p.vision),
          th(read_text_hparams(gt)),
          vh(read_vision_hparams(gv)),
          tw(bind_text(gt, th)),
          vw(bind_vision(gv, vh)),
          tok(gt),
          sp(find_special_tokens(tok)) {}
};

std::vector<GenerateRequest> requests(const std::vector<std::vector<uint8_t>>& images) {
    std::vector<GenerateRequest> reqs;
    const int widths[] = {280, 196, 140, 224, 84}, heights[] = {196, 140, 112, 84, 84};
    for (size_t i = 0; i < images.size(); ++i) {
        GenerateRequest r;
        r.image = {images[i].data(), widths[i], heights[i]};
        r.prompt = i % 2 ? "\nTable Recognition:" : "\nText Recognition:";
        r.max_tokens = 4 + static_cast<int>(i) * 2;
        reqs.push_back(r);
    }
    return reqs;
}

void test_batched_loop(const Pair& pair) {
    const Loaded m(pair);
    const std::vector<std::vector<uint8_t>> images = {fx::page_like(280, 196), fx::page_like(196, 140),
                                                      fx::page_like(140, 112), fx::page_like(224, 84),
                                                      fx::page_like(84, 84)};
    const std::vector<GenerateRequest> reqs = requests(images);
    const auto single_engine = make_oracle_engine(m.th, m.tw, m.vh, m.vw, 2);
    const GenerateContext single{*single_engine, m.tok, m.sp, m.vh, m.th.n_embd};
    std::vector<GenerateResult> want;
    want.reserve(reqs.size());
    for (const GenerateRequest& r : reqs) want.push_back(run_generate(single, r));

    for (const bool full : {false, true}) {
        FakeBatch fake(m.th, m.tw, m.vh, m.vw, 3, full);
        const GenerateContext ctx{fake, m.tok, m.sp, m.vh, m.th.n_embd};
        const std::vector<GenerateResult> got = run_generate_many(ctx, reqs);
        EXPECT(got.size() == want.size());
        bool same = got.size() == want.size();
        for (size_t i = 0; same && i < got.size(); ++i) {
            same = got[i].text == want[i].text && got[i].new_tokens == want[i].new_tokens &&
                   got[i].finish == want[i].finish && got[i].prompt_tokens == want[i].prompt_tokens;
        }
        EXPECT(same);
        EXPECT(full ? fake.refusals == 2 : fake.refusals == 0);  // two groups (3 + 2 requests) fell back
    }

    std::atomic<bool> stop{true};
    std::vector<GenerateRequest> cancelled_reqs = reqs;
    for (GenerateRequest& r : cancelled_reqs) r.cancel = &stop;
    FakeBatch fake(m.th, m.tw, m.vh, m.vw, 3, false);
    const GenerateContext ctx{fake, m.tok, m.sp, m.vh, m.th.n_embd};
    for (const GenerateResult& r : run_generate_many(ctx, cancelled_reqs)) EXPECT(r.finish == FinishReason::Cancelled);
}

// A text part that fails at once, and a builder that throws
class FailingText final : public GpuText {
public:
    int max_seqs() const override { return 4; }
    size_t n_vocab() const override { return 262; }
    void reset(int) override {}
    std::vector<const float*> forward(const std::vector<SeqChunk>&) override { throw GpuFailed("device lost"); }
};

void test_gpu_failure_falls_back(const Pair& pair) {
    LoadOptions plain;
    plain.n_threads = 2;
    const auto cpu = Model::load(pair.text, pair.vision, plain);
    const auto px = fx::page_like(280, 196);
    GenerateRequest req;
    req.image = {px.data(), 280, 196};
    req.prompt = "\nText Recognition:";
    req.max_tokens = 5;
    const GenerateResult want = cpu->generate(req);

    auto offer = std::make_shared<GpuOffer>();
    offer->available = int64_t{1} << 40;
    offer->build = [](const ReaderBuild&) {
        GpuParts p;
        p.text = std::make_unique<FailingText>();
        return p;
    };
    LoadOptions with_gpu = plain;
    with_gpu.gpu = offer;
    const auto model = Model::load(pair.text, pair.vision, with_gpu);
    EXPECT(model->batch_size() == 4);
    const GenerateResult first = model->generate(req);
    EXPECT(first.text == want.text && first.new_tokens == want.new_tokens);
    EXPECT(model->batch_size() == 1);  // the GPU parts are gone
    const std::vector<GenerateResult> many = model->generate_many({req, req});
    EXPECT(many.size() == 2 && many[0].text == want.text && many[1].text == want.text);

    offer->build = [](const ReaderBuild&) -> GpuParts { throw GpuFailed("no memory"); };
    const auto no_gpu = Model::load(pair.text, pair.vision, with_gpu);
    EXPECT(no_gpu->batch_size() == 1 && no_gpu->generate(req).text == want.text);
    offer->available = 0;  // no room: the builder is not even called
    bool called = false;
    offer->build = [&](const ReaderBuild&) {
        called = true;
        return GpuParts{};
    };
    const auto none = Model::load(pair.text, pair.vision, with_gpu);
    EXPECT(!called && none->batch_size() == 1);
}

}  // namespace

int main() {
    return tona::test::run("test_mineru_gpu", [&] {
        const Pair pair;
        test_plan(pair);
        test_piece_lists(pair);
        test_inputs(pair);
        test_batched_loop(pair);
        test_gpu_failure_falls_back(pair);
    });
}
