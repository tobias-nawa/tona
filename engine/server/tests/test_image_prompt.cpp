// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The server side of an image request on the tiny tower: prompt ids with virtual rows (encode_prompt) and the row
// cache that encodes each image once (ImageRowCache).
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>

#include "gguf/tokenizer.h"
#include "media/image/tests/vision_fixture.h"
#include "models/chat/chat_tokens.h"
#include "models/model_registry.h"
#include "server/image_rows.h"
#include "server/prompt_images.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona;
using namespace tona::vision;

namespace {

std::shared_ptr<const Image> picture(int seed, uint8_t id) {
    auto im = std::make_shared<Image>();
    im->w = 8, im->h = 8;
    for (int i = 0; i < 8 * 8 * 3; i++) im->rgb.push_back(uint8_t(i * 7 + seed * 31));
    im->hash[0] = id;
    return im;
}

// Returns rows of the wrong size
class ShortEncoder final : public ImageEncoder {
public:
    std::vector<float> encode(const Image&, const Plan&) override { return std::vector<float>(3, 0.0f); }
};

server::VisionSetup setup_for(const TowerDims& d) {
    server::VisionSetup v;
    v.dims = &d;
    v.budget.max_tokens = 4, v.budget.min_tokens = 1;
    v.hard_max_tokens = 16;
    v.start_id = 1, v.end_id = 2;
    return v;
}

void test_prompt(const Tokenizer& tok, const TowerDims& d) {
    server::Request q;
    q.images.push_back({picture(0, 1), 0});
    const std::vector<server::ChatPiece> pieces = {{"", true, -1}, {"", false, 0}, {"", true, -1}};
    const server::VisionSetup v = setup_for(d);
    const server::PromptIds out = server::encode_prompt(tok, pieces, q, &v);
    EXPECT(out.spans.size() == 1 && out.spans[0].rows == 4);
    EXPECT(out.ids.size() == 6 && out.ids.front() == 1 && out.ids.back() == 2);
    EXPECT(is_virtual_id(out.ids[1]) && out.spans[0].begin == 1 && out.spans[0].image == 0);

    q.images[0].max_tokens = 1000;  // the request may raise the budget up to the hard cap only
    EXPECT(server::encode_prompt(tok, pieces, q, &v).spans[0].rows == 4);
    q.images[0].max_tokens = 1;
    EXPECT(server::encode_prompt(tok, pieces, q, &v).spans[0].rows == 1);

    const auto expect_no_images = [](auto&& fn) {
        try {
            fn();
            EXPECT(false);
        } catch (const std::invalid_argument& e) {
            EXPECT(std::string(e.what()) == "This model cannot read images.");
        }
    };
    expect_no_images([&] { server::encode_prompt(tok, pieces, q, nullptr); });
    server::VisionSetup none;
    expect_no_images([&] { server::encode_prompt(tok, pieces, q, &none); });
    EXPECT(server::encode_prompt(tok, {{"", true, -1}}, q, nullptr).ids.empty());  // text only needs no tower

    // Hard bounds: never emit more than q.images.size() spans and enforce the explicit token budget.
    q.images[0].max_tokens = 0;
    const std::vector<server::ChatPiece> dup_pieces = {{"", true, 0}, {"", true, 0}};
    EXPECT(tona::test::throws([&] { server::encode_prompt(tok, dup_pieces, q, &v); }));
    EXPECT(tona::test::throws([&] { server::encode_prompt(tok, pieces, q, &v, 5); }));
    EXPECT(server::encode_prompt(tok, pieces, q, &v, 6).ids.size() == 6);
    const std::string three_toks = "<|im_end|><|im_end|><|im_end|>";
    EXPECT(tok.encode(three_toks, Tokenizer::Special::all).size() == 3);
    EXPECT(tona::test::throws([&] { server::encode_prompt(tok, {{three_toks, false, -1}}, q, &v, 2); }));
    EXPECT(server::encode_prompt(tok, {{three_toks, false, -1}}, q, &v, 3).ids.size() == 3);

    // End-to-end: repeated literal "\x1f0\x1f" alongside 1 real image cannot amplify spans or image tokens.
    const std::string png =
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAHUlEQVR42mP4z8DA8J+BgeE/E7eI3IlTp/7/"
        "ZwAAP5UHl1D+oB4AAAAASUVORK5CYII=";
    std::string flood;
    for (int i = 0; i < 500; i++) flood += server::image_mark(0);
    const server::Request req = server::from_openai(
        server::json{
            {"messages",
             {{{"role", "user"},
               {"content", server::json::array({{{"type", "text"}, {"text", flood}},
                                                {{"type", "image_url"},
                                                 {"image_url", {{"url", "data:image/png;base64," + png}}}}})}}}}},
        false);
    const auto rp = server::request_pieces(server::chat_format(ChatFamily::Qwen3Coder), req);
    const server::PromptIds encoded = server::encode_prompt(tok, rp, req, &v);
    EXPECT(encoded.spans.size() == 1);

    // Adjacent non-image pieces with equal content flag coalesce cleanly in both encode_chat and encode_prompt.
    const std::vector<server::ChatPiece> split_adj = {{"ab", true, -1, true}, {"cd", true, -1, false}};
    const std::vector<server::ChatPiece> joined_adj = {{"abcd", true, -1, true}};
    EXPECT(server::encode_chat(tok, split_adj) == server::encode_chat(tok, joined_adj));
    EXPECT(server::encode_prompt(tok, split_adj, req, &v).ids == server::encode_prompt(tok, joined_adj, req, &v).ids);
}

void test_rows(const Mmproj& m) {
    const TowerDims& d = m.dims();
    const server::VisionSetup v = setup_for(d);
    auto enc = std::make_shared<CpuEncoder>(m);
    server::ImageRowCache cache(enc, d.proj_dim, 1);
    std::vector<server::ImagePart> imgs = {{picture(0, 1), 0}, {picture(1, 2), 0}};
    auto span_of = [&](int i) {
        ImageSpan sp;
        sp.image = i, sp.hash = imgs[size_t(i)].img->hash;
        sp.plan = plan_image(8, 8, d, v.budget);
        sp.rows = sp.plan.tokens();
        return sp;
    };
    std::vector<int32_t> ids;
    std::vector<ImageSpan> spans;
    append_image(ids, spans, span_of(0), {1, 2});
    const backend::ImageRows* r = cache.begin(spans, imgs, ids.size());
    EXPECT(r && r->width == d.proj_dim && r->rope.size() == ids.size() && cache.encoded() == 1);
    const float* row = r->lookup(ids[1]);
    EXPECT(row && backend::image_row(r, ids[2]) == row + d.proj_dim);
    EXPECT(r->lookup(kVirtualBase + 12345) == nullptr);
    cache.end();
    EXPECT(!r->lookup);

    cache.begin(spans, imgs, ids.size());  // same pixels: no second encode
    EXPECT(cache.encoded() == 1);
    cache.end();

    std::vector<int32_t> ids2;
    std::vector<ImageSpan> spans2;
    append_image(ids2, spans2, span_of(1), {1, 2});
    cache.begin(spans2, imgs, ids2.size());  // keep = 1: the first image is evicted
    cache.end();
    cache.begin(spans, imgs, ids.size());
    EXPECT(cache.encoded() == 3);
    cache.end();

    server::ImageRowCache bad(std::make_shared<ShortEncoder>(), d.proj_dim);
    EXPECT(tona::test::throws([&] { bad.begin(spans, imgs, ids.size()); }));

    // Memory lent for an encode: asked for once per image that is encoded (not for a cached one), handed to the
    // encoder for that call only and given back when the call is over
    struct Watching final : ImageEncoder {
        explicit Watching(const Mmproj& t) : inner(t) {}
        std::vector<float> encode(const Image& im, const Plan& p) override { return inner.encode(im, p); }
        void set_scratch(void* base, size_t bytes) override { seen.push_back(base ? int(bytes) : 0); }
        CpuEncoder inner;
        std::vector<int> seen;
    };
    auto watching = std::make_shared<Watching>(m);
    server::ImageRowCache lent(watching, d.proj_dim, 4);
    int loans = 0, open = 0;
    char arena[8];
    lent.set_lender(sizeof(arena), [&](size_t) { return ++loans, ++open, static_cast<void*>(arena); }, [&] { --open; });
    lent.begin(spans, imgs, ids.size());
    EXPECT(loans == 1 && open == 0 && watching->seen == std::vector<int>({int(sizeof(arena)), 0}));
    lent.end();
    lent.begin(spans, imgs, ids.size());  // cached rows: no loan
    EXPECT(loans == 1 && open == 0);
    lent.end();
    server::ImageRowCache throwing(std::make_shared<ShortEncoder>(), d.proj_dim);
    throwing.set_lender(sizeof(arena), [&](size_t) { return ++open, static_cast<void*>(arena); }, [&] { --open; });
    EXPECT(tona::test::throws([&] { throwing.begin(spans, imgs, ids.size()); }) && open == 0);  // given back on error
}

Digest digest_u32(uint32_t v) {
    Digest h{};
    h[0] = uint8_t(v & 0xffu);
    h[1] = uint8_t((v >> 8) & 0xffu);
    h[2] = uint8_t((v >> 16) & 0xffu);
    h[3] = uint8_t((v >> 24) & 0xffu);
    return h;
}

void test_duplicate_and_colliding_spans(const Mmproj& m) {
    const TowerDims& d = m.dims();
    const server::VisionSetup v = setup_for(d);
    auto enc = std::make_shared<CpuEncoder>(m);
    server::ImageRowCache cache(enc, d.proj_dim, 4);
    const Plan plan = plan_image(8, 8, d, v.budget);
    EXPECT(plan.px_w == 8 && plan.px_h == 8 && plan.tokens() == 4);

    // Repeating the same image twice in one prompt reuses its rows cleanly without flagging a collision.
    std::vector<server::ImagePart> dup_imgs = {{picture(0, 7), 0}};
    ImageSpan sp0;
    sp0.image = 0, sp0.hash = dup_imgs[0].img->hash, sp0.plan = plan, sp0.rows = plan.tokens();
    std::vector<int32_t> dup_ids;
    std::vector<ImageSpan> dup_spans;
    append_image(dup_ids, dup_spans, sp0, {1, 2});
    append_image(dup_ids, dup_spans, sp0, {1, 2});
    const backend::ImageRows* r = cache.begin(dup_spans, dup_imgs, dup_ids.size());
    EXPECT(r && cache.encoded() == 1);
    const float* row0 = r->lookup(dup_ids[1]);
    EXPECT(row0 && r->lookup(dup_ids[7]) == row0 && backend::image_row(r, dup_ids[2]) == row0 + d.proj_dim);
    cache.end();

    // Two distinct digests whose 30-bit virtual bases for 8x8 differ by 3 (row 3 of h1 == row 0 of h2).
    auto im_a = std::make_shared<Image>(*picture(0, 0));
    auto im_b = std::make_shared<Image>(*picture(1, 0));
    im_a->hash = digest_u32(19114);
    im_b->hash = digest_u32(35179);
    EXPECT(virtual_id(im_a->hash, plan, 3) == virtual_id(im_b->hash, plan, 0));
    std::vector<server::ImagePart> col_imgs = {{im_a, 0}, {im_b, 0}};
    ImageSpan sp_a, sp_b;
    sp_a.image = 0, sp_a.hash = im_a->hash, sp_a.plan = plan, sp_a.rows = plan.tokens();
    sp_b.image = 1, sp_b.hash = im_b->hash, sp_b.plan = plan, sp_b.rows = plan.tokens();
    std::vector<int32_t> col_ids;
    std::vector<ImageSpan> col_spans;
    append_image(col_ids, col_spans, sp_a, {1, 2});
    append_image(col_ids, col_spans, sp_b, {1, 2});
    EXPECT(tona::test::throws([&] { cache.begin(col_spans, col_imgs, col_ids.size()); }));
}

void test_multi_projector_prompt_and_discovery(const Tokenizer& tok, const std::filesystem::path& dir) {
    // Inkling2v setup: start_id == -1 and end_id == -1 must be accepted without error
    tona::test::write_tiny_inkling2v(dir / "ik.gguf");
    const Mmproj mik((dir / "ik.gguf").string());
    server::VisionSetup vik;
    vik.dims = &mik.dims(), vik.budget = {16, 1}, vik.hard_max_tokens = 16;
    vik.start_id = -1, vik.end_id = -1;
    auto img57 = std::make_shared<Image>();
    img57->w = 5, img57->h = 7, img57->rgb.assign(size_t{5} * 7 * 3, 128), img57->hash[0] = 9;
    server::Request q;
    q.images.push_back({img57, 0});
    const std::vector<server::ChatPiece> pieces = {{"", false, 0}};
    const server::PromptIds out_ik = server::encode_prompt(tok, pieces, q, &vik);
    EXPECT(out_ik.spans.size() == 1 && out_ik.spans[0].rows == 4 && out_ik.ids.size() == 4);
    EXPECT(out_ik.spans[0].plan.eff_resize_w() == 5 && out_ik.spans[0].plan.eff_resize_h() == 7);
    // ImageRowCache must pass eff_resize_w/h (5x7), not px_w/h (8x8), to Inkling2v encoder
    server::ImageRowCache cache_ik(std::make_shared<CpuEncoder>(mik), mik.dims().proj_dim, 2);
    const backend::ImageRows* rows_ik = cache_ik.begin(out_ik.spans, q.images, out_ik.ids.size());
    EXPECT(rows_ik && rows_ik->lookup(out_ik.ids[0]) != nullptr);
    cache_ik.end();

    // Pixtral setup: start_id == -1, end_id >= 0, and extra_rows counted in token budget
    tona::test::write_tiny_pixtral(dir / "px.gguf");
    const Mmproj mpx((dir / "px.gguf").string());
    server::VisionSetup vpx;
    vpx.dims = &mpx.dims(), vpx.budget = {16, 1}, vpx.hard_max_tokens = 16;
    vpx.start_id = -1, vpx.end_id = 77;
    const server::PromptIds out_px = server::encode_prompt(tok, pieces, q, &vpx);
    EXPECT(out_px.spans.size() == 1 && out_px.spans[0].rows == 5 && out_px.ids.size() == 6 && out_px.ids.back() == 77);
    EXPECT(tona::test::throws([&] { server::encode_prompt(tok, pieces, q, &vpx, 5); }));
    EXPECT(server::encode_prompt(tok, pieces, q, &vpx, 6).ids.size() == 6);

    // Error string preserves "cannot read images" for client NoVision() detection
    std::string msg;
    try {
        (void)server::encode_prompt(tok, pieces, q, nullptr);
    } catch (const std::invalid_argument& e) {
        msg = e.what();
    }
    EXPECT(msg == "This model cannot read images.");

    // Delimiter resolution: Inkling2v needs no extra tokenizer tokens; missing tokens throw for others
    const vision::Delimiters ik_d = server::resolve_vision_delimiters(tok, ProjectorKind::Inkling2v);
    EXPECT(ik_d.start == -1 && ik_d.end == -1);
    EXPECT(tona::test::throws([&] { (void)server::resolve_vision_delimiters(tok, ProjectorKind::Pixtral); }));

    // Auto-discovery finds both mmproj*.gguf and *-mmproj.gguf
    const auto d1 = dir / "disc_prefix", d2 = dir / "disc_suffix", d3 = dir / "disc_empty";
    std::filesystem::create_directories(d1);
    std::filesystem::create_directories(d2);
    std::filesystem::create_directories(d3);
    std::ofstream(d1 / "model.gguf") << "";
    std::ofstream(d1 / "mmproj-f16.gguf") << "";
    EXPECT(server::find_mmproj_path((d1 / "model.gguf").string()) == (d1 / "mmproj-f16.gguf").string());
    std::ofstream(d2 / "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf") << "";
    std::ofstream(d2 / "Ministral-3-14B-Instruct-2512-BF16-mmproj.gguf") << "";
    EXPECT(server::find_mmproj_path((d2 / "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf").string()) ==
           (d2 / "Ministral-3-14B-Instruct-2512-BF16-mmproj.gguf").string());
    std::ofstream(d3 / "model.gguf") << "";
    EXPECT(server::find_mmproj_path((d3 / "model.gguf").string()).empty());
}

}  // namespace

int main() {
    return tona::test::run("image_prompt", [] {
        tona::test::TempDir tmp("image-prompt");
        tona::test::write_tiny_mmproj(tmp.path() / "t.gguf");
        const Mmproj m((tmp.path() / "t.gguf").string());
        const std::string path = tona::test::lc::write_tiny_bolt(tmp, "tiny.gguf");
        const auto model = tona::load_model(path);
        const Tokenizer tok(model->gguf());
        test_prompt(tok, m.dims());
        test_rows(m);
        test_duplicate_and_colliding_spans(m);
        test_multi_projector_prompt_and_discovery(tok, tmp.path());
    });
}
