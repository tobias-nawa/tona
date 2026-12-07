// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The server side of an image request on the tiny tower: prompt ids with virtual rows (encode_prompt) and the row
// cache that encodes each image once (ImageRowCache).
#include <memory>
#include <stdexcept>

#include "gguf/tokenizer.h"
#include "media/image/tests/vision_fixture.h"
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

    EXPECT(tona::test::throws([&] { server::encode_prompt(tok, pieces, q, nullptr); }));
    server::VisionSetup none;
    EXPECT(tona::test::throws([&] { server::encode_prompt(tok, pieces, q, &none); }));
    EXPECT(server::encode_prompt(tok, {{"", true, -1}}, q, nullptr).ids.empty());  // text only needs no tower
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
    });
}
