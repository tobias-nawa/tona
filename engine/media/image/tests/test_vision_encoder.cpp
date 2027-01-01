// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU reference encoder on the tiny hand-written tower: shapes, the parts that can be computed by hand, determinism.
#include <cmath>

#include "core/registry.h"
#include "gguf/gguf.h"
#include "media/image/encoder_ref.h"
#include "media/image/image_encoder.h"
#include "media/image/tests/vision_fixture.h"
#include "testing/test_support.h"

using namespace tona::vision;

namespace {

Image gradient(int w, int h) {
    Image im;
    im.w = w, im.h = h;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++) im.rgb.push_back(uint8_t((x * 17 + y * 29 + c * 61) % 256));
    return im;
}

Plan plan_8x8() {
    Plan p;
    p.px_w = 8, p.px_h = 8, p.grid_w = 4, p.grid_h = 4;
    return p;
}

void test_positions(const Mmproj& m) {
    const Plan p = plan_8x8();  // 3 x 3 table resized to 4 x 4, corners aligned
    const auto rows = position_rows(m, p);
    const auto table = tensor_f32(*m.pos);
    const int E = m.dims().n_embd;
    EXPECT(rows.size() == size_t(16 * E));
    const auto order = patch_positions(p);
    for (size_t i = 0; i < order.size(); i++) {
        const bool corner = (order[i].y == 0 || order[i].y == 3) && (order[i].x == 0 || order[i].x == 3);
        if (!corner) continue;
        const int sy = order[i].y == 3 ? 2 : 0, sx = order[i].x == 3 ? 2 : 0;
        for (int e = 0; e < E; e++) EXPECT(rows[i * E + e] == table[size_t(sy * 3 + sx) * E + e]);
    }
}

void test_embed(const Mmproj& m) {
    const Plan p = plan_8x8();
    Image flat;
    flat.w = 8, flat.h = 8, flat.rgb.assign(size_t{8} * 8 * 3, 255);  // every normalised value is 1.0
    const auto x = embed_patches(m, flat, p);
    const auto w0 = tensor_f32(*m.patch0), w1 = tensor_f32(*m.patch1), b = tensor_f32(*m.patch_b);
    const auto pos = position_rows(m, p);
    const int E = m.dims().n_embd;
    for (int e = 0; e < E; e++) {
        double sum = b[size_t(e)] + pos[size_t(e)];  // patch 0 sits at (0, 0)
        for (int i = 0; i < 3 * 2 * 2; i++) sum += double(w0[size_t(e) * 12 + i]) + double(w1[size_t(e) * 12 + i]);
        EXPECT(std::abs(x[size_t(e)] - sum) < 1e-5);
    }
}

void test_encode(const Mmproj& m) {
    const Plan p = plan_8x8();
    const Image a = gradient(8, 8);
    const auto r1 = encode_ref(m, a, p), r2 = encode_ref(m, a, p);
    EXPECT(r1.size() == size_t(p.tokens()) * m.dims().proj_dim && p.tokens() == 4);
    EXPECT(r1 == r2);  // bit-identical, also with several worker threads
    for (const float v : r1) EXPECT(std::isfinite(v));
    Image b = a;
    b.rgb[0] ^= 0x40;
    EXPECT(encode_ref(m, b, p) != r1);
    bool varied = false;
    for (size_t i = 1; i < r1.size(); i++) varied |= r1[i] != r1[0];
    EXPECT(varied);
    EXPECT(tona::test::throws([&] { encode_ref(m, gradient(12, 8), p); }));
}

// F16, BF16 and Q8_0 weights: normal, zero, subnormal, infinity and NaN; other types are refused
void test_tensor_types() {
    auto convert = [](uint32_t type, const std::vector<uint16_t>& raw) {
        tona::TensorInfo t;
        t.name = "w", t.type = type, t.dims = {raw.size()};
        t.data = reinterpret_cast<const uint8_t*>(raw.data());
        return tensor_f32(t);
    };
    const auto h = convert(1, {0x3c00, 0xc000, 0x0000, 0x0001, 0x7c00, 0x7e00});
    EXPECT(h[0] == 1.0f && h[1] == -2.0f && h[2] == 0.0f);
    EXPECT(std::abs(h[3] - 5.9604645e-8f) < 1e-12f);  // smallest subnormal half
    EXPECT(std::isinf(h[4]) && std::isnan(h[5]));
    const auto b = convert(30, {0x3f80, 0xc000});
    EXPECT(b[0] == 1.0f && b[1] == -2.0f);
    // Q8_0 block: F16 scale 0.5 (0x3800) followed by 32 int8 quants (-16..15)
    std::vector<uint8_t> q8(34, 0);
    q8[0] = 0x00, q8[1] = 0x38;
    for (int i = 0; i < 32; i++) q8[2 + size_t(i)] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
    tona::TensorInfo qt;
    qt.name = "q8", qt.type = 8, qt.dims = {32}, qt.data = q8.data(), qt.bytes = q8.size();
    const auto qf = tensor_f32(qt);
    EXPECT(qf.size() == 32 && qf[0] == -8.0f && qf[16] == 0.0f && qf[31] == 7.5f);
    EXPECT(tona::test::throws([&] { convert(2, {0, 0}); }));
}

// Mixed Q8_0 + F16 + F32 tower (like mmproj-Qwen4-35B-A3B-Q8_0.gguf, where ffn_down has F % 32 != 0 so it stays F16
// while Q8_0 holds attn_qkv, attn_out, ffn_up, mm.0, mm.2): loader and CPU reference encode cleanly.
struct MixedTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;  // 0=F32, 1=F16, 8=Q8_0
};

uint64_t mixed_elem_count(const MixedTensor& e) {
    uint64_t n = 1;
    for (const uint64_t d : e.dims) n *= d;
    return n;
}

void write_mixed_payload(tona::test::GgufWriter& w, const MixedTensor& e) {
    const uint64_t n = mixed_elem_count(e);
    if (e.type == 8) {
        for (uint64_t b = 0; b < n / 32; b++) {
            w.put<uint16_t>(0x3000);  // F16 0.03125
            for (int i = 0; i < 32; i++)
                w.put<uint8_t>(static_cast<uint8_t>(static_cast<int8_t>((i + int(b)) % 7 - 3)));
        }
    } else if (e.type == 1) {
        for (uint64_t i = 0; i < n; i++) w.put<uint16_t>(i % 2 == 0 ? 0x3400 : 0xb400);  // +-0.25
    } else {
        const bool ln = e.name.contains("ln") && e.name.contains("weight");
        for (uint64_t i = 0; i < n; i++) w.put<float>(ln ? 1.0f : 0.05f * float(int(i % 5) - 2));
    }
    w.align();
}

void test_q8_mixed_tower() {
    const uint64_t E = 32, F = 48, P = 2, M = 4 * E, proj = 32;
    const std::vector<MixedTensor> es = {
        {"v.patch_embd.weight", {P, P, 3, E}, 0},
        {"v.patch_embd.weight.1", {P, P, 3, E}, 0},
        {"v.patch_embd.bias", {E}, 0},
        {"v.position_embd.weight", {E, 9}, 0},
        {"v.blk.0.ln1.weight", {E}, 0},
        {"v.blk.0.ln1.bias", {E}, 0},
        {"v.blk.0.attn_qkv.weight", {E, 3 * E}, 8},
        {"v.blk.0.attn_qkv.bias", {3 * E}, 0},
        {"v.blk.0.attn_out.weight", {E, E}, 8},
        {"v.blk.0.attn_out.bias", {E}, 0},
        {"v.blk.0.ln2.weight", {E}, 0},
        {"v.blk.0.ln2.bias", {E}, 0},
        {"v.blk.0.ffn_up.weight", {E, F}, 8},
        {"v.blk.0.ffn_up.bias", {F}, 0},
        {"v.blk.0.ffn_down.weight", {F, E}, 1},
        {"v.blk.0.ffn_down.bias", {E}, 0},
        {"v.post_ln.weight", {E}, 0},
        {"v.post_ln.bias", {E}, 0},
        {"mm.0.weight", {M, M}, 8},
        {"mm.0.bias", {M}, 0},
        {"mm.2.weight", {M, proj}, 8},
        {"mm.2.bias", {proj}, 0},
    };
    tona::test::GgufWriter w;
    w.header(es.size(), 12);
    w.kv_str("general.architecture", "clip"), w.kv_str("clip.projector_type", "qwen3vl_merger");
    w.kv_u32("clip.vision.block_count", 1), w.kv_u32("clip.vision.embedding_length", uint32_t(E));
    w.kv_u32("clip.vision.attention.head_count", 2), w.kv_u32("clip.vision.feed_forward_length", uint32_t(F));
    w.kv_u32("clip.vision.patch_size", uint32_t(P)), w.kv_u32("clip.vision.projection_dim", uint32_t(proj));
    w.kv_u32("clip.vision.spatial_merge_size", 2), w.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    for (const char* key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
        w.str(key);
        w.put<uint32_t>(tona::test::GgufWriter::ARR), w.put<uint32_t>(tona::test::GgufWriter::F32), w.put<uint64_t>(3);
        for (int i = 0; i < 3; i++) w.put<float>(0.5f);
    }
    uint64_t off = 0;
    for (const MixedTensor& e : es) {
        const uint64_t n = mixed_elem_count(e);
        const uint64_t bytes = e.type == 8 ? (n / 32) * 34 : e.type == 1 ? n * 2 : n * 4;
        w.tensor(e.name, e.dims, e.type, off);
        off += (bytes + 31) / 32 * 32;
    }
    w.align();
    for (const MixedTensor& e : es) write_mixed_payload(w, e);
    tona::test::TempDir tmp("q8tower");
    w.save(tmp.path() / "q8.gguf");
    const Mmproj m((tmp.path() / "q8.gguf").string());
    EXPECT(m.layers()[0].qkv_w->type == 8 && m.layers()[0].down_w->type == 1);
    const auto out = encode_ref(m, gradient(8, 8), plan_8x8());
    EXPECT(out.size() == size_t(4 * proj));
    for (const float v : out) EXPECT(std::isfinite(v));
}

void test_encoder_factory(const Mmproj& m) {
    namespace reg = tona::backend::registry;
    reg::remove_vision("test-vision");
    EXPECT(!reg::has_vision("test-vision"));
    EXPECT(reg::create_vision("auto", m, false) == nullptr);
    bool seen_resident = false;
    reg::add_vision({"test-vision",
                     {},
                     [&](const Mmproj&, bool resident) {
                         seen_resident = resident;
                         return std::shared_ptr<ImageEncoder>{};
                     },
                     /*auto_pick=*/true});
    EXPECT(reg::has_vision("test-vision") && reg::has_vision("auto"));
    EXPECT(reg::create_vision("auto", m, true) == nullptr && seen_resident);
    reg::remove_vision("test-vision");
    EXPECT(!reg::has_vision("test-vision"));
}

void test_multi_towers(const std::filesystem::path& dir) {
    // Inkling2v: padded image (5x7 inside 8x8), CLS token stripped, deterministic output
    tona::test::write_tiny_inkling2v(dir / "ik.gguf");
    const Mmproj mik((dir / "ik.gguf").string());
    Plan pik = plan_8x8();
    pik.resize_w = 5, pik.resize_h = 7;
    const Image img_ik = gradient(5, 7);
    const auto rik1 = encode_ref(mik, img_ik, pik), rik2 = encode_ref(mik, img_ik, pik);
    EXPECT(rik1.size() == size_t(pik.tokens()) * mik.dims().proj_dim && rik1 == rik2);
    for (const float v : rik1) EXPECT(std::isfinite(v));
    // align_corners = false: when target grid == pos_grid (3x3), position_rows is an exact copy of table
    Plan p3;
    p3.px_w = 6, p3.px_h = 6, p3.grid_w = 3, p3.grid_h = 3;
    EXPECT(position_rows(mik, p3) == tensor_f32(*mik.pos));

    // Pixtral: SwiGLU + 2D interleaved RoPE + unfold merge + [IMG_BREAK] inserted between merged rows
    tona::test::write_tiny_pixtral(dir / "px.gguf");
    const Mmproj mpx((dir / "px.gguf").string());
    Plan ppx = plan_8x8();
    ppx.extra_rows = ppx.grid_h / 2 - 1;  // 2x2 merged + 1 img_break = 5 rows
    EXPECT(ppx.tokens() == 5);
    const Image img_8 = gradient(8, 8);
    const auto rpx1 = encode_ref(mpx, img_8, ppx), rpx2 = encode_ref(mpx, img_8, ppx);
    const int D = mpx.dims().proj_dim;
    EXPECT(rpx1.size() == size_t(5 * D) && rpx1 == rpx2);
    // Row 2 (after first merged row of width 2) must equal v.token_embd.img_break exactly
    const auto brk = tensor_f32(*mpx.img_break);
    for (int i = 0; i < D; i++) EXPECT(rpx1[size_t(2 * D + i)] == brk[size_t(i)]);

    // Nemotron Omni: register tokens stripped, no RoPE, RMSNorm(1e-5) + ReLU^2 projector
    tona::test::write_tiny_nemotron_omni(dir / "nm.gguf");
    const Mmproj mnm((dir / "nm.gguf").string());
    const Plan pnm = plan_8x8();
    const auto rnm1 = encode_ref(mnm, img_8, pnm), rnm2 = encode_ref(mnm, img_8, pnm);
    EXPECT(rnm1.size() == size_t(pnm.tokens()) * mnm.dims().proj_dim && rnm1 == rnm2);
    for (const float v : rnm1) EXPECT(std::isfinite(v));
    Image img_8b = img_8;
    img_8b.rgb[3] ^= 0x55;
    EXPECT(encode_ref(mnm, img_8b, pnm) != rnm1);
}

}  // namespace

int main() {
    return tona::test::run("vision_encoder", [] {
        tona::test::TempDir tmp("encoder");
        tona::test::write_tiny_mmproj(tmp.path() / "t.gguf");
        const Mmproj m((tmp.path() / "t.gguf").string());
        test_positions(m);
        test_embed(m);
        test_encode(m);
        test_tensor_types();
        test_q8_mixed_tower();
        test_encoder_factory(m);
        test_multi_towers(tmp.path());
    });
}
