// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Negative GGUF metadata bounds and narrowing tests for Granite Docling (text and vision loaders).
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "models/binder.h"
#include "models/granite_docling/granite_docling.h"
#include "models/granite_docling/hparams.h"
#include "models/granite_docling/vision.h"
#include "models/model_registry.h"
#include "testing/test_support.h"

using tona::test::GgufWriter;
using tona::test::TempDir;

namespace {

constexpr uint32_t kGgufU64 = 10;
constexpr uint32_t kGgufI64 = 11;
constexpr uint32_t kGgufArr = 9;

template <class Fn>
bool throws_msg(Fn&& fn, const char* substr) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).contains(substr);
    }
    return false;
}

void write_u64_kv(GgufWriter& w, const std::string& key, uint64_t val) {
    w.str(key);
    w.put<uint32_t>(kGgufU64);
    w.put<uint64_t>(val);
}

void write_i64_arr_kv(GgufWriter& w, const std::string& key, const std::vector<int64_t>& vals) {
    w.str(key);
    w.put<uint32_t>(kGgufArr);
    w.put<uint32_t>(kGgufI64);
    w.put<uint64_t>(vals.size());
    for (int64_t v : vals) w.put<int64_t>(v);
}

struct GraniteMeta {
    uint64_t block_count = 1;
    bool block_u64 = false;
    uint32_t image_token_id = 30;
    bool with_vision = false;
    uint64_t vision_blocks = 1;
    bool vision_u64 = false;
    bool has_deepstack = false;
    std::vector<int64_t> deepstack = {};
    uint32_t image_size = 8;
    uint32_t patch_size = 2;
    uint32_t scale_factor = 4;
};

std::string write_meta(const TempDir& dir, const std::string& name, const GraniteMeta& m) {
    uint64_t n_kv = 7;
    if (m.with_vision) n_kv += m.has_deepstack ? 8 : 7;
    GgufWriter w;
    w.header(0, n_kv);
    w.kv_str("general.architecture", "granite_docling");
    if (m.block_u64)
        write_u64_kv(w, "granite_docling.block_count", m.block_count);
    else
        w.kv_u32("granite_docling.block_count", static_cast<uint32_t>(m.block_count));
    w.kv_u32("granite_docling.embedding_length", 16);
    w.kv_u32("granite_docling.feed_forward_length", 32);
    w.kv_u32("granite_docling.attention.head_count", 4);
    w.kv_u32("granite_docling.attention.head_count_kv", 2);
    w.kv_u32("granite_docling.image_token_id", m.image_token_id);
    if (m.with_vision) {
        if (m.vision_u64)
            write_u64_kv(w, "granite_docling.vision.block_count", m.vision_blocks);
        else
            w.kv_u32("granite_docling.vision.block_count", static_cast<uint32_t>(m.vision_blocks));
        w.kv_u32("granite_docling.vision.embedding_length", 8);
        w.kv_u32("granite_docling.vision.feed_forward_length", 16);
        w.kv_u32("granite_docling.vision.attention.head_count", 2);
        w.kv_u32("granite_docling.vision.image_size", m.image_size);
        w.kv_u32("granite_docling.vision.patch_size", m.patch_size);
        w.kv_u32("granite_docling.vision.scale_factor", m.scale_factor);
        if (m.has_deepstack) write_i64_arr_kv(w, "granite_docling.vision.deepstack_visual_indexes", m.deepstack);
    }
    const std::string path = (dir.path() / name).string();
    w.save(path);
    return path;
}

void test_text_bounds(const TempDir& dir) {
    // Huge text block_count must throw cleanly before allocating layers_
    EXPECT(
        throws_msg([&] { (void)tona::load_model(write_meta(dir, "gd_huge_blk.gguf", {.block_count = 0x7FFFFFFFu})); },
                   "block_count"));
    // uint64_t > UINT32_MAX must throw instead of narrowing
    EXPECT(throws_msg(
        [&] {
            (void)tona::load_model(
                write_meta(dir, "gd_u64_blk.gguf", {.block_count = 0x100000001ULL, .block_u64 = true}));
        },
        "too large"));
    // image_token_id > INT32_MAX must throw instead of wrapping negative
    EXPECT(
        throws_msg([&] { (void)tona::load_model(write_meta(dir, "gd_img_tok.gguf", {.image_token_id = 0x80000000u})); },
                   "image_token_id"));
}

void test_vision_bounds(const TempDir& dir) {
    // Huge vision block_count must throw cleanly before allocating vision layers
    EXPECT(throws_msg(
        [&] {
            (void)tona::load_model(
                write_meta(dir, "gd_v_huge.gguf", {.with_vision = true, .vision_blocks = 0x7FFFFFFFu}));
        },
        "block_count"));
    // Vision block_count uint64_t > UINT32_MAX must throw instead of narrowing
    EXPECT(throws_msg(
        [&] {
            (void)tona::load_model(write_meta(
                dir, "gd_v_u64.gguf", {.with_vision = true, .vision_blocks = 0x100000001ULL, .vision_u64 = true}));
        },
        "too large"));
    // DeepStack index > UINT32_MAX (INT64_MAX) must throw
    EXPECT(throws_msg(
        [&] {
            (void)tona::load_model(write_meta(dir, "gd_v_ds.gguf",
                                              {.with_vision = true,
                                               .vision_blocks = 2,
                                               .has_deepstack = true,
                                               .deepstack = {std::numeric_limits<int64_t>::max()}}));
        },
        "deepstack"));

    // Direct bind_vision_weights call rejects v.n_layer > tensor count without OOM
    const std::string empty_gguf = write_meta(dir, "gd_v_direct.gguf", {.with_vision = true, .vision_blocks = 1});
    const tona::Gguf g(empty_gguf);
    tona::Binder b(g, "GraniteDocling");
    tona::GraniteDoclingVisionHparams v = tona::granite_docling_500m_preset().vision;
    v.n_layer = 0x7FFFFFFFu;
    EXPECT(throws_msg([&] { (void)tona::bind_vision_weights(b, v); }, "vision block_count"));
}

void test_deepstack_indexes(const TempDir& dir) {
    // Duplicate and unsorted deepstack_visual_indexes must be rejected; strictly ascending and empty must pass.
    EXPECT(throws_msg(
        [&] {
            const std::string p =
                write_meta(dir, "gd_v_ds_dup.gguf",
                           {.with_vision = true, .vision_blocks = 3, .has_deepstack = true, .deepstack = {0, 0}});
            (void)tona::read_granite_docling_hparams(tona::Gguf(p));
        },
        "strictly ascending"));
    EXPECT(throws_msg(
        [&] {
            const std::string p =
                write_meta(dir, "gd_v_ds_unsorted.gguf",
                           {.with_vision = true, .vision_blocks = 3, .has_deepstack = true, .deepstack = {2, 0}});
            (void)tona::read_granite_docling_hparams(tona::Gguf(p));
        },
        "strictly ascending"));
    EXPECT(throws_msg(
        [&] {
            const std::string p =
                write_meta(dir, "gd_v_ds_oob.gguf",
                           {.with_vision = true, .vision_blocks = 3, .has_deepstack = true, .deepstack = {0, 3}});
            (void)tona::read_granite_docling_hparams(tona::Gguf(p));
        },
        "out of range"));
    {
        const std::string p =
            write_meta(dir, "gd_v_ds_ok.gguf",
                       {.with_vision = true, .vision_blocks = 4, .has_deepstack = true, .deepstack = {0, 2, 3}});
        const auto hp = tona::read_granite_docling_hparams(tona::Gguf(p));
        EXPECT(hp.has_vision);
        EXPECT(hp.vision.deepstack_indexes == std::vector<uint32_t>({0, 2, 3}));
    }
    {
        const std::string p =
            write_meta(dir, "gd_v_ds_empty.gguf",
                       {.with_vision = true, .vision_blocks = 2, .has_deepstack = true, .deepstack = {}});
        const auto hp = tona::read_granite_docling_hparams(tona::Gguf(p));
        EXPECT(hp.has_vision);
        EXPECT(hp.vision.deepstack_indexes.empty());
    }
}

void test_vision_grid_and_pos_bounds(const TempDir& dir) {
    // image_size > 65536 and wrapping uint32_t values must be rejected in validate_vision().
    EXPECT(throws_msg(
        [&] {
            (void)tona::load_model(
                write_meta(dir, "gd_v_img_65537.gguf",
                           {.with_vision = true, .image_size = 65537u, .patch_size = 1, .scale_factor = 1}));
        },
        "patch geometry"));
    EXPECT(throws_msg(
        [&] {
            (void)tona::load_model(
                write_meta(dir, "gd_v_img_hi.gguf",
                           {.with_vision = true, .image_size = 0x80000001u, .patch_size = 1, .scale_factor = 1}));
        },
        "patch geometry"));
    // grid_side > 4096 with image_size <= 65536 must be rejected in validate_vision_grid().
    EXPECT(throws_msg(
        [&] {
            (void)tona::load_model(
                write_meta(dir, "gd_v_grid_hi.gguf",
                           {.with_vision = true, .image_size = 4097u, .patch_size = 1, .scale_factor = 1}));
        },
        "grid side"));

    // Direct struct helpers throw overflow_error instead of wrapping uint32_t.
    tona::GraniteDoclingVisionHparams hp = tona::granite_docling_500m_preset().vision;
    hp.image_size = 65537u;
    hp.patch_size = 1u;
    hp.scale_factor = 1u;
    EXPECT(throws_msg([&] { (void)hp.num_patches(); }, "num_patches"));
    EXPECT(throws_msg([&] { (void)hp.tokens_per_tile(false); }, "tokens_per_tile"));

    // interpolate_pos_2d rejects src_side == 0, src_side > 4096, and table.size() mismatch.
    const std::vector<float> valid_table(size_t{4} * 2, 1.0f);
    EXPECT(tona::interpolate_pos_2d(valid_table, 2, 4, 4, 2).size() == size_t{16} * 2);
    EXPECT(throws_msg([&] { (void)tona::interpolate_pos_2d({}, 0, 2, 2, 2); }, "interpolation grid"));
    EXPECT(throws_msg([&] { (void)tona::interpolate_pos_2d({}, 4097, 2, 2, 2); }, "interpolation grid"));
    EXPECT(throws_msg([&] { (void)tona::interpolate_pos_2d(valid_table, 2, 4, 4, 4); }, "size mismatch"));
    EXPECT(throws_msg([&] { (void)tona::interpolate_pos_2d({1.0f}, 2, 2, 2, 2); }, "size mismatch"));

    // pixel_shuffle rejects 32-bit/size_t multiply overflow cleanly.
    const std::vector<float> empty;
    EXPECT(throws_msg([&] { (void)tona::pixel_shuffle(empty, 0x80000000u, 0x80000000u, 16u, 2u); }, "overflow"));
}

}  // namespace

int main() {
    return tona::test::run("granite_docling_bounds", [] {
        const TempDir dir("granite_docling_bounds");
        test_text_bounds(dir);
        test_vision_bounds(dir);
        test_deepstack_indexes(dir);
        test_vision_grid_and_pos_bounds(dir);
    });
}
