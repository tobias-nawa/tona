// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Port of MinerUClient.two_step_extract and MinerUClientHelper.prepare_for_extract of mineru-vl-utils (OpenDataLab,
// Apache-2.0). Not ported: the masking of images inside tables (the table crop is read as it is, and an image block
// inside a table stays an image block with no content), image analysis, and the cross-page table merge.
#include "models/mineru/page_reader.h"

#include <set>

#include "models/mineru/image_ops.h"
#include "models/mineru/layout.h"
#include "models/mineru/post_process.h"

namespace tona::mineru {

namespace {

void check_cancel(const std::atomic<bool>* cancel) {
    if (cancel && cancel->load(std::memory_order_acquire)) throw Cancelled();
}

// Captions lying inside an image, chart or image block belong to the picture and are dropped
std::vector<Block> drop_internal_captions(std::vector<Block> blocks) {
    const std::set<size_t> inside = covered_indices(blocks, {"image_caption"}, {"image", "chart", "image_block"});
    if (inside.empty()) return blocks;
    std::vector<Block> out;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (!inside.contains(i)) out.push_back(std::move(blocks[i]));
    }
    return out;
}

// The crop of a block from the full page, rotated upright and sized for the model
Rgb block_image(const Rgb& page, const Block& b) {
    Rgb crop = crop_box(page, b.bbox[0] * page.width, b.bbox[1] * page.height, b.bbox[2] * page.width,
                        b.bbox[3] * page.height);
    if (crop.width < 1 || crop.height < 1) return crop;
    return resize_by_need(rotate_ccw(crop, b.angle));
}

}  // namespace

bool is_read_type(const std::string& type) {
    return type != "list" && type != "equation_block" && type != "image_block" && type != "image" && type != "chart";
}

const char* prompt_for(const std::string& type) {
    if (type == "table") return kTablePrompt;
    if (type == "equation") return kEquationPrompt;
    return kTextPrompt;
}

PageReading read_page(const Rgb& page, BlockReader& reader, const std::atomic<bool>* cancel) {
    if (page.width < 1 || page.height < 1) throw std::invalid_argument("empty page image");
    check_cancel(cancel);
    const Rgb view = resize_bicubic(page, kLayoutViewSize, kLayoutViewSize);
    std::vector<Block> blocks = drop_internal_captions(parse_layout(reader.read(view, kLayoutPrompt, kMaxNewTokens)));
    for (Block& b : blocks) {
        if (!is_read_type(b.type)) continue;
        check_cancel(cancel);
        const Rgb crop = block_image(page, b);
        if (crop.width < 1 || crop.height < 1) continue;
        b.content = reader.read(crop, prompt_for(b.type), kMaxNewTokens);
        b.has_content = true;
    }
    PageReading out;
    out.width = page.width;
    out.height = page.height;
    out.blocks = post_process(std::move(blocks));
    out.markdown = render_markdown(out.blocks);
    return out;
}

}  // namespace tona::mineru
