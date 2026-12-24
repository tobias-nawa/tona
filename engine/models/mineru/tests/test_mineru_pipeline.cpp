// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The page pipeline replayed on recorded answers of the reference client (mineru-vl-utils, transformers backend): the
// block list must equal the one the reference produced, and every crop must have the size the reference sent. Also the
// post-processing against the reference on a corpus of formulas, texts and tables.
#include <atomic>
#include <fstream>
#include <string>

#include "models/mineru/latex_fix.h"
#include "models/mineru/layout.h"
#include "models/mineru/otsl.h"
#include "models/mineru/page_reader.h"
#include "models/mineru/post_process.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

using nlohmann::json;
using namespace tona::mineru;

namespace {

json load(const std::string& dir, const std::string& name) {
    std::ifstream f(dir + "/" + name);
    EXPECT(f.good());
    return json::parse(f);
}

// Answers like the recorded model: in order, and only when the prompt and the image size are the recorded ones
class ReplayReader final : public BlockReader {
public:
    explicit ReplayReader(const json& calls) : calls_(calls) {}
    std::string read(const Rgb& image, const std::string& prompt, int max_new_tokens) override {
        EXPECT(next_ < calls_.size());
        if (next_ >= calls_.size()) throw std::runtime_error("more reads than recorded");
        const json& c = calls_[next_++];
        const bool same =
            prompt == c["prompt"].get<std::string>() && image.width == c["size"][0] && image.height == c["size"][1];
        if (!same) {
            std::fprintf(stderr, "call %zu: prompt \"%s\" %dx%d, recorded \"%s\" %dx%d\n", next_ - 1, prompt.c_str(),
                         image.width, image.height, c["prompt"].get<std::string>().c_str(), int(c["size"][0]),
                         int(c["size"][1]));
        }
        EXPECT(same);
        EXPECT(max_new_tokens == kMaxNewTokens);
        return c["output"];
    }
    size_t used() const { return next_; }

private:
    const json& calls_;
    size_t next_ = 0;
};

Block block_of(const json& j) {
    Block b;
    b.type = j["type"];
    for (int i = 0; i < 4; ++i) b.bbox[i] = j["bbox"][i];
    b.angle = j["angle"].is_null() ? kAngleNone : j["angle"].get<int>();
    b.has_content = !j["content"].is_null();
    if (b.has_content) b.content = j["content"];
    b.merge_prev = j.value("merge_prev", false);
    return b;
}

void expect_same_block(const Block& got, const json& want, const std::string& label) {
    const Block w = block_of(want);
    const bool same = got.type == w.type && got.angle == w.angle && got.merge_prev == w.merge_prev &&
                      got.bbox[0] == w.bbox[0] && got.bbox[1] == w.bbox[1] && got.bbox[2] == w.bbox[2] &&
                      got.bbox[3] == w.bbox[3] &&
                      (got.has_content ? got.content : "") == (w.has_content ? w.content : "");
    if (!same) {
        std::fprintf(stderr, "%s: block differs: got %s \"%s\", want %s \"%s\"\n", label.c_str(), got.type.c_str(),
                     got.content.c_str(), w.type.c_str(), w.content.c_str());
    }
    EXPECT(same);
}

void test_recorded_pages(const std::string& dir) {
    for (const char* id :
         {"s1-01-a-de", "s1-03-b-de", "s1-05-c-de", "s1-07-d-de", "s1-09-e-de", "s1-04-b-en", "s1-06-c-en"}) {
        const json fx = load(dir, std::string(id) + ".json");
        const int w = fx["width"], h = fx["height"];
        const Rgb page{w, h, std::vector<uint8_t>(static_cast<size_t>(w) * h * 3, 255)};
        ReplayReader reader(fx["calls"]);
        const PageReading r = read_page(page, reader);
        EXPECT(reader.used() == fx["calls"].size());
        EXPECT(r.width == w && r.height == h);
        EXPECT(r.blocks.size() == fx["blocks"].size());
        for (size_t i = 0; i < r.blocks.size() && i < fx["blocks"].size(); ++i) {
            expect_same_block(r.blocks[i], fx["blocks"][i], id);
        }
        EXPECT(!r.markdown.empty());
    }
}

void test_equation_text_and_tables(const std::string& dir) {
    const json ref = load(dir, "reference_cases.json");
    for (const auto& [in, want] : ref["equation"].get<std::vector<std::pair<std::string, std::string>>>()) {
        const std::string got = fix_equation(in);
        if (got != want)
            std::fprintf(stderr, "equation \"%s\": got \"%s\" want \"%s\"\n", in.c_str(), got.c_str(), want.c_str());
        EXPECT(got == want);
    }
    for (const auto& [in, want] : ref["text"].get<std::vector<std::pair<std::string, std::string>>>()) {
        const std::string got = fix_text_formulas(in);
        if (got != want)
            std::fprintf(stderr, "text \"%s\": got \"%s\" want \"%s\"\n", in.c_str(), got.c_str(), want.c_str());
        EXPECT(got == want);
    }
    for (const auto& [in, want] : ref["otsl"].get<std::vector<std::pair<std::string, std::string>>>()) {
        const std::string got = otsl_to_html(in);
        if (got != want)
            std::fprintf(stderr, "otsl \"%s\": got \"%s\" want \"%s\"\n", in.c_str(), got.c_str(), want.c_str());
        EXPECT(got == want);
    }
}

void test_post_process_pages(const std::string& dir) {
    const json ref = load(dir, "reference_cases.json");
    for (const json& page : ref["pages"]) {
        std::vector<Block> in;
        bool has_table = false;
        for (const json& b : page["input"]) {
            in.push_back(block_of(b));
            has_table = has_table || b["type"] == "table";
        }
        const std::vector<Block> out = post_process(in);
        EXPECT(out.size() == page["output"].size());
        for (size_t i = 0; i < out.size() && i < page["output"].size(); ++i)
            expect_same_block(out[i], page["output"][i], "post");
        // The reference keeps the HTML of a table in its Markdown; ours renders a pipe table
        if (!has_table) EXPECT(render_markdown(out) == page["markdown"].get<std::string>());
    }
}

// The blocks of the answers of POST /v1/ocr and the Markdown the server built from them. The client of tona ocr
// (engine/client/commands/ocr_markdown.cpp) repeats render_markdown and reads the same file in its own test, so a
// change to either rule fails a test on both sides.
void test_markdown_vectors(const std::string& dir) {
    const json file = load(dir, "ocr_markdown_vectors.json");
    EXPECT(file["cases"].size() >= 9);
    for (const json& c : file["cases"]) {
        std::vector<Block> blocks;
        for (const json& b : c["body"]["blocks"]) blocks.push_back(block_of(b));
        const std::string got = render_markdown(blocks);
        const std::string want = c["body"]["markdown"];
        if (got != want) {
            std::fprintf(stderr, "%s: Markdown differs:\n--- got\n%s\n--- want\n%s\n",
                         c["fixture"].get<std::string>().c_str(), got.c_str(), want.c_str());
        }
        EXPECT(got == want);
    }
}

void test_layout_parsing() {
    const std::string answer =
        "junk<|box_start|>100 200 500 300<|box_end|><|ref_start|>text<|ref_end|><|rotate_up|>\n"
        "<|box_start|>100 200 500 301<|box_end|><|ref_start|>text<|ref_end|><|rotate_up|>\n"  // IoU > 0.9 with the
                                                                                              // first
        "<|box_start|>500 300 100 200<|box_end|><|ref_start|>Text<|ref_end|><|rotate_up|>txt_contd_tgt\n"  // swapped,
                                                                                                           // duplicate
        "<|box_start|>10 10 10 50<|box_end|><|ref_start|>text<|ref_end|><|rotate_up|>\n"                   // empty box
        "<|box_start|>10 10 20 1001<|box_end|><|ref_start|>text<|ref_end|><|rotate_up|>\n"  // out of range
        "<|box_start|>10 10 20 50<|box_end|><|ref_start|>inline_formula<|ref_end|><|rotate_up|>\n"
        "<|box_start|>10 10 20 50<|box_end|><|ref_start|>nonsense<|ref_end|><|rotate_up|>\n"
        "<|box_start|>600 100 900 400<|box_end|><|ref_start|>unknown<|ref_end|><|rotate_right|>\n"
        "<|box_start|>100 500 900 800<|box_end|><|ref_start|>table<|ref_end|><|rotate_down|>\n"
        "<|box_start|>120 520 400 560<|box_end|><|ref_start|>text<|ref_end|><|rotate_up|>\n"  // inside the table
        "<|box_start|>100 850 900 900<|box_end|><|ref_start|>text<|ref_end|>\n"               // no rotation tag
        "<|box_start|>100 910 900 950<|box_end|><|ref_start|>text<|ref_end|><|rotate_left|>txt_contd_tgt";
    const std::vector<Block> b = parse_layout(answer);
    EXPECT(b.size() == 5);
    EXPECT(b[0].type == "text" && b[0].bbox[0] == 0.1 && b[0].bbox[3] == 0.3 && b[0].angle == 0 && !b[0].merge_prev);
    EXPECT(b[1].type == "image" && b[1].angle == 90);
    EXPECT(b[2].type == "table" && b[2].angle == 180);
    EXPECT(b[3].type == "text" && b[3].angle == kAngleNone);
    EXPECT(b[4].angle == 270 && b[4].merge_prev);
    EXPECT(parse_layout("").empty());
    EXPECT(parse_layout("not a layout answer").empty());
    EXPECT(parse_layout("<|box_start|>1 2 3<|box_end|>").empty());
}

void test_markdown_tables() {
    const std::string html =
        "<table><tr><td colspan=\"2\">Head | one</td><td>R&amp;D</td></tr><tr><td "
        "rowspan=\"2\">a</td><td>b</td><td>c</td></tr>"
        "<tr><td>d</td><td></td></tr></table>";
    EXPECT(html_table_to_markdown(html) ==
           "| Head \\| one |  | R&D |\n| --- | --- | --- |\n| a | b | c |\n|  | d |  |");
    EXPECT(html_table_to_markdown("no table").empty());
    EXPECT(html_table_to_markdown("<table><tr><td>x</td>").empty());
}

void test_cancel_and_errors() {
    const Rgb page{40, 40, std::vector<uint8_t>(size_t{40} * 40 * 3, 255)};
    struct Fixed final : BlockReader {
        int calls = 0;
        std::string read(const Rgb&, const std::string&, int) override {
            ++calls;
            return "<|box_start|>100 100 900 900<|box_end|><|ref_start|>text<|ref_end|><|rotate_up|>";
        }
    } reader;
    std::atomic<bool> stop{true};
    EXPECT(tona::test::throws([&] { read_page(page, reader, &stop); }));
    EXPECT(reader.calls == 0);
    stop = false;
    const PageReading r = read_page(page, reader, &stop);
    EXPECT(reader.calls == 2 && r.blocks.size() == 1);
    EXPECT(tona::test::throws([&] { read_page(Rgb{}, reader); }));
    EXPECT(is_read_type("text") && is_read_type("table") && !is_read_type("image") && !is_read_type("list"));
    EXPECT(std::string(prompt_for("equation")) == kEquationPrompt && std::string(prompt_for("title")) == kTextPrompt);
}

// A reader with a batched path gets the regions in groups of its size, in reading order, and every answer lands on its
// own block
void test_grouped_reading() {
    const Rgb page{200, 200, std::vector<uint8_t>(size_t{200} * 200 * 3, 255)};
    struct Grouped final : BlockReader {
        std::vector<size_t> sizes;
        std::string read(const Rgb&, const std::string& prompt, int) override {
            if (prompt == kLayoutPrompt) {
                return "<|box_start|>100 100 300 200<|box_end|><|ref_start|>text<|ref_end|><|rotate_up|>\n"
                       "<|box_start|>100 300 300 400<|box_end|><|ref_start|>table<|ref_end|><|rotate_up|>\n"
                       "<|box_start|>100 500 300 600<|box_end|><|ref_start|>text<|ref_end|><|rotate_up|>";
            }
            return "single";
        }
        std::vector<std::string> read_many(const std::vector<Item>& items) override {
            sizes.push_back(items.size());
            std::vector<std::string> out;
            for (const Item& it : items)
                out.push_back(std::string(it.prompt).substr(1, 5) + std::to_string(sizes.size()));
            return out;
        }
        int batch_size() const override { return 2; }
    } reader;
    const PageReading r = read_page(page, reader);
    EXPECT(reader.sizes == (std::vector<size_t>{2, 1}));
    EXPECT(r.blocks.size() == 3);
    EXPECT(r.blocks[0].content == "Text 1" || r.blocks[0].content.find("Text") != std::string::npos);
    EXPECT(r.blocks[2].content.find("Text") != std::string::npos && r.blocks[2].content.find('2') != std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::run("test_mineru_pipeline", [&] {
        const std::string dir = argc > 1 ? argv[1] : ".";
        test_markdown_vectors(argc > 2 ? argv[2] : ".");
        test_recorded_pages(dir);
        test_equation_text_and_tables(dir);
        test_post_process_pages(dir);
        test_layout_parsing();
        test_markdown_tables();
        test_cancel_and_errors();
        test_grouped_reading();
    });
}
