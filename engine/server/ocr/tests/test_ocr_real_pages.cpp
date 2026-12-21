// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Recorded evaluation pages through the real model on the CPU, compared with the block lists of the reference run
// (mineru-vl-utils on transformers): same block types in the same order, boxes within a few thousandths of the page,
// and the content within a character error rate of the reference text. Needs the two GGUF files and the page images;
// skipped without them. Arguments: <data dir of the fixtures> <page image dir> <model dir> [threads].
// No timing: this checks answers, not speed.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "media/image/image_decode.h"
#include "server/ocr/mineru_reader.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr double kBoxTolerance = 0.006;  // fraction of the page (layout is read at 1/1000 of the view)

size_t edit_distance(const std::string& a, const std::string& b) {
    std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) prev[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= b.size(); ++j) {
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
        }
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

struct PageResult {
    size_t blocks = 0, type_mismatch = 0, box_mismatch = 0, chars = 0, errors = 0;
};

PageResult compare(const json& want, const json& got) {
    PageResult r;
    r.blocks = want.size();
    if (want.size() != got.size()) {
        r.type_mismatch = std::max(want.size(), got.size()) - std::min(want.size(), got.size());
    }
    for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
        if (want[i]["type"] != got[i]["type"]) ++r.type_mismatch;
        bool box_ok = true;
        for (int k = 0; k < 4; ++k) {
            box_ok =
                box_ok && std::abs(want[i]["bbox"][k].get<double>() - got[i]["bbox"][k].get<double>()) <= kBoxTolerance;
        }
        if (!box_ok) ++r.box_mismatch;
        const std::string a = want[i]["content"].get<std::string>(), b = got[i]["content"].get<std::string>();
        r.chars += a.size();
        r.errors += edit_distance(a, b);
    }
    return r;
}

tona::mineru::Rgb load_page(const fs::path& png) {
    const std::string bytes = slurp(png);
    auto img = tona::vision::decode_image(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), {});
    return {img.w, img.h, std::move(img.rgb)};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || !fs::exists(fs::path(argv[3]) / tona::server::kOcrTextFile) || !fs::exists(argv[2])) {
        std::printf("ocr_real_pages: model files or page images not present, skipped\n");
        return 0;
    }
    return tona::test::run("test_ocr_real_pages", [&] {
        const fs::path data = argv[1], pages = argv[2];
        tona::server::OcrFiles files{(fs::path(argv[3]) / tona::server::kOcrTextFile).string(),
                                     (fs::path(argv[3]) / tona::server::kOcrProjectorFile).string()};
        auto reader = tona::server::load_mineru_reader(files);
        size_t chars = 0, errors = 0, pages_done = 0;
        for (const auto& e : fs::directory_iterator(data)) {
            const std::string name = e.path().filename().string();
            if (!name.starts_with("s1-") || e.path().extension() != ".json") continue;
            const fs::path png = pages / (e.path().stem().string() + ".png");
            if (!fs::exists(png)) continue;
            const json fixture = json::parse(slurp(e.path()));
            const auto page = load_page(png);
            const auto reading = tona::mineru::read_page(page, *reader, nullptr);
            json got = json::array();
            for (const auto& b : reading.blocks) {
                got.push_back({{"type", b.type},
                               {"bbox", {b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]}},
                               {"content", b.has_content ? b.content : std::string()}});
            }
            const PageResult r = compare(fixture["blocks"], got);
            std::printf("%s: %zu blocks, %zu type, %zu box, cer %.2f%% (%zu of %zu)\n", name.c_str(), r.blocks,
                        r.type_mismatch, r.box_mismatch, r.chars ? 100.0 * r.errors / r.chars : 0.0, r.errors, r.chars);
            EXPECT(r.type_mismatch == 0);
            EXPECT(r.box_mismatch == 0);
            chars += r.chars;
            errors += r.errors;
            ++pages_done;
        }
        EXPECT(pages_done > 0);
        std::printf("total: %zu pages, cer %.2f%%\n", pages_done, chars ? 100.0 * errors / chars : 0.0);
        EXPECT(errors * 100 <= chars);  // within 1% of the reference text over all pages
    });
}
