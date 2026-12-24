// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Development tool: whole pages through the page reader on the CPU path and on the card, with the characters that
// differ from the true text of the page and from each other, and the seconds of each path.
//   tona-reader-pages <model dir> <page dir> <id>...
// The page dir holds <id>.png and <id>.json ("text": the true text in reading order).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/builtin.h"
#include "media/image/image_decode.h"
#include "models/mineru/page_reader.h"
#include "server/ocr/mineru_reader.h"
#include "third_party/nlohmann/json.hpp"

namespace fs = std::filesystem;

namespace {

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
    if (!f) throw std::runtime_error("cannot read " + p.string());
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Words separated by single spaces: line breaks and the spacing of tables do not count as errors
std::string squeeze(const std::string& s) {
    std::string out;
    bool space = true;
    for (char c : s) {
        const bool blank = c == ' ' || c == '\n' || c == '\t' || c == '|';
        if (blank) {
            if (!space) out += ' ';
            space = true;
        } else {
            out += c;
            space = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

struct Read {
    std::string text;
    double seconds = 0;
};

Read read_with(tona::mineru::BlockReader& reader, const tona::mineru::Rgb& page) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto reading = tona::mineru::read_page(page, reader, nullptr);
    Read r;
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (const auto& b : reading.blocks) {
        if (b.has_content) r.text += b.content + "\n";
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: tona-reader-pages <model dir> <page dir> <id>...\n");
        return 2;
    }
    try {
        const fs::path dir = argv[1], pages = argv[2];
        const tona::server::OcrFiles files{(dir / tona::server::kOcrTextFile).string(),
                                           (dir / tona::server::kOcrProjectorFile).string()};
        auto cpu = tona::server::load_mineru_reader(files);  // no backend registered yet: the CPU path
        tona::backend::register_builtin();
        auto gpu = tona::server::load_mineru_reader(files);
        size_t chars = 0, cpu_err = 0, gpu_err = 0, between = 0;
        double cpu_s = 0, gpu_s = 0;
        for (int i = 3; i < argc; ++i) {
            const std::string id = argv[i];
            const std::string bytes = slurp(pages / (id + ".png"));
            auto img = tona::vision::decode_image(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), {});
            const tona::mineru::Rgb page{img.w, img.h, std::move(img.rgb)};
            const std::string truth =
                squeeze(nlohmann::json::parse(slurp(pages / (id + ".json")))["text"].get<std::string>());
            const Read a = read_with(*cpu, page), b = read_with(*gpu, page);
            const std::string ca = squeeze(a.text), cb = squeeze(b.text);
            const size_t ea = edit_distance(ca, truth), eb = edit_distance(cb, truth), ab = edit_distance(ca, cb);
            std::printf(
                "%s: %zu true characters; cpu %zu wrong (%.2f%%) %.1f s; gpu %zu wrong (%.2f%%) %.1f s; "
                "cpu and gpu differ in %zu\n",
                id.c_str(), truth.size(), ea, 100.0 * ea / std::max<size_t>(1, truth.size()), a.seconds, eb,
                100.0 * eb / std::max<size_t>(1, truth.size()), b.seconds, ab);
            chars += truth.size(), cpu_err += ea, gpu_err += eb, between += ab, cpu_s += a.seconds, gpu_s += b.seconds;
            std::fflush(stdout);
        }
        std::printf(
            "total: %zu characters; cpu %.2f%% wrong, %.1f s; gpu %.2f%% wrong, %.1f s; cpu and gpu differ in %zu\n",
            chars, 100.0 * cpu_err / std::max<size_t>(1, chars), cpu_s, 100.0 * gpu_err / std::max<size_t>(1, chars),
            gpu_s, between);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
