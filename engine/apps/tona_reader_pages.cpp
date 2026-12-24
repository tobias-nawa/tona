// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Development tool: whole pages through the page reader on the CPU path and on the card, with the characters that
// differ from the true text of the page and from each other, and the seconds of each path.
//   tona-reader-pages <model dir> <page dir> <id>...
// The page dir holds <id>.png and <id>.json ("text": the true text in reading order).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/builtin.h"
#include "media/image/image_decode.h"
#include "models/mineru/page_reader.h"
#include "server/ocr/mineru_reader.h"
#include "server/ocr/standalone_host.h"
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

// Where the CPU reading of a page is kept (TONA_PAGES_CACHE), so that it runs outside the queue of the card
struct Cache {
    fs::path dir;
    Read load(const std::string& id) const {
        Read r;
        r.text = slurp(dir / (id + ".cpu.txt"));
        r.seconds = std::stod(slurp(dir / (id + ".cpu.s")));
        return r;
    }
    void save(const std::string& id, const Read& r) const {
        std::ofstream(dir / (id + ".cpu.txt"), std::ios::binary) << r.text;
        std::ofstream(dir / (id + ".cpu.s")) << r.seconds;
    }
};

struct Totals {
    size_t chars = 0, cpu_err = 0, gpu_err = 0, between = 0;
    double cpu_s = 0, gpu_s = 0;
};

double percent(size_t part, size_t whole) { return 100.0 * static_cast<double>(part) / std::max<size_t>(1, whole); }

tona::mineru::Rgb load_page(const fs::path& file) {
    const std::string bytes = slurp(file);
    auto img = tona::vision::decode_image(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), {});
    return {img.w, img.h, std::move(img.rgb)};
}

void report(const std::string& id, const std::string& truth, const Read& a, const Read& b, Totals& t) {
    const std::string ca = squeeze(a.text), cb = squeeze(b.text);
    const size_t ea = edit_distance(ca, truth), eb = edit_distance(cb, truth), ab = edit_distance(ca, cb);
    std::printf(
        "%s: %zu true characters; cpu %zu wrong (%.2f%%) %.1f s; gpu %zu wrong (%.2f%%) %.1f s; "
        "cpu and gpu differ in %zu\n",
        id.c_str(), truth.size(), ea, percent(ea, truth.size()), a.seconds, eb, percent(eb, truth.size()), b.seconds,
        ab);
    t.chars += truth.size(), t.cpu_err += ea, t.gpu_err += eb, t.between += ab, t.cpu_s += a.seconds;
    t.gpu_s += b.seconds;
    std::fflush(stdout);
}

}  // namespace

// TONA_PAGES_ONLY=cpu reads with the CPU path and keeps the text in TONA_PAGES_CACHE; =gpu reads with the card and
// takes the CPU text from there; unset does both in one run
int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: tona-reader-pages <model dir> <page dir> <id>...\n");
        return 2;
    }
    try {
        const fs::path dir = argv[1], pages = argv[2];
        const char* only_env = std::getenv("TONA_PAGES_ONLY");
        const char* cache_env = std::getenv("TONA_PAGES_CACHE");
        const std::string only = only_env ? only_env : "";
        const Cache cache{cache_env ? cache_env : ""};
        const tona::server::OcrFiles files{(dir / tona::server::kOcrTextFile).string(),
                                           (dir / tona::server::kOcrProjectorFile).string()};
        std::unique_ptr<tona::mineru::BlockReader> cpu, gpu;
        if (only != "gpu") cpu = tona::server::load_mineru_reader(files);  // no backend registered yet: the CPU path
        if (only != "cpu") {
            tona::backend::register_builtin();
            // TONA_PAGES_HOST=standalone runs the leased path (parts built per use) as the server does without a chat
            const bool leased = std::getenv("TONA_PAGES_HOST") != nullptr;
            gpu = tona::server::load_mineru_reader(
                files, leased ? tona::server::make_standalone_card_host(tona::server::reader_room()) : nullptr);
        }
        Totals t;
        for (int i = 3; i < argc; ++i) {
            const std::string id = argv[i];
            const tona::mineru::Rgb page = load_page(pages / (id + ".png"));
            const std::string truth =
                squeeze(nlohmann::json::parse(slurp(pages / (id + ".json")))["text"].get<std::string>());
            const Read a = cpu ? read_with(*cpu, page) : cache.load(id);
            if (only == "cpu") {
                cache.save(id, a);
                std::printf("%s: cpu %.1f s\n", id.c_str(), a.seconds);
                continue;
            }
            if (!cache.dir.empty() && cpu) cache.save(id, a);
            report(id, truth, a, read_with(*gpu, page), t);
        }
        if (only == "cpu") return 0;
        std::printf(
            "total: %zu characters; cpu %.2f%% wrong, %.1f s; gpu %.2f%% wrong, %.1f s; cpu and gpu differ in %zu\n",
            t.chars, percent(t.cpu_err, t.chars), t.cpu_s, percent(t.gpu_err, t.chars), t.gpu_s, t.between);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
