// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// POST /v1/ocr end to end over HTTP with a fake model that replays recorded answers: the golden answer of
// data/contracts/vectors/ocr_vectors.json, loading on demand and after idle, the 503, 400 and 413 errors, the key gate,
// and that the route needs neither the chat model nor the speech model.
#include <atomic>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "base/net.h"
#include "media/image/image_decode.h"
#include "models/mineru/tests/mini_mineru_fixture.h"
#include "server/ocr/mineru_reader.h"
#include "server/ocr/ocr_service.h"
#include "server/ocr/routes_ocr.h"
#include "server/server_context.h"
#include "testing/test_support.h"

using namespace tona::server;

namespace {

constexpr const char* kNoModelMessage =
    "No model for reading documents is installed. Run tona setup and tick Read scanned documents.";

json load_json(const std::string& path) {
    std::ifstream f(path);
    EXPECT(f.good());
    return json::parse(f);
}

uint32_t crc32_of(const std::string& s) {
    uint32_t c = 0xFFFFFFFFu;
    for (const unsigned char b : s) {
        c ^= b;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

void put32(std::string& s, uint32_t v) {
    for (int i = 3; i >= 0; --i) s.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

std::string chunk(const char* type, const std::string& data) {
    std::string body = std::string(type) + data;
    std::string out;
    put32(out, static_cast<uint32_t>(data.size()));
    out += body;
    put32(out, crc32_of(body));
    return out;
}

// A white RGB PNG with stored (uncompressed) deflate blocks: no compressor needed in the test
std::string white_png(int w, int h) {
    std::string raw;
    for (int y = 0; y < h; ++y) raw += std::string(1, '\0') + std::string(static_cast<size_t>(w) * 3, '\xFF');
    std::string z = "\x78\x01";
    uint32_t a = 1, b = 0;
    for (const unsigned char c : raw) {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    for (size_t i = 0; i < raw.size(); i += 65535) {
        const size_t n = std::min<size_t>(65535, raw.size() - i);
        z.push_back(i + n >= raw.size() ? 1 : 0);
        z.push_back(static_cast<char>(n & 0xFF));
        z.push_back(static_cast<char>(n >> 8));
        z.push_back(static_cast<char>(~n & 0xFF));
        z.push_back(static_cast<char>((~n >> 8) & 0xFF));
        z.append(raw, i, n);
    }
    put32(z, (b << 16) | a);
    std::string ihdr;
    put32(ihdr, static_cast<uint32_t>(w));
    put32(ihdr, static_cast<uint32_t>(h));
    ihdr += std::string("\x08\x02\x00\x00\x00", 5);
    return "\x89PNG\r\n\x1a\n" + chunk("IHDR", ihdr) + chunk("IDAT", z) + chunk("IEND", "");
}

std::string base64(const std::string& in) {
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < in.size(); i += 3) {
        const uint32_t v = (static_cast<unsigned char>(in[i]) << 16) |
                           (i + 1 < in.size() ? static_cast<unsigned char>(in[i + 1]) << 8 : 0) |
                           (i + 2 < in.size() ? static_cast<unsigned char>(in[i + 2]) : 0);
        out.push_back(t[(v >> 18) & 63]);
        out.push_back(t[(v >> 12) & 63]);
        out.push_back(i + 1 < in.size() ? t[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < in.size() ? t[v & 63] : '=');
    }
    return out;
}

std::string png_uri(int w = 120, int h = 170) { return "data:image/png;base64," + base64(white_png(w, h)); }

// Answers like the recorded model, in order, whatever the image size; throws when `fail` is set
class FakeReader final : public tona::mineru::BlockReader {
public:
    FakeReader(const json& calls, bool fail) : calls_(calls), fail_(fail) {}
    std::string read(const tona::mineru::Rgb&, const std::string& prompt, int) override {
        if (fail_) throw std::runtime_error("model went away");
        if (prompt == tona::mineru::kLayoutPrompt) next_ = 0;  // a new page starts with its layout
        EXPECT(next_ < calls_.size());
        return calls_[next_++]["output"];
    }

private:
    const json& calls_;
    bool fail_;
    size_t next_ = 0;
};

struct Fixture {
    explicit Fixture(const std::string& name) : models(name) {}
    tona::test::TempDir models;
    json calls;
    std::atomic<int> loads{0};
    bool fail_reads = false;

    void install() const {
        const auto dir = models.path() / kOcrModelId;
        std::filesystem::create_directories(dir);
        std::ofstream(dir / kOcrTextFile, std::ios::binary) << std::string(2048, 't');
        std::ofstream(dir / kOcrProjectorFile, std::ios::binary) << std::string(1024, 'p');
    }
};

struct OcrServer {
    ServerContext ctx;
    int port = 0;
    std::thread th;

    void start(Fixture& fx, bool audio_only = false) {
        ctx.audio_only = audio_only;
        ctx.ready = audio_only;
        OcrConfig cfg;
        cfg.models_dir = fx.models.path().string();
        ctx.ocr = std::make_shared<OcrService>(cfg, [&fx](const OcrFiles&) {
            ++fx.loads;
            return std::make_unique<FakeReader>(fx.calls, fx.fail_reads);
        });
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        ctx.opt.port = port;
        register_gate(ctx);
        register_status_routes(ctx);
        register_ocr_routes(ctx);
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        ctx.svr.wait_until_ready();
    }
    ~OcrServer() {
        ctx.svr.stop();
        if (th.joinable()) th.join();
    }
};

httplib::Result post(httplib::Client& cli, const json& body, const httplib::Headers& h = {}) {
    return cli.Post("/v1/ocr", h, body.dump(), "application/json");
}

void test_golden_answer_and_lifecycle(const std::string& data_dir, const std::string& vec_dir) {
    const json vectors = load_json(vec_dir + "/ocr_vectors.json");
    const json& golden = vectors["responses"][0];
    Fixture fx("ocr-golden");
    fx.calls = load_json(data_dir + "/" + golden["fixture"].get<std::string>() + ".json")["calls"];
    fx.install();
    OcrServer ts;
    auto now = std::chrono::steady_clock::now();
    ts.start(fx);
    ts.ctx.ocr->set_clock_for_test([&now] { return now; });
    httplib::Client cli("127.0.0.1", ts.port);

    EXPECT(!ts.ctx.ocr->loaded());
    const auto r = post(cli, {{"image", png_uri()}, {"page", golden["page"]}, {"language", "en"}});
    EXPECT(r && r->status == 200);
    json got = json::parse(r->body);
    json want = golden["body"];
    EXPECT(got["width"] == 120 && got["height"] == 170);
    got["width"] = want["width"];  // the fixture page is larger than the test image; the rest must be equal
    got["height"] = want["height"];
    EXPECT(got == want);
    EXPECT(fx.loads == 1 && ts.ctx.ocr->loaded());

    // The same model serves the next page; the page number and the default are echoed
    const auto r2 = post(cli, {{"image", png_uri()}, {"page", 7}});
    EXPECT(r2 && r2->status == 200 && json::parse(r2->body)["page"] == 7);
    const auto r3 = post(cli, {{"image", png_uri()}});
    EXPECT(r3 && r3->status == 200 && json::parse(r3->body)["page"] == 1);
    EXPECT(fx.loads == 1);

    // Idle for longer than the limit: the next request loads again
    now += std::chrono::minutes(11);
    const auto r4 = post(cli, {{"image", png_uri()}});
    EXPECT(r4 && r4->status == 200);
    EXPECT(fx.loads == 2);
    now += std::chrono::minutes(11);
    EXPECT(ts.ctx.ocr->evict_idle() && !ts.ctx.ocr->loaded());
}

void test_errors(const std::string& data_dir, const std::string& vec_dir) {
    const json vectors = load_json(vec_dir + "/ocr_vectors.json");
    Fixture fx("ocr-errors");
    fx.calls = load_json(data_dir + "/s1-04-b-en.json")["calls"];
    OcrServer ts;
    ts.start(fx);
    httplib::Client cli("127.0.0.1", ts.port);

    // No model installed: 503 with the plain message, and no load attempt
    const auto none = post(cli, {{"image", png_uri()}});
    EXPECT(none && none->status == 503);
    EXPECT(json::parse(none->body)["error"]["message"] == kNoModelMessage);
    EXPECT(json::parse(none->body)["error"]["type"] == "server_error");
    EXPECT(fx.loads == 0);
    EXPECT(vectors["errors"][0]["message"] == kNoModelMessage);

    fx.install();
    for (const json& c : vectors["bad_requests"]) {
        const auto r = post(cli, c["body"]);
        EXPECT(r && r->status == c["status"].get<int>());
        EXPECT(json::parse(r->body)["error"]["type"] == c["type"]);
    }
    for (const char* bad :
         {"not json", "[1]", R"({"image": 3})", R"({"image": "x", "page": 1.5})", R"({"image": "x", "language": 4})"}) {
        const auto r = cli.Post("/v1/ocr", std::string(bad), "application/json");
        EXPECT(r && r->status == 400);
    }
    EXPECT(fx.loads == 0);  // refused before the model is needed

    // Over the image limit: 413 (a base64 body past 20 MiB of image)
    const auto big = post(cli, {{"image", "data:image/png;base64," + std::string(size_t{28} << 20, 'A')}});
    EXPECT(big && big->status == 413);
    EXPECT(json::parse(big->body)["error"]["type"] == "invalid_request_error");

    // The model fails: 500 in the same envelope, and the next request tries again
    fx.fail_reads = true;
    const auto fail = post(cli, {{"image", png_uri()}});
    EXPECT(fail && fail->status == 500);
    EXPECT(json::parse(fail->body)["error"]["message"].get<std::string>().contains("model went away"));
}

void test_gate_and_servers_without_chat_model(const std::string& data_dir) {
    Fixture fx("ocr-gate");
    fx.calls = load_json(data_dir + "/s1-04-b-en.json")["calls"];
    fx.install();
    OcrServer ts;
    ts.ctx.opt.api_key = "test-ocr-secret-key";
    ts.start(fx, /*audio_only=*/true);  // no chat model: only the speech routes and this one
    httplib::Client cli("127.0.0.1", ts.port);
    const auto unauth = post(cli, {{"image", png_uri()}});
    EXPECT(unauth && unauth->status == 401);
    const auto ok = post(cli, {{"image", png_uri()}}, {{"Authorization", "Bearer " + ts.ctx.opt.api_key}});
    EXPECT(ok && ok->status == 200);

    // A chat server that is still loading answers the route too
    OcrServer loading;
    loading.start(fx, false);
    httplib::Client cli2("127.0.0.1", loading.port);
    EXPECT(!loading.ctx.ready);
    const auto r = post(cli2, {{"image", png_uri()}});
    EXPECT(r && r->status == 200);
}

void test_service_pieces() {
    tona::test::TempDir dir("ocr-pieces");
    EXPECT(!find_ocr_model(dir.path().string()));
    EXPECT(!find_ocr_model(""));
    Fixture fx("ocr-pieces2");
    fx.install();
    const auto files = find_ocr_model(fx.models.path().string());
    EXPECT(files.has_value());
    if (!files) return;
    EXPECT(files->text_gguf.ends_with(kOcrTextFile) && files->mmproj_gguf.ends_with(kOcrProjectorFile));
    // 24 layers x 2 KV heads x 64 x 2 x 4 bytes x 8192 positions = 192 MiB
    tona::mineru::TextHparams hp;
    hp.n_layer = 24;
    hp.n_head_kv = 2;
    hp.head_dim = 64;
    hp.n_ctx = 8192;
    EXPECT(kv_cache_bytes(hp) == 192ull << 20);
    const std::string line = ocr_memory_line(*files, kv_cache_bytes(hp));
    EXPECT(line.contains("weights 0 MiB") && line.contains("cache up to 192 MiB"));
    // A factory that fails, one that returns nothing, and the default of this build
    OcrConfig cfg;
    cfg.models_dir = fx.models.path().string();
    const tona::mineru::Rgb page{4, 4, std::vector<uint8_t>(48, 255)};
    OcrService failing(cfg, [](const OcrFiles&) -> std::unique_ptr<tona::mineru::BlockReader> {
        throw std::runtime_error("bad file");
    });
    EXPECT(tona::test::throws([&] { failing.read_page(page, nullptr); }));
    OcrService empty(cfg, [](const OcrFiles&) { return std::unique_ptr<tona::mineru::BlockReader>(); });
    EXPECT(tona::test::throws([&] { empty.read_page(page, nullptr); }));
    OcrService builtin(cfg, default_ocr_reader_factory());
    EXPECT(tona::test::throws([&] { builtin.read_page(page, nullptr); }));
    EXPECT(!builtin.loaded());
}

// The model adapter on the synthetic GGUF pair: the cache budget comes from the bound hyperparameters (2 layers,
// 2 KV heads of 16, 512 positions), and reading with a flag that is already set stops at once.
void test_model_reader_on_mini_pair() {
    tona::test::TempDir dir("ocr-mini");
    OcrFiles files{(dir.path() / "t.gguf").string(), (dir.path() / "p.gguf").string()};
    const tona::mineru::test::MiniOptions opts;
    tona::mineru::test::write_text(files.text_gguf, opts);
    tona::mineru::test::write_vision(files.mmproj_gguf, opts);
    auto reader = load_mineru_reader(files);
    EXPECT(reader->cache_bytes() == 2ull * 2 * 16 * 2 * 4 * 512);
    const tona::mineru::Rgb page{56, 56, std::vector<uint8_t>(size_t{56} * 56 * 3, 200)};
    const std::string answer = reader->read(page, "\nText Recognition:", 3);
    EXPECT(answer.size() < 64);
    std::atomic<bool> stop{true};
    reader->set_cancel(&stop);
    EXPECT(tona::test::throws([&] { reader->read(page, "\nText Recognition:", 3); }));
    reader->set_cancel(nullptr);
    EXPECT(default_ocr_reader_factory()(files)->cache_bytes() == reader->cache_bytes());  // same reader as the factory
    reader.reset();  // Windows refuses to delete a file that a loaded model still maps
    std::filesystem::remove(files.mmproj_gguf);
    EXPECT(tona::test::throws([&] { load_mineru_reader(files); }));
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::run("test_routes_ocr", [&] {
        const std::string data_dir = argc > 1 ? argv[1] : ".";
        const std::string vec_dir = argc > 2 ? argv[2] : ".";
        test_golden_answer_and_lifecycle(data_dir, vec_dir);
        test_errors(data_dir, vec_dir);
        test_gate_and_servers_without_chat_model(data_dir);
        test_service_pieces();
        test_model_reader_on_mini_pair();
    });
}
