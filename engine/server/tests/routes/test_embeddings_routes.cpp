// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for POST /v1/embeddings and embedding-mode /health, /status, /v1/models, auth, and lifecycle.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "models/qwen3_embed/service.h"
#include "server/server_context.h"
#include "testing/qwen3_embed_fixture.h"
#include "testing/test_support.h"

namespace {

using namespace tona::server;

struct EmbedServer {
    ServerContext ctx;
    int port = 0;
    std::thread th;

    void start() {
        ctx.embedding = true;
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        ctx.opt.port = port;
        register_gate(ctx);
        register_status_routes(ctx);
        register_embeddings_routes(ctx);
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        ctx.svr.wait_until_ready();
    }

    ~EmbedServer() {
        ctx.svr.stop();
        if (th.joinable()) th.join();
    }
};

std::vector<uint8_t> decode_b64(const std::string& s) {
    static const std::string kAlpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<uint8_t> out;
    int val = 0, valb = -8;
    for (unsigned char c : s) {
        if (c == '=') break;
        const size_t pos = kAlpha.find((char)c);
        if (pos == std::string::npos) continue;
        val = (val << 6) + (int)pos;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

// error.<key> of a JSON error body; empty when the body has no such string
std::string error_field(const std::string& body, const char* key) {
    const json j = json::parse(body, nullptr, false);
    if (!j.is_object() || !j.contains("error") || !j["error"].is_object()) return {};
    const json& e = j["error"];
    return e.contains(key) && e[key].is_string() ? e[key].get<std::string>() : std::string();
}

// The 401 of the gate has the shape of the route's API family: OpenAI clients read error.message and error.code
void test_wrong_key_error_follows_the_api_family() {
    EmbedServer srv;
    srv.ctx.opt.api_key = "test-embed-secret-key";
    srv.start();
    httplib::Client cli("127.0.0.1", srv.port);
    auto r_unauth = cli.Post("/v1/embeddings", R"({"input":"hi"})", "application/json");
    EXPECT(r_unauth && r_unauth->status == 401);
    const json openai_401 = json::parse(r_unauth ? r_unauth->body : "", nullptr, false);
    EXPECT(openai_401.is_object() && !openai_401.contains("type"));
    const std::string body_401 = r_unauth ? r_unauth->body : "";
    EXPECT(error_field(body_401, "code") == "invalid_api_key");
    EXPECT(error_field(body_401, "type") == "invalid_request_error");
    EXPECT(error_field(body_401, "message").contains("tona api"));
    const httplib::Headers wrong = {{"Authorization", "Bearer wrong-key-of-the-same-size"}};
    for (const char* path : {"/v1/chat/completions", "/v1/audio/transcriptions"}) {
        auto r = cli.Post(path, wrong, "{}", "application/json");
        EXPECT(r && r->status == 401);
        EXPECT(r && error_field(r->body, "code") == "invalid_api_key");
    }
    auto r_models_401 = cli.Get("/v1/models", wrong);
    EXPECT(r_models_401 && r_models_401->status == 401);
    EXPECT(r_models_401 && error_field(r_models_401->body, "code") == "invalid_api_key");
    // Anthropic clients keep their shape: on their own routes, and on the shared /v1/models by their version header
    const auto is_anthropic_401 = [](const httplib::Result& r) {
        if (!r || r->status != 401) return false;
        const json body = json::parse(r->body, nullptr, false);
        return body.is_object() && body.value("type", "") == "error" &&
               error_field(r->body, "type") == "authentication_error";
    };
    EXPECT(is_anthropic_401(cli.Post("/v1/messages", wrong, "{}", "application/json")));
    EXPECT(is_anthropic_401(cli.Post("/v1/messages/count_tokens", wrong, "{}", "application/json")));
    EXPECT(is_anthropic_401(
        cli.Get("/v1/models", httplib::Headers{{"x-api-key", "wrong"}, {"anthropic-version", "2023-06-01"}})));
    EXPECT(is_anthropic_401(cli.Post("/admin/load", wrong, "{}", "application/json")));
}

void test_embeddings_happy_path_and_errors() {
    tona::test::TempDir dir("embeddings_routes");
    const std::string path = tona::test::embed::write_tiny_qwen3_embed(dir);

    EmbedServer srv;
    srv.ctx.opt.api_key = "test-embed-secret-key";
    srv.ctx.active()->embed = std::make_unique<tona::qwen3_embed::EmbeddingService>(path, "cpu");
    srv.ctx.pool.set_default_identity("qwen3-embed-tiny", "Qwen3 Embedding Tiny");
    srv.ctx.ready = true;
    srv.start();

    httplib::Client cli("127.0.0.1", srv.port);
    const httplib::Headers auth = {{"Authorization", "Bearer test-embed-secret-key"}};

    // Auth gate still enforced on /v1/embeddings
    auto r_unauth = cli.Post("/v1/embeddings", R"({"input":"hi"})", "application/json");
    EXPECT(r_unauth && r_unauth->status == 401);

    // /health, /status, /v1/models reflect embedding mode without chat engine
    auto r_health = cli.Get("/health");
    EXPECT(r_health && r_health->status == 200);
    EXPECT(json::parse(r_health->body)["n_ctx"] == tona::qwen3_embed::kMaxSeqTokens);

    auto r_models = cli.Get("/v1/models", auth);
    EXPECT(r_models && r_models->status == 200);
    const json mdl = json::parse(r_models->body)["data"][0];
    EXPECT(mdl["id"] == "qwen3-embed-tiny");
    EXPECT(mdl["meta"]["n_ctx"] == tona::qwen3_embed::kMaxSeqTokens);
    EXPECT(mdl["architecture"]["output_modalities"][0] == "embedding");

    // Single string and batch float embeddings
    auto r_single =
        cli.Post("/v1/embeddings", auth, R"({"model":"qwen3-embed-tiny","input":"hello"})", "application/json");
    EXPECT(r_single && r_single->status == 200);
    const json single_j = json::parse(r_single->body);
    EXPECT(single_j["object"] == "list" && single_j["model"] == "qwen3-embed-tiny");
    EXPECT(single_j["data"].size() == 1 && single_j["data"][0]["embedding"].size() == tona::test::embed::kD);
    EXPECT(single_j["usage"]["prompt_tokens"].get<int>() > 0);

    auto r_batch = cli.Post("/v1/embeddings", auth, R"({"input":["hello","world"]})", "application/json");
    EXPECT(r_batch && r_batch->status == 200);
    const json batch_j = json::parse(r_batch->body);
    EXPECT(batch_j["data"].size() == 2 && batch_j["data"][1]["index"] == 1);

    // base64 encoding_format matches float vector bytes
    auto r_b64 =
        cli.Post("/v1/embeddings", auth, R"({"input":"hello","encoding_format":"base64"})", "application/json");
    EXPECT(r_b64 && r_b64->status == 200);
    const auto raw = decode_b64(json::parse(r_b64->body)["data"][0]["embedding"].get<std::string>());
    EXPECT(raw.size() == tona::test::embed::kD * sizeof(float));
    std::vector<float> got(tona::test::embed::kD);
    std::memcpy(got.data(), raw.data(), raw.size());
    const auto want = single_j["data"][0]["embedding"].get<std::vector<float>>();
    for (size_t i = 0; i < got.size(); i++) EXPECT(std::fabs(got[i] - want[i]) < 1e-6f);

    // Validation errors -> 400
    for (const char* bad : {
             "{not json",
             "{}",
             R"({"input":[]})",
             R"({"input":[1,2]})",
             R"({"input":"hi","encoding_format":"int8"})",
             R"({"input":"hi","dimensions":128})",
         }) {
        auto r = cli.Post("/v1/embeddings", auth, bad, "application/json");
        EXPECT(r && r->status == 400);
    }

    // Over kMaxInputs (2049 strings) -> 400
    json big = json::array();
    for (int i = 0; i < 2049; i++) big.push_back("a");
    auto r_big = cli.Post("/v1/embeddings", auth, json({{"input", big}}).dump(), "application/json");
    EXPECT(r_big && r_big->status == 400);
}

void test_embeddings_lifecycle_and_pool() {
    tona::test::TempDir dir("embeddings_lifecycle");
    const std::string path = tona::test::embed::write_tiny_qwen3_embed(dir);

    std::atomic<int> loads{0};
    EmbedServer srv;
    srv.ctx.opt.lazy_load = true;
    LifecycleConfig cfg;
    cfg.lazy_load = true;
    srv.ctx.active()->lifecycle = std::make_unique<ModelLifecycle>(
        cfg,
        [&] {
            loads++;
            srv.ctx.active()->embed = std::make_unique<tona::qwen3_embed::EmbeddingService>(path, "cpu");
            srv.ctx.ready = true;
        },
        [&] {
            srv.ctx.ready = false;
            srv.ctx.active()->reset_runtime();
        });
    srv.start();

    httplib::Client cli("127.0.0.1", srv.port);
    // Triggers lazy-load on first /v1/embeddings request
    auto r_ok = cli.Post("/v1/embeddings", R"({"input":"lazy"})", "application/json");
    EXPECT(loads == 1 && r_ok && r_ok->status == 200);

    // Multi-model pool returns 404 for unknown model ID
    srv.ctx.pool.set_default_identity("embed-a", "Embed A");
    srv.ctx.pool.add("embed-b");
    auto r_404 = cli.Post("/v1/embeddings", R"({"model":"missing","input":"hi"})", "application/json");
    EXPECT(r_404 && r_404->status == 404);

    // Slot with null embed returns 503
    auto r_503 = cli.Post("/v1/embeddings", R"({"model":"embed-b","input":"hi"})", "application/json");
    EXPECT(r_503 && r_503->status == 503);

    // App request while coding agent is active returns OpenAI nested 409 envelope + X-Tona-Error-Code header
    {
        auto cg = srv.ctx.coding.enter("coder-iq1_m", "repo-x");
        const httplib::Headers app_h = {{"X-Tona-Client", "app"}};
        auto r_409 = cli.Post("/v1/embeddings", app_h, R"({"input":"hi"})", "application/json");
        EXPECT(r_409 && r_409->status == 409 && r_409->get_header_value("X-Tona-Error-Code") == "coding_active");
        const json ej = json::parse(r_409->body);
        EXPECT(ej["error"]["type"] == "conflict_error" && ej["error"]["code"] == "coding_active" &&
               ej["error"]["details"]["coding_active"] == true && ej["error"]["details"]["coding_project"] == "repo-x");
    }
}

void test_health_omits_coding_project_on_unauth_non_loopback() {
    EmbedServer srv;
    srv.ctx.opt.host = "0.0.0.0";
    srv.ctx.opt.api_key = "health-auth-key-0123456789";
    srv.ctx.ready = true;
    srv.start();

    auto guard = srv.ctx.coding.enter("coder-iq1_m", "secret-workspace");
    httplib::Client cli("127.0.0.1", srv.port);

    // Unauthenticated /health on a non-loopback bind must not leak coding_project or coding_active
    auto unauth = cli.Get("/health");
    EXPECT(unauth && unauth->status == 200);
    const json uj = json::parse(unauth->body);
    EXPECT(uj["status"] == "ok" && !uj.contains("coding_project") && !uj.contains("coding_active"));

    // Wrong API key on /health also omits coding_project
    auto bad_auth = cli.Get("/health", httplib::Headers{{"x-api-key", "wrong-key-0000000000000000"}});
    EXPECT(bad_auth && bad_auth->status == 200 && !json::parse(bad_auth->body).contains("coding_project"));

    // Valid API key on /health includes coding_project
    auto authed = cli.Get("/health", httplib::Headers{{"x-api-key", srv.ctx.opt.api_key}});
    EXPECT(authed && authed->status == 200);
    const json aj = json::parse(authed->body);
    EXPECT(aj["coding_active"] == true && aj["coding_project"] == "secret-workspace");
}

}  // namespace

int main() {
    return tona::test::run("embeddings_routes", [] {
        test_wrong_key_error_follows_the_api_family();
        test_embeddings_happy_path_and_errors();
        test_embeddings_lifecycle_and_pool();
        test_health_omits_coding_project_on_unauth_non_loopback();
    });
}
