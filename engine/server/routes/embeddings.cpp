// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// OpenAI API: POST /v1/embeddings, served when the model file is an embedding model (models/qwen3_embed)
#include <cstring>
#include <format>

#include "models/qwen3_embed/service.h"
#include "server/routes/http_util.h"
#include "server/server_context.h"

namespace tona::server {

namespace {

// Inputs of one request: a request that asks for more is refused (OpenAI allows 2048 as well)
constexpr size_t kMaxInputs = 2048;

void embeddings_error(httplib::Response& res, int status, const std::string& msg) {
    send_error(res, status, {{"error", {{"message", msg}, {"type", "invalid_request_error"}}}});
}

// "input" as texts: a string or an array of strings. Token id arrays are refused: the texts are tokenized here.
std::vector<std::string> inputs_of(const json& body) {
    const auto it = body.find("input");
    if (it == body.end()) throw std::invalid_argument("input is missing");
    if (it->is_string()) return {it->get<std::string>()};
    if (!it->is_array() || it->empty())
        throw std::invalid_argument("input must be a string or a non-empty array of strings");
    if (it->size() > kMaxInputs) throw std::invalid_argument(std::format("at most {} inputs per request", kMaxInputs));
    std::vector<std::string> out;
    for (const json& e : *it) {
        if (!e.is_string()) throw std::invalid_argument("input must hold strings; token id arrays are not supported");
        out.push_back(e.get<std::string>());
    }
    return out;
}

std::string base64_f32(const std::vector<float>& v) {
    static const char* tab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string raw(v.size() * sizeof(float), '\0');
    std::memcpy(raw.data(), v.data(), raw.size());  // little endian on every platform Tona runs on
    std::string out;
    for (size_t i = 0; i < raw.size(); i += 3) {
        const uint32_t b0 = (uint8_t)raw[i], b1 = i + 1 < raw.size() ? (uint8_t)raw[i + 1] : 0,
                       b2 = i + 2 < raw.size() ? (uint8_t)raw[i + 2] : 0;
        const uint32_t n = b0 << 16 | b1 << 8 | b2;
        out += tab[n >> 18 & 63];
        out += tab[n >> 12 & 63];
        out += i + 1 < raw.size() ? tab[n >> 6 & 63] : '=';
        out += i + 2 < raw.size() ? tab[n & 63] : '=';
    }
    return out;
}

json build_embeddings_response(const ServerContext& ctx, const ModelSlot& slot, const json& body) {
    if (body.is_discarded()) throw std::invalid_argument("invalid JSON request");
    const std::vector<std::string> texts = inputs_of(body);
    const std::string format = body.value("encoding_format", std::string("float"));
    if (format != "float" && format != "base64") throw std::invalid_argument("encoding_format must be float or base64");
    if (body.contains("dimensions") && !body["dimensions"].is_null())
        throw std::invalid_argument("dimensions is not supported: the vector has the model's width");
    const auto r = slot.embed->embed(texts);
    json data = json::array();
    for (size_t i = 0; i < r.vectors.size(); i++)
        data.push_back({{"object", "embedding"},
                        {"index", i},
                        {"embedding", format == "float" ? json(r.vectors[i]) : json(base64_f32(r.vectors[i]))}});
    return {{"object", "list"},
            {"data", std::move(data)},
            {"model", slot_model_id(ctx, slot)},
            {"usage", {{"prompt_tokens", r.tokens}, {"total_tokens", r.tokens}}}};
}

void handle(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    if (!check_app_scheduler_guard(ctx, req, res, true)) return;
    const json body = json::parse(req.body, nullptr, false);
    const auto slot = resolve_request_slot(ctx, body, res, true);
    if (!slot) return;
    auto lease = acquire_request_lease(ctx, slot, res, true);
    if (!lease) return;
    if (!slot->embed) {
        res.set_header("Retry-After", "5");
        return send_error(res, 503,
                          {{"error", {{"message", "embedding model is not loaded"}, {"type", "server_error"}}}});
    }
    try {
        res.set_content(
            build_embeddings_response(ctx, *slot, body).dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json");
    } catch (const json::exception& e) {
        embeddings_error(res, 400, std::string("invalid JSON request: ") + e.what());
    } catch (const std::invalid_argument& e) {
        embeddings_error(res, 400, e.what());
    }
}

}  // namespace

void register_embeddings_routes(ServerContext& ctx) {
    register_json_post(ctx, "/v1/embeddings", true,
                       [&ctx](const httplib::Request& req, httplib::Response& res) { handle(ctx, req, res); });
}

}  // namespace tona::server
