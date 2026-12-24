// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// POST /v1/ocr: {"image": "data:image/png;base64,...", "page": 1, "language": "de"} to the blocks and the Markdown of
// the page. Contract: data/contracts/schemas/ocr.schema.json.
#include "server/ocr/routes_ocr.h"

#include <cstdlib>
#include <string>

#include "base/env.h"
#include "base/progress.h"
#include "media/image/image_decode.h"
#include "server/ocr/card_host.h"
#include "server/ocr/mineru_reader.h"
#include "server/ocr/ocr_service.h"
#include "server/ocr/standalone_host.h"

namespace tona::server {

namespace {

constexpr const char* kModelName = "mineru-2.5-pro";

void ocr_error(httplib::Response& res, int status, const std::string& message) {
    const char* type = status >= 500 ? "server_error" : "invalid_request_error";
    send_error(res, status, {{"error", {{"message", message}, {"type", type}}}});
}

struct OcrRequest {
    std::string image;
    int page = 1;
};

// Validates the body; sends the 400 and returns false when it is not usable
bool parse_request(const std::string& body, OcrRequest& out, httplib::Response& res) {
    const json j = json::parse(body, nullptr, false);
    if (!j.is_object()) {
        ocr_error(res, 400, "The body must be a JSON object.");
        return false;
    }
    if (!j.contains("image") || !j["image"].is_string()) {
        ocr_error(res, 400, "image is required: a data URI such as data:image/png;base64,...");
        return false;
    }
    out.image = j["image"].get<std::string>();
    if (j.contains("page")) {
        if (!j["page"].is_number_integer() || j["page"].get<long long>() < 1 ||
            j["page"].get<long long>() > 1'000'000) {
            ocr_error(res, 400, "page must be a whole number of at least 1.");
            return false;
        }
        out.page = j["page"].get<int>();
    }
    if (j.contains("language") && !j["language"].is_string()) {
        ocr_error(res, 400, "language must be a string such as de or en.");
        return false;
    }
    return true;
}

bool is_limit_error(const std::string& what) { return what.contains("limit"); }

// The decoded page, or false after sending 413 (over a limit) or 400 (not a readable image)
bool decode_page(const std::string& data_uri, mineru::Rgb& page, httplib::Response& res) {
    try {
        const tona::vision::DecodeLimits lim;
        const std::vector<uint8_t> bytes = tona::vision::data_uri_bytes(data_uri, lim.max_bytes);
        tona::vision::Image img = tona::vision::decode_image(bytes.data(), bytes.size(), lim);
        page = mineru::Rgb{img.w, img.h, std::move(img.rgb)};
        return true;
    } catch (const std::invalid_argument& e) {
        if (is_limit_error(e.what())) {
            ocr_error(res, 413, std::string("The image is too large: ") + e.what() + ".");
        } else {
            ocr_error(res, 400, std::string("The image could not be read: ") + e.what() + ".");
        }
        return false;
    }
}

json block_json(const mineru::Block& b) {
    return {{"type", b.type},
            {"bbox", {b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]}},
            {"angle", b.angle < 0 ? 0 : b.angle},
            {"content", b.has_content ? b.content : std::string()},
            {"merge_prev", b.merge_prev}};
}

json reading_json(const mineru::PageReading& r, int page) {
    json blocks = json::array();
    for (const mineru::Block& b : r.blocks) blocks.push_back(block_json(b));
    return {{"model", kModelName}, {"page", page},           {"width", r.width},
            {"height", r.height},  {"markdown", r.markdown}, {"blocks", std::move(blocks)}};
}

// Seconds left of the running load phase from its own rate (a lower bound: the phases after it are not counted); < 0
// when no phase with a known total runs
double load_remaining_ms() {
    const auto phases = progress::phases();
    for (auto it = phases.rbegin(); it != phases.rend(); ++it) {
        if (it->t1 >= 0 || it->total <= 0 || it->done <= 0) continue;
        const double elapsed = progress::now() - it->t0;
        return elapsed * (it->total - it->done) / it->done * 1000.0;
    }
    return -1;
}

// A chat model loads in any slot of the pool
LoadProbe pool_load_probe(ModelPool& pool) {
    return [&pool] {
        LoadInfo info;
        for (const auto& slot : pool.all()) {
            if (slot && slot->lifecycle && slot->lifecycle->state() == ModelState::Loading) info.loading = true;
        }
        if (info.loading) info.remaining_ms = load_remaining_ms();
        return info;
    };
}

void handle_ocr(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    OcrRequest q;
    if (!parse_request(req.body, q, res)) return;
    const std::shared_ptr<OcrService> svc = ctx.ocr;
    // The 503 comes before the decoding, so a server without the model answers at once
    if (!svc || !svc->installed()) {
        return ocr_error(
            res, 503, "No model for reading documents is installed. Run tona setup and tick Read scanned documents.");
    }
    mineru::Rgb page;
    if (!decode_page(q.image, page, res)) return;
    try {
        svc->evict_idle();
        const mineru::PageReading r = svc->read_page(page, &ctx.ocr_stop);
        res.set_content(reading_json(r, q.page).dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
    } catch (const OcrError& e) {
        ocr_error(res, e.status, e.what());
    } catch (const mineru::Cancelled&) {
        ocr_error(res, 503, "The server is stopping.");
    }
}

}  // namespace

void register_ocr_routes(ServerContext& ctx) {
    if (!ctx.ocr) {
        std::string dir = ctx.opt.models_dir;
        if (dir.empty()) {
            if (const char* env_dir = tona::env::text("TONA_MODELS_DIR"); env_dir && *env_dir) dir = env_dir;
        }
        OcrConfig cfg;
        cfg.models_dir = dir;
        // The card comes from the engine of the chat model when one runs, else the reader takes what is free
        const OcrReaderFactory factory = [&ctx](const OcrFiles& files) {
            const auto slot = ctx.active();
            const LoadProbe probe = pool_load_probe(ctx.pool);
            return load_mineru_reader(files, slot ? make_engine_card_host(slot, reader_room(), probe, &ctx.ocr_stop)
                                                  : make_standalone_card_host(reader_room(), probe, &ctx.ocr_stop));
        };
        ctx.ocr = std::make_shared<OcrService>(std::move(cfg), factory);
    }
    register_json_post(ctx, "/v1/ocr", true,
                       [&ctx](const httplib::Request& req, httplib::Response& res) { handle_ocr(ctx, req, res); });
}

}  // namespace tona::server
