// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// libFuzzer: requests of both APIs → Request → rendered chat, and model output → OutputParser.
// The first byte picks the path. Errors as std::exception are allowed (the server answers 400), anything else
// (crash, ASan, UBSan, other exceptions) is a finding. Build and run: scripts/fuzz.sh
#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

#include "base/json_safe.h"
#include "models/chat/chat.h"
#include "models/chat/chat_format.h"
#include "server/api.h"
#include "server/api_internal.h"

using tona::server::json;

static bool utf8_valid(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (n == 0 || i + n > s.size()) return false;
        for (size_t k = 1; k < n; ++k)
            if ((static_cast<uint8_t>(s[i + k]) & 0xC0) != 0x80) return false;
        i += n;
    }
    return true;
}

// Feeds s in pieces. Pieces that end on a code point boundary must come out as whole UTF-8 sequences, which the
// server forwards to clients as they are.
static void stream_output(tona::server::OutputParser& p, const std::string& s, size_t step) {
    const bool whole = utf8_valid(s);
    auto check = [&](const std::vector<tona::server::OutputParser::Event>& events) {
        for (const auto& e : events)
            if (whole && e.kind != tona::server::OutputParser::Event::tool_call && !utf8_valid(e.delta))
                __builtin_trap();
    };
    for (size_t i = 0; i < s.size();) {
        size_t n = std::min(step, s.size() - i);
        while (whole && i + n < s.size() && (static_cast<uint8_t>(s[i + n]) & 0xC0) == 0x80) ++n;
        check(p.feed(s.substr(i, n)));
        i += n;
    }
    check(p.finish());
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 1) return 0;
    static constexpr std::array<tona::ChatFamily, 8> kFamilies = {
        tona::ChatFamily::Qwen3Coder, tona::ChatFamily::Qwen35,        tona::ChatFamily::Qwen4,
        tona::ChatFamily::Nemotron,   tona::ChatFamily::Inkling,       tona::ChatFamily::Kolibri,
        tona::ChatFamily::Mistral3,   tona::ChatFamily::GraniteDocling};
    const tona::server::ChatFormat& fmt = tona::server::chat_format(kFamilies[(data[0] >> 2) % kFamilies.size()]);
    const int mode = data[0] & 3;
    const std::string s(reinterpret_cast<const char*>(data + 1), size - 1);
    if (mode < 2) {
        json j;
        try {
            j = tona::safe_json_parse_or_throw<json>(s);
        } catch (const std::exception&) {
            return 0;
        }
        try {
            (void)tona::server::ignored_fields_of(j, mode != 0);  // reads any body: names the fields, throws nothing
            const auto q = mode == 0 ? tona::server::from_anthropic(j, true) : tona::server::from_openai(j, false);
            tona::server::check_logit_bias(q, 4096);  // may throw: the server answers 400
            const auto pieces = fmt.render_pieces(q.msgs, q.tools, q.thinking, q.effort);
            std::string a;
            for (const auto& p : pieces) a += p.text;
            if (a != tona::server::render_chat(fmt, q.msgs, q.tools, q.thinking, q.effort)) __builtin_trap();
            (void)tona::server::request_pieces(fmt, q);
            const auto p = fmt.make_parser(q.thinking, q.tools);
            tona::server::prime(*p, q, &fmt);
        } catch (const std::exception&) {
            return 0;  // allowed: the server answers 400
        }
        return 0;
    }
    // Model output in pieces (streaming): step size from the second byte, tools from a fixed schema
    static const json tools = json::parse(R"([{"type": "function", "function": {"name": "f", "parameters":
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": ["array"]}}}}}])");
    const size_t step = s.empty() ? 1 : 1 + (uint8_t)s[0] % 17;
    const auto p = fmt.make_parser(mode == 2, tools);
    try {
        stream_output(*p, s, step);
    } catch (const std::exception&) {
        __builtin_trap();  // the parser must not throw: the server catches nothing there
    }
    return 0;
}
