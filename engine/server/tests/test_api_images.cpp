// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image parts of both APIs: OpenAI image_url, Anthropic image blocks (also inside tool_result), refusals and the marks
// that request_pieces turns into image pieces.
#include <string>

#include "server/api.h"
#include "testing/test_support.h"

using tona::server::json;
using tona::server::Request;

namespace {

const std::string& png_b64() {
    static const std::string s =
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAHUlEQVR42mP4z8DA8J+BgeE/E7eI3IlTp/7/"
        "ZwAAP5UHl1D+oB4AAAAASUVORK5CYII=";
    return s;
}

const tona::server::ChatFormat& fmt() { return tona::server::chat_format(tona::ChatFamily::Qwen3Coder); }

json openai_image(const std::string& url, const char* detail = nullptr) {
    json u = {{"url", url}};
    if (detail) u["detail"] = detail;
    return {{"type", "image_url"}, {"image_url", u}};
}

json anthropic_image(const std::string& data) {
    return {{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", "image/png"}, {"data", data}}}};
}

std::string error_of(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

void test_openai() {
    json body = {{"messages",
                  {{{"role", "user"},
                    {"content", json::array({{{"type", "text"}, {"text", "What is this?"}},
                                             openai_image("data:image/png;base64," + png_b64(), "low")})}}}}};
    const Request q = tona::server::from_openai(body, false);
    EXPECT(q.images.size() == 1 && q.images[0].img->w == 3 && q.images[0].img->h == 2 && q.images[0].max_tokens == 256);
    EXPECT(q.msgs.size() == 1 && q.msgs[0].content == "What is this?" + tona::server::image_mark(0));
    // an image joins its neighbours directly, as in the chat template
    body["messages"][0]["content"] =
        json::array({openai_image("data:image/png;base64," + png_b64()), {{"type", "text"}, {"text", "Describe."}}});
    const Request r = tona::server::from_openai(body, false);
    EXPECT(r.msgs[0].content == tona::server::image_mark(0) + "Describe." && r.images[0].max_tokens == 0);
}

void test_openai_refusals() {
    auto with = [](const json& part) {
        return json{{"messages", {{{"role", "user"}, {"content", json::array({part})}}}}};
    };
    const auto url =
        error_of([&] { tona::server::from_openai(with(openai_image("https://example.invalid/a.png")), false); });
    EXPECT(url.contains("not fetched"));
    EXPECT(!error_of([&] { tona::server::from_openai(with(openai_image("file:///etc/passwd")), false); }).empty());
    EXPECT(
        !error_of([&] { tona::server::from_openai(with(openai_image("data:image/png;base64,AAAA")), false); }).empty());
    json many = json::array();
    for (int i = 0; i < 11; i++) many.push_back(openai_image("data:image/png;base64," + png_b64()));
    const auto too_many = error_of(
        [&] { tona::server::from_openai(json{{"messages", {{{"role", "user"}, {"content", many}}}}}, false); });
    EXPECT(too_many.contains("too many images"));
}

void test_anthropic() {
    json body = {{"max_tokens", 64},
                 {"messages",
                  {{{"role", "user"},
                    {"content", json::array({{{"type", "text"}, {"text", "Look"}}, anthropic_image(png_b64())})}}}}};
    const Request q = tona::server::from_anthropic(body, false);
    EXPECT(q.images.size() == 1 && q.msgs.size() == 1 && q.msgs[0].content == "Look" + tona::server::image_mark(0));
    // a screenshot returned by a tool (Claude Code's Read tool)
    json tool = {{"max_tokens", 64},
                 {"messages",
                  {{{"role", "assistant"},
                    {"content",
                     json::array({{{"type", "tool_use"}, {"id", "t1"}, {"name", "read"}, {"input", json::object()}}})}},
                   {{"role", "user"},
                    {"content", json::array({{{"type", "tool_result"},
                                              {"tool_use_id", "t1"},
                                              {"content", json::array({anthropic_image(png_b64()),
                                                                       {{"type", "text"}, {"text", "ok"}}})}}})}}}}};
    const Request t = tona::server::from_anthropic(tool, false);
    EXPECT(t.images.size() == 1);
    bool found = false;
    for (const auto& m : t.msgs) found |= m.role == "tool" && m.content == tona::server::image_mark(0) + "ok";
    EXPECT(found);
    json url = body;
    url["messages"][0]["content"][1] = {{"type", "image"},
                                        {"source", {{"type", "url"}, {"url", "https://example.invalid/x.png"}}}};
    EXPECT(error_of([&] { tona::server::from_anthropic(url, false); }).contains("not fetched"));
    // Oversized base64 payload (> 20 MiB decoded) is rejected before decoding
    std::string big_b64;
    big_b64.assign(29000000, 'A');
    json big = body;
    big["messages"][0]["content"][1] = {
        {"type", "image"}, {"source", {{"type", "base64"}, {"media_type", "image/png"}, {"data", std::move(big_b64)}}}};
    EXPECT(error_of([&] { tona::server::from_anthropic(big, false); }).contains("20 MB"));
}

void test_text_without_sink() {
    EXPECT(tona::server::text_of(json::parse(
               R"([{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}])")) ==
           "a\n[image omitted]\nb");
}

void test_pieces() {
    json body = {{"messages",
                  {{{"role", "user"},
                    {"content", json::array({{{"type", "text"}, {"text", "A"}},
                                             openai_image("data:image/png;base64," + png_b64()),
                                             {{"type", "text"}, {"text", "B"}}})}}}}};
    const Request q = tona::server::from_openai(body, false);
    const auto pieces = tona::server::request_pieces(fmt(), q);
    int images = 0;
    std::string text;
    for (const auto& p : pieces) {
        if (p.image >= 0) images++, EXPECT(p.image == 0 && p.text.empty() && p.content);
        text += p.text;
    }
    EXPECT(images == 1 && text.contains('A') && text.contains('B'));
    size_t at = 0;
    while (at < pieces.size() && pieces[at].image < 0) at++;
    EXPECT(at > 0 && at + 1 < pieces.size() && pieces[at - 1].text.ends_with('A') &&
           pieces[at + 1].text.starts_with('B'));
    EXPECT(!text.contains('\x1f'));
    // a mark that names no image of the request is plain text, and text-only requests are not scanned at all
    Request none;
    none.msgs = {{"user",
                  "x\x1f"
                  "7\x1f"
                  "y",
                  "",
                  {}}};
    std::string all;
    for (const auto& p : tona::server::request_pieces(fmt(), none)) all += p.text, EXPECT(p.image < 0);
    EXPECT(
        all.contains("x\x1f"
                     "7\x1f"
                     "y"));
    none.images = q.images;  // one image: index 7 is out of range, stays text
    for (const auto& p : tona::server::request_pieces(fmt(), none)) EXPECT(p.image < 0);
}

}  // namespace

int main() {
    return tona::test::run("api_images", [] {
        test_openai();
        test_openai_refusals();
        test_anthropic();
        test_text_without_sink();
        test_pieces();
    });
}
