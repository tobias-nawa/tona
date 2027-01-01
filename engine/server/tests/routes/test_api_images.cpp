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

void test_literal_mark_escaping_openai() {
    const std::string mark = tona::server::image_mark(0);
    const std::string doubled = std::string("\x1f\x1f") + "0\x1f\x1f";
    const json body = {{"messages",
                        {{{"role", "system"}, {"content", "sys " + mark}},
                         {{"role", "user"},
                          {"content", json::array({{{"type", "text"}, {"text", "before " + mark + " edge\x1f"}},
                                                   openai_image("data:image/png;base64," + png_b64()),
                                                   {{"type", "text"}, {"text", "0\x1f after " + doubled}}})}},
                         {{"role", "assistant"}, {"content", "ans " + mark}, {"reasoning_content", "think " + mark}},
                         {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "tool " + mark}},
                         {{"role", "user"}, {"content", "tail " + mark}}}}};
    const Request q = tona::server::from_openai(body, false);
    EXPECT(q.images.size() == 1);
    for (const auto fam : {tona::ChatFamily::Qwen3Coder, tona::ChatFamily::Mistral3}) {
        const auto pieces = tona::server::request_pieces(tona::server::chat_format(fam), q);
        int images = 0;
        std::string text;
        for (const auto& p : pieces) {
            if (p.image >= 0) images++, EXPECT(p.image == 0);
            text += p.text;
        }
        EXPECT(images == 1);
        EXPECT(text.contains("sys " + mark));
        EXPECT(text.contains("before " + mark + " edge\x1f"));
        EXPECT(text.contains("0\x1f after " + doubled));
        EXPECT(text.contains("ans " + mark));
        EXPECT(text.contains("tool " + mark));
        EXPECT(text.contains("tail " + mark));
    }
    // Text-only request (no images) preserves literal U+001F in messages and prefill verbatim.
    const Request text_only = tona::server::from_openai(
        json{{"messages",
              {{{"role", "user"}, {"content", "plain " + mark}}, {{"role", "assistant"}, {"content", "pre " + mark}}}}},
        false);
    EXPECT(text_only.images.empty() && text_only.msgs[0].content == "plain " + mark &&
           text_only.prefill == "pre " + mark);
}

void test_literal_mark_escaping_anthropic() {
    const std::string mark = tona::server::image_mark(0);
    const json body = {
        {"max_tokens", 64},
        {"system", "sys " + mark},
        {"messages",
         {{{"role", "user"}, {"content", "str " + mark}},
          {{"role", "assistant"},
           {"content",
            json::array({{{"type", "thinking"}, {"thinking", "th " + mark}},
                         {{"type", "text"}, {"text", "asst " + mark}},
                         {{"type", "tool_use"}, {"id", "t1"}, {"name", "read"}, {"input", json::object()}}})}},
          {{"role", "user"},
           {"content", json::array({{{"type", "tool_result"},
                                     {"tool_use_id", "t1"},
                                     {"content", json::array({{{"type", "text"}, {"text", "tr " + mark}},
                                                              anthropic_image(png_b64())})}},
                                    {{"type", "text"}, {"text", "line1\x1f"}},
                                    {{"type", "text"}, {"text", "line2 " + mark}}})}},
          {{"role", "assistant"}, {"content", "prefill " + mark}}}}};
    const Request q = tona::server::from_anthropic(body, false);
    EXPECT(q.images.size() == 1);
    EXPECT(q.prefill == "prefill " + mark);
    const auto pieces = tona::server::request_pieces(fmt(), q);
    int images = 0;
    std::string text;
    for (const auto& p : pieces) {
        if (p.image >= 0) images++, EXPECT(p.image == 0);
        text += p.text;
    }
    EXPECT(images == 1);
    EXPECT(text.contains("sys " + mark) && text.contains("str " + mark) && text.contains("asst " + mark));
    EXPECT(text.contains("tr " + mark) && text.contains("line1\x1f\nline2 " + mark));
    EXPECT(text.contains("prefill " + mark));
}

void test_repeated_mark_amplification_blocked() {
    const std::string mark = tona::server::image_mark(0);
    std::string flood;
    flood.reserve(mark.size() * 5000);
    for (int i = 0; i < 5000; i++) flood += mark;

    const Request oai = tona::server::from_openai(
        json{{"messages",
              {{{"role", "user"},
                {"content", json::array({{{"type", "text"}, {"text", flood}},
                                         openai_image("data:image/png;base64," + png_b64())})}}}}},
        false);
    int oai_imgs = 0;
    std::string oai_text;
    for (const auto& p : tona::server::request_pieces(fmt(), oai)) {
        if (p.image >= 0) oai_imgs++;
        oai_text += p.text;
    }
    EXPECT(oai_imgs == 1 && oai_text.contains(flood));

    const Request ant = tona::server::from_anthropic(
        json{{"max_tokens", 64},
             {"messages",
              {{{"role", "user"},
                {"content", json::array({{{"type", "text"}, {"text", flood}}, anthropic_image(png_b64())})}}}}},
        false);
    int ant_imgs = 0;
    for (const auto& p : tona::server::request_pieces(fmt(), ant))
        if (p.image >= 0) ant_imgs++;
    EXPECT(ant_imgs == 1);

    // Even if a Request is constructed directly with raw unescaped marks, each image index emits at most once.
    Request raw;
    raw.images = oai.images;
    raw.msgs = {{"user", flood, "", {}}};
    int raw_imgs = 0;
    for (const auto& p : tona::server::request_pieces(fmt(), raw))
        if (p.image >= 0) raw_imgs++;
    EXPECT(raw_imgs == 1);
}

void verify_single_image_between(const std::vector<tona::server::ChatPiece>& pieces, std::string_view before_tag,
                                 std::string_view after_tag) {
    int images = 0;
    size_t img_idx = 0;
    for (size_t i = 0; i < pieces.size(); i++) {
        if (pieces[i].image >= 0) {
            images++;
            img_idx = i;
            EXPECT(pieces[i].image == 0 && pieces[i].text.empty() && pieces[i].content && pieces[i].allow_images);
        }
    }
    EXPECT(images == 1);
    std::string prefix, suffix;
    for (size_t i = 0; i < img_idx; i++) prefix += pieces[i].text;
    for (size_t i = img_idx + 1; i < pieces.size(); i++) suffix += pieces[i].text;
    EXPECT(prefix.ends_with(before_tag));
    EXPECT(suffix.starts_with(after_tag));
}

void test_tool_marks_openai_all_families() {
    const std::string mark = tona::server::image_mark(0);
    const std::string doubled = std::string("\x1f\x1f") + "0\x1f\x1f";
    const std::string payload = "lit_" + mark + "_" + doubled;
    const json tools = json::array(
        {{{"type", "function"},
          {"function",
           {{"name", "fn_" + payload},
            {"description", "desc_" + payload},
            {"parameters",
             {{"type", "object"},
              {"properties", {{"arg_" + payload, {{"type", "string"}, {"description", "pdesc_" + payload}}}}}}}}}}});
    const json call_args = {{"arg_" + payload, "val_" + payload}};
    const json body = {
        {"tools", tools},
        {"messages",
         {{{"role", "system"}, {"content", "sys_" + payload}},
          {{"role", "user"}, {"content", "first_" + payload}},
          {{"role", "assistant"},
           {"content", "asst_" + payload},
           {"reasoning_content", "think_" + payload},
           {"tool_calls", json::array({{{"id", "c1"},
                                        {"type", "function"},
                                        {"function", {{"name", "fn_" + payload}, {"arguments", call_args.dump()}}}}})}},
          {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "res_" + payload}},
          {{"role", "user"},
           {"content", json::array({{{"type", "text"}, {"text", "before_img_"}},
                                    openai_image("data:image/png;base64," + png_b64()),
                                    {{"type", "text"}, {"text", "_after_img"}}})}}}}};

    const Request q = tona::server::from_openai(body, true);
    EXPECT(q.images.size() == 1);
    const std::string json_payload = tona::server::to_compact_json(json(payload), false);
    const std::string json_inner = json_payload.substr(1, json_payload.size() - 2);
    for (const tona::ChatFamily fam :
         {tona::ChatFamily::Qwen3Coder, tona::ChatFamily::Qwen4, tona::ChatFamily::Nemotron, tona::ChatFamily::Mistral3,
          tona::ChatFamily::Kolibri, tona::ChatFamily::Inkling}) {
        const auto pieces = tona::server::request_pieces(tona::server::chat_format(fam), q);
        if (fam == tona::ChatFamily::Inkling) {
            verify_single_image_between(pieces, "before_img_<|end_message|><|message_user|><|content_image|>",
                                        "<|end_message|><|message_user|><|content_text|>_after_img");
        } else {
            verify_single_image_between(pieces, "before_img_", "_after_img");
        }
        std::string all;
        for (const auto& p : pieces) all += p.text;
        EXPECT(all.contains("sys_" + payload) && all.contains("fn_" + payload) && all.contains("res_" + payload));
        const bool json_args =
            fam == tona::ChatFamily::Mistral3 || fam == tona::ChatFamily::Kolibri || fam == tona::ChatFamily::Inkling;
        const std::string& exp_payload = json_args ? json_inner : payload;
        EXPECT(all.contains("arg_" + exp_payload) && all.contains("val_" + exp_payload));
        if (fam == tona::ChatFamily::Qwen3Coder || fam == tona::ChatFamily::Qwen4 || fam == tona::ChatFamily::Inkling)
            EXPECT(all.contains("think_" + payload));
    }
    const auto gd_pieces = tona::server::request_pieces(tona::server::chat_format(tona::ChatFamily::GraniteDocling), q);
    verify_single_image_between(gd_pieces, "before_img_", "_after_img");
}

void test_tool_marks_kolibri_and_anthropic() {
    const std::string mark = tona::server::image_mark(0);
    const std::string payload = "lit_" + mark + "_" + std::string("\x1f\x1f") + "0\x1f\x1f";
    // Kolibri split_think: embedded <think>...</think> inside assistant content unescapes properly without hijacking.
    const json kol_body = {
        {"messages",
         {{{"role", "user"}, {"content", "hi"}},
          {{"role", "user"},
           {"content", json::array({{{"type", "text"}, {"text", "kol_pre_"}},
                                    openai_image("data:image/png;base64," + png_b64()),
                                    {{"type", "text"}, {"text", "_kol_post"}}})}},
          {{"role", "assistant"},
           {"content", "<think>\nembed_" + payload + "\n</think>\nreply_" + payload},
           {"tool_calls",
            json::array(
                {{{"id", "k1"}, {"type", "function"}, {"function", {{"name", "noop"}, {"arguments", "{}"}}}}})}}}}};
    const Request kol_q = tona::server::from_openai(kol_body, true);
    const auto kol_pieces = tona::server::request_pieces(tona::server::chat_format(tona::ChatFamily::Kolibri), kol_q);
    verify_single_image_between(kol_pieces, "kol_pre_", "_kol_post");
    std::string kol_all;
    for (const auto& p : kol_pieces) kol_all += p.text;
    EXPECT(kol_all.contains("embed_" + payload) && kol_all.contains("reply_" + payload));

    // Anthropic tool_use + thinking + tools with literal "\x1f0\x1f" and "\x1f\x1f" preserve bytes verbatim.
    const json call_args = {{"arg_" + payload, "val_" + payload}};
    const json ant_body = {
        {"max_tokens", 64},
        {"system", "sys_" + payload},
        {"tools",
         json::array({{{"name", "fn_" + payload},
                       {"description", "desc_" + payload},
                       {"input_schema", {{"type", "object"}, {"properties", {{"k", {{"type", "string"}}}}}}}}})},
        {"messages",
         {{{"role", "user"}, {"content", "u1_" + payload}},
          {{"role", "assistant"},
           {"content",
            json::array({{{"type", "thinking"}, {"thinking", "th_" + payload}},
                         {{"type", "tool_use"}, {"id", "t1"}, {"name", "fn_" + payload}, {"input", call_args}}})}},
          {{"role", "user"},
           {"content", json::array({{{"type", "tool_result"}, {"tool_use_id", "t1"}, {"content", "tr_" + payload}},
                                    {{"type", "text"}, {"text", "ant_pre_"}},
                                    anthropic_image(png_b64()),
                                    {{"type", "text"}, {"text", "_ant_post"}}})}}}}};
    const Request ant_q = tona::server::from_anthropic(ant_body, true);
    const auto ant_pieces = tona::server::request_pieces(fmt(), ant_q);
    verify_single_image_between(ant_pieces, "ant_pre_", "_ant_post");
    std::string ant_all;
    for (const auto& p : ant_pieces) ant_all += p.text;
    EXPECT(ant_all.contains("th_" + payload) && ant_all.contains("fn_" + payload) &&
           ant_all.contains("val_" + payload));
}

}  // namespace

int main() {
    return tona::test::run("api_images", [] {
        test_openai();
        test_openai_refusals();
        test_anthropic();
        test_text_without_sink();
        test_pieces();
        test_literal_mark_escaping_openai();
        test_literal_mark_escaping_anthropic();
        test_repeated_mark_amplification_blocked();
        test_tool_marks_openai_all_families();
        test_tool_marks_kolibri_and_anthropic();
    });
}
