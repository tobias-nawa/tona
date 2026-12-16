// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression tests for Lookback v2 compaction + multimodal image-mark isolation (#1149):
// literal "\x1f0\x1f" from prior text-only turns, frozen heads, archived recall, masked tool outputs,
// and prior multimodal turns must never hijack an active image mark on a subsequent multimodal turn.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "models/chat/chat_format.h"
#include "server/api.h"
#include "server/context/context_hook.h"
#include "server/server_context.h"

namespace tona::server::tests {

namespace {

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define IMG_CHECK(expr) require((expr), #expr)

const std::string& png_b64() {
    static const std::string s =
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAHUlEQVR42mP4z8DA8J+BgeE/E7eI3IlTp/7/"
        "ZwAAP5UHl1D+oB4AAAAASUVORK5CYII=";
    return s;
}

json openai_img() { return {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64," + png_b64()}}}}; }

ContextSettings make_compact_settings(bool mask_tools = false) {
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.summaries = false;
    set.persist = false;
    set.params.n_ctx = 2000;
    set.params.trigger = 0.50;
    set.params.summary_frac = 0.30;
    set.params.tail_frac = 0.25;
    set.params.mask_tools = mask_tools;
    return set;
}

std::string check_image_in_user_turn(const Request& q, std::string_view before_tag, std::string_view after_tag) {
    const auto pieces = request_pieces(chat_format(ChatFamily::Qwen3Coder), q);
    int images = 0;
    size_t img_idx = 0;
    for (size_t i = 0; i < pieces.size(); i++) {
        if (pieces[i].image >= 0) {
            images++;
            img_idx = i;
            IMG_CHECK(pieces[i].image == 0 && pieces[i].allow_images);
        }
    }
    IMG_CHECK(images == 1);
    std::string prefix, suffix;
    for (size_t i = 0; i < img_idx; i++) prefix += pieces[i].text;
    for (size_t i = img_idx + 1; i < pieces.size(); i++) suffix += pieces[i].text;
    IMG_CHECK(prefix.ends_with(before_tag));
    IMG_CHECK(suffix.starts_with(after_tag));
    return prefix + suffix;
}

json build_history_with_literal_mark(const std::string& mark, int pad_turns) {
    json msgs = json::array();
    msgs.push_back({{"role", "system"}, {"content", "System rule: preserve " + mark + " verbatim."}});
    msgs.push_back({{"role", "user"}, {"content", "Rule: never edit vendor_" + mark + "/ files."}});
    msgs.push_back({{"role", "assistant"}, {"content", "Decision: use rates_" + mark + "_v2.json."}});
    const std::string pad(1200, 'z');
    for (int i = 0; i < pad_turns; i++) {
        msgs.push_back({{"role", "user"}, {"content", "Step " + std::to_string(i)}});
        msgs.push_back({{"role", "assistant"}, {"content", "Output " + pad}});
    }
    return msgs;
}

void test_text_turn_then_compacted_multimodal_turns() {
    const std::string mark = image_mark(0);
    ServerContext ctx;
    ContextHook hook(ctx, make_compact_settings());
    const context::SessionScope scope{1, "sess-lit-mark"};

    // Turn 1 (text-only): below compaction threshold, populates ledger & closed sections with literal "\x1f0\x1f".
    json msgs1 = build_history_with_literal_mark(mark, 1);
    Request q1 = from_openai(json{{"messages", msgs1}}, false);
    IMG_CHECK(q1.images.empty());
    hook.rewrite(*ctx.active(), q1, scope);
    IMG_CHECK(hook.status()["compactions"].get<int64_t>() == 0);

    // Turn 2 (multimodal): crosses threshold -> fresh compaction (c.fresh == true) while keeping image 0 in user turn.
    json msgs2 = build_history_with_literal_mark(mark, 6);
    msgs2.push_back({{"role", "user"},
                     {"content", json::array({{{"type", "text"}, {"text", "fresh_pre_"}},
                                              openai_img(),
                                              {{"type", "text"}, {"text", "_fresh_post"}}})}});
    Request q2 = from_openai(json{{"messages", msgs2}}, false);
    IMG_CHECK(q2.images.size() == 1);
    hook.rewrite(*ctx.active(), q2, scope);
    IMG_CHECK(hook.status()["compactions"].get<int64_t>() == 1);
    const std::string text2 = check_image_in_user_turn(q2, "fresh_pre_", "_fresh_post");
    IMG_CHECK(text2.contains("System rule: preserve " + mark + " verbatim."));
    IMG_CHECK(text2.contains("rates_" + mark + "_v2.json"));

    // Turn 3 (multimodal): reuses frozen head (c.fresh == false) captured from Turn 2.
    json msgs3 = build_history_with_literal_mark(mark, 6);
    msgs3.push_back({{"role", "user"}, {"content", "Intermediate follow-up."}});
    msgs3.push_back({{"role", "assistant"}, {"content", "Noted."}});
    msgs3.push_back({{"role", "user"},
                     {"content", json::array({{{"type", "text"}, {"text", "frozen_pre_"}},
                                              openai_img(),
                                              {{"type", "text"}, {"text", "_frozen_post"}}})}});
    Request q3 = from_openai(json{{"messages", msgs3}}, false);
    hook.rewrite(*ctx.active(), q3, scope);
    IMG_CHECK(hook.status()["requests_rewritten"].get<int64_t>() == 2);
    const std::string text3 = check_image_in_user_turn(q3, "frozen_pre_", "_frozen_post");
    IMG_CHECK(text3.contains("rates_" + mark + "_v2.json"));
}

void test_frozen_text_turn_then_multimodal_turn() {
    const std::string mark = image_mark(0);
    ServerContext ctx;
    ContextHook hook(ctx, make_compact_settings());
    const context::SessionScope scope{2, "sess-frozen-text"};

    // Turn 1 (text-only): compacts and freezes head containing unescaped literal "\x1f0\x1f".
    json msgs1 = build_history_with_literal_mark(mark, 6);
    msgs1.push_back({{"role", "user"}, {"content", "Continue."}});
    Request q1 = from_openai(json{{"messages", msgs1}}, false);
    hook.rewrite(*ctx.active(), q1, scope);
    IMG_CHECK(hook.status()["compactions"].get<int64_t>() == 1);

    // Turn 2 (multimodal): reuses the frozen head from Turn 1; escaped summary must not hijack image 0.
    json msgs2 = msgs1;
    msgs2.push_back({{"role", "assistant"}, {"content", "Ready."}});
    msgs2.push_back({{"role", "user"},
                     {"content", json::array({{{"type", "text"}, {"text", "after_text_pre_"}},
                                              openai_img(),
                                              {{"type", "text"}, {"text", "_after_text_post"}}})}});
    Request q2 = from_openai(json{{"messages", msgs2}}, false);
    hook.rewrite(*ctx.active(), q2, scope);
    IMG_CHECK(hook.status()["requests_rewritten"].get<int64_t>() == 2);
    const std::string text2 = check_image_in_user_turn(q2, "after_text_pre_", "_after_text_post");
    IMG_CHECK(text2.contains("rates_" + mark + "_v2.json"));
}

void test_prior_multimodal_turn_never_stores_raw_image_marks() {
    ServerContext ctx;
    ContextHook hook(ctx, make_compact_settings());
    const context::SessionScope scope{3, "sess-prior-mm"};

    // Turn 1 (multimodal): early turn has a real image 0 in a rule/decision line.
    json msgs1 = json::array();
    msgs1.push_back({{"role", "system"}, {"content", "System prompt."}});
    msgs1.push_back({{"role", "user"},
                     {"content", json::array({{{"type", "text"}, {"text", "Rule: always inspect "}},
                                              openai_img(),
                                              {{"type", "text"}, {"text", " before editing vendor/."}}})}});
    msgs1.push_back({{"role", "assistant"}, {"content", "Decision: use schema_v3.json."}});
    Request q1 = from_openai(json{{"messages", msgs1}}, false);
    hook.rewrite(*ctx.active(), q1, scope);

    // Turn 2 (multimodal): compacts Turn 1 into the active ledger/summary while carrying a new image 0 in the tail.
    json msgs2 = msgs1;
    const std::string pad(1200, 'q');
    for (int i = 0; i < 6; i++) {
        msgs2.push_back({{"role", "user"}, {"content", "Turn " + std::to_string(i)}});
        msgs2.push_back({{"role", "assistant"}, {"content", "Details " + pad}});
    }
    msgs2.push_back({{"role", "user"},
                     {"content", json::array({{{"type", "text"}, {"text", "second_img_pre_"}},
                                              openai_img(),
                                              {{"type", "text"}, {"text", "_second_img_post"}}})}});
    Request q2 = from_openai(json{{"messages", msgs2}}, false);
    IMG_CHECK(q2.images.size() == 2);
    hook.rewrite(*ctx.active(), q2, scope);
    IMG_CHECK(hook.status()["compactions"].get<int64_t>() == 1);
    const auto pieces = request_pieces(chat_format(ChatFamily::Qwen3Coder), q2);
    int images = 0;
    size_t img_idx = 0;
    for (size_t i = 0; i < pieces.size(); i++) {
        if (pieces[i].image >= 0) images++, img_idx = i, IMG_CHECK(pieces[i].image == 1);
    }
    IMG_CHECK(images == 1);
    std::string prefix, suffix;
    for (size_t i = 0; i < img_idx; i++) prefix += pieces[i].text;
    for (size_t i = img_idx + 1; i < pieces.size(); i++) suffix += pieces[i].text;
    IMG_CHECK(prefix.ends_with("second_img_pre_") && suffix.starts_with("_second_img_post"));
    IMG_CHECK(prefix.contains("[image]") && !prefix.contains('\x1f'));

    // Turn 3 (text-only continuation): compacted head contains "[image]" and zero raw U+001F control bytes.
    json msgs3 = msgs2;
    msgs3.back()["content"] = "Plain text follow-up.";
    Request q3 = from_openai(json{{"messages", msgs3}}, false);
    hook.rewrite(*ctx.active(), q3, scope);
    IMG_CHECK(!q3.msgs[1].content.contains('\x1f'));
}

void test_stage1_tool_mask_and_recall_escape_marks() {
    const std::string mark = image_mark(0);
    // Stage-1 tool masking: tool call name containing literal "\x1f0\x1f" becomes the masked output header.
    {
        ServerContext ctx;
        ContextSettings set = make_compact_settings(true);
        set.params.n_ctx = 4000;
        set.params.mask_trigger = 0.10;  // no max_tokens reserves nothing: the same absolute trigger as with n_ctx 2000
        set.params.trigger = 0.90;
        set.params.mask_keep_recent_tools = 1;
        set.params.mask_min_chars = 100;
        ContextHook hook(ctx, set);

        const std::string big_out(2400, 'x');
        json msgs = json::array({
            {{"role", "system"}, {"content", "Sys."}},
            {{"role", "user"}, {"content", "Run tool."}},
            {{"role", "assistant"},
             {"content", ""},
             {"tool_calls", json::array({{{"id", "c1"},
                                          {"type", "function"},
                                          {"function", {{"name", "read_" + mark}, {"arguments", "{}"}}}}})}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "line1\n" + big_out}},
            {{"role", "assistant"},
             {"content", ""},
             {"tool_calls",
              json::array(
                  {{{"id", "c2"}, {"type", "function"}, {"function", {{"name", "stat"}, {"arguments", "{}"}}}}})}},
            {{"role", "tool"}, {"tool_call_id", "c2"}, {"content", "ok"}},
            {{"role", "user"},
             {"content", json::array({{{"type", "text"}, {"text", "mask_pre_"}},
                                      openai_img(),
                                      {{"type", "text"}, {"text", "_mask_post"}}})}},
        });
        Request q = from_openai(json{{"messages", msgs}}, false);
        hook.rewrite(*ctx.active(), q, context::SessionScope{4, "sess-mask"});
        IMG_CHECK(hook.status()["masked_tools"].get<int64_t>() >= 1);
        const std::string text = check_image_in_user_turn(q, "mask_pre_", "_mask_post");
        IMG_CHECK(text.contains("read_" + mark));
    }

    // Recall without frozen head: archived section containing literal "\x1f0\x1f" is recalled on a multimodal turn.
    {
        ServerContext ctx;
        ContextSettings set = make_compact_settings(false);
        set.step_tokens = 200;
        set.params.n_ctx = 8000;
        set.params.trigger = 0.95;
        set.params.recall = true;
        set.params.recall_cover = 0.25;
        ContextHook hook(ctx, set);
        const context::SessionScope scope{5, "sess-recall"};

        const std::string topic_pad(900, 'm');
        json turn1 = json::array({
            {{"role", "system"}, {"content", "Sys."}},
            {{"role", "user"}, {"content", "Investigate zelkova_quartz amber_ledger cobalt_manifest with " + mark}},
            {{"role", "assistant"}, {"content", "Found zelkova_quartz amber_ledger " + mark + " " + topic_pad}},
            {{"role", "user"}, {"content", "Next topic."}},
            {{"role", "assistant"}, {"content", "Moving on."}},
        });
        Request q1 = from_openai(json{{"messages", turn1}}, false);
        hook.rewrite(*ctx.active(), q1, scope);

        // Diverge after system message so the closed zelkova section moves into Session::archive, then recall it.
        json turn2 = json::array({
            {{"role", "system"}, {"content", "Sys."}},
            {{"role", "user"},
             {"content", json::array({{{"type", "text"},
                                       {"text", "Check zelkova_quartz amber_ledger cobalt_manifest recall_pre_"}},
                                      openai_img(),
                                      {{"type", "text"}, {"text", "_recall_post"}}})}},
        });
        Request q2 = from_openai(json{{"messages", turn2}}, false);
        hook.rewrite(*ctx.active(), q2, scope);
        IMG_CHECK(hook.status()["recalls"].get<int64_t>() >= 1);
        const std::string text = check_image_in_user_turn(q2, "recall_pre_", "_recall_post");
        IMG_CHECK(text.contains("zelkova_quartz amber_ledger cobalt_manifest with " + mark));
    }
}

}  // namespace

void test_lookback_compaction_image_mark_isolation() {
    test_text_turn_then_compacted_multimodal_turns();
    test_frozen_text_turn_then_multimodal_turn();
    test_prior_multimodal_turn_never_stores_raw_image_marks();
    test_stage1_tool_mask_and_recall_escape_marks();
}

}  // namespace tona::server::tests
