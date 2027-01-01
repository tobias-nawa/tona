// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lookback and one long text (#1642 follow-up): a text that fits the window with its answer is not compacted, a pasted
// text in the middle of a chat does not lower the trigger for the questions after it, and when the window really is too
// small the passages that a question names come back verbatim. Measured without a model: tokens are bytes / 4.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "context/compact_passage.h"
#include "context/compactor.h"
#include "context/session/session.h"
#include "context/text.h"

namespace {

using namespace tona::context;

#define CHECK(expr)                                            \
    do {                                                       \
        if (!(expr)) {                                         \
            std::fprintf(stderr, "CHECK FAILED: %s\n", #expr); \
            std::abort();                                      \
        }                                                      \
    } while (0)

size_t tok(const std::string& s) { return (s.size() + 3) / 4; }

struct Lcg {
    uint64_t s = 88172645463325252ULL;
    size_t next(size_t n) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<size_t>((s >> 33) % n);
    }
};

std::string word(Lcg& g) {
    static const char* syl[] = {"ka", "ro", "mi", "tu", "le", "sa", "bo", "ni", "ve", "du", "ha", "po"};
    std::string w;
    for (int i = 0; i < 3 + static_cast<int>(g.next(2)); i++) w += syl[g.next(12)];
    return w;
}

constexpr size_t kFacts = 5;
constexpr size_t kMaxFacts = 20;
std::string shelf_name(size_t k) {
    static const char* const kFive[kFacts] = {"pinewood", "quartzite", "driftoak", "mooncedar", "ashgrove"};
    if (k < kFacts) return kFive[k];
    return std::string("qx") + static_cast<char>('a' + k / 26) + static_cast<char>('a' + k % 26) + "um";
}
std::string shelf_code(size_t k) { return std::to_string(100000 + (k * 7919 + 13) % 899999); }

// A text of about `tokens` tokens: filler lines (some of them about other shelves) and one fact at each of five depths
std::string make_text(size_t tokens, size_t facts = kFacts, size_t first = 0) {
    Lcg g;
    std::string t;
    size_t line = 0;
    size_t next_fact = 0;
    while (tok(t) < tokens) {
        if (next_fact < facts && tok(t) >= tokens * (2 * next_fact + 1) / (2 * facts)) {
            t += "Shelf " + shelf_name(first + next_fact) + " holds part number " + shelf_code(first + next_fact) +
                 ".\n";
            next_fact++;
            continue;
        }
        t += "Line " + std::to_string(line++) + ": shelf " + word(g) + " holds " + word(g) + " " + word(g) + " " +
             word(g) + " near " + word(g) + " " + word(g) + " in bay " + std::to_string(g.next(900)) + ".\n";
    }
    return t;
}

std::string question(size_t k) { return "What is the part number of shelf " + shelf_name(k) + "?"; }

std::string question_for(size_t n) {
    std::string q = "Compare the part numbers of the shelves";
    for (size_t k = 0; k < n; k++) q += (k ? ", " : " ") + shelf_name(k);
    return q + ".";
}

std::vector<Message> conversation(const std::string& doc, const std::string& q) {
    return {{"user", "Here is a long source file.\n\n" + doc, "", {}},
            {"assistant", "Understood. Ask your question about the file.", "", {}},
            {"user", q, "", {}}};
}

// What the server does with one request (ContextHook::rewrite_history)
Compacted serve(SessionStore& store, const std::vector<Message>& msgs, const CompactParams& p) {
    const Snapshot snap = store.observe(msgs, tok, SessionScope{1, "s"});
    const Compacted c = compact(snap, msgs, 100, p, tok);
    if (c.fresh) store.set_frozen(snap.id, c.frozen);
    if (c.recall_changed && (!c.fresh || !c.recalled.keys.empty())) {
        store.set_recalled(snap.id, c.recalled, snap.hashes.size(), prefix_hash(snap.hashes, snap.hashes.size()));
    }
    store.set_shape(snap.id, c.shape);
    return c;
}

std::string sent_text(const Compacted& c) {
    std::string all;
    for (const auto& m : c.msgs) all += m.content + "\n";
    return all;
}

// A text that fits the window with its answer stays whole, for the first question and for every one after it
void test_fitting_text_is_not_compacted() {
    CompactParams p;
    p.n_ctx = 262144;
    const std::string doc = make_text(p.n_ctx * 9 / 10);
    SessionStore store(4, 6000);
    for (size_t k = 0; k < kFacts; k++) {
        const Compacted c = serve(store, conversation(doc, question(k)), p);
        CHECK(!c.fresh);
        CHECK(!c.rewritten);
        CHECK(c.prompt_tokens <= effective_ctx(p));
    }
}

// A text pasted in the middle of a chat: the trigger for the questions after it stays near the window
void test_paste_in_a_chat_keeps_the_trigger() {
    CompactParams p;
    p.n_ctx = 131072;
    SessionStore store(4, 6000);
    std::vector<Message> msgs;
    for (size_t i = 0; i < 5; i++) {
        msgs.push_back({"user", "Small question number " + std::to_string(i) + " about the build.", "", {}});
        serve(store, msgs, p);
        msgs.push_back({"assistant", std::string(400, 'a') + " answer " + std::to_string(i), "", {}});
    }
    msgs.push_back({"user", "Here is a text.\n\n" + make_text(p.n_ctx * 6 / 10), "", {}});
    serve(store, msgs, p);
    msgs.push_back({"assistant", "I read it.", "", {}});
    for (size_t k = 0; k < 3; k++) {
        msgs.push_back({"user", question(k), "", {}});
        const Compacted c = serve(store, msgs, p);
        CHECK(!c.fresh);
        CHECK(c.thresholds.trigger >= effective_ctx(p) * 95 / 100);
        msgs.push_back({"assistant", "The number is " + std::string(shelf_code(k)) + ".", "", {}});
    }
}

// The window is too small for the text: each question brings the passage that names its fact, verbatim
void test_small_window_returns_the_named_passage() {
    CompactParams p;
    p.n_ctx = 131072;
    const std::string doc = make_text(p.n_ctx * 19 / 10);
    SessionStore store(4, 6000);
    for (size_t k = 0; k < kFacts; k++) {
        const Compacted c = serve(store, conversation(doc, question(k)), p);
        CHECK(c.prompt_tokens <= effective_ctx(p));
        const std::string sent = sent_text(c);
        CHECK(sent.contains(std::string("part number ") + shelf_code(k)));
        CHECK(sent.contains("exists and is not shown"));
        std::printf("question %zu: %zu tokens of recall room, prompt %zu\n", k, c.recalled.tokens, c.prompt_tokens);
    }
}

// One question that names several things brings one passage for each, as many as the room holds
void test_several_names_in_one_question() {
    CompactParams p;
    p.n_ctx = 131072;
    const std::string doc = make_text(p.n_ctx * 19 / 10, kMaxFacts);
    for (const size_t names : {size_t{3}, kMaxFacts}) {
        SessionStore store(4, 6000);
        const Compacted c = serve(store, conversation(doc, question_for(names)), p);
        const std::string sent = sent_text(c);
        size_t found = 0;
        for (size_t k = 0; k < names; k++) found += sent.contains("part number " + shelf_code(k));
        std::printf("%zu names in one question: %zu found, %zu tokens of recall room\n", names, found,
                    c.recalled.tokens);
        CHECK(found == names);
        CHECK(c.prompt_tokens <= effective_ctx(p));
    }
}

// The asked name stands in five passages with the same words; the answer is only in the fourth
void test_answer_in_a_later_passage() {
    CompactParams p;
    p.n_ctx = 131072;
    Lcg g;
    std::string doc;
    size_t mention = 0;
    while (tok(doc) < p.n_ctx * 19 / 10) {
        if (mention < 5 && tok(doc) >= p.n_ctx * 19 / 10 * (2 * mention + 1) / 10) {
            doc += "The invoice for pine was paid" + std::string(mention == 3 ? " on settlement day 20261224" : "") +
                   ".\n";
            mention++;
            continue;
        }
        doc += "Line: shelf " + word(g) + " holds " + word(g) + " " + word(g) + " near " + word(g) + ".\n";
    }
    SessionStore store(4, 6000);
    const Compacted c = serve(store, conversation(doc, "When was the invoice for pine paid?"), p);
    CHECK(sent_text(c).contains("settlement day 20261224"));
    std::printf("one name in five passages: %zu tokens of recall room\n", c.recalled.tokens);
}

// A question that names nothing in the text brings no passage
void test_unrelated_question_brings_nothing() {
    CompactParams p;
    p.n_ctx = 131072;
    const std::string doc = make_text(p.n_ctx * 19 / 10);
    SessionStore store(4, 6000);
    const char* const asks[] = {"What is the airspeed of an unladen swallow?", "How do I bake sourdough bread?",
                                "Wie ist die Hauptstadt von Frankreich?"};
    for (const char* q : asks) {
        const Compacted c = serve(store, conversation(doc, q), p);
        CHECK(!sent_text(c).contains("exists and is not shown"));
    }
}

// The head with a full room stays under the trigger: the next question starts no second compaction, at every window
void test_full_room_starts_no_second_compaction() {
    for (const size_t window : {size_t{32768}, size_t{65536}, size_t{131072}, size_t{262144}}) {
        CompactParams p;
        p.n_ctx = window;
        const std::string doc = make_text(window * 19 / 10, kMaxFacts);
        SessionStore store(4, 6000);
        std::vector<Message> msgs = conversation(doc, question_for(kMaxFacts));
        const Compacted first = serve(store, msgs, p);
        msgs.push_back({"assistant", "Here are the numbers.", "", {}});
        msgs.push_back({"user", question(1), "", {}});
        const Compacted next = serve(store, msgs, p);
        std::printf("window %zu: room %zu tokens, prompt %zu, trigger %zu, next prompt %zu\n", window,
                    first.recalled.tokens, first.prompt_tokens, first.thresholds.trigger, next.prompt_tokens);
        CHECK(first.prompt_tokens <= effective_ctx(p));
        CHECK(!next.fresh);
        CHECK(next.prompt_tokens <= effective_ctx(p));
    }
}

// Three long texts that all hold the named things: the first text does not take the room of the others
void test_three_long_texts_share_the_room() {
    CompactParams p;
    p.n_ctx = 131072;
    const size_t each = p.n_ctx * 7 / 10;
    std::vector<Message> msgs;
    for (size_t part = 0; part < 3; part++) {
        msgs.push_back({"user", "Text " + std::to_string(part) + ".\n\n" + make_text(each, kMaxFacts), "", {}});
        msgs.push_back({"assistant", "Read.", "", {}});
    }
    msgs.push_back({"user", question_for(kMaxFacts), "", {}});
    SessionStore store(4, 6000);
    const Compacted c = serve(store, msgs, p);
    const std::string sent = sent_text(c);
    const std::string head = "only the passages that match the request follow";
    size_t sections = 0;
    for (size_t at = sent.find(head); at != std::string::npos; at = sent.find(head, at + 1)) sections++;
    const size_t budget = static_cast<size_t>(p.recall_frac * static_cast<double>(effective_ctx(p)));
    std::printf("three long texts: %zu sections with passages, room %zu of %zu tokens\n", sections, c.recalled.tokens,
                budget);
    CHECK(sections == 3);
    CHECK(c.recalled.tokens <= budget);
    CHECK(c.prompt_tokens <= effective_ctx(p));
}

// A name that many passages hold in a similar form (quarter) and one holds as it is (quartz) is not lost
void test_name_beside_similar_words() {
    std::vector<std::vector<std::string>> docs;
    docs.assign(12, {"number", "part", "quarter", "shelf"});
    docs.push_back({"number", "part", "quartz", "shelf"});
    docs.push_back({"glacier", "number", "part", "shelf"});
    for (auto& d : docs) std::sort(d.begin(), d.end());
    std::vector<const std::vector<std::string>*> ptrs;
    ptrs.reserve(docs.size());
    for (const auto& d : docs) ptrs.push_back(&d);
    RecallOptions opts;
    opts.shared_start = true;
    const auto picks = recall_steps(ptrs, "part number of shelf quartz and glacier", 2, 0.5, opts);
    bool quartz = false;
    for (const auto& h : picks) quartz = quartz || h.cand == 12;
    std::printf("name beside similar words: %zu picks, quartz %s\n", picks.size(), quartz ? "found" : "lost");
    CHECK(quartz);
}

struct SpreadCase {
    const char* label;
    size_t facts[3];  // facts held by each text
    std::vector<size_t> asked;
};

std::string spread_question(const std::vector<size_t>& asked) {
    std::string q = "Compare the part numbers of the shelves";
    for (size_t i = 0; i < asked.size(); i++) q += (i ? ", " : " ") + shelf_name(asked[i]);
    return q + ".";
}

void run_spread_case(const SpreadCase& k, const CompactParams& p) {
    const size_t each = p.n_ctx * 7 / 10;
    std::vector<Message> msgs;
    for (size_t part = 0; part < 3; part++) {
        std::string text = "Text " + std::to_string(part) + ".\n\n";
        text += k.facts[part] ? make_text(each, k.facts[part], part * 7) : make_text(each, 0);
        msgs.push_back({"user", text, "", {}});
        msgs.push_back({"assistant", "Read.", "", {}});
    }
    std::vector<size_t> asked = k.asked;
    const size_t all = asked.empty() ? k.facts[0] + k.facts[1] + k.facts[2] : 0;
    for (size_t i = 0; i < all; i++) asked.push_back(i);
    msgs.push_back({"user", spread_question(asked), "", {}});
    SessionStore store(4, 6000);
    const Compacted c = serve(store, msgs, p);
    const std::string sent = sent_text(c);
    size_t found = 0;
    for (const size_t i : asked) found += sent.contains("part number " + shelf_code(i));
    const size_t budget = static_cast<size_t>(p.recall_frac * static_cast<double>(effective_ctx(p)));
    std::printf("names over three texts, %s: %zu of %zu found, room %zu of %zu tokens\n", k.label, found, asked.size(),
                c.recalled.tokens, budget);
    CHECK(found == asked.size());
    CHECK(c.recalled.tokens <= budget);
}

// Three pasted texts that hold different things and one question that names things in all of them: each text comes back
void test_names_spread_over_three_texts() {
    CompactParams p;
    p.n_ctx = 131072;
    const SpreadCase cases[] = {
        {"7/7/7", {7, 7, 7}, {}}, {"20/0/0", {20, 0, 0}, {}}, {"one each", {7, 7, 7}, {0, 7, 14}}};
    for (const SpreadCase& k : cases) run_spread_case(k, p);
}

// Four and six pasted texts and one question that names one thing in each: every text comes back, the number of texts
// follows from the room and not from a count
void test_four_and_six_texts() {
    CompactParams p;
    p.n_ctx = 131072;
    for (const size_t texts : {size_t{4}, size_t{6}}) {
        std::vector<Message> msgs;
        std::vector<size_t> asked;
        for (size_t part = 0; part < texts; part++) {
            msgs.push_back({"user", make_text(p.n_ctx * 7 / 10, 3, part * 3), "", {}});
            msgs.push_back({"assistant", "Read.", "", {}});
            asked.push_back(part * 3);
        }
        msgs.push_back({"user", spread_question(asked), "", {}});
        SessionStore store(4, 6000);
        const Compacted c = serve(store, msgs, p);
        const std::string sent = sent_text(c);
        size_t found = 0;
        for (const size_t i : asked) found += sent.contains("part number " + shelf_code(i));
        const size_t budget = static_cast<size_t>(p.recall_frac * static_cast<double>(effective_ctx(p)));
        std::printf("%zu pasted texts: %zu of %zu found, room %zu of %zu tokens\n", texts, found, texts,
                    c.recalled.tokens, budget);
        CHECK(found == texts);
        CHECK(c.recalled.tokens <= budget);
    }
}

// Four pasted texts with five named items each (5/5/5/5 spread): all 20 items come back within the recall room
void test_four_texts_five_each() {
    CompactParams p;
    p.n_ctx = 131072;
    const size_t each = p.n_ctx * 7 / 10;
    std::vector<Message> msgs;
    std::vector<size_t> asked;
    for (size_t part = 0; part < 4; part++) {
        msgs.push_back({"user", "Text " + std::to_string(part) + ".\n\n" + make_text(each, 5, part * 5), "", {}});
        msgs.push_back({"assistant", "Read.", "", {}});
        for (size_t k = 0; k < 5; k++) asked.push_back(part * 5 + k);
    }
    msgs.push_back({"user", spread_question(asked), "", {}});
    SessionStore store(4, 6000);
    const Compacted c = serve(store, msgs, p);
    const std::string sent = sent_text(c);
    size_t found = 0;
    for (const size_t i : asked) found += sent.contains("part number " + shelf_code(i));
    const size_t budget = static_cast<size_t>(p.recall_frac * static_cast<double>(effective_ctx(p)));
    std::printf("four pasted texts 5/5/5/5: %zu of %zu found, room %zu of %zu tokens\n", found, asked.size(),
                c.recalled.tokens, budget);
    CHECK(found == asked.size());
    CHECK(c.recalled.tokens <= budget);
    CHECK(c.prompt_tokens <= effective_ctx(p));
}

// The room is shared by the sections still to come: one pasted text with 20 whole sections that also hit gets a third,
// as with two, not a share of all 21 hits. The end-to-end tests above cannot show it: the host compactor closes one
// section there.
void test_sections_to_come() {
    const size_t sections = CompactParams{}.recall_sections;
    CHECK(sections_to_come(0, 20, sections) == sections);
    CHECK(sections_to_come(5, 5, sections) == 5 + sections);
    CHECK(sections_to_come(0, 2, sections) == 3);
    CHECK(sections_to_come(0, 20, sections - 1) == sections - 1);
    CHECK(sections_to_come(5, 5, 0) == 6);  // the count is used up: only the pasted texts still come
    CHECK(sections_to_come(0, 0, sections) == 1);
}

// A question that matches nothing brings nothing, also with three long texts in the chat
void test_unrelated_question_with_three_texts() {
    CompactParams p;
    p.n_ctx = 131072;
    std::vector<Message> msgs;
    for (size_t part = 0; part < 3; part++) {
        msgs.push_back({"user", make_text(p.n_ctx * 7 / 10, 7, part * 7), "", {}});
        msgs.push_back({"assistant", "Read.", "", {}});
    }
    msgs.push_back({"user", "Which holiday traditions exist in Portugal at the end of the year?", "", {}});
    SessionStore store(4, 6000);
    const Compacted c = serve(store, msgs, p);
    CHECK(c.recalled.tokens == 0);
}

// Scoring 250K tokens by passages at request time
void test_passage_scoring_time() {
    CompactParams p;
    p.n_ctx = 262144;
    const std::string doc = make_text(250000);
    const std::vector<Message> one = {{"user", doc, "", {}}};
    const size_t cap = p.n_ctx / 10 / p.recall_sections;
    const std::string q2 = question(2);
    const auto t0 = std::chrono::steady_clock::now();
    const std::string out = recall_passages(one.data(), one.size(), {q2, cap, cap}, p, RecallOptions{}, tok);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("passage scoring of %zu tokens: %.1f ms, %zu tokens back\n", tok(doc), ms, tok(out));
    CHECK(out.contains(std::string("part number ") + shelf_code(2)));
    CHECK(tok(out) <= cap);
}

}  // namespace

int main() {
    test_fitting_text_is_not_compacted();
    test_paste_in_a_chat_keeps_the_trigger();
    test_small_window_returns_the_named_passage();
    test_several_names_in_one_question();
    test_answer_in_a_later_passage();
    test_unrelated_question_brings_nothing();
    test_full_room_starts_no_second_compaction();
    test_three_long_texts_share_the_room();
    test_name_beside_similar_words();
    test_names_spread_over_three_texts();
    test_four_and_six_texts();
    test_four_texts_five_each();
    test_sections_to_come();
    test_unrelated_question_with_three_texts();
    test_passage_scoring_time();
    std::printf("test_lookback_longtext: all checks passed\n");
    return 0;
}
