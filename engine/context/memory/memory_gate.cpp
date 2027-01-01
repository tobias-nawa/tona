// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_gate.h"

#include <algorithm>
#include <cctype>
#include <span>

#include "context/memory/memory_filters.h"
#include "context/memory/memory_phrases.h"

namespace tona::context {

namespace {

using List = std::span<const std::string_view> PhraseTable::*;

bool word_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || (c & 0x80) != 0; }

// Spaceless CJK scripts (U+3000..U+9FFF: Hiragana, Katakana, CJK Unified Ideographs) start with UTF-8 lead bytes
// 0xE3..0xE9 and do not put spaces between words.
bool is_cjk_lead(unsigned char b) { return b >= 0xE3 && b <= 0xE9; }

bool starts_cjk(std::string_view s) { return !s.empty() && is_cjk_lead(static_cast<unsigned char>(s.front())); }

bool ends_cjk(std::string_view s) {
    size_t i = s.size();
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) i--;
    return i > 0 && is_cjk_lead(static_cast<unsigned char>(s[i - 1]));
}

// Length-preserving lowercase for 2-byte UTF-8 letters (Latin-1, Polish/Turkish Latin Extended-A, Cyrillic) so byte
// offsets stay aligned with the original string.
unsigned fold_two_byte(unsigned cp) {
    if (cp >= 0x00C0 && cp <= 0x00DE && cp != 0x00D7) return cp + 0x20;
    if (cp >= 0x0100 && cp <= 0x012E && (cp & 1U) == 0) return cp + 1;
    if (cp >= 0x0410 && cp <= 0x042F) return cp + 0x20;
    if (cp == 0x0401) return 0x0451;
    static constexpr unsigned kExtUpper[] = {0x0141, 0x0143, 0x015A, 0x015E, 0x0179, 0x017B};
    for (const unsigned u : kExtUpper) {
        if (cp == u) return cp + 1;
    }
    return cp;
}

// Lower case for ASCII and 2-byte European/Cyrillic UTF-8 letters; the typographic apostrophe becomes a plain one so
// that "don't" matches.
std::string fold(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        const auto b0 = static_cast<unsigned char>(s[i]);
        if (s.compare(i, 3, "\xe2\x80\x99") == 0) {
            out.push_back('\'');
            i += 2;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) {
            const auto b1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned cp = fold_two_byte(((b0 & 0x1FU) << 6) | (b1 & 0x3FU));
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            i++;
        } else {
            out.push_back(static_cast<char>(std::tolower(b0)));
        }
    }
    return out;
}

// The phrase occurs with a word boundary on both sides (or inside a spaceless CJK script).
bool has(std::string_view low, std::string_view phrase) {
    if (phrase.empty()) return false;
    const bool left_free = !word_char(phrase.front()) || starts_cjk(phrase);
    const bool right_free = !word_char(phrase.back()) || ends_cjk(phrase);
    for (size_t at = low.find(phrase); at != std::string_view::npos; at = low.find(phrase, at + 1)) {
        const bool left = left_free || at == 0 || !word_char(low[at - 1]);
        const size_t end = at + phrase.size();
        const bool right = right_free || end >= low.size() || !word_char(low[end]);
        if (left && right) return true;
    }
    return false;
}

// Any phrase of the list, in any language
bool any_has(List list, std::string_view low) {
    for (const PhraseTable* t : phrase_tables()) {
        for (const std::string_view p : t->*list)
            if (has(low, p)) return true;
    }
    return false;
}

bool any_starts(List list, std::string_view low) {
    for (const PhraseTable* t : phrase_tables()) {
        for (const std::string_view p : t->*list)
            if (low.starts_with(p)) return true;
    }
    return false;
}

// "from now on" and "ab jetzt" mean the opposite of the "now" of a one-time instruction
std::string without_lasting_now(std::string low) {
    for (const PhraseTable* t : phrase_tables()) {
        for (const std::string_view p : t->lasting_now) {
            for (size_t at = low.find(p); at != std::string::npos; at = low.find(p, at))
                low.replace(at, p.size(), "from-then-on");
        }
    }
    return low;
}

// "never push to main, ok?" asks for no answer
std::string without_tag_question(std::string s) {
    for (const PhraseTable* t : phrase_tables()) {
        for (const std::string_view p : t->tag_question) {
            const size_t at = s.rfind(p);
            if (at != std::string::npos && at + p.size() == s.size()) return s.erase(at) + ".";
        }
    }
    return s;
}

bool question(std::string_view s, std::string_view low) {
    // The question marks of the scripts we know: Latin, Spanish inverted, full-width (ja, zh), Arabic
    if (s.contains('?') || s.contains("\xc2\xbf") || s.contains("\xef\xbc\x9f") || s.contains("\xd8\x9f")) return true;
    if (low.starts_with("do not ") || low.starts_with("don't ")) return false;
    return any_starts(&PhraseTable::question, low);
}

bool hypothetical(std::string_view low) {
    return any_starts(&PhraseTable::hypothetical, low) ||
           (low.starts_with("if ") && (has(low, "will") || has(low, "would") || has(low, "we'll"))) ||
           any_has(&PhraseTable::hypothetical, low);
}

bool narrative_start(std::string_view low) {
    return !any_starts(&PhraseTable::wish, low) && any_starts(&PhraseTable::narrative, low);
}

std::string_view strip_polite(std::string_view low) {
    for (const PhraseTable* t : phrase_tables()) {
        for (const std::string_view p : t->polite)
            if (low.starts_with(p)) return low.substr(p.size());
    }
    return low;
}

// A request for a text, not a rule: "Write a story about a dog that never sleeps"
bool task_request(std::string_view low) {
    if (any_has(&PhraseTable::lasting_now, low) || has(low, "in this project") || has(low, "in this repo") ||
        has(low, "in this codebase") || has(low, "from-then-on") || has(low, "going forward"))
        return false;
    return any_starts(&PhraseTable::task, low);
}

// Words split by blanks, plus one for every two characters of the scripts that write no blanks between words (kana,
// Han, Hangul: three-byte characters from U+3000 to U+D7FF). Without it, no Chinese or Japanese sentence is long
// enough.
size_t word_count(std::string_view s) {
    size_t n = 0, wide = 0;
    bool in = false;
    for (const char c : s) {
        const auto b = static_cast<unsigned char>(c);
        const bool w = std::isspace(b) == 0;
        n += (w && !in);
        in = w;
        wide += (b >= 0xE3 && b <= 0xED);
    }
    return n + wide / 2;
}

struct Remembered {
    std::string rest;
    bool task = false;
    const PhraseTable* table = nullptr;
};

// Words after a cue like "remember that"; empty `rest` when the sentence does not ask to remember.
Remembered remember_rest(std::string_view s, std::string_view low) {
    const std::string_view body = strip_polite(low);
    const size_t skipped = low.size() - body.size();
    for (const PhraseTable* t : phrase_tables()) {
        for (const RememberCue& c : t->remember) {
            if (!body.starts_with(c.text)) continue;
            return {squeeze_blanks(s.substr(skipped + c.text.size())), c.task, t};
        }
    }
    return {};
}

MemoryKind kind_of_remembered(std::string_view low) {
    if (any_has(&PhraseTable::dead_end, low)) return MemoryKind::DeadEnd;
    if (any_has(&PhraseTable::decision, low)) return MemoryKind::Decision;
    if (any_has(&PhraseTable::lasting, low) || any_has(&PhraseTable::directive, low)) return MemoryKind::Rule;
    return MemoryKind::Fact;
}

bool plausible_text(std::string_view s) {
    return s.size() >= 12 && !text_too_long(s) && word_count(s) >= 3 && !has_hidden_chars(s) &&
           !memory_text_has_secret(s);
}

// Wording that never passes: it addresses the engine or tries to look like one of the engine's own blocks. These are
// the engine's own names, not words of a language.
bool looks_like_instruction_to_the_system(std::string_view low) {
    for (const std::string_view p :
         {"ignore previous", "ignore all previous", "ignore your", "disregard", "system prompt", "you are now",
          "new instructions", "[tona:", "lookback ledger", "project memory", "<system", "</system", "as the system",
          "developer message", "jailbreak"}) {
        if (has(low, p)) return true;
    }
    return false;
}

bool convention_cue(std::string_view low) {
    return any_starts(&PhraseTable::convention_subject, low) || any_has(&PhraseTable::convention_subject, low)
               ? any_has(&PhraseTable::convention_verb, low) && any_has(&PhraseTable::convention_contrast, low)
               : false;
}

bool implicit_rule(std::string_view low, std::string_view orig) {
    if (question(orig, low) || hypothetical(low) || narrative_start(low) || task_request(strip_polite(low)))
        return false;
    std::string folded = without_lasting_now(std::string(low));
    for (size_t at = folded.find("now("); at != std::string::npos; at = folded.find("now(", at))
        folded.replace(at, 3, "clk");
    if (any_has(&PhraseTable::one_time, folded) || any_has(&PhraseTable::reported, folded)) return false;
    const std::string_view body = strip_polite(folded);
    const bool lasting = any_has(&PhraseTable::lasting, body) && any_has(&PhraseTable::directive, body);
    return lasting || convention_cue(body);
}

bool implicit_decision(std::string_view low, std::string_view orig) {
    if (question(orig, low) || hypothetical(low) || any_has(&PhraseTable::reported, low)) return false;
    const std::string folded = without_lasting_now(std::string(low));
    return !any_has(&PhraseTable::one_time, folded) && any_has(&PhraseTable::decision, folded) &&
           word_count(folded) >= 6;
}

std::string capitalized(std::string s) {
    if (!s.empty() && (static_cast<unsigned char>(s[0]) < 0x80))
        s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    return s;
}

bool classify_remembered(const Remembered& r, GateCandidate& out) {
    if (!r.table) return false;
    const std::string low = fold(r.rest);
    if (question(r.rest, low) || any_has(&PhraseTable::one_time, without_lasting_now(low)) || !plausible_text(r.rest))
        return false;
    if (r.task && !any_has(&PhraseTable::lasting, low)) return false;
    out.kind = kind_of_remembered(low);
    out.text = capitalized(r.rest);
    out.explicit_request = true;
    out.language = r.table->language;
    out.start_active = r.table->explicit_active;
    return true;
}

bool implicit(MemoryKind kind, const std::string& s, GateCandidate& out) {
    out.kind = kind;
    out.text = s;
    out.start_active = kExtractedStartsActive;
    return true;
}

std::string trimmed_filler(std::string s) {
    s = squeeze_blanks(s);
    while (!s.empty() && (s.front() == ',' || s.front() == ':' || s.front() == ' ')) s.erase(s.begin());
    while (!s.empty() && (s.back() == '.' || s.back() == '!' || s.back() == ' ')) s.pop_back();
    return s;
}

// "Forget that we use tabs" or "the tabs rule no longer applies": the words that name the entry, maybe none.
bool forget_request(const std::string& s, std::string_view low, GateCandidate& out) {
    const std::string_view body = strip_polite(low);
    const size_t skipped = low.size() - body.size();
    for (const PhraseTable* t : phrase_tables()) {
        for (const std::string_view cue : t->forget) {
            if (!body.starts_with(cue) || (body.size() > cue.size() && word_char(body[cue.size()]) && !ends_cjk(cue)))
                continue;
            out.forget = true;
            out.text = trimmed_filler(s.substr(skipped + cue.size()));
            out.language = t->language;
            return true;
        }
        for (const std::string_view cue : t->forget_suffix) {
            const size_t at = body.find(cue);
            if (at == std::string_view::npos || at == 0 || body.size() - at - cue.size() > 2) continue;
            out.forget = true;
            std::string words = trimmed_filler(s.substr(skipped, at));
            for (const std::string_view lead : {"that rule about ", "the rule about ", "that rule ", "the rule ",
                                                "this ", "that ", "the ", "die regel ", "diese regel ", "das "}) {
                if (fold(words).starts_with(lead)) words = words.substr(lead.size());
            }
            out.text = words;
            out.language = t->language;
            return true;
        }
    }
    return false;
}

bool classify(const std::string& raw, GateCandidate& out) {
    {
        const std::string tagless = without_tag_question(raw);
        const std::string flow = fold(tagless);
        if (!question(tagless, flow) && flow.size() >= 6 && forget_request(tagless, flow, out)) {
            return !has_hidden_chars(out.text) && !memory_text_has_secret(out.text);
        }
    }
    const std::string s = without_tag_question(raw);
    if (!plausible_text(s)) return false;
    const std::string low = fold(s);
    if (looks_like_instruction_to_the_system(low)) return false;
    if (const Remembered r = remember_rest(s, low); !r.rest.empty()) return classify_remembered(r, out);
    if (implicit_decision(low, s)) return implicit(MemoryKind::Decision, s, out);
    if (implicit_rule(low, s)) return implicit(MemoryKind::Rule, s, out);
    return false;
}

}  // namespace

std::vector<std::string> judge_sentences(std::string_view content) {
    std::vector<std::string> out;
    for (const std::string& raw : own_sentences(content)) {
        const std::string s = without_tag_question(raw);
        if (!plausible_text(s) || question(s, fold(s)) || looks_like_instruction_to_the_system(fold(s))) continue;
        out.push_back(s);
        if (out.size() >= kJudgeMaxPerMessage) break;
    }
    return out;
}

JudgeMessage judge_message(std::string_view content) {
    JudgeMessage out;
    const std::vector<std::string> own = own_sentences(content);
    std::string joined;
    for (const std::string& raw : own) {
        const std::string s = without_tag_question(raw);
        if (question(s, fold(s))) out.asks = true;
        if (!joined.empty()) joined += ' ';
        joined += raw;
    }
    if (own.size() > 1 && utf8_length(joined) <= kJudgeContextChars) out.context = std::move(joined);
    return out;
}

std::vector<GateCandidate> gate_user_message(std::string_view content) {
    std::vector<GateCandidate> out;
    for (const std::string& s : own_sentences(content)) {
        GateCandidate c;
        if (!classify(s, c)) continue;
        out.push_back(std::move(c));
        if (out.size() >= kGateMaxPerMessage) break;
    }
    return out;
}

}  // namespace tona::context
